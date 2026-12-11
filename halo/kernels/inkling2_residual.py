"""Fused Triton kernels for Inkling 2's block/message attention residuals and Inkling-2-Mini's message gate.

Single-CTA L2-resident kernels read zero-copy block tensors (or a 4D stack) and fp32 partial states in one launch per
forward/backward without ``torch.cat``, softmax launches, or fp32 normed stacks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.hardware import is_cuda_stream_capturing
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

# Maximum block count supported by the single-CTA direct-pointer kernels (Inkling-2-Small has 8 blocks).
MAX_DIRECT_BLOCKS = 8
# Hidden width up to which fused residual kernels keep the full row in registers (one or split tile, no loop).
_SINGLE_TILE_MAX_H = 8192
# Columns per tile in the fallback multi-block (>8) kernels.
_RESIDUAL_MAX_BLOCK_H = 1024
# Hidden width up to which ``_dual_norm_cat`` keeps both halves in registers for a single HBM pass.
_DUAL_NORM_SINGLE_PASS_MAX_H = 4096
# Elements per CTA in the flat elementwise message-gate blend.
_BLEND_BLOCK = 1024
# Rows per chunk when computing query gradients (only active when queries train; skipped under LoRA).
_QUERY_GRAD_ROWS = 512
# Stripes for atomic norm-weight gradient reduction when RMSNorm weights train (unused under LoRA).
_DNW_STRIPES = 64
_DNW_STRIPE_MASK = tl.constexpr(_DNW_STRIPES - 1)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_dummy_tensors: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}


def _get_dummy_tensor(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if device.type == "cuda" and is_cuda_stream_capturing():
        return torch.empty((1,), device=device, dtype=dtype)
    dev = -1 if device.type != "cuda" else (device.index if device.index is not None else torch.cuda.current_device())
    key = (device.type, dev, dtype)
    buf = _dummy_tensors.get(key)
    if buf is None:
        buf = torch.empty((1,), device=device, dtype=dtype)
        _dummy_tensors[key] = buf
    return buf


def _residual_block_h(hidden: int) -> int:
    return min(_RESIDUAL_MAX_BLOCK_H, triton.next_power_of_2(max(hidden, 16)))


def _single_cta_block_h(hidden: int) -> int:
    """Pick a tile width dividing Inkling 2 hidden sizes (4608 = 9*512, 2304 = 9*256) with zero tail waste."""
    if hidden >= 512 and hidden % 512 == 0:
        return 512
    if hidden >= 256 and hidden % 256 == 0:
        return 256
    return min(512, triton.next_power_of_2(max(hidden, 16)))


def _residual_tiled_launch(
    hidden: int, num_q: int, *, backward: bool = False, max_blocks: int = MAX_DIRECT_BLOCKS
) -> tuple[bool, bool, int, int, int, int]:
    """Choose ``(use_tiled, split_pass2, tile_h, block_h, block_h1, num_warps)`` for the roofline tiled kernels."""
    if num_q not in (1, 3) or hidden < 256 or (hidden % 256) != 0:
        return False, False, 1, 1, 1, 1
    if not backward:
        p0 = 1 << (hidden.bit_length() - 1)
        p1 = hidden - p0
        if hidden <= _SINGLE_TILE_MAX_H and 256 <= p1 < p0 <= 4096 and (p1 & (p1 - 1)) == 0:
            return True, True, min(512, p1), p0, p1, 8 if (num_q == 3 and p0 >= 4096) else 4
        if num_q == 1 and hidden <= 4096 and (hidden & (hidden - 1)) == 0:
            return False, False, 1, 1, 1, 1
        return True, False, 256, 1, 1, 1
    if num_q == 1 and max_blocks <= 3 and (hidden % 512) == 0:
        return True, False, 512, 1, 1, 4
    if num_q == 1 and (hidden % 256) == 0:
        return True, False, 256, 1, 1, 2 if max_blocks == 1 else 4
    return True, False, 128, 1, 1, 1


def _residual_fused_launch(
    hidden: int, num_q: int, fuse_rms_norm: bool, *, backward: bool = False
) -> tuple[bool, int, int]:
    """Choose ``(single_tile, block_h, num_warps)`` for the general fallback single-CTA residual kernels."""
    if num_q == 1 and hidden <= _SINGLE_TILE_MAX_H:
        block_h = triton.next_power_of_2(max(hidden, 16))
        num_warps = 16 if block_h >= 8192 else (8 if block_h >= 4096 else 4)
        return True, block_h, num_warps
    if num_q == 4 and not fuse_rms_norm and 128 <= hidden <= 2560 and (hidden % 128) == 0:
        return False, 128, 1
    block_h = min(256, _single_cta_block_h(hidden)) if (num_q > 1 and fuse_rms_norm) else _single_cta_block_h(hidden)
    return False, block_h, 4


def _dual_norm_launch(hidden: int) -> tuple[bool, bool, int, int, int]:
    p0 = 1 << (hidden.bit_length() - 1) if hidden > 0 else 1
    p1 = hidden - p0
    if hidden <= _SINGLE_TILE_MAX_H and 256 <= p1 < p0 <= 4096 and (p1 & (p1 - 1)) == 0:
        return True, True, p0, p1, 8 if p0 >= 2048 else 4
    if hidden <= _DUAL_NORM_SINGLE_PASS_MAX_H:
        block_h = triton.next_power_of_2(max(hidden, 16))
        return True, False, block_h, 1, 8 if block_h >= 2048 else 4
    return False, False, _RESIDUAL_MAX_BLOCK_H, 1, 4


def _q_pad(num_queries: int) -> int:
    return 2 if num_queries <= 1 else triton.next_power_of_2(num_queries)


def _pad_block_ptrs(blocks: list[torch.Tensor], dummy: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(blocks[i] if i < len(blocks) else dummy for i in range(MAX_DIRECT_BLOCKS))


def _resolve_residual_max_blocks(
    num_blocks: int, num_q: int, tiled: bool, fuse_rms_norm: bool, save_grad_params: bool
) -> int:
    """Bucket ``num_blocks`` into a compile-time ``MAX_BLOCKS`` bound on the hot fused-RMSNorm tiled path."""
    if not (tiled and fuse_rms_norm and not save_grad_params):
        return MAX_DIRECT_BLOCKS
    if num_q == 1:
        if num_blocks <= 1:
            return 1
        if num_blocks <= 3:
            return 3
        return MAX_DIRECT_BLOCKS
    if num_q == 3:
        if num_blocks <= 2:
            return 2
        if num_blocks <= 4:
            return 4
        return MAX_DIRECT_BLOCKS
    return MAX_DIRECT_BLOCKS


def _launch_residual_fused_fwd(
    b_ptrs: tuple[torch.Tensor, ...],
    partial_2d: torch.Tensor,
    queries_2d: torch.Tensor,
    norm_w_2d: torch.Tensor,
    rstd: torch.Tensor,
    logits: torch.Tensor,
    weights: torch.Tensor,
    out_rstd: torch.Tensor,
    out: torch.Tensor,
    num_rows: int,
    num_blocks: int,
    block_row_stride: int,
    hidden: int,
    eps: float,
    norm_eps: float,
    scale: float,
    *,
    fuse_rms_norm: bool,
    save_stats: bool,
    num_q: int,
    q_pad: int,
) -> None:
    dev_idx = partial_2d.device.index if partial_2d.is_cuda else -1
    b_align = b_ptrs[num_blocks].data_ptr() if num_blocks < MAX_DIRECT_BLOCKS else 0
    b0_dtype = b_ptrs[0].dtype
    for i in range(num_blocks):
        bi = b_ptrs[i]
        b_align |= bi.data_ptr()
        if bi.dtype != b0_dtype:
            b_align |= 1
    if num_blocks < MAX_DIRECT_BLOCKS and b_ptrs[num_blocks].dtype != b0_dtype:
        b_align |= 1
    ptr_align_or = (
        partial_2d.data_ptr()
        | queries_2d.data_ptr()
        | norm_w_2d.data_ptr()
        | rstd.data_ptr()
        | logits.data_ptr()
        | weights.data_ptr()
        | out_rstd.data_ptr()
        | out.data_ptr()
        | b_align
        | hidden
    ) & 15
    if (num_rows | num_blocks | block_row_stride | hidden) >> 31:
        ptr_align_or |= 1
    runtime_args = (
        *b_ptrs,
        partial_2d,
        queries_2d,
        norm_w_2d,
        rstd,
        logits,
        weights,
        out_rstd,
        out,
        num_rows,
        num_blocks,
        block_row_stride,
        hidden,
        eps,
        norm_eps,
        scale,
    )
    use_tiled, split_pass2, tile_h, block_h, block_h1, tiled_warps = _residual_tiled_launch(
        hidden, num_q, backward=False
    )
    if use_tiled:
        max_blocks = _resolve_residual_max_blocks(num_blocks, num_q, True, fuse_rms_norm, False)
        cache_key = (
            _residual_tiled_fwd_kernel,
            dev_idx,
            b0_dtype,
            partial_2d.dtype,
            queries_2d.dtype,
            norm_w_2d.dtype,
            rstd.dtype,
            logits.dtype,
            weights.dtype,
            out_rstd.dtype,
            out.dtype,
            hidden,
            fuse_rms_norm,
            save_stats,
            num_q,
            tile_h,
            split_pass2,
            block_h,
            block_h1,
            max_blocks,
            tiled_warps,
        )
        if not try_direct_launch(
            _residual_tiled_fwd_kernel, num_rows, 1, 1, cache_key, dev_idx, ptr_align_or, runtime_args
        ):
            launch_triton_kernel(
                _residual_tiled_fwd_kernel,
                (num_rows,),
                cache_key,
                dev_idx,
                ptr_align_or,
                runtime_args,
                {
                    "FUSE_RMS_NORM": fuse_rms_norm,
                    "SAVE_STATS": save_stats,
                    "NUM_Q": num_q,
                    "TILE_H": tile_h,
                    "SPLIT_PASS2": split_pass2,
                    "BLOCK_H": block_h,
                    "BLOCK_H1": block_h1,
                    "MAX_BLOCKS": max_blocks,
                    "num_warps": tiled_warps,
                },
            )
        return

    single_tile, fallback_block_h, num_warps = _residual_fused_launch(hidden, num_q, fuse_rms_norm, backward=False)
    cache_key = (
        _residual_fused_fwd_kernel,
        dev_idx,
        b0_dtype,
        partial_2d.dtype,
        queries_2d.dtype,
        norm_w_2d.dtype,
        rstd.dtype,
        logits.dtype,
        weights.dtype,
        out_rstd.dtype,
        out.dtype,
        hidden,
        fuse_rms_norm,
        single_tile,
        save_stats,
        num_q,
        q_pad,
        fallback_block_h,
        num_warps,
    )
    if not try_direct_launch(
        _residual_fused_fwd_kernel, num_rows, 1, 1, cache_key, dev_idx, ptr_align_or, runtime_args
    ):
        launch_triton_kernel(
            _residual_fused_fwd_kernel,
            (num_rows,),
            cache_key,
            dev_idx,
            ptr_align_or,
            runtime_args,
            {
                "FUSE_RMS_NORM": fuse_rms_norm,
                "SINGLE_TILE": single_tile,
                "SAVE_STATS": save_stats,
                "NUM_Q": num_q,
                "Q_PAD": q_pad,
                "BLOCK_H": fallback_block_h,
                "num_warps": num_warps,
            },
        )


def _launch_residual_fused_bwd(
    b_ptrs: tuple[torch.Tensor, ...],
    partial_2d: torch.Tensor,
    queries_2d: torch.Tensor,
    norm_w_2d: torch.Tensor,
    grad_2d: torch.Tensor,
    rstd: torch.Tensor,
    logits: torch.Tensor,
    weights: torch.Tensor,
    out_rstd: torch.Tensor,
    da: torch.Tensor,
    dnw_partial: torch.Tensor,
    dx_ptrs: tuple[torch.Tensor, ...],
    dx_partial_arg: torch.Tensor,
    skip_dxp_2d: torch.Tensor,
    num_rows: int,
    num_blocks: int,
    block_row_stride: int,
    write_mask: int,
    hidden: int,
    scale: float,
    *,
    fuse_rms_norm: bool,
    has_skip_dxp: bool,
    accum_dx_blocks: bool,
    save_da: bool,
    save_dnw: bool,
    num_q: int,
    q_pad: int,
) -> None:
    dev_idx = partial_2d.device.index if partial_2d.is_cuda else -1
    b_align = (b_ptrs[num_blocks].data_ptr() | dx_ptrs[num_blocks].data_ptr()) if num_blocks < MAX_DIRECT_BLOCKS else 0
    b0_dtype = b_ptrs[0].dtype
    dx0_dtype = dx_ptrs[0].dtype
    for i in range(num_blocks):
        bi = b_ptrs[i]
        di = dx_ptrs[i]
        b_align |= bi.data_ptr() | di.data_ptr()
        if bi.dtype != b0_dtype or di.dtype != dx0_dtype:
            b_align |= 1
    if num_blocks < MAX_DIRECT_BLOCKS and (
        b_ptrs[num_blocks].dtype != b0_dtype or dx_ptrs[num_blocks].dtype != dx0_dtype
    ):
        b_align |= 1
    ptr_align_or = (
        partial_2d.data_ptr()
        | queries_2d.data_ptr()
        | norm_w_2d.data_ptr()
        | grad_2d.data_ptr()
        | rstd.data_ptr()
        | logits.data_ptr()
        | weights.data_ptr()
        | out_rstd.data_ptr()
        | da.data_ptr()
        | dnw_partial.data_ptr()
        | dx_partial_arg.data_ptr()
        | skip_dxp_2d.data_ptr()
        | b_align
        | hidden
    ) & 15
    if (num_rows | num_blocks | block_row_stride | write_mask | hidden) >> 31:
        ptr_align_or |= 1
    runtime_args = (
        *b_ptrs,
        partial_2d,
        queries_2d,
        norm_w_2d,
        grad_2d,
        rstd,
        logits,
        weights,
        out_rstd,
        da,
        dnw_partial,
        *dx_ptrs,
        dx_partial_arg,
        skip_dxp_2d,
        num_rows,
        num_blocks,
        block_row_stride,
        write_mask,
        hidden,
        scale,
    )
    save_grad_params = save_da or save_dnw
    max_blocks = _resolve_residual_max_blocks(num_blocks, num_q, True, fuse_rms_norm, save_grad_params)
    use_tiled, _, tile_h, _, _, tiled_warps = _residual_tiled_launch(
        hidden, num_q, backward=True, max_blocks=max_blocks
    )
    if use_tiled:
        hoist_acc = num_q == 1 and (tiled_warps > 1 or max_blocks == 1)
        cache_key = (
            _residual_tiled_bwd_kernel,
            dev_idx,
            b0_dtype,
            partial_2d.dtype,
            queries_2d.dtype,
            norm_w_2d.dtype,
            grad_2d.dtype,
            rstd.dtype,
            logits.dtype,
            weights.dtype,
            out_rstd.dtype,
            da.dtype,
            dnw_partial.dtype,
            dx0_dtype,
            dx_partial_arg.dtype,
            skip_dxp_2d.dtype,
            hidden,
            fuse_rms_norm,
            has_skip_dxp,
            accum_dx_blocks,
            save_da,
            save_dnw,
            num_q,
            tile_h,
            max_blocks,
            hoist_acc,
            tiled_warps,
        )
        if not try_direct_launch(
            _residual_tiled_bwd_kernel, num_rows, 1, 1, cache_key, dev_idx, ptr_align_or, runtime_args
        ):
            launch_triton_kernel(
                _residual_tiled_bwd_kernel,
                (num_rows,),
                cache_key,
                dev_idx,
                ptr_align_or,
                runtime_args,
                {
                    "FUSE_RMS_NORM": fuse_rms_norm,
                    "HAS_SKIP_DXP": has_skip_dxp,
                    "ACCUM_DX_BLOCKS": accum_dx_blocks,
                    "SAVE_DA": save_da,
                    "SAVE_DNW": save_dnw,
                    "NUM_Q": num_q,
                    "TILE_H": tile_h,
                    "MAX_BLOCKS": max_blocks,
                    "HOIST_ACC": hoist_acc,
                    "num_warps": tiled_warps,
                },
            )
        return

    single_tile, fallback_block_h, num_warps = _residual_fused_launch(hidden, num_q, fuse_rms_norm, backward=True)
    cache_key = (
        _residual_fused_bwd_kernel,
        dev_idx,
        b0_dtype,
        partial_2d.dtype,
        queries_2d.dtype,
        norm_w_2d.dtype,
        grad_2d.dtype,
        rstd.dtype,
        logits.dtype,
        weights.dtype,
        out_rstd.dtype,
        da.dtype,
        dnw_partial.dtype,
        dx0_dtype,
        dx_partial_arg.dtype,
        skip_dxp_2d.dtype,
        hidden,
        fuse_rms_norm,
        single_tile,
        has_skip_dxp,
        accum_dx_blocks,
        save_da,
        save_dnw,
        num_q,
        q_pad,
        fallback_block_h,
        num_warps,
    )
    if not try_direct_launch(
        _residual_fused_bwd_kernel, num_rows, 1, 1, cache_key, dev_idx, ptr_align_or, runtime_args
    ):
        launch_triton_kernel(
            _residual_fused_bwd_kernel,
            (num_rows,),
            cache_key,
            dev_idx,
            ptr_align_or,
            runtime_args,
            {
                "FUSE_RMS_NORM": fuse_rms_norm,
                "SINGLE_TILE": single_tile,
                "HAS_SKIP_DXP": has_skip_dxp,
                "ACCUM_DX_BLOCKS": accum_dx_blocks,
                "SAVE_DA": save_da,
                "SAVE_DNW": save_dnw,
                "NUM_Q": num_q,
                "Q_PAD": q_pad,
                "BLOCK_H": fallback_block_h,
                "num_warps": num_warps,
            },
        )


@triton.jit
def _fwd_block_stats_1q(x_ptr, row_off, q_ptr, hidden, TILE_H: tl.constexpr):
    """Accumulate ``(sum(x^2), sum(x * q))`` across ``hidden`` with one fused reduction at the end."""
    acc_sq = tl.zeros((TILE_H,), dtype=tl.float32)
    acc_dot = tl.zeros((TILE_H,), dtype=tl.float32)
    offs = tl.arange(0, TILE_H)
    for start in range(0, hidden, TILE_H):
        cols = start + offs
        x = tl.load(x_ptr + row_off + cols).to(tl.float32)
        q = tl.load(q_ptr + cols).to(tl.float32)
        acc_sq += x * x
        acc_dot += x * q
    return tl.split(tl.sum(tl.join(acc_sq, acc_dot), axis=0))


@triton.jit
def _fwd_block_stats_3q(x_ptr, row_off, q_ptr, hidden, TILE_H: tl.constexpr):
    """Accumulate ``(sum(x^2), sum(x * q0), sum(x * q1), sum(x * q2))`` with one fused reduction at the end."""
    acc_sq = tl.zeros((TILE_H,), dtype=tl.float32)
    acc_d0 = tl.zeros((TILE_H,), dtype=tl.float32)
    acc_d1 = tl.zeros((TILE_H,), dtype=tl.float32)
    acc_d2 = tl.zeros((TILE_H,), dtype=tl.float32)
    offs = tl.arange(0, TILE_H)
    for start in range(0, hidden, TILE_H):
        cols = start + offs
        x = tl.load(x_ptr + row_off + cols).to(tl.float32)
        acc_sq += x * x
        acc_d0 += x * tl.load(q_ptr + cols).to(tl.float32)
        acc_d1 += x * tl.load(q_ptr + hidden + cols).to(tl.float32)
        acc_d2 += x * tl.load(q_ptr + 2 * hidden + cols).to(tl.float32)
    pair0, pair1 = tl.split(tl.sum(tl.join(tl.join(acc_sq, acc_d0), tl.join(acc_d1, acc_d2)), axis=0))
    sq, d0 = tl.split(pair0)
    d1, d2 = tl.split(pair1)
    return sq, d0, d1, d2


@triton.jit(do_not_specialize=["num_rows", "num_blocks", "block_row_stride"])
def _residual_tiled_fwd_kernel(
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    b4_ptr,
    b5_ptr,
    b6_ptr,
    b7_ptr,
    partial_ptr,
    queries_ptr,
    norm_w_ptr,
    rstd_ptr,
    logits_ptr,
    weights_ptr,
    out_rstd_ptr,
    out_ptr,
    num_rows,
    num_blocks,
    block_row_stride,
    hidden,
    eps,
    norm_eps,
    scale,
    FUSE_RMS_NORM: tl.constexpr,
    SAVE_STATS: tl.constexpr,
    NUM_Q: tl.constexpr,
    TILE_H: tl.constexpr,
    SPLIT_PASS2: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_H1: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
):
    """Roofline tiled forward for ``NUM_Q in (1, 3)`` with ``hidden % TILE_H == 0`` (zero ``_split_fold``)."""
    row = tl.program_id(0).to(tl.int64)
    b_off = row * block_row_stride
    p_off = row * hidden
    total_states = num_blocks + 1
    inv_h = 1.0 / hidden
    z_s = tl.full([], 0.0, tl.float32)

    if NUM_Q == 1:
        sq_p, dot_p = _fwd_block_stats_1q(partial_ptr, p_off, queries_ptr, hidden, TILE_H)
        sq0 = z_s
        dot0 = z_s
        sq1 = z_s
        dot1 = z_s
        sq2 = z_s
        dot2 = z_s
        sq3 = z_s
        dot3 = z_s
        sq4 = z_s
        dot4 = z_s
        sq5 = z_s
        dot5 = z_s
        sq6 = z_s
        dot6 = z_s
        sq7 = z_s
        dot7 = z_s
        if num_blocks > 0:
            sq0, dot0 = _fwd_block_stats_1q(b0_ptr, b_off, queries_ptr, hidden, TILE_H)
        if MAX_BLOCKS > 1:
            if num_blocks > 1:
                sq1, dot1 = _fwd_block_stats_1q(b1_ptr, b_off, queries_ptr, hidden, TILE_H)
            if num_blocks > 2:
                sq2, dot2 = _fwd_block_stats_1q(b2_ptr, b_off, queries_ptr, hidden, TILE_H)
        if MAX_BLOCKS > 3:
            if num_blocks > 3:
                sq3, dot3 = _fwd_block_stats_1q(b3_ptr, b_off, queries_ptr, hidden, TILE_H)
            if num_blocks > 4:
                sq4, dot4 = _fwd_block_stats_1q(b4_ptr, b_off, queries_ptr, hidden, TILE_H)
            if num_blocks > 5:
                sq5, dot5 = _fwd_block_stats_1q(b5_ptr, b_off, queries_ptr, hidden, TILE_H)
            if num_blocks > 6:
                sq6, dot6 = _fwd_block_stats_1q(b6_ptr, b_off, queries_ptr, hidden, TILE_H)
            if num_blocks > 7:
                sq7, dot7 = _fwd_block_stats_1q(b7_ptr, b_off, queries_ptr, hidden, TILE_H)

        rstd_p = tl.rsqrt(sq_p * inv_h + eps)
        lp = dot_p * (rstd_p * scale)
        rstd0 = tl.rsqrt(sq0 * inv_h + eps)
        l0 = dot0 * (rstd0 * scale)
        rstd1 = tl.rsqrt(sq1 * inv_h + eps) if MAX_BLOCKS > 1 else z_s
        rstd2 = tl.rsqrt(sq2 * inv_h + eps) if MAX_BLOCKS > 2 else z_s
        rstd3 = tl.rsqrt(sq3 * inv_h + eps) if MAX_BLOCKS > 3 else z_s
        rstd4 = tl.rsqrt(sq4 * inv_h + eps) if MAX_BLOCKS > 4 else z_s
        rstd5 = tl.rsqrt(sq5 * inv_h + eps) if MAX_BLOCKS > 5 else z_s
        rstd6 = tl.rsqrt(sq6 * inv_h + eps) if MAX_BLOCKS > 6 else z_s
        rstd7 = tl.rsqrt(sq7 * inv_h + eps) if MAX_BLOCKS > 7 else z_s
        l1 = dot1 * (rstd1 * scale) if MAX_BLOCKS > 1 else z_s
        l2 = dot2 * (rstd2 * scale) if MAX_BLOCKS > 2 else z_s
        l3 = dot3 * (rstd3 * scale) if MAX_BLOCKS > 3 else z_s
        l4 = dot4 * (rstd4 * scale) if MAX_BLOCKS > 4 else z_s
        l5 = dot5 * (rstd5 * scale) if MAX_BLOCKS > 5 else z_s
        l6 = dot6 * (rstd6 * scale) if MAX_BLOCKS > 6 else z_s
        l7 = dot7 * (rstd7 * scale) if MAX_BLOCKS > 7 else z_s

        m_max = lp
        if num_blocks > 0:
            m_max = tl.maximum(m_max, l0)
        if MAX_BLOCKS > 1:
            if num_blocks > 1:
                m_max = tl.maximum(m_max, l1)
            if num_blocks > 2:
                m_max = tl.maximum(m_max, l2)
        if MAX_BLOCKS > 3:
            if num_blocks > 3:
                m_max = tl.maximum(m_max, l3)
            if num_blocks > 4:
                m_max = tl.maximum(m_max, l4)
            if num_blocks > 5:
                m_max = tl.maximum(m_max, l5)
            if num_blocks > 6:
                m_max = tl.maximum(m_max, l6)
            if num_blocks > 7:
                m_max = tl.maximum(m_max, l7)

        ep = tl.exp(lp - m_max)
        e0 = tl.where(num_blocks > 0, tl.exp(l0 - m_max), 0.0)
        e1 = tl.where(num_blocks > 1, tl.exp(l1 - m_max), 0.0) if MAX_BLOCKS > 1 else z_s
        e2 = tl.where(num_blocks > 2, tl.exp(l2 - m_max), 0.0) if MAX_BLOCKS > 2 else z_s
        e3 = tl.where(num_blocks > 3, tl.exp(l3 - m_max), 0.0) if MAX_BLOCKS > 3 else z_s
        e4 = tl.where(num_blocks > 4, tl.exp(l4 - m_max), 0.0) if MAX_BLOCKS > 4 else z_s
        e5 = tl.where(num_blocks > 5, tl.exp(l5 - m_max), 0.0) if MAX_BLOCKS > 5 else z_s
        e6 = tl.where(num_blocks > 6, tl.exp(l6 - m_max), 0.0) if MAX_BLOCKS > 6 else z_s
        e7 = tl.where(num_blocks > 7, tl.exp(l7 - m_max), 0.0) if MAX_BLOCKS > 7 else z_s
        e_sum = ep + e0
        if MAX_BLOCKS > 1:
            e_sum = e_sum + e1 + e2
        if MAX_BLOCKS > 3:
            e_sum = e_sum + e3 + e4 + e5 + e6 + e7
        inv_sum = 1.0 / e_sum

        wp = ep * inv_sum
        w0 = e0 * inv_sum
        w1 = e1 * inv_sum if MAX_BLOCKS > 1 else z_s
        w2 = e2 * inv_sum if MAX_BLOCKS > 2 else z_s
        w3 = e3 * inv_sum if MAX_BLOCKS > 3 else z_s
        w4 = e4 * inv_sum if MAX_BLOCKS > 4 else z_s
        w5 = e5 * inv_sum if MAX_BLOCKS > 5 else z_s
        w6 = e6 * inv_sum if MAX_BLOCKS > 6 else z_s
        w7 = e7 * inv_sum if MAX_BLOCKS > 7 else z_s

        if SAVE_STATS:
            s_base = row * total_states
            tl.store(rstd_ptr + s_base + num_blocks, rstd_p)
            tl.store(logits_ptr + s_base + num_blocks, lp)
            tl.store(weights_ptr + s_base + num_blocks, wp)
            if num_blocks > 0:
                tl.store(rstd_ptr + s_base + 0, rstd0)
                tl.store(logits_ptr + s_base + 0, l0)
                tl.store(weights_ptr + s_base + 0, w0)
            if MAX_BLOCKS > 1:
                if num_blocks > 1:
                    tl.store(rstd_ptr + s_base + 1, rstd1)
                    tl.store(logits_ptr + s_base + 1, l1)
                    tl.store(weights_ptr + s_base + 1, w1)
                if num_blocks > 2:
                    tl.store(rstd_ptr + s_base + 2, rstd2)
                    tl.store(logits_ptr + s_base + 2, l2)
                    tl.store(weights_ptr + s_base + 2, w2)
            if MAX_BLOCKS > 3:
                if num_blocks > 3:
                    tl.store(rstd_ptr + s_base + 3, rstd3)
                    tl.store(logits_ptr + s_base + 3, l3)
                    tl.store(weights_ptr + s_base + 3, w3)
                if num_blocks > 4:
                    tl.store(rstd_ptr + s_base + 4, rstd4)
                    tl.store(logits_ptr + s_base + 4, l4)
                    tl.store(weights_ptr + s_base + 4, w4)
                if num_blocks > 5:
                    tl.store(rstd_ptr + s_base + 5, rstd5)
                    tl.store(logits_ptr + s_base + 5, l5)
                    tl.store(weights_ptr + s_base + 5, w5)
                if num_blocks > 6:
                    tl.store(rstd_ptr + s_base + 6, rstd6)
                    tl.store(logits_ptr + s_base + 6, l6)
                    tl.store(weights_ptr + s_base + 6, w6)
                if num_blocks > 7:
                    tl.store(rstd_ptr + s_base + 7, rstd7)
                    tl.store(logits_ptr + s_base + 7, l7)
                    tl.store(weights_ptr + s_base + 7, w7)

        cp = wp * rstd_p
        c0 = w0 * rstd0
        c1 = w1 * rstd1 if MAX_BLOCKS > 1 else z_s
        c2 = w2 * rstd2 if MAX_BLOCKS > 2 else z_s
        c3 = w3 * rstd3 if MAX_BLOCKS > 3 else z_s
        c4 = w4 * rstd4 if MAX_BLOCKS > 4 else z_s
        c5 = w5 * rstd5 if MAX_BLOCKS > 5 else z_s
        c6 = w6 * rstd6 if MAX_BLOCKS > 6 else z_s
        c7 = w7 * rstd7 if MAX_BLOCKS > 7 else z_s

        if SPLIT_PASS2:
            cols0 = tl.arange(0, BLOCK_H)
            cols1 = BLOCK_H + tl.arange(0, BLOCK_H1)
            acc0 = cp * tl.load(partial_ptr + p_off + cols0, eviction_policy="evict_first").to(tl.float32)
            acc1 = cp * tl.load(partial_ptr + p_off + cols1, eviction_policy="evict_first").to(tl.float32)
            if num_blocks > 0:
                acc0 += c0 * tl.load(b0_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                acc1 += c0 * tl.load(b0_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
            if MAX_BLOCKS > 1:
                if num_blocks > 1:
                    acc0 += c1 * tl.load(b1_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    acc1 += c1 * tl.load(b1_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                if num_blocks > 2:
                    acc0 += c2 * tl.load(b2_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    acc1 += c2 * tl.load(b2_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
            if MAX_BLOCKS > 3:
                if num_blocks > 3:
                    acc0 += c3 * tl.load(b3_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    acc1 += c3 * tl.load(b3_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                if num_blocks > 4:
                    acc0 += c4 * tl.load(b4_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    acc1 += c4 * tl.load(b4_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                if num_blocks > 5:
                    acc0 += c5 * tl.load(b5_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    acc1 += c5 * tl.load(b5_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                if num_blocks > 6:
                    acc0 += c6 * tl.load(b6_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    acc1 += c6 * tl.load(b6_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                if num_blocks > 7:
                    acc0 += c7 * tl.load(b7_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    acc1 += c7 * tl.load(b7_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
            if FUSE_RMS_NORM:
                sq_y = tl.sum(acc0 * acc0, axis=0) + tl.sum(acc1 * acc1, axis=0)
                out_rstd = tl.rsqrt(sq_y * inv_h + norm_eps)
                if SAVE_STATS:
                    tl.store(out_rstd_ptr + row, out_rstd)
                nw0 = tl.load(norm_w_ptr + cols0).to(tl.float32)
                nw1 = tl.load(norm_w_ptr + cols1).to(tl.float32)
                tl.store(out_ptr + p_off + cols0, (acc0 * out_rstd * nw0).to(out_ptr.dtype.element_ty))
                tl.store(out_ptr + p_off + cols1, (acc1 * out_rstd * nw1).to(out_ptr.dtype.element_ty))
            else:
                tl.store(out_ptr + p_off + cols0, acc0.to(out_ptr.dtype.element_ty))
                tl.store(out_ptr + p_off + cols1, acc1.to(out_ptr.dtype.element_ty))
        else:
            offs = tl.arange(0, TILE_H)
            if FUSE_RMS_NORM:
                sq_vec = tl.zeros((TILE_H,), dtype=tl.float32)
                for start in range(0, hidden, TILE_H):
                    cols = start + offs
                    acc = cp * tl.load(partial_ptr + p_off + cols).to(tl.float32)
                    if num_blocks > 0:
                        acc += c0 * tl.load(b0_ptr + b_off + cols).to(tl.float32)
                    if MAX_BLOCKS > 1:
                        if num_blocks > 1:
                            acc += c1 * tl.load(b1_ptr + b_off + cols).to(tl.float32)
                        if num_blocks > 2:
                            acc += c2 * tl.load(b2_ptr + b_off + cols).to(tl.float32)
                    if MAX_BLOCKS > 3:
                        if num_blocks > 3:
                            acc += c3 * tl.load(b3_ptr + b_off + cols).to(tl.float32)
                        if num_blocks > 4:
                            acc += c4 * tl.load(b4_ptr + b_off + cols).to(tl.float32)
                        if num_blocks > 5:
                            acc += c5 * tl.load(b5_ptr + b_off + cols).to(tl.float32)
                        if num_blocks > 6:
                            acc += c6 * tl.load(b6_ptr + b_off + cols).to(tl.float32)
                        if num_blocks > 7:
                            acc += c7 * tl.load(b7_ptr + b_off + cols).to(tl.float32)
                    sq_vec += acc * acc
                out_rstd = tl.rsqrt(tl.sum(sq_vec, axis=0) * inv_h + norm_eps)
                if SAVE_STATS:
                    tl.store(out_rstd_ptr + row, out_rstd)
                for start in range(0, hidden, TILE_H):
                    cols = start + offs
                    acc = cp * tl.load(partial_ptr + p_off + cols, eviction_policy="evict_first").to(tl.float32)
                    if num_blocks > 0:
                        acc += c0 * tl.load(b0_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    if MAX_BLOCKS > 1:
                        if num_blocks > 1:
                            acc += c1 * tl.load(b1_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        if num_blocks > 2:
                            acc += c2 * tl.load(b2_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    if MAX_BLOCKS > 3:
                        if num_blocks > 3:
                            acc += c3 * tl.load(b3_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        if num_blocks > 4:
                            acc += c4 * tl.load(b4_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        if num_blocks > 5:
                            acc += c5 * tl.load(b5_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        if num_blocks > 6:
                            acc += c6 * tl.load(b6_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        if num_blocks > 7:
                            acc += c7 * tl.load(b7_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    nw = tl.load(norm_w_ptr + cols).to(tl.float32)
                    tl.store(out_ptr + p_off + cols, (acc * out_rstd * nw).to(out_ptr.dtype.element_ty))
            else:
                for start in range(0, hidden, TILE_H):
                    cols = start + offs
                    acc = cp * tl.load(partial_ptr + p_off + cols, eviction_policy="evict_first").to(tl.float32)
                    if num_blocks > 0:
                        acc += c0 * tl.load(b0_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    if MAX_BLOCKS > 1:
                        if num_blocks > 1:
                            acc += c1 * tl.load(b1_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        if num_blocks > 2:
                            acc += c2 * tl.load(b2_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    if MAX_BLOCKS > 3:
                        if num_blocks > 3:
                            acc += c3 * tl.load(b3_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        if num_blocks > 4:
                            acc += c4 * tl.load(b4_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        if num_blocks > 5:
                            acc += c5 * tl.load(b5_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        if num_blocks > 6:
                            acc += c6 * tl.load(b6_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        if num_blocks > 7:
                            acc += c7 * tl.load(b7_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    tl.store(out_ptr + p_off + cols, acc.to(out_ptr.dtype.element_ty))
        return

    # NUM_Q == 3: tiled forward (2-pass SPLIT_PASS2 at num_warps=4 when hidden=p0+p1, else 3-pass num_warps=1).
    sq_p, dp0, dp1, dp2 = _fwd_block_stats_3q(partial_ptr, p_off, queries_ptr, hidden, TILE_H)
    rstd_p = tl.rsqrt(sq_p * inv_h + eps)
    lp0, lp1, lp2 = dp0 * (rstd_p * scale), dp1 * (rstd_p * scale), dp2 * (rstd_p * scale)
    m0, m1, m2 = lp0, lp1, lp2

    rstd0 = z_s
    l0_0 = z_s
    l0_1 = z_s
    l0_2 = z_s
    rstd1 = z_s
    l1_0 = z_s
    l1_1 = z_s
    l1_2 = z_s
    rstd2 = z_s
    l2_0 = z_s
    l2_1 = z_s
    l2_2 = z_s
    rstd3 = z_s
    l3_0 = z_s
    l3_1 = z_s
    l3_2 = z_s
    rstd4 = z_s
    l4_0 = z_s
    l4_1 = z_s
    l4_2 = z_s
    rstd5 = z_s
    l5_0 = z_s
    l5_1 = z_s
    l5_2 = z_s
    rstd6 = z_s
    l6_0 = z_s
    l6_1 = z_s
    l6_2 = z_s
    rstd7 = z_s
    l7_0 = z_s
    l7_1 = z_s
    l7_2 = z_s

    if num_blocks > 0:
        sq0, d0_0, d0_1, d0_2 = _fwd_block_stats_3q(b0_ptr, b_off, queries_ptr, hidden, TILE_H)
        rstd0 = tl.rsqrt(sq0 * inv_h + eps)
        l0_0, l0_1, l0_2 = d0_0 * (rstd0 * scale), d0_1 * (rstd0 * scale), d0_2 * (rstd0 * scale)
        m0 = tl.maximum(m0, l0_0)
        m1 = tl.maximum(m1, l0_1)
        m2 = tl.maximum(m2, l0_2)
    if num_blocks > 1:
        sq1, d1_0, d1_1, d1_2 = _fwd_block_stats_3q(b1_ptr, b_off, queries_ptr, hidden, TILE_H)
        rstd1 = tl.rsqrt(sq1 * inv_h + eps)
        l1_0, l1_1, l1_2 = d1_0 * (rstd1 * scale), d1_1 * (rstd1 * scale), d1_2 * (rstd1 * scale)
        m0 = tl.maximum(m0, l1_0)
        m1 = tl.maximum(m1, l1_1)
        m2 = tl.maximum(m2, l1_2)
    if MAX_BLOCKS > 2:
        if num_blocks > 2:
            sq2, d2_0, d2_1, d2_2 = _fwd_block_stats_3q(b2_ptr, b_off, queries_ptr, hidden, TILE_H)
            rstd2 = tl.rsqrt(sq2 * inv_h + eps)
            l2_0, l2_1, l2_2 = d2_0 * (rstd2 * scale), d2_1 * (rstd2 * scale), d2_2 * (rstd2 * scale)
            m0 = tl.maximum(m0, l2_0)
            m1 = tl.maximum(m1, l2_1)
            m2 = tl.maximum(m2, l2_2)
        if num_blocks > 3:
            sq3, d3_0, d3_1, d3_2 = _fwd_block_stats_3q(b3_ptr, b_off, queries_ptr, hidden, TILE_H)
            rstd3 = tl.rsqrt(sq3 * inv_h + eps)
            l3_0, l3_1, l3_2 = d3_0 * (rstd3 * scale), d3_1 * (rstd3 * scale), d3_2 * (rstd3 * scale)
            m0 = tl.maximum(m0, l3_0)
            m1 = tl.maximum(m1, l3_1)
            m2 = tl.maximum(m2, l3_2)
    if MAX_BLOCKS > 4:
        if num_blocks > 4:
            sq4, d4_0, d4_1, d4_2 = _fwd_block_stats_3q(b4_ptr, b_off, queries_ptr, hidden, TILE_H)
            rstd4 = tl.rsqrt(sq4 * inv_h + eps)
            l4_0, l4_1, l4_2 = d4_0 * (rstd4 * scale), d4_1 * (rstd4 * scale), d4_2 * (rstd4 * scale)
            m0 = tl.maximum(m0, l4_0)
            m1 = tl.maximum(m1, l4_1)
            m2 = tl.maximum(m2, l4_2)
        if num_blocks > 5:
            sq5, d5_0, d5_1, d5_2 = _fwd_block_stats_3q(b5_ptr, b_off, queries_ptr, hidden, TILE_H)
            rstd5 = tl.rsqrt(sq5 * inv_h + eps)
            l5_0, l5_1, l5_2 = d5_0 * (rstd5 * scale), d5_1 * (rstd5 * scale), d5_2 * (rstd5 * scale)
            m0 = tl.maximum(m0, l5_0)
            m1 = tl.maximum(m1, l5_1)
            m2 = tl.maximum(m2, l5_2)
        if num_blocks > 6:
            sq6, d6_0, d6_1, d6_2 = _fwd_block_stats_3q(b6_ptr, b_off, queries_ptr, hidden, TILE_H)
            rstd6 = tl.rsqrt(sq6 * inv_h + eps)
            l6_0, l6_1, l6_2 = d6_0 * (rstd6 * scale), d6_1 * (rstd6 * scale), d6_2 * (rstd6 * scale)
            m0 = tl.maximum(m0, l6_0)
            m1 = tl.maximum(m1, l6_1)
            m2 = tl.maximum(m2, l6_2)
        if num_blocks > 7:
            sq7, d7_0, d7_1, d7_2 = _fwd_block_stats_3q(b7_ptr, b_off, queries_ptr, hidden, TILE_H)
            rstd7 = tl.rsqrt(sq7 * inv_h + eps)
            l7_0, l7_1, l7_2 = d7_0 * (rstd7 * scale), d7_1 * (rstd7 * scale), d7_2 * (rstd7 * scale)
            m0 = tl.maximum(m0, l7_0)
            m1 = tl.maximum(m1, l7_1)
            m2 = tl.maximum(m2, l7_2)

    ep0, ep1, ep2 = tl.exp(lp0 - m0), tl.exp(lp1 - m1), tl.exp(lp2 - m2)
    e0_0 = z_s
    e0_1 = z_s
    e0_2 = z_s
    e1_0 = z_s
    e1_1 = z_s
    e1_2 = z_s
    e2_0 = z_s
    e2_1 = z_s
    e2_2 = z_s
    e3_0 = z_s
    e3_1 = z_s
    e3_2 = z_s
    e4_0 = z_s
    e4_1 = z_s
    e4_2 = z_s
    e5_0 = z_s
    e5_1 = z_s
    e5_2 = z_s
    e6_0 = z_s
    e6_1 = z_s
    e6_2 = z_s
    e7_0 = z_s
    e7_1 = z_s
    e7_2 = z_s
    if num_blocks > 0:
        e0_0, e0_1, e0_2 = tl.exp(l0_0 - m0), tl.exp(l0_1 - m1), tl.exp(l0_2 - m2)
    if num_blocks > 1:
        e1_0, e1_1, e1_2 = tl.exp(l1_0 - m0), tl.exp(l1_1 - m1), tl.exp(l1_2 - m2)
    if MAX_BLOCKS > 2:
        if num_blocks > 2:
            e2_0, e2_1, e2_2 = tl.exp(l2_0 - m0), tl.exp(l2_1 - m1), tl.exp(l2_2 - m2)
        if num_blocks > 3:
            e3_0, e3_1, e3_2 = tl.exp(l3_0 - m0), tl.exp(l3_1 - m1), tl.exp(l3_2 - m2)
    if MAX_BLOCKS > 4:
        if num_blocks > 4:
            e4_0, e4_1, e4_2 = tl.exp(l4_0 - m0), tl.exp(l4_1 - m1), tl.exp(l4_2 - m2)
        if num_blocks > 5:
            e5_0, e5_1, e5_2 = tl.exp(l5_0 - m0), tl.exp(l5_1 - m1), tl.exp(l5_2 - m2)
        if num_blocks > 6:
            e6_0, e6_1, e6_2 = tl.exp(l6_0 - m0), tl.exp(l6_1 - m1), tl.exp(l6_2 - m2)
        if num_blocks > 7:
            e7_0, e7_1, e7_2 = tl.exp(l7_0 - m0), tl.exp(l7_1 - m1), tl.exp(l7_2 - m2)

    s_e0 = ep0 + e0_0 + e1_0
    s_e1 = ep1 + e0_1 + e1_1
    s_e2 = ep2 + e0_2 + e1_2
    if MAX_BLOCKS > 2:
        s_e0 = s_e0 + e2_0 + e3_0
        s_e1 = s_e1 + e2_1 + e3_1
        s_e2 = s_e2 + e2_2 + e3_2
    if MAX_BLOCKS > 4:
        s_e0 = s_e0 + e4_0 + e5_0 + e6_0 + e7_0
        s_e1 = s_e1 + e4_1 + e5_1 + e6_1 + e7_1
        s_e2 = s_e2 + e4_2 + e5_2 + e6_2 + e7_2
    inv0, inv1, inv2 = 1.0 / s_e0, 1.0 / s_e1, 1.0 / s_e2

    wp0, wp1, wp2 = ep0 * inv0, ep1 * inv1, ep2 * inv2
    w0_0, w0_1, w0_2 = e0_0 * inv0, e0_1 * inv1, e0_2 * inv2
    w1_0, w1_1, w1_2 = e1_0 * inv0, e1_1 * inv1, e1_2 * inv2
    w2_0, w2_1, w2_2 = (e2_0 * inv0, e2_1 * inv1, e2_2 * inv2) if MAX_BLOCKS > 2 else (z_s, z_s, z_s)
    w3_0, w3_1, w3_2 = (e3_0 * inv0, e3_1 * inv1, e3_2 * inv2) if MAX_BLOCKS > 3 else (z_s, z_s, z_s)
    w4_0, w4_1, w4_2 = (e4_0 * inv0, e4_1 * inv1, e4_2 * inv2) if MAX_BLOCKS > 4 else (z_s, z_s, z_s)
    w5_0, w5_1, w5_2 = (e5_0 * inv0, e5_1 * inv1, e5_2 * inv2) if MAX_BLOCKS > 5 else (z_s, z_s, z_s)
    w6_0, w6_1, w6_2 = (e6_0 * inv0, e6_1 * inv1, e6_2 * inv2) if MAX_BLOCKS > 6 else (z_s, z_s, z_s)
    w7_0, w7_1, w7_2 = (e7_0 * inv0, e7_1 * inv1, e7_2 * inv2) if MAX_BLOCKS > 7 else (z_s, z_s, z_s)

    if SAVE_STATS:
        s_base = row * total_states
        tl.store(rstd_ptr + s_base + num_blocks, rstd_p)
        tl.store(logits_ptr + (s_base + num_blocks) * 3 + 0, lp0)
        tl.store(logits_ptr + (s_base + num_blocks) * 3 + 1, lp1)
        tl.store(logits_ptr + (s_base + num_blocks) * 3 + 2, lp2)
        tl.store(weights_ptr + (s_base + num_blocks) * 3 + 0, wp0)
        tl.store(weights_ptr + (s_base + num_blocks) * 3 + 1, wp1)
        tl.store(weights_ptr + (s_base + num_blocks) * 3 + 2, wp2)
        if num_blocks > 0:
            tl.store(rstd_ptr + s_base + 0, rstd0)
            tl.store(logits_ptr + (s_base + 0) * 3 + 0, l0_0)
            tl.store(logits_ptr + (s_base + 0) * 3 + 1, l0_1)
            tl.store(logits_ptr + (s_base + 0) * 3 + 2, l0_2)
            tl.store(weights_ptr + (s_base + 0) * 3 + 0, w0_0)
            tl.store(weights_ptr + (s_base + 0) * 3 + 1, w0_1)
            tl.store(weights_ptr + (s_base + 0) * 3 + 2, w0_2)
        if num_blocks > 1:
            tl.store(rstd_ptr + s_base + 1, rstd1)
            tl.store(logits_ptr + (s_base + 1) * 3 + 0, l1_0)
            tl.store(logits_ptr + (s_base + 1) * 3 + 1, l1_1)
            tl.store(logits_ptr + (s_base + 1) * 3 + 2, l1_2)
            tl.store(weights_ptr + (s_base + 1) * 3 + 0, w1_0)
            tl.store(weights_ptr + (s_base + 1) * 3 + 1, w1_1)
            tl.store(weights_ptr + (s_base + 1) * 3 + 2, w1_2)
        if MAX_BLOCKS > 2:
            if num_blocks > 2:
                tl.store(rstd_ptr + s_base + 2, rstd2)
                tl.store(logits_ptr + (s_base + 2) * 3 + 0, l2_0)
                tl.store(logits_ptr + (s_base + 2) * 3 + 1, l2_1)
                tl.store(logits_ptr + (s_base + 2) * 3 + 2, l2_2)
                tl.store(weights_ptr + (s_base + 2) * 3 + 0, w2_0)
                tl.store(weights_ptr + (s_base + 2) * 3 + 1, w2_1)
                tl.store(weights_ptr + (s_base + 2) * 3 + 2, w2_2)
            if num_blocks > 3:
                tl.store(rstd_ptr + s_base + 3, rstd3)
                tl.store(logits_ptr + (s_base + 3) * 3 + 0, l3_0)
                tl.store(logits_ptr + (s_base + 3) * 3 + 1, l3_1)
                tl.store(logits_ptr + (s_base + 3) * 3 + 2, l3_2)
                tl.store(weights_ptr + (s_base + 3) * 3 + 0, w3_0)
                tl.store(weights_ptr + (s_base + 3) * 3 + 1, w3_1)
                tl.store(weights_ptr + (s_base + 3) * 3 + 2, w3_2)
        if MAX_BLOCKS > 4:
            if num_blocks > 4:
                tl.store(rstd_ptr + s_base + 4, rstd4)
                tl.store(logits_ptr + (s_base + 4) * 3 + 0, l4_0)
                tl.store(logits_ptr + (s_base + 4) * 3 + 1, l4_1)
                tl.store(logits_ptr + (s_base + 4) * 3 + 2, l4_2)
                tl.store(weights_ptr + (s_base + 4) * 3 + 0, w4_0)
                tl.store(weights_ptr + (s_base + 4) * 3 + 1, w4_1)
                tl.store(weights_ptr + (s_base + 4) * 3 + 2, w4_2)
            if num_blocks > 5:
                tl.store(rstd_ptr + s_base + 5, rstd5)
                tl.store(logits_ptr + (s_base + 5) * 3 + 0, l5_0)
                tl.store(logits_ptr + (s_base + 5) * 3 + 1, l5_1)
                tl.store(logits_ptr + (s_base + 5) * 3 + 2, l5_2)
                tl.store(weights_ptr + (s_base + 5) * 3 + 0, w5_0)
                tl.store(weights_ptr + (s_base + 5) * 3 + 1, w5_1)
                tl.store(weights_ptr + (s_base + 5) * 3 + 2, w5_2)
            if num_blocks > 6:
                tl.store(rstd_ptr + s_base + 6, rstd6)
                tl.store(logits_ptr + (s_base + 6) * 3 + 0, l6_0)
                tl.store(logits_ptr + (s_base + 6) * 3 + 1, l6_1)
                tl.store(logits_ptr + (s_base + 6) * 3 + 2, l6_2)
                tl.store(weights_ptr + (s_base + 6) * 3 + 0, w6_0)
                tl.store(weights_ptr + (s_base + 6) * 3 + 1, w6_1)
                tl.store(weights_ptr + (s_base + 6) * 3 + 2, w6_2)
            if num_blocks > 7:
                tl.store(rstd_ptr + s_base + 7, rstd7)
                tl.store(logits_ptr + (s_base + 7) * 3 + 0, l7_0)
                tl.store(logits_ptr + (s_base + 7) * 3 + 1, l7_1)
                tl.store(logits_ptr + (s_base + 7) * 3 + 2, l7_2)
                tl.store(weights_ptr + (s_base + 7) * 3 + 0, w7_0)
                tl.store(weights_ptr + (s_base + 7) * 3 + 1, w7_1)
                tl.store(weights_ptr + (s_base + 7) * 3 + 2, w7_2)

    cp0, cp1, cp2 = wp0 * rstd_p, wp1 * rstd_p, wp2 * rstd_p
    c0_0, c0_1, c0_2 = w0_0 * rstd0, w0_1 * rstd0, w0_2 * rstd0
    c1_0, c1_1, c1_2 = w1_0 * rstd1, w1_1 * rstd1, w1_2 * rstd1
    c2_0, c2_1, c2_2 = (w2_0 * rstd2, w2_1 * rstd2, w2_2 * rstd2) if MAX_BLOCKS > 2 else (z_s, z_s, z_s)
    c3_0, c3_1, c3_2 = (w3_0 * rstd3, w3_1 * rstd3, w3_2 * rstd3) if MAX_BLOCKS > 3 else (z_s, z_s, z_s)
    c4_0, c4_1, c4_2 = (w4_0 * rstd4, w4_1 * rstd4, w4_2 * rstd4) if MAX_BLOCKS > 4 else (z_s, z_s, z_s)
    c5_0, c5_1, c5_2 = (w5_0 * rstd5, w5_1 * rstd5, w5_2 * rstd5) if MAX_BLOCKS > 5 else (z_s, z_s, z_s)
    c6_0, c6_1, c6_2 = (w6_0 * rstd6, w6_1 * rstd6, w6_2 * rstd6) if MAX_BLOCKS > 6 else (z_s, z_s, z_s)
    c7_0, c7_1, c7_2 = (w7_0 * rstd7, w7_1 * rstd7, w7_2 * rstd7) if MAX_BLOCKS > 7 else (z_s, z_s, z_s)

    if SPLIT_PASS2:
        # 2-pass output for hidden = BLOCK_H + BLOCK_H1 (e.g. 4608 = 4096 + 512): holds y0..y2 in registers to fuse
        # RMSNorm into Pass 2 and cut HBM traffic by 30% (no Pass 3 reload).
        cols0 = tl.arange(0, BLOCK_H)
        cols1 = BLOCK_H + tl.arange(0, BLOCK_H1)
        xp0 = tl.load(partial_ptr + p_off + cols0, eviction_policy="evict_first").to(tl.float32)
        y0_0, y1_0, y2_0 = cp0 * xp0, cp1 * xp0, cp2 * xp0
        xp1 = tl.load(partial_ptr + p_off + cols1, eviction_policy="evict_first").to(tl.float32)
        y0_1, y1_1, y2_1 = cp0 * xp1, cp1 * xp1, cp2 * xp1
        if num_blocks > 0:
            x0 = tl.load(b0_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
            y0_0 += c0_0 * x0
            y1_0 += c0_1 * x0
            y2_0 += c0_2 * x0
            x1 = tl.load(b0_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
            y0_1 += c0_0 * x1
            y1_1 += c0_1 * x1
            y2_1 += c0_2 * x1
        if num_blocks > 1:
            x0 = tl.load(b1_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
            y0_0 += c1_0 * x0
            y1_0 += c1_1 * x0
            y2_0 += c1_2 * x0
            x1 = tl.load(b1_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
            y0_1 += c1_0 * x1
            y1_1 += c1_1 * x1
            y2_1 += c1_2 * x1
        if MAX_BLOCKS > 2:
            if num_blocks > 2:
                x0 = tl.load(b2_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                y0_0 += c2_0 * x0
                y1_0 += c2_1 * x0
                y2_0 += c2_2 * x0
                x1 = tl.load(b2_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                y0_1 += c2_0 * x1
                y1_1 += c2_1 * x1
                y2_1 += c2_2 * x1
            if num_blocks > 3:
                x0 = tl.load(b3_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                y0_0 += c3_0 * x0
                y1_0 += c3_1 * x0
                y2_0 += c3_2 * x0
                x1 = tl.load(b3_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                y0_1 += c3_0 * x1
                y1_1 += c3_1 * x1
                y2_1 += c3_2 * x1
        if MAX_BLOCKS > 4:
            if num_blocks > 4:
                x0 = tl.load(b4_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                y0_0 += c4_0 * x0
                y1_0 += c4_1 * x0
                y2_0 += c4_2 * x0
                x1 = tl.load(b4_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                y0_1 += c4_0 * x1
                y1_1 += c4_1 * x1
                y2_1 += c4_2 * x1
            if num_blocks > 5:
                x0 = tl.load(b5_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                y0_0 += c5_0 * x0
                y1_0 += c5_1 * x0
                y2_0 += c5_2 * x0
                x1 = tl.load(b5_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                y0_1 += c5_0 * x1
                y1_1 += c5_1 * x1
                y2_1 += c5_2 * x1
            if num_blocks > 6:
                x0 = tl.load(b6_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                y0_0 += c6_0 * x0
                y1_0 += c6_1 * x0
                y2_0 += c6_2 * x0
                x1 = tl.load(b6_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                y0_1 += c6_0 * x1
                y1_1 += c6_1 * x1
                y2_1 += c6_2 * x1
            if num_blocks > 7:
                x0 = tl.load(b7_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                y0_0 += c7_0 * x0
                y1_0 += c7_1 * x0
                y2_0 += c7_2 * x0
                x1 = tl.load(b7_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                y0_1 += c7_0 * x1
                y1_1 += c7_1 * x1
                y2_1 += c7_2 * x1
        if FUSE_RMS_NORM:
            sq0_0, sq1_0 = tl.split(tl.sum(tl.join(y0_0 * y0_0, y1_0 * y1_0), axis=0))
            sq2_0 = tl.sum(y2_0 * y2_0, axis=0)
            sq0_1, sq1_1 = tl.split(tl.sum(tl.join(y0_1 * y0_1, y1_1 * y1_1), axis=0))
            sq2_1 = tl.sum(y2_1 * y2_1, axis=0)
            or0 = tl.rsqrt((sq0_0 + sq0_1) * inv_h + norm_eps)
            or1 = tl.rsqrt((sq1_0 + sq1_1) * inv_h + norm_eps)
            or2 = tl.rsqrt((sq2_0 + sq2_1) * inv_h + norm_eps)
            if SAVE_STATS:
                tl.store(out_rstd_ptr + row * 3 + 0, or0)
                tl.store(out_rstd_ptr + row * 3 + 1, or1)
                tl.store(out_rstd_ptr + row * 3 + 2, or2)
            q_stride = num_rows.to(tl.int64) * hidden
            o0_off = p_off
            o1_off = q_stride + p_off
            o2_off = 2 * q_stride + p_off
            tl.store(
                out_ptr + o0_off + cols0,
                (y0_0 * or0 * tl.load(norm_w_ptr + cols0).to(tl.float32)).to(out_ptr.dtype.element_ty),
            )
            tl.store(
                out_ptr + o0_off + cols1,
                (y0_1 * or0 * tl.load(norm_w_ptr + cols1).to(tl.float32)).to(out_ptr.dtype.element_ty),
            )
            tl.store(
                out_ptr + o1_off + cols0,
                (y1_0 * or1 * tl.load(norm_w_ptr + hidden + cols0).to(tl.float32)).to(out_ptr.dtype.element_ty),
            )
            tl.store(
                out_ptr + o1_off + cols1,
                (y1_1 * or1 * tl.load(norm_w_ptr + hidden + cols1).to(tl.float32)).to(out_ptr.dtype.element_ty),
            )
            tl.store(
                out_ptr + o2_off + cols0,
                (y2_0 * or2 * tl.load(norm_w_ptr + 2 * hidden + cols0).to(tl.float32)).to(out_ptr.dtype.element_ty),
            )
            tl.store(
                out_ptr + o2_off + cols1,
                (y2_1 * or2 * tl.load(norm_w_ptr + 2 * hidden + cols1).to(tl.float32)).to(out_ptr.dtype.element_ty),
            )
        else:
            o0_off = 3 * p_off
            o1_off = o0_off + hidden
            o2_off = o0_off + 2 * hidden
            tl.store(out_ptr + o0_off + cols0, y0_0.to(out_ptr.dtype.element_ty))
            tl.store(out_ptr + o0_off + cols1, y0_1.to(out_ptr.dtype.element_ty))
            tl.store(out_ptr + o1_off + cols0, y1_0.to(out_ptr.dtype.element_ty))
            tl.store(out_ptr + o1_off + cols1, y1_1.to(out_ptr.dtype.element_ty))
            tl.store(out_ptr + o2_off + cols0, y2_0.to(out_ptr.dtype.element_ty))
            tl.store(out_ptr + o2_off + cols1, y2_1.to(out_ptr.dtype.element_ty))
        return

    offs = tl.arange(0, TILE_H)
    if FUSE_RMS_NORM:
        sq0_v = tl.zeros((TILE_H,), dtype=tl.float32)
        sq1_v = tl.zeros((TILE_H,), dtype=tl.float32)
        sq2_v = tl.zeros((TILE_H,), dtype=tl.float32)
        for start in range(0, hidden, TILE_H):
            cols = start + offs
            xp = tl.load(partial_ptr + p_off + cols).to(tl.float32)
            y0, y1, y2 = cp0 * xp, cp1 * xp, cp2 * xp
            if num_blocks > 0:
                x = tl.load(b0_ptr + b_off + cols).to(tl.float32)
                y0 += c0_0 * x
                y1 += c0_1 * x
                y2 += c0_2 * x
            if num_blocks > 1:
                x = tl.load(b1_ptr + b_off + cols).to(tl.float32)
                y0 += c1_0 * x
                y1 += c1_1 * x
                y2 += c1_2 * x
            if MAX_BLOCKS > 2:
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols).to(tl.float32)
                    y0 += c2_0 * x
                    y1 += c2_1 * x
                    y2 += c2_2 * x
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols).to(tl.float32)
                    y0 += c3_0 * x
                    y1 += c3_1 * x
                    y2 += c3_2 * x
            if MAX_BLOCKS > 4:
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols).to(tl.float32)
                    y0 += c4_0 * x
                    y1 += c4_1 * x
                    y2 += c4_2 * x
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols).to(tl.float32)
                    y0 += c5_0 * x
                    y1 += c5_1 * x
                    y2 += c5_2 * x
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols).to(tl.float32)
                    y0 += c6_0 * x
                    y1 += c6_1 * x
                    y2 += c6_2 * x
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols).to(tl.float32)
                    y0 += c7_0 * x
                    y1 += c7_1 * x
                    y2 += c7_2 * x
            sq0_v += y0 * y0
            sq1_v += y1 * y1
            sq2_v += y2 * y2
        or0 = tl.rsqrt(tl.sum(sq0_v, axis=0) * inv_h + norm_eps)
        or1 = tl.rsqrt(tl.sum(sq1_v, axis=0) * inv_h + norm_eps)
        or2 = tl.rsqrt(tl.sum(sq2_v, axis=0) * inv_h + norm_eps)
        if SAVE_STATS:
            tl.store(out_rstd_ptr + row * 3 + 0, or0)
            tl.store(out_rstd_ptr + row * 3 + 1, or1)
            tl.store(out_rstd_ptr + row * 3 + 2, or2)
        q_stride = num_rows.to(tl.int64) * hidden
        o0_off = p_off
        o1_off = q_stride + p_off
        o2_off = 2 * q_stride + p_off
        for start in range(0, hidden, TILE_H):
            cols = start + offs
            xp = tl.load(partial_ptr + p_off + cols, eviction_policy="evict_first").to(tl.float32)
            y0, y1, y2 = cp0 * xp, cp1 * xp, cp2 * xp
            if num_blocks > 0:
                x = tl.load(b0_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                y0 += c0_0 * x
                y1 += c0_1 * x
                y2 += c0_2 * x
            if num_blocks > 1:
                x = tl.load(b1_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                y0 += c1_0 * x
                y1 += c1_1 * x
                y2 += c1_2 * x
            if MAX_BLOCKS > 2:
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y0 += c2_0 * x
                    y1 += c2_1 * x
                    y2 += c2_2 * x
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y0 += c3_0 * x
                    y1 += c3_1 * x
                    y2 += c3_2 * x
            if MAX_BLOCKS > 4:
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y0 += c4_0 * x
                    y1 += c4_1 * x
                    y2 += c4_2 * x
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y0 += c5_0 * x
                    y1 += c5_1 * x
                    y2 += c5_2 * x
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y0 += c6_0 * x
                    y1 += c6_1 * x
                    y2 += c6_2 * x
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y0 += c7_0 * x
                    y1 += c7_1 * x
                    y2 += c7_2 * x
            tl.store(
                out_ptr + o0_off + cols,
                (y0 * or0 * tl.load(norm_w_ptr + cols).to(tl.float32)).to(out_ptr.dtype.element_ty),
            )
            tl.store(
                out_ptr + o1_off + cols,
                (y1 * or1 * tl.load(norm_w_ptr + hidden + cols).to(tl.float32)).to(out_ptr.dtype.element_ty),
            )
            tl.store(
                out_ptr + o2_off + cols,
                (y2 * or2 * tl.load(norm_w_ptr + 2 * hidden + cols).to(tl.float32)).to(out_ptr.dtype.element_ty),
            )
    else:
        o0_off = 3 * p_off
        o1_off = o0_off + hidden
        o2_off = o0_off + 2 * hidden
        for start in range(0, hidden, TILE_H):
            cols = start + offs
            xp = tl.load(partial_ptr + p_off + cols, eviction_policy="evict_first").to(tl.float32)
            y0, y1, y2 = cp0 * xp, cp1 * xp, cp2 * xp
            if num_blocks > 0:
                x = tl.load(b0_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                y0 += c0_0 * x
                y1 += c0_1 * x
                y2 += c0_2 * x
            if num_blocks > 1:
                x = tl.load(b1_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                y0 += c1_0 * x
                y1 += c1_1 * x
                y2 += c1_2 * x
            if MAX_BLOCKS > 2:
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y0 += c2_0 * x
                    y1 += c2_1 * x
                    y2 += c2_2 * x
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y0 += c3_0 * x
                    y1 += c3_1 * x
                    y2 += c3_2 * x
            if MAX_BLOCKS > 4:
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y0 += c4_0 * x
                    y1 += c4_1 * x
                    y2 += c4_2 * x
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y0 += c5_0 * x
                    y1 += c5_1 * x
                    y2 += c5_2 * x
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y0 += c6_0 * x
                    y1 += c6_1 * x
                    y2 += c6_2 * x
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y0 += c7_0 * x
                    y1 += c7_1 * x
                    y2 += c7_2 * x
            tl.store(out_ptr + o0_off + cols, y0.to(out_ptr.dtype.element_ty))
            tl.store(out_ptr + o1_off + cols, y1.to(out_ptr.dtype.element_ty))
            tl.store(out_ptr + o2_off + cols, y2.to(out_ptr.dtype.element_ty))


@triton.jit
def _bwd_reduce_3q_block(g0, g1, g2, y0, y1, y2, x):
    """Fuse the six per-block Pass-1 dot-products for ``NUM_Q == 3`` into two ``tl.sum`` reductions."""
    sp0, sp1 = tl.split(tl.sum(tl.join(tl.join(g0 * x, g1 * x), tl.join(g2 * x, y0 * x)), axis=0))
    dg0, dg1 = tl.split(sp0)
    dg2, dy0 = tl.split(sp1)
    dy1, dy2 = tl.split(tl.sum(tl.join(y1 * x, y2 * x), axis=0))
    return dg0, dg1, dg2, dy0, dy1, dy2


@triton.jit(do_not_specialize=["num_rows", "num_blocks", "block_row_stride", "write_mask"])
def _residual_tiled_bwd_kernel(
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    b4_ptr,
    b5_ptr,
    b6_ptr,
    b7_ptr,
    partial_ptr,
    queries_ptr,
    norm_w_ptr,
    grad_out_ptr,
    rstd_ptr,
    logits_ptr,
    weights_ptr,
    out_rstd_ptr,
    da_ptr,
    dnw_ptr,
    dx0_ptr,
    dx1_ptr,
    dx2_ptr,
    dx3_ptr,
    dx4_ptr,
    dx5_ptr,
    dx6_ptr,
    dx7_ptr,
    dx_partial_ptr,
    skip_dxp_ptr,
    num_rows,
    num_blocks,
    block_row_stride,
    write_mask,
    hidden,
    scale,
    FUSE_RMS_NORM: tl.constexpr,
    HAS_SKIP_DXP: tl.constexpr,
    ACCUM_DX_BLOCKS: tl.constexpr,
    SAVE_DA: tl.constexpr,
    SAVE_DNW: tl.constexpr,
    NUM_Q: tl.constexpr,
    TILE_H: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    HOIST_ACC: tl.constexpr = False,
):
    """Roofline 2-pass tiled backward for ``NUM_Q in (1, 3)`` with ``hidden % TILE_H == 0`` (zero ``stats_ptr``)."""
    row = tl.program_id(0).to(tl.int64)
    b_off = row * block_row_stride
    p_off = row * hidden
    total_states = num_blocks + 1
    s_base = row * total_states
    inv_h = 1.0 / hidden
    z_s = tl.full([], 0.0, tl.float32)
    offs = tl.arange(0, TILE_H)

    rstd_p = tl.load(rstd_ptr + s_base + num_blocks)
    rstd0 = tl.load(rstd_ptr + s_base + 0, mask=num_blocks > 0, other=0.0)
    rstd1 = tl.load(rstd_ptr + s_base + 1, mask=num_blocks > 1, other=0.0) if MAX_BLOCKS > 1 else z_s
    rstd2 = tl.load(rstd_ptr + s_base + 2, mask=num_blocks > 2, other=0.0) if MAX_BLOCKS > 2 else z_s
    rstd3 = tl.load(rstd_ptr + s_base + 3, mask=num_blocks > 3, other=0.0) if MAX_BLOCKS > 3 else z_s
    rstd4 = tl.load(rstd_ptr + s_base + 4, mask=num_blocks > 4, other=0.0) if MAX_BLOCKS > 4 else z_s
    rstd5 = tl.load(rstd_ptr + s_base + 5, mask=num_blocks > 5, other=0.0) if MAX_BLOCKS > 5 else z_s
    rstd6 = tl.load(rstd_ptr + s_base + 6, mask=num_blocks > 6, other=0.0) if MAX_BLOCKS > 6 else z_s
    rstd7 = tl.load(rstd_ptr + s_base + 7, mask=num_blocks > 7, other=0.0) if MAX_BLOCKS > 7 else z_s

    if NUM_Q == 1:
        wp = tl.load(weights_ptr + s_base + num_blocks)
        w0 = tl.load(weights_ptr + s_base + 0, mask=num_blocks > 0, other=0.0)
        w1 = tl.load(weights_ptr + s_base + 1, mask=num_blocks > 1, other=0.0) if MAX_BLOCKS > 1 else z_s
        w2 = tl.load(weights_ptr + s_base + 2, mask=num_blocks > 2, other=0.0) if MAX_BLOCKS > 2 else z_s
        w3 = tl.load(weights_ptr + s_base + 3, mask=num_blocks > 3, other=0.0) if MAX_BLOCKS > 3 else z_s
        w4 = tl.load(weights_ptr + s_base + 4, mask=num_blocks > 4, other=0.0) if MAX_BLOCKS > 4 else z_s
        w5 = tl.load(weights_ptr + s_base + 5, mask=num_blocks > 5, other=0.0) if MAX_BLOCKS > 5 else z_s
        w6 = tl.load(weights_ptr + s_base + 6, mask=num_blocks > 6, other=0.0) if MAX_BLOCKS > 6 else z_s
        w7 = tl.load(weights_ptr + s_base + 7, mask=num_blocks > 7, other=0.0) if MAX_BLOCKS > 7 else z_s

        cp = wp * rstd_p
        c0 = w0 * rstd0
        c1 = w1 * rstd1 if MAX_BLOCKS > 1 else z_s
        c2 = w2 * rstd2 if MAX_BLOCKS > 2 else z_s
        c3 = w3 * rstd3 if MAX_BLOCKS > 3 else z_s
        c4 = w4 * rstd4 if MAX_BLOCKS > 4 else z_s
        c5 = w5 * rstd5 if MAX_BLOCKS > 5 else z_s
        c6 = w6 * rstd6 if MAX_BLOCKS > 6 else z_s
        c7 = w7 * rstd7 if MAX_BLOCKS > 7 else z_s

        gxp = z_s
        gx0 = z_s
        gx1 = z_s
        gx2 = z_s
        gx3 = z_s
        gx4 = z_s
        gx5 = z_s
        gx6 = z_s
        gx7 = z_s

        if FUSE_RMS_NORM:
            out_rstd = tl.load(out_rstd_ptr + row)
            acc_gy = tl.zeros((TILE_H,), dtype=tl.float32)
            acc_gxp = tl.zeros((TILE_H,), dtype=tl.float32)
            acc_yxp = tl.zeros((TILE_H,), dtype=tl.float32)
            if HOIST_ACC or MAX_BLOCKS == 1:
                acc_gx0 = tl.zeros((TILE_H,), dtype=tl.float32)
                acc_yx0 = tl.zeros((TILE_H,), dtype=tl.float32)
                if MAX_BLOCKS > 1:
                    acc_gx1 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_yx1 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_gx2 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_yx2 = tl.zeros((TILE_H,), dtype=tl.float32)
                if MAX_BLOCKS > 3:
                    acc_gx3 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_yx3 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_gx4 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_yx4 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_gx5 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_yx5 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_gx6 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_yx6 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_gx7 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_yx7 = tl.zeros((TILE_H,), dtype=tl.float32)
            yx0 = z_s
            yx1 = z_s
            yx2 = z_s
            yx3 = z_s
            yx4 = z_s
            yx5 = z_s
            yx6 = z_s
            yx7 = z_s
            slot = row & _DNW_STRIPE_MASK
            for start in range(0, hidden, TILE_H):
                cols = start + offs
                xp = tl.load(partial_ptr + p_off + cols).to(tl.float32)
                y = cp * xp
                # Cache block tiles in native dtype (2 VGPRs/block at TILE_H=128, 1w) to avoid reloading per tile.
                x0_raw = tl.zeros((TILE_H,), dtype=b0_ptr.dtype.element_ty)
                if num_blocks > 0:
                    x0_raw = tl.load(b0_ptr + b_off + cols)
                    y += c0 * x0_raw.to(tl.float32)
                if MAX_BLOCKS > 1:
                    x1_raw = tl.zeros((TILE_H,), dtype=b1_ptr.dtype.element_ty)
                    x2_raw = tl.zeros((TILE_H,), dtype=b2_ptr.dtype.element_ty)
                    if num_blocks > 1:
                        x1_raw = tl.load(b1_ptr + b_off + cols)
                        y += c1 * x1_raw.to(tl.float32)
                    if num_blocks > 2:
                        x2_raw = tl.load(b2_ptr + b_off + cols)
                        y += c2 * x2_raw.to(tl.float32)
                if MAX_BLOCKS > 3:
                    x3_raw = tl.zeros((TILE_H,), dtype=b3_ptr.dtype.element_ty)
                    x4_raw = tl.zeros((TILE_H,), dtype=b4_ptr.dtype.element_ty)
                    x5_raw = tl.zeros((TILE_H,), dtype=b5_ptr.dtype.element_ty)
                    x6_raw = tl.zeros((TILE_H,), dtype=b6_ptr.dtype.element_ty)
                    x7_raw = tl.zeros((TILE_H,), dtype=b7_ptr.dtype.element_ty)
                    if num_blocks > 3:
                        x3_raw = tl.load(b3_ptr + b_off + cols)
                        y += c3 * x3_raw.to(tl.float32)
                    if num_blocks > 4:
                        x4_raw = tl.load(b4_ptr + b_off + cols)
                        y += c4 * x4_raw.to(tl.float32)
                    if num_blocks > 5:
                        x5_raw = tl.load(b5_ptr + b_off + cols)
                        y += c5 * x5_raw.to(tl.float32)
                    if num_blocks > 6:
                        x6_raw = tl.load(b6_ptr + b_off + cols)
                        y += c6 * x6_raw.to(tl.float32)
                    if num_blocks > 7:
                        x7_raw = tl.load(b7_ptr + b_off + cols)
                        y += c7 * x7_raw.to(tl.float32)
                dz = tl.load(grad_out_ptr + p_off + cols).to(tl.float32)
                nw = tl.load(norm_w_ptr + cols).to(tl.float32)
                g = dz * nw
                if SAVE_DNW:
                    tl.atomic_add(dnw_ptr + slot * hidden + cols, dz * y * out_rstd)
                acc_gy += g * y
                acc_gxp += g * xp
                acc_yxp += y * xp
                if MAX_BLOCKS == 1:
                    if num_blocks > 0:
                        x = x0_raw.to(tl.float32)
                        acc_gx0 += g * x
                        acc_yx0 += y * x
                elif HOIST_ACC:
                    if num_blocks > 0:
                        x = x0_raw.to(tl.float32)
                        acc_gx0 += g * x
                        acc_yx0 += y * x
                    if num_blocks > 1:
                        x = x1_raw.to(tl.float32)
                        acc_gx1 += g * x
                        acc_yx1 += y * x
                    if num_blocks > 2:
                        x = x2_raw.to(tl.float32)
                        acc_gx2 += g * x
                        acc_yx2 += y * x
                    if MAX_BLOCKS > 3:
                        if num_blocks > 3:
                            x = x3_raw.to(tl.float32)
                            acc_gx3 += g * x
                            acc_yx3 += y * x
                        if num_blocks > 4:
                            x = x4_raw.to(tl.float32)
                            acc_gx4 += g * x
                            acc_yx4 += y * x
                        if num_blocks > 5:
                            x = x5_raw.to(tl.float32)
                            acc_gx5 += g * x
                            acc_yx5 += y * x
                        if num_blocks > 6:
                            x = x6_raw.to(tl.float32)
                            acc_gx6 += g * x
                            acc_yx6 += y * x
                        if num_blocks > 7:
                            x = x7_raw.to(tl.float32)
                            acc_gx7 += g * x
                            acc_yx7 += y * x
                else:
                    if num_blocks > 0:
                        x = x0_raw.to(tl.float32)
                        dg, dyx = tl.split(tl.sum(tl.join(g * x, y * x), axis=0))
                        gx0 += dg
                        yx0 += dyx
                    if num_blocks > 1:
                        x = x1_raw.to(tl.float32)
                        dg, dyx = tl.split(tl.sum(tl.join(g * x, y * x), axis=0))
                        gx1 += dg
                        yx1 += dyx
                    if num_blocks > 2:
                        x = x2_raw.to(tl.float32)
                        dg, dyx = tl.split(tl.sum(tl.join(g * x, y * x), axis=0))
                        gx2 += dg
                        yx2 += dyx
                    if MAX_BLOCKS > 3:
                        if num_blocks > 3:
                            x = x3_raw.to(tl.float32)
                            dg, dyx = tl.split(tl.sum(tl.join(g * x, y * x), axis=0))
                            gx3 += dg
                            yx3 += dyx
                        if num_blocks > 4:
                            x = x4_raw.to(tl.float32)
                            dg, dyx = tl.split(tl.sum(tl.join(g * x, y * x), axis=0))
                            gx4 += dg
                            yx4 += dyx
                        if num_blocks > 5:
                            x = x5_raw.to(tl.float32)
                            dg, dyx = tl.split(tl.sum(tl.join(g * x, y * x), axis=0))
                            gx5 += dg
                            yx5 += dyx
                        if num_blocks > 6:
                            x = x6_raw.to(tl.float32)
                            dg, dyx = tl.split(tl.sum(tl.join(g * x, y * x), axis=0))
                            gx6 += dg
                            yx6 += dyx
                        if num_blocks > 7:
                            x = x7_raw.to(tl.float32)
                            dg, dyx = tl.split(tl.sum(tl.join(g * x, y * x), axis=0))
                            gx7 += dg
                            yx7 += dyx
            if HOIST_ACC or MAX_BLOCKS == 1:
                sp_a, sp_b = tl.split(tl.sum(tl.join(tl.join(acc_gy, acc_gxp), tl.join(acc_yxp, acc_gx0)), axis=0))
                gy_dot, gxp = tl.split(sp_a)
                yxp, gx0 = tl.split(sp_b)
                if MAX_BLOCKS == 1:
                    yx0 = tl.sum(acc_yx0, axis=0)
                else:
                    sp0, sp1 = tl.split(tl.sum(tl.join(tl.join(acc_yx0, acc_gx1), tl.join(acc_yx1, acc_gx2)), axis=0))
                    yx0, gx1 = tl.split(sp0)
                    yx1, gx2 = tl.split(sp1)
                    if MAX_BLOCKS <= 3:
                        yx2 = tl.sum(acc_yx2, axis=0)
                    else:
                        sp2, sp3 = tl.split(
                            tl.sum(tl.join(tl.join(acc_yx2, acc_gx3), tl.join(acc_yx3, acc_gx4)), axis=0)
                        )
                        yx2, gx3 = tl.split(sp2)
                        yx3, gx4 = tl.split(sp3)
                        sp4, sp5 = tl.split(
                            tl.sum(tl.join(tl.join(acc_yx4, acc_gx5), tl.join(acc_yx5, acc_gx6)), axis=0)
                        )
                        yx4, gx5 = tl.split(sp4)
                        yx5, gx6 = tl.split(sp5)
                        sp6, sp7 = tl.split(
                            tl.sum(tl.join(tl.join(acc_yx6, acc_gx7), tl.join(acc_yx7, acc_yx7)), axis=0)
                        )
                        yx6, gx7 = tl.split(sp6)
                        yx7, _ = tl.split(sp7)
            else:
                gy_dot = tl.sum(acc_gy, axis=0)
                gxp, yxp = tl.split(tl.sum(tl.join(acc_gxp, acc_yxp), axis=0))
            c_norm = gy_dot * inv_h * out_rstd * out_rstd
            s_norm = out_rstd * c_norm
            dwp = (out_rstd * gxp - s_norm * yxp) * rstd_p
            dw0 = (out_rstd * gx0 - s_norm * yx0) * rstd0
            dw1 = (out_rstd * gx1 - s_norm * yx1) * rstd1 if MAX_BLOCKS > 1 else z_s
            dw2 = (out_rstd * gx2 - s_norm * yx2) * rstd2 if MAX_BLOCKS > 2 else z_s
            dw3 = (out_rstd * gx3 - s_norm * yx3) * rstd3 if MAX_BLOCKS > 3 else z_s
            dw4 = (out_rstd * gx4 - s_norm * yx4) * rstd4 if MAX_BLOCKS > 4 else z_s
            dw5 = (out_rstd * gx5 - s_norm * yx5) * rstd5 if MAX_BLOCKS > 5 else z_s
            dw6 = (out_rstd * gx6 - s_norm * yx6) * rstd6 if MAX_BLOCKS > 6 else z_s
            dw7 = (out_rstd * gx7 - s_norm * yx7) * rstd7 if MAX_BLOCKS > 7 else z_s
        else:
            acc_gxp = tl.zeros((TILE_H,), dtype=tl.float32)
            if HOIST_ACC:
                acc_gx0 = tl.zeros((TILE_H,), dtype=tl.float32)
                if MAX_BLOCKS > 1:
                    acc_gx1 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_gx2 = tl.zeros((TILE_H,), dtype=tl.float32)
                if MAX_BLOCKS > 3:
                    acc_gx3 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_gx4 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_gx5 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_gx6 = tl.zeros((TILE_H,), dtype=tl.float32)
                    acc_gx7 = tl.zeros((TILE_H,), dtype=tl.float32)
            for start in range(0, hidden, TILE_H):
                cols = start + offs
                dy = tl.load(grad_out_ptr + p_off + cols).to(tl.float32)
                acc_gxp += dy * tl.load(partial_ptr + p_off + cols).to(tl.float32)
                if HOIST_ACC:
                    if num_blocks > 0:
                        acc_gx0 += dy * tl.load(b0_ptr + b_off + cols).to(tl.float32)
                    if MAX_BLOCKS > 1:
                        if num_blocks > 1:
                            acc_gx1 += dy * tl.load(b1_ptr + b_off + cols).to(tl.float32)
                        if num_blocks > 2:
                            acc_gx2 += dy * tl.load(b2_ptr + b_off + cols).to(tl.float32)
                    if MAX_BLOCKS > 3:
                        if num_blocks > 3:
                            acc_gx3 += dy * tl.load(b3_ptr + b_off + cols).to(tl.float32)
                        if num_blocks > 4:
                            acc_gx4 += dy * tl.load(b4_ptr + b_off + cols).to(tl.float32)
                        if num_blocks > 5:
                            acc_gx5 += dy * tl.load(b5_ptr + b_off + cols).to(tl.float32)
                        if num_blocks > 6:
                            acc_gx6 += dy * tl.load(b6_ptr + b_off + cols).to(tl.float32)
                        if num_blocks > 7:
                            acc_gx7 += dy * tl.load(b7_ptr + b_off + cols).to(tl.float32)
                else:
                    if num_blocks > 0:
                        gx0 += tl.sum(dy * tl.load(b0_ptr + b_off + cols).to(tl.float32), axis=0)
                    if MAX_BLOCKS > 1:
                        if num_blocks > 1:
                            gx1 += tl.sum(dy * tl.load(b1_ptr + b_off + cols).to(tl.float32), axis=0)
                        if num_blocks > 2:
                            gx2 += tl.sum(dy * tl.load(b2_ptr + b_off + cols).to(tl.float32), axis=0)
                    if MAX_BLOCKS > 3:
                        if num_blocks > 3:
                            gx3 += tl.sum(dy * tl.load(b3_ptr + b_off + cols).to(tl.float32), axis=0)
                        if num_blocks > 4:
                            gx4 += tl.sum(dy * tl.load(b4_ptr + b_off + cols).to(tl.float32), axis=0)
                        if num_blocks > 5:
                            gx5 += tl.sum(dy * tl.load(b5_ptr + b_off + cols).to(tl.float32), axis=0)
                        if num_blocks > 6:
                            gx6 += tl.sum(dy * tl.load(b6_ptr + b_off + cols).to(tl.float32), axis=0)
                        if num_blocks > 7:
                            gx7 += tl.sum(dy * tl.load(b7_ptr + b_off + cols).to(tl.float32), axis=0)
            if HOIST_ACC:
                if MAX_BLOCKS == 1:
                    gxp, gx0 = tl.split(tl.sum(tl.join(acc_gxp, acc_gx0), axis=0))
                else:
                    sp0, sp1 = tl.split(tl.sum(tl.join(tl.join(acc_gxp, acc_gx0), tl.join(acc_gx1, acc_gx2)), axis=0))
                    gxp, gx0 = tl.split(sp0)
                    gx1, gx2 = tl.split(sp1)
                    if MAX_BLOCKS > 3:
                        sp2, sp3 = tl.split(
                            tl.sum(tl.join(tl.join(acc_gx3, acc_gx4), tl.join(acc_gx5, acc_gx6)), axis=0)
                        )
                        gx3, gx4 = tl.split(sp2)
                        gx5, gx6 = tl.split(sp3)
                        gx7 = tl.sum(acc_gx7, axis=0)
                dwp = gxp * rstd_p
            else:
                dwp = tl.sum(acc_gxp, axis=0) * rstd_p
            dw0 = gx0 * rstd0
            dw1 = gx1 * rstd1 if MAX_BLOCKS > 1 else z_s
            dw2 = gx2 * rstd2 if MAX_BLOCKS > 2 else z_s
            dw3 = gx3 * rstd3 if MAX_BLOCKS > 3 else z_s
            dw4 = gx4 * rstd4 if MAX_BLOCKS > 4 else z_s
            dw5 = gx5 * rstd5 if MAX_BLOCKS > 5 else z_s
            dw6 = gx6 * rstd6 if MAX_BLOCKS > 6 else z_s
            dw7 = gx7 * rstd7 if MAX_BLOCKS > 7 else z_s

        wdw_sum = wp * dwp + w0 * dw0
        if MAX_BLOCKS > 1:
            wdw_sum = wdw_sum + w1 * dw1 + w2 * dw2
        if MAX_BLOCKS > 3:
            wdw_sum = wdw_sum + w3 * dw3 + w4 * dw4 + w5 * dw5 + w6 * dw6 + w7 * dw7

        dap = wp * (dwp - wdw_sum)
        da0 = w0 * (dw0 - wdw_sum)
        da1 = w1 * (dw1 - wdw_sum) if MAX_BLOCKS > 1 else z_s
        da2 = w2 * (dw2 - wdw_sum) if MAX_BLOCKS > 2 else z_s
        da3 = w3 * (dw3 - wdw_sum) if MAX_BLOCKS > 3 else z_s
        da4 = w4 * (dw4 - wdw_sum) if MAX_BLOCKS > 4 else z_s
        da5 = w5 * (dw5 - wdw_sum) if MAX_BLOCKS > 5 else z_s
        da6 = w6 * (dw6 - wdw_sum) if MAX_BLOCKS > 6 else z_s
        da7 = w7 * (dw7 - wdw_sum) if MAX_BLOCKS > 7 else z_s

        if SAVE_DA:
            tl.store(da_ptr + s_base + num_blocks, dap)
            if num_blocks > 0:
                tl.store(da_ptr + s_base + 0, da0)
            if MAX_BLOCKS > 1:
                if num_blocks > 1:
                    tl.store(da_ptr + s_base + 1, da1)
                if num_blocks > 2:
                    tl.store(da_ptr + s_base + 2, da2)
            if MAX_BLOCKS > 3:
                if num_blocks > 3:
                    tl.store(da_ptr + s_base + 3, da3)
                if num_blocks > 4:
                    tl.store(da_ptr + s_base + 4, da4)
                if num_blocks > 5:
                    tl.store(da_ptr + s_base + 5, da5)
                if num_blocks > 6:
                    tl.store(da_ptr + s_base + 6, da6)
                if num_blocks > 7:
                    tl.store(da_ptr + s_base + 7, da7)

        if write_mask != 0:
            lp = tl.load(logits_ptr + s_base + num_blocks)
            pp = (wp * dwp + dap * lp) * inv_h * rstd_p * rstd_p
            cdap = (rstd_p * scale) * dap
            l0 = tl.load(logits_ptr + s_base + 0, mask=num_blocks > 0, other=0.0)
            p0 = (w0 * dw0 + da0 * l0) * inv_h * rstd0 * rstd0
            cda0 = (rstd0 * scale) * da0
            p1 = z_s
            cda1 = z_s
            p2 = z_s
            cda2 = z_s
            p3 = z_s
            cda3 = z_s
            p4 = z_s
            cda4 = z_s
            p5 = z_s
            cda5 = z_s
            p6 = z_s
            cda6 = z_s
            p7 = z_s
            cda7 = z_s
            if MAX_BLOCKS > 1:
                l1 = tl.load(logits_ptr + s_base + 1, mask=num_blocks > 1, other=0.0)
                p1 = (w1 * dw1 + da1 * l1) * inv_h * rstd1 * rstd1
                cda1 = (rstd1 * scale) * da1
                l2 = tl.load(logits_ptr + s_base + 2, mask=num_blocks > 2, other=0.0)
                p2 = (w2 * dw2 + da2 * l2) * inv_h * rstd2 * rstd2
                cda2 = (rstd2 * scale) * da2
            if MAX_BLOCKS > 3:
                l3 = tl.load(logits_ptr + s_base + 3, mask=num_blocks > 3, other=0.0)
                p3 = (w3 * dw3 + da3 * l3) * inv_h * rstd3 * rstd3
                cda3 = (rstd3 * scale) * da3
                l4 = tl.load(logits_ptr + s_base + 4, mask=num_blocks > 4, other=0.0)
                p4 = (w4 * dw4 + da4 * l4) * inv_h * rstd4 * rstd4
                cda4 = (rstd4 * scale) * da4
                l5 = tl.load(logits_ptr + s_base + 5, mask=num_blocks > 5, other=0.0)
                p5 = (w5 * dw5 + da5 * l5) * inv_h * rstd5 * rstd5
                cda5 = (rstd5 * scale) * da5
                l6 = tl.load(logits_ptr + s_base + 6, mask=num_blocks > 6, other=0.0)
                p6 = (w6 * dw6 + da6 * l6) * inv_h * rstd6 * rstd6
                cda6 = (rstd6 * scale) * da6
                l7 = tl.load(logits_ptr + s_base + 7, mask=num_blocks > 7, other=0.0)
                p7 = (w7 * dw7 + da7 * l7) * inv_h * rstd7 * rstd7
                cda7 = (rstd7 * scale) * da7

            for start in range(0, hidden, TILE_H):
                cols = start + offs
                if FUSE_RMS_NORM:
                    xp = tl.load(partial_ptr + p_off + cols, eviction_policy="evict_first").to(tl.float32)
                    y = cp * xp
                    x0_raw = tl.zeros((TILE_H,), dtype=b0_ptr.dtype.element_ty)
                    if num_blocks > 0:
                        x0_raw = tl.load(b0_ptr + b_off + cols, eviction_policy="evict_first")
                        y += c0 * x0_raw.to(tl.float32)
                    if MAX_BLOCKS > 1:
                        x1_raw = tl.zeros((TILE_H,), dtype=b1_ptr.dtype.element_ty)
                        x2_raw = tl.zeros((TILE_H,), dtype=b2_ptr.dtype.element_ty)
                        if num_blocks > 1:
                            x1_raw = tl.load(b1_ptr + b_off + cols, eviction_policy="evict_first")
                            y += c1 * x1_raw.to(tl.float32)
                        if num_blocks > 2:
                            x2_raw = tl.load(b2_ptr + b_off + cols, eviction_policy="evict_first")
                            y += c2 * x2_raw.to(tl.float32)
                    if MAX_BLOCKS > 3:
                        x3_raw = tl.zeros((TILE_H,), dtype=b3_ptr.dtype.element_ty)
                        x4_raw = tl.zeros((TILE_H,), dtype=b4_ptr.dtype.element_ty)
                        x5_raw = tl.zeros((TILE_H,), dtype=b5_ptr.dtype.element_ty)
                        x6_raw = tl.zeros((TILE_H,), dtype=b6_ptr.dtype.element_ty)
                        x7_raw = tl.zeros((TILE_H,), dtype=b7_ptr.dtype.element_ty)
                        if num_blocks > 3:
                            x3_raw = tl.load(b3_ptr + b_off + cols, eviction_policy="evict_first")
                            y += c3 * x3_raw.to(tl.float32)
                        if num_blocks > 4:
                            x4_raw = tl.load(b4_ptr + b_off + cols, eviction_policy="evict_first")
                            y += c4 * x4_raw.to(tl.float32)
                        if num_blocks > 5:
                            x5_raw = tl.load(b5_ptr + b_off + cols, eviction_policy="evict_first")
                            y += c5 * x5_raw.to(tl.float32)
                        if num_blocks > 6:
                            x6_raw = tl.load(b6_ptr + b_off + cols, eviction_policy="evict_first")
                            y += c6 * x6_raw.to(tl.float32)
                        if num_blocks > 7:
                            x7_raw = tl.load(b7_ptr + b_off + cols, eviction_policy="evict_first")
                            y += c7 * x7_raw.to(tl.float32)
                    dz = tl.load(grad_out_ptr + p_off + cols, eviction_policy="evict_first").to(tl.float32)
                    nw = tl.load(norm_w_ptr + cols).to(tl.float32)
                    dy = out_rstd * (dz * nw - c_norm * y)
                else:
                    dy = tl.load(grad_out_ptr + p_off + cols, eviction_policy="evict_first").to(tl.float32)
                qv = tl.load(queries_ptr + cols).to(tl.float32)
                if (write_mask & 256) != 0:
                    if not FUSE_RMS_NORM:
                        xp = tl.load(partial_ptr + p_off + cols, eviction_policy="evict_first").to(tl.float32)
                    dxp = cp * dy + cdap * qv - pp * xp
                    if HAS_SKIP_DXP:
                        dxp += tl.load(skip_dxp_ptr + p_off + cols, eviction_policy="evict_first").to(tl.float32)
                    tl.store(
                        dx_partial_ptr + p_off + cols,
                        dxp.to(dx_partial_ptr.dtype.element_ty),
                        eviction_policy="evict_first",
                    )
                if (write_mask & 1) != 0:
                    x = (
                        x0_raw.to(tl.float32)
                        if FUSE_RMS_NORM
                        else tl.load(b0_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    )
                    dx = c0 * dy + cda0 * qv - p0 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(dx0_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx0_ptr + b_off + cols, dx.to(dx0_ptr.dtype.element_ty), eviction_policy="evict_first")
                if MAX_BLOCKS > 1:
                    if (write_mask & 2) != 0:
                        x = (
                            x1_raw.to(tl.float32)
                            if FUSE_RMS_NORM
                            else tl.load(b1_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        )
                        dx = c1 * dy + cda1 * qv - p1 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx1_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        tl.store(
                            dx1_ptr + b_off + cols, dx.to(dx1_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                    if (write_mask & 4) != 0:
                        x = (
                            x2_raw.to(tl.float32)
                            if FUSE_RMS_NORM
                            else tl.load(b2_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        )
                        dx = c2 * dy + cda2 * qv - p2 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx2_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        tl.store(
                            dx2_ptr + b_off + cols, dx.to(dx2_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                if MAX_BLOCKS > 3:
                    if (write_mask & 8) != 0:
                        x = (
                            x3_raw.to(tl.float32)
                            if FUSE_RMS_NORM
                            else tl.load(b3_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        )
                        dx = c3 * dy + cda3 * qv - p3 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx3_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        tl.store(
                            dx3_ptr + b_off + cols, dx.to(dx3_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                    if (write_mask & 16) != 0:
                        x = (
                            x4_raw.to(tl.float32)
                            if FUSE_RMS_NORM
                            else tl.load(b4_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        )
                        dx = c4 * dy + cda4 * qv - p4 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx4_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        tl.store(
                            dx4_ptr + b_off + cols, dx.to(dx4_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                    if (write_mask & 32) != 0:
                        x = (
                            x5_raw.to(tl.float32)
                            if FUSE_RMS_NORM
                            else tl.load(b5_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        )
                        dx = c5 * dy + cda5 * qv - p5 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx5_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        tl.store(
                            dx5_ptr + b_off + cols, dx.to(dx5_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                    if (write_mask & 64) != 0:
                        x = (
                            x6_raw.to(tl.float32)
                            if FUSE_RMS_NORM
                            else tl.load(b6_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        )
                        dx = c6 * dy + cda6 * qv - p6 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx6_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        tl.store(
                            dx6_ptr + b_off + cols, dx.to(dx6_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                    if (write_mask & 128) != 0:
                        x = (
                            x7_raw.to(tl.float32)
                            if FUSE_RMS_NORM
                            else tl.load(b7_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        )
                        dx = c7 * dy + cda7 * qv - p7 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx7_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                        tl.store(
                            dx7_ptr + b_off + cols, dx.to(dx7_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
        return

    # NUM_Q == 3: single-warp (num_warps=1) zero-barrier, zero-SMEM, zero-stats_ptr tiled backward.
    # Hoist c_k = w_k * rstd_k for MAX_BLOCKS <= 4 (6-12 uniform regs, -2.3..-3.3% H200); at MAX_BLOCKS == 8
    # holding all 24 live across Pass 1 + Pass 2 drops occupancy (+13.8..17.4%), so reload per tile there.
    HOIST_C: tl.constexpr = MAX_BLOCKS <= 4
    wp0 = tl.load(weights_ptr + (s_base + num_blocks) * 3 + 0)
    wp1 = tl.load(weights_ptr + (s_base + num_blocks) * 3 + 1)
    wp2 = tl.load(weights_ptr + (s_base + num_blocks) * 3 + 2)
    cp0, cp1, cp2 = wp0 * rstd_p, wp1 * rstd_p, wp2 * rstd_p
    c0_0 = tl.load(weights_ptr + (s_base + 0) * 3 + 0, mask=num_blocks > 0, other=0.0) * rstd0 if HOIST_C else z_s
    c0_1 = tl.load(weights_ptr + (s_base + 0) * 3 + 1, mask=num_blocks > 0, other=0.0) * rstd0 if HOIST_C else z_s
    c0_2 = tl.load(weights_ptr + (s_base + 0) * 3 + 2, mask=num_blocks > 0, other=0.0) * rstd0 if HOIST_C else z_s
    c1_0 = tl.load(weights_ptr + (s_base + 1) * 3 + 0, mask=num_blocks > 1, other=0.0) * rstd1 if HOIST_C else z_s
    c1_1 = tl.load(weights_ptr + (s_base + 1) * 3 + 1, mask=num_blocks > 1, other=0.0) * rstd1 if HOIST_C else z_s
    c1_2 = tl.load(weights_ptr + (s_base + 1) * 3 + 2, mask=num_blocks > 1, other=0.0) * rstd1 if HOIST_C else z_s
    c2_0 = (
        tl.load(weights_ptr + (s_base + 2) * 3 + 0, mask=num_blocks > 2, other=0.0) * rstd2
        if (HOIST_C and MAX_BLOCKS > 2)
        else z_s
    )
    c2_1 = (
        tl.load(weights_ptr + (s_base + 2) * 3 + 1, mask=num_blocks > 2, other=0.0) * rstd2
        if (HOIST_C and MAX_BLOCKS > 2)
        else z_s
    )
    c2_2 = (
        tl.load(weights_ptr + (s_base + 2) * 3 + 2, mask=num_blocks > 2, other=0.0) * rstd2
        if (HOIST_C and MAX_BLOCKS > 2)
        else z_s
    )
    c3_0 = (
        tl.load(weights_ptr + (s_base + 3) * 3 + 0, mask=num_blocks > 3, other=0.0) * rstd3
        if (HOIST_C and MAX_BLOCKS > 2)
        else z_s
    )
    c3_1 = (
        tl.load(weights_ptr + (s_base + 3) * 3 + 1, mask=num_blocks > 3, other=0.0) * rstd3
        if (HOIST_C and MAX_BLOCKS > 2)
        else z_s
    )
    c3_2 = (
        tl.load(weights_ptr + (s_base + 3) * 3 + 2, mask=num_blocks > 3, other=0.0) * rstd3
        if (HOIST_C and MAX_BLOCKS > 2)
        else z_s
    )

    if FUSE_RMS_NORM:
        q_stride = num_rows.to(tl.int64) * hidden
        g0_off = p_off
        g1_off = q_stride + p_off
        g2_off = 2 * q_stride + p_off
    else:
        g0_off = 3 * p_off
        g1_off = g0_off + hidden
        g2_off = g0_off + 2 * hidden

    gxp0 = z_s
    gxp1 = z_s
    gxp2 = z_s
    gx0_0 = z_s
    gx0_1 = z_s
    gx0_2 = z_s
    gx1_0 = z_s
    gx1_1 = z_s
    gx1_2 = z_s
    gx2_0 = z_s
    gx2_1 = z_s
    gx2_2 = z_s
    gx3_0 = z_s
    gx3_1 = z_s
    gx3_2 = z_s
    gx4_0 = z_s
    gx4_1 = z_s
    gx4_2 = z_s
    gx5_0 = z_s
    gx5_1 = z_s
    gx5_2 = z_s
    gx6_0 = z_s
    gx6_1 = z_s
    gx6_2 = z_s
    gx7_0 = z_s
    gx7_1 = z_s
    gx7_2 = z_s

    if FUSE_RMS_NORM:
        or0 = tl.load(out_rstd_ptr + row * 3 + 0)
        or1 = tl.load(out_rstd_ptr + row * 3 + 1)
        or2 = tl.load(out_rstd_ptr + row * 3 + 2)
        gy0 = z_s
        gy1 = z_s
        gy2 = z_s
        yxp0 = z_s
        yxp1 = z_s
        yxp2 = z_s
        yx0_0 = z_s
        yx0_1 = z_s
        yx0_2 = z_s
        yx1_0 = z_s
        yx1_1 = z_s
        yx1_2 = z_s
        yx2_0 = z_s
        yx2_1 = z_s
        yx2_2 = z_s
        yx3_0 = z_s
        yx3_1 = z_s
        yx3_2 = z_s
        yx4_0 = z_s
        yx4_1 = z_s
        yx4_2 = z_s
        yx5_0 = z_s
        yx5_1 = z_s
        yx5_2 = z_s
        yx6_0 = z_s
        yx6_1 = z_s
        yx6_2 = z_s
        yx7_0 = z_s
        yx7_1 = z_s
        yx7_2 = z_s
        dnw_base = (row & _DNW_STRIPE_MASK) * (3 * hidden)

        for start in range(0, hidden, TILE_H):
            cols = start + offs
            xp = tl.load(partial_ptr + p_off + cols).to(tl.float32)
            y0, y1, y2 = cp0 * xp, cp1 * xp, cp2 * xp
            x0_raw = tl.zeros((TILE_H,), dtype=b0_ptr.dtype.element_ty)
            x1_raw = tl.zeros((TILE_H,), dtype=b1_ptr.dtype.element_ty)
            if num_blocks > 0:
                x0_raw = tl.load(b0_ptr + b_off + cols)
                x = x0_raw.to(tl.float32)
                if HOIST_C:
                    y0 += c0_0 * x
                    y1 += c0_1 * x
                    y2 += c0_2 * x
                else:
                    wb = (s_base + 0) * 3
                    y0 += (tl.load(weights_ptr + wb + 0) * rstd0) * x
                    y1 += (tl.load(weights_ptr + wb + 1) * rstd0) * x
                    y2 += (tl.load(weights_ptr + wb + 2) * rstd0) * x
            if num_blocks > 1:
                x1_raw = tl.load(b1_ptr + b_off + cols)
                x = x1_raw.to(tl.float32)
                if HOIST_C:
                    y0 += c1_0 * x
                    y1 += c1_1 * x
                    y2 += c1_2 * x
                else:
                    wb = (s_base + 1) * 3
                    y0 += (tl.load(weights_ptr + wb + 0) * rstd1) * x
                    y1 += (tl.load(weights_ptr + wb + 1) * rstd1) * x
                    y2 += (tl.load(weights_ptr + wb + 2) * rstd1) * x
            if MAX_BLOCKS > 2:
                x2_raw = tl.zeros((TILE_H,), dtype=b2_ptr.dtype.element_ty)
                x3_raw = tl.zeros((TILE_H,), dtype=b3_ptr.dtype.element_ty)
                if num_blocks > 2:
                    x2_raw = tl.load(b2_ptr + b_off + cols)
                    x = x2_raw.to(tl.float32)
                    if HOIST_C:
                        y0 += c2_0 * x
                        y1 += c2_1 * x
                        y2 += c2_2 * x
                    else:
                        wb = (s_base + 2) * 3
                        y0 += (tl.load(weights_ptr + wb + 0) * rstd2) * x
                        y1 += (tl.load(weights_ptr + wb + 1) * rstd2) * x
                        y2 += (tl.load(weights_ptr + wb + 2) * rstd2) * x
                if num_blocks > 3:
                    x3_raw = tl.load(b3_ptr + b_off + cols)
                    x = x3_raw.to(tl.float32)
                    if HOIST_C:
                        y0 += c3_0 * x
                        y1 += c3_1 * x
                        y2 += c3_2 * x
                    else:
                        wb = (s_base + 3) * 3
                        y0 += (tl.load(weights_ptr + wb + 0) * rstd3) * x
                        y1 += (tl.load(weights_ptr + wb + 1) * rstd3) * x
                        y2 += (tl.load(weights_ptr + wb + 2) * rstd3) * x
            if MAX_BLOCKS > 4:
                x4_raw = tl.zeros((TILE_H,), dtype=b4_ptr.dtype.element_ty)
                x5_raw = tl.zeros((TILE_H,), dtype=b5_ptr.dtype.element_ty)
                x6_raw = tl.zeros((TILE_H,), dtype=b6_ptr.dtype.element_ty)
                x7_raw = tl.zeros((TILE_H,), dtype=b7_ptr.dtype.element_ty)
                if num_blocks > 4:
                    x4_raw = tl.load(b4_ptr + b_off + cols)
                    x = x4_raw.to(tl.float32)
                    wb = (s_base + 4) * 3
                    y0 += (tl.load(weights_ptr + wb + 0) * rstd4) * x
                    y1 += (tl.load(weights_ptr + wb + 1) * rstd4) * x
                    y2 += (tl.load(weights_ptr + wb + 2) * rstd4) * x
                if num_blocks > 5:
                    x5_raw = tl.load(b5_ptr + b_off + cols)
                    x = x5_raw.to(tl.float32)
                    wb = (s_base + 5) * 3
                    y0 += (tl.load(weights_ptr + wb + 0) * rstd5) * x
                    y1 += (tl.load(weights_ptr + wb + 1) * rstd5) * x
                    y2 += (tl.load(weights_ptr + wb + 2) * rstd5) * x
                if num_blocks > 6:
                    x6_raw = tl.load(b6_ptr + b_off + cols)
                    x = x6_raw.to(tl.float32)
                    wb = (s_base + 6) * 3
                    y0 += (tl.load(weights_ptr + wb + 0) * rstd6) * x
                    y1 += (tl.load(weights_ptr + wb + 1) * rstd6) * x
                    y2 += (tl.load(weights_ptr + wb + 2) * rstd6) * x
                if num_blocks > 7:
                    x7_raw = tl.load(b7_ptr + b_off + cols)
                    x = x7_raw.to(tl.float32)
                    wb = (s_base + 7) * 3
                    y0 += (tl.load(weights_ptr + wb + 0) * rstd7) * x
                    y1 += (tl.load(weights_ptr + wb + 1) * rstd7) * x
                    y2 += (tl.load(weights_ptr + wb + 2) * rstd7) * x

            dz0 = tl.load(grad_out_ptr + g0_off + cols).to(tl.float32)
            dz1 = tl.load(grad_out_ptr + g1_off + cols).to(tl.float32)
            dz2 = tl.load(grad_out_ptr + g2_off + cols).to(tl.float32)
            if SAVE_DNW:
                tl.atomic_add(dnw_ptr + dnw_base + cols, dz0 * y0 * or0)
                tl.atomic_add(dnw_ptr + dnw_base + hidden + cols, dz1 * y1 * or1)
                tl.atomic_add(dnw_ptr + dnw_base + 2 * hidden + cols, dz2 * y2 * or2)
            g0 = dz0 * tl.load(norm_w_ptr + cols).to(tl.float32)
            g1 = dz1 * tl.load(norm_w_ptr + hidden + cols).to(tl.float32)
            g2 = dz2 * tl.load(norm_w_ptr + 2 * hidden + cols).to(tl.float32)
            sp_a, sp_b = tl.split(tl.sum(tl.join(tl.join(g0 * y0, g1 * y1), tl.join(g2 * y2, g0 * xp)), axis=0))
            d_gy0, d_gy1 = tl.split(sp_a)
            d_gy2, d_gxp0 = tl.split(sp_b)
            sp_c, sp_d = tl.split(tl.sum(tl.join(tl.join(g1 * xp, g2 * xp), tl.join(y0 * xp, y1 * xp)), axis=0))
            d_gxp1, d_gxp2 = tl.split(sp_c)
            d_yxp0, d_yxp1 = tl.split(sp_d)
            gy0 += d_gy0
            gy1 += d_gy1
            gy2 += d_gy2
            gxp0 += d_gxp0
            gxp1 += d_gxp1
            gxp2 += d_gxp2
            yxp0 += d_yxp0
            yxp1 += d_yxp1
            yxp2 += tl.sum(y2 * xp, axis=0)
            if num_blocks > 0:
                dg0, dg1, dg2, dy0, dy1, dy2 = _bwd_reduce_3q_block(g0, g1, g2, y0, y1, y2, x0_raw.to(tl.float32))
                gx0_0 += dg0
                gx0_1 += dg1
                gx0_2 += dg2
                yx0_0 += dy0
                yx0_1 += dy1
                yx0_2 += dy2
            if num_blocks > 1:
                dg0, dg1, dg2, dy0, dy1, dy2 = _bwd_reduce_3q_block(g0, g1, g2, y0, y1, y2, x1_raw.to(tl.float32))
                gx1_0 += dg0
                gx1_1 += dg1
                gx1_2 += dg2
                yx1_0 += dy0
                yx1_1 += dy1
                yx1_2 += dy2
            if MAX_BLOCKS > 2:
                if num_blocks > 2:
                    dg0, dg1, dg2, dy0, dy1, dy2 = _bwd_reduce_3q_block(g0, g1, g2, y0, y1, y2, x2_raw.to(tl.float32))
                    gx2_0 += dg0
                    gx2_1 += dg1
                    gx2_2 += dg2
                    yx2_0 += dy0
                    yx2_1 += dy1
                    yx2_2 += dy2
                if num_blocks > 3:
                    dg0, dg1, dg2, dy0, dy1, dy2 = _bwd_reduce_3q_block(g0, g1, g2, y0, y1, y2, x3_raw.to(tl.float32))
                    gx3_0 += dg0
                    gx3_1 += dg1
                    gx3_2 += dg2
                    yx3_0 += dy0
                    yx3_1 += dy1
                    yx3_2 += dy2
            if MAX_BLOCKS > 4:
                if num_blocks > 4:
                    dg0, dg1, dg2, dy0, dy1, dy2 = _bwd_reduce_3q_block(g0, g1, g2, y0, y1, y2, x4_raw.to(tl.float32))
                    gx4_0 += dg0
                    gx4_1 += dg1
                    gx4_2 += dg2
                    yx4_0 += dy0
                    yx4_1 += dy1
                    yx4_2 += dy2
                if num_blocks > 5:
                    dg0, dg1, dg2, dy0, dy1, dy2 = _bwd_reduce_3q_block(g0, g1, g2, y0, y1, y2, x5_raw.to(tl.float32))
                    gx5_0 += dg0
                    gx5_1 += dg1
                    gx5_2 += dg2
                    yx5_0 += dy0
                    yx5_1 += dy1
                    yx5_2 += dy2
                if num_blocks > 6:
                    dg0, dg1, dg2, dy0, dy1, dy2 = _bwd_reduce_3q_block(g0, g1, g2, y0, y1, y2, x6_raw.to(tl.float32))
                    gx6_0 += dg0
                    gx6_1 += dg1
                    gx6_2 += dg2
                    yx6_0 += dy0
                    yx6_1 += dy1
                    yx6_2 += dy2
                if num_blocks > 7:
                    dg0, dg1, dg2, dy0, dy1, dy2 = _bwd_reduce_3q_block(g0, g1, g2, y0, y1, y2, x7_raw.to(tl.float32))
                    gx7_0 += dg0
                    gx7_1 += dg1
                    gx7_2 += dg2
                    yx7_0 += dy0
                    yx7_1 += dy1
                    yx7_2 += dy2

        cn0 = gy0 * inv_h * or0 * or0
        cn1 = gy1 * inv_h * or1 * or1
        cn2 = gy2 * inv_h * or2 * or2
        sn0, sn1, sn2 = or0 * cn0, or1 * cn1, or2 * cn2
        dwp0, dwp1, dwp2 = (
            (or0 * gxp0 - sn0 * yxp0) * rstd_p,
            (or1 * gxp1 - sn1 * yxp1) * rstd_p,
            (or2 * gxp2 - sn2 * yxp2) * rstd_p,
        )
        dw0_0, dw0_1, dw0_2 = (
            (or0 * gx0_0 - sn0 * yx0_0) * rstd0,
            (or1 * gx0_1 - sn1 * yx0_1) * rstd0,
            (or2 * gx0_2 - sn2 * yx0_2) * rstd0,
        )
        dw1_0, dw1_1, dw1_2 = (
            (or0 * gx1_0 - sn0 * yx1_0) * rstd1,
            (or1 * gx1_1 - sn1 * yx1_1) * rstd1,
            (or2 * gx1_2 - sn2 * yx1_2) * rstd1,
        )
        dw2_0, dw2_1, dw2_2 = (
            (
                (or0 * gx2_0 - sn0 * yx2_0) * rstd2,
                (or1 * gx2_1 - sn1 * yx2_1) * rstd2,
                (or2 * gx2_2 - sn2 * yx2_2) * rstd2,
            )
            if MAX_BLOCKS > 2
            else (z_s, z_s, z_s)
        )
        dw3_0, dw3_1, dw3_2 = (
            (
                (or0 * gx3_0 - sn0 * yx3_0) * rstd3,
                (or1 * gx3_1 - sn1 * yx3_1) * rstd3,
                (or2 * gx3_2 - sn2 * yx3_2) * rstd3,
            )
            if MAX_BLOCKS > 3
            else (z_s, z_s, z_s)
        )
        dw4_0, dw4_1, dw4_2 = (
            (
                (or0 * gx4_0 - sn0 * yx4_0) * rstd4,
                (or1 * gx4_1 - sn1 * yx4_1) * rstd4,
                (or2 * gx4_2 - sn2 * yx4_2) * rstd4,
            )
            if MAX_BLOCKS > 4
            else (z_s, z_s, z_s)
        )
        dw5_0, dw5_1, dw5_2 = (
            (
                (or0 * gx5_0 - sn0 * yx5_0) * rstd5,
                (or1 * gx5_1 - sn1 * yx5_1) * rstd5,
                (or2 * gx5_2 - sn2 * yx5_2) * rstd5,
            )
            if MAX_BLOCKS > 5
            else (z_s, z_s, z_s)
        )
        dw6_0, dw6_1, dw6_2 = (
            (
                (or0 * gx6_0 - sn0 * yx6_0) * rstd6,
                (or1 * gx6_1 - sn1 * yx6_1) * rstd6,
                (or2 * gx6_2 - sn2 * yx6_2) * rstd6,
            )
            if MAX_BLOCKS > 6
            else (z_s, z_s, z_s)
        )
        dw7_0, dw7_1, dw7_2 = (
            (
                (or0 * gx7_0 - sn0 * yx7_0) * rstd7,
                (or1 * gx7_1 - sn1 * yx7_1) * rstd7,
                (or2 * gx7_2 - sn2 * yx7_2) * rstd7,
            )
            if MAX_BLOCKS > 7
            else (z_s, z_s, z_s)
        )
    else:
        for start in range(0, hidden, TILE_H):
            cols = start + offs
            g0 = tl.load(grad_out_ptr + g0_off + cols).to(tl.float32)
            g1 = tl.load(grad_out_ptr + g1_off + cols).to(tl.float32)
            g2 = tl.load(grad_out_ptr + g2_off + cols).to(tl.float32)
            xp = tl.load(partial_ptr + p_off + cols).to(tl.float32)
            gxp0 += tl.sum(g0 * xp, axis=0)
            gxp1 += tl.sum(g1 * xp, axis=0)
            gxp2 += tl.sum(g2 * xp, axis=0)
            if num_blocks > 0:
                x = tl.load(b0_ptr + b_off + cols).to(tl.float32)
                gx0_0 += tl.sum(g0 * x, axis=0)
                gx0_1 += tl.sum(g1 * x, axis=0)
                gx0_2 += tl.sum(g2 * x, axis=0)
            if num_blocks > 1:
                x = tl.load(b1_ptr + b_off + cols).to(tl.float32)
                gx1_0 += tl.sum(g0 * x, axis=0)
                gx1_1 += tl.sum(g1 * x, axis=0)
                gx1_2 += tl.sum(g2 * x, axis=0)
            if MAX_BLOCKS > 2:
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols).to(tl.float32)
                    gx2_0 += tl.sum(g0 * x, axis=0)
                    gx2_1 += tl.sum(g1 * x, axis=0)
                    gx2_2 += tl.sum(g2 * x, axis=0)
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols).to(tl.float32)
                    gx3_0 += tl.sum(g0 * x, axis=0)
                    gx3_1 += tl.sum(g1 * x, axis=0)
                    gx3_2 += tl.sum(g2 * x, axis=0)
            if MAX_BLOCKS > 4:
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols).to(tl.float32)
                    gx4_0 += tl.sum(g0 * x, axis=0)
                    gx4_1 += tl.sum(g1 * x, axis=0)
                    gx4_2 += tl.sum(g2 * x, axis=0)
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols).to(tl.float32)
                    gx5_0 += tl.sum(g0 * x, axis=0)
                    gx5_1 += tl.sum(g1 * x, axis=0)
                    gx5_2 += tl.sum(g2 * x, axis=0)
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols).to(tl.float32)
                    gx6_0 += tl.sum(g0 * x, axis=0)
                    gx6_1 += tl.sum(g1 * x, axis=0)
                    gx6_2 += tl.sum(g2 * x, axis=0)
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols).to(tl.float32)
                    gx7_0 += tl.sum(g0 * x, axis=0)
                    gx7_1 += tl.sum(g1 * x, axis=0)
                    gx7_2 += tl.sum(g2 * x, axis=0)
        dwp0, dwp1, dwp2 = gxp0 * rstd_p, gxp1 * rstd_p, gxp2 * rstd_p
        dw0_0, dw0_1, dw0_2 = gx0_0 * rstd0, gx0_1 * rstd0, gx0_2 * rstd0
        dw1_0, dw1_1, dw1_2 = gx1_0 * rstd1, gx1_1 * rstd1, gx1_2 * rstd1
        dw2_0, dw2_1, dw2_2 = (gx2_0 * rstd2, gx2_1 * rstd2, gx2_2 * rstd2) if MAX_BLOCKS > 2 else (z_s, z_s, z_s)
        dw3_0, dw3_1, dw3_2 = (gx3_0 * rstd3, gx3_1 * rstd3, gx3_2 * rstd3) if MAX_BLOCKS > 3 else (z_s, z_s, z_s)
        dw4_0, dw4_1, dw4_2 = (gx4_0 * rstd4, gx4_1 * rstd4, gx4_2 * rstd4) if MAX_BLOCKS > 4 else (z_s, z_s, z_s)
        dw5_0, dw5_1, dw5_2 = (gx5_0 * rstd5, gx5_1 * rstd5, gx5_2 * rstd5) if MAX_BLOCKS > 5 else (z_s, z_s, z_s)
        dw6_0, dw6_1, dw6_2 = (gx6_0 * rstd6, gx6_1 * rstd6, gx6_2 * rstd6) if MAX_BLOCKS > 6 else (z_s, z_s, z_s)
        dw7_0, dw7_1, dw7_2 = (gx7_0 * rstd7, gx7_1 * rstd7, gx7_2 * rstd7) if MAX_BLOCKS > 7 else (z_s, z_s, z_s)

    wdw0 = wp0 * dwp0
    wdw1 = wp1 * dwp1
    wdw2 = wp2 * dwp2
    if num_blocks > 0:
        wb = (s_base + 0) * 3
        wdw0 += tl.load(weights_ptr + wb + 0) * dw0_0
        wdw1 += tl.load(weights_ptr + wb + 1) * dw0_1
        wdw2 += tl.load(weights_ptr + wb + 2) * dw0_2
    if num_blocks > 1:
        wb = (s_base + 1) * 3
        wdw0 += tl.load(weights_ptr + wb + 0) * dw1_0
        wdw1 += tl.load(weights_ptr + wb + 1) * dw1_1
        wdw2 += tl.load(weights_ptr + wb + 2) * dw1_2
    if MAX_BLOCKS > 2:
        if num_blocks > 2:
            wb = (s_base + 2) * 3
            wdw0 += tl.load(weights_ptr + wb + 0) * dw2_0
            wdw1 += tl.load(weights_ptr + wb + 1) * dw2_1
            wdw2 += tl.load(weights_ptr + wb + 2) * dw2_2
        if num_blocks > 3:
            wb = (s_base + 3) * 3
            wdw0 += tl.load(weights_ptr + wb + 0) * dw3_0
            wdw1 += tl.load(weights_ptr + wb + 1) * dw3_1
            wdw2 += tl.load(weights_ptr + wb + 2) * dw3_2
    if MAX_BLOCKS > 4:
        if num_blocks > 4:
            wb = (s_base + 4) * 3
            wdw0 += tl.load(weights_ptr + wb + 0) * dw4_0
            wdw1 += tl.load(weights_ptr + wb + 1) * dw4_1
            wdw2 += tl.load(weights_ptr + wb + 2) * dw4_2
        if num_blocks > 5:
            wb = (s_base + 5) * 3
            wdw0 += tl.load(weights_ptr + wb + 0) * dw5_0
            wdw1 += tl.load(weights_ptr + wb + 1) * dw5_1
            wdw2 += tl.load(weights_ptr + wb + 2) * dw5_2
        if num_blocks > 6:
            wb = (s_base + 6) * 3
            wdw0 += tl.load(weights_ptr + wb + 0) * dw6_0
            wdw1 += tl.load(weights_ptr + wb + 1) * dw6_1
            wdw2 += tl.load(weights_ptr + wb + 2) * dw6_2
        if num_blocks > 7:
            wb = (s_base + 7) * 3
            wdw0 += tl.load(weights_ptr + wb + 0) * dw7_0
            wdw1 += tl.load(weights_ptr + wb + 1) * dw7_1
            wdw2 += tl.load(weights_ptr + wb + 2) * dw7_2

    dap0, dap1, dap2 = wp0 * (dwp0 - wdw0), wp1 * (dwp1 - wdw1), wp2 * (dwp2 - wdw2)
    pp = z_s
    cdap0 = z_s
    cdap1 = z_s
    cdap2 = z_s
    p0 = z_s
    cda0_0 = z_s
    cda0_1 = z_s
    cda0_2 = z_s
    p1 = z_s
    cda1_0 = z_s
    cda1_1 = z_s
    cda1_2 = z_s
    p2 = z_s
    cda2_0 = z_s
    cda2_1 = z_s
    cda2_2 = z_s
    p3 = z_s
    cda3_0 = z_s
    cda3_1 = z_s
    cda3_2 = z_s
    p4 = z_s
    cda4_0 = z_s
    cda4_1 = z_s
    cda4_2 = z_s
    p5 = z_s
    cda5_0 = z_s
    cda5_1 = z_s
    cda5_2 = z_s
    p6 = z_s
    cda6_0 = z_s
    cda6_1 = z_s
    cda6_2 = z_s
    p7 = z_s
    cda7_0 = z_s
    cda7_1 = z_s
    cda7_2 = z_s

    if SAVE_DA:
        tl.store(da_ptr + (s_base + num_blocks) * 3 + 0, dap0)
        tl.store(da_ptr + (s_base + num_blocks) * 3 + 1, dap1)
        tl.store(da_ptr + (s_base + num_blocks) * 3 + 2, dap2)
    if (write_mask & 256) != 0:
        lb = (s_base + num_blocks) * 3
        pp = (
            (wp0 * dwp0 + dap0 * tl.load(logits_ptr + lb + 0))
            + (wp1 * dwp1 + dap1 * tl.load(logits_ptr + lb + 1))
            + (wp2 * dwp2 + dap2 * tl.load(logits_ptr + lb + 2))
        ) * (inv_h * rstd_p * rstd_p)
        rsp = rstd_p * scale
        cdap0, cdap1, cdap2 = rsp * dap0, rsp * dap1, rsp * dap2

    if num_blocks > 0:
        wb = (s_base + 0) * 3
        rw0, rw1, rw2 = tl.load(weights_ptr + wb + 0), tl.load(weights_ptr + wb + 1), tl.load(weights_ptr + wb + 2)
        da0, da1, da2 = rw0 * (dw0_0 - wdw0), rw1 * (dw0_1 - wdw1), rw2 * (dw0_2 - wdw2)
        if SAVE_DA:
            tl.store(da_ptr + wb + 0, da0)
            tl.store(da_ptr + wb + 1, da1)
            tl.store(da_ptr + wb + 2, da2)
        if (write_mask & 1) != 0:
            p0 = (
                (rw0 * dw0_0 + da0 * tl.load(logits_ptr + wb + 0))
                + (rw1 * dw0_1 + da1 * tl.load(logits_ptr + wb + 1))
                + (rw2 * dw0_2 + da2 * tl.load(logits_ptr + wb + 2))
            ) * (inv_h * rstd0 * rstd0)
            rs = rstd0 * scale
            cda0_0, cda0_1, cda0_2 = rs * da0, rs * da1, rs * da2
    if num_blocks > 1:
        wb = (s_base + 1) * 3
        rw0, rw1, rw2 = tl.load(weights_ptr + wb + 0), tl.load(weights_ptr + wb + 1), tl.load(weights_ptr + wb + 2)
        da0, da1, da2 = rw0 * (dw1_0 - wdw0), rw1 * (dw1_1 - wdw1), rw2 * (dw1_2 - wdw2)
        if SAVE_DA:
            tl.store(da_ptr + wb + 0, da0)
            tl.store(da_ptr + wb + 1, da1)
            tl.store(da_ptr + wb + 2, da2)
        if (write_mask & 2) != 0:
            p1 = (
                (rw0 * dw1_0 + da0 * tl.load(logits_ptr + wb + 0))
                + (rw1 * dw1_1 + da1 * tl.load(logits_ptr + wb + 1))
                + (rw2 * dw1_2 + da2 * tl.load(logits_ptr + wb + 2))
            ) * (inv_h * rstd1 * rstd1)
            rs = rstd1 * scale
            cda1_0, cda1_1, cda1_2 = rs * da0, rs * da1, rs * da2
    if MAX_BLOCKS > 2:
        if num_blocks > 2:
            wb = (s_base + 2) * 3
            rw0, rw1, rw2 = tl.load(weights_ptr + wb + 0), tl.load(weights_ptr + wb + 1), tl.load(weights_ptr + wb + 2)
            da0, da1, da2 = rw0 * (dw2_0 - wdw0), rw1 * (dw2_1 - wdw1), rw2 * (dw2_2 - wdw2)
            if SAVE_DA:
                tl.store(da_ptr + wb + 0, da0)
                tl.store(da_ptr + wb + 1, da1)
                tl.store(da_ptr + wb + 2, da2)
            if (write_mask & 4) != 0:
                p2 = (
                    (rw0 * dw2_0 + da0 * tl.load(logits_ptr + wb + 0))
                    + (rw1 * dw2_1 + da1 * tl.load(logits_ptr + wb + 1))
                    + (rw2 * dw2_2 + da2 * tl.load(logits_ptr + wb + 2))
                ) * (inv_h * rstd2 * rstd2)
                rs = rstd2 * scale
                cda2_0, cda2_1, cda2_2 = rs * da0, rs * da1, rs * da2
        if num_blocks > 3:
            wb = (s_base + 3) * 3
            rw0, rw1, rw2 = tl.load(weights_ptr + wb + 0), tl.load(weights_ptr + wb + 1), tl.load(weights_ptr + wb + 2)
            da0, da1, da2 = rw0 * (dw3_0 - wdw0), rw1 * (dw3_1 - wdw1), rw2 * (dw3_2 - wdw2)
            if SAVE_DA:
                tl.store(da_ptr + wb + 0, da0)
                tl.store(da_ptr + wb + 1, da1)
                tl.store(da_ptr + wb + 2, da2)
            if (write_mask & 8) != 0:
                p3 = (
                    (rw0 * dw3_0 + da0 * tl.load(logits_ptr + wb + 0))
                    + (rw1 * dw3_1 + da1 * tl.load(logits_ptr + wb + 1))
                    + (rw2 * dw3_2 + da2 * tl.load(logits_ptr + wb + 2))
                ) * (inv_h * rstd3 * rstd3)
                rs = rstd3 * scale
                cda3_0, cda3_1, cda3_2 = rs * da0, rs * da1, rs * da2
    if MAX_BLOCKS > 4:
        if num_blocks > 4:
            wb = (s_base + 4) * 3
            rw0, rw1, rw2 = tl.load(weights_ptr + wb + 0), tl.load(weights_ptr + wb + 1), tl.load(weights_ptr + wb + 2)
            da0, da1, da2 = rw0 * (dw4_0 - wdw0), rw1 * (dw4_1 - wdw1), rw2 * (dw4_2 - wdw2)
            if SAVE_DA:
                tl.store(da_ptr + wb + 0, da0)
                tl.store(da_ptr + wb + 1, da1)
                tl.store(da_ptr + wb + 2, da2)
            if (write_mask & 16) != 0:
                p4 = (
                    (rw0 * dw4_0 + da0 * tl.load(logits_ptr + wb + 0))
                    + (rw1 * dw4_1 + da1 * tl.load(logits_ptr + wb + 1))
                    + (rw2 * dw4_2 + da2 * tl.load(logits_ptr + wb + 2))
                ) * (inv_h * rstd4 * rstd4)
                rs = rstd4 * scale
                cda4_0, cda4_1, cda4_2 = rs * da0, rs * da1, rs * da2
        if num_blocks > 5:
            wb = (s_base + 5) * 3
            rw0, rw1, rw2 = tl.load(weights_ptr + wb + 0), tl.load(weights_ptr + wb + 1), tl.load(weights_ptr + wb + 2)
            da0, da1, da2 = rw0 * (dw5_0 - wdw0), rw1 * (dw5_1 - wdw1), rw2 * (dw5_2 - wdw2)
            if SAVE_DA:
                tl.store(da_ptr + wb + 0, da0)
                tl.store(da_ptr + wb + 1, da1)
                tl.store(da_ptr + wb + 2, da2)
            if (write_mask & 32) != 0:
                p5 = (
                    (rw0 * dw5_0 + da0 * tl.load(logits_ptr + wb + 0))
                    + (rw1 * dw5_1 + da1 * tl.load(logits_ptr + wb + 1))
                    + (rw2 * dw5_2 + da2 * tl.load(logits_ptr + wb + 2))
                ) * (inv_h * rstd5 * rstd5)
                rs = rstd5 * scale
                cda5_0, cda5_1, cda5_2 = rs * da0, rs * da1, rs * da2
        if num_blocks > 6:
            wb = (s_base + 6) * 3
            rw0, rw1, rw2 = tl.load(weights_ptr + wb + 0), tl.load(weights_ptr + wb + 1), tl.load(weights_ptr + wb + 2)
            da0, da1, da2 = rw0 * (dw6_0 - wdw0), rw1 * (dw6_1 - wdw1), rw2 * (dw6_2 - wdw2)
            if SAVE_DA:
                tl.store(da_ptr + wb + 0, da0)
                tl.store(da_ptr + wb + 1, da1)
                tl.store(da_ptr + wb + 2, da2)
            if (write_mask & 64) != 0:
                p6 = (
                    (rw0 * dw6_0 + da0 * tl.load(logits_ptr + wb + 0))
                    + (rw1 * dw6_1 + da1 * tl.load(logits_ptr + wb + 1))
                    + (rw2 * dw6_2 + da2 * tl.load(logits_ptr + wb + 2))
                ) * (inv_h * rstd6 * rstd6)
                rs = rstd6 * scale
                cda6_0, cda6_1, cda6_2 = rs * da0, rs * da1, rs * da2
        if num_blocks > 7:
            wb = (s_base + 7) * 3
            rw0, rw1, rw2 = tl.load(weights_ptr + wb + 0), tl.load(weights_ptr + wb + 1), tl.load(weights_ptr + wb + 2)
            da0, da1, da2 = rw0 * (dw7_0 - wdw0), rw1 * (dw7_1 - wdw1), rw2 * (dw7_2 - wdw2)
            if SAVE_DA:
                tl.store(da_ptr + wb + 0, da0)
                tl.store(da_ptr + wb + 1, da1)
                tl.store(da_ptr + wb + 2, da2)
            if (write_mask & 128) != 0:
                p7 = (
                    (rw0 * dw7_0 + da0 * tl.load(logits_ptr + wb + 0))
                    + (rw1 * dw7_1 + da1 * tl.load(logits_ptr + wb + 1))
                    + (rw2 * dw7_2 + da2 * tl.load(logits_ptr + wb + 2))
                ) * (inv_h * rstd7 * rstd7)
                rs = rstd7 * scale
                cda7_0, cda7_1, cda7_2 = rs * da0, rs * da1, rs * da2

    if write_mask != 0:
        for start in range(0, hidden, TILE_H):
            cols = start + offs
            if FUSE_RMS_NORM:
                xp = tl.load(partial_ptr + p_off + cols, eviction_policy="evict_first").to(tl.float32)
                y0, y1, y2 = cp0 * xp, cp1 * xp, cp2 * xp
                x0_raw = tl.zeros((TILE_H,), dtype=b0_ptr.dtype.element_ty)
                x1_raw = tl.zeros((TILE_H,), dtype=b1_ptr.dtype.element_ty)
                if num_blocks > 0:
                    x0_raw = tl.load(b0_ptr + b_off + cols, eviction_policy="evict_first")
                    x = x0_raw.to(tl.float32)
                    if HOIST_C:
                        y0 += c0_0 * x
                        y1 += c0_1 * x
                        y2 += c0_2 * x
                    else:
                        wb = (s_base + 0) * 3
                        y0 += (tl.load(weights_ptr + wb + 0) * rstd0) * x
                        y1 += (tl.load(weights_ptr + wb + 1) * rstd0) * x
                        y2 += (tl.load(weights_ptr + wb + 2) * rstd0) * x
                if num_blocks > 1:
                    x1_raw = tl.load(b1_ptr + b_off + cols, eviction_policy="evict_first")
                    x = x1_raw.to(tl.float32)
                    if HOIST_C:
                        y0 += c1_0 * x
                        y1 += c1_1 * x
                        y2 += c1_2 * x
                    else:
                        wb = (s_base + 1) * 3
                        y0 += (tl.load(weights_ptr + wb + 0) * rstd1) * x
                        y1 += (tl.load(weights_ptr + wb + 1) * rstd1) * x
                        y2 += (tl.load(weights_ptr + wb + 2) * rstd1) * x
                if MAX_BLOCKS > 2:
                    x2_raw = tl.zeros((TILE_H,), dtype=b2_ptr.dtype.element_ty)
                    x3_raw = tl.zeros((TILE_H,), dtype=b3_ptr.dtype.element_ty)
                    if num_blocks > 2:
                        x2_raw = tl.load(b2_ptr + b_off + cols, eviction_policy="evict_first")
                        x = x2_raw.to(tl.float32)
                        if HOIST_C:
                            y0 += c2_0 * x
                            y1 += c2_1 * x
                            y2 += c2_2 * x
                        else:
                            wb = (s_base + 2) * 3
                            y0 += (tl.load(weights_ptr + wb + 0) * rstd2) * x
                            y1 += (tl.load(weights_ptr + wb + 1) * rstd2) * x
                            y2 += (tl.load(weights_ptr + wb + 2) * rstd2) * x
                    if num_blocks > 3:
                        x3_raw = tl.load(b3_ptr + b_off + cols, eviction_policy="evict_first")
                        x = x3_raw.to(tl.float32)
                        if HOIST_C:
                            y0 += c3_0 * x
                            y1 += c3_1 * x
                            y2 += c3_2 * x
                        else:
                            wb = (s_base + 3) * 3
                            y0 += (tl.load(weights_ptr + wb + 0) * rstd3) * x
                            y1 += (tl.load(weights_ptr + wb + 1) * rstd3) * x
                            y2 += (tl.load(weights_ptr + wb + 2) * rstd3) * x
                if MAX_BLOCKS > 4:
                    x4_raw = tl.zeros((TILE_H,), dtype=b4_ptr.dtype.element_ty)
                    x5_raw = tl.zeros((TILE_H,), dtype=b5_ptr.dtype.element_ty)
                    x6_raw = tl.zeros((TILE_H,), dtype=b6_ptr.dtype.element_ty)
                    x7_raw = tl.zeros((TILE_H,), dtype=b7_ptr.dtype.element_ty)
                    if num_blocks > 4:
                        x4_raw = tl.load(b4_ptr + b_off + cols, eviction_policy="evict_first")
                        x = x4_raw.to(tl.float32)
                        wb = (s_base + 4) * 3
                        y0 += (tl.load(weights_ptr + wb + 0) * rstd4) * x
                        y1 += (tl.load(weights_ptr + wb + 1) * rstd4) * x
                        y2 += (tl.load(weights_ptr + wb + 2) * rstd4) * x
                    if num_blocks > 5:
                        x5_raw = tl.load(b5_ptr + b_off + cols, eviction_policy="evict_first")
                        x = x5_raw.to(tl.float32)
                        wb = (s_base + 5) * 3
                        y0 += (tl.load(weights_ptr + wb + 0) * rstd5) * x
                        y1 += (tl.load(weights_ptr + wb + 1) * rstd5) * x
                        y2 += (tl.load(weights_ptr + wb + 2) * rstd5) * x
                    if num_blocks > 6:
                        x6_raw = tl.load(b6_ptr + b_off + cols, eviction_policy="evict_first")
                        x = x6_raw.to(tl.float32)
                        wb = (s_base + 6) * 3
                        y0 += (tl.load(weights_ptr + wb + 0) * rstd6) * x
                        y1 += (tl.load(weights_ptr + wb + 1) * rstd6) * x
                        y2 += (tl.load(weights_ptr + wb + 2) * rstd6) * x
                    if num_blocks > 7:
                        x7_raw = tl.load(b7_ptr + b_off + cols, eviction_policy="evict_first")
                        x = x7_raw.to(tl.float32)
                        wb = (s_base + 7) * 3
                        y0 += (tl.load(weights_ptr + wb + 0) * rstd7) * x
                        y1 += (tl.load(weights_ptr + wb + 1) * rstd7) * x
                        y2 += (tl.load(weights_ptr + wb + 2) * rstd7) * x
                g0 = tl.load(grad_out_ptr + g0_off + cols, eviction_policy="evict_first").to(tl.float32) * tl.load(
                    norm_w_ptr + cols
                ).to(tl.float32)
                g1 = tl.load(grad_out_ptr + g1_off + cols, eviction_policy="evict_first").to(tl.float32) * tl.load(
                    norm_w_ptr + hidden + cols
                ).to(tl.float32)
                g2 = tl.load(grad_out_ptr + g2_off + cols, eviction_policy="evict_first").to(tl.float32) * tl.load(
                    norm_w_ptr + 2 * hidden + cols
                ).to(tl.float32)
                dy0 = or0 * (g0 - cn0 * y0)
                dy1 = or1 * (g1 - cn1 * y1)
                dy2 = or2 * (g2 - cn2 * y2)
            else:
                dy0 = tl.load(grad_out_ptr + g0_off + cols, eviction_policy="evict_first").to(tl.float32)
                dy1 = tl.load(grad_out_ptr + g1_off + cols, eviction_policy="evict_first").to(tl.float32)
                dy2 = tl.load(grad_out_ptr + g2_off + cols, eviction_policy="evict_first").to(tl.float32)
            q0 = tl.load(queries_ptr + cols).to(tl.float32)
            q1 = tl.load(queries_ptr + hidden + cols).to(tl.float32)
            q2 = tl.load(queries_ptr + 2 * hidden + cols).to(tl.float32)

            if (write_mask & 256) != 0:
                if not FUSE_RMS_NORM:
                    xp = tl.load(partial_ptr + p_off + cols, eviction_policy="evict_first").to(tl.float32)
                dxp = cp0 * dy0 + cp1 * dy1 + cp2 * dy2 + cdap0 * q0 + cdap1 * q1 + cdap2 * q2 - pp * xp
                if HAS_SKIP_DXP:
                    dxp += tl.load(skip_dxp_ptr + p_off + cols, eviction_policy="evict_first").to(tl.float32)
                tl.store(
                    dx_partial_ptr + p_off + cols,
                    dxp.to(dx_partial_ptr.dtype.element_ty),
                    eviction_policy="evict_first",
                )
            if (write_mask & 1) != 0:
                x = (
                    x0_raw.to(tl.float32)
                    if FUSE_RMS_NORM
                    else tl.load(b0_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                )
                if HOIST_C:
                    dx = c0_0 * dy0 + c0_1 * dy1 + c0_2 * dy2 + cda0_0 * q0 + cda0_1 * q1 + cda0_2 * q2 - p0 * x
                else:
                    wb = (s_base + 0) * 3
                    dx = (
                        (rstd0 * tl.load(weights_ptr + wb + 0)) * dy0
                        + (rstd0 * tl.load(weights_ptr + wb + 1)) * dy1
                        + (rstd0 * tl.load(weights_ptr + wb + 2)) * dy2
                        + cda0_0 * q0
                        + cda0_1 * q1
                        + cda0_2 * q2
                        - p0 * x
                    )
                if ACCUM_DX_BLOCKS:
                    dx += tl.load(dx0_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                tl.store(dx0_ptr + b_off + cols, dx.to(dx0_ptr.dtype.element_ty), eviction_policy="evict_first")
            if (write_mask & 2) != 0:
                x = (
                    x1_raw.to(tl.float32)
                    if FUSE_RMS_NORM
                    else tl.load(b1_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                )
                if HOIST_C:
                    dx = c1_0 * dy0 + c1_1 * dy1 + c1_2 * dy2 + cda1_0 * q0 + cda1_1 * q1 + cda1_2 * q2 - p1 * x
                else:
                    wb = (s_base + 1) * 3
                    dx = (
                        (rstd1 * tl.load(weights_ptr + wb + 0)) * dy0
                        + (rstd1 * tl.load(weights_ptr + wb + 1)) * dy1
                        + (rstd1 * tl.load(weights_ptr + wb + 2)) * dy2
                        + cda1_0 * q0
                        + cda1_1 * q1
                        + cda1_2 * q2
                        - p1 * x
                    )
                if ACCUM_DX_BLOCKS:
                    dx += tl.load(dx1_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                tl.store(dx1_ptr + b_off + cols, dx.to(dx1_ptr.dtype.element_ty), eviction_policy="evict_first")
            if MAX_BLOCKS > 2:
                if (write_mask & 4) != 0:
                    x = (
                        x2_raw.to(tl.float32)
                        if FUSE_RMS_NORM
                        else tl.load(b2_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    )
                    if HOIST_C:
                        dx = c2_0 * dy0 + c2_1 * dy1 + c2_2 * dy2 + cda2_0 * q0 + cda2_1 * q1 + cda2_2 * q2 - p2 * x
                    else:
                        wb = (s_base + 2) * 3
                        dx = (
                            (rstd2 * tl.load(weights_ptr + wb + 0)) * dy0
                            + (rstd2 * tl.load(weights_ptr + wb + 1)) * dy1
                            + (rstd2 * tl.load(weights_ptr + wb + 2)) * dy2
                            + cda2_0 * q0
                            + cda2_1 * q1
                            + cda2_2 * q2
                            - p2 * x
                        )
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(dx2_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx2_ptr + b_off + cols, dx.to(dx2_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 8) != 0:
                    x = (
                        x3_raw.to(tl.float32)
                        if FUSE_RMS_NORM
                        else tl.load(b3_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    )
                    if HOIST_C:
                        dx = c3_0 * dy0 + c3_1 * dy1 + c3_2 * dy2 + cda3_0 * q0 + cda3_1 * q1 + cda3_2 * q2 - p3 * x
                    else:
                        wb = (s_base + 3) * 3
                        dx = (
                            (rstd3 * tl.load(weights_ptr + wb + 0)) * dy0
                            + (rstd3 * tl.load(weights_ptr + wb + 1)) * dy1
                            + (rstd3 * tl.load(weights_ptr + wb + 2)) * dy2
                            + cda3_0 * q0
                            + cda3_1 * q1
                            + cda3_2 * q2
                            - p3 * x
                        )
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(dx3_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx3_ptr + b_off + cols, dx.to(dx3_ptr.dtype.element_ty), eviction_policy="evict_first")
            if MAX_BLOCKS > 4:
                if (write_mask & 16) != 0:
                    x = (
                        x4_raw.to(tl.float32)
                        if FUSE_RMS_NORM
                        else tl.load(b4_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    )
                    wb = (s_base + 4) * 3
                    dx = (
                        (rstd4 * tl.load(weights_ptr + wb + 0)) * dy0
                        + (rstd4 * tl.load(weights_ptr + wb + 1)) * dy1
                        + (rstd4 * tl.load(weights_ptr + wb + 2)) * dy2
                        + cda4_0 * q0
                        + cda4_1 * q1
                        + cda4_2 * q2
                        - p4 * x
                    )
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(dx4_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx4_ptr + b_off + cols, dx.to(dx4_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 32) != 0:
                    x = (
                        x5_raw.to(tl.float32)
                        if FUSE_RMS_NORM
                        else tl.load(b5_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    )
                    wb = (s_base + 5) * 3
                    dx = (
                        (rstd5 * tl.load(weights_ptr + wb + 0)) * dy0
                        + (rstd5 * tl.load(weights_ptr + wb + 1)) * dy1
                        + (rstd5 * tl.load(weights_ptr + wb + 2)) * dy2
                        + cda5_0 * q0
                        + cda5_1 * q1
                        + cda5_2 * q2
                        - p5 * x
                    )
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(dx5_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx5_ptr + b_off + cols, dx.to(dx5_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 64) != 0:
                    x = (
                        x6_raw.to(tl.float32)
                        if FUSE_RMS_NORM
                        else tl.load(b6_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    )
                    wb = (s_base + 6) * 3
                    dx = (
                        (rstd6 * tl.load(weights_ptr + wb + 0)) * dy0
                        + (rstd6 * tl.load(weights_ptr + wb + 1)) * dy1
                        + (rstd6 * tl.load(weights_ptr + wb + 2)) * dy2
                        + cda6_0 * q0
                        + cda6_1 * q1
                        + cda6_2 * q2
                        - p6 * x
                    )
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(dx6_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx6_ptr + b_off + cols, dx.to(dx6_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 128) != 0:
                    x = (
                        x7_raw.to(tl.float32)
                        if FUSE_RMS_NORM
                        else tl.load(b7_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    )
                    wb = (s_base + 7) * 3
                    dx = (
                        (rstd7 * tl.load(weights_ptr + wb + 0)) * dy0
                        + (rstd7 * tl.load(weights_ptr + wb + 1)) * dy1
                        + (rstd7 * tl.load(weights_ptr + wb + 2)) * dy2
                        + cda7_0 * q0
                        + cda7_1 * q1
                        + cda7_2 * q2
                        - p7 * x
                    )
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(dx7_ptr + b_off + cols, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx7_ptr + b_off + cols, dx.to(dx7_ptr.dtype.element_ty), eviction_policy="evict_first")


@triton.jit(do_not_specialize=["num_rows", "num_blocks", "block_row_stride"])
def _residual_fused_fwd_kernel(
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    b4_ptr,
    b5_ptr,
    b6_ptr,
    b7_ptr,
    partial_ptr,
    queries_ptr,
    norm_w_ptr,
    rstd_ptr,
    logits_ptr,
    weights_ptr,
    out_rstd_ptr,
    out_ptr,
    num_rows,
    num_blocks,
    block_row_stride,
    hidden,
    eps,
    norm_eps,
    scale,
    FUSE_RMS_NORM: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    SAVE_STATS: tl.constexpr,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-CTA L2-resident forward over up to 8 direct block pointers plus ``partial``."""
    row = tl.program_id(0).to(tl.int64)
    b_off = row * block_row_stride
    p_off = row * hidden
    total_states = num_blocks + 1

    sq0 = tl.full([], 0.0, tl.float32)
    sq1 = tl.full([], 0.0, tl.float32)
    sq2 = tl.full([], 0.0, tl.float32)
    sq3 = tl.full([], 0.0, tl.float32)
    sq4 = tl.full([], 0.0, tl.float32)
    sq5 = tl.full([], 0.0, tl.float32)
    sq6 = tl.full([], 0.0, tl.float32)
    sq7 = tl.full([], 0.0, tl.float32)
    sq_p = tl.full([], 0.0, tl.float32)

    if NUM_Q == 1:
        dot0 = tl.full([], 0.0, tl.float32)
        dot1 = tl.full([], 0.0, tl.float32)
        dot2 = tl.full([], 0.0, tl.float32)
        dot3 = tl.full([], 0.0, tl.float32)
        dot4 = tl.full([], 0.0, tl.float32)
        dot5 = tl.full([], 0.0, tl.float32)
        dot6 = tl.full([], 0.0, tl.float32)
        dot7 = tl.full([], 0.0, tl.float32)
        dot_p = tl.full([], 0.0, tl.float32)

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            qv = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
            sq_p = tl.sum(xp * xp, axis=0)
            dot_p = tl.sum(xp * qv, axis=0)
            if num_blocks > 0:
                x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq0 = tl.sum(x * x, axis=0)
                dot0 = tl.sum(x * qv, axis=0)
            if num_blocks > 1:
                x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq1 = tl.sum(x * x, axis=0)
                dot1 = tl.sum(x * qv, axis=0)
            if num_blocks > 2:
                x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq2 = tl.sum(x * x, axis=0)
                dot2 = tl.sum(x * qv, axis=0)
            if num_blocks > 3:
                x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq3 = tl.sum(x * x, axis=0)
                dot3 = tl.sum(x * qv, axis=0)
            if num_blocks > 4:
                x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq4 = tl.sum(x * x, axis=0)
                dot4 = tl.sum(x * qv, axis=0)
            if num_blocks > 5:
                x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq5 = tl.sum(x * x, axis=0)
                dot5 = tl.sum(x * qv, axis=0)
            if num_blocks > 6:
                x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq6 = tl.sum(x * x, axis=0)
                dot6 = tl.sum(x * qv, axis=0)
            if num_blocks > 7:
                x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq7 = tl.sum(x * x, axis=0)
                dot7 = tl.sum(x * qv, axis=0)
        else:
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                qv = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq_p += tl.sum(xp * xp, axis=0)
                dot_p += tl.sum(xp * qv, axis=0)
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq0 += tl.sum(x * x, axis=0)
                    dot0 += tl.sum(x * qv, axis=0)
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq1 += tl.sum(x * x, axis=0)
                    dot1 += tl.sum(x * qv, axis=0)
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq2 += tl.sum(x * x, axis=0)
                    dot2 += tl.sum(x * qv, axis=0)
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq3 += tl.sum(x * x, axis=0)
                    dot3 += tl.sum(x * qv, axis=0)
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq4 += tl.sum(x * x, axis=0)
                    dot4 += tl.sum(x * qv, axis=0)
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq5 += tl.sum(x * x, axis=0)
                    dot5 += tl.sum(x * qv, axis=0)
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq6 += tl.sum(x * x, axis=0)
                    dot6 += tl.sum(x * qv, axis=0)
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq7 += tl.sum(x * x, axis=0)
                    dot7 += tl.sum(x * qv, axis=0)

        inv_h = 1.0 / hidden
        rstd_p = tl.rsqrt(sq_p * inv_h + eps)
        lp = dot_p * (rstd_p * scale)
        rstd0 = tl.rsqrt(sq0 * inv_h + eps)
        l0 = dot0 * (rstd0 * scale)
        rstd1 = tl.rsqrt(sq1 * inv_h + eps)
        rstd2 = tl.rsqrt(sq2 * inv_h + eps)
        rstd3 = tl.rsqrt(sq3 * inv_h + eps)
        rstd4 = tl.rsqrt(sq4 * inv_h + eps)
        rstd5 = tl.rsqrt(sq5 * inv_h + eps)
        rstd6 = tl.rsqrt(sq6 * inv_h + eps)
        rstd7 = tl.rsqrt(sq7 * inv_h + eps)
        l1 = dot1 * (rstd1 * scale)
        l2 = dot2 * (rstd2 * scale)
        l3 = dot3 * (rstd3 * scale)
        l4 = dot4 * (rstd4 * scale)
        l5 = dot5 * (rstd5 * scale)
        l6 = dot6 * (rstd6 * scale)
        l7 = dot7 * (rstd7 * scale)

        m_max = lp
        if num_blocks > 0:
            m_max = tl.maximum(m_max, l0)
        if num_blocks > 1:
            m_max = tl.maximum(m_max, l1)
        if num_blocks > 2:
            m_max = tl.maximum(m_max, l2)
        if num_blocks > 3:
            m_max = tl.maximum(m_max, l3)
        if num_blocks > 4:
            m_max = tl.maximum(m_max, l4)
        if num_blocks > 5:
            m_max = tl.maximum(m_max, l5)
        if num_blocks > 6:
            m_max = tl.maximum(m_max, l6)
        if num_blocks > 7:
            m_max = tl.maximum(m_max, l7)

        ep = tl.exp(lp - m_max)
        e0 = tl.where(num_blocks > 0, tl.exp(l0 - m_max), 0.0)
        e1 = tl.where(num_blocks > 1, tl.exp(l1 - m_max), 0.0)
        e2 = tl.where(num_blocks > 2, tl.exp(l2 - m_max), 0.0)
        e3 = tl.where(num_blocks > 3, tl.exp(l3 - m_max), 0.0)
        e4 = tl.where(num_blocks > 4, tl.exp(l4 - m_max), 0.0)
        e5 = tl.where(num_blocks > 5, tl.exp(l5 - m_max), 0.0)
        e6 = tl.where(num_blocks > 6, tl.exp(l6 - m_max), 0.0)
        e7 = tl.where(num_blocks > 7, tl.exp(l7 - m_max), 0.0)
        e_sum = ep + e0
        e_sum = e_sum + e1 + e2
        e_sum = e_sum + e3 + e4 + e5 + e6 + e7
        inv_sum = 1.0 / e_sum

        wp = ep * inv_sum
        w0 = e0 * inv_sum
        w1 = e1 * inv_sum
        w2 = e2 * inv_sum
        w3 = e3 * inv_sum
        w4 = e4 * inv_sum
        w5 = e5 * inv_sum
        w6 = e6 * inv_sum
        w7 = e7 * inv_sum

        if SAVE_STATS:
            s_base = row * total_states
            tl.store(rstd_ptr + s_base + num_blocks, rstd_p)
            tl.store(logits_ptr + s_base + num_blocks, lp)
            tl.store(weights_ptr + s_base + num_blocks, wp)
            if num_blocks > 0:
                tl.store(rstd_ptr + s_base + 0, rstd0)
                tl.store(logits_ptr + s_base + 0, l0)
                tl.store(weights_ptr + s_base + 0, w0)
            if num_blocks > 1:
                tl.store(rstd_ptr + s_base + 1, rstd1)
                tl.store(logits_ptr + s_base + 1, l1)
                tl.store(weights_ptr + s_base + 1, w1)
            if num_blocks > 2:
                tl.store(rstd_ptr + s_base + 2, rstd2)
                tl.store(logits_ptr + s_base + 2, l2)
                tl.store(weights_ptr + s_base + 2, w2)
            if num_blocks > 3:
                tl.store(rstd_ptr + s_base + 3, rstd3)
                tl.store(logits_ptr + s_base + 3, l3)
                tl.store(weights_ptr + s_base + 3, w3)
            if num_blocks > 4:
                tl.store(rstd_ptr + s_base + 4, rstd4)
                tl.store(logits_ptr + s_base + 4, l4)
                tl.store(weights_ptr + s_base + 4, w4)
            if num_blocks > 5:
                tl.store(rstd_ptr + s_base + 5, rstd5)
                tl.store(logits_ptr + s_base + 5, l5)
                tl.store(weights_ptr + s_base + 5, w5)
            if num_blocks > 6:
                tl.store(rstd_ptr + s_base + 6, rstd6)
                tl.store(logits_ptr + s_base + 6, l6)
                tl.store(weights_ptr + s_base + 6, w6)
            if num_blocks > 7:
                tl.store(rstd_ptr + s_base + 7, rstd7)
                tl.store(logits_ptr + s_base + 7, l7)
                tl.store(weights_ptr + s_base + 7, w7)

        cp = wp * rstd_p
        c0 = w0 * rstd0
        c1 = w1 * rstd1
        c2 = w2 * rstd2
        c3 = w3 * rstd3
        c4 = w4 * rstd4
        c5 = w5 * rstd5
        c6 = w6 * rstd6
        c7 = w7 * rstd7

        if SINGLE_TILE:
            acc = cp * xp
            if num_blocks > 0:
                acc += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 1:
                acc += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 2:
                acc += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 3:
                acc += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 4:
                acc += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 5:
                acc += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 6:
                acc += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 7:
                acc += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if FUSE_RMS_NORM:
                out_rstd = tl.rsqrt(tl.sum(acc * acc, axis=0) * inv_h + norm_eps)
                if SAVE_STATS:
                    tl.store(out_rstd_ptr + row, out_rstd)
                nw = tl.load(norm_w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                tl.store(
                    out_ptr + p_off + cols,
                    (acc * out_rstd * nw).to(out_ptr.dtype.element_ty),
                    mask=in_col,
                )
            else:
                tl.store(out_ptr + p_off + cols, acc, mask=in_col)
        elif FUSE_RMS_NORM:
            sq_y = tl.full([], 0.0, tl.float32)
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                acc = cp * tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 0:
                    acc += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 1:
                    acc += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 2:
                    acc += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 3:
                    acc += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 4:
                    acc += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 5:
                    acc += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 6:
                    acc += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 7:
                    acc += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq_y += tl.sum(acc * acc, axis=0)
            out_rstd = tl.rsqrt(sq_y * inv_h + norm_eps)
            if SAVE_STATS:
                tl.store(out_rstd_ptr + row, out_rstd)

            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                acc = cp * tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 0:
                    acc += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 1:
                    acc += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 2:
                    acc += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 3:
                    acc += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 4:
                    acc += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 5:
                    acc += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 6:
                    acc += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 7:
                    acc += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                nw = tl.load(norm_w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                tl.store(out_ptr + p_off + cols, (acc * out_rstd * nw).to(out_ptr.dtype.element_ty), mask=in_col)
        else:
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                acc = cp * tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 0:
                    acc += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 1:
                    acc += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 2:
                    acc += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 3:
                    acc += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 4:
                    acc += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 5:
                    acc += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 6:
                    acc += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 7:
                    acc += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                tl.store(out_ptr + p_off + cols, acc, mask=in_col)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q
        dot0 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot1 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot2 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot3 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot4 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot5 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot6 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot7 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot_p = tl.zeros((Q_PAD,), dtype=tl.float32)

        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            qv = tl.load(
                queries_ptr + q_idx[:, None] * hidden + cols[None, :],
                mask=q_mask[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
            sq_p += tl.sum(xp * xp, axis=0)
            dot_p += tl.sum(qv * xp[None, :], axis=1)
            if num_blocks > 0:
                x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq0 += tl.sum(x * x, axis=0)
                dot0 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 1:
                x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq1 += tl.sum(x * x, axis=0)
                dot1 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 2:
                x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq2 += tl.sum(x * x, axis=0)
                dot2 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 3:
                x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq3 += tl.sum(x * x, axis=0)
                dot3 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 4:
                x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq4 += tl.sum(x * x, axis=0)
                dot4 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 5:
                x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq5 += tl.sum(x * x, axis=0)
                dot5 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 6:
                x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq6 += tl.sum(x * x, axis=0)
                dot6 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 7:
                x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq7 += tl.sum(x * x, axis=0)
                dot7 += tl.sum(qv * x[None, :], axis=1)

        inv_h = 1.0 / hidden
        rstd_p = tl.rsqrt(sq_p * inv_h + eps)
        lp = dot_p * (rstd_p * scale)
        rstd0 = tl.full([], 0.0, tl.float32)
        rstd1 = tl.full([], 0.0, tl.float32)
        rstd2 = tl.full([], 0.0, tl.float32)
        rstd3 = tl.full([], 0.0, tl.float32)
        rstd4 = tl.full([], 0.0, tl.float32)
        rstd5 = tl.full([], 0.0, tl.float32)
        rstd6 = tl.full([], 0.0, tl.float32)
        rstd7 = tl.full([], 0.0, tl.float32)
        z_q = tl.zeros((Q_PAD,), dtype=tl.float32)
        l0 = z_q
        l1 = z_q
        l2 = z_q
        l3 = z_q
        l4 = z_q
        l5 = z_q
        l6 = z_q
        l7 = z_q
        m_max = lp
        if num_blocks > 0:
            rstd0 = tl.rsqrt(sq0 * inv_h + eps)
            l0 = dot0 * (rstd0 * scale)
            m_max = tl.maximum(m_max, l0)
        if num_blocks > 1:
            rstd1 = tl.rsqrt(sq1 * inv_h + eps)
            l1 = dot1 * (rstd1 * scale)
            m_max = tl.maximum(m_max, l1)
        if num_blocks > 2:
            rstd2 = tl.rsqrt(sq2 * inv_h + eps)
            l2 = dot2 * (rstd2 * scale)
            m_max = tl.maximum(m_max, l2)
        if num_blocks > 3:
            rstd3 = tl.rsqrt(sq3 * inv_h + eps)
            l3 = dot3 * (rstd3 * scale)
            m_max = tl.maximum(m_max, l3)
        if num_blocks > 4:
            rstd4 = tl.rsqrt(sq4 * inv_h + eps)
            l4 = dot4 * (rstd4 * scale)
            m_max = tl.maximum(m_max, l4)
        if num_blocks > 5:
            rstd5 = tl.rsqrt(sq5 * inv_h + eps)
            l5 = dot5 * (rstd5 * scale)
            m_max = tl.maximum(m_max, l5)
        if num_blocks > 6:
            rstd6 = tl.rsqrt(sq6 * inv_h + eps)
            l6 = dot6 * (rstd6 * scale)
            m_max = tl.maximum(m_max, l6)
        if num_blocks > 7:
            rstd7 = tl.rsqrt(sq7 * inv_h + eps)
            l7 = dot7 * (rstd7 * scale)
            m_max = tl.maximum(m_max, l7)

        ep = tl.exp(lp - m_max)
        e0 = z_q
        e1 = z_q
        e2 = z_q
        e3 = z_q
        e4 = z_q
        e5 = z_q
        e6 = z_q
        e7 = z_q
        if num_blocks > 0:
            e0 = tl.exp(l0 - m_max)
        if num_blocks > 1:
            e1 = tl.exp(l1 - m_max)
        if num_blocks > 2:
            e2 = tl.exp(l2 - m_max)
        if num_blocks > 3:
            e3 = tl.exp(l3 - m_max)
        if num_blocks > 4:
            e4 = tl.exp(l4 - m_max)
        if num_blocks > 5:
            e5 = tl.exp(l5 - m_max)
        if num_blocks > 6:
            e6 = tl.exp(l6 - m_max)
        if num_blocks > 7:
            e7 = tl.exp(l7 - m_max)
        inv_sum = 1.0 / (ep + e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7)

        wp = ep * inv_sum
        w0 = e0 * inv_sum
        w1 = e1 * inv_sum
        w2 = e2 * inv_sum
        w3 = e3 * inv_sum
        w4 = e4 * inv_sum
        w5 = e5 * inv_sum
        w6 = e6 * inv_sum
        w7 = e7 * inv_sum

        if SAVE_STATS:
            s_base = row * total_states
            tl.store(rstd_ptr + s_base + num_blocks, rstd_p)
            tl.store(logits_ptr + (s_base + num_blocks) * NUM_Q + q_idx, lp, mask=q_mask)
            tl.store(weights_ptr + (s_base + num_blocks) * NUM_Q + q_idx, wp, mask=q_mask)
            if num_blocks > 0:
                tl.store(rstd_ptr + s_base + 0, rstd0)
                tl.store(logits_ptr + (s_base + 0) * NUM_Q + q_idx, l0, mask=q_mask)
                tl.store(weights_ptr + (s_base + 0) * NUM_Q + q_idx, w0, mask=q_mask)
            if num_blocks > 1:
                tl.store(rstd_ptr + s_base + 1, rstd1)
                tl.store(logits_ptr + (s_base + 1) * NUM_Q + q_idx, l1, mask=q_mask)
                tl.store(weights_ptr + (s_base + 1) * NUM_Q + q_idx, w1, mask=q_mask)
            if num_blocks > 2:
                tl.store(rstd_ptr + s_base + 2, rstd2)
                tl.store(logits_ptr + (s_base + 2) * NUM_Q + q_idx, l2, mask=q_mask)
                tl.store(weights_ptr + (s_base + 2) * NUM_Q + q_idx, w2, mask=q_mask)
            if num_blocks > 3:
                tl.store(rstd_ptr + s_base + 3, rstd3)
                tl.store(logits_ptr + (s_base + 3) * NUM_Q + q_idx, l3, mask=q_mask)
                tl.store(weights_ptr + (s_base + 3) * NUM_Q + q_idx, w3, mask=q_mask)
            if num_blocks > 4:
                tl.store(rstd_ptr + s_base + 4, rstd4)
                tl.store(logits_ptr + (s_base + 4) * NUM_Q + q_idx, l4, mask=q_mask)
                tl.store(weights_ptr + (s_base + 4) * NUM_Q + q_idx, w4, mask=q_mask)
            if num_blocks > 5:
                tl.store(rstd_ptr + s_base + 5, rstd5)
                tl.store(logits_ptr + (s_base + 5) * NUM_Q + q_idx, l5, mask=q_mask)
                tl.store(weights_ptr + (s_base + 5) * NUM_Q + q_idx, w5, mask=q_mask)
            if num_blocks > 6:
                tl.store(rstd_ptr + s_base + 6, rstd6)
                tl.store(logits_ptr + (s_base + 6) * NUM_Q + q_idx, l6, mask=q_mask)
                tl.store(weights_ptr + (s_base + 6) * NUM_Q + q_idx, w6, mask=q_mask)
            if num_blocks > 7:
                tl.store(rstd_ptr + s_base + 7, rstd7)
                tl.store(logits_ptr + (s_base + 7) * NUM_Q + q_idx, l7, mask=q_mask)
                tl.store(weights_ptr + (s_base + 7) * NUM_Q + q_idx, w7, mask=q_mask)

        cp = wp * rstd_p
        c0 = w0 * rstd0
        c1 = w1 * rstd1
        c2 = w2 * rstd2
        c3 = w3 * rstd3
        c4 = w4 * rstd4
        c5 = w5 * rstd5
        c6 = w6 * rstd6
        c7 = w7 * rstd7

        if FUSE_RMS_NORM:
            sq_y_vec = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                acc = cp[:, None] * xp[None, :]
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c0[:, None] * x[None, :]
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c1[:, None] * x[None, :]
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c2[:, None] * x[None, :]
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c3[:, None] * x[None, :]
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c4[:, None] * x[None, :]
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c5[:, None] * x[None, :]
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c6[:, None] * x[None, :]
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c7[:, None] * x[None, :]
                sq_y_vec += acc * acc
            sq_y = tl.sum(sq_y_vec, axis=1)
            out_rstd = tl.rsqrt(sq_y * inv_h + norm_eps)
            if SAVE_STATS:
                tl.store(out_rstd_ptr + row * NUM_Q + q_idx, out_rstd, mask=q_mask)

            q_out_base = (q_idx[:, None].to(tl.int64) * num_rows + row) * hidden
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                acc = cp[:, None] * xp[None, :]
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c0[:, None] * x[None, :]
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c1[:, None] * x[None, :]
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c2[:, None] * x[None, :]
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c3[:, None] * x[None, :]
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c4[:, None] * x[None, :]
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c5[:, None] * x[None, :]
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c6[:, None] * x[None, :]
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c7[:, None] * x[None, :]
                nw = tl.load(
                    norm_w_ptr + q_idx[:, None] * hidden + cols[None, :],
                    mask=q_mask[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                tl.store(
                    out_ptr + q_out_base + cols[None, :],
                    (acc * out_rstd[:, None] * nw).to(out_ptr.dtype.element_ty),
                    mask=q_mask[:, None] & in_col[None, :],
                )
        else:
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                acc = cp[:, None] * xp[None, :]
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c0[:, None] * x[None, :]
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c1[:, None] * x[None, :]
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c2[:, None] * x[None, :]
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c3[:, None] * x[None, :]
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c4[:, None] * x[None, :]
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c5[:, None] * x[None, :]
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c6[:, None] * x[None, :]
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c7[:, None] * x[None, :]
                tl.store(
                    out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                    acc,
                    mask=q_mask[:, None] & in_col[None, :],
                )


@triton.jit(do_not_specialize=["num_rows", "num_blocks", "block_row_stride", "write_mask"])
def _residual_fused_bwd_kernel(
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    b4_ptr,
    b5_ptr,
    b6_ptr,
    b7_ptr,
    partial_ptr,
    queries_ptr,
    norm_w_ptr,
    grad_out_ptr,
    rstd_ptr,
    logits_ptr,
    weights_ptr,
    out_rstd_ptr,
    da_ptr,
    dnw_ptr,
    dx0_ptr,
    dx1_ptr,
    dx2_ptr,
    dx3_ptr,
    dx4_ptr,
    dx5_ptr,
    dx6_ptr,
    dx7_ptr,
    dx_partial_ptr,
    skip_dxp_ptr,
    num_rows,
    num_blocks,
    block_row_stride,
    write_mask,
    hidden,
    scale,
    FUSE_RMS_NORM: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    HAS_SKIP_DXP: tl.constexpr,
    ACCUM_DX_BLOCKS: tl.constexpr,
    SAVE_DA: tl.constexpr,
    SAVE_DNW: tl.constexpr,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-CTA L2-resident backward: computes ``dw``, softmax ``da``, RMSNorm ``proj`` in registers, and ``dx``."""
    row = tl.program_id(0).to(tl.int64)
    b_off = row * block_row_stride
    p_off = row * hidden
    total_states = num_blocks + 1
    s_base = row * total_states
    inv_h = 1.0 / hidden

    z_s = tl.full([], 0.0, tl.float32)
    rstd_p = tl.load(rstd_ptr + s_base + num_blocks)
    rstd0 = tl.load(rstd_ptr + s_base + 0, mask=num_blocks > 0, other=0.0)
    rstd1 = tl.load(rstd_ptr + s_base + 1, mask=num_blocks > 1, other=0.0)
    rstd2 = tl.load(rstd_ptr + s_base + 2, mask=num_blocks > 2, other=0.0)
    rstd3 = tl.load(rstd_ptr + s_base + 3, mask=num_blocks > 3, other=0.0)
    rstd4 = tl.load(rstd_ptr + s_base + 4, mask=num_blocks > 4, other=0.0)
    rstd5 = tl.load(rstd_ptr + s_base + 5, mask=num_blocks > 5, other=0.0)
    rstd6 = tl.load(rstd_ptr + s_base + 6, mask=num_blocks > 6, other=0.0)
    rstd7 = tl.load(rstd_ptr + s_base + 7, mask=num_blocks > 7, other=0.0)

    if NUM_Q == 1:
        wp = tl.load(weights_ptr + s_base + num_blocks)
        w0 = tl.load(weights_ptr + s_base + 0, mask=num_blocks > 0, other=0.0)
        w1 = tl.load(weights_ptr + s_base + 1, mask=num_blocks > 1, other=0.0)
        w2 = tl.load(weights_ptr + s_base + 2, mask=num_blocks > 2, other=0.0)
        w3 = tl.load(weights_ptr + s_base + 3, mask=num_blocks > 3, other=0.0)
        w4 = tl.load(weights_ptr + s_base + 4, mask=num_blocks > 4, other=0.0)
        w5 = tl.load(weights_ptr + s_base + 5, mask=num_blocks > 5, other=0.0)
        w6 = tl.load(weights_ptr + s_base + 6, mask=num_blocks > 6, other=0.0)
        w7 = tl.load(weights_ptr + s_base + 7, mask=num_blocks > 7, other=0.0)

        dwp = z_s
        dw0 = z_s
        dw1 = z_s
        dw2 = z_s
        dw3 = z_s
        dw4 = z_s
        dw5 = z_s
        dw6 = z_s
        dw7 = z_s

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if FUSE_RMS_NORM:
                out_rstd = tl.load(out_rstd_ptr + row)
                cp = wp * rstd_p
                c0 = w0 * rstd0
                c1 = w1 * rstd1
                c2 = w2 * rstd2
                c3 = w3 * rstd3
                c4 = w4 * rstd4
                c5 = w5 * rstd5
                c6 = w6 * rstd6
                c7 = w7 * rstd7
                y = cp * xp
                if num_blocks > 0:
                    y += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 1:
                    y += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 2:
                    y += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 3:
                    y += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 4:
                    y += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 5:
                    y += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 6:
                    y += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 7:
                    y += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                dz = tl.load(grad_out_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if SAVE_DNW:
                    slot = row & _DNW_STRIPE_MASK
                    tl.atomic_add(dnw_ptr + slot * hidden + cols, dz * y * out_rstd, mask=in_col)
                nw = tl.load(norm_w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                g = dz * nw
                gy_dot = tl.sum(g * y, axis=0)
                c_norm = gy_dot * inv_h * out_rstd * out_rstd
                dy = out_rstd * (g - c_norm * y)
            else:
                dy = tl.load(grad_out_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
            dwp = tl.sum(dy * xp, axis=0) * rstd_p
            if num_blocks > 0:
                dw0 = (
                    tl.sum(dy * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd0
                )
            if num_blocks > 1:
                dw1 = (
                    tl.sum(dy * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd1
                )
            if num_blocks > 2:
                dw2 = (
                    tl.sum(dy * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd2
                )
            if num_blocks > 3:
                dw3 = (
                    tl.sum(dy * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd3
                )
            if num_blocks > 4:
                dw4 = (
                    tl.sum(dy * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd4
                )
            if num_blocks > 5:
                dw5 = (
                    tl.sum(dy * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd5
                )
            if num_blocks > 6:
                dw6 = (
                    tl.sum(dy * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd6
                )
            if num_blocks > 7:
                dw7 = (
                    tl.sum(dy * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd7
                )
        elif FUSE_RMS_NORM:
            out_rstd = tl.load(out_rstd_ptr + row)
            cp = wp * rstd_p
            c0 = w0 * rstd0
            c1 = w1 * rstd1
            c2 = w2 * rstd2
            c3 = w3 * rstd3
            c4 = w4 * rstd4
            c5 = w5 * rstd5
            c6 = w6 * rstd6
            c7 = w7 * rstd7
            gy_dot = tl.full([], 0.0, tl.float32)
            yxp = tl.full([], 0.0, tl.float32)
            yx0 = tl.full([], 0.0, tl.float32)
            yx1 = tl.full([], 0.0, tl.float32)
            yx2 = tl.full([], 0.0, tl.float32)
            yx3 = tl.full([], 0.0, tl.float32)
            yx4 = tl.full([], 0.0, tl.float32)
            yx5 = tl.full([], 0.0, tl.float32)
            yx6 = tl.full([], 0.0, tl.float32)
            yx7 = tl.full([], 0.0, tl.float32)
            slot = row & _DNW_STRIPE_MASK

            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                y = cp * xp
                if num_blocks > 0:
                    y += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 1:
                    y += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 2:
                    y += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 3:
                    y += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 4:
                    y += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 5:
                    y += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 6:
                    y += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 7:
                    y += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                dz = tl.load(grad_out_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                nw = tl.load(norm_w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                g = dz * nw
                gy_dot += tl.sum(g * y, axis=0)
                if SAVE_DNW:
                    tl.atomic_add(dnw_ptr + slot * hidden + cols, dz * y * out_rstd, mask=in_col)
                dwp += tl.sum(g * xp, axis=0)
                yxp += tl.sum(y * xp, axis=0)
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw0 += tl.sum(g * x, axis=0)
                    yx0 += tl.sum(y * x, axis=0)
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw1 += tl.sum(g * x, axis=0)
                    yx1 += tl.sum(y * x, axis=0)
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw2 += tl.sum(g * x, axis=0)
                    yx2 += tl.sum(y * x, axis=0)
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw3 += tl.sum(g * x, axis=0)
                    yx3 += tl.sum(y * x, axis=0)
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw4 += tl.sum(g * x, axis=0)
                    yx4 += tl.sum(y * x, axis=0)
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw5 += tl.sum(g * x, axis=0)
                    yx5 += tl.sum(y * x, axis=0)
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw6 += tl.sum(g * x, axis=0)
                    yx6 += tl.sum(y * x, axis=0)
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw7 += tl.sum(g * x, axis=0)
                    yx7 += tl.sum(y * x, axis=0)

            c_norm = gy_dot * inv_h * out_rstd * out_rstd
            s_norm = out_rstd * c_norm
            dwp = (out_rstd * dwp - s_norm * yxp) * rstd_p
            dw0 = (out_rstd * dw0 - s_norm * yx0) * rstd0
            dw1 = (out_rstd * dw1 - s_norm * yx1) * rstd1
            dw2 = (out_rstd * dw2 - s_norm * yx2) * rstd2
            dw3 = (out_rstd * dw3 - s_norm * yx3) * rstd3
            dw4 = (out_rstd * dw4 - s_norm * yx4) * rstd4
            dw5 = (out_rstd * dw5 - s_norm * yx5) * rstd5
            dw6 = (out_rstd * dw6 - s_norm * yx6) * rstd6
            dw7 = (out_rstd * dw7 - s_norm * yx7) * rstd7
        else:
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                dy = tl.load(grad_out_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                dwp += tl.sum(dy * xp, axis=0)
                if num_blocks > 0:
                    dw0 += tl.sum(dy * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 1:
                    dw1 += tl.sum(dy * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 2:
                    dw2 += tl.sum(dy * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 3:
                    dw3 += tl.sum(dy * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 4:
                    dw4 += tl.sum(dy * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 5:
                    dw5 += tl.sum(dy * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 6:
                    dw6 += tl.sum(dy * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 7:
                    dw7 += tl.sum(dy * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)

            dwp *= rstd_p
            dw0 *= rstd0
            dw1 *= rstd1
            dw2 *= rstd2
            dw3 *= rstd3
            dw4 *= rstd4
            dw5 *= rstd5
            dw6 *= rstd6
            dw7 *= rstd7
        wdw_sum = wp * dwp + w0 * dw0
        wdw_sum = wdw_sum + w1 * dw1 + w2 * dw2
        wdw_sum = wdw_sum + w3 * dw3 + w4 * dw4 + w5 * dw5 + w6 * dw6 + w7 * dw7

        dap = wp * (dwp - wdw_sum)
        da0 = w0 * (dw0 - wdw_sum)
        da1 = w1 * (dw1 - wdw_sum)
        da2 = w2 * (dw2 - wdw_sum)
        da3 = w3 * (dw3 - wdw_sum)
        da4 = w4 * (dw4 - wdw_sum)
        da5 = w5 * (dw5 - wdw_sum)
        da6 = w6 * (dw6 - wdw_sum)
        da7 = w7 * (dw7 - wdw_sum)

        if SAVE_DA:
            tl.store(da_ptr + s_base + num_blocks, dap)
            if num_blocks > 0:
                tl.store(da_ptr + s_base + 0, da0)
            if num_blocks > 1:
                tl.store(da_ptr + s_base + 1, da1)
            if num_blocks > 2:
                tl.store(da_ptr + s_base + 2, da2)
            if num_blocks > 3:
                tl.store(da_ptr + s_base + 3, da3)
            if num_blocks > 4:
                tl.store(da_ptr + s_base + 4, da4)
            if num_blocks > 5:
                tl.store(da_ptr + s_base + 5, da5)
            if num_blocks > 6:
                tl.store(da_ptr + s_base + 6, da6)
            if num_blocks > 7:
                tl.store(da_ptr + s_base + 7, da7)

        if write_mask != 0:
            if SINGLE_TILE:
                qv = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                if (write_mask & 256) != 0:
                    lp = tl.load(logits_ptr + s_base + num_blocks)
                    pp = (wp * dwp + dap * lp) * inv_h * rstd_p * rstd_p
                    dxp = (rstd_p * wp) * dy + ((rstd_p * scale) * dap) * qv - pp * xp
                    if HAS_SKIP_DXP:
                        dxp += tl.load(
                            skip_dxp_ptr + p_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx_partial_ptr + p_off + cols,
                        dxp.to(dx_partial_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 1) != 0:
                    l0 = tl.load(logits_ptr + s_base + 0)
                    p0 = (w0 * dw0 + da0 * l0) * inv_h * rstd0 * rstd0
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    dx = (rstd0 * w0) * dy + ((rstd0 * scale) * da0) * qv - p0 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx0_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx0_ptr + b_off + cols,
                        dx.to(dx0_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 2) != 0:
                    l1 = tl.load(logits_ptr + s_base + 1)
                    p1 = (w1 * dw1 + da1 * l1) * inv_h * rstd1 * rstd1
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    dx = (rstd1 * w1) * dy + ((rstd1 * scale) * da1) * qv - p1 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx1_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx1_ptr + b_off + cols,
                        dx.to(dx1_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 4) != 0:
                    l2 = tl.load(logits_ptr + s_base + 2)
                    p2 = (w2 * dw2 + da2 * l2) * inv_h * rstd2 * rstd2
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    dx = (rstd2 * w2) * dy + ((rstd2 * scale) * da2) * qv - p2 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx2_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx2_ptr + b_off + cols,
                        dx.to(dx2_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 8) != 0:
                    l3 = tl.load(logits_ptr + s_base + 3)
                    p3 = (w3 * dw3 + da3 * l3) * inv_h * rstd3 * rstd3
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    dx = (rstd3 * w3) * dy + ((rstd3 * scale) * da3) * qv - p3 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx3_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx3_ptr + b_off + cols,
                        dx.to(dx3_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 16) != 0:
                    l4 = tl.load(logits_ptr + s_base + 4)
                    p4 = (w4 * dw4 + da4 * l4) * inv_h * rstd4 * rstd4
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    dx = (rstd4 * w4) * dy + ((rstd4 * scale) * da4) * qv - p4 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx4_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx4_ptr + b_off + cols,
                        dx.to(dx4_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 32) != 0:
                    l5 = tl.load(logits_ptr + s_base + 5)
                    p5 = (w5 * dw5 + da5 * l5) * inv_h * rstd5 * rstd5
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    dx = (rstd5 * w5) * dy + ((rstd5 * scale) * da5) * qv - p5 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx5_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx5_ptr + b_off + cols,
                        dx.to(dx5_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 64) != 0:
                    l6 = tl.load(logits_ptr + s_base + 6)
                    p6 = (w6 * dw6 + da6 * l6) * inv_h * rstd6 * rstd6
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    dx = (rstd6 * w6) * dy + ((rstd6 * scale) * da6) * qv - p6 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx6_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx6_ptr + b_off + cols,
                        dx.to(dx6_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 128) != 0:
                    l7 = tl.load(logits_ptr + s_base + 7)
                    p7 = (w7 * dw7 + da7 * l7) * inv_h * rstd7 * rstd7
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    dx = (rstd7 * w7) * dy + ((rstd7 * scale) * da7) * qv - p7 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx7_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx7_ptr + b_off + cols,
                        dx.to(dx7_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
            else:
                lp = tl.load(logits_ptr + s_base + num_blocks)
                l0 = tl.load(logits_ptr + s_base + 0, mask=num_blocks > 0, other=0.0)
                l1 = tl.load(logits_ptr + s_base + 1, mask=num_blocks > 1, other=0.0)
                l2 = tl.load(logits_ptr + s_base + 2, mask=num_blocks > 2, other=0.0)
                l3 = tl.load(logits_ptr + s_base + 3, mask=num_blocks > 3, other=0.0)
                l4 = tl.load(logits_ptr + s_base + 4, mask=num_blocks > 4, other=0.0)
                l5 = tl.load(logits_ptr + s_base + 5, mask=num_blocks > 5, other=0.0)
                l6 = tl.load(logits_ptr + s_base + 6, mask=num_blocks > 6, other=0.0)
                l7 = tl.load(logits_ptr + s_base + 7, mask=num_blocks > 7, other=0.0)
                pp = (wp * dwp + dap * lp) * inv_h * rstd_p * rstd_p
                p0 = (w0 * dw0 + da0 * l0) * inv_h * rstd0 * rstd0
                p1 = (w1 * dw1 + da1 * l1) * inv_h * rstd1 * rstd1
                p2 = (w2 * dw2 + da2 * l2) * inv_h * rstd2 * rstd2
                p3 = (w3 * dw3 + da3 * l3) * inv_h * rstd3 * rstd3
                p4 = (w4 * dw4 + da4 * l4) * inv_h * rstd4 * rstd4
                p5 = (w5 * dw5 + da5 * l5) * inv_h * rstd5 * rstd5
                p6 = (w6 * dw6 + da6 * l6) * inv_h * rstd6 * rstd6
                p7 = (w7 * dw7 + da7 * l7) * inv_h * rstd7 * rstd7
                cwp, cdap = rstd_p * wp, (rstd_p * scale) * dap
                cw0, cda0 = rstd0 * w0, (rstd0 * scale) * da0
                cw1, cda1 = rstd1 * w1, (rstd1 * scale) * da1
                cw2, cda2 = rstd2 * w2, (rstd2 * scale) * da2
                cw3, cda3 = rstd3 * w3, (rstd3 * scale) * da3
                cw4, cda4 = rstd4 * w4, (rstd4 * scale) * da4
                cw5, cda5 = rstd5 * w5, (rstd5 * scale) * da5
                cw6, cda6 = rstd6 * w6, (rstd6 * scale) * da6
                cw7, cda7 = rstd7 * w7, (rstd7 * scale) * da7
                for start in range(0, hidden, BLOCK_H):
                    cols = start + tl.arange(0, BLOCK_H)
                    in_col = cols < hidden
                    if FUSE_RMS_NORM:
                        xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        y = cp * xp
                        if num_blocks > 0:
                            y += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 1:
                            y += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 2:
                            y += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 3:
                            y += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 4:
                            y += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 5:
                            y += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 6:
                            y += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 7:
                            y += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dz = tl.load(grad_out_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        nw = tl.load(norm_w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                        dy = out_rstd * (dz * nw - c_norm * y)
                    else:
                        dy = tl.load(grad_out_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    qv = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                    if (write_mask & 256) != 0:
                        if not FUSE_RMS_NORM:
                            xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dxp = cwp * dy + cdap * qv - pp * xp
                        if HAS_SKIP_DXP:
                            dxp += tl.load(skip_dxp_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx_partial_ptr + p_off + cols, dxp.to(dx_partial_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 1) != 0:
                        x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = cw0 * dy + cda0 * qv - p0 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx0_ptr + b_off + cols, dx.to(dx0_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 2) != 0:
                        x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = cw1 * dy + cda1 * qv - p1 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx1_ptr + b_off + cols, dx.to(dx1_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 4) != 0:
                        x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = cw2 * dy + cda2 * qv - p2 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx2_ptr + b_off + cols, dx.to(dx2_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 8) != 0:
                        x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = cw3 * dy + cda3 * qv - p3 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx3_ptr + b_off + cols, dx.to(dx3_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 16) != 0:
                        x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = cw4 * dy + cda4 * qv - p4 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx4_ptr + b_off + cols, dx.to(dx4_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 32) != 0:
                        x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = cw5 * dy + cda5 * qv - p5 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx5_ptr + b_off + cols, dx.to(dx5_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 64) != 0:
                        x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = cw6 * dy + cda6 * qv - p6 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx6_ptr + b_off + cols, dx.to(dx6_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 128) != 0:
                        x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = cw7 * dy + cda7 * qv - p7 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx7_ptr + b_off + cols, dx.to(dx7_ptr.dtype.element_ty), mask=in_col)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q

        wp = tl.load(weights_ptr + (s_base + num_blocks) * NUM_Q + q_idx, mask=q_mask, other=0.0)
        w0 = tl.load(weights_ptr + (s_base + 0) * NUM_Q + q_idx, mask=(num_blocks > 0) & q_mask, other=0.0)
        w1 = tl.load(weights_ptr + (s_base + 1) * NUM_Q + q_idx, mask=(num_blocks > 1) & q_mask, other=0.0)
        w2 = tl.load(weights_ptr + (s_base + 2) * NUM_Q + q_idx, mask=(num_blocks > 2) & q_mask, other=0.0)
        w3 = tl.load(weights_ptr + (s_base + 3) * NUM_Q + q_idx, mask=(num_blocks > 3) & q_mask, other=0.0)
        w4 = tl.load(weights_ptr + (s_base + 4) * NUM_Q + q_idx, mask=(num_blocks > 4) & q_mask, other=0.0)
        w5 = tl.load(weights_ptr + (s_base + 5) * NUM_Q + q_idx, mask=(num_blocks > 5) & q_mask, other=0.0)
        w6 = tl.load(weights_ptr + (s_base + 6) * NUM_Q + q_idx, mask=(num_blocks > 6) & q_mask, other=0.0)
        w7 = tl.load(weights_ptr + (s_base + 7) * NUM_Q + q_idx, mask=(num_blocks > 7) & q_mask, other=0.0)

        dwp = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw0 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw1 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw2 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw3 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw4 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw5 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw6 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw7 = tl.zeros((Q_PAD,), dtype=tl.float32)

        if FUSE_RMS_NORM:
            out_rstd = tl.load(out_rstd_ptr + row * NUM_Q + q_idx, mask=q_mask, other=0.0)
            q_out_base = (q_idx[:, None].to(tl.int64) * num_rows + row) * hidden
            cp = wp * rstd_p
            c0 = w0 * rstd0
            c1 = w1 * rstd1
            c2 = w2 * rstd2
            c3 = w3 * rstd3
            c4 = w4 * rstd4
            c5 = w5 * rstd5
            c6 = w6 * rstd6
            c7 = w7 * rstd7
            gy_dot = tl.zeros((Q_PAD,), dtype=tl.float32)
            yxp = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx0 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx1 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx2 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx3 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx4 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx5 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx6 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx7 = tl.zeros((Q_PAD,), dtype=tl.float32)
            slot = row & _DNW_STRIPE_MASK

            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                y = cp[:, None] * xp[None, :]
                if num_blocks > 0:
                    y += c0[:, None] * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 1:
                    y += c1[:, None] * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 2:
                    y += c2[:, None] * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 3:
                    y += c3[:, None] * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 4:
                    y += c4[:, None] * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 5:
                    y += c5[:, None] * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 6:
                    y += c6[:, None] * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 7:
                    y += c7[:, None] * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                dz = tl.load(
                    grad_out_ptr + q_out_base + cols[None, :],
                    mask=q_mask[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                nw = tl.load(
                    norm_w_ptr + q_idx[:, None] * hidden + cols[None, :],
                    mask=q_mask[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                g = dz * nw
                gy_dot += tl.sum(g * y, axis=1)
                if SAVE_DNW:
                    tl.atomic_add(
                        dnw_ptr + (slot * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                        dz * y * out_rstd[:, None],
                        mask=q_mask[:, None] & in_col[None, :],
                    )
                dwp += tl.sum(g * xp[None, :], axis=1)
                yxp += tl.sum(y * xp[None, :], axis=1)
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw0 += tl.sum(g * x[None, :], axis=1)
                    yx0 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw1 += tl.sum(g * x[None, :], axis=1)
                    yx1 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw2 += tl.sum(g * x[None, :], axis=1)
                    yx2 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw3 += tl.sum(g * x[None, :], axis=1)
                    yx3 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw4 += tl.sum(g * x[None, :], axis=1)
                    yx4 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw5 += tl.sum(g * x[None, :], axis=1)
                    yx5 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw6 += tl.sum(g * x[None, :], axis=1)
                    yx6 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw7 += tl.sum(g * x[None, :], axis=1)
                    yx7 += tl.sum(y * x[None, :], axis=1)

            c_norm = gy_dot * inv_h * out_rstd * out_rstd
            s_norm = out_rstd * c_norm
            dwp = (out_rstd * dwp - s_norm * yxp) * rstd_p
            dw0 = (out_rstd * dw0 - s_norm * yx0) * rstd0
            dw1 = (out_rstd * dw1 - s_norm * yx1) * rstd1
            dw2 = (out_rstd * dw2 - s_norm * yx2) * rstd2
            dw3 = (out_rstd * dw3 - s_norm * yx3) * rstd3
            dw4 = (out_rstd * dw4 - s_norm * yx4) * rstd4
            dw5 = (out_rstd * dw5 - s_norm * yx5) * rstd5
            dw6 = (out_rstd * dw6 - s_norm * yx6) * rstd6
            dw7 = (out_rstd * dw7 - s_norm * yx7) * rstd7
        else:
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                dy = tl.load(
                    grad_out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                    mask=q_mask[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                dwp += tl.sum(dy * xp[None, :], axis=1)
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw0 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw1 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw2 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw3 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw4 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw5 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw6 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw7 += tl.sum(dy * x[None, :], axis=1)

            dwp *= rstd_p
            dw0 *= rstd0
            dw1 *= rstd1
            dw2 *= rstd2
            dw3 *= rstd3
            dw4 *= rstd4
            dw5 *= rstd5
            dw6 *= rstd6
            dw7 *= rstd7
        wdw_sum = wp * dwp + w0 * dw0 + w1 * dw1 + w2 * dw2 + w3 * dw3 + w4 * dw4 + w5 * dw5 + w6 * dw6 + w7 * dw7

        dap = wp * (dwp - wdw_sum)
        da0 = w0 * (dw0 - wdw_sum)
        da1 = w1 * (dw1 - wdw_sum)
        da2 = w2 * (dw2 - wdw_sum)
        da3 = w3 * (dw3 - wdw_sum)
        da4 = w4 * (dw4 - wdw_sum)
        da5 = w5 * (dw5 - wdw_sum)
        da6 = w6 * (dw6 - wdw_sum)
        da7 = w7 * (dw7 - wdw_sum)

        if SAVE_DA:
            tl.store(da_ptr + (s_base + num_blocks) * NUM_Q + q_idx, dap, mask=q_mask)
            if num_blocks > 0:
                tl.store(da_ptr + (s_base + 0) * NUM_Q + q_idx, da0, mask=q_mask)
            if num_blocks > 1:
                tl.store(da_ptr + (s_base + 1) * NUM_Q + q_idx, da1, mask=q_mask)
            if num_blocks > 2:
                tl.store(da_ptr + (s_base + 2) * NUM_Q + q_idx, da2, mask=q_mask)
            if num_blocks > 3:
                tl.store(da_ptr + (s_base + 3) * NUM_Q + q_idx, da3, mask=q_mask)
            if num_blocks > 4:
                tl.store(da_ptr + (s_base + 4) * NUM_Q + q_idx, da4, mask=q_mask)
            if num_blocks > 5:
                tl.store(da_ptr + (s_base + 5) * NUM_Q + q_idx, da5, mask=q_mask)
            if num_blocks > 6:
                tl.store(da_ptr + (s_base + 6) * NUM_Q + q_idx, da6, mask=q_mask)
            if num_blocks > 7:
                tl.store(da_ptr + (s_base + 7) * NUM_Q + q_idx, da7, mask=q_mask)

        if write_mask != 0:
            lp = tl.load(logits_ptr + (s_base + num_blocks) * NUM_Q + q_idx, mask=q_mask, other=0.0)
            l0 = tl.load(logits_ptr + (s_base + 0) * NUM_Q + q_idx, mask=(num_blocks > 0) & q_mask, other=0.0)
            l1 = tl.load(logits_ptr + (s_base + 1) * NUM_Q + q_idx, mask=(num_blocks > 1) & q_mask, other=0.0)
            l2 = tl.load(logits_ptr + (s_base + 2) * NUM_Q + q_idx, mask=(num_blocks > 2) & q_mask, other=0.0)
            l3 = tl.load(logits_ptr + (s_base + 3) * NUM_Q + q_idx, mask=(num_blocks > 3) & q_mask, other=0.0)
            l4 = tl.load(logits_ptr + (s_base + 4) * NUM_Q + q_idx, mask=(num_blocks > 4) & q_mask, other=0.0)
            l5 = tl.load(logits_ptr + (s_base + 5) * NUM_Q + q_idx, mask=(num_blocks > 5) & q_mask, other=0.0)
            l6 = tl.load(logits_ptr + (s_base + 6) * NUM_Q + q_idx, mask=(num_blocks > 6) & q_mask, other=0.0)
            l7 = tl.load(logits_ptr + (s_base + 7) * NUM_Q + q_idx, mask=(num_blocks > 7) & q_mask, other=0.0)
            pp = tl.sum(tl.where(q_mask, wp * dwp + dap * lp, 0.0), axis=0) * inv_h * rstd_p * rstd_p
            p0 = tl.sum(tl.where(q_mask, w0 * dw0 + da0 * l0, 0.0), axis=0) * inv_h * rstd0 * rstd0
            p1 = tl.sum(tl.where(q_mask, w1 * dw1 + da1 * l1, 0.0), axis=0) * inv_h * rstd1 * rstd1
            p2 = tl.sum(tl.where(q_mask, w2 * dw2 + da2 * l2, 0.0), axis=0) * inv_h * rstd2 * rstd2
            p3 = tl.sum(tl.where(q_mask, w3 * dw3 + da3 * l3, 0.0), axis=0) * inv_h * rstd3 * rstd3
            p4 = tl.sum(tl.where(q_mask, w4 * dw4 + da4 * l4, 0.0), axis=0) * inv_h * rstd4 * rstd4
            p5 = tl.sum(tl.where(q_mask, w5 * dw5 + da5 * l5, 0.0), axis=0) * inv_h * rstd5 * rstd5
            p6 = tl.sum(tl.where(q_mask, w6 * dw6 + da6 * l6, 0.0), axis=0) * inv_h * rstd6 * rstd6
            p7 = tl.sum(tl.where(q_mask, w7 * dw7 + da7 * l7, 0.0), axis=0) * inv_h * rstd7 * rstd7

            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                if FUSE_RMS_NORM:
                    xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    y = cp[:, None] * xp[None, :]
                    if num_blocks > 0:
                        y += (
                            c0[:, None]
                            * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 1:
                        y += (
                            c1[:, None]
                            * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 2:
                        y += (
                            c2[:, None]
                            * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 3:
                        y += (
                            c3[:, None]
                            * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 4:
                        y += (
                            c4[:, None]
                            * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 5:
                        y += (
                            c5[:, None]
                            * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 6:
                        y += (
                            c6[:, None]
                            * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 7:
                        y += (
                            c7[:, None]
                            * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    dz = tl.load(
                        grad_out_ptr + q_out_base + cols[None, :],
                        mask=q_mask[:, None] & in_col[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    nw = tl.load(
                        norm_w_ptr + q_idx[:, None] * hidden + cols[None, :],
                        mask=q_mask[:, None] & in_col[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dy = out_rstd[:, None] * (dz * nw - c_norm[:, None] * y)
                else:
                    dy = tl.load(
                        grad_out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                        mask=q_mask[:, None] & in_col[None, :],
                        other=0.0,
                    ).to(tl.float32)
                qv = (
                    tl.load(
                        queries_ptr + q_idx[:, None] * hidden + cols[None, :],
                        mask=q_mask[:, None] & in_col[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    * scale
                )
                if (write_mask & 256) != 0:
                    if not FUSE_RMS_NORM:
                        xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(wp[:, None] * dy + dap[:, None] * qv, axis=0)
                    dxp = rstd_p * dhat - pp * xp
                    if HAS_SKIP_DXP:
                        dxp += tl.load(
                            skip_dxp_ptr + p_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx_partial_ptr + p_off + cols,
                        dxp.to(dx_partial_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 1) != 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w0[:, None] * dy + da0[:, None] * qv, axis=0)
                    dx = rstd0 * dhat - p0 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx0_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx0_ptr + b_off + cols,
                        dx.to(dx0_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 2) != 0:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w1[:, None] * dy + da1[:, None] * qv, axis=0)
                    dx = rstd1 * dhat - p1 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx1_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx1_ptr + b_off + cols,
                        dx.to(dx1_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 4) != 0:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w2[:, None] * dy + da2[:, None] * qv, axis=0)
                    dx = rstd2 * dhat - p2 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx2_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx2_ptr + b_off + cols,
                        dx.to(dx2_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 8) != 0:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w3[:, None] * dy + da3[:, None] * qv, axis=0)
                    dx = rstd3 * dhat - p3 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx3_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx3_ptr + b_off + cols,
                        dx.to(dx3_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 16) != 0:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w4[:, None] * dy + da4[:, None] * qv, axis=0)
                    dx = rstd4 * dhat - p4 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx4_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx4_ptr + b_off + cols,
                        dx.to(dx4_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 32) != 0:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w5[:, None] * dy + da5[:, None] * qv, axis=0)
                    dx = rstd5 * dhat - p5 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx5_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx5_ptr + b_off + cols,
                        dx.to(dx5_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 64) != 0:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w6[:, None] * dy + da6[:, None] * qv, axis=0)
                    dx = rstd6 * dhat - p6 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx6_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx6_ptr + b_off + cols,
                        dx.to(dx6_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 128) != 0:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w7[:, None] * dy + da7[:, None] * qv, axis=0)
                    dx = rstd7 * dhat - p7 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx7_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx7_ptr + b_off + cols,
                        dx.to(dx7_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )


@triton.jit(do_not_specialize=["num_rows", "num_blocks"])
def _residual_stats_fwd_kernel(
    block_ptr,
    partial_ptr,
    queries_ptr,
    rstd_ptr,
    logits_ptr,
    num_rows,
    num_blocks,
    hidden,
    eps,
    scale,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """For one ``(row, state)`` pair, compute unweighted RMSNorm ``rstd`` and scaled query dot-products."""
    row = tl.program_id(0).to(tl.int64)
    state = tl.program_id(1).to(tl.int64)
    total_states = num_blocks + 1
    is_block = state < num_blocks
    block_base = (row * num_blocks + state) * hidden
    partial_base = row * hidden

    sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NUM_Q == 1:
        dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            if is_block:
                x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
            q_val = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            sq += x * x
            dot += x * q_val
        rstd = tl.rsqrt(tl.sum(sq, axis=0) / hidden + eps)
        tl.store(rstd_ptr + row * total_states + state, rstd)
        tl.store(logits_ptr + row * total_states + state, tl.sum(dot, axis=0) * rstd * scale)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q
        dots = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            if is_block:
                x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
            q_val = tl.load(
                queries_ptr + q_idx[:, None] * hidden + cols[None, :],
                mask=q_mask[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            sq += x * x
            dots += q_val * x[None, :]
        rstd = tl.rsqrt(tl.sum(sq, axis=0) / hidden + eps)
        tl.store(rstd_ptr + row * total_states + state, rstd)
        logits = tl.sum(dots, axis=1) * (rstd * scale)
        tl.store(logits_ptr + (row * total_states + state) * NUM_Q + q_idx, logits, mask=q_mask)


@triton.jit(do_not_specialize=["num_rows", "num_blocks"])
def _residual_sum_fwd_kernel(
    block_ptr,
    partial_ptr,
    rstd_ptr,
    weights_ptr,
    out_ptr,
    num_rows,
    num_blocks,
    hidden,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Weighted sum ``sum_m (weights[t, m, q] * rstd[t, m]) * x[t, m, h]`` in fp32."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_col = cols < hidden
    total_states = num_blocks + 1

    if NUM_Q == 1:
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for state in range(0, num_blocks):
            x = tl.load(block_ptr + (row * num_blocks + state) * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            coeff = tl.load(weights_ptr + row * total_states + state) * tl.load(rstd_ptr + row * total_states + state)
            acc += coeff * x
        x_p = tl.load(partial_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        coeff_p = tl.load(weights_ptr + row * total_states + num_blocks) * tl.load(
            rstd_ptr + row * total_states + num_blocks
        )
        acc += coeff_p * x_p
        tl.store(out_ptr + row * hidden + cols, acc, mask=in_col)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q
        acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for state in range(0, num_blocks):
            x = tl.load(block_ptr + (row * num_blocks + state) * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row * total_states + state)
            w = tl.load(weights_ptr + (row * total_states + state) * NUM_Q + q_idx, mask=q_mask, other=0.0)
            acc += (w * rstd)[:, None] * x[None, :]
        x_p = tl.load(partial_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd_p = tl.load(rstd_ptr + row * total_states + num_blocks)
        w_p = tl.load(weights_ptr + (row * total_states + num_blocks) * NUM_Q + q_idx, mask=q_mask, other=0.0)
        acc += (w_p * rstd_p)[:, None] * x_p[None, :]
        tl.store(
            out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
            acc,
            mask=q_mask[:, None] & in_col[None, :],
        )


@triton.jit(do_not_specialize=["num_rows", "num_blocks"])
def _residual_dw_bwd_kernel(
    block_ptr,
    partial_ptr,
    grad_out_ptr,
    rstd_ptr,
    dw_ptr,
    num_rows,
    num_blocks,
    hidden,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Compute ``dw[t, m, q] = rstd[t, m] * sum_h(dy[t, q, h] * x[t, m, h])``."""
    row = tl.program_id(0).to(tl.int64)
    state = tl.program_id(1).to(tl.int64)
    total_states = num_blocks + 1
    is_block = state < num_blocks
    block_base = (row * num_blocks + state) * hidden
    partial_base = row * hidden
    rstd = tl.load(rstd_ptr + row * total_states + state)

    if NUM_Q == 1:
        dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            if is_block:
                x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
            dy = tl.load(grad_out_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            dot += dy * x
        tl.store(dw_ptr + row * total_states + state, tl.sum(dot, axis=0) * rstd)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q
        dots = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            if is_block:
                x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
            dy = tl.load(
                grad_out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                mask=q_mask[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            dots += dy * x[None, :]
        tl.store(dw_ptr + (row * total_states + state) * NUM_Q + q_idx, tl.sum(dots, axis=1) * rstd, mask=q_mask)


@triton.jit(do_not_specialize=["num_rows", "num_blocks"])
def _residual_dx_bwd_kernel(
    block_ptr,
    partial_ptr,
    queries_ptr,
    grad_out_ptr,
    rstd_ptr,
    weights_ptr,
    da_ptr,
    proj_ptr,
    dx_block_ptr,
    dx_partial_ptr,
    num_rows,
    num_blocks,
    hidden,
    scale,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused weighted-sum, softmax and unweighted-RMSNorm backward for all states of one ``(row, h_tile)``."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_col = cols < hidden
    total_states = num_blocks + 1

    if NUM_Q == 1:
        dy = tl.load(grad_out_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        q_val = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32) * scale
        for state in range(0, num_blocks):
            idx = row * total_states + state
            x = tl.load(block_ptr + (row * num_blocks + state) * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + idx)
            w = tl.load(weights_ptr + idx)
            da = tl.load(da_ptr + idx)
            proj = tl.load(proj_ptr + idx)
            dhat = w * dy + da * q_val
            dx = rstd * dhat - (proj * rstd * rstd) * x
            tl.store(
                dx_block_ptr + (row * num_blocks + state) * hidden + cols,
                dx.to(dx_block_ptr.dtype.element_ty),
                mask=in_col,
            )
        idx_p = row * total_states + num_blocks
        x_p = tl.load(partial_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd_p = tl.load(rstd_ptr + idx_p)
        w_p = tl.load(weights_ptr + idx_p)
        da_p = tl.load(da_ptr + idx_p)
        proj_p = tl.load(proj_ptr + idx_p)
        dhat_p = w_p * dy + da_p * q_val
        dx_p = rstd_p * dhat_p - (proj_p * rstd_p * rstd_p) * x_p
        tl.store(dx_partial_ptr + row * hidden + cols, dx_p.to(dx_partial_ptr.dtype.element_ty), mask=in_col)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q
        dy = tl.load(
            grad_out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
            mask=q_mask[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        q_val = (
            tl.load(
                queries_ptr + q_idx[:, None] * hidden + cols[None, :],
                mask=q_mask[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            * scale
        )
        for state in range(0, num_blocks):
            idx = row * total_states + state
            x = tl.load(block_ptr + (row * num_blocks + state) * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + idx)
            w = tl.load(weights_ptr + idx * NUM_Q + q_idx, mask=q_mask, other=0.0)
            da = tl.load(da_ptr + idx * NUM_Q + q_idx, mask=q_mask, other=0.0)
            proj = tl.load(proj_ptr + idx)
            dhat = tl.sum(w[:, None] * dy + da[:, None] * q_val, axis=0)
            dx = rstd * dhat - (proj * rstd * rstd) * x
            tl.store(
                dx_block_ptr + (row * num_blocks + state) * hidden + cols,
                dx.to(dx_block_ptr.dtype.element_ty),
                mask=in_col,
            )
        idx_p = row * total_states + num_blocks
        x_p = tl.load(partial_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd_p = tl.load(rstd_ptr + idx_p)
        w_p = tl.load(weights_ptr + idx_p * NUM_Q + q_idx, mask=q_mask, other=0.0)
        da_p = tl.load(da_ptr + idx_p * NUM_Q + q_idx, mask=q_mask, other=0.0)
        proj_p = tl.load(proj_ptr + idx_p)
        dhat_p = tl.sum(w_p[:, None] * dy + da_p[:, None] * q_val, axis=0)
        dx_p = rstd_p * dhat_p - (proj_p * rstd_p * rstd_p) * x_p
        tl.store(dx_partial_ptr + row * hidden + cols, dx_p.to(dx_partial_ptr.dtype.element_ty), mask=in_col)


class _BlockAttentionResidualFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        hidden = partial_block_states.shape[-1]
        lead_shape = partial_block_states.shape[:-1]
        num_rows = partial_block_states.numel() // hidden
        num_blocks = block_states.shape[-2]
        num_q = queries.shape[0]
        total_states = num_blocks + 1
        scale = hidden**-0.5

        if num_rows == 0:
            out = torch.empty((*lead_shape, num_q, hidden), device=partial_block_states.device, dtype=torch.float32)
            ctx.save_for_backward(block_states, partial_block_states, queries)
            ctx.meta = (num_rows, num_blocks, hidden, num_q, scale)
            return out

        block_2d = block_states.contiguous().reshape(num_rows, num_blocks, hidden)
        partial_2d = partial_block_states.contiguous().reshape(num_rows, hidden)
        queries_2d = queries.contiguous().reshape(num_q, hidden)
        save_stats = any(ctx.needs_input_grad)
        out = torch.empty((num_rows, num_q, hidden), device=partial_2d.device, dtype=torch.float32)
        q_pad = _q_pad(num_q)
        if num_blocks <= MAX_DIRECT_BLOCKS:
            rstd = (
                torch.empty((num_rows, total_states), device=partial_2d.device, dtype=torch.float32)
                if save_stats
                else out
            )
            logits = (
                torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
                if save_stats
                else out
            )
            weights = (
                torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
                if save_stats
                else out
            )
            dummy = _get_dummy_tensor(partial_2d.device, block_2d.dtype)
            b_ptrs = _pad_block_ptrs([block_2d[:, m, :] for m in range(num_blocks)], dummy)
            _launch_residual_fused_fwd(
                b_ptrs,
                partial_2d,
                queries_2d,
                queries_2d,
                rstd,
                logits,
                weights,
                rstd,
                out,
                num_rows,
                num_blocks,
                num_blocks * hidden,
                hidden,
                eps,
                0.0,
                scale,
                fuse_rms_norm=False,
                save_stats=save_stats,
                num_q=num_q,
                q_pad=q_pad,
            )
        else:
            rstd = torch.empty((num_rows, total_states), device=partial_2d.device, dtype=torch.float32)
            logits = torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            block_h = _residual_block_h(hidden)
            _residual_stats_fwd_kernel[(num_rows, total_states)](
                block_2d,
                partial_2d,
                queries_2d,
                rstd,
                logits,
                num_rows,
                num_blocks,
                hidden,
                eps,
                scale,
                NUM_Q=num_q,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
            )
            weights = torch.softmax(logits, dim=1)
            _residual_sum_fwd_kernel[(num_rows, triton.cdiv(hidden, block_h))](
                block_2d,
                partial_2d,
                rstd,
                weights,
                out,
                num_rows,
                num_blocks,
                hidden,
                NUM_Q=num_q,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
            )
        if save_stats:
            ctx.save_for_backward(block_2d, partial_2d, queries_2d, rstd, logits, weights)
        ctx.meta = (num_rows, num_blocks, hidden, num_q, scale, block_states.shape, partial_block_states.shape)
        return out.reshape(*lead_shape, num_q, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.meta[0] == 0:
            block_states, partial_block_states, queries = ctx.saved_tensors
            return (
                torch.zeros_like(block_states) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(partial_block_states) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(queries) if ctx.needs_input_grad[2] else None,
                None,
            )

        need_block, need_partial, need_queries = ctx.needs_input_grad[:3]
        if not (need_block or need_partial or need_queries):
            return None, None, None, None

        block_2d, partial_2d, queries_2d, rstd, logits, weights = ctx.saved_tensors
        num_rows, num_blocks, hidden, num_q, scale, block_shape, partial_shape = ctx.meta
        total_states = num_blocks + 1
        grad_2d = grad_out.contiguous().reshape(num_rows, num_q, hidden)
        q_pad = _q_pad(num_q)

        grad_block = None
        grad_partial = None
        if num_blocks <= MAX_DIRECT_BLOCKS:
            dummy_b = _get_dummy_tensor(partial_2d.device, block_2d.dtype)
            b_ptrs = _pad_block_ptrs([block_2d[:, m, :] for m in range(num_blocks)], dummy_b)
            write_mask = (256 if need_partial else 0) | (((1 << num_blocks) - 1) if need_block else 0)
            dx_block = torch.empty_like(block_2d) if (need_block and num_blocks > 0) else None
            dx_ptrs = (
                _pad_block_ptrs([dx_block[:, m, :] for m in range(num_blocks)], dummy_b)
                if dx_block is not None
                else (dummy_b,) * MAX_DIRECT_BLOCKS
            )
            dx_partial = torch.empty_like(partial_2d) if need_partial else None
            da = (
                torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
                if need_queries
                else rstd
            )
            _launch_residual_fused_bwd(
                b_ptrs,
                partial_2d,
                queries_2d,
                queries_2d,
                grad_2d,
                rstd,
                logits,
                weights,
                rstd,
                da,
                rstd,
                dx_ptrs,
                dx_partial if dx_partial is not None else partial_2d,
                partial_2d,
                num_rows,
                num_blocks,
                num_blocks * hidden,
                write_mask,
                hidden,
                scale,
                fuse_rms_norm=False,
                has_skip_dxp=False,
                accum_dx_blocks=False,
                save_da=need_queries,
                save_dnw=False,
                num_q=num_q,
                q_pad=q_pad,
            )
            if need_block:
                grad_block = (
                    dx_block.reshape(block_shape)
                    if dx_block is not None
                    else torch.empty(block_shape, device=block_2d.device, dtype=block_2d.dtype)
                )
            if need_partial:
                grad_partial = dx_partial.reshape(partial_shape)
        else:
            block_h = _residual_block_h(hidden)
            dw = torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            _residual_dw_bwd_kernel[(num_rows, total_states)](
                block_2d,
                partial_2d,
                grad_2d,
                rstd,
                dw,
                num_rows,
                num_blocks,
                hidden,
                NUM_Q=num_q,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
            )
            # Softmax backward and exact RMSNorm projection coefficient: sum_d(dhat * xhat) = sum_q(w * dw + da * a).
            da = weights * (dw - (weights * dw).sum(dim=1, keepdim=True))
            if need_block or need_partial:
                proj = (weights * dw + da * logits).sum(dim=-1) / hidden
                dx_block = torch.empty_like(block_2d)
                dx_partial = torch.empty_like(partial_2d)
                _residual_dx_bwd_kernel[(num_rows, triton.cdiv(hidden, block_h))](
                    block_2d,
                    partial_2d,
                    queries_2d,
                    grad_2d,
                    rstd,
                    weights,
                    da,
                    proj,
                    dx_block,
                    dx_partial,
                    num_rows,
                    num_blocks,
                    hidden,
                    scale,
                    NUM_Q=num_q,
                    Q_PAD=q_pad,
                    BLOCK_H=block_h,
                )
                if need_block:
                    grad_block = dx_block.reshape(block_shape)
                if need_partial:
                    grad_partial = dx_partial.reshape(partial_shape)

        grad_queries = None
        if need_queries:
            da_r = da * rstd.unsqueeze(-1) * scale
            dqueries = torch.zeros((num_q, hidden), device=queries_2d.device, dtype=torch.float32)
            for start in range(0, num_rows, _QUERY_GRAD_ROWS):
                stop = min(start + _QUERY_GRAD_ROWS, num_rows)
                if num_blocks > 0:
                    dqueries.addmm_(
                        da_r[start:stop, :num_blocks].reshape(-1, num_q).transpose(0, 1),
                        block_2d[start:stop].reshape(-1, hidden).float(),
                    )
                dqueries.addmm_(
                    da_r[start:stop, num_blocks].transpose(0, 1),
                    partial_2d[start:stop].float(),
                )
            grad_queries = dqueries.to(queries_2d.dtype)

        return grad_block, grad_partial, grad_queries, None


def _run_attention_residual_blocks_fwd(
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
    blocks: tuple[torch.Tensor, ...],
    *,
    save_stats: bool,
):
    hidden = partial_block_states.shape[-1]
    lead_shape = partial_block_states.shape[:-1]
    num_rows = partial_block_states.numel() // hidden
    num_blocks = len(blocks)
    num_q = queries.shape[0]
    total_states = num_blocks + 1
    scale = hidden**-0.5

    if num_rows == 0:
        out = torch.empty((*lead_shape, num_q, hidden), device=partial_block_states.device, dtype=torch.float32)
        return out, None, (num_rows, num_blocks, hidden, num_q, scale, partial_block_states.shape)

    partial_2d = partial_block_states.contiguous().reshape(num_rows, hidden)
    queries_2d = queries.contiguous().reshape(num_q, hidden)
    blocks_2d = [b.contiguous().reshape(num_rows, hidden) for b in blocks]
    block_dtype = blocks_2d[0].dtype if num_blocks > 0 else queries_2d.dtype
    dummy = _get_dummy_tensor(partial_2d.device, block_dtype)
    b_ptrs = _pad_block_ptrs(blocks_2d, dummy)

    out = torch.empty((num_rows, num_q, hidden), device=partial_2d.device, dtype=torch.float32)
    rstd = torch.empty((num_rows, total_states), device=partial_2d.device, dtype=torch.float32) if save_stats else out
    logits = (
        torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
        if save_stats
        else out
    )
    weights = (
        torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
        if save_stats
        else out
    )
    q_pad = _q_pad(num_q)

    _launch_residual_fused_fwd(
        b_ptrs,
        partial_2d,
        queries_2d,
        queries_2d,
        rstd,
        logits,
        weights,
        rstd,
        out,
        num_rows,
        num_blocks,
        hidden,
        hidden,
        eps,
        0.0,
        scale,
        fuse_rms_norm=False,
        save_stats=save_stats,
        num_q=num_q,
        q_pad=q_pad,
    )
    saved = (partial_2d, queries_2d, rstd, logits, weights, *blocks_2d) if save_stats else None
    meta = (num_rows, num_blocks, hidden, num_q, scale, partial_block_states.shape)
    return out.reshape(*lead_shape, num_q, hidden), saved, meta


class _BlockAttentionResidualBlocksFunction(torch.autograd.Function):
    """Zero-copy single-CTA attention residual over ``0..8`` separate ``[B, L, H]`` block tensors."""

    @staticmethod
    def forward(
        ctx,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
        *blocks: torch.Tensor,
    ) -> torch.Tensor:
        save_stats = any(ctx.needs_input_grad)
        out, saved, meta = _run_attention_residual_blocks_fwd(
            partial_block_states, queries, eps, blocks, save_stats=save_stats
        )
        if meta[0] == 0:
            ctx.save_for_backward(partial_block_states, queries, *blocks)
        elif saved is not None:
            ctx.save_for_backward(*saved)
        ctx.meta = meta
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        num_rows, num_blocks, hidden, num_q, scale, partial_shape = ctx.meta
        need_partial, need_queries = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_blocks = ctx.needs_input_grad[3 : 3 + num_blocks]

        if num_rows == 0:
            partial_block_states, queries, *blocks = ctx.saved_tensors
            return (
                torch.zeros_like(partial_block_states) if need_partial else None,
                torch.zeros_like(queries) if need_queries else None,
                None,
                *(torch.zeros_like(b) if need else None for b, need in zip(blocks, need_blocks, strict=True)),
            )

        if not (need_partial or need_queries or any(need_blocks)):
            return (None, None, None, *((None,) * num_blocks))

        partial_2d, queries_2d, rstd, logits, weights, *blocks_2d = ctx.saved_tensors
        total_states = num_blocks + 1
        grad_2d = grad_out.contiguous().reshape(num_rows, num_q, hidden)
        block_dtype = blocks_2d[0].dtype if num_blocks > 0 else queries_2d.dtype
        dummy_b = _get_dummy_tensor(partial_2d.device, block_dtype)
        b_ptrs = _pad_block_ptrs(blocks_2d, dummy_b)

        write_mask = 256 if need_partial else 0
        dx_blocks: list[torch.Tensor | None] = []
        dx_args: list[torch.Tensor] = []
        for idx, (b_2d, need) in enumerate(zip(blocks_2d, need_blocks, strict=True)):
            if need:
                write_mask |= 1 << idx
                buf = torch.empty_like(b_2d)
                dx_blocks.append(buf)
                dx_args.append(buf)
            else:
                dx_blocks.append(None)
                dx_args.append(dummy_b)
        dx_ptrs = _pad_block_ptrs(dx_args, dummy_b)
        dx_partial = torch.empty_like(partial_2d) if need_partial else None
        da = (
            torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            if need_queries
            else rstd
        )
        q_pad = _q_pad(num_q)

        _launch_residual_fused_bwd(
            b_ptrs,
            partial_2d,
            queries_2d,
            queries_2d,
            grad_2d,
            rstd,
            logits,
            weights,
            rstd,
            da,
            rstd,
            dx_ptrs,
            dx_partial if dx_partial is not None else partial_2d,
            partial_2d,
            num_rows,
            num_blocks,
            hidden,
            write_mask,
            hidden,
            scale,
            fuse_rms_norm=False,
            has_skip_dxp=False,
            accum_dx_blocks=False,
            save_da=need_queries,
            save_dnw=False,
            num_q=num_q,
            q_pad=q_pad,
        )

        grad_queries = None
        if need_queries:
            da_r = da * rstd.unsqueeze(-1) * scale
            dqueries = torch.zeros((num_q, hidden), device=queries_2d.device, dtype=torch.float32)
            for start in range(0, num_rows, _QUERY_GRAD_ROWS):
                stop = min(start + _QUERY_GRAD_ROWS, num_rows)
                for idx, b_2d in enumerate(blocks_2d):
                    dqueries.addmm_(da_r[start:stop, idx].transpose(0, 1), b_2d[start:stop].float())
                dqueries.addmm_(da_r[start:stop, num_blocks].transpose(0, 1), partial_2d[start:stop].float())
            grad_queries = dqueries.to(queries_2d.dtype)

        return (
            dx_partial.reshape(partial_shape) if dx_partial is not None else None,
            grad_queries,
            None,
            *(dx.reshape(partial_shape) if dx is not None else None for dx in dx_blocks),
        )


def _run_attention_residual_blocks_rms_norm_fwd(
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    norm_weights: torch.Tensor,
    eps: float,
    norm_eps: float,
    out_dtype: torch.dtype,
    blocks: tuple[torch.Tensor, ...],
    *,
    save_stats: bool,
):
    hidden = partial_block_states.shape[-1]
    lead_shape = partial_block_states.shape[:-1]
    num_rows = partial_block_states.numel() // hidden
    num_blocks = len(blocks)
    num_q = queries.shape[0]
    total_states = num_blocks + 1
    scale = hidden**-0.5

    if num_rows == 0:
        out = torch.empty((num_q, *lead_shape, hidden), device=partial_block_states.device, dtype=out_dtype)
        return out, None, (num_rows, num_blocks, hidden, num_q, scale, partial_block_states.shape, out_dtype)

    partial_2d = partial_block_states.contiguous().reshape(num_rows, hidden)
    queries_2d = queries.contiguous().reshape(num_q, hidden)
    norm_w_2d = norm_weights.contiguous().reshape(num_q, hidden)
    blocks_2d = [b.contiguous().reshape(num_rows, hidden) for b in blocks]
    block_dtype = blocks_2d[0].dtype if num_blocks > 0 else out_dtype
    dummy = _get_dummy_tensor(partial_2d.device, block_dtype)
    b_ptrs = _pad_block_ptrs(blocks_2d, dummy)

    out = torch.empty((num_q, num_rows, hidden), device=partial_2d.device, dtype=out_dtype)
    rstd = torch.empty((num_rows, total_states), device=partial_2d.device, dtype=torch.float32) if save_stats else out
    logits = (
        torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
        if save_stats
        else out
    )
    weights = (
        torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
        if save_stats
        else out
    )
    out_rstd = torch.empty((num_rows, num_q), device=partial_2d.device, dtype=torch.float32) if save_stats else out
    q_pad = _q_pad(num_q)

    _launch_residual_fused_fwd(
        b_ptrs,
        partial_2d,
        queries_2d,
        norm_w_2d,
        rstd,
        logits,
        weights,
        out_rstd,
        out,
        num_rows,
        num_blocks,
        hidden,
        hidden,
        eps,
        norm_eps,
        scale,
        fuse_rms_norm=True,
        save_stats=save_stats,
        num_q=num_q,
        q_pad=q_pad,
    )
    saved = (partial_2d, queries_2d, norm_w_2d, rstd, logits, weights, out_rstd, *blocks_2d) if save_stats else None
    meta = (num_rows, num_blocks, hidden, num_q, scale, partial_block_states.shape, out_dtype)
    return out.reshape(num_q, *lead_shape, hidden), saved, meta


class _BlockAttentionResidualBlocksRmsNormFunction(torch.autograd.Function):
    """Zero-copy single-CTA attention residual fused with ``Inkling2RMSNorm`` and output dtype cast, emitting
    contiguous ``[num_q, *lead_shape, hidden]`` in ``out_dtype`` without saving fp32 pre-norm intermediates."""

    @staticmethod
    def forward(
        ctx,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        norm_weights: torch.Tensor,
        eps: float,
        norm_eps: float,
        out_dtype: torch.dtype,
        skip_dxp_box: list[torch.Tensor | None] | None,
        accum_dx_blocks_box: list[list[torch.Tensor | None] | None] | None,
        emit_dx_blocks_box: list[list[torch.Tensor | None] | None] | None,
        emit_block_grad_mask: int,
        emit_last_skip_box: list[torch.Tensor | None] | None,
        *blocks: torch.Tensor,
    ) -> torch.Tensor:
        save_stats = any(ctx.needs_input_grad) or emit_block_grad_mask != 0
        out, saved, meta = _run_attention_residual_blocks_rms_norm_fwd(
            partial_block_states, queries, norm_weights, eps, norm_eps, out_dtype, blocks, save_stats=save_stats
        )
        if meta[0] == 0:
            ctx.save_for_backward(partial_block_states, queries, norm_weights, *blocks)
        elif saved is not None:
            ctx.save_for_backward(*saved)
        ctx.meta = meta
        ctx.skip_dxp_box = skip_dxp_box
        ctx.accum_dx_blocks_box = accum_dx_blocks_box
        ctx.emit_dx_blocks_box = emit_dx_blocks_box
        ctx.emit_block_grad_mask = emit_block_grad_mask
        ctx.emit_last_skip_box = emit_last_skip_box
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        num_rows, num_blocks, hidden, num_q, scale, partial_shape, out_dtype = ctx.meta
        need_partial, need_queries, need_norm_w = ctx.needs_input_grad[:3]
        need_blocks = ctx.needs_input_grad[11 : 11 + num_blocks]
        emit_mask = ctx.emit_block_grad_mask
        skip_dxp = None
        if ctx.skip_dxp_box is not None:
            skip_dxp = ctx.skip_dxp_box[0]
            ctx.skip_dxp_box[0] = None
        accum_dx = None
        if ctx.accum_dx_blocks_box is not None:
            accum_dx = ctx.accum_dx_blocks_box[0]
            ctx.accum_dx_blocks_box[0] = None

        if num_rows == 0:
            partial_block_states, queries, norm_weights, *blocks = ctx.saved_tensors
            return (
                torch.zeros_like(partial_block_states) if need_partial else None,
                torch.zeros_like(queries) if need_queries else None,
                torch.zeros_like(norm_weights) if need_norm_w else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                *(torch.zeros_like(b) if need else None for b, need in zip(blocks, need_blocks, strict=True)),
            )

        if not (need_partial or need_queries or need_norm_w or any(need_blocks) or emit_mask != 0):
            return (None, None, None, None, None, None, None, None, None, None, None, *((None,) * num_blocks))

        partial_2d, queries_2d, norm_w_2d, rstd, logits, weights, out_rstd, *blocks_2d = ctx.saved_tensors
        total_states = num_blocks + 1
        grad_2d = grad_out.contiguous().reshape(num_q, num_rows, hidden)
        block_dtype = blocks_2d[0].dtype if num_blocks > 0 else out_dtype
        dummy_b = _get_dummy_tensor(partial_2d.device, block_dtype)
        b_ptrs = _pad_block_ptrs(blocks_2d, dummy_b)

        eff_needs = [need or bool((emit_mask >> idx) & 1) for idx, need in enumerate(need_blocks)]
        accum_2d: list[torch.Tensor | None] | None = None
        if accum_dx is not None:
            accum_2d = [
                t.view(num_rows, hidden)
                if (t is not None and t.is_contiguous() and t.numel() == num_rows * hidden and t.shape[-1] == hidden)
                else (t.reshape(num_rows, hidden) if (t is not None and t.numel() == num_rows * hidden) else t)
                for t in accum_dx
            ]
        use_accum = (
            accum_2d is not None
            and len(accum_2d) == num_blocks
            and any(eff_needs)
            and all(
                accum_2d[idx] is not None
                and accum_2d[idx].is_contiguous()
                and accum_2d[idx].device == blocks_2d[idx].device
                and accum_2d[idx].shape == blocks_2d[idx].shape
                and accum_2d[idx].dtype == blocks_2d[idx].dtype
                for idx, need in enumerate(eff_needs)
                if need
            )
        )
        write_mask = 256 if need_partial else 0
        dx_blocks: list[torch.Tensor | None] = []
        dx_args: list[torch.Tensor] = []
        for idx, (b_2d, need) in enumerate(zip(blocks_2d, eff_needs, strict=True)):
            if need:
                write_mask |= 1 << idx
                buf = accum_2d[idx] if use_accum else torch.empty_like(b_2d)
                dx_blocks.append(buf)
                dx_args.append(buf)
            else:
                dx_blocks.append(None)
                dx_args.append(dummy_b)
        dx_ptrs = _pad_block_ptrs(dx_args, dummy_b)
        dx_partial = torch.empty_like(partial_2d) if need_partial else None
        da = (
            torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            if need_queries
            else rstd
        )
        dnw_partial = (
            torch.zeros((_DNW_STRIPES, num_q, hidden), device=partial_2d.device, dtype=torch.float32)
            if need_norm_w
            else rstd
        )
        q_pad = _q_pad(num_q)

        has_skip_dxp = skip_dxp is not None and need_partial
        skip_dxp_2d = skip_dxp.contiguous().reshape(num_rows, hidden) if has_skip_dxp else partial_2d
        _launch_residual_fused_bwd(
            b_ptrs,
            partial_2d,
            queries_2d,
            norm_w_2d,
            grad_2d,
            rstd,
            logits,
            weights,
            out_rstd,
            da,
            dnw_partial,
            dx_ptrs,
            dx_partial if dx_partial is not None else partial_2d,
            skip_dxp_2d,
            num_rows,
            num_blocks,
            hidden,
            write_mask,
            hidden,
            scale,
            fuse_rms_norm=True,
            has_skip_dxp=has_skip_dxp,
            accum_dx_blocks=use_accum,
            save_da=need_queries,
            save_dnw=need_norm_w,
            num_q=num_q,
            q_pad=q_pad,
        )

        # Fallback accumulation if accum_dx was only partially populated (never drop an emitted block grad).
        if accum_2d is not None and not use_accum:
            for idx, need in enumerate(eff_needs):
                if need and idx < len(accum_2d) and accum_2d[idx] is not None:
                    dx_blocks[idx].add_(accum_2d[idx])

        grad_queries = None
        if need_queries:
            da_r = da * rstd.unsqueeze(-1) * scale
            dqueries = torch.zeros((num_q, hidden), device=queries_2d.device, dtype=torch.float32)
            for start in range(0, num_rows, _QUERY_GRAD_ROWS):
                stop = min(start + _QUERY_GRAD_ROWS, num_rows)
                for idx, b_2d in enumerate(blocks_2d):
                    dqueries.addmm_(da_r[start:stop, idx].transpose(0, 1), b_2d[start:stop].float())
                dqueries.addmm_(da_r[start:stop, num_blocks].transpose(0, 1), partial_2d[start:stop].float())
            grad_queries = dqueries.to(queries_2d.dtype)

        grad_norm_w = dnw_partial.sum(dim=0).to(norm_w_2d.dtype) if need_norm_w else None

        ret_dx_blocks: list[torch.Tensor | None] = [
            dx.reshape(partial_shape) if (dx is not None and need) else None
            for dx, need in zip(dx_blocks, need_blocks, strict=True)
        ]
        if emit_mask != 0:
            n_shared = num_blocks - 1 if ctx.emit_last_skip_box is not None else num_blocks
            if ctx.emit_last_skip_box is not None and num_blocks > 0 and ((emit_mask >> (num_blocks - 1)) & 1):
                ctx.emit_last_skip_box[0] = dx_blocks[num_blocks - 1].reshape(partial_shape)
                ret_dx_blocks[num_blocks - 1] = None
            if ctx.emit_dx_blocks_box is not None:
                ctx.emit_dx_blocks_box[0] = [
                    dx_blocks[idx] if ((emit_mask >> idx) & 1) else None for idx in range(n_shared)
                ]
                for idx in range(n_shared):
                    if (emit_mask >> idx) & 1:
                        ret_dx_blocks[idx] = None

        return (
            dx_partial.reshape(partial_shape) if dx_partial is not None else None,
            grad_queries,
            grad_norm_w,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            *ret_dx_blocks,
        )


class _ReplayBlockAttentionResidualBlocksRmsNormFunction(torch.autograd.Function):
    """Zero-launch Pass-2 replay for :class:`_BlockAttentionResidualBlocksRmsNormFunction` reusing Pass-1 ``saved_out``
    and reduction stats while keeping live cross-layer ``dx_blocks`` boxes intact."""

    @staticmethod
    def forward(
        ctx,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        norm_weights: torch.Tensor,
        replay_payload: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        _unused: None,
        out_dtype: torch.dtype,
        skip_dxp_box: list[torch.Tensor | None] | None,
        accum_dx_blocks_box: list[list[torch.Tensor | None] | None] | None,
        emit_dx_blocks_box: list[list[torch.Tensor | None] | None] | None,
        emit_block_grad_mask: int,
        emit_last_skip_box: list[torch.Tensor | None] | None,
        *blocks: torch.Tensor,
    ) -> torch.Tensor:
        saved_out, rstd, logits, weights, out_rstd = replay_payload
        hidden = partial_block_states.shape[-1]
        num_rows = partial_block_states.numel() // hidden
        num_blocks = len(blocks)
        num_q = queries.shape[0]
        scale = hidden**-0.5
        meta = (num_rows, num_blocks, hidden, num_q, scale, partial_block_states.shape, out_dtype)
        if num_rows == 0:
            ctx.save_for_backward(partial_block_states, queries, norm_weights, *blocks)
        elif any(ctx.needs_input_grad) or emit_block_grad_mask != 0:
            partial_2d = partial_block_states.contiguous().reshape(num_rows, hidden)
            queries_2d = queries.contiguous().reshape(num_q, hidden)
            norm_w_2d = norm_weights.contiguous().reshape(num_q, hidden)
            blocks_2d = [b.contiguous().reshape(num_rows, hidden) for b in blocks]
            ctx.save_for_backward(partial_2d, queries_2d, norm_w_2d, rstd, logits, weights, out_rstd, *blocks_2d)
        ctx.meta = meta
        ctx.skip_dxp_box = skip_dxp_box
        ctx.accum_dx_blocks_box = accum_dx_blocks_box
        ctx.emit_dx_blocks_box = emit_dx_blocks_box
        ctx.emit_block_grad_mask = emit_block_grad_mask
        ctx.emit_last_skip_box = emit_last_skip_box
        out_view = saved_out.detach()
        return out_view.view_as(out_view)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return _BlockAttentionResidualBlocksRmsNormFunction.backward(ctx, grad_out)


@triton.jit(do_not_specialize=["num_rows"])
def _dual_norm_cat_fwd_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    rstd_a_ptr,
    rstd_b_ptr,
    num_rows,
    hidden,
    eps,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SPLIT_TILE: tl.constexpr = False,
    BLOCK_H1: tl.constexpr = 1,
):
    """Unweighted RMSNorm of ``a`` and ``b`` concatenated along the last dim into ``out``."""
    row = tl.program_id(0).to(tl.int64)
    in_base = row * hidden
    out_a_base = row * (2 * hidden)
    out_b_base = out_a_base + hidden
    out_dtype = out_ptr.dtype.element_ty

    if SPLIT_TILE:
        c0 = tl.arange(0, BLOCK_H)
        c1 = BLOCK_H + tl.arange(0, BLOCK_H1)
        # Finish independent half ``a`` before loading ``b`` to halve live registers at H=4608 (4096+512).
        a0 = tl.load(a_ptr + in_base + c0, eviction_policy="evict_first").to(tl.float32)
        a1 = tl.load(a_ptr + in_base + c1, eviction_policy="evict_first").to(tl.float32)
        rstd_a = tl.rsqrt((tl.sum(a0 * a0, axis=0) + tl.sum(a1 * a1, axis=0)) / hidden + eps)
        tl.store(rstd_a_ptr + row, rstd_a)
        tl.store(out_ptr + out_a_base + c0, (a0 * rstd_a).to(out_dtype))
        tl.store(out_ptr + out_a_base + c1, (a1 * rstd_a).to(out_dtype))
        b0 = tl.load(b_ptr + in_base + c0, eviction_policy="evict_first").to(tl.float32)
        b1 = tl.load(b_ptr + in_base + c1, eviction_policy="evict_first").to(tl.float32)
        rstd_b = tl.rsqrt((tl.sum(b0 * b0, axis=0) + tl.sum(b1 * b1, axis=0)) / hidden + eps)
        tl.store(rstd_b_ptr + row, rstd_b)
        tl.store(out_ptr + out_b_base + c0, (b0 * rstd_b).to(out_dtype))
        tl.store(out_ptr + out_b_base + c1, (b1 * rstd_b).to(out_dtype))
    elif SINGLE_PASS:
        cols = tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd_a = tl.rsqrt(tl.sum(a * a, axis=0) / hidden + eps)
        rstd_b = tl.rsqrt(tl.sum(b * b, axis=0) / hidden + eps)
        tl.store(rstd_a_ptr + row, rstd_a)
        tl.store(rstd_b_ptr + row, rstd_b)
        tl.store(out_ptr + out_a_base + cols, (a * rstd_a).to(out_dtype), mask=in_col)
        tl.store(out_ptr + out_b_base + cols, (b * rstd_b).to(out_dtype), mask=in_col)
    else:
        sq_a = tl.zeros((BLOCK_H,), dtype=tl.float32)
        sq_b = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            sq_a += a * a
            sq_b += b * b
        rstd_a = tl.rsqrt(tl.sum(sq_a, axis=0) / hidden + eps)
        rstd_b = tl.rsqrt(tl.sum(sq_b, axis=0) / hidden + eps)
        tl.store(rstd_a_ptr + row, rstd_a)
        tl.store(rstd_b_ptr + row, rstd_b)

        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(out_ptr + out_a_base + cols, (a * rstd_a).to(out_dtype), mask=in_col)
            tl.store(out_ptr + out_b_base + cols, (b * rstd_b).to(out_dtype), mask=in_col)


@triton.jit(do_not_specialize=["num_rows"])
def _dual_norm_cat_bwd_kernel(
    a_ptr,
    b_ptr,
    grad_out_ptr,
    rstd_a_ptr,
    rstd_b_ptr,
    da_ptr,
    db_ptr,
    num_rows,
    hidden,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SPLIT_TILE: tl.constexpr = False,
    BLOCK_H1: tl.constexpr = 1,
):
    """Unweighted RMSNorm backward for both concatenated halves."""
    row = tl.program_id(0).to(tl.int64)
    in_base = row * hidden
    out_a_base = row * (2 * hidden)
    out_b_base = out_a_base + hidden
    rstd_a = tl.load(rstd_a_ptr + row)
    rstd_b = tl.load(rstd_b_ptr + row)

    if SPLIT_TILE:
        c0 = tl.arange(0, BLOCK_H)
        c1 = BLOCK_H + tl.arange(0, BLOCK_H1)
        da_dtype = da_ptr.dtype.element_ty
        db_dtype = db_ptr.dtype.element_ty
        # Finish independent half ``a`` before loading ``b`` to halve live registers (72 -> 36 fp32 regs/thread).
        a0 = tl.load(a_ptr + in_base + c0, eviction_policy="evict_first").to(tl.float32)
        a1 = tl.load(a_ptr + in_base + c1, eviction_policy="evict_first").to(tl.float32)
        ga0 = tl.load(grad_out_ptr + out_a_base + c0, eviction_policy="evict_first").to(tl.float32)
        ga1 = tl.load(grad_out_ptr + out_a_base + c1, eviction_policy="evict_first").to(tl.float32)
        coeff_a = rstd_a * rstd_a * rstd_a * (tl.sum(ga0 * a0, axis=0) + tl.sum(ga1 * a1, axis=0)) / hidden
        tl.store(da_ptr + in_base + c0, (ga0 * rstd_a - a0 * coeff_a).to(da_dtype), eviction_policy="evict_first")
        tl.store(da_ptr + in_base + c1, (ga1 * rstd_a - a1 * coeff_a).to(da_dtype), eviction_policy="evict_first")
        b0 = tl.load(b_ptr + in_base + c0, eviction_policy="evict_first").to(tl.float32)
        b1 = tl.load(b_ptr + in_base + c1, eviction_policy="evict_first").to(tl.float32)
        gb0 = tl.load(grad_out_ptr + out_b_base + c0, eviction_policy="evict_first").to(tl.float32)
        gb1 = tl.load(grad_out_ptr + out_b_base + c1, eviction_policy="evict_first").to(tl.float32)
        coeff_b = rstd_b * rstd_b * rstd_b * (tl.sum(gb0 * b0, axis=0) + tl.sum(gb1 * b1, axis=0)) / hidden
        tl.store(db_ptr + in_base + c0, (gb0 * rstd_b - b0 * coeff_b).to(db_dtype), eviction_policy="evict_first")
        tl.store(db_ptr + in_base + c1, (gb1 * rstd_b - b1 * coeff_b).to(db_dtype), eviction_policy="evict_first")
    elif SINGLE_PASS:
        cols = tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
        ga = tl.load(grad_out_ptr + out_a_base + cols, mask=in_col, other=0.0).to(tl.float32)
        gb = tl.load(grad_out_ptr + out_b_base + cols, mask=in_col, other=0.0).to(tl.float32)
        coeff_a = rstd_a * rstd_a * rstd_a * tl.sum(ga * a, axis=0) / hidden
        coeff_b = rstd_b * rstd_b * rstd_b * tl.sum(gb * b, axis=0) / hidden
        tl.store(da_ptr + in_base + cols, (ga * rstd_a - a * coeff_a).to(da_ptr.dtype.element_ty), mask=in_col)
        tl.store(db_ptr + in_base + cols, (gb * rstd_b - b * coeff_b).to(db_ptr.dtype.element_ty), mask=in_col)
    else:
        dot_a = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dot_b = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            ga = tl.load(grad_out_ptr + out_a_base + cols, mask=in_col, other=0.0).to(tl.float32)
            gb = tl.load(grad_out_ptr + out_b_base + cols, mask=in_col, other=0.0).to(tl.float32)
            dot_a += ga * a
            dot_b += gb * b
        coeff_a = rstd_a * rstd_a * rstd_a * tl.sum(dot_a, axis=0) / hidden
        coeff_b = rstd_b * rstd_b * rstd_b * tl.sum(dot_b, axis=0) / hidden

        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            ga = tl.load(grad_out_ptr + out_a_base + cols, mask=in_col, other=0.0).to(tl.float32)
            gb = tl.load(grad_out_ptr + out_b_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(da_ptr + in_base + cols, (ga * rstd_a - a * coeff_a).to(da_ptr.dtype.element_ty), mask=in_col)
            tl.store(db_ptr + in_base + cols, (gb * rstd_b - b * coeff_b).to(db_ptr.dtype.element_ty), mask=in_col)


class _DualNormCatFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        hidden = a.shape[-1]
        lead_shape = a.shape[:-1]
        num_rows = a.numel() // hidden
        a_2d = a.contiguous().reshape(num_rows, hidden)
        b_2d = b.contiguous().reshape(num_rows, hidden)
        out = torch.empty((num_rows, 2 * hidden), device=a.device, dtype=out_dtype)
        rstd_a = torch.empty((num_rows,), device=a.device, dtype=torch.float32)
        rstd_b = torch.empty((num_rows,), device=a.device, dtype=torch.float32)
        if num_rows > 0:
            single_pass, split_tile, block_h, block_h1, num_warps = _dual_norm_launch(hidden)
            dev_idx = (a_2d.device.index or 0) if a_2d.is_cuda else -1
            align_or = (
                (a_2d.data_ptr() | b_2d.data_ptr() | out.data_ptr() | rstd_a.data_ptr() | rstd_b.data_ptr()) & 15
            ) | ((num_rows | hidden) >> 31)
            key = (
                _dual_norm_cat_fwd_kernel,
                dev_idx,
                a_2d.dtype,
                b_2d.dtype,
                out_dtype,
                hidden,
                single_pass,
                split_tile,
                block_h,
                block_h1,
                num_warps,
            )
            args = (a_2d, b_2d, out, rstd_a, rstd_b, num_rows, hidden, eps)
            if not try_direct_launch(_dual_norm_cat_fwd_kernel, num_rows, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _dual_norm_cat_fwd_kernel,
                    (num_rows,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "SINGLE_PASS": single_pass,
                        "BLOCK_H": block_h,
                        "SPLIT_TILE": split_tile,
                        "BLOCK_H1": block_h1,
                        "num_warps": num_warps,
                    },
                )
        ctx.save_for_backward(a_2d, b_2d, rstd_a, rstd_b)
        ctx.shapes = (a.shape, b.shape, num_rows, hidden)
        return out.reshape(*lead_shape, 2 * hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_2d, b_2d, rstd_a, rstd_b = ctx.saved_tensors
        a_shape, b_shape, num_rows, hidden = ctx.shapes
        da = torch.empty_like(a_2d)
        db = torch.empty_like(b_2d)
        if num_rows > 0:
            grad_2d = grad_out.contiguous().reshape(num_rows, 2 * hidden)
            single_pass, split_tile, block_h, block_h1, num_warps = _dual_norm_launch(hidden)
            dev_idx = (a_2d.device.index or 0) if a_2d.is_cuda else -1
            align_or = (
                (
                    a_2d.data_ptr()
                    | b_2d.data_ptr()
                    | grad_2d.data_ptr()
                    | rstd_a.data_ptr()
                    | rstd_b.data_ptr()
                    | da.data_ptr()
                    | db.data_ptr()
                )
                & 15
            ) | ((num_rows | hidden) >> 31)
            key = (
                _dual_norm_cat_bwd_kernel,
                dev_idx,
                a_2d.dtype,
                b_2d.dtype,
                grad_2d.dtype,
                hidden,
                single_pass,
                split_tile,
                block_h,
                block_h1,
                num_warps,
            )
            args = (a_2d, b_2d, grad_2d, rstd_a, rstd_b, da, db, num_rows, hidden)
            if not try_direct_launch(_dual_norm_cat_bwd_kernel, num_rows, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _dual_norm_cat_bwd_kernel,
                    (num_rows,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "SINGLE_PASS": single_pass,
                        "BLOCK_H": block_h,
                        "SPLIT_TILE": split_tile,
                        "BLOCK_H1": block_h1,
                        "num_warps": num_warps,
                    },
                )
        return (
            da.reshape(a_shape) if ctx.needs_input_grad[0] else None,
            db.reshape(b_shape) if ctx.needs_input_grad[1] else None,
            None,
            None,
        )


@triton.jit(do_not_specialize=["n_elements"])
def _tanh_gate_blend_fwd_kernel(h_ptr, msg_ptr, f_ptr, m_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    m = tanh(tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    tl.store(out_ptr + offs, (1.0 - f) * h + m * msg, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _tanh_gate_blend_bwd_kernel(
    h_ptr,
    msg_ptr,
    f_ptr,
    m_ptr,
    dy_ptr,
    dh_ptr,
    dmsg_ptr,
    df_ptr,
    dm_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    m = tanh(tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(dh_ptr + offs, (dy * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dmsg_ptr + offs, (dy * m).to(dmsg_ptr.dtype.element_ty), mask=mask)
    tl.store(df_ptr + offs, (-dy * h * (1.0 - f * f)).to(df_ptr.dtype.element_ty), mask=mask)
    tl.store(dm_ptr + offs, (dy * msg * (1.0 - m * m)).to(dm_ptr.dtype.element_ty), mask=mask)


class _TanhGateBlendFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, message_logits: torch.Tensor
    ) -> torch.Tensor:
        hidden_c = hidden.contiguous()
        message_c = message.contiguous()
        forget_c = forget_logits.contiguous()
        msg_logits_c = message_logits.contiguous()
        n_elements = hidden_c.numel()
        out = torch.empty(hidden_c.shape, device=hidden_c.device, dtype=torch.float32)
        if n_elements > 0:
            gx = triton.cdiv(n_elements, _BLEND_BLOCK)
            dev_idx = (hidden_c.device.index or 0) if hidden_c.is_cuda else -1
            align_or = (
                (
                    hidden_c.data_ptr()
                    | message_c.data_ptr()
                    | forget_c.data_ptr()
                    | msg_logits_c.data_ptr()
                    | out.data_ptr()
                )
                & 15
            ) | (n_elements >> 31)
            key = (
                _tanh_gate_blend_fwd_kernel,
                dev_idx,
                hidden_c.dtype,
                message_c.dtype,
                forget_c.dtype,
                msg_logits_c.dtype,
                _BLEND_BLOCK,
            )
            args = (hidden_c, message_c, forget_c, msg_logits_c, out, n_elements)
            if not try_direct_launch(_tanh_gate_blend_fwd_kernel, gx, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _tanh_gate_blend_fwd_kernel, (gx,), key, dev_idx, align_or, args, {"BLOCK": _BLEND_BLOCK}
                )
        ctx.save_for_backward(hidden_c, message_c, forget_c, msg_logits_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        hidden_c, message_c, forget_c, msg_logits_c = ctx.saved_tensors
        n_elements = hidden_c.numel()
        dh = torch.empty_like(hidden_c)
        dmsg = torch.empty_like(message_c)
        df = torch.empty_like(forget_c)
        dm = torch.empty_like(msg_logits_c)
        if n_elements > 0:
            grad_c = grad_out.contiguous()
            gx = triton.cdiv(n_elements, _BLEND_BLOCK)
            dev_idx = (hidden_c.device.index or 0) if hidden_c.is_cuda else -1
            align_or = (
                (
                    hidden_c.data_ptr()
                    | message_c.data_ptr()
                    | forget_c.data_ptr()
                    | msg_logits_c.data_ptr()
                    | grad_c.data_ptr()
                    | dh.data_ptr()
                    | dmsg.data_ptr()
                    | df.data_ptr()
                    | dm.data_ptr()
                )
                & 15
            ) | (n_elements >> 31)
            key = (
                _tanh_gate_blend_bwd_kernel,
                dev_idx,
                hidden_c.dtype,
                message_c.dtype,
                forget_c.dtype,
                msg_logits_c.dtype,
                grad_c.dtype,
                _BLEND_BLOCK,
            )
            args = (hidden_c, message_c, forget_c, msg_logits_c, grad_c, dh, dmsg, df, dm, n_elements)
            if not try_direct_launch(_tanh_gate_blend_bwd_kernel, gx, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _tanh_gate_blend_bwd_kernel, (gx,), key, dev_idx, align_or, args, {"BLOCK": _BLEND_BLOCK}
                )
        return (
            dh if ctx.needs_input_grad[0] else None,
            dmsg if ctx.needs_input_grad[1] else None,
            df if ctx.needs_input_grad[2] else None,
            dm if ctx.needs_input_grad[3] else None,
        )


@triton.jit(do_not_specialize=["num_rows", "hidden"])
def _tanh_gate_blend_rms_norm_fwd_kernel(
    h_ptr,
    msg_ptr,
    f_ptr,
    m_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    num_rows,
    hidden,
    eps,
    SAVE_RSTD: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SPLIT_TILE: tl.constexpr = False,
    BLOCK_H1: tl.constexpr = 1,
    PACKED_FM: tl.constexpr = False,
):
    """Fused ``RMSNorm((1 - tanh(f)) * h + tanh(m) * msg, w).to(out_dtype)`` without materializing fp32 ``blended``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    base = row * hidden
    f_base = (2 * base) if PACKED_FM else base
    m_base = (f_base + hidden) if PACKED_FM else base
    out_dtype = out_ptr.dtype.element_ty
    inv_h = 1.0 / hidden

    if SPLIT_TILE:
        c0 = tl.arange(0, BLOCK_H)
        c1 = BLOCK_H + tl.arange(0, BLOCK_H1)
        h0 = tl.load(h_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        h1 = tl.load(h_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        msg0 = tl.load(msg_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        msg1 = tl.load(msg_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        tf0 = tanh(tl.load(f_ptr + f_base + c0, eviction_policy="evict_first").to(tl.float32))
        tf1 = tanh(tl.load(f_ptr + f_base + c1, eviction_policy="evict_first").to(tl.float32))
        tm0 = tanh(tl.load(m_ptr + m_base + c0, eviction_policy="evict_first").to(tl.float32))
        tm1 = tanh(tl.load(m_ptr + m_base + c1, eviction_policy="evict_first").to(tl.float32))
        y0 = (1.0 - tf0) * h0 + tm0 * msg0
        y1 = (1.0 - tf1) * h1 + tm1 * msg1
        rstd = tl.rsqrt((tl.sum(y0 * y0, axis=0) + tl.sum(y1 * y1, axis=0)) * inv_h + eps)
        if SAVE_RSTD:
            tl.store(rstd_ptr + row, rstd)
        w0 = tl.load(w_ptr + c0).to(tl.float32)
        w1 = tl.load(w_ptr + c1).to(tl.float32)
        tl.store(out_ptr + base + c0, (y0 * rstd * w0).to(out_dtype))
        tl.store(out_ptr + base + c1, (y1 * rstd * w1).to(out_dtype))
    elif SINGLE_PASS:
        cols = tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        h = tl.load(h_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
        msg = tl.load(msg_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tf = tanh(tl.load(f_ptr + f_base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32))
        tm = tanh(tl.load(m_ptr + m_base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32))
        y = (1.0 - tf) * h + tm * msg
        rstd = tl.rsqrt(tl.sum(y * y, axis=0) * inv_h + eps)
        if SAVE_RSTD:
            tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        tl.store(out_ptr + base + cols, (y * rstd * w).to(out_dtype), mask=in_col, eviction_policy="evict_first")
    else:
        sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            h = tl.load(h_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            msg = tl.load(msg_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            tf = tanh(tl.load(f_ptr + f_base + cols, mask=in_col, other=0.0).to(tl.float32))
            tm = tanh(tl.load(m_ptr + m_base + cols, mask=in_col, other=0.0).to(tl.float32))
            y = (1.0 - tf) * h + tm * msg
            sq += y * y
        rstd = tl.rsqrt(tl.sum(sq, axis=0) * inv_h + eps)
        if SAVE_RSTD:
            tl.store(rstd_ptr + row, rstd)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            h = tl.load(h_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            msg = tl.load(msg_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tf = tanh(
                tl.load(f_ptr + f_base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            )
            tm = tanh(
                tl.load(m_ptr + m_base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            )
            y = (1.0 - tf) * h + tm * msg
            w = tl.load(w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(out_ptr + base + cols, (y * rstd * w).to(out_dtype), mask=in_col, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["num_rows", "hidden"])
def _tanh_gate_blend_rms_norm_bwd_kernel(
    h_ptr,
    msg_ptr,
    f_ptr,
    m_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dh_ptr,
    dmsg_ptr,
    df_ptr,
    dm_ptr,
    dw_part_ptr,
    num_rows,
    hidden,
    NEED_H: tl.constexpr,
    NEED_MSG: tl.constexpr,
    NEED_F: tl.constexpr,
    NEED_M: tl.constexpr,
    NEED_W: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    DNW_STRIPES: tl.constexpr,
    SPLIT_TILE: tl.constexpr = False,
    BLOCK_H1: tl.constexpr = 1,
    PACKED_FM: tl.constexpr = False,
):
    """Fused backward recomputing ``y`` in registers so fp32 ``blended`` is never saved."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    base = row * hidden
    f_base = (2 * base) if PACKED_FM else base
    m_base = (f_base + hidden) if PACKED_FM else base
    inv_h = 1.0 / hidden
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    stripe_base = (row % DNW_STRIPES) * hidden

    if SPLIT_TILE:
        c0 = tl.arange(0, BLOCK_H)
        c1 = BLOCK_H + tl.arange(0, BLOCK_H1)
        h0 = tl.load(h_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        h1 = tl.load(h_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        msg0 = tl.load(msg_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        msg1 = tl.load(msg_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        tf0 = tanh(tl.load(f_ptr + f_base + c0, eviction_policy="evict_first").to(tl.float32))
        tf1 = tanh(tl.load(f_ptr + f_base + c1, eviction_policy="evict_first").to(tl.float32))
        tm0 = tanh(tl.load(m_ptr + m_base + c0, eviction_policy="evict_first").to(tl.float32))
        tm1 = tanh(tl.load(m_ptr + m_base + c1, eviction_policy="evict_first").to(tl.float32))
        y0 = (1.0 - tf0) * h0 + tm0 * msg0
        y1 = (1.0 - tf1) * h1 + tm1 * msg1
        dy0 = tl.load(dy_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        dy1 = tl.load(dy_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        if NEED_W:
            tl.atomic_add(dw_part_ptr + stripe_base + c0, dy0 * (y0 * rstd))
            tl.atomic_add(dw_part_ptr + stripe_base + c1, dy1 * (y1 * rstd))
        if NEED_H or NEED_MSG or NEED_F or NEED_M:
            w0 = tl.load(w_ptr + c0).to(tl.float32)
            w1 = tl.load(w_ptr + c1).to(tl.float32)
            dy_w0 = dy0 * w0
            dy_w1 = dy1 * w1
            coeff = rstd * rstd * rstd * ((tl.sum(dy_w0 * y0, axis=0) + tl.sum(dy_w1 * y1, axis=0)) * inv_h)
            dy_y0 = dy_w0 * rstd - y0 * coeff
            dy_y1 = dy_w1 * rstd - y1 * coeff
            if NEED_H:
                dh_dtype = dh_ptr.dtype.element_ty
                tl.store(dh_ptr + base + c0, (dy_y0 * (1.0 - tf0)).to(dh_dtype), eviction_policy="evict_first")
                tl.store(dh_ptr + base + c1, (dy_y1 * (1.0 - tf1)).to(dh_dtype), eviction_policy="evict_first")
            if NEED_MSG:
                dmsg_dtype = dmsg_ptr.dtype.element_ty
                tl.store(dmsg_ptr + base + c0, (dy_y0 * tm0).to(dmsg_dtype), eviction_policy="evict_first")
                tl.store(dmsg_ptr + base + c1, (dy_y1 * tm1).to(dmsg_dtype), eviction_policy="evict_first")
            if NEED_F:
                df_dtype = df_ptr.dtype.element_ty
                tl.store(
                    df_ptr + f_base + c0, (-dy_y0 * h0 * (1.0 - tf0 * tf0)).to(df_dtype), eviction_policy="evict_first"
                )
                tl.store(
                    df_ptr + f_base + c1, (-dy_y1 * h1 * (1.0 - tf1 * tf1)).to(df_dtype), eviction_policy="evict_first"
                )
            if NEED_M:
                dm_dtype = dm_ptr.dtype.element_ty
                tl.store(
                    dm_ptr + m_base + c0,
                    (dy_y0 * msg0 * (1.0 - tm0 * tm0)).to(dm_dtype),
                    eviction_policy="evict_first",
                )
                tl.store(
                    dm_ptr + m_base + c1,
                    (dy_y1 * msg1 * (1.0 - tm1 * tm1)).to(dm_dtype),
                    eviction_policy="evict_first",
                )
    elif SINGLE_PASS:
        cols = tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        h = tl.load(h_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
        msg = tl.load(msg_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tf = tanh(tl.load(f_ptr + f_base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32))
        tm = tanh(tl.load(m_ptr + m_base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32))
        y = (1.0 - tf) * h + tm * msg
        dy = tl.load(dy_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if NEED_W:
            tl.atomic_add(dw_part_ptr + stripe_base + cols, dy * (y * rstd), mask=in_col)
        if NEED_H or NEED_MSG or NEED_F or NEED_M:
            w = tl.load(w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            dy_w = dy * w
            coeff = rstd * rstd * rstd * (tl.sum(dy_w * y, axis=0) * inv_h)
            dy_y = dy_w * rstd - y * coeff
            if NEED_H:
                tl.store(
                    dh_ptr + base + cols,
                    (dy_y * (1.0 - tf)).to(dh_ptr.dtype.element_ty),
                    mask=in_col,
                    eviction_policy="evict_first",
                )
            if NEED_MSG:
                tl.store(
                    dmsg_ptr + base + cols,
                    (dy_y * tm).to(dmsg_ptr.dtype.element_ty),
                    mask=in_col,
                    eviction_policy="evict_first",
                )
            if NEED_F:
                tl.store(
                    df_ptr + f_base + cols,
                    (-dy_y * h * (1.0 - tf * tf)).to(df_ptr.dtype.element_ty),
                    mask=in_col,
                    eviction_policy="evict_first",
                )
            if NEED_M:
                tl.store(
                    dm_ptr + m_base + cols,
                    (dy_y * msg * (1.0 - tm * tm)).to(dm_ptr.dtype.element_ty),
                    mask=in_col,
                    eviction_policy="evict_first",
                )
    else:
        dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            h = tl.load(h_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            msg = tl.load(msg_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            tf = tanh(tl.load(f_ptr + f_base + cols, mask=in_col, other=0.0).to(tl.float32))
            tm = tanh(tl.load(m_ptr + m_base + cols, mask=in_col, other=0.0).to(tl.float32))
            y = (1.0 - tf) * h + tm * msg
            dy = tl.load(dy_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            if NEED_W:
                tl.atomic_add(dw_part_ptr + stripe_base + cols, dy * (y * rstd), mask=in_col)
            if NEED_H or NEED_MSG or NEED_F or NEED_M:
                w = tl.load(w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                dot += (dy * w) * y
        if NEED_H or NEED_MSG or NEED_F or NEED_M:
            coeff = rstd * rstd * rstd * (tl.sum(dot, axis=0) * inv_h)
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                h = tl.load(h_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
                msg = tl.load(msg_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                tf = tanh(
                    tl.load(f_ptr + f_base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                )
                tm = tanh(
                    tl.load(m_ptr + m_base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                )
                y = (1.0 - tf) * h + tm * msg
                dy = tl.load(dy_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                w = tl.load(w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                dy_y = (dy * w) * rstd - y * coeff
                if NEED_H:
                    tl.store(
                        dh_ptr + base + cols,
                        (dy_y * (1.0 - tf)).to(dh_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if NEED_MSG:
                    tl.store(
                        dmsg_ptr + base + cols,
                        (dy_y * tm).to(dmsg_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if NEED_F:
                    tl.store(
                        df_ptr + f_base + cols,
                        (-dy_y * h * (1.0 - tf * tf)).to(df_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if NEED_M:
                    tl.store(
                        dm_ptr + m_base + cols,
                        (dy_y * msg * (1.0 - tm * tm)).to(dm_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )


def _launch_tanh_gate_blend_rms_norm_fwd(
    hidden: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    *,
    save_rstd: bool,
    packed_fm: bool = False,
):
    h_dim = hidden.shape[-1]
    lead_shape = hidden.shape[:-1]
    num_rows = hidden.numel() // h_dim
    h_2d = hidden.contiguous().reshape(num_rows, h_dim)
    msg_2d = message.contiguous().reshape(num_rows, h_dim)
    if packed_fm:
        f_2d = forget_logits.contiguous().reshape(num_rows, 2 * h_dim)
        m_2d = f_2d
    else:
        f_2d = forget_logits.contiguous().reshape(num_rows, h_dim)
        m_2d = message_logits.contiguous().reshape(num_rows, h_dim)
    w_1d = norm_weight.contiguous().reshape(h_dim)
    out = torch.empty((num_rows, h_dim), device=hidden.device, dtype=out_dtype)
    rstd = torch.empty((num_rows,), device=hidden.device, dtype=torch.float32) if save_rstd else None
    if num_rows > 0:
        single_pass, split_tile, block_h, block_h1, num_warps = _dual_norm_launch(h_dim)
        rstd_arg = rstd if rstd is not None else out
        dev_idx = (h_2d.device.index or 0) if h_2d.is_cuda else -1
        align_or = (
            (
                h_2d.data_ptr()
                | msg_2d.data_ptr()
                | f_2d.data_ptr()
                | m_2d.data_ptr()
                | w_1d.data_ptr()
                | out.data_ptr()
                | rstd_arg.data_ptr()
            )
            & 15
        ) | ((num_rows | (2 * h_dim if packed_fm else h_dim)) >> 31)
        key = (
            _tanh_gate_blend_rms_norm_fwd_kernel,
            dev_idx,
            h_2d.dtype,
            msg_2d.dtype,
            f_2d.dtype,
            m_2d.dtype,
            w_1d.dtype,
            out_dtype,
            rstd_arg.dtype,
            save_rstd,
            single_pass,
            split_tile,
            block_h,
            block_h1,
            packed_fm,
            num_warps,
        )
        args = (h_2d, msg_2d, f_2d, m_2d, w_1d, out, rstd_arg, num_rows, h_dim, float(eps))
        if not try_direct_launch(_tanh_gate_blend_rms_norm_fwd_kernel, num_rows, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _tanh_gate_blend_rms_norm_fwd_kernel,
                (num_rows,),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "SAVE_RSTD": save_rstd,
                    "SINGLE_PASS": single_pass,
                    "BLOCK_H": block_h,
                    "SPLIT_TILE": split_tile,
                    "BLOCK_H1": block_h1,
                    "PACKED_FM": packed_fm,
                    "num_warps": num_warps,
                },
            )
    return out.reshape(*lead_shape, h_dim), h_2d, msg_2d, f_2d, m_2d, w_1d, rstd, num_rows, h_dim


def _launch_tanh_gate_blend_rms_norm_bwd(
    h_2d: torch.Tensor,
    msg_2d: torch.Tensor,
    f_2d: torch.Tensor,
    m_2d: torch.Tensor,
    w_1d: torch.Tensor,
    rstd: torch.Tensor,
    grad_out: torch.Tensor,
    dh: torch.Tensor,
    dmsg: torch.Tensor,
    df: torch.Tensor,
    dm: torch.Tensor,
    dw_part: torch.Tensor,
    num_rows: int,
    h_dim: int,
    *,
    need_h: bool,
    need_msg: bool,
    need_f: bool,
    need_m: bool,
    need_w: bool,
    packed_fm: bool = False,
) -> None:
    if num_rows <= 0:
        return
    dy_2d = grad_out.contiguous().reshape(num_rows, h_dim)
    single_pass, split_tile, block_h, block_h1, num_warps = _dual_norm_launch(h_dim)
    dev_idx = (h_2d.device.index or 0) if h_2d.is_cuda else -1
    align_or = (
        (
            h_2d.data_ptr()
            | msg_2d.data_ptr()
            | f_2d.data_ptr()
            | m_2d.data_ptr()
            | w_1d.data_ptr()
            | rstd.data_ptr()
            | dy_2d.data_ptr()
            | dh.data_ptr()
            | dmsg.data_ptr()
            | df.data_ptr()
            | dm.data_ptr()
            | dw_part.data_ptr()
        )
        & 15
    ) | ((num_rows | (2 * h_dim if packed_fm else h_dim)) >> 31)
    key = (
        _tanh_gate_blend_rms_norm_bwd_kernel,
        dev_idx,
        h_2d.dtype,
        msg_2d.dtype,
        f_2d.dtype,
        m_2d.dtype,
        w_1d.dtype,
        dy_2d.dtype,
        dw_part.dtype,
        need_h,
        need_msg,
        need_f,
        need_m,
        need_w,
        single_pass,
        split_tile,
        block_h,
        block_h1,
        _DNW_STRIPES,
        packed_fm,
        num_warps,
    )
    args = (h_2d, msg_2d, f_2d, m_2d, w_1d, rstd, dy_2d, dh, dmsg, df, dm, dw_part, num_rows, h_dim)
    if not try_direct_launch(_tanh_gate_blend_rms_norm_bwd_kernel, num_rows, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _tanh_gate_blend_rms_norm_bwd_kernel,
            (num_rows,),
            key,
            dev_idx,
            align_or,
            args,
            {
                "NEED_H": need_h,
                "NEED_MSG": need_msg,
                "NEED_F": need_f,
                "NEED_M": need_m,
                "NEED_W": need_w,
                "SINGLE_PASS": single_pass,
                "BLOCK_H": block_h,
                "DNW_STRIPES": _DNW_STRIPES,
                "SPLIT_TILE": split_tile,
                "BLOCK_H1": block_h1,
                "PACKED_FM": packed_fm,
                "num_warps": num_warps,
            },
        )


class _TanhGateBlendRmsNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        message: torch.Tensor,
        forget_logits: torch.Tensor,
        message_logits: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        need_any = any(ctx.needs_input_grad[:5])
        out, h_2d, msg_2d, f_2d, m_2d, w_1d, rstd, num_rows, h_dim = _launch_tanh_gate_blend_rms_norm_fwd(
            hidden, message, forget_logits, message_logits, norm_weight, eps, out_dtype, save_rstd=need_any
        )
        if need_any:
            ctx.save_for_backward(h_2d, msg_2d, f_2d, m_2d, w_1d, rstd)
            ctx.meta = (
                hidden.shape,
                message.shape,
                forget_logits.shape,
                message_logits.shape,
                norm_weight.shape,
                num_rows,
                h_dim,
            )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_h, need_msg, need_f, need_m, need_w = ctx.needs_input_grad[:5]
        if not (need_h or need_msg or need_f or need_m or need_w):
            return None, None, None, None, None, None, None
        h_2d, msg_2d, f_2d, m_2d, w_1d, rstd = ctx.saved_tensors
        h_shape, msg_shape, f_shape, m_shape, w_shape, num_rows, h_dim = ctx.meta
        dh = torch.empty_like(h_2d) if need_h else h_2d
        dmsg = torch.empty_like(msg_2d) if need_msg else msg_2d
        df = torch.empty_like(f_2d) if need_f else f_2d
        dm = torch.empty_like(m_2d) if need_m else m_2d
        dw_part = torch.zeros((_DNW_STRIPES, h_dim), device=h_2d.device, dtype=torch.float32) if need_w else w_1d
        _launch_tanh_gate_blend_rms_norm_bwd(
            h_2d,
            msg_2d,
            f_2d,
            m_2d,
            w_1d,
            rstd,
            grad_out,
            dh,
            dmsg,
            df,
            dm,
            dw_part,
            num_rows,
            h_dim,
            need_h=need_h,
            need_msg=need_msg,
            need_f=need_f,
            need_m=need_m,
            need_w=need_w,
            packed_fm=False,
        )
        dw = dw_part.sum(dim=0).to(w_1d.dtype).reshape(w_shape) if need_w else None
        return (
            dh.reshape(h_shape) if need_h else None,
            dmsg.reshape(msg_shape) if need_msg else None,
            df.reshape(f_shape) if need_f else None,
            dm.reshape(m_shape) if need_m else None,
            dw,
            None,
            None,
        )


def _project_packed_fm(
    gh_2d: torch.Tensor,
    forget_w: torch.Tensor,
    forget_b: torch.Tensor | None,
    msg_w: torch.Tensor,
    msg_b: torch.Tensor | None,
    proj_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h_dim = forget_w.shape[0]
    gh_c = gh_2d if gh_2d.dtype == proj_dtype else gh_2d.to(proj_dtype)
    wf_c = forget_w if forget_w.dtype == proj_dtype else forget_w.to(proj_dtype)
    wm_c = msg_w if msg_w.dtype == proj_dtype else msg_w.to(proj_dtype)
    w_fm = torch.cat((wf_c, wm_c), dim=0)
    b_fm: torch.Tensor | None = None
    if forget_b is not None or msg_b is not None:
        fb = (
            (forget_b if forget_b.dtype == proj_dtype else forget_b.to(proj_dtype))
            if forget_b is not None
            else torch.zeros(h_dim, device=forget_w.device, dtype=proj_dtype)
        )
        mb = (
            (msg_b if msg_b.dtype == proj_dtype else msg_b.to(proj_dtype))
            if msg_b is not None
            else torch.zeros(h_dim, device=msg_w.device, dtype=proj_dtype)
        )
        b_fm = torch.cat((fb, mb), dim=0)
    with torch.amp.autocast(gh_c.device.type, enabled=False):
        fm_2d = torch.nn.functional.linear(gh_c, w_fm, b_fm)
    return fm_2d, gh_c, w_fm


class _Rank64TanhGateBlendRmsNormFunction(torch.autograd.Function):
    """Fused rank-64 ``[forget_gate_proj; message_gate_proj]`` + tanh-gate blend + RMSNorm: drops saving ``[T, 2H]``
    gate logits across backward (``-72/-144 MiB/gate @8k``, ``-6.75/-13.5 GiB`` across 96 Inkling-2-Mini gates) by
    recomputing them from compact ``gate_hidden [T, 64]`` in one stacked GEMM."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        message: torch.Tensor,
        gate_hidden: torch.Tensor,
        forget_w: torch.Tensor,
        forget_b: torch.Tensor | None,
        msg_w: torch.Tensor,
        msg_b: torch.Tensor | None,
        norm_weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        need_any = any(ctx.needs_input_grad[:8])
        h_dim = hidden.shape[-1]
        num_rows = hidden.numel() // h_dim
        gate_dim = gate_hidden.shape[-1]
        proj_dtype = (
            torch.get_autocast_dtype("cuda")
            if (hidden.is_cuda and torch.is_autocast_enabled("cuda"))
            else forget_w.dtype
        )
        gh_2d = gate_hidden.contiguous().reshape(num_rows, gate_dim)
        fm_2d, _, _ = _project_packed_fm(gh_2d, forget_w, forget_b, msg_w, msg_b, proj_dtype)
        out, h_2d, msg_2d, _, _, w_1d, rstd, _, _ = _launch_tanh_gate_blend_rms_norm_fwd(
            hidden, message, fm_2d, fm_2d, norm_weight, eps, out_dtype, save_rstd=need_any, packed_fm=True
        )
        del fm_2d
        if need_any:
            ctx.save_for_backward(h_2d, msg_2d, gh_2d, forget_w, forget_b, msg_w, msg_b, w_1d, rstd)
            ctx.meta = (
                hidden.shape,
                message.shape,
                gate_hidden.shape,
                gate_hidden.dtype,
                norm_weight.shape,
                num_rows,
                h_dim,
                proj_dtype,
            )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_h, need_msg, need_gh, need_wf, need_bf, need_wm, need_bm, need_nw = ctx.needs_input_grad[:8]
        need_f = need_gh or need_wf or need_bf
        need_m = need_gh or need_wm or need_bm
        if not (need_h or need_msg or need_f or need_m or need_nw):
            return (None,) * 10
        h_2d, msg_2d, gh_2d, forget_w, forget_b, msg_w, msg_b, w_1d, rstd = ctx.saved_tensors
        h_shape, msg_shape, gh_shape, gh_dtype, w_shape, num_rows, h_dim, proj_dtype = ctx.meta
        if num_rows == 0:
            return (
                torch.zeros(h_shape, device=h_2d.device, dtype=h_2d.dtype) if need_h else None,
                torch.zeros(msg_shape, device=msg_2d.device, dtype=msg_2d.dtype) if need_msg else None,
                torch.zeros(gh_shape, device=gh_2d.device, dtype=gh_dtype) if need_gh else None,
                torch.zeros_like(forget_w) if need_wf else None,
                torch.zeros_like(forget_b) if (need_bf and forget_b is not None) else None,
                torch.zeros_like(msg_w) if need_wm else None,
                torch.zeros_like(msg_b) if (need_bm and msg_b is not None) else None,
                torch.zeros(w_shape, device=w_1d.device, dtype=w_1d.dtype) if need_nw else None,
                None,
                None,
            )
        fm_2d, gh_c, w_fm = _project_packed_fm(gh_2d, forget_w, forget_b, msg_w, msg_b, proj_dtype)
        dh = torch.empty_like(h_2d) if need_h else h_2d
        dmsg = torch.empty_like(msg_2d) if need_msg else msg_2d
        dfm_2d = torch.empty_like(fm_2d) if (need_f or need_m) else fm_2d
        dw_part = torch.zeros((_DNW_STRIPES, h_dim), device=h_2d.device, dtype=torch.float32) if need_nw else w_1d
        _launch_tanh_gate_blend_rms_norm_bwd(
            h_2d,
            msg_2d,
            fm_2d,
            fm_2d,
            w_1d,
            rstd,
            grad_out,
            dh,
            dmsg,
            dfm_2d,
            dfm_2d,
            dw_part,
            num_rows,
            h_dim,
            need_h=need_h,
            need_msg=need_msg,
            need_f=need_f,
            need_m=need_m,
            need_w=need_nw,
            packed_fm=True,
        )
        del fm_2d
        dgh: torch.Tensor | None = None
        dw_f: torch.Tensor | None = None
        dw_m: torch.Tensor | None = None
        db_f: torch.Tensor | None = None
        db_m: torch.Tensor | None = None
        with torch.amp.autocast(h_2d.device.type, enabled=False):
            if need_gh:
                dgh_2d = torch.mm(dfm_2d, w_fm)
                dgh = (dgh_2d if dgh_2d.dtype == gh_dtype else dgh_2d.to(gh_dtype)).reshape(gh_shape)
            if need_wf and need_wm:
                dw_fm = torch.mm(dfm_2d.t(), gh_c)
                dw_f = dw_fm[:h_dim].to(forget_w.dtype).contiguous()
                dw_m = dw_fm[h_dim:].to(msg_w.dtype).contiguous()
            elif need_wf:
                dw_f = torch.mm(dfm_2d[:, :h_dim].t(), gh_c).to(forget_w.dtype)
            elif need_wm:
                dw_m = torch.mm(dfm_2d[:, h_dim:].t(), gh_c).to(msg_w.dtype)
            if need_bf and forget_b is not None:
                db_f = (
                    dfm_2d[:, :h_dim].sum(dim=0, dtype=torch.float32)
                    if forget_b.dtype == torch.float32
                    else dfm_2d[:, :h_dim].sum(dim=0).to(forget_b.dtype)
                )
            if need_bm and msg_b is not None:
                db_m = (
                    dfm_2d[:, h_dim:].sum(dim=0, dtype=torch.float32)
                    if msg_b.dtype == torch.float32
                    else dfm_2d[:, h_dim:].sum(dim=0).to(msg_b.dtype)
                )
        del dfm_2d, w_fm
        dw_norm = dw_part.sum(dim=0).to(w_1d.dtype).reshape(w_shape) if need_nw else None
        return (
            dh.reshape(h_shape) if need_h else None,
            dmsg.reshape(msg_shape) if need_msg else None,
            dgh,
            dw_f,
            db_f,
            dw_m,
            db_m,
            dw_norm,
            None,
            None,
        )


def fused_rank64_tanh_gate_blend_rms_norm(
    hidden: torch.Tensor,
    message: torch.Tensor,
    gate_hidden: torch.Tensor,
    forget_w: torch.Tensor,
    forget_b: torch.Tensor | None,
    msg_w: torch.Tensor,
    msg_b: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused stacked ``[forget_gate_proj; message_gate_proj]`` + tanh-gate blend + RMSNorm dropping ``[T, 2H]``
    gate logits across backward."""
    if not torch.is_grad_enabled():
        h_dim = hidden.shape[-1]
        num_rows = hidden.numel() // h_dim
        proj_dtype = (
            torch.get_autocast_dtype("cuda")
            if (hidden.is_cuda and torch.is_autocast_enabled("cuda"))
            else forget_w.dtype
        )
        gh_2d = gate_hidden.contiguous().reshape(num_rows, gate_hidden.shape[-1])
        fm_2d, _, _ = _project_packed_fm(gh_2d, forget_w, forget_b, msg_w, msg_b, proj_dtype)
        out, *_ = _launch_tanh_gate_blend_rms_norm_fwd(
            hidden, message, fm_2d, fm_2d, norm_weight, eps, out_dtype, save_rstd=False, packed_fm=True
        )
        return out
    return _Rank64TanhGateBlendRmsNormFunction.apply(
        hidden, message, gate_hidden, forget_w, forget_b, msg_w, msg_b, norm_weight, float(eps), out_dtype
    )


def fused_tanh_gate_blend_rms_norm(
    hidden: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused ``RMSNorm((1 - tanh(f)) * h + tanh(m) * msg, norm_weight).to(out_dtype)`` in one Triton pass."""
    if not torch.is_grad_enabled():
        out, *_ = _launch_tanh_gate_blend_rms_norm_fwd(
            hidden, message, forget_logits, message_logits, norm_weight, eps, out_dtype, save_rstd=False
        )
        return out
    return _TanhGateBlendRmsNormFunction.apply(
        hidden, message, forget_logits, message_logits, norm_weight, float(eps), out_dtype
    )


def supports_fused_attention_residual(*tensors: torch.Tensor) -> bool:
    return all(t.is_cuda and t.dtype in _SUPPORTED_DTYPES for t in tensors)


def supports_fused_residual_blocks_rms_norm(
    blocks: tuple[torch.Tensor, ...],
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    norm_weights: tuple[torch.Tensor, ...],
    out_dtype: torch.dtype,
) -> bool:
    """Whether :func:`fused_attention_residual_blocks_rms_norm` supports these tensors."""
    if (
        len(blocks) > MAX_DIRECT_BLOCKS
        or not partial_block_states.is_cuda
        or partial_block_states.dtype not in _SUPPORTED_DTYPES
        or out_dtype not in _SUPPORTED_DTYPES
    ):
        return False
    device = partial_block_states.device
    if (
        queries.device != device
        or queries.dtype not in _SUPPORTED_DTYPES
        or hasattr(queries, "_local_tensor")
        or len(norm_weights) != queries.shape[0]
    ):
        return False
    shape = partial_block_states.shape
    hidden = shape[-1]
    if blocks:
        b0_dtype = blocks[0].dtype
        if b0_dtype not in _SUPPORTED_DTYPES:
            return False
        for b in blocks:
            if b.device != device or b.shape != shape or b.dtype != b0_dtype:
                return False
    if norm_weights:
        w0_dtype = norm_weights[0].dtype
        if w0_dtype not in _SUPPORTED_DTYPES:
            return False
        for w in norm_weights:
            if (
                w.ndim != 1
                or w.shape[0] != hidden
                or w.dtype != w0_dtype
                or w.device != device
                or hasattr(w, "_local_tensor")
            ):
                return False
    return True


def fused_attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``softmax((norm([block_states, partial]) @ queries.T) * H^-0.5).T @ norm([block_states, partial])`` in fp32."""
    return _BlockAttentionResidualFunction.apply(block_states, partial_block_states, queries, float(eps))


def fused_attention_residual_blocks(
    partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float, *blocks: torch.Tensor
) -> torch.Tensor:
    """Zero-copy attention residual over separate ``[B, L, H]`` block tensors without ``torch.cat``."""
    if len(blocks) <= MAX_DIRECT_BLOCKS and (len(blocks) <= 1 or all(b.dtype == blocks[0].dtype for b in blocks)):
        if not torch.is_grad_enabled():
            out, _, _ = _run_attention_residual_blocks_fwd(
                partial_block_states, queries, float(eps), blocks, save_stats=False
            )
            return out
        return _BlockAttentionResidualBlocksFunction.apply(partial_block_states, queries, float(eps), *blocks)
    stacked = torch.stack(blocks, dim=-2)
    return _BlockAttentionResidualFunction.apply(stacked, partial_block_states, queries, float(eps))


def fused_attention_residual_blocks_rms_norm(
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    norm_weights: torch.Tensor,
    eps: float,
    norm_eps: float,
    out_dtype: torch.dtype,
    *blocks: torch.Tensor,
    skip_dxp_box: list[torch.Tensor | None] | None = None,
    accum_dx_blocks_box: list[list[torch.Tensor | None] | None] | None = None,
    emit_dx_blocks_box: list[list[torch.Tensor | None] | None] | None = None,
    emit_block_grad_mask: int = 0,
    emit_last_skip_box: list[torch.Tensor | None] | None = None,
    stats_slot: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] | None = None,
) -> torch.Tensor:
    """Fused zero-copy attention residual + ``Inkling2RMSNorm`` + cast returning contiguous ``[num_q, *lead, H]``."""
    if not torch.is_grad_enabled():
        want_stats = stats_slot is not None
        out, saved, _ = _run_attention_residual_blocks_rms_norm_fwd(
            partial_block_states,
            queries,
            norm_weights,
            float(eps),
            float(norm_eps),
            out_dtype,
            blocks,
            save_stats=want_stats,
        )
        if want_stats and stats_slot is not None and saved is not None:
            rstd, logits, weights, out_rstd = saved[3], saved[4], saved[5], saved[6]
            stats_slot[0] = (rstd.detach(), logits.detach(), weights.detach(), out_rstd.detach())
        return out
    return _BlockAttentionResidualBlocksRmsNormFunction.apply(
        partial_block_states,
        queries,
        norm_weights,
        float(eps),
        float(norm_eps),
        out_dtype,
        skip_dxp_box,
        accum_dx_blocks_box,
        emit_dx_blocks_box,
        int(emit_block_grad_mask),
        emit_last_skip_box,
        *blocks,
    )


def replay_attention_residual_blocks_rms_norm(
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    norm_weights: torch.Tensor,
    saved_out: torch.Tensor,
    rstd: torch.Tensor,
    logits: torch.Tensor,
    weights: torch.Tensor,
    out_rstd: torch.Tensor,
    out_dtype: torch.dtype,
    *blocks: torch.Tensor,
    skip_dxp_box: list[torch.Tensor | None] | None = None,
    accum_dx_blocks_box: list[list[torch.Tensor | None] | None] | None = None,
    emit_dx_blocks_box: list[list[torch.Tensor | None] | None] | None = None,
    emit_block_grad_mask: int = 0,
    emit_last_skip_box: list[torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Zero-launch Pass-2 replay of :func:`fused_attention_residual_blocks_rms_norm`."""
    if not torch.is_grad_enabled():
        out_view = saved_out.detach()
        return out_view.view_as(out_view)
    return _ReplayBlockAttentionResidualBlocksRmsNormFunction.apply(
        partial_block_states,
        queries,
        norm_weights,
        (saved_out, rstd, logits, weights, out_rstd),
        None,
        out_dtype,
        skip_dxp_box,
        accum_dx_blocks_box,
        emit_dx_blocks_box,
        int(emit_block_grad_mask),
        emit_last_skip_box,
        *blocks,
    )


def fused_dual_norm_cat(a: torch.Tensor, b: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``cat([norm(a.float()), norm(b.float())], dim=-1).to(out_dtype)`` without fp32 intermediates."""
    return _DualNormCatFunction.apply(a, b, float(eps), out_dtype)


def fused_tanh_gate_blend(
    hidden: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, message_logits: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget_logits)) * hidden + tanh(message_logits) * message`` in fp32."""
    return _TanhGateBlendFunction.apply(hidden, message, forget_logits, message_logits)


def warm_inkling2_residual_kernels(
    device: torch.device,
    block_dtype: torch.dtype,
    query_dtype: torch.dtype,
    hidden: int,
    query_counts: tuple[int, ...],
    eps: float,
    *,
    with_message_gate: bool = False,
) -> None:
    """Compile the attention-residual kernels (and Mini's message-gate kernels) for one row, forward and backward."""
    if device.type != "cuda" or block_dtype not in _SUPPORTED_DTYPES or query_dtype not in _SUPPORTED_DTYPES:
        return
    with torch.enable_grad():
        for num_q in sorted(set(query_counts)):
            block = torch.zeros(1, 1, hidden, device=device, dtype=block_dtype, requires_grad=True)
            for partial_dtype in {block_dtype, torch.float32}:
                partial = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
                for req_q in (True, False):
                    queries = torch.zeros(num_q, hidden, device=device, dtype=query_dtype, requires_grad=req_q)
                    out = fused_attention_residual(block, partial, queries, eps)
                    targets = (block, partial, queries) if req_q else (block, partial)
                    torch.autograd.grad(out.sum(), targets)
                with torch.no_grad():
                    fused_attention_residual(
                        block.detach(),
                        partial.detach(),
                        torch.zeros(num_q, hidden, device=device, dtype=query_dtype),
                        eps,
                    )
                warm_counts_frozen = (1, 3, 4) if num_q == 1 else ((2, 4, 5) if num_q == 3 else (1,))
                warm_blocks = [
                    torch.zeros(1, hidden, device=device, dtype=block_dtype, requires_grad=True)
                    for _ in range(max(warm_counts_frozen))
                ]
                for nw_dtype in {block_dtype, torch.float32}:
                    for n_blk in warm_counts_frozen:
                        with torch.no_grad():
                            fused_attention_residual_blocks_rms_norm(
                                partial.detach(),
                                torch.zeros(num_q, hidden, device=device, dtype=query_dtype),
                                torch.ones(num_q, hidden, device=device, dtype=nw_dtype),
                                eps,
                                eps,
                                block_dtype,
                                *(b.detach() for b in warm_blocks[:n_blk]),
                            )
                    for req_q, req_nw in ((False, False), (True, True)):
                        queries_f = torch.zeros(num_q, hidden, device=device, dtype=query_dtype, requires_grad=req_q)
                        norm_w = torch.ones(num_q, hidden, device=device, dtype=nw_dtype, requires_grad=req_nw)
                        counts = warm_counts_frozen if not (req_q or req_nw) else (1,)
                        for n_blk in counts:
                            blks = warm_blocks[:n_blk]
                            rn_targets = (partial, *blks, queries_f, norm_w) if req_q else (partial, *blks)
                            out_rn = fused_attention_residual_blocks_rms_norm(
                                partial, queries_f, norm_w, eps, eps, block_dtype, *blks
                            )
                            torch.autograd.grad(out_rn.sum(), rn_targets)
                            accum_box: list[list[torch.Tensor | None] | None] = [
                                [torch.zeros(1, hidden, device=device, dtype=block_dtype) for _ in range(n_blk)]
                            ]
                            out_rn_acc = fused_attention_residual_blocks_rms_norm(
                                partial,
                                queries_f,
                                norm_w,
                                eps,
                                eps,
                                block_dtype,
                                *blks,
                                accum_dx_blocks_box=accum_box,
                            )
                            torch.autograd.grad(out_rn_acc.sum(), rn_targets)
                            for skip_dtype in {block_dtype, partial_dtype}:
                                skip_box: list[torch.Tensor | None] = [
                                    torch.zeros(1, hidden, device=device, dtype=skip_dtype)
                                ]
                                out_rn_skip = fused_attention_residual_blocks_rms_norm(
                                    partial, queries_f, norm_w, eps, eps, block_dtype, *blks, skip_dxp_box=skip_box
                                )
                                torch.autograd.grad(out_rn_skip.sum(), rn_targets)
                                accum_box2: list[list[torch.Tensor | None] | None] = [
                                    [torch.zeros(1, hidden, device=device, dtype=block_dtype) for _ in range(n_blk)]
                                ]
                                skip_box2: list[torch.Tensor | None] = [
                                    torch.zeros(1, hidden, device=device, dtype=skip_dtype)
                                ]
                                out_rn_both = fused_attention_residual_blocks_rms_norm(
                                    partial,
                                    queries_f,
                                    norm_w,
                                    eps,
                                    eps,
                                    block_dtype,
                                    *blks,
                                    skip_dxp_box=skip_box2,
                                    accum_dx_blocks_box=accum_box2,
                                )
                                torch.autograd.grad(out_rn_both.sum(), rn_targets)
        if with_message_gate:
            for num_q in sorted(set(query_counts)):
                for partial_dtype in {block_dtype, torch.float32}:
                    partial_mg = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
                    blk_mg = torch.zeros(1, hidden, device=device, dtype=block_dtype, requires_grad=True)
                    q_mg = torch.zeros(num_q, hidden, device=device, dtype=query_dtype)
                    with torch.no_grad():
                        fused_attention_residual_blocks(partial_mg.detach(), q_mg, eps, blk_mg.detach())
                    out_mg = fused_attention_residual_blocks(partial_mg, q_mg, eps, blk_mg)
                    torch.autograd.grad(out_mg.sum(), (partial_mg, blk_mg))
            for h_dtype in {block_dtype, torch.float32}:
                h = torch.zeros(1, hidden, device=device, dtype=h_dtype, requires_grad=True)
                msg = torch.zeros(1, hidden, device=device, dtype=torch.float32, requires_grad=True)
                for proj_dtype in {block_dtype, torch.float32}:
                    normed = fused_dual_norm_cat(h, msg, eps, proj_dtype)
                    torch.autograd.grad(normed.sum(), (h, msg))
                    f_log = torch.zeros(1, hidden, device=device, dtype=proj_dtype, requires_grad=True)
                    m_log = torch.zeros(1, hidden, device=device, dtype=proj_dtype, requires_grad=True)
                    blended = fused_tanh_gate_blend(h, msg, f_log, m_log)
                    torch.autograd.grad(blended.sum(), (h, msg, f_log, m_log))
                    gh_w = torch.zeros(1, 64, device=device, dtype=proj_dtype, requires_grad=True)
                    wf_w = torch.zeros(hidden, 64, device=device, dtype=proj_dtype)
                    wm_w = torch.zeros(hidden, 64, device=device, dtype=proj_dtype)
                    for nw_dtype in {block_dtype, torch.float32}:
                        nw_mg = torch.ones(hidden, device=device, dtype=nw_dtype)
                        with torch.no_grad():
                            fused_tanh_gate_blend_rms_norm(
                                h.detach(), msg.detach(), f_log.detach(), m_log.detach(), nw_mg, eps, block_dtype
                            )
                        for req_w in (False, True):
                            nw_r = torch.ones(hidden, device=device, dtype=nw_dtype, requires_grad=req_w)
                            out_bm = fused_tanh_gate_blend_rms_norm(h, msg, f_log, m_log, nw_r, eps, block_dtype)
                            targs = (h, msg, f_log, m_log, nw_r) if req_w else (h, msg, f_log, m_log)
                            torch.autograd.grad(out_bm.sum(), targs)
                        with torch.no_grad():
                            fused_rank64_tanh_gate_blend_rms_norm(
                                h.detach(),
                                msg.detach(),
                                gh_w.detach(),
                                wf_w,
                                None,
                                wm_w,
                                None,
                                nw_mg,
                                eps,
                                block_dtype,
                            )
                        for req_w in (False, True):
                            nw_r = torch.ones(hidden, device=device, dtype=nw_dtype, requires_grad=req_w)
                            out_r64 = fused_rank64_tanh_gate_blend_rms_norm(
                                h, msg, gh_w, wf_w, None, wm_w, None, nw_r, eps, block_dtype
                            )
                            targs_r64 = (h, msg, gh_w, nw_r) if req_w else (h, msg, gh_w)
                            torch.autograd.grad(out_r64.sum(), targs_r64)
