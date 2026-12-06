"""Fused Triton kernels for Inkling 2's block/message attention residuals and Inkling-2-Mini's message gate.

Single-CTA L2-resident kernels read zero-copy block tensors (or a 4D stack) and fp32 partial states in one launch per
forward/backward without ``torch.cat``, softmax launches, or fp32 normed stacks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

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
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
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


def _residual_fused_launch(
    hidden: int, num_q: int, fuse_rms_norm: bool, *, backward: bool = False
) -> tuple[bool, bool, int, int, int]:
    """Choose ``(single_tile, split_tile, block_h, block_h1, num_warps)`` for the direct-pointer residual kernels."""
    if num_q in (1, 3) and hidden <= _SINGLE_TILE_MAX_H:
        p0 = 1 << (hidden.bit_length() - 1) if hidden > 0 else 0
        p1 = hidden - p0
        # Exact sum of two powers of two (e.g. 4608=4096+512, 2304=2048+256, 3072=2048+1024, 6144=4096+2048):
        # zero dead warps, zero masks, and eliminates the tiled loop + repeated cross-warp reductions.
        if 256 <= p1 < p0 <= 4096 and (p1 & (p1 - 1)) == 0:
            num_warps = 8 if (num_q == 3 and backward) else 4
            return False, True, p0, p1, num_warps
        if num_q == 1:
            if hidden >= 16 and (hidden & (hidden - 1)) == 0:
                num_warps = 16 if hidden >= 8192 else (8 if hidden >= 4096 else 4)
                return True, False, hidden, 1, num_warps
            block_h = triton.next_power_of_2(max(hidden, 16))
            num_warps = 16 if block_h >= 8192 else (8 if block_h >= 4096 else 4)
            return True, False, block_h, 1, num_warps
    block_h = min(256, _single_cta_block_h(hidden)) if (num_q > 1 and fuse_rms_norm) else _single_cta_block_h(hidden)
    return False, False, block_h, 1, 4


def _dual_norm_launch(hidden: int) -> tuple[bool, int, int]:
    if hidden <= _DUAL_NORM_SINGLE_PASS_MAX_H:
        block_h = triton.next_power_of_2(max(hidden, 16))
        return True, block_h, 8 if block_h >= 2048 else 4
    return False, _RESIDUAL_MAX_BLOCK_H, 4


def _q_pad(num_queries: int) -> int:
    return 2 if num_queries <= 1 else triton.next_power_of_2(num_queries)


def _pad_block_ptrs(blocks: list[torch.Tensor], dummy: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(blocks[i] if i < len(blocks) else dummy for i in range(MAX_DIRECT_BLOCKS))


def _resolve_residual_max_blocks(
    num_blocks: int, num_q: int, split_tile: bool, fuse_rms_norm: bool, save_grad_params: bool
) -> int:
    """Bucket ``num_blocks`` into a compile-time ``MAX_BLOCKS`` bound on the hot fused-RMSNorm SPLIT_TILE path."""
    if not (split_tile and fuse_rms_norm and not save_grad_params):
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


def _resolve_residual_cache_blocks(
    max_blocks: int,
    num_q: int,
    hidden: int,
    split_tile: bool,
    fuse_rms_norm: bool,
    save_grad_params: bool,
    block_dtype: torch.dtype,
    *,
    backward: bool,
) -> bool:
    """Whether SPLIT_TILE holds ``b0..b{MAX_BLOCKS-1}`` in registers across passes.

    Only enabled where holding blocks does not collapse CTA occupancy: single-block ``1q`` forward (``w=4``) and
    narrow-dtype ``3q`` backward (already ``w=8``). Multi-block ``1q`` and ``3q`` forward stay on L1/L2 re-reads at
    ``w=4``.
    """
    if not (split_tile and fuse_rms_norm and not save_grad_params and hidden <= 4608):
        return False
    if num_q == 1:
        return (not backward) and max_blocks == 1
    if num_q == 3:
        return backward and block_dtype in (torch.bfloat16, torch.float16)
    return False


def _resolve_residual_num_warps(
    base_warps: int,
    num_q: int,
    hidden: int,
    max_blocks: int,
    cache_blocks: bool,
    *,
    backward: bool,
) -> int:
    if cache_blocks and hidden >= 4096 and num_q == 3:
        return max(base_warps, 8)
    return base_warps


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
    single_tile: bool,
    save_stats: bool,
    num_q: int,
    q_pad: int,
    block_h: int,
    split_tile: bool,
    block_h1: int,
    num_warps: int,
) -> None:
    dev_idx = partial_2d.device.index if partial_2d.is_cuda else -1
    b_align = b_ptrs[num_blocks].data_ptr() if num_blocks < MAX_DIRECT_BLOCKS else 0
    b0_dtype = b_ptrs[0].dtype
    b_uniform = True
    for i in range(num_blocks):
        bi = b_ptrs[i]
        b_align |= bi.data_ptr()
        if bi.dtype != b0_dtype:
            b_align |= 1
            b_uniform = False
    if num_blocks < MAX_DIRECT_BLOCKS and b_ptrs[num_blocks].dtype != b0_dtype:
        b_align |= 1
        b_uniform = False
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
    max_blocks = _resolve_residual_max_blocks(num_blocks, num_q, split_tile, fuse_rms_norm, False)
    cache_blocks = b_uniform and _resolve_residual_cache_blocks(
        max_blocks, num_q, hidden, split_tile, fuse_rms_norm, False, b0_dtype, backward=False
    )
    eff_warps = _resolve_residual_num_warps(num_warps, num_q, hidden, max_blocks, cache_blocks, backward=False)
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
        block_h,
        split_tile,
        block_h1,
        max_blocks,
        cache_blocks,
        eff_warps,
    )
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
                "BLOCK_H": block_h,
                "SPLIT_TILE": split_tile,
                "BLOCK_H1": block_h1,
                "MAX_BLOCKS": max_blocks,
                "CACHE_BLOCKS": cache_blocks,
                "num_warps": eff_warps,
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
    single_tile: bool,
    has_skip_dxp: bool,
    accum_dx_blocks: bool,
    save_da: bool,
    save_dnw: bool,
    num_q: int,
    q_pad: int,
    block_h: int,
    split_tile: bool,
    block_h1: int,
    num_warps: int,
) -> None:
    dev_idx = partial_2d.device.index if partial_2d.is_cuda else -1
    b_align = (b_ptrs[num_blocks].data_ptr() | dx_ptrs[num_blocks].data_ptr()) if num_blocks < MAX_DIRECT_BLOCKS else 0
    b0_dtype = b_ptrs[0].dtype
    dx0_dtype = dx_ptrs[0].dtype
    b_uniform = True
    for i in range(num_blocks):
        bi = b_ptrs[i]
        di = dx_ptrs[i]
        b_align |= bi.data_ptr() | di.data_ptr()
        if bi.dtype != b0_dtype or di.dtype != dx0_dtype:
            b_align |= 1
            if bi.dtype != b0_dtype:
                b_uniform = False
    if num_blocks < MAX_DIRECT_BLOCKS and (
        b_ptrs[num_blocks].dtype != b0_dtype or dx_ptrs[num_blocks].dtype != dx0_dtype
    ):
        b_align |= 1
        if b_ptrs[num_blocks].dtype != b0_dtype:
            b_uniform = False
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
    save_grad_params = save_da or save_dnw
    max_blocks = _resolve_residual_max_blocks(num_blocks, num_q, split_tile, fuse_rms_norm, save_grad_params)
    cache_blocks = b_uniform and _resolve_residual_cache_blocks(
        max_blocks, num_q, hidden, split_tile, fuse_rms_norm, save_grad_params, b0_dtype, backward=True
    )
    eff_warps = _resolve_residual_num_warps(num_warps, num_q, hidden, max_blocks, cache_blocks, backward=True)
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
        block_h,
        split_tile,
        block_h1,
        max_blocks,
        cache_blocks,
        eff_warps,
    )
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
                "BLOCK_H": block_h,
                "SPLIT_TILE": split_tile,
                "BLOCK_H1": block_h1,
                "MAX_BLOCKS": max_blocks,
                "CACHE_BLOCKS": cache_blocks,
                "num_warps": eff_warps,
            },
        )


@triton.jit
def _split_fold(a0, a1, SPLIT_R: tl.constexpr, BLOCK_H1: tl.constexpr):
    """Fold ``(BLOCK_H,) + (BLOCK_H1,)`` locally in registers into one ``(BLOCK_H1,)`` accumulator."""
    return tl.sum(tl.reshape(a0, (SPLIT_R, BLOCK_H1)), axis=0) + a1


@triton.jit
def _reduce_folded4(fa, fb, fc, fd):
    """Reduce four ``(BLOCK_H1,)`` folded accumulators in one cross-warp ``tl.sum``."""
    s_ab, s_cd = tl.split(tl.sum(tl.join(tl.join(fa, fb), tl.join(fc, fd)), axis=0))
    sa, sb = tl.split(s_ab)
    sc, sd = tl.split(s_cd)
    return sa, sb, sc, sd


@triton.jit
def _reduce_folded8(f0, f1, f2, f3, f4, f5, f6, f7):
    """Reduce eight ``(BLOCK_H1,)`` folded accumulators in one cross-warp ``tl.sum``."""
    j01 = tl.join(f0, f1)
    j23 = tl.join(f2, f3)
    j45 = tl.join(f4, f5)
    j67 = tl.join(f6, f7)
    s03, s47 = tl.split(tl.sum(tl.join(tl.join(j01, j23), tl.join(j45, j67)), axis=0))
    s01, s23 = tl.split(s03)
    s45, s67 = tl.split(s47)
    r0, r1 = tl.split(s01)
    r2, r3 = tl.split(s23)
    r4, r5 = tl.split(s45)
    r6, r7 = tl.split(s67)
    return r0, r1, r2, r3, r4, r5, r6, r7


@triton.jit
def _split_sum1(a0, a1, SPLIT_R: tl.constexpr, BLOCK_H1: tl.constexpr):
    """Fold ``(BLOCK_H,) + (BLOCK_H1,)`` locally in registers before one cross-warp reduction."""
    return tl.sum(_split_fold(a0, a1, SPLIT_R, BLOCK_H1), axis=0)


@triton.jit
def _split_sum2(a0, a1, b0, b1, SPLIT_R: tl.constexpr, BLOCK_H1: tl.constexpr):
    """Fold two split vectors locally in registers and reduce both in one cross-warp ``tl.sum``."""
    fa = _split_fold(a0, a1, SPLIT_R, BLOCK_H1)
    fb = _split_fold(b0, b1, SPLIT_R, BLOCK_H1)
    return tl.split(tl.sum(tl.join(fa, fb), axis=0))


@triton.jit
def _split_sum3(a0, a1, b0, b1, c0, c1, SPLIT_R: tl.constexpr, BLOCK_H1: tl.constexpr):
    """Fold three split vectors locally in registers and reduce all three in one cross-warp ``tl.sum``."""
    fa = _split_fold(a0, a1, SPLIT_R, BLOCK_H1)
    fb = _split_fold(b0, b1, SPLIT_R, BLOCK_H1)
    fc = _split_fold(c0, c1, SPLIT_R, BLOCK_H1)
    fz = tl.zeros((BLOCK_H1,), dtype=tl.float32)
    sa, sb, sc, _ = _reduce_folded4(fa, fb, fc, fz)
    return sa, sb, sc


@triton.jit
def _split_sum4(a0, a1, b0, b1, c0, c1, d0, d1, SPLIT_R: tl.constexpr, BLOCK_H1: tl.constexpr):
    """Fold four split vectors locally in registers and reduce all four in one cross-warp ``tl.sum``."""
    fa = _split_fold(a0, a1, SPLIT_R, BLOCK_H1)
    fb = _split_fold(b0, b1, SPLIT_R, BLOCK_H1)
    fc = _split_fold(c0, c1, SPLIT_R, BLOCK_H1)
    fd = _split_fold(d0, d1, SPLIT_R, BLOCK_H1)
    return _reduce_folded4(fa, fb, fc, fd)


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
    SPLIT_TILE: tl.constexpr = False,
    BLOCK_H1: tl.constexpr = 1,
    MAX_BLOCKS: tl.constexpr = 8,
    CACHE_BLOCKS: tl.constexpr = False,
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

        if SPLIT_TILE:
            SPLIT_R: tl.constexpr = BLOCK_H // BLOCK_H1
            cols0 = tl.arange(0, BLOCK_H)
            cols1 = BLOCK_H + tl.arange(0, BLOCK_H1)
            qv0 = tl.load(queries_ptr + cols0).to(tl.float32)
            qv1 = tl.load(queries_ptr + cols1).to(tl.float32)
            xp0_raw = tl.load(partial_ptr + p_off + cols0, eviction_policy="evict_first")
            xp1_raw = tl.load(partial_ptr + p_off + cols1, eviction_policy="evict_first")
            xp0 = xp0_raw.to(tl.float32)
            xp1 = xp1_raw.to(tl.float32)
            fp_sq = _split_fold(xp0 * xp0, xp1 * xp1, SPLIT_R, BLOCK_H1)
            fp_dot = _split_fold(xp0 * qv0, xp1 * qv1, SPLIT_R, BLOCK_H1)
            if CACHE_BLOCKS:
                b_ty: tl.constexpr = b0_ptr.dtype.element_ty
                xb0_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                xb0_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                if MAX_BLOCKS > 1:
                    xb1_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb1_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                    xb2_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb2_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                if MAX_BLOCKS > 3:
                    xb3_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb3_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                    xb4_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb4_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                    xb5_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb5_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                    xb6_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb6_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                    xb7_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb7_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
            if MAX_BLOCKS == 1:
                if num_blocks > 0:
                    if CACHE_BLOCKS:
                        xb0_0 = tl.load(b0_ptr + b_off + cols0, eviction_policy="evict_first")
                        xb0_1 = tl.load(b0_ptr + b_off + cols1, eviction_policy="evict_first")
                        x0 = xb0_0.to(tl.float32)
                        x1 = xb0_1.to(tl.float32)
                    else:
                        x0 = tl.load(b0_ptr + b_off + cols0).to(tl.float32)
                        x1 = tl.load(b0_ptr + b_off + cols1).to(tl.float32)
                    f0_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                    f0_dot = _split_fold(x0 * qv0, x1 * qv1, SPLIT_R, BLOCK_H1)
                    sq_p, dot_p, sq0, dot0 = _reduce_folded4(fp_sq, fp_dot, f0_sq, f0_dot)
                else:
                    sq_p, dot_p = tl.split(tl.sum(tl.join(fp_sq, fp_dot), axis=0))
            else:
                z_fold = tl.zeros((BLOCK_H1,), dtype=tl.float32)
                if num_blocks > 0:
                    if CACHE_BLOCKS:
                        xb0_0 = tl.load(b0_ptr + b_off + cols0, eviction_policy="evict_first")
                        xb0_1 = tl.load(b0_ptr + b_off + cols1, eviction_policy="evict_first")
                        x0 = xb0_0.to(tl.float32)
                        x1 = xb0_1.to(tl.float32)
                    else:
                        x0 = tl.load(b0_ptr + b_off + cols0).to(tl.float32)
                        x1 = tl.load(b0_ptr + b_off + cols1).to(tl.float32)
                    f0_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                    f0_dot = _split_fold(x0 * qv0, x1 * qv1, SPLIT_R, BLOCK_H1)
                    f1_sq = z_fold
                    f1_dot = z_fold
                    f2_sq = z_fold
                    f2_dot = z_fold
                    if num_blocks > 1:
                        if CACHE_BLOCKS:
                            xb1_0 = tl.load(b1_ptr + b_off + cols0, eviction_policy="evict_first")
                            xb1_1 = tl.load(b1_ptr + b_off + cols1, eviction_policy="evict_first")
                            x0 = xb1_0.to(tl.float32)
                            x1 = xb1_1.to(tl.float32)
                        else:
                            x0 = tl.load(b1_ptr + b_off + cols0).to(tl.float32)
                            x1 = tl.load(b1_ptr + b_off + cols1).to(tl.float32)
                        f1_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                        f1_dot = _split_fold(x0 * qv0, x1 * qv1, SPLIT_R, BLOCK_H1)
                    if num_blocks > 2:
                        if CACHE_BLOCKS:
                            xb2_0 = tl.load(b2_ptr + b_off + cols0, eviction_policy="evict_first")
                            xb2_1 = tl.load(b2_ptr + b_off + cols1, eviction_policy="evict_first")
                            x0 = xb2_0.to(tl.float32)
                            x1 = xb2_1.to(tl.float32)
                        else:
                            x0 = tl.load(b2_ptr + b_off + cols0).to(tl.float32)
                            x1 = tl.load(b2_ptr + b_off + cols1).to(tl.float32)
                        f2_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                        f2_dot = _split_fold(x0 * qv0, x1 * qv1, SPLIT_R, BLOCK_H1)
                    sq_p, dot_p, sq0, dot0, sq1, dot1, sq2, dot2 = _reduce_folded8(
                        fp_sq, fp_dot, f0_sq, f0_dot, f1_sq, f1_dot, f2_sq, f2_dot
                    )
                else:
                    sq_p, dot_p = tl.split(tl.sum(tl.join(fp_sq, fp_dot), axis=0))
                if MAX_BLOCKS > 3:
                    if num_blocks > 3:
                        if CACHE_BLOCKS:
                            xb3_0 = tl.load(b3_ptr + b_off + cols0, eviction_policy="evict_first")
                            xb3_1 = tl.load(b3_ptr + b_off + cols1, eviction_policy="evict_first")
                            x0 = xb3_0.to(tl.float32)
                            x1 = xb3_1.to(tl.float32)
                        else:
                            x0 = tl.load(b3_ptr + b_off + cols0).to(tl.float32)
                            x1 = tl.load(b3_ptr + b_off + cols1).to(tl.float32)
                        f3_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                        f3_dot = _split_fold(x0 * qv0, x1 * qv1, SPLIT_R, BLOCK_H1)
                        f4_sq = z_fold
                        f4_dot = z_fold
                        f5_sq = z_fold
                        f5_dot = z_fold
                        f6_sq = z_fold
                        f6_dot = z_fold
                        if num_blocks > 4:
                            if CACHE_BLOCKS:
                                xb4_0 = tl.load(b4_ptr + b_off + cols0, eviction_policy="evict_first")
                                xb4_1 = tl.load(b4_ptr + b_off + cols1, eviction_policy="evict_first")
                                x0 = xb4_0.to(tl.float32)
                                x1 = xb4_1.to(tl.float32)
                            else:
                                x0 = tl.load(b4_ptr + b_off + cols0).to(tl.float32)
                                x1 = tl.load(b4_ptr + b_off + cols1).to(tl.float32)
                            f4_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                            f4_dot = _split_fold(x0 * qv0, x1 * qv1, SPLIT_R, BLOCK_H1)
                        if num_blocks > 5:
                            if CACHE_BLOCKS:
                                xb5_0 = tl.load(b5_ptr + b_off + cols0, eviction_policy="evict_first")
                                xb5_1 = tl.load(b5_ptr + b_off + cols1, eviction_policy="evict_first")
                                x0 = xb5_0.to(tl.float32)
                                x1 = xb5_1.to(tl.float32)
                            else:
                                x0 = tl.load(b5_ptr + b_off + cols0).to(tl.float32)
                                x1 = tl.load(b5_ptr + b_off + cols1).to(tl.float32)
                            f5_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                            f5_dot = _split_fold(x0 * qv0, x1 * qv1, SPLIT_R, BLOCK_H1)
                        if num_blocks > 6:
                            if CACHE_BLOCKS:
                                xb6_0 = tl.load(b6_ptr + b_off + cols0, eviction_policy="evict_first")
                                xb6_1 = tl.load(b6_ptr + b_off + cols1, eviction_policy="evict_first")
                                x0 = xb6_0.to(tl.float32)
                                x1 = xb6_1.to(tl.float32)
                            else:
                                x0 = tl.load(b6_ptr + b_off + cols0).to(tl.float32)
                                x1 = tl.load(b6_ptr + b_off + cols1).to(tl.float32)
                            f6_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                            f6_dot = _split_fold(x0 * qv0, x1 * qv1, SPLIT_R, BLOCK_H1)
                        sq3, dot3, sq4, dot4, sq5, dot5, sq6, dot6 = _reduce_folded8(
                            f3_sq, f3_dot, f4_sq, f4_dot, f5_sq, f5_dot, f6_sq, f6_dot
                        )
                    if num_blocks > 7:
                        if CACHE_BLOCKS:
                            xb7_0 = tl.load(b7_ptr + b_off + cols0, eviction_policy="evict_first")
                            xb7_1 = tl.load(b7_ptr + b_off + cols1, eviction_policy="evict_first")
                            x0 = xb7_0.to(tl.float32)
                            x1 = xb7_1.to(tl.float32)
                        else:
                            x0 = tl.load(b7_ptr + b_off + cols0).to(tl.float32)
                            x1 = tl.load(b7_ptr + b_off + cols1).to(tl.float32)
                        sq7, dot7 = _split_sum2(x0 * x0, x1 * x1, x0 * qv0, x1 * qv1, SPLIT_R, BLOCK_H1)
        elif SINGLE_TILE:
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
        z_s = tl.full([], 0.0, tl.float32)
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

        if SPLIT_TILE:
            acc0 = cp * xp0_raw.to(tl.float32)
            acc1 = cp * xp1_raw.to(tl.float32)
            if CACHE_BLOCKS:
                if num_blocks > 0:
                    acc0 += c0 * xb0_0.to(tl.float32)
                    acc1 += c0 * xb0_1.to(tl.float32)
                if MAX_BLOCKS > 1:
                    if num_blocks > 1:
                        acc0 += c1 * xb1_0.to(tl.float32)
                        acc1 += c1 * xb1_1.to(tl.float32)
                    if num_blocks > 2:
                        acc0 += c2 * xb2_0.to(tl.float32)
                        acc1 += c2 * xb2_1.to(tl.float32)
                if MAX_BLOCKS > 3:
                    if num_blocks > 3:
                        acc0 += c3 * xb3_0.to(tl.float32)
                        acc1 += c3 * xb3_1.to(tl.float32)
                    if num_blocks > 4:
                        acc0 += c4 * xb4_0.to(tl.float32)
                        acc1 += c4 * xb4_1.to(tl.float32)
                    if num_blocks > 5:
                        acc0 += c5 * xb5_0.to(tl.float32)
                        acc1 += c5 * xb5_1.to(tl.float32)
                    if num_blocks > 6:
                        acc0 += c6 * xb6_0.to(tl.float32)
                        acc1 += c6 * xb6_1.to(tl.float32)
                    if num_blocks > 7:
                        acc0 += c7 * xb7_0.to(tl.float32)
                        acc1 += c7 * xb7_1.to(tl.float32)
            else:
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
                out_rstd = tl.rsqrt(_split_sum1(acc0 * acc0, acc1 * acc1, SPLIT_R, BLOCK_H1) * inv_h + norm_eps)
                if SAVE_STATS:
                    tl.store(out_rstd_ptr + row, out_rstd)
                nw0 = tl.load(norm_w_ptr + cols0).to(tl.float32)
                nw1 = tl.load(norm_w_ptr + cols1).to(tl.float32)
                tl.store(out_ptr + p_off + cols0, (acc0 * out_rstd * nw0).to(out_ptr.dtype.element_ty))
                tl.store(out_ptr + p_off + cols1, (acc1 * out_rstd * nw1).to(out_ptr.dtype.element_ty))
            else:
                tl.store(out_ptr + p_off + cols0, acc0)
                tl.store(out_ptr + p_off + cols1, acc1)
        elif SINGLE_TILE:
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
    elif NUM_Q == 3 and SPLIT_TILE:
        SPLIT_R: tl.constexpr = BLOCK_H // BLOCK_H1
        cols0 = tl.arange(0, BLOCK_H)
        cols1 = BLOCK_H + tl.arange(0, BLOCK_H1)
        q0_0 = tl.load(queries_ptr + cols0).to(tl.float32)
        q0_1 = tl.load(queries_ptr + cols1).to(tl.float32)
        q1_0 = tl.load(queries_ptr + hidden + cols0).to(tl.float32)
        q1_1 = tl.load(queries_ptr + hidden + cols1).to(tl.float32)
        q2_0 = tl.load(queries_ptr + 2 * hidden + cols0).to(tl.float32)
        q2_1 = tl.load(queries_ptr + 2 * hidden + cols1).to(tl.float32)

        # Fold pairs of states via _reduce_folded8 (10 -> 6 reductions); reload xp from L2 in Pass 2 to free 36 regs.
        z_s = tl.full([], 0.0, tl.float32)
        d0_0 = z_s
        d0_1 = z_s
        d0_2 = z_s
        d1_0 = z_s
        d1_1 = z_s
        d1_2 = z_s
        d2_0 = z_s
        d2_1 = z_s
        d2_2 = z_s
        d3_0 = z_s
        d3_1 = z_s
        d3_2 = z_s
        d4_0 = z_s
        d4_1 = z_s
        d4_2 = z_s
        d5_0 = z_s
        d5_1 = z_s
        d5_2 = z_s
        d6_0 = z_s
        d6_1 = z_s
        d6_2 = z_s
        d7_0 = z_s
        d7_1 = z_s
        d7_2 = z_s

        CACHE_3Q: tl.constexpr = CACHE_BLOCKS
        if CACHE_3Q:
            b_ty: tl.constexpr = b0_ptr.dtype.element_ty
            xb0_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
            xb0_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
            xb1_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
            xb1_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
            if MAX_BLOCKS > 2:
                xb2_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                xb2_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                xb3_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                xb3_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
            if MAX_BLOCKS > 4:
                xb4_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                xb4_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                xb5_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                xb5_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                xb6_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                xb6_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                xb7_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                xb7_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
            xp0_raw = tl.load(partial_ptr + p_off + cols0, eviction_policy="evict_first")
            xp1_raw = tl.load(partial_ptr + p_off + cols1, eviction_policy="evict_first")
            x0 = xp0_raw.to(tl.float32)
            x1 = xp1_raw.to(tl.float32)
        else:
            x0 = tl.load(partial_ptr + p_off + cols0).to(tl.float32)
            x1 = tl.load(partial_ptr + p_off + cols1).to(tl.float32)
        fa_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
        fa_d0 = _split_fold(x0 * q0_0, x1 * q0_1, SPLIT_R, BLOCK_H1)
        fa_d1 = _split_fold(x0 * q1_0, x1 * q1_1, SPLIT_R, BLOCK_H1)
        fa_d2 = _split_fold(x0 * q2_0, x1 * q2_1, SPLIT_R, BLOCK_H1)
        if num_blocks > 0:
            if CACHE_3Q:
                xb0_0 = tl.load(b0_ptr + b_off + cols0, eviction_policy="evict_first")
                xb0_1 = tl.load(b0_ptr + b_off + cols1, eviction_policy="evict_first")
                x0 = xb0_0.to(tl.float32)
                x1 = xb0_1.to(tl.float32)
            else:
                x0 = tl.load(b0_ptr + b_off + cols0).to(tl.float32)
                x1 = tl.load(b0_ptr + b_off + cols1).to(tl.float32)
            fb_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
            fb_d0 = _split_fold(x0 * q0_0, x1 * q0_1, SPLIT_R, BLOCK_H1)
            fb_d1 = _split_fold(x0 * q1_0, x1 * q1_1, SPLIT_R, BLOCK_H1)
            fb_d2 = _split_fold(x0 * q2_0, x1 * q2_1, SPLIT_R, BLOCK_H1)
            sq_p, dp0, dp1, dp2, sq0, d0_0, d0_1, d0_2 = _reduce_folded8(
                fa_sq, fa_d0, fa_d1, fa_d2, fb_sq, fb_d0, fb_d1, fb_d2
            )
        else:
            sq_p, dp0, dp1, dp2 = _reduce_folded4(fa_sq, fa_d0, fa_d1, fa_d2)
        if num_blocks > 1:
            if CACHE_3Q:
                xb1_0 = tl.load(b1_ptr + b_off + cols0, eviction_policy="evict_first")
                xb1_1 = tl.load(b1_ptr + b_off + cols1, eviction_policy="evict_first")
                x0 = xb1_0.to(tl.float32)
                x1 = xb1_1.to(tl.float32)
            else:
                x0 = tl.load(b1_ptr + b_off + cols0).to(tl.float32)
                x1 = tl.load(b1_ptr + b_off + cols1).to(tl.float32)
            fa_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
            fa_d0 = _split_fold(x0 * q0_0, x1 * q0_1, SPLIT_R, BLOCK_H1)
            fa_d1 = _split_fold(x0 * q1_0, x1 * q1_1, SPLIT_R, BLOCK_H1)
            fa_d2 = _split_fold(x0 * q2_0, x1 * q2_1, SPLIT_R, BLOCK_H1)
            if MAX_BLOCKS > 2:
                if num_blocks > 2:
                    if CACHE_3Q:
                        xb2_0 = tl.load(b2_ptr + b_off + cols0, eviction_policy="evict_first")
                        xb2_1 = tl.load(b2_ptr + b_off + cols1, eviction_policy="evict_first")
                        x0 = xb2_0.to(tl.float32)
                        x1 = xb2_1.to(tl.float32)
                    else:
                        x0 = tl.load(b2_ptr + b_off + cols0).to(tl.float32)
                        x1 = tl.load(b2_ptr + b_off + cols1).to(tl.float32)
                    fb_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                    fb_d0 = _split_fold(x0 * q0_0, x1 * q0_1, SPLIT_R, BLOCK_H1)
                    fb_d1 = _split_fold(x0 * q1_0, x1 * q1_1, SPLIT_R, BLOCK_H1)
                    fb_d2 = _split_fold(x0 * q2_0, x1 * q2_1, SPLIT_R, BLOCK_H1)
                    sq1, d1_0, d1_1, d1_2, sq2, d2_0, d2_1, d2_2 = _reduce_folded8(
                        fa_sq, fa_d0, fa_d1, fa_d2, fb_sq, fb_d0, fb_d1, fb_d2
                    )
                else:
                    sq1, d1_0, d1_1, d1_2 = _reduce_folded4(fa_sq, fa_d0, fa_d1, fa_d2)
            else:
                sq1, d1_0, d1_1, d1_2 = _reduce_folded4(fa_sq, fa_d0, fa_d1, fa_d2)
        if MAX_BLOCKS > 2:  # noqa: SIM102
            if num_blocks > 3:
                if CACHE_3Q:
                    xb3_0 = tl.load(b3_ptr + b_off + cols0, eviction_policy="evict_first")
                    xb3_1 = tl.load(b3_ptr + b_off + cols1, eviction_policy="evict_first")
                    x0 = xb3_0.to(tl.float32)
                    x1 = xb3_1.to(tl.float32)
                else:
                    x0 = tl.load(b3_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b3_ptr + b_off + cols1).to(tl.float32)
                fa_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                fa_d0 = _split_fold(x0 * q0_0, x1 * q0_1, SPLIT_R, BLOCK_H1)
                fa_d1 = _split_fold(x0 * q1_0, x1 * q1_1, SPLIT_R, BLOCK_H1)
                fa_d2 = _split_fold(x0 * q2_0, x1 * q2_1, SPLIT_R, BLOCK_H1)
                if MAX_BLOCKS > 4:
                    if num_blocks > 4:
                        if CACHE_3Q:
                            xb4_0 = tl.load(b4_ptr + b_off + cols0, eviction_policy="evict_first")
                            xb4_1 = tl.load(b4_ptr + b_off + cols1, eviction_policy="evict_first")
                            x0 = xb4_0.to(tl.float32)
                            x1 = xb4_1.to(tl.float32)
                        else:
                            x0 = tl.load(b4_ptr + b_off + cols0).to(tl.float32)
                            x1 = tl.load(b4_ptr + b_off + cols1).to(tl.float32)
                        fb_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                        fb_d0 = _split_fold(x0 * q0_0, x1 * q0_1, SPLIT_R, BLOCK_H1)
                        fb_d1 = _split_fold(x0 * q1_0, x1 * q1_1, SPLIT_R, BLOCK_H1)
                        fb_d2 = _split_fold(x0 * q2_0, x1 * q2_1, SPLIT_R, BLOCK_H1)
                        sq3, d3_0, d3_1, d3_2, sq4, d4_0, d4_1, d4_2 = _reduce_folded8(
                            fa_sq, fa_d0, fa_d1, fa_d2, fb_sq, fb_d0, fb_d1, fb_d2
                        )
                    else:
                        sq3, d3_0, d3_1, d3_2 = _reduce_folded4(fa_sq, fa_d0, fa_d1, fa_d2)
                else:
                    sq3, d3_0, d3_1, d3_2 = _reduce_folded4(fa_sq, fa_d0, fa_d1, fa_d2)
        if MAX_BLOCKS > 4:
            if num_blocks > 5:
                if CACHE_3Q:
                    xb5_0 = tl.load(b5_ptr + b_off + cols0, eviction_policy="evict_first")
                    xb5_1 = tl.load(b5_ptr + b_off + cols1, eviction_policy="evict_first")
                    x0 = xb5_0.to(tl.float32)
                    x1 = xb5_1.to(tl.float32)
                else:
                    x0 = tl.load(b5_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b5_ptr + b_off + cols1).to(tl.float32)
                fa_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                fa_d0 = _split_fold(x0 * q0_0, x1 * q0_1, SPLIT_R, BLOCK_H1)
                fa_d1 = _split_fold(x0 * q1_0, x1 * q1_1, SPLIT_R, BLOCK_H1)
                fa_d2 = _split_fold(x0 * q2_0, x1 * q2_1, SPLIT_R, BLOCK_H1)
                if num_blocks > 6:
                    if CACHE_3Q:
                        xb6_0 = tl.load(b6_ptr + b_off + cols0, eviction_policy="evict_first")
                        xb6_1 = tl.load(b6_ptr + b_off + cols1, eviction_policy="evict_first")
                        x0 = xb6_0.to(tl.float32)
                        x1 = xb6_1.to(tl.float32)
                    else:
                        x0 = tl.load(b6_ptr + b_off + cols0).to(tl.float32)
                        x1 = tl.load(b6_ptr + b_off + cols1).to(tl.float32)
                    fb_sq = _split_fold(x0 * x0, x1 * x1, SPLIT_R, BLOCK_H1)
                    fb_d0 = _split_fold(x0 * q0_0, x1 * q0_1, SPLIT_R, BLOCK_H1)
                    fb_d1 = _split_fold(x0 * q1_0, x1 * q1_1, SPLIT_R, BLOCK_H1)
                    fb_d2 = _split_fold(x0 * q2_0, x1 * q2_1, SPLIT_R, BLOCK_H1)
                    sq5, d5_0, d5_1, d5_2, sq6, d6_0, d6_1, d6_2 = _reduce_folded8(
                        fa_sq, fa_d0, fa_d1, fa_d2, fb_sq, fb_d0, fb_d1, fb_d2
                    )
                else:
                    sq5, d5_0, d5_1, d5_2 = _reduce_folded4(fa_sq, fa_d0, fa_d1, fa_d2)
            if num_blocks > 7:
                if CACHE_3Q:
                    xb7_0 = tl.load(b7_ptr + b_off + cols0, eviction_policy="evict_first")
                    xb7_1 = tl.load(b7_ptr + b_off + cols1, eviction_policy="evict_first")
                    x0 = xb7_0.to(tl.float32)
                    x1 = xb7_1.to(tl.float32)
                else:
                    x0 = tl.load(b7_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b7_ptr + b_off + cols1).to(tl.float32)
                sq7, d7_0, d7_1, d7_2 = _split_sum4(
                    x0 * x0,
                    x1 * x1,
                    x0 * q0_0,
                    x1 * q0_1,
                    x0 * q1_0,
                    x1 * q1_1,
                    x0 * q2_0,
                    x1 * q2_1,
                    SPLIT_R,
                    BLOCK_H1,
                )

        inv_h = 1.0 / hidden
        rstd_p = tl.rsqrt(sq_p * inv_h + eps)
        sp = rstd_p * scale
        lp0, lp1, lp2 = dp0 * sp, dp1 * sp, dp2 * sp
        rstd0 = z_s
        rstd1 = z_s
        rstd2 = z_s
        rstd3 = z_s
        rstd4 = z_s
        rstd5 = z_s
        rstd6 = z_s
        rstd7 = z_s
        l0_0 = z_s
        l0_1 = z_s
        l0_2 = z_s
        l1_0 = z_s
        l1_1 = z_s
        l1_2 = z_s
        l2_0 = z_s
        l2_1 = z_s
        l2_2 = z_s
        l3_0 = z_s
        l3_1 = z_s
        l3_2 = z_s
        l4_0 = z_s
        l4_1 = z_s
        l4_2 = z_s
        l5_0 = z_s
        l5_1 = z_s
        l5_2 = z_s
        l6_0 = z_s
        l6_1 = z_s
        l6_2 = z_s
        l7_0 = z_s
        l7_1 = z_s
        l7_2 = z_s

        m0, m1, m2 = lp0, lp1, lp2
        if num_blocks > 0:
            rstd0 = tl.rsqrt(sq0 * inv_h + eps)
            s0 = rstd0 * scale
            l0_0, l0_1, l0_2 = d0_0 * s0, d0_1 * s0, d0_2 * s0
            m0, m1, m2 = tl.maximum(m0, l0_0), tl.maximum(m1, l0_1), tl.maximum(m2, l0_2)
        if num_blocks > 1:
            rstd1 = tl.rsqrt(sq1 * inv_h + eps)
            s1 = rstd1 * scale
            l1_0, l1_1, l1_2 = d1_0 * s1, d1_1 * s1, d1_2 * s1
            m0, m1, m2 = tl.maximum(m0, l1_0), tl.maximum(m1, l1_1), tl.maximum(m2, l1_2)
        if MAX_BLOCKS > 2:
            if num_blocks > 2:
                rstd2 = tl.rsqrt(sq2 * inv_h + eps)
                s2 = rstd2 * scale
                l2_0, l2_1, l2_2 = d2_0 * s2, d2_1 * s2, d2_2 * s2
                m0, m1, m2 = tl.maximum(m0, l2_0), tl.maximum(m1, l2_1), tl.maximum(m2, l2_2)
            if num_blocks > 3:
                rstd3 = tl.rsqrt(sq3 * inv_h + eps)
                s3 = rstd3 * scale
                l3_0, l3_1, l3_2 = d3_0 * s3, d3_1 * s3, d3_2 * s3
                m0, m1, m2 = tl.maximum(m0, l3_0), tl.maximum(m1, l3_1), tl.maximum(m2, l3_2)
        if MAX_BLOCKS > 4:
            if num_blocks > 4:
                rstd4 = tl.rsqrt(sq4 * inv_h + eps)
                s4 = rstd4 * scale
                l4_0, l4_1, l4_2 = d4_0 * s4, d4_1 * s4, d4_2 * s4
                m0, m1, m2 = tl.maximum(m0, l4_0), tl.maximum(m1, l4_1), tl.maximum(m2, l4_2)
            if num_blocks > 5:
                rstd5 = tl.rsqrt(sq5 * inv_h + eps)
                s5 = rstd5 * scale
                l5_0, l5_1, l5_2 = d5_0 * s5, d5_1 * s5, d5_2 * s5
                m0, m1, m2 = tl.maximum(m0, l5_0), tl.maximum(m1, l5_1), tl.maximum(m2, l5_2)
            if num_blocks > 6:
                rstd6 = tl.rsqrt(sq6 * inv_h + eps)
                s6 = rstd6 * scale
                l6_0, l6_1, l6_2 = d6_0 * s6, d6_1 * s6, d6_2 * s6
                m0, m1, m2 = tl.maximum(m0, l6_0), tl.maximum(m1, l6_1), tl.maximum(m2, l6_2)
            if num_blocks > 7:
                rstd7 = tl.rsqrt(sq7 * inv_h + eps)
                s7 = rstd7 * scale
                l7_0, l7_1, l7_2 = d7_0 * s7, d7_1 * s7, d7_2 * s7
                m0, m1, m2 = tl.maximum(m0, l7_0), tl.maximum(m1, l7_1), tl.maximum(m2, l7_2)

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
        inv0 = 1.0 / s_e0
        inv1 = 1.0 / s_e1
        inv2 = 1.0 / s_e2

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

        if CACHE_3Q:
            xp0 = xp0_raw.to(tl.float32)
            xp1 = xp1_raw.to(tl.float32)
        else:
            xp0 = tl.load(partial_ptr + p_off + cols0, eviction_policy="evict_first").to(tl.float32)
            xp1 = tl.load(partial_ptr + p_off + cols1, eviction_policy="evict_first").to(tl.float32)
        y0_0 = (wp0 * rstd_p) * xp0
        y0_1 = (wp0 * rstd_p) * xp1
        y1_0 = (wp1 * rstd_p) * xp0
        y1_1 = (wp1 * rstd_p) * xp1
        y2_0 = (wp2 * rstd_p) * xp0
        y2_1 = (wp2 * rstd_p) * xp1
        if num_blocks > 0:
            x0 = (
                xb0_0.to(tl.float32)
                if CACHE_3Q
                else tl.load(b0_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
            )
            x1 = (
                xb0_1.to(tl.float32)
                if CACHE_3Q
                else tl.load(b0_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
            )
            y0_0 += (w0_0 * rstd0) * x0
            y0_1 += (w0_0 * rstd0) * x1
            y1_0 += (w0_1 * rstd0) * x0
            y1_1 += (w0_1 * rstd0) * x1
            y2_0 += (w0_2 * rstd0) * x0
            y2_1 += (w0_2 * rstd0) * x1
        if num_blocks > 1:
            x0 = (
                xb1_0.to(tl.float32)
                if CACHE_3Q
                else tl.load(b1_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
            )
            x1 = (
                xb1_1.to(tl.float32)
                if CACHE_3Q
                else tl.load(b1_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
            )
            y0_0 += (w1_0 * rstd1) * x0
            y0_1 += (w1_0 * rstd1) * x1
            y1_0 += (w1_1 * rstd1) * x0
            y1_1 += (w1_1 * rstd1) * x1
            y2_0 += (w1_2 * rstd1) * x0
            y2_1 += (w1_2 * rstd1) * x1
        if MAX_BLOCKS > 2:
            if num_blocks > 2:
                x0 = (
                    xb2_0.to(tl.float32)
                    if CACHE_3Q
                    else tl.load(b2_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                )
                x1 = (
                    xb2_1.to(tl.float32)
                    if CACHE_3Q
                    else tl.load(b2_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                )
                y0_0 += (w2_0 * rstd2) * x0
                y0_1 += (w2_0 * rstd2) * x1
                y1_0 += (w2_1 * rstd2) * x0
                y1_1 += (w2_1 * rstd2) * x1
                y2_0 += (w2_2 * rstd2) * x0
                y2_1 += (w2_2 * rstd2) * x1
            if num_blocks > 3:
                x0 = (
                    xb3_0.to(tl.float32)
                    if CACHE_3Q
                    else tl.load(b3_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                )
                x1 = (
                    xb3_1.to(tl.float32)
                    if CACHE_3Q
                    else tl.load(b3_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                )
                y0_0 += (w3_0 * rstd3) * x0
                y0_1 += (w3_0 * rstd3) * x1
                y1_0 += (w3_1 * rstd3) * x0
                y1_1 += (w3_1 * rstd3) * x1
                y2_0 += (w3_2 * rstd3) * x0
                y2_1 += (w3_2 * rstd3) * x1
        if MAX_BLOCKS > 4:
            if num_blocks > 4:
                x0 = (
                    xb4_0.to(tl.float32)
                    if CACHE_3Q
                    else tl.load(b4_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                )
                x1 = (
                    xb4_1.to(tl.float32)
                    if CACHE_3Q
                    else tl.load(b4_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                )
                y0_0 += (w4_0 * rstd4) * x0
                y0_1 += (w4_0 * rstd4) * x1
                y1_0 += (w4_1 * rstd4) * x0
                y1_1 += (w4_1 * rstd4) * x1
                y2_0 += (w4_2 * rstd4) * x0
                y2_1 += (w4_2 * rstd4) * x1
            if num_blocks > 5:
                x0 = (
                    xb5_0.to(tl.float32)
                    if CACHE_3Q
                    else tl.load(b5_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                )
                x1 = (
                    xb5_1.to(tl.float32)
                    if CACHE_3Q
                    else tl.load(b5_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                )
                y0_0 += (w5_0 * rstd5) * x0
                y0_1 += (w5_0 * rstd5) * x1
                y1_0 += (w5_1 * rstd5) * x0
                y1_1 += (w5_1 * rstd5) * x1
                y2_0 += (w5_2 * rstd5) * x0
                y2_1 += (w5_2 * rstd5) * x1
            if num_blocks > 6:
                x0 = (
                    xb6_0.to(tl.float32)
                    if CACHE_3Q
                    else tl.load(b6_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                )
                x1 = (
                    xb6_1.to(tl.float32)
                    if CACHE_3Q
                    else tl.load(b6_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                )
                y0_0 += (w6_0 * rstd6) * x0
                y0_1 += (w6_0 * rstd6) * x1
                y1_0 += (w6_1 * rstd6) * x0
                y1_1 += (w6_1 * rstd6) * x1
                y2_0 += (w6_2 * rstd6) * x0
                y2_1 += (w6_2 * rstd6) * x1
            if num_blocks > 7:
                x0 = (
                    xb7_0.to(tl.float32)
                    if CACHE_3Q
                    else tl.load(b7_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                )
                x1 = (
                    xb7_1.to(tl.float32)
                    if CACHE_3Q
                    else tl.load(b7_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                )
                y0_0 += (w7_0 * rstd7) * x0
                y0_1 += (w7_0 * rstd7) * x1
                y1_0 += (w7_1 * rstd7) * x0
                y1_1 += (w7_1 * rstd7) * x1
                y2_0 += (w7_2 * rstd7) * x0
                y2_1 += (w7_2 * rstd7) * x1

        if FUSE_RMS_NORM:
            sq_y0, sq_y1, sq_y2 = _split_sum3(
                y0_0 * y0_0, y0_1 * y0_1, y1_0 * y1_0, y1_1 * y1_1, y2_0 * y2_0, y2_1 * y2_1, SPLIT_R, BLOCK_H1
            )
            or0 = tl.rsqrt(sq_y0 * inv_h + norm_eps)
            or1 = tl.rsqrt(sq_y1 * inv_h + norm_eps)
            or2 = tl.rsqrt(sq_y2 * inv_h + norm_eps)
            if SAVE_STATS:
                tl.store(out_rstd_ptr + row * 3 + 0, or0)
                tl.store(out_rstd_ptr + row * 3 + 1, or1)
                tl.store(out_rstd_ptr + row * 3 + 2, or2)
            nw0 = tl.load(norm_w_ptr + cols0).to(tl.float32)
            nw1 = tl.load(norm_w_ptr + cols1).to(tl.float32)
            tl.store(out_ptr + p_off + cols0, (y0_0 * or0 * nw0).to(out_ptr.dtype.element_ty))
            tl.store(out_ptr + p_off + cols1, (y0_1 * or0 * nw1).to(out_ptr.dtype.element_ty))

            nw0 = tl.load(norm_w_ptr + hidden + cols0).to(tl.float32)
            nw1 = tl.load(norm_w_ptr + hidden + cols1).to(tl.float32)
            o1 = (row + num_rows) * hidden
            tl.store(out_ptr + o1 + cols0, (y1_0 * or1 * nw0).to(out_ptr.dtype.element_ty))
            tl.store(out_ptr + o1 + cols1, (y1_1 * or1 * nw1).to(out_ptr.dtype.element_ty))

            nw0 = tl.load(norm_w_ptr + 2 * hidden + cols0).to(tl.float32)
            nw1 = tl.load(norm_w_ptr + 2 * hidden + cols1).to(tl.float32)
            o2 = (row + num_rows + num_rows) * hidden
            tl.store(out_ptr + o2 + cols0, (y2_0 * or2 * nw0).to(out_ptr.dtype.element_ty))
            tl.store(out_ptr + o2 + cols1, (y2_1 * or2 * nw1).to(out_ptr.dtype.element_ty))
        else:
            r3 = row * 3 * hidden
            tl.store(out_ptr + r3 + cols0, y0_0)
            tl.store(out_ptr + r3 + cols1, y0_1)
            tl.store(out_ptr + r3 + hidden + cols0, y1_0)
            tl.store(out_ptr + r3 + hidden + cols1, y1_1)
            tl.store(out_ptr + r3 + 2 * hidden + cols0, y2_0)
            tl.store(out_ptr + r3 + 2 * hidden + cols1, y2_1)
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
    SPLIT_TILE: tl.constexpr = False,
    BLOCK_H1: tl.constexpr = 1,
    MAX_BLOCKS: tl.constexpr = 8,
    CACHE_BLOCKS: tl.constexpr = False,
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

        dwp = z_s
        dw0 = z_s
        dw1 = z_s
        dw2 = z_s
        dw3 = z_s
        dw4 = z_s
        dw5 = z_s
        dw6 = z_s
        dw7 = z_s

        if SPLIT_TILE:
            SPLIT_R: tl.constexpr = BLOCK_H // BLOCK_H1
            CACHE_B: tl.constexpr = CACHE_BLOCKS and FUSE_RMS_NORM
            cols0 = tl.arange(0, BLOCK_H)
            cols1 = BLOCK_H + tl.arange(0, BLOCK_H1)
            xp0_raw = tl.load(partial_ptr + p_off + cols0, eviction_policy="evict_first")
            xp1_raw = tl.load(partial_ptr + p_off + cols1, eviction_policy="evict_first")
            if FUSE_RMS_NORM:
                out_rstd = tl.load(out_rstd_ptr + row)
                cp = wp * rstd_p
                c0 = w0 * rstd0
                y0 = cp * xp0_raw.to(tl.float32)
                y1 = cp * xp1_raw.to(tl.float32)
                if CACHE_B:
                    b_ty: tl.constexpr = b0_ptr.dtype.element_ty
                    xb0_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb0_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                    if MAX_BLOCKS > 1:
                        xb1_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                        xb1_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                        xb2_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                        xb2_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                    if MAX_BLOCKS > 3:
                        xb3_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                        xb3_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                        xb4_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                        xb4_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                        xb5_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                        xb5_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                        xb6_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                        xb6_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                        xb7_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                        xb7_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                if num_blocks > 0:
                    if CACHE_B:
                        xb0_0 = tl.load(b0_ptr + b_off + cols0, eviction_policy="evict_first")
                        xb0_1 = tl.load(b0_ptr + b_off + cols1, eviction_policy="evict_first")
                        y0 += c0 * xb0_0.to(tl.float32)
                        y1 += c0 * xb0_1.to(tl.float32)
                    else:
                        y0 += c0 * tl.load(b0_ptr + b_off + cols0).to(tl.float32)
                        y1 += c0 * tl.load(b0_ptr + b_off + cols1).to(tl.float32)
                if MAX_BLOCKS > 1:
                    if num_blocks > 1:
                        if CACHE_B:
                            xb1_0 = tl.load(b1_ptr + b_off + cols0, eviction_policy="evict_first")
                            xb1_1 = tl.load(b1_ptr + b_off + cols1, eviction_policy="evict_first")
                            y0 += (w1 * rstd1) * xb1_0.to(tl.float32)
                            y1 += (w1 * rstd1) * xb1_1.to(tl.float32)
                        else:
                            y0 += (w1 * rstd1) * tl.load(b1_ptr + b_off + cols0).to(tl.float32)
                            y1 += (w1 * rstd1) * tl.load(b1_ptr + b_off + cols1).to(tl.float32)
                    if num_blocks > 2:
                        if CACHE_B:
                            xb2_0 = tl.load(b2_ptr + b_off + cols0, eviction_policy="evict_first")
                            xb2_1 = tl.load(b2_ptr + b_off + cols1, eviction_policy="evict_first")
                            y0 += (w2 * rstd2) * xb2_0.to(tl.float32)
                            y1 += (w2 * rstd2) * xb2_1.to(tl.float32)
                        else:
                            y0 += (w2 * rstd2) * tl.load(b2_ptr + b_off + cols0).to(tl.float32)
                            y1 += (w2 * rstd2) * tl.load(b2_ptr + b_off + cols1).to(tl.float32)
                if MAX_BLOCKS > 3:
                    if num_blocks > 3:
                        if CACHE_B:
                            xb3_0 = tl.load(b3_ptr + b_off + cols0, eviction_policy="evict_first")
                            xb3_1 = tl.load(b3_ptr + b_off + cols1, eviction_policy="evict_first")
                            y0 += (w3 * rstd3) * xb3_0.to(tl.float32)
                            y1 += (w3 * rstd3) * xb3_1.to(tl.float32)
                        else:
                            y0 += (w3 * rstd3) * tl.load(b3_ptr + b_off + cols0).to(tl.float32)
                            y1 += (w3 * rstd3) * tl.load(b3_ptr + b_off + cols1).to(tl.float32)
                    if num_blocks > 4:
                        if CACHE_B:
                            xb4_0 = tl.load(b4_ptr + b_off + cols0, eviction_policy="evict_first")
                            xb4_1 = tl.load(b4_ptr + b_off + cols1, eviction_policy="evict_first")
                            y0 += (w4 * rstd4) * xb4_0.to(tl.float32)
                            y1 += (w4 * rstd4) * xb4_1.to(tl.float32)
                        else:
                            y0 += (w4 * rstd4) * tl.load(b4_ptr + b_off + cols0).to(tl.float32)
                            y1 += (w4 * rstd4) * tl.load(b4_ptr + b_off + cols1).to(tl.float32)
                    if num_blocks > 5:
                        if CACHE_B:
                            xb5_0 = tl.load(b5_ptr + b_off + cols0, eviction_policy="evict_first")
                            xb5_1 = tl.load(b5_ptr + b_off + cols1, eviction_policy="evict_first")
                            y0 += (w5 * rstd5) * xb5_0.to(tl.float32)
                            y1 += (w5 * rstd5) * xb5_1.to(tl.float32)
                        else:
                            y0 += (w5 * rstd5) * tl.load(b5_ptr + b_off + cols0).to(tl.float32)
                            y1 += (w5 * rstd5) * tl.load(b5_ptr + b_off + cols1).to(tl.float32)
                    if num_blocks > 6:
                        if CACHE_B:
                            xb6_0 = tl.load(b6_ptr + b_off + cols0, eviction_policy="evict_first")
                            xb6_1 = tl.load(b6_ptr + b_off + cols1, eviction_policy="evict_first")
                            y0 += (w6 * rstd6) * xb6_0.to(tl.float32)
                            y1 += (w6 * rstd6) * xb6_1.to(tl.float32)
                        else:
                            y0 += (w6 * rstd6) * tl.load(b6_ptr + b_off + cols0).to(tl.float32)
                            y1 += (w6 * rstd6) * tl.load(b6_ptr + b_off + cols1).to(tl.float32)
                    if num_blocks > 7:
                        if CACHE_B:
                            xb7_0 = tl.load(b7_ptr + b_off + cols0, eviction_policy="evict_first")
                            xb7_1 = tl.load(b7_ptr + b_off + cols1, eviction_policy="evict_first")
                            y0 += (w7 * rstd7) * xb7_0.to(tl.float32)
                            y1 += (w7 * rstd7) * xb7_1.to(tl.float32)
                        else:
                            y0 += (w7 * rstd7) * tl.load(b7_ptr + b_off + cols0).to(tl.float32)
                            y1 += (w7 * rstd7) * tl.load(b7_ptr + b_off + cols1).to(tl.float32)
                dz0 = tl.load(grad_out_ptr + p_off + cols0, eviction_policy="evict_first").to(tl.float32)
                dz1 = tl.load(grad_out_ptr + p_off + cols1, eviction_policy="evict_first").to(tl.float32)
                if SAVE_DNW:
                    slot = row & _DNW_STRIPE_MASK
                    tl.atomic_add(dnw_ptr + slot * hidden + cols0, dz0 * y0 * out_rstd)
                    tl.atomic_add(dnw_ptr + slot * hidden + cols1, dz1 * y1 * out_rstd)
                nw0 = tl.load(norm_w_ptr + cols0).to(tl.float32)
                nw1 = tl.load(norm_w_ptr + cols1).to(tl.float32)
                g0 = dz0 * nw0
                g1 = dz1 * nw1
                gy_dot = _split_sum1(g0 * y0, g1 * y1, SPLIT_R, BLOCK_H1)
                c_norm = gy_dot * inv_h * out_rstd * out_rstd
                dy0 = out_rstd * (g0 - c_norm * y0)
                dy1 = out_rstd * (g1 - c_norm * y1)
            else:
                dy0 = tl.load(grad_out_ptr + p_off + cols0, eviction_policy="evict_first").to(tl.float32)
                dy1 = tl.load(grad_out_ptr + p_off + cols1, eviction_policy="evict_first").to(tl.float32)
            fp = _split_fold(dy0 * xp0_raw.to(tl.float32), dy1 * xp1_raw.to(tl.float32), SPLIT_R, BLOCK_H1)
            if MAX_BLOCKS == 1:
                if num_blocks > 0:
                    f0 = _split_fold(
                        dy0 * (xb0_0.to(tl.float32) if CACHE_B else tl.load(b0_ptr + b_off + cols0).to(tl.float32)),
                        dy1 * (xb0_1.to(tl.float32) if CACHE_B else tl.load(b0_ptr + b_off + cols1).to(tl.float32)),
                        SPLIT_R,
                        BLOCK_H1,
                    )
                    dwp_s, dw0_s = tl.split(tl.sum(tl.join(fp, f0), axis=0))
                    dwp = dwp_s * rstd_p
                    dw0 = dw0_s * rstd0
                else:
                    dwp = tl.sum(fp, axis=0) * rstd_p
            elif num_blocks == 0:
                dwp = tl.sum(fp, axis=0) * rstd_p
            else:
                z_fold = tl.zeros((BLOCK_H1,), dtype=tl.float32)
                f0 = _split_fold(
                    dy0 * (xb0_0.to(tl.float32) if CACHE_B else tl.load(b0_ptr + b_off + cols0).to(tl.float32)),
                    dy1 * (xb0_1.to(tl.float32) if CACHE_B else tl.load(b0_ptr + b_off + cols1).to(tl.float32)),
                    SPLIT_R,
                    BLOCK_H1,
                )
                f1 = z_fold
                f2 = z_fold
                if num_blocks > 1:
                    f1 = _split_fold(
                        dy0 * (xb1_0.to(tl.float32) if CACHE_B else tl.load(b1_ptr + b_off + cols0).to(tl.float32)),
                        dy1 * (xb1_1.to(tl.float32) if CACHE_B else tl.load(b1_ptr + b_off + cols1).to(tl.float32)),
                        SPLIT_R,
                        BLOCK_H1,
                    )
                if num_blocks > 2:
                    f2 = _split_fold(
                        dy0 * (xb2_0.to(tl.float32) if CACHE_B else tl.load(b2_ptr + b_off + cols0).to(tl.float32)),
                        dy1 * (xb2_1.to(tl.float32) if CACHE_B else tl.load(b2_ptr + b_off + cols1).to(tl.float32)),
                        SPLIT_R,
                        BLOCK_H1,
                    )
                if MAX_BLOCKS <= 3:  # noqa: SIM114
                    dwp_s, dw0_s, dw1_s, dw2_s = _reduce_folded4(fp, f0, f1, f2)
                    dwp = dwp_s * rstd_p
                    dw0 = dw0_s * rstd0
                    dw1 = dw1_s * rstd1
                    dw2 = dw2_s * rstd2
                elif num_blocks <= 3:
                    dwp_s, dw0_s, dw1_s, dw2_s = _reduce_folded4(fp, f0, f1, f2)
                    dwp = dwp_s * rstd_p
                    dw0 = dw0_s * rstd0
                    dw1 = dw1_s * rstd1
                    dw2 = dw2_s * rstd2
                else:
                    f3 = _split_fold(
                        dy0 * (xb3_0.to(tl.float32) if CACHE_B else tl.load(b3_ptr + b_off + cols0).to(tl.float32)),
                        dy1 * (xb3_1.to(tl.float32) if CACHE_B else tl.load(b3_ptr + b_off + cols1).to(tl.float32)),
                        SPLIT_R,
                        BLOCK_H1,
                    )
                    f4 = z_fold
                    f5 = z_fold
                    f6 = z_fold
                    if num_blocks > 4:
                        f4 = _split_fold(
                            dy0
                            * (xb4_0.to(tl.float32) if CACHE_B else tl.load(b4_ptr + b_off + cols0).to(tl.float32)),
                            dy1
                            * (xb4_1.to(tl.float32) if CACHE_B else tl.load(b4_ptr + b_off + cols1).to(tl.float32)),
                            SPLIT_R,
                            BLOCK_H1,
                        )
                    if num_blocks > 5:
                        f5 = _split_fold(
                            dy0
                            * (xb5_0.to(tl.float32) if CACHE_B else tl.load(b5_ptr + b_off + cols0).to(tl.float32)),
                            dy1
                            * (xb5_1.to(tl.float32) if CACHE_B else tl.load(b5_ptr + b_off + cols1).to(tl.float32)),
                            SPLIT_R,
                            BLOCK_H1,
                        )
                    if num_blocks > 6:
                        f6 = _split_fold(
                            dy0
                            * (xb6_0.to(tl.float32) if CACHE_B else tl.load(b6_ptr + b_off + cols0).to(tl.float32)),
                            dy1
                            * (xb6_1.to(tl.float32) if CACHE_B else tl.load(b6_ptr + b_off + cols1).to(tl.float32)),
                            SPLIT_R,
                            BLOCK_H1,
                        )
                    dwp_s, dw0_s, dw1_s, dw2_s, dw3_s, dw4_s, dw5_s, dw6_s = _reduce_folded8(
                        fp, f0, f1, f2, f3, f4, f5, f6
                    )
                    dwp = dwp_s * rstd_p
                    dw0 = dw0_s * rstd0
                    dw1 = dw1_s * rstd1
                    dw2 = dw2_s * rstd2
                    dw3 = dw3_s * rstd3
                    dw4 = dw4_s * rstd4
                    dw5 = dw5_s * rstd5
                    dw6 = dw6_s * rstd6
                    if num_blocks > 7:
                        dw7 = (
                            _split_sum1(
                                dy0
                                * (
                                    xb7_0.to(tl.float32) if CACHE_B else tl.load(b7_ptr + b_off + cols0).to(tl.float32)
                                ),
                                dy1
                                * (
                                    xb7_1.to(tl.float32) if CACHE_B else tl.load(b7_ptr + b_off + cols1).to(tl.float32)
                                ),
                                SPLIT_R,
                                BLOCK_H1,
                            )
                            * rstd7
                        )
        elif SINGLE_TILE:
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
            if SPLIT_TILE:
                qv0 = tl.load(queries_ptr + cols0).to(tl.float32)
                qv1 = tl.load(queries_ptr + cols1).to(tl.float32)
                if (write_mask & 256) != 0:
                    if HAS_SKIP_DXP:
                        skip0 = tl.load(skip_dxp_ptr + p_off + cols0, eviction_policy="evict_first")
                        skip1 = tl.load(skip_dxp_ptr + p_off + cols1, eviction_policy="evict_first")
                    lp = tl.load(logits_ptr + s_base + num_blocks)
                    pp = (wp * dwp + dap * lp) * inv_h * rstd_p * rstd_p
                    cwp = rstd_p * wp
                    cdap = (rstd_p * scale) * dap
                    dxp0 = cwp * dy0 + cdap * qv0 - pp * xp0_raw.to(tl.float32)
                    dxp1 = cwp * dy1 + cdap * qv1 - pp * xp1_raw.to(tl.float32)
                    if HAS_SKIP_DXP:
                        dxp0 += skip0.to(tl.float32)
                        dxp1 += skip1.to(tl.float32)
                    tl.store(
                        dx_partial_ptr + p_off + cols0,
                        dxp0.to(dx_partial_ptr.dtype.element_ty),
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        dx_partial_ptr + p_off + cols1,
                        dxp1.to(dx_partial_ptr.dtype.element_ty),
                        eviction_policy="evict_first",
                    )
                if (write_mask & 1) != 0:
                    x0 = (
                        xb0_0.to(tl.float32)
                        if CACHE_B
                        else tl.load(b0_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    )
                    x1 = (
                        xb0_1.to(tl.float32)
                        if CACHE_B
                        else tl.load(b0_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    )
                    if ACCUM_DX_BLOCKS:
                        acc0 = tl.load(dx0_ptr + b_off + cols0, eviction_policy="evict_first")
                        acc1 = tl.load(dx0_ptr + b_off + cols1, eviction_policy="evict_first")
                    l0 = tl.load(logits_ptr + s_base + 0)
                    p0 = (w0 * dw0 + da0 * l0) * inv_h * rstd0 * rstd0
                    cw0 = rstd0 * w0
                    cda0 = (rstd0 * scale) * da0
                    dx0 = cw0 * dy0 + cda0 * qv0 - p0 * x0
                    dx1 = cw0 * dy1 + cda0 * qv1 - p0 * x1
                    if ACCUM_DX_BLOCKS:
                        dx0 += acc0.to(tl.float32)
                        dx1 += acc1.to(tl.float32)
                    tl.store(dx0_ptr + b_off + cols0, dx0.to(dx0_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx0_ptr + b_off + cols1, dx1.to(dx0_ptr.dtype.element_ty), eviction_policy="evict_first")
                if MAX_BLOCKS > 1:
                    if (write_mask & 2) != 0:
                        x0 = (
                            xb1_0.to(tl.float32)
                            if CACHE_B
                            else tl.load(b1_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        )
                        x1 = (
                            xb1_1.to(tl.float32)
                            if CACHE_B
                            else tl.load(b1_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                        )
                        if ACCUM_DX_BLOCKS:
                            acc0 = tl.load(dx1_ptr + b_off + cols0, eviction_policy="evict_first")
                            acc1 = tl.load(dx1_ptr + b_off + cols1, eviction_policy="evict_first")
                        l1 = tl.load(logits_ptr + s_base + 1)
                        p1 = (w1 * dw1 + da1 * l1) * inv_h * rstd1 * rstd1
                        cw1 = rstd1 * w1
                        cda1 = (rstd1 * scale) * da1
                        dx0 = cw1 * dy0 + cda1 * qv0 - p1 * x0
                        dx1 = cw1 * dy1 + cda1 * qv1 - p1 * x1
                        if ACCUM_DX_BLOCKS:
                            dx0 += acc0.to(tl.float32)
                            dx1 += acc1.to(tl.float32)
                        tl.store(
                            dx1_ptr + b_off + cols0, dx0.to(dx1_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                        tl.store(
                            dx1_ptr + b_off + cols1, dx1.to(dx1_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                    if (write_mask & 4) != 0:
                        x0 = (
                            xb2_0.to(tl.float32)
                            if CACHE_B
                            else tl.load(b2_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        )
                        x1 = (
                            xb2_1.to(tl.float32)
                            if CACHE_B
                            else tl.load(b2_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                        )
                        if ACCUM_DX_BLOCKS:
                            acc0 = tl.load(dx2_ptr + b_off + cols0, eviction_policy="evict_first")
                            acc1 = tl.load(dx2_ptr + b_off + cols1, eviction_policy="evict_first")
                        l2 = tl.load(logits_ptr + s_base + 2)
                        p2 = (w2 * dw2 + da2 * l2) * inv_h * rstd2 * rstd2
                        cw2 = rstd2 * w2
                        cda2 = (rstd2 * scale) * da2
                        dx0 = cw2 * dy0 + cda2 * qv0 - p2 * x0
                        dx1 = cw2 * dy1 + cda2 * qv1 - p2 * x1
                        if ACCUM_DX_BLOCKS:
                            dx0 += acc0.to(tl.float32)
                            dx1 += acc1.to(tl.float32)
                        tl.store(
                            dx2_ptr + b_off + cols0, dx0.to(dx2_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                        tl.store(
                            dx2_ptr + b_off + cols1, dx1.to(dx2_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                if MAX_BLOCKS > 3:
                    if (write_mask & 8) != 0:
                        x0 = (
                            xb3_0.to(tl.float32)
                            if CACHE_B
                            else tl.load(b3_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        )
                        x1 = (
                            xb3_1.to(tl.float32)
                            if CACHE_B
                            else tl.load(b3_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                        )
                        if ACCUM_DX_BLOCKS:
                            acc0 = tl.load(dx3_ptr + b_off + cols0, eviction_policy="evict_first")
                            acc1 = tl.load(dx3_ptr + b_off + cols1, eviction_policy="evict_first")
                        l3 = tl.load(logits_ptr + s_base + 3)
                        p3 = (w3 * dw3 + da3 * l3) * inv_h * rstd3 * rstd3
                        cw3 = rstd3 * w3
                        cda3 = (rstd3 * scale) * da3
                        dx0 = cw3 * dy0 + cda3 * qv0 - p3 * x0
                        dx1 = cw3 * dy1 + cda3 * qv1 - p3 * x1
                        if ACCUM_DX_BLOCKS:
                            dx0 += acc0.to(tl.float32)
                            dx1 += acc1.to(tl.float32)
                        tl.store(
                            dx3_ptr + b_off + cols0, dx0.to(dx3_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                        tl.store(
                            dx3_ptr + b_off + cols1, dx1.to(dx3_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                    if (write_mask & 16) != 0:
                        x0 = (
                            xb4_0.to(tl.float32)
                            if CACHE_B
                            else tl.load(b4_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        )
                        x1 = (
                            xb4_1.to(tl.float32)
                            if CACHE_B
                            else tl.load(b4_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                        )
                        if ACCUM_DX_BLOCKS:
                            acc0 = tl.load(dx4_ptr + b_off + cols0, eviction_policy="evict_first")
                            acc1 = tl.load(dx4_ptr + b_off + cols1, eviction_policy="evict_first")
                        l4 = tl.load(logits_ptr + s_base + 4)
                        p4 = (w4 * dw4 + da4 * l4) * inv_h * rstd4 * rstd4
                        cw4 = rstd4 * w4
                        cda4 = (rstd4 * scale) * da4
                        dx0 = cw4 * dy0 + cda4 * qv0 - p4 * x0
                        dx1 = cw4 * dy1 + cda4 * qv1 - p4 * x1
                        if ACCUM_DX_BLOCKS:
                            dx0 += acc0.to(tl.float32)
                            dx1 += acc1.to(tl.float32)
                        tl.store(
                            dx4_ptr + b_off + cols0, dx0.to(dx4_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                        tl.store(
                            dx4_ptr + b_off + cols1, dx1.to(dx4_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                    if (write_mask & 32) != 0:
                        x0 = (
                            xb5_0.to(tl.float32)
                            if CACHE_B
                            else tl.load(b5_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        )
                        x1 = (
                            xb5_1.to(tl.float32)
                            if CACHE_B
                            else tl.load(b5_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                        )
                        if ACCUM_DX_BLOCKS:
                            acc0 = tl.load(dx5_ptr + b_off + cols0, eviction_policy="evict_first")
                            acc1 = tl.load(dx5_ptr + b_off + cols1, eviction_policy="evict_first")
                        l5 = tl.load(logits_ptr + s_base + 5)
                        p5 = (w5 * dw5 + da5 * l5) * inv_h * rstd5 * rstd5
                        cw5 = rstd5 * w5
                        cda5 = (rstd5 * scale) * da5
                        dx0 = cw5 * dy0 + cda5 * qv0 - p5 * x0
                        dx1 = cw5 * dy1 + cda5 * qv1 - p5 * x1
                        if ACCUM_DX_BLOCKS:
                            dx0 += acc0.to(tl.float32)
                            dx1 += acc1.to(tl.float32)
                        tl.store(
                            dx5_ptr + b_off + cols0, dx0.to(dx5_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                        tl.store(
                            dx5_ptr + b_off + cols1, dx1.to(dx5_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                    if (write_mask & 64) != 0:
                        x0 = (
                            xb6_0.to(tl.float32)
                            if CACHE_B
                            else tl.load(b6_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        )
                        x1 = (
                            xb6_1.to(tl.float32)
                            if CACHE_B
                            else tl.load(b6_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                        )
                        if ACCUM_DX_BLOCKS:
                            acc0 = tl.load(dx6_ptr + b_off + cols0, eviction_policy="evict_first")
                            acc1 = tl.load(dx6_ptr + b_off + cols1, eviction_policy="evict_first")
                        l6 = tl.load(logits_ptr + s_base + 6)
                        p6 = (w6 * dw6 + da6 * l6) * inv_h * rstd6 * rstd6
                        cw6 = rstd6 * w6
                        cda6 = (rstd6 * scale) * da6
                        dx0 = cw6 * dy0 + cda6 * qv0 - p6 * x0
                        dx1 = cw6 * dy1 + cda6 * qv1 - p6 * x1
                        if ACCUM_DX_BLOCKS:
                            dx0 += acc0.to(tl.float32)
                            dx1 += acc1.to(tl.float32)
                        tl.store(
                            dx6_ptr + b_off + cols0, dx0.to(dx6_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                        tl.store(
                            dx6_ptr + b_off + cols1, dx1.to(dx6_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                    if (write_mask & 128) != 0:
                        x0 = (
                            xb7_0.to(tl.float32)
                            if CACHE_B
                            else tl.load(b7_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        )
                        x1 = (
                            xb7_1.to(tl.float32)
                            if CACHE_B
                            else tl.load(b7_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                        )
                        if ACCUM_DX_BLOCKS:
                            acc0 = tl.load(dx7_ptr + b_off + cols0, eviction_policy="evict_first")
                            acc1 = tl.load(dx7_ptr + b_off + cols1, eviction_policy="evict_first")
                        l7 = tl.load(logits_ptr + s_base + 7)
                        p7 = (w7 * dw7 + da7 * l7) * inv_h * rstd7 * rstd7
                        cw7 = rstd7 * w7
                        cda7 = (rstd7 * scale) * da7
                        dx0 = cw7 * dy0 + cda7 * qv0 - p7 * x0
                        dx1 = cw7 * dy1 + cda7 * qv1 - p7 * x1
                        if ACCUM_DX_BLOCKS:
                            dx0 += acc0.to(tl.float32)
                            dx1 += acc1.to(tl.float32)
                        tl.store(
                            dx7_ptr + b_off + cols0, dx0.to(dx7_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
                        tl.store(
                            dx7_ptr + b_off + cols1, dx1.to(dx7_ptr.dtype.element_ty), eviction_policy="evict_first"
                        )
            elif SINGLE_TILE:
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
    elif NUM_Q == 3 and SPLIT_TILE:
        SPLIT_R: tl.constexpr = BLOCK_H // BLOCK_H1
        cols0 = tl.arange(0, BLOCK_H)
        cols1 = BLOCK_H + tl.arange(0, BLOCK_H1)
        wp0 = tl.load(weights_ptr + (s_base + num_blocks) * 3 + 0)
        wp1 = tl.load(weights_ptr + (s_base + num_blocks) * 3 + 1)
        wp2 = tl.load(weights_ptr + (s_base + num_blocks) * 3 + 2)
        w0_0 = tl.load(weights_ptr + (s_base + 0) * 3 + 0, mask=num_blocks > 0, other=0.0)
        w0_1 = tl.load(weights_ptr + (s_base + 0) * 3 + 1, mask=num_blocks > 0, other=0.0)
        w0_2 = tl.load(weights_ptr + (s_base + 0) * 3 + 2, mask=num_blocks > 0, other=0.0)
        w1_0 = tl.load(weights_ptr + (s_base + 1) * 3 + 0, mask=num_blocks > 1, other=0.0)
        w1_1 = tl.load(weights_ptr + (s_base + 1) * 3 + 1, mask=num_blocks > 1, other=0.0)
        w1_2 = tl.load(weights_ptr + (s_base + 1) * 3 + 2, mask=num_blocks > 1, other=0.0)
        w2_0 = tl.load(weights_ptr + (s_base + 2) * 3 + 0, mask=num_blocks > 2, other=0.0) if MAX_BLOCKS > 2 else z_s
        w2_1 = tl.load(weights_ptr + (s_base + 2) * 3 + 1, mask=num_blocks > 2, other=0.0) if MAX_BLOCKS > 2 else z_s
        w2_2 = tl.load(weights_ptr + (s_base + 2) * 3 + 2, mask=num_blocks > 2, other=0.0) if MAX_BLOCKS > 2 else z_s
        w3_0 = tl.load(weights_ptr + (s_base + 3) * 3 + 0, mask=num_blocks > 3, other=0.0) if MAX_BLOCKS > 3 else z_s
        w3_1 = tl.load(weights_ptr + (s_base + 3) * 3 + 1, mask=num_blocks > 3, other=0.0) if MAX_BLOCKS > 3 else z_s
        w3_2 = tl.load(weights_ptr + (s_base + 3) * 3 + 2, mask=num_blocks > 3, other=0.0) if MAX_BLOCKS > 3 else z_s
        w4_0 = tl.load(weights_ptr + (s_base + 4) * 3 + 0, mask=num_blocks > 4, other=0.0) if MAX_BLOCKS > 4 else z_s
        w4_1 = tl.load(weights_ptr + (s_base + 4) * 3 + 1, mask=num_blocks > 4, other=0.0) if MAX_BLOCKS > 4 else z_s
        w4_2 = tl.load(weights_ptr + (s_base + 4) * 3 + 2, mask=num_blocks > 4, other=0.0) if MAX_BLOCKS > 4 else z_s
        w5_0 = tl.load(weights_ptr + (s_base + 5) * 3 + 0, mask=num_blocks > 5, other=0.0) if MAX_BLOCKS > 5 else z_s
        w5_1 = tl.load(weights_ptr + (s_base + 5) * 3 + 1, mask=num_blocks > 5, other=0.0) if MAX_BLOCKS > 5 else z_s
        w5_2 = tl.load(weights_ptr + (s_base + 5) * 3 + 2, mask=num_blocks > 5, other=0.0) if MAX_BLOCKS > 5 else z_s
        w6_0 = tl.load(weights_ptr + (s_base + 6) * 3 + 0, mask=num_blocks > 6, other=0.0) if MAX_BLOCKS > 6 else z_s
        w6_1 = tl.load(weights_ptr + (s_base + 6) * 3 + 1, mask=num_blocks > 6, other=0.0) if MAX_BLOCKS > 6 else z_s
        w6_2 = tl.load(weights_ptr + (s_base + 6) * 3 + 2, mask=num_blocks > 6, other=0.0) if MAX_BLOCKS > 6 else z_s
        w7_0 = tl.load(weights_ptr + (s_base + 7) * 3 + 0, mask=num_blocks > 7, other=0.0) if MAX_BLOCKS > 7 else z_s
        w7_1 = tl.load(weights_ptr + (s_base + 7) * 3 + 1, mask=num_blocks > 7, other=0.0) if MAX_BLOCKS > 7 else z_s
        w7_2 = tl.load(weights_ptr + (s_base + 7) * 3 + 2, mask=num_blocks > 7, other=0.0) if MAX_BLOCKS > 7 else z_s

        CACHE_3Q_BWD: tl.constexpr = CACHE_BLOCKS and FUSE_RMS_NORM
        CACHE_3Q_PARTIAL: tl.constexpr = CACHE_3Q_BWD and (partial_ptr.dtype.element_ty == b0_ptr.dtype.element_ty)
        if FUSE_RMS_NORM:
            if CACHE_3Q_BWD:
                b_ty: tl.constexpr = b0_ptr.dtype.element_ty
                xb0_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                xb0_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                xb1_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                xb1_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                if MAX_BLOCKS > 2:
                    xb2_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb2_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                    xb3_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb3_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                if MAX_BLOCKS > 4:
                    xb4_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb4_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                    xb5_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb5_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                    xb6_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb6_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
                    xb7_0 = tl.zeros((BLOCK_H,), dtype=b_ty)
                    xb7_1 = tl.zeros((BLOCK_H1,), dtype=b_ty)
            if CACHE_3Q_PARTIAL:
                xp0_raw = tl.load(partial_ptr + p_off + cols0, eviction_policy="evict_first")
                xp1_raw = tl.load(partial_ptr + p_off + cols1, eviction_policy="evict_first")
                xp0 = xp0_raw.to(tl.float32)
                xp1 = xp1_raw.to(tl.float32)
            else:
                xp0 = tl.load(partial_ptr + p_off + cols0).to(tl.float32)
                xp1 = tl.load(partial_ptr + p_off + cols1).to(tl.float32)
            y0_0 = (wp0 * rstd_p) * xp0
            y0_1 = (wp0 * rstd_p) * xp1
            y1_0 = (wp1 * rstd_p) * xp0
            y1_1 = (wp1 * rstd_p) * xp1
            y2_0 = (wp2 * rstd_p) * xp0
            y2_1 = (wp2 * rstd_p) * xp1
            if num_blocks > 0:
                if CACHE_3Q_BWD:
                    xb0_0 = tl.load(b0_ptr + b_off + cols0, eviction_policy="evict_first")
                    xb0_1 = tl.load(b0_ptr + b_off + cols1, eviction_policy="evict_first")
                    x0 = xb0_0.to(tl.float32)
                    x1 = xb0_1.to(tl.float32)
                else:
                    x0 = tl.load(b0_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b0_ptr + b_off + cols1).to(tl.float32)
                y0_0 += (w0_0 * rstd0) * x0
                y0_1 += (w0_0 * rstd0) * x1
                y1_0 += (w0_1 * rstd0) * x0
                y1_1 += (w0_1 * rstd0) * x1
                y2_0 += (w0_2 * rstd0) * x0
                y2_1 += (w0_2 * rstd0) * x1
            if num_blocks > 1:
                if CACHE_3Q_BWD:
                    xb1_0 = tl.load(b1_ptr + b_off + cols0, eviction_policy="evict_first")
                    xb1_1 = tl.load(b1_ptr + b_off + cols1, eviction_policy="evict_first")
                    x0 = xb1_0.to(tl.float32)
                    x1 = xb1_1.to(tl.float32)
                else:
                    x0 = tl.load(b1_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b1_ptr + b_off + cols1).to(tl.float32)
                y0_0 += (w1_0 * rstd1) * x0
                y0_1 += (w1_0 * rstd1) * x1
                y1_0 += (w1_1 * rstd1) * x0
                y1_1 += (w1_1 * rstd1) * x1
                y2_0 += (w1_2 * rstd1) * x0
                y2_1 += (w1_2 * rstd1) * x1
            if MAX_BLOCKS > 2:
                if num_blocks > 2:
                    if CACHE_3Q_BWD:
                        xb2_0 = tl.load(b2_ptr + b_off + cols0, eviction_policy="evict_first")
                        xb2_1 = tl.load(b2_ptr + b_off + cols1, eviction_policy="evict_first")
                        x0 = xb2_0.to(tl.float32)
                        x1 = xb2_1.to(tl.float32)
                    else:
                        x0 = tl.load(b2_ptr + b_off + cols0).to(tl.float32)
                        x1 = tl.load(b2_ptr + b_off + cols1).to(tl.float32)
                    y0_0 += (w2_0 * rstd2) * x0
                    y0_1 += (w2_0 * rstd2) * x1
                    y1_0 += (w2_1 * rstd2) * x0
                    y1_1 += (w2_1 * rstd2) * x1
                    y2_0 += (w2_2 * rstd2) * x0
                    y2_1 += (w2_2 * rstd2) * x1
                if num_blocks > 3:
                    if CACHE_3Q_BWD:
                        xb3_0 = tl.load(b3_ptr + b_off + cols0, eviction_policy="evict_first")
                        xb3_1 = tl.load(b3_ptr + b_off + cols1, eviction_policy="evict_first")
                        x0 = xb3_0.to(tl.float32)
                        x1 = xb3_1.to(tl.float32)
                    else:
                        x0 = tl.load(b3_ptr + b_off + cols0).to(tl.float32)
                        x1 = tl.load(b3_ptr + b_off + cols1).to(tl.float32)
                    y0_0 += (w3_0 * rstd3) * x0
                    y0_1 += (w3_0 * rstd3) * x1
                    y1_0 += (w3_1 * rstd3) * x0
                    y1_1 += (w3_1 * rstd3) * x1
                    y2_0 += (w3_2 * rstd3) * x0
                    y2_1 += (w3_2 * rstd3) * x1
            if MAX_BLOCKS > 4:
                if num_blocks > 4:
                    if CACHE_3Q_BWD:
                        xb4_0 = tl.load(b4_ptr + b_off + cols0, eviction_policy="evict_first")
                        xb4_1 = tl.load(b4_ptr + b_off + cols1, eviction_policy="evict_first")
                        x0 = xb4_0.to(tl.float32)
                        x1 = xb4_1.to(tl.float32)
                    else:
                        x0 = tl.load(b4_ptr + b_off + cols0).to(tl.float32)
                        x1 = tl.load(b4_ptr + b_off + cols1).to(tl.float32)
                    y0_0 += (w4_0 * rstd4) * x0
                    y0_1 += (w4_0 * rstd4) * x1
                    y1_0 += (w4_1 * rstd4) * x0
                    y1_1 += (w4_1 * rstd4) * x1
                    y2_0 += (w4_2 * rstd4) * x0
                    y2_1 += (w4_2 * rstd4) * x1
                if num_blocks > 5:
                    if CACHE_3Q_BWD:
                        xb5_0 = tl.load(b5_ptr + b_off + cols0, eviction_policy="evict_first")
                        xb5_1 = tl.load(b5_ptr + b_off + cols1, eviction_policy="evict_first")
                        x0 = xb5_0.to(tl.float32)
                        x1 = xb5_1.to(tl.float32)
                    else:
                        x0 = tl.load(b5_ptr + b_off + cols0).to(tl.float32)
                        x1 = tl.load(b5_ptr + b_off + cols1).to(tl.float32)
                    y0_0 += (w5_0 * rstd5) * x0
                    y0_1 += (w5_0 * rstd5) * x1
                    y1_0 += (w5_1 * rstd5) * x0
                    y1_1 += (w5_1 * rstd5) * x1
                    y2_0 += (w5_2 * rstd5) * x0
                    y2_1 += (w5_2 * rstd5) * x1
                if num_blocks > 6:
                    if CACHE_3Q_BWD:
                        xb6_0 = tl.load(b6_ptr + b_off + cols0, eviction_policy="evict_first")
                        xb6_1 = tl.load(b6_ptr + b_off + cols1, eviction_policy="evict_first")
                        x0 = xb6_0.to(tl.float32)
                        x1 = xb6_1.to(tl.float32)
                    else:
                        x0 = tl.load(b6_ptr + b_off + cols0).to(tl.float32)
                        x1 = tl.load(b6_ptr + b_off + cols1).to(tl.float32)
                    y0_0 += (w6_0 * rstd6) * x0
                    y0_1 += (w6_0 * rstd6) * x1
                    y1_0 += (w6_1 * rstd6) * x0
                    y1_1 += (w6_1 * rstd6) * x1
                    y2_0 += (w6_2 * rstd6) * x0
                    y2_1 += (w6_2 * rstd6) * x1
                if num_blocks > 7:
                    if CACHE_3Q_BWD:
                        xb7_0 = tl.load(b7_ptr + b_off + cols0, eviction_policy="evict_first")
                        xb7_1 = tl.load(b7_ptr + b_off + cols1, eviction_policy="evict_first")
                        x0 = xb7_0.to(tl.float32)
                        x1 = xb7_1.to(tl.float32)
                    else:
                        x0 = tl.load(b7_ptr + b_off + cols0).to(tl.float32)
                        x1 = tl.load(b7_ptr + b_off + cols1).to(tl.float32)
                    y0_0 += (w7_0 * rstd7) * x0
                    y0_1 += (w7_0 * rstd7) * x1
                    y1_0 += (w7_1 * rstd7) * x0
                    y1_1 += (w7_1 * rstd7) * x1
                    y2_0 += (w7_2 * rstd7) * x0
                    y2_1 += (w7_2 * rstd7) * x1

            z_fold = tl.zeros((BLOCK_H1,), dtype=tl.float32)
            slot = row & _DNW_STRIPE_MASK
            # Transform each y_q -> dy_q sequentially so only one g_q vector is live at a time (-36 VGPRs vs holding
            # g0/g1/g2 simultaneously), keeping 3q SPLIT_TILE backward below the 2-CTA/SM occupancy ceiling at w=8.
            or0 = tl.load(out_rstd_ptr + row * 3 + 0)
            dz0 = tl.load(grad_out_ptr + p_off + cols0, eviction_policy="evict_first").to(tl.float32)
            dz1 = tl.load(grad_out_ptr + p_off + cols1, eviction_policy="evict_first").to(tl.float32)
            if SAVE_DNW:
                tl.atomic_add(dnw_ptr + (slot * 3 + 0) * hidden + cols0, dz0 * y0_0 * or0)
                tl.atomic_add(dnw_ptr + (slot * 3 + 0) * hidden + cols1, dz1 * y0_1 * or0)
            g0 = dz0 * tl.load(norm_w_ptr + cols0).to(tl.float32)
            g1 = dz1 * tl.load(norm_w_ptr + cols1).to(tl.float32)
            gy0 = _split_sum1(g0 * y0_0, g1 * y0_1, SPLIT_R, BLOCK_H1)
            cn0 = gy0 * inv_h * or0 * or0
            dy0_0 = or0 * (g0 - cn0 * y0_0)
            dy0_1 = or0 * (g1 - cn0 * y0_1)

            or1 = tl.load(out_rstd_ptr + row * 3 + 1)
            o1 = (row + num_rows) * hidden
            dz0 = tl.load(grad_out_ptr + o1 + cols0, eviction_policy="evict_first").to(tl.float32)
            dz1 = tl.load(grad_out_ptr + o1 + cols1, eviction_policy="evict_first").to(tl.float32)
            if SAVE_DNW:
                tl.atomic_add(dnw_ptr + (slot * 3 + 1) * hidden + cols0, dz0 * y1_0 * or1)
                tl.atomic_add(dnw_ptr + (slot * 3 + 1) * hidden + cols1, dz1 * y1_1 * or1)
            g0 = dz0 * tl.load(norm_w_ptr + hidden + cols0).to(tl.float32)
            g1 = dz1 * tl.load(norm_w_ptr + hidden + cols1).to(tl.float32)
            gy1 = _split_sum1(g0 * y1_0, g1 * y1_1, SPLIT_R, BLOCK_H1)
            cn1 = gy1 * inv_h * or1 * or1
            dy1_0 = or1 * (g0 - cn1 * y1_0)
            dy1_1 = or1 * (g1 - cn1 * y1_1)

            or2 = tl.load(out_rstd_ptr + row * 3 + 2)
            o2 = (row + num_rows + num_rows) * hidden
            dz0 = tl.load(grad_out_ptr + o2 + cols0, eviction_policy="evict_first").to(tl.float32)
            dz1 = tl.load(grad_out_ptr + o2 + cols1, eviction_policy="evict_first").to(tl.float32)
            if SAVE_DNW:
                tl.atomic_add(dnw_ptr + (slot * 3 + 2) * hidden + cols0, dz0 * y2_0 * or2)
                tl.atomic_add(dnw_ptr + (slot * 3 + 2) * hidden + cols1, dz1 * y2_1 * or2)
            g0 = dz0 * tl.load(norm_w_ptr + 2 * hidden + cols0).to(tl.float32)
            g1 = dz1 * tl.load(norm_w_ptr + 2 * hidden + cols1).to(tl.float32)
            gy2 = _split_sum1(g0 * y2_0, g1 * y2_1, SPLIT_R, BLOCK_H1)
            cn2 = gy2 * inv_h * or2 * or2
            dy2_0 = or2 * (g0 - cn2 * y2_0)
            dy2_1 = or2 * (g1 - cn2 * y2_1)
        else:
            z_fold = tl.zeros((BLOCK_H1,), dtype=tl.float32)
            r3 = row * 3 * hidden
            dy0_0 = tl.load(grad_out_ptr + r3 + cols0, eviction_policy="evict_first").to(tl.float32)
            dy0_1 = tl.load(grad_out_ptr + r3 + cols1, eviction_policy="evict_first").to(tl.float32)
            dy1_0 = tl.load(grad_out_ptr + r3 + hidden + cols0, eviction_policy="evict_first").to(tl.float32)
            dy1_1 = tl.load(grad_out_ptr + r3 + hidden + cols1, eviction_policy="evict_first").to(tl.float32)
            dy2_0 = tl.load(grad_out_ptr + r3 + 2 * hidden + cols0, eviction_policy="evict_first").to(tl.float32)
            dy2_1 = tl.load(grad_out_ptr + r3 + 2 * hidden + cols1, eviction_policy="evict_first").to(tl.float32)

        dw0_0 = tl.full([], 0.0, tl.float32)
        dw0_1 = tl.full([], 0.0, tl.float32)
        dw0_2 = tl.full([], 0.0, tl.float32)
        dw1_0 = tl.full([], 0.0, tl.float32)
        dw1_1 = tl.full([], 0.0, tl.float32)
        dw1_2 = tl.full([], 0.0, tl.float32)
        dw2_0 = tl.full([], 0.0, tl.float32)
        dw2_1 = tl.full([], 0.0, tl.float32)
        dw2_2 = tl.full([], 0.0, tl.float32)
        dw3_0 = tl.full([], 0.0, tl.float32)
        dw3_1 = tl.full([], 0.0, tl.float32)
        dw3_2 = tl.full([], 0.0, tl.float32)
        dw4_0 = tl.full([], 0.0, tl.float32)
        dw4_1 = tl.full([], 0.0, tl.float32)
        dw4_2 = tl.full([], 0.0, tl.float32)
        dw5_0 = tl.full([], 0.0, tl.float32)
        dw5_1 = tl.full([], 0.0, tl.float32)
        dw5_2 = tl.full([], 0.0, tl.float32)
        dw6_0 = tl.full([], 0.0, tl.float32)
        dw6_1 = tl.full([], 0.0, tl.float32)
        dw6_2 = tl.full([], 0.0, tl.float32)
        dw7_0 = tl.full([], 0.0, tl.float32)
        dw7_1 = tl.full([], 0.0, tl.float32)
        dw7_2 = tl.full([], 0.0, tl.float32)

        x0 = xp0_raw.to(tl.float32) if CACHE_3Q_PARTIAL else tl.load(partial_ptr + p_off + cols0).to(tl.float32)
        x1 = xp1_raw.to(tl.float32) if CACHE_3Q_PARTIAL else tl.load(partial_ptr + p_off + cols1).to(tl.float32)
        fa0 = _split_fold(dy0_0 * x0, dy0_1 * x1, SPLIT_R, BLOCK_H1)
        fa1 = _split_fold(dy1_0 * x0, dy1_1 * x1, SPLIT_R, BLOCK_H1)
        fa2 = _split_fold(dy2_0 * x0, dy2_1 * x1, SPLIT_R, BLOCK_H1)
        if num_blocks > 0:
            x0 = xb0_0.to(tl.float32) if CACHE_3Q_BWD else tl.load(b0_ptr + b_off + cols0).to(tl.float32)
            x1 = xb0_1.to(tl.float32) if CACHE_3Q_BWD else tl.load(b0_ptr + b_off + cols1).to(tl.float32)
            fb0 = _split_fold(dy0_0 * x0, dy0_1 * x1, SPLIT_R, BLOCK_H1)
            fb1 = _split_fold(dy1_0 * x0, dy1_1 * x1, SPLIT_R, BLOCK_H1)
            fb2 = _split_fold(dy2_0 * x0, dy2_1 * x1, SPLIT_R, BLOCK_H1)
            dwp0, dwp1, dwp2, dw0_0, dw0_1, dw0_2, _, _ = _reduce_folded8(fa0, fa1, fa2, fb0, fb1, fb2, z_fold, z_fold)
            dw0_0 *= rstd0
            dw0_1 *= rstd0
            dw0_2 *= rstd0
        else:
            dwp0, dwp1, dwp2, _ = _reduce_folded4(fa0, fa1, fa2, z_fold)
        dwp0 *= rstd_p
        dwp1 *= rstd_p
        dwp2 *= rstd_p
        if num_blocks > 1:
            x0 = xb1_0.to(tl.float32) if CACHE_3Q_BWD else tl.load(b1_ptr + b_off + cols0).to(tl.float32)
            x1 = xb1_1.to(tl.float32) if CACHE_3Q_BWD else tl.load(b1_ptr + b_off + cols1).to(tl.float32)
            fa0 = _split_fold(dy0_0 * x0, dy0_1 * x1, SPLIT_R, BLOCK_H1)
            fa1 = _split_fold(dy1_0 * x0, dy1_1 * x1, SPLIT_R, BLOCK_H1)
            fa2 = _split_fold(dy2_0 * x0, dy2_1 * x1, SPLIT_R, BLOCK_H1)
            if MAX_BLOCKS > 2:
                if num_blocks > 2:
                    x0 = xb2_0.to(tl.float32) if CACHE_3Q_BWD else tl.load(b2_ptr + b_off + cols0).to(tl.float32)
                    x1 = xb2_1.to(tl.float32) if CACHE_3Q_BWD else tl.load(b2_ptr + b_off + cols1).to(tl.float32)
                    fb0 = _split_fold(dy0_0 * x0, dy0_1 * x1, SPLIT_R, BLOCK_H1)
                    fb1 = _split_fold(dy1_0 * x0, dy1_1 * x1, SPLIT_R, BLOCK_H1)
                    fb2 = _split_fold(dy2_0 * x0, dy2_1 * x1, SPLIT_R, BLOCK_H1)
                    dw1_0, dw1_1, dw1_2, dw2_0, dw2_1, dw2_2, _, _ = _reduce_folded8(
                        fa0, fa1, fa2, fb0, fb1, fb2, z_fold, z_fold
                    )
                    dw2_0 *= rstd2
                    dw2_1 *= rstd2
                    dw2_2 *= rstd2
                else:
                    dw1_0, dw1_1, dw1_2, _ = _reduce_folded4(fa0, fa1, fa2, z_fold)
            else:
                dw1_0, dw1_1, dw1_2, _ = _reduce_folded4(fa0, fa1, fa2, z_fold)
            dw1_0 *= rstd1
            dw1_1 *= rstd1
            dw1_2 *= rstd1
        if MAX_BLOCKS > 2:  # noqa: SIM102
            if num_blocks > 3:
                x0 = xb3_0.to(tl.float32) if CACHE_3Q_BWD else tl.load(b3_ptr + b_off + cols0).to(tl.float32)
                x1 = xb3_1.to(tl.float32) if CACHE_3Q_BWD else tl.load(b3_ptr + b_off + cols1).to(tl.float32)
                fa0 = _split_fold(dy0_0 * x0, dy0_1 * x1, SPLIT_R, BLOCK_H1)
                fa1 = _split_fold(dy1_0 * x0, dy1_1 * x1, SPLIT_R, BLOCK_H1)
                fa2 = _split_fold(dy2_0 * x0, dy2_1 * x1, SPLIT_R, BLOCK_H1)
                if MAX_BLOCKS > 4:
                    if num_blocks > 4:
                        x0 = xb4_0.to(tl.float32) if CACHE_3Q_BWD else tl.load(b4_ptr + b_off + cols0).to(tl.float32)
                        x1 = xb4_1.to(tl.float32) if CACHE_3Q_BWD else tl.load(b4_ptr + b_off + cols1).to(tl.float32)
                        fb0 = _split_fold(dy0_0 * x0, dy0_1 * x1, SPLIT_R, BLOCK_H1)
                        fb1 = _split_fold(dy1_0 * x0, dy1_1 * x1, SPLIT_R, BLOCK_H1)
                        fb2 = _split_fold(dy2_0 * x0, dy2_1 * x1, SPLIT_R, BLOCK_H1)
                        dw3_0, dw3_1, dw3_2, dw4_0, dw4_1, dw4_2, _, _ = _reduce_folded8(
                            fa0, fa1, fa2, fb0, fb1, fb2, z_fold, z_fold
                        )
                        dw4_0 *= rstd4
                        dw4_1 *= rstd4
                        dw4_2 *= rstd4
                    else:
                        dw3_0, dw3_1, dw3_2, _ = _reduce_folded4(fa0, fa1, fa2, z_fold)
                else:
                    dw3_0, dw3_1, dw3_2, _ = _reduce_folded4(fa0, fa1, fa2, z_fold)
                dw3_0 *= rstd3
                dw3_1 *= rstd3
                dw3_2 *= rstd3
        if MAX_BLOCKS > 4:
            if num_blocks > 5:
                x0 = xb5_0.to(tl.float32) if CACHE_3Q_BWD else tl.load(b5_ptr + b_off + cols0).to(tl.float32)
                x1 = xb5_1.to(tl.float32) if CACHE_3Q_BWD else tl.load(b5_ptr + b_off + cols1).to(tl.float32)
                fa0 = _split_fold(dy0_0 * x0, dy0_1 * x1, SPLIT_R, BLOCK_H1)
                fa1 = _split_fold(dy1_0 * x0, dy1_1 * x1, SPLIT_R, BLOCK_H1)
                fa2 = _split_fold(dy2_0 * x0, dy2_1 * x1, SPLIT_R, BLOCK_H1)
                if num_blocks > 6:
                    x0 = xb6_0.to(tl.float32) if CACHE_3Q_BWD else tl.load(b6_ptr + b_off + cols0).to(tl.float32)
                    x1 = xb6_1.to(tl.float32) if CACHE_3Q_BWD else tl.load(b6_ptr + b_off + cols1).to(tl.float32)
                    fb0 = _split_fold(dy0_0 * x0, dy0_1 * x1, SPLIT_R, BLOCK_H1)
                    fb1 = _split_fold(dy1_0 * x0, dy1_1 * x1, SPLIT_R, BLOCK_H1)
                    fb2 = _split_fold(dy2_0 * x0, dy2_1 * x1, SPLIT_R, BLOCK_H1)
                    dw5_0, dw5_1, dw5_2, dw6_0, dw6_1, dw6_2, _, _ = _reduce_folded8(
                        fa0, fa1, fa2, fb0, fb1, fb2, z_fold, z_fold
                    )
                    dw6_0 *= rstd6
                    dw6_1 *= rstd6
                    dw6_2 *= rstd6
                else:
                    dw5_0, dw5_1, dw5_2, _ = _reduce_folded4(fa0, fa1, fa2, z_fold)
                dw5_0 *= rstd5
                dw5_1 *= rstd5
                dw5_2 *= rstd5
            if num_blocks > 7:
                x0 = xb7_0.to(tl.float32) if CACHE_3Q_BWD else tl.load(b7_ptr + b_off + cols0).to(tl.float32)
                x1 = xb7_1.to(tl.float32) if CACHE_3Q_BWD else tl.load(b7_ptr + b_off + cols1).to(tl.float32)
                dw7_0, dw7_1, dw7_2 = _split_sum3(
                    dy0_0 * x0, dy0_1 * x1, dy1_0 * x0, dy1_1 * x1, dy2_0 * x0, dy2_1 * x1, SPLIT_R, BLOCK_H1
                )
                dw7_0 *= rstd7
                dw7_1 *= rstd7
                dw7_2 *= rstd7

        ws0 = wp0 * dwp0 + w0_0 * dw0_0 + w1_0 * dw1_0
        ws1 = wp1 * dwp1 + w0_1 * dw0_1 + w1_1 * dw1_1
        ws2 = wp2 * dwp2 + w0_2 * dw0_2 + w1_2 * dw1_2
        if MAX_BLOCKS > 2:
            ws0 = ws0 + w2_0 * dw2_0 + w3_0 * dw3_0
            ws1 = ws1 + w2_1 * dw2_1 + w3_1 * dw3_1
            ws2 = ws2 + w2_2 * dw2_2 + w3_2 * dw3_2
        if MAX_BLOCKS > 4:
            ws0 = ws0 + w4_0 * dw4_0 + w5_0 * dw5_0 + w6_0 * dw6_0 + w7_0 * dw7_0
            ws1 = ws1 + w4_1 * dw4_1 + w5_1 * dw5_1 + w6_1 * dw6_1 + w7_1 * dw7_1
            ws2 = ws2 + w4_2 * dw4_2 + w5_2 * dw5_2 + w6_2 * dw6_2 + w7_2 * dw7_2

        dap0, dap1, dap2 = wp0 * (dwp0 - ws0), wp1 * (dwp1 - ws1), wp2 * (dwp2 - ws2)
        da0_0, da0_1, da0_2 = w0_0 * (dw0_0 - ws0), w0_1 * (dw0_1 - ws1), w0_2 * (dw0_2 - ws2)
        da1_0, da1_1, da1_2 = w1_0 * (dw1_0 - ws0), w1_1 * (dw1_1 - ws1), w1_2 * (dw1_2 - ws2)
        da2_0, da2_1, da2_2 = (
            (w2_0 * (dw2_0 - ws0), w2_1 * (dw2_1 - ws1), w2_2 * (dw2_2 - ws2)) if MAX_BLOCKS > 2 else (z_s, z_s, z_s)
        )
        da3_0, da3_1, da3_2 = (
            (w3_0 * (dw3_0 - ws0), w3_1 * (dw3_1 - ws1), w3_2 * (dw3_2 - ws2)) if MAX_BLOCKS > 3 else (z_s, z_s, z_s)
        )
        da4_0, da4_1, da4_2 = (
            (w4_0 * (dw4_0 - ws0), w4_1 * (dw4_1 - ws1), w4_2 * (dw4_2 - ws2)) if MAX_BLOCKS > 4 else (z_s, z_s, z_s)
        )
        da5_0, da5_1, da5_2 = (
            (w5_0 * (dw5_0 - ws0), w5_1 * (dw5_1 - ws1), w5_2 * (dw5_2 - ws2)) if MAX_BLOCKS > 5 else (z_s, z_s, z_s)
        )
        da6_0, da6_1, da6_2 = (
            (w6_0 * (dw6_0 - ws0), w6_1 * (dw6_1 - ws1), w6_2 * (dw6_2 - ws2)) if MAX_BLOCKS > 6 else (z_s, z_s, z_s)
        )
        da7_0, da7_1, da7_2 = (
            (w7_0 * (dw7_0 - ws0), w7_1 * (dw7_1 - ws1), w7_2 * (dw7_2 - ws2)) if MAX_BLOCKS > 7 else (z_s, z_s, z_s)
        )

        if SAVE_DA:
            tl.store(da_ptr + (s_base + num_blocks) * 3 + 0, dap0)
            tl.store(da_ptr + (s_base + num_blocks) * 3 + 1, dap1)
            tl.store(da_ptr + (s_base + num_blocks) * 3 + 2, dap2)
            if num_blocks > 0:
                tl.store(da_ptr + (s_base + 0) * 3 + 0, da0_0)
                tl.store(da_ptr + (s_base + 0) * 3 + 1, da0_1)
                tl.store(da_ptr + (s_base + 0) * 3 + 2, da0_2)
            if num_blocks > 1:
                tl.store(da_ptr + (s_base + 1) * 3 + 0, da1_0)
                tl.store(da_ptr + (s_base + 1) * 3 + 1, da1_1)
                tl.store(da_ptr + (s_base + 1) * 3 + 2, da1_2)
            if MAX_BLOCKS > 2:
                if num_blocks > 2:
                    tl.store(da_ptr + (s_base + 2) * 3 + 0, da2_0)
                    tl.store(da_ptr + (s_base + 2) * 3 + 1, da2_1)
                    tl.store(da_ptr + (s_base + 2) * 3 + 2, da2_2)
                if num_blocks > 3:
                    tl.store(da_ptr + (s_base + 3) * 3 + 0, da3_0)
                    tl.store(da_ptr + (s_base + 3) * 3 + 1, da3_1)
                    tl.store(da_ptr + (s_base + 3) * 3 + 2, da3_2)
            if MAX_BLOCKS > 4:
                if num_blocks > 4:
                    tl.store(da_ptr + (s_base + 4) * 3 + 0, da4_0)
                    tl.store(da_ptr + (s_base + 4) * 3 + 1, da4_1)
                    tl.store(da_ptr + (s_base + 4) * 3 + 2, da4_2)
                if num_blocks > 5:
                    tl.store(da_ptr + (s_base + 5) * 3 + 0, da5_0)
                    tl.store(da_ptr + (s_base + 5) * 3 + 1, da5_1)
                    tl.store(da_ptr + (s_base + 5) * 3 + 2, da5_2)
                if num_blocks > 6:
                    tl.store(da_ptr + (s_base + 6) * 3 + 0, da6_0)
                    tl.store(da_ptr + (s_base + 6) * 3 + 1, da6_1)
                    tl.store(da_ptr + (s_base + 6) * 3 + 2, da6_2)
                if num_blocks > 7:
                    tl.store(da_ptr + (s_base + 7) * 3 + 0, da7_0)
                    tl.store(da_ptr + (s_base + 7) * 3 + 1, da7_1)
                    tl.store(da_ptr + (s_base + 7) * 3 + 2, da7_2)

        if write_mask != 0:
            # Collapse all 27 dw + 27 w scalars into 9 p_k scalars before Phase 3 and stream L1-resident queries_ptr
            # and L1/L2-hot weights_ptr per block to free ~90 VGPRs/thread across the 9 write blocks.
            pp = z_s
            p0 = z_s
            p1 = z_s
            p2 = z_s
            p3 = z_s
            p4 = z_s
            p5 = z_s
            p6 = z_s
            p7 = z_s
            if (write_mask & 256) != 0:
                lp0 = tl.load(logits_ptr + (s_base + num_blocks) * 3 + 0)
                lp1 = tl.load(logits_ptr + (s_base + num_blocks) * 3 + 1)
                lp2 = tl.load(logits_ptr + (s_base + num_blocks) * 3 + 2)
                pp = (
                    (wp0 * dwp0 + dap0 * lp0 + wp1 * dwp1 + dap1 * lp1 + wp2 * dwp2 + dap2 * lp2)
                    * inv_h
                    * rstd_p
                    * rstd_p
                )
            if (write_mask & 1) != 0:
                l0_0 = tl.load(logits_ptr + (s_base + 0) * 3 + 0)
                l0_1 = tl.load(logits_ptr + (s_base + 0) * 3 + 1)
                l0_2 = tl.load(logits_ptr + (s_base + 0) * 3 + 2)
                p0 = (
                    (w0_0 * dw0_0 + da0_0 * l0_0 + w0_1 * dw0_1 + da0_1 * l0_1 + w0_2 * dw0_2 + da0_2 * l0_2)
                    * inv_h
                    * rstd0
                    * rstd0
                )
            if (write_mask & 2) != 0:
                l1_0 = tl.load(logits_ptr + (s_base + 1) * 3 + 0)
                l1_1 = tl.load(logits_ptr + (s_base + 1) * 3 + 1)
                l1_2 = tl.load(logits_ptr + (s_base + 1) * 3 + 2)
                p1 = (
                    (w1_0 * dw1_0 + da1_0 * l1_0 + w1_1 * dw1_1 + da1_1 * l1_1 + w1_2 * dw1_2 + da1_2 * l1_2)
                    * inv_h
                    * rstd1
                    * rstd1
                )
            if MAX_BLOCKS > 2:
                if (write_mask & 4) != 0:
                    l2_0 = tl.load(logits_ptr + (s_base + 2) * 3 + 0)
                    l2_1 = tl.load(logits_ptr + (s_base + 2) * 3 + 1)
                    l2_2 = tl.load(logits_ptr + (s_base + 2) * 3 + 2)
                    p2 = (
                        (w2_0 * dw2_0 + da2_0 * l2_0 + w2_1 * dw2_1 + da2_1 * l2_1 + w2_2 * dw2_2 + da2_2 * l2_2)
                        * inv_h
                        * rstd2
                        * rstd2
                    )
                if (write_mask & 8) != 0:
                    l3_0 = tl.load(logits_ptr + (s_base + 3) * 3 + 0)
                    l3_1 = tl.load(logits_ptr + (s_base + 3) * 3 + 1)
                    l3_2 = tl.load(logits_ptr + (s_base + 3) * 3 + 2)
                    p3 = (
                        (w3_0 * dw3_0 + da3_0 * l3_0 + w3_1 * dw3_1 + da3_1 * l3_1 + w3_2 * dw3_2 + da3_2 * l3_2)
                        * inv_h
                        * rstd3
                        * rstd3
                    )
            if MAX_BLOCKS > 4:
                if (write_mask & 16) != 0:
                    l4_0 = tl.load(logits_ptr + (s_base + 4) * 3 + 0)
                    l4_1 = tl.load(logits_ptr + (s_base + 4) * 3 + 1)
                    l4_2 = tl.load(logits_ptr + (s_base + 4) * 3 + 2)
                    p4 = (
                        (w4_0 * dw4_0 + da4_0 * l4_0 + w4_1 * dw4_1 + da4_1 * l4_1 + w4_2 * dw4_2 + da4_2 * l4_2)
                        * inv_h
                        * rstd4
                        * rstd4
                    )
                if (write_mask & 32) != 0:
                    l5_0 = tl.load(logits_ptr + (s_base + 5) * 3 + 0)
                    l5_1 = tl.load(logits_ptr + (s_base + 5) * 3 + 1)
                    l5_2 = tl.load(logits_ptr + (s_base + 5) * 3 + 2)
                    p5 = (
                        (w5_0 * dw5_0 + da5_0 * l5_0 + w5_1 * dw5_1 + da5_1 * l5_1 + w5_2 * dw5_2 + da5_2 * l5_2)
                        * inv_h
                        * rstd5
                        * rstd5
                    )
                if (write_mask & 64) != 0:
                    l6_0 = tl.load(logits_ptr + (s_base + 6) * 3 + 0)
                    l6_1 = tl.load(logits_ptr + (s_base + 6) * 3 + 1)
                    l6_2 = tl.load(logits_ptr + (s_base + 6) * 3 + 2)
                    p6 = (
                        (w6_0 * dw6_0 + da6_0 * l6_0 + w6_1 * dw6_1 + da6_1 * l6_1 + w6_2 * dw6_2 + da6_2 * l6_2)
                        * inv_h
                        * rstd6
                        * rstd6
                    )
                if (write_mask & 128) != 0:
                    l7_0 = tl.load(logits_ptr + (s_base + 7) * 3 + 0)
                    l7_1 = tl.load(logits_ptr + (s_base + 7) * 3 + 1)
                    l7_2 = tl.load(logits_ptr + (s_base + 7) * 3 + 2)
                    p7 = (
                        (w7_0 * dw7_0 + da7_0 * l7_0 + w7_1 * dw7_1 + da7_1 * l7_1 + w7_2 * dw7_2 + da7_2 * l7_2)
                        * inv_h
                        * rstd7
                        * rstd7
                    )

            if (write_mask & 256) != 0:
                x0 = (
                    xp0_raw.to(tl.float32)
                    if CACHE_3Q_PARTIAL
                    else tl.load(partial_ptr + p_off + cols0, eviction_policy="evict_first").to(tl.float32)
                )
                x1 = (
                    xp1_raw.to(tl.float32)
                    if CACHE_3Q_PARTIAL
                    else tl.load(partial_ptr + p_off + cols1, eviction_policy="evict_first").to(tl.float32)
                )
                rwp0 = tl.load(weights_ptr + (s_base + num_blocks) * 3 + 0)
                rwp1 = tl.load(weights_ptr + (s_base + num_blocks) * 3 + 1)
                rwp2 = tl.load(weights_ptr + (s_base + num_blocks) * 3 + 2)
                rsp = rstd_p * scale
                dxp0 = (rstd_p * rwp0) * dy0_0 + (rstd_p * rwp1) * dy1_0 + (rstd_p * rwp2) * dy2_0 - pp * x0
                dxp1 = (rstd_p * rwp0) * dy0_1 + (rstd_p * rwp1) * dy1_1 + (rstd_p * rwp2) * dy2_1 - pp * x1
                dxp0 += (rsp * dap0) * tl.load(queries_ptr + cols0).to(tl.float32)
                dxp1 += (rsp * dap0) * tl.load(queries_ptr + cols1).to(tl.float32)
                dxp0 += (rsp * dap1) * tl.load(queries_ptr + hidden + cols0).to(tl.float32)
                dxp1 += (rsp * dap1) * tl.load(queries_ptr + hidden + cols1).to(tl.float32)
                dxp0 += (rsp * dap2) * tl.load(queries_ptr + 2 * hidden + cols0).to(tl.float32)
                dxp1 += (rsp * dap2) * tl.load(queries_ptr + 2 * hidden + cols1).to(tl.float32)
                if HAS_SKIP_DXP:
                    dxp0 += tl.load(skip_dxp_ptr + p_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    dxp1 += tl.load(skip_dxp_ptr + p_off + cols1, eviction_policy="evict_first").to(tl.float32)
                tl.store(
                    dx_partial_ptr + p_off + cols0,
                    dxp0.to(dx_partial_ptr.dtype.element_ty),
                    eviction_policy="evict_first",
                )
                tl.store(
                    dx_partial_ptr + p_off + cols1,
                    dxp1.to(dx_partial_ptr.dtype.element_ty),
                    eviction_policy="evict_first",
                )
            if (write_mask & 1) != 0:
                x0 = (
                    xb0_0.to(tl.float32)
                    if CACHE_3Q_BWD
                    else tl.load(b0_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                )
                x1 = (
                    xb0_1.to(tl.float32)
                    if CACHE_3Q_BWD
                    else tl.load(b0_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                )
                rw0 = tl.load(weights_ptr + (s_base + 0) * 3 + 0)
                rw1 = tl.load(weights_ptr + (s_base + 0) * 3 + 1)
                rw2 = tl.load(weights_ptr + (s_base + 0) * 3 + 2)
                rs0 = rstd0 * scale
                dx0 = (rstd0 * rw0) * dy0_0 + (rstd0 * rw1) * dy1_0 + (rstd0 * rw2) * dy2_0 - p0 * x0
                dx1 = (rstd0 * rw0) * dy0_1 + (rstd0 * rw1) * dy1_1 + (rstd0 * rw2) * dy2_1 - p0 * x1
                dx0 += (rs0 * da0_0) * tl.load(queries_ptr + cols0).to(tl.float32)
                dx1 += (rs0 * da0_0) * tl.load(queries_ptr + cols1).to(tl.float32)
                dx0 += (rs0 * da0_1) * tl.load(queries_ptr + hidden + cols0).to(tl.float32)
                dx1 += (rs0 * da0_1) * tl.load(queries_ptr + hidden + cols1).to(tl.float32)
                dx0 += (rs0 * da0_2) * tl.load(queries_ptr + 2 * hidden + cols0).to(tl.float32)
                dx1 += (rs0 * da0_2) * tl.load(queries_ptr + 2 * hidden + cols1).to(tl.float32)
                if ACCUM_DX_BLOCKS:
                    dx0 += tl.load(dx0_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    dx1 += tl.load(dx0_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                tl.store(dx0_ptr + b_off + cols0, dx0.to(dx0_ptr.dtype.element_ty), eviction_policy="evict_first")
                tl.store(dx0_ptr + b_off + cols1, dx1.to(dx0_ptr.dtype.element_ty), eviction_policy="evict_first")
            if (write_mask & 2) != 0:
                x0 = (
                    xb1_0.to(tl.float32)
                    if CACHE_3Q_BWD
                    else tl.load(b1_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                )
                x1 = (
                    xb1_1.to(tl.float32)
                    if CACHE_3Q_BWD
                    else tl.load(b1_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                )
                rw0 = tl.load(weights_ptr + (s_base + 1) * 3 + 0)
                rw1 = tl.load(weights_ptr + (s_base + 1) * 3 + 1)
                rw2 = tl.load(weights_ptr + (s_base + 1) * 3 + 2)
                rs1 = rstd1 * scale
                dx0 = (rstd1 * rw0) * dy0_0 + (rstd1 * rw1) * dy1_0 + (rstd1 * rw2) * dy2_0 - p1 * x0
                dx1 = (rstd1 * rw0) * dy0_1 + (rstd1 * rw1) * dy1_1 + (rstd1 * rw2) * dy2_1 - p1 * x1
                dx0 += (rs1 * da1_0) * tl.load(queries_ptr + cols0).to(tl.float32)
                dx1 += (rs1 * da1_0) * tl.load(queries_ptr + cols1).to(tl.float32)
                dx0 += (rs1 * da1_1) * tl.load(queries_ptr + hidden + cols0).to(tl.float32)
                dx1 += (rs1 * da1_1) * tl.load(queries_ptr + hidden + cols1).to(tl.float32)
                dx0 += (rs1 * da1_2) * tl.load(queries_ptr + 2 * hidden + cols0).to(tl.float32)
                dx1 += (rs1 * da1_2) * tl.load(queries_ptr + 2 * hidden + cols1).to(tl.float32)
                if ACCUM_DX_BLOCKS:
                    dx0 += tl.load(dx1_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    dx1 += tl.load(dx1_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                tl.store(dx1_ptr + b_off + cols0, dx0.to(dx1_ptr.dtype.element_ty), eviction_policy="evict_first")
                tl.store(dx1_ptr + b_off + cols1, dx1.to(dx1_ptr.dtype.element_ty), eviction_policy="evict_first")
            if MAX_BLOCKS > 2:
                if (write_mask & 4) != 0:
                    x0 = (
                        xb2_0.to(tl.float32)
                        if CACHE_3Q_BWD
                        else tl.load(b2_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    )
                    x1 = (
                        xb2_1.to(tl.float32)
                        if CACHE_3Q_BWD
                        else tl.load(b2_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    )
                    rw0 = tl.load(weights_ptr + (s_base + 2) * 3 + 0)
                    rw1 = tl.load(weights_ptr + (s_base + 2) * 3 + 1)
                    rw2 = tl.load(weights_ptr + (s_base + 2) * 3 + 2)
                    rs2 = rstd2 * scale
                    dx0 = (rstd2 * rw0) * dy0_0 + (rstd2 * rw1) * dy1_0 + (rstd2 * rw2) * dy2_0 - p2 * x0
                    dx1 = (rstd2 * rw0) * dy0_1 + (rstd2 * rw1) * dy1_1 + (rstd2 * rw2) * dy2_1 - p2 * x1
                    dx0 += (rs2 * da2_0) * tl.load(queries_ptr + cols0).to(tl.float32)
                    dx1 += (rs2 * da2_0) * tl.load(queries_ptr + cols1).to(tl.float32)
                    dx0 += (rs2 * da2_1) * tl.load(queries_ptr + hidden + cols0).to(tl.float32)
                    dx1 += (rs2 * da2_1) * tl.load(queries_ptr + hidden + cols1).to(tl.float32)
                    dx0 += (rs2 * da2_2) * tl.load(queries_ptr + 2 * hidden + cols0).to(tl.float32)
                    dx1 += (rs2 * da2_2) * tl.load(queries_ptr + 2 * hidden + cols1).to(tl.float32)
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx2_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx2_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx2_ptr + b_off + cols0, dx0.to(dx2_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx2_ptr + b_off + cols1, dx1.to(dx2_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 8) != 0:
                    x0 = (
                        xb3_0.to(tl.float32)
                        if CACHE_3Q_BWD
                        else tl.load(b3_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    )
                    x1 = (
                        xb3_1.to(tl.float32)
                        if CACHE_3Q_BWD
                        else tl.load(b3_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    )
                    rw0 = tl.load(weights_ptr + (s_base + 3) * 3 + 0)
                    rw1 = tl.load(weights_ptr + (s_base + 3) * 3 + 1)
                    rw2 = tl.load(weights_ptr + (s_base + 3) * 3 + 2)
                    rs3 = rstd3 * scale
                    dx0 = (rstd3 * rw0) * dy0_0 + (rstd3 * rw1) * dy1_0 + (rstd3 * rw2) * dy2_0 - p3 * x0
                    dx1 = (rstd3 * rw0) * dy0_1 + (rstd3 * rw1) * dy1_1 + (rstd3 * rw2) * dy2_1 - p3 * x1
                    dx0 += (rs3 * da3_0) * tl.load(queries_ptr + cols0).to(tl.float32)
                    dx1 += (rs3 * da3_0) * tl.load(queries_ptr + cols1).to(tl.float32)
                    dx0 += (rs3 * da3_1) * tl.load(queries_ptr + hidden + cols0).to(tl.float32)
                    dx1 += (rs3 * da3_1) * tl.load(queries_ptr + hidden + cols1).to(tl.float32)
                    dx0 += (rs3 * da3_2) * tl.load(queries_ptr + 2 * hidden + cols0).to(tl.float32)
                    dx1 += (rs3 * da3_2) * tl.load(queries_ptr + 2 * hidden + cols1).to(tl.float32)
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx3_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx3_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx3_ptr + b_off + cols0, dx0.to(dx3_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx3_ptr + b_off + cols1, dx1.to(dx3_ptr.dtype.element_ty), eviction_policy="evict_first")
            if MAX_BLOCKS > 4:
                if (write_mask & 16) != 0:
                    x0 = (
                        xb4_0.to(tl.float32)
                        if CACHE_3Q_BWD
                        else tl.load(b4_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    )
                    x1 = (
                        xb4_1.to(tl.float32)
                        if CACHE_3Q_BWD
                        else tl.load(b4_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    )
                    rw0 = tl.load(weights_ptr + (s_base + 4) * 3 + 0)
                    rw1 = tl.load(weights_ptr + (s_base + 4) * 3 + 1)
                    rw2 = tl.load(weights_ptr + (s_base + 4) * 3 + 2)
                    rs4 = rstd4 * scale
                    dx0 = (rstd4 * rw0) * dy0_0 + (rstd4 * rw1) * dy1_0 + (rstd4 * rw2) * dy2_0 - p4 * x0
                    dx1 = (rstd4 * rw0) * dy0_1 + (rstd4 * rw1) * dy1_1 + (rstd4 * rw2) * dy2_1 - p4 * x1
                    dx0 += (rs4 * da4_0) * tl.load(queries_ptr + cols0).to(tl.float32)
                    dx1 += (rs4 * da4_0) * tl.load(queries_ptr + cols1).to(tl.float32)
                    dx0 += (rs4 * da4_1) * tl.load(queries_ptr + hidden + cols0).to(tl.float32)
                    dx1 += (rs4 * da4_1) * tl.load(queries_ptr + hidden + cols1).to(tl.float32)
                    dx0 += (rs4 * da4_2) * tl.load(queries_ptr + 2 * hidden + cols0).to(tl.float32)
                    dx1 += (rs4 * da4_2) * tl.load(queries_ptr + 2 * hidden + cols1).to(tl.float32)
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx4_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx4_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx4_ptr + b_off + cols0, dx0.to(dx4_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx4_ptr + b_off + cols1, dx1.to(dx4_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 32) != 0:
                    x0 = (
                        xb5_0.to(tl.float32)
                        if CACHE_3Q_BWD
                        else tl.load(b5_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    )
                    x1 = (
                        xb5_1.to(tl.float32)
                        if CACHE_3Q_BWD
                        else tl.load(b5_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    )
                    rw0 = tl.load(weights_ptr + (s_base + 5) * 3 + 0)
                    rw1 = tl.load(weights_ptr + (s_base + 5) * 3 + 1)
                    rw2 = tl.load(weights_ptr + (s_base + 5) * 3 + 2)
                    rs5 = rstd5 * scale
                    dx0 = (rstd5 * rw0) * dy0_0 + (rstd5 * rw1) * dy1_0 + (rstd5 * rw2) * dy2_0 - p5 * x0
                    dx1 = (rstd5 * rw0) * dy0_1 + (rstd5 * rw1) * dy1_1 + (rstd5 * rw2) * dy2_1 - p5 * x1
                    dx0 += (rs5 * da5_0) * tl.load(queries_ptr + cols0).to(tl.float32)
                    dx1 += (rs5 * da5_0) * tl.load(queries_ptr + cols1).to(tl.float32)
                    dx0 += (rs5 * da5_1) * tl.load(queries_ptr + hidden + cols0).to(tl.float32)
                    dx1 += (rs5 * da5_1) * tl.load(queries_ptr + hidden + cols1).to(tl.float32)
                    dx0 += (rs5 * da5_2) * tl.load(queries_ptr + 2 * hidden + cols0).to(tl.float32)
                    dx1 += (rs5 * da5_2) * tl.load(queries_ptr + 2 * hidden + cols1).to(tl.float32)
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx5_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx5_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx5_ptr + b_off + cols0, dx0.to(dx5_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx5_ptr + b_off + cols1, dx1.to(dx5_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 64) != 0:
                    x0 = (
                        xb6_0.to(tl.float32)
                        if CACHE_3Q_BWD
                        else tl.load(b6_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    )
                    x1 = (
                        xb6_1.to(tl.float32)
                        if CACHE_3Q_BWD
                        else tl.load(b6_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    )
                    rw0 = tl.load(weights_ptr + (s_base + 6) * 3 + 0)
                    rw1 = tl.load(weights_ptr + (s_base + 6) * 3 + 1)
                    rw2 = tl.load(weights_ptr + (s_base + 6) * 3 + 2)
                    rs6 = rstd6 * scale
                    dx0 = (rstd6 * rw0) * dy0_0 + (rstd6 * rw1) * dy1_0 + (rstd6 * rw2) * dy2_0 - p6 * x0
                    dx1 = (rstd6 * rw0) * dy0_1 + (rstd6 * rw1) * dy1_1 + (rstd6 * rw2) * dy2_1 - p6 * x1
                    dx0 += (rs6 * da6_0) * tl.load(queries_ptr + cols0).to(tl.float32)
                    dx1 += (rs6 * da6_0) * tl.load(queries_ptr + cols1).to(tl.float32)
                    dx0 += (rs6 * da6_1) * tl.load(queries_ptr + hidden + cols0).to(tl.float32)
                    dx1 += (rs6 * da6_1) * tl.load(queries_ptr + hidden + cols1).to(tl.float32)
                    dx0 += (rs6 * da6_2) * tl.load(queries_ptr + 2 * hidden + cols0).to(tl.float32)
                    dx1 += (rs6 * da6_2) * tl.load(queries_ptr + 2 * hidden + cols1).to(tl.float32)
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx6_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx6_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx6_ptr + b_off + cols0, dx0.to(dx6_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx6_ptr + b_off + cols1, dx1.to(dx6_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 128) != 0:
                    x0 = (
                        xb7_0.to(tl.float32)
                        if CACHE_3Q_BWD
                        else tl.load(b7_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                    )
                    x1 = (
                        xb7_1.to(tl.float32)
                        if CACHE_3Q_BWD
                        else tl.load(b7_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    )
                    rw0 = tl.load(weights_ptr + (s_base + 7) * 3 + 0)
                    rw1 = tl.load(weights_ptr + (s_base + 7) * 3 + 1)
                    rw2 = tl.load(weights_ptr + (s_base + 7) * 3 + 2)
                    rs7 = rstd7 * scale
                    dx0 = (rstd7 * rw0) * dy0_0 + (rstd7 * rw1) * dy1_0 + (rstd7 * rw2) * dy2_0 - p7 * x0
                    dx1 = (rstd7 * rw0) * dy0_1 + (rstd7 * rw1) * dy1_1 + (rstd7 * rw2) * dy2_1 - p7 * x1
                    dx0 += (rs7 * da7_0) * tl.load(queries_ptr + cols0).to(tl.float32)
                    dx1 += (rs7 * da7_0) * tl.load(queries_ptr + cols1).to(tl.float32)
                    dx0 += (rs7 * da7_1) * tl.load(queries_ptr + hidden + cols0).to(tl.float32)
                    dx1 += (rs7 * da7_1) * tl.load(queries_ptr + hidden + cols1).to(tl.float32)
                    dx0 += (rs7 * da7_2) * tl.load(queries_ptr + 2 * hidden + cols0).to(tl.float32)
                    dx1 += (rs7 * da7_2) * tl.load(queries_ptr + 2 * hidden + cols1).to(tl.float32)
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx7_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx7_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx7_ptr + b_off + cols0, dx0.to(dx7_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx7_ptr + b_off + cols1, dx1.to(dx7_ptr.dtype.element_ty), eviction_policy="evict_first")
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
            single_tile, split_tile, block_h, block_h1, num_warps = _residual_fused_launch(hidden, num_q, False)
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
                single_tile=single_tile,
                save_stats=save_stats,
                num_q=num_q,
                q_pad=q_pad,
                block_h=block_h,
                split_tile=split_tile,
                block_h1=block_h1,
                num_warps=num_warps,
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
            single_tile, split_tile, block_h, block_h1, num_warps = _residual_fused_launch(
                hidden, num_q, False, backward=True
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
                single_tile=single_tile,
                has_skip_dxp=False,
                accum_dx_blocks=False,
                save_da=need_queries,
                save_dnw=False,
                num_q=num_q,
                q_pad=q_pad,
                block_h=block_h,
                split_tile=split_tile,
                block_h1=block_h1,
                num_warps=num_warps,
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
    single_tile, split_tile, block_h, block_h1, num_warps = _residual_fused_launch(hidden, num_q, False)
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
        single_tile=single_tile,
        save_stats=save_stats,
        num_q=num_q,
        q_pad=q_pad,
        block_h=block_h,
        split_tile=split_tile,
        block_h1=block_h1,
        num_warps=num_warps,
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
        single_tile, split_tile, block_h, block_h1, num_warps = _residual_fused_launch(
            hidden, num_q, False, backward=True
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
            single_tile=single_tile,
            has_skip_dxp=False,
            accum_dx_blocks=False,
            save_da=need_queries,
            save_dnw=False,
            num_q=num_q,
            q_pad=q_pad,
            block_h=block_h,
            split_tile=split_tile,
            block_h1=block_h1,
            num_warps=num_warps,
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
    single_tile, split_tile, block_h, block_h1, num_warps = _residual_fused_launch(hidden, num_q, True)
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
        single_tile=single_tile,
        save_stats=save_stats,
        num_q=num_q,
        q_pad=q_pad,
        block_h=block_h,
        split_tile=split_tile,
        block_h1=block_h1,
        num_warps=num_warps,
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
        single_tile, split_tile, block_h, block_h1, num_warps = _residual_fused_launch(
            hidden, num_q, True, backward=True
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
            single_tile=single_tile,
            has_skip_dxp=has_skip_dxp,
            accum_dx_blocks=use_accum,
            save_da=need_queries,
            save_dnw=need_norm_w,
            num_q=num_q,
            q_pad=q_pad,
            block_h=block_h,
            split_tile=split_tile,
            block_h1=block_h1,
            num_warps=num_warps,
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
):
    """Unweighted RMSNorm of ``a`` and ``b`` concatenated along the last dim into ``out``."""
    row = tl.program_id(0).to(tl.int64)
    in_base = row * hidden
    out_a_base = row * (2 * hidden)
    out_b_base = out_a_base + hidden
    out_dtype = out_ptr.dtype.element_ty

    if SINGLE_PASS:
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
):
    """Unweighted RMSNorm backward for both concatenated halves."""
    row = tl.program_id(0).to(tl.int64)
    in_base = row * hidden
    out_a_base = row * (2 * hidden)
    out_b_base = out_a_base + hidden
    rstd_a = tl.load(rstd_a_ptr + row)
    rstd_b = tl.load(rstd_b_ptr + row)

    if SINGLE_PASS:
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
            single_pass, block_h, num_warps = _dual_norm_launch(hidden)
            _dual_norm_cat_fwd_kernel[(num_rows,)](
                a_2d,
                b_2d,
                out,
                rstd_a,
                rstd_b,
                num_rows,
                hidden,
                eps,
                SINGLE_PASS=single_pass,
                BLOCK_H=block_h,
                num_warps=num_warps,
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
            single_pass, block_h, num_warps = _dual_norm_launch(hidden)
            _dual_norm_cat_bwd_kernel[(num_rows,)](
                a_2d,
                b_2d,
                grad_2d,
                rstd_a,
                rstd_b,
                da,
                db,
                num_rows,
                hidden,
                SINGLE_PASS=single_pass,
                BLOCK_H=block_h,
                num_warps=num_warps,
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
            _tanh_gate_blend_fwd_kernel[(triton.cdiv(n_elements, _BLEND_BLOCK),)](
                hidden_c, message_c, forget_c, msg_logits_c, out, n_elements, BLOCK=_BLEND_BLOCK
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
            _tanh_gate_blend_bwd_kernel[(triton.cdiv(n_elements, _BLEND_BLOCK),)](
                hidden_c,
                message_c,
                forget_c,
                msg_logits_c,
                grad_out.contiguous(),
                dh,
                dmsg,
                df,
                dm,
                n_elements,
                BLOCK=_BLEND_BLOCK,
            )
        return (
            dh if ctx.needs_input_grad[0] else None,
            dmsg if ctx.needs_input_grad[1] else None,
            df if ctx.needs_input_grad[2] else None,
            dm if ctx.needs_input_grad[3] else None,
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
) -> torch.Tensor:
    """Fused zero-copy attention residual + ``Inkling2RMSNorm`` + cast returning contiguous ``[num_q, *lead, H]``."""
    if not torch.is_grad_enabled():
        out, _, _ = _run_attention_residual_blocks_rms_norm_fwd(
            partial_block_states,
            queries,
            norm_weights,
            float(eps),
            float(norm_eps),
            out_dtype,
            blocks,
            save_stats=False,
        )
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
                            skip_box: list[torch.Tensor | None] = [
                                torch.zeros(1, hidden, device=device, dtype=block_dtype)
                            ]
                            out_rn_skip = fused_attention_residual_blocks_rms_norm(
                                partial, queries_f, norm_w, eps, eps, block_dtype, *blks, skip_dxp_box=skip_box
                            )
                            torch.autograd.grad(out_rn_skip.sum(), rn_targets)
                            accum_box2: list[list[torch.Tensor | None] | None] = [
                                [torch.zeros(1, hidden, device=device, dtype=block_dtype) for _ in range(n_blk)]
                            ]
                            skip_box2: list[torch.Tensor | None] = [
                                torch.zeros(1, hidden, device=device, dtype=block_dtype)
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
