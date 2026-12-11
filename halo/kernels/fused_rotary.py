"""Bit-exact single-pass Triton rotary embedding with fused ``[B, S, H, D] -> [B, H, S, D]`` layout.

Matches eager ``(x * cos.unsqueeze(2)) + (rotate_half(x) * sin.unsqueeze(2))`` bit-for-bit in forward and backward.
A 2-D ``(token, head_tile)`` grid loads ``cos/sin`` once per tile and processes small head tiles in parallel."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_MAX_HEAD_DIM = 512
_HEADS_PER_CTA = 4
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


def supports_fused_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    """Whether ``(x, cos, sin)`` qualifies for the bit-exact Triton rotary kernel."""
    if not (x.is_cuda and cos.is_cuda and sin.is_cuda):
        return False
    if x.ndim != 4 or cos.ndim != 3 or sin.ndim != 3:
        return False
    head_dim = x.shape[-1]
    if head_dim < 2 or head_dim > _MAX_HEAD_DIM or head_dim % 2 != 0:
        return False
    if cos.shape != sin.shape or cos.shape[-1] != head_dim or cos.shape[1] != x.shape[1]:
        return False
    if cos.shape[0] not in (1, x.shape[0]):
        return False
    if x.dtype not in _SUPPORTED_DTYPES or cos.dtype != x.dtype or sin.dtype != x.dtype:
        return False
    if x.stride(-1) != 1 or cos.stride(-1) != 1 or sin.stride(-1) != 1 or cos.stride() != sin.stride():
        return False
    return not cos.requires_grad and not sin.requires_grad


def _tile_shape(head_dim: int) -> tuple[int, int, int]:
    """``(half_dim, block_half, num_warps)`` for 2-D head-tiled rotary."""
    half_dim = head_dim // 2
    block_half = triton.next_power_of_2(half_dim)
    num_warps = 4 if block_half >= 128 else (2 if block_half >= 64 else 1)
    return half_dim, block_half, num_warps


@triton.jit
def _mul_rn(a, b):
    """Non-contracting IEEE fp32 multiply matching PyTorch's CUDA elementwise kernel without FMA fusion."""
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _add_rn(a, b):
    """Non-contracting IEEE fp32 add matching PyTorch's CUDA elementwise kernel without FMA fusion."""
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _rotary_apply_row(
    x_ptr,
    out_ptr,
    x_row,
    o_row,
    c1,
    c2,
    s1,
    s2,
    cols,
    col_mask,
    HALF_DIM: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    ALIGNED: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    out_ty = out_ptr.dtype.element_ty
    if ALIGNED:
        x_row = tl.multiple_of(x_row, 8)
        o_row = tl.multiple_of(o_row, 8)
    if EVEN_HALF:
        x1 = tl.load(x_ptr + x_row + cols).to(tl.float32)
        x2 = tl.load(x_ptr + x_row + HALF_DIM + cols).to(tl.float32)
    else:
        x1 = tl.load(x_ptr + x_row + cols, mask=col_mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x_row + HALF_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)

    # Non-contracting mul.rn.f32 / add.rn.f32 prevents ptxas from fusing mul+add into fma.rn.bf16/f16, preserving
    # bit-for-bit parity with eager (x * cos) + (rotate_half(x) * sin).
    if BACKWARD:
        p1 = _mul_rn(x1, c1).to(out_ty)
        q1 = _mul_rn(x2, s2).to(out_ty)
        o1 = _add_rn(p1.to(tl.float32), q1.to(tl.float32)).to(out_ty)
        p2 = _mul_rn(x2, c2).to(out_ty)
        q2 = (-_mul_rn(x1, s1)).to(out_ty)
        o2 = _add_rn(p2.to(tl.float32), q2.to(tl.float32)).to(out_ty)
    else:
        p1 = _mul_rn(x1, c1).to(out_ty)
        q1 = _mul_rn(-x2, s1).to(out_ty)
        o1 = _add_rn(p1.to(tl.float32), q1.to(tl.float32)).to(out_ty)
        p2 = _mul_rn(x2, c2).to(out_ty)
        q2 = _mul_rn(x1, s2).to(out_ty)
        o2 = _add_rn(p2.to(tl.float32), q2.to(tl.float32)).to(out_ty)

    if EVEN_HALF:
        tl.store(out_ptr + o_row + cols, o1)
        tl.store(out_ptr + o_row + HALF_DIM + cols, o2)
    else:
        tl.store(out_ptr + o_row + cols, o1, mask=col_mask)
        tl.store(out_ptr + o_row + HALF_DIM + cols, o2, mask=col_mask)


@triton.jit
def _rotary_head_range(
    x_ptr,
    out_ptr,
    x_tok_off,
    o_tok_off,
    x_sh,
    o_sh,
    h_start,
    h_end,
    c1,
    c2,
    s1,
    s2,
    cols,
    col_mask,
    HALF_DIM: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    ALIGNED: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    for h in range(h_start, h_end):
        h_i64 = h.to(tl.int64)
        _rotary_apply_row(
            x_ptr,
            out_ptr,
            x_tok_off + h_i64 * x_sh,
            o_tok_off + h_i64 * o_sh,
            c1,
            c2,
            s1,
            s2,
            cols,
            col_mask,
            HALF_DIM=HALF_DIM,
            EVEN_HALF=EVEN_HALF,
            ALIGNED=ALIGNED,
            BACKWARD=BACKWARD,
        )


@triton.jit
def _rotary_gh_head_range(
    x_ptr,
    out_ptr,
    x_tok_off,
    o_tok_off,
    x_skv,
    x_sg,
    o_skv,
    o_sg,
    h_start,
    h_end,
    group,
    c1,
    c2,
    s1,
    s2,
    cols,
    col_mask,
    HALF_DIM: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    ALIGNED: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    for h in range(h_start, h_end):
        kv_h = (h // group).to(tl.int64)
        g = (h - (h // group) * group).to(tl.int64)
        _rotary_apply_row(
            x_ptr,
            out_ptr,
            x_tok_off + kv_h * x_skv + g * x_sg,
            o_tok_off + kv_h * o_skv + g * o_sg,
            c1,
            c2,
            s1,
            s2,
            cols,
            col_mask,
            HALF_DIM=HALF_DIM,
            EVEN_HALF=EVEN_HALF,
            ALIGNED=ALIGNED,
            BACKWARD=BACKWARD,
        )


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "num_heads",
        "x_sb",
        "x_ss",
        "x_sh",
        "o_sb",
        "o_ss",
        "o_sh",
        "cs_sb",
        "cs_ss",
    ]
)
def _rotary_exact_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    seq_len,
    num_heads,
    x_sb,
    x_ss,
    x_sh,
    o_sb,
    o_ss,
    o_sh,
    cs_sb,
    cs_ss,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    ALIGNED: tl.constexpr,
    COS_B_IS_ONE: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    s = tok % seq_len
    b = tok // seq_len
    cols = tl.arange(0, BLOCK_HALF)
    col_mask = cols < HALF_DIM

    cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
    if ALIGNED:
        cs_off = tl.multiple_of(cs_off, 8)
    if EVEN_HALF:
        c1 = tl.load(cos_ptr + cs_off + cols).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off + cols).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
    else:
        c1 = tl.load(cos_ptr + cs_off + cols, mask=col_mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off + HALF_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off + cols, mask=col_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off + HALF_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)

    h_start = tile * HEADS_PER_CTA
    h_end = tl.minimum(h_start + HEADS_PER_CTA, num_heads)
    _rotary_head_range(
        x_ptr,
        out_ptr,
        b * x_sb + s * x_ss,
        b * o_sb + s * o_ss,
        x_sh,
        o_sh,
        h_start,
        h_end,
        c1,
        c2,
        s1,
        s2,
        cols,
        col_mask,
        HALF_DIM=HALF_DIM,
        EVEN_HALF=EVEN_HALF,
        ALIGNED=ALIGNED,
        BACKWARD=BACKWARD,
    )


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "q_heads",
        "k_heads",
        "q_tiles",
        "q_sb",
        "q_ss",
        "q_sh",
        "oq_sb",
        "oq_ss",
        "oq_sh",
        "k_sb",
        "k_ss",
        "k_sh",
        "ok_sb",
        "ok_ss",
        "ok_sh",
        "cs_sb",
        "cs_ss",
    ]
)
def _rotary_qk_exact_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    seq_len,
    q_heads,
    k_heads,
    q_tiles,
    q_sb,
    q_ss,
    q_sh,
    oq_sb,
    oq_ss,
    oq_sh,
    k_sb,
    k_ss,
    k_sh,
    ok_sb,
    ok_ss,
    ok_sh,
    cs_sb,
    cs_ss,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    ALIGNED: tl.constexpr,
    COS_B_IS_ONE: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    s = tok % seq_len
    b = tok // seq_len
    cols = tl.arange(0, BLOCK_HALF)
    col_mask = cols < HALF_DIM

    cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
    if ALIGNED:
        cs_off = tl.multiple_of(cs_off, 8)
    if EVEN_HALF:
        c1 = tl.load(cos_ptr + cs_off + cols).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off + cols).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
    else:
        c1 = tl.load(cos_ptr + cs_off + cols, mask=col_mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off + HALF_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off + cols, mask=col_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off + HALF_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)

    if tile < q_tiles:
        h_start = tile * HEADS_PER_CTA
        h_end = tl.minimum(h_start + HEADS_PER_CTA, q_heads)
        _rotary_head_range(
            q_ptr,
            oq_ptr,
            b * q_sb + s * q_ss,
            b * oq_sb + s * oq_ss,
            q_sh,
            oq_sh,
            h_start,
            h_end,
            c1,
            c2,
            s1,
            s2,
            cols,
            col_mask,
            HALF_DIM=HALF_DIM,
            EVEN_HALF=EVEN_HALF,
            ALIGNED=ALIGNED,
            BACKWARD=BACKWARD,
        )
    else:
        h_start = (tile - q_tiles) * HEADS_PER_CTA
        h_end = tl.minimum(h_start + HEADS_PER_CTA, k_heads)
        _rotary_head_range(
            k_ptr,
            ok_ptr,
            b * k_sb + s * k_ss,
            b * ok_sb + s * ok_ss,
            k_sh,
            ok_sh,
            h_start,
            h_end,
            c1,
            c2,
            s1,
            s2,
            cols,
            col_mask,
            HALF_DIM=HALF_DIM,
            EVEN_HALF=EVEN_HALF,
            ALIGNED=ALIGNED,
            BACKWARD=BACKWARD,
        )


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "kv_heads",
        "group",
        "q_tiles",
        "q_sb",
        "q_ss",
        "q_skv",
        "q_sg",
        "oq_sb",
        "oq_ss",
        "oq_skv",
        "oq_sg",
        "k_sb",
        "k_ss",
        "k_sh",
        "ok_sb",
        "ok_ss",
        "ok_sh",
        "cs_sb",
        "cs_ss",
    ]
)
def _rotary_qk_gh_exact_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    seq_len,
    kv_heads,
    group,
    q_tiles,
    q_sb,
    q_ss,
    q_skv,
    q_sg,
    oq_sb,
    oq_ss,
    oq_skv,
    oq_sg,
    k_sb,
    k_ss,
    k_sh,
    ok_sb,
    ok_ss,
    ok_sh,
    cs_sb,
    cs_ss,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    ALIGNED: tl.constexpr,
    COS_B_IS_ONE: tl.constexpr,
    BACKWARD: tl.constexpr,
    RUN_Q: tl.constexpr,
    RUN_K: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    s = tok % seq_len
    b = tok // seq_len
    cols = tl.arange(0, BLOCK_HALF)
    col_mask = cols < HALF_DIM

    cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
    if ALIGNED:
        cs_off = tl.multiple_of(cs_off, 8)
    if EVEN_HALF:
        c1 = tl.load(cos_ptr + cs_off + cols).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off + cols).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
    else:
        c1 = tl.load(cos_ptr + cs_off + cols, mask=col_mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off + HALF_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off + cols, mask=col_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off + HALF_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)

    if RUN_Q and tile < q_tiles:
        h_start = tile * HEADS_PER_CTA
        h_end = tl.minimum(h_start + HEADS_PER_CTA, kv_heads * group)
        _rotary_gh_head_range(
            q_ptr,
            oq_ptr,
            b * q_sb + s * q_ss,
            b * oq_sb + s * oq_ss,
            q_skv,
            q_sg,
            oq_skv,
            oq_sg,
            h_start,
            h_end,
            group,
            c1,
            c2,
            s1,
            s2,
            cols,
            col_mask,
            HALF_DIM=HALF_DIM,
            EVEN_HALF=EVEN_HALF,
            ALIGNED=ALIGNED,
            BACKWARD=BACKWARD,
        )
    elif RUN_K:
        h_start = (tile - q_tiles) * HEADS_PER_CTA
        h_end = tl.minimum(h_start + HEADS_PER_CTA, kv_heads)
        _rotary_head_range(
            k_ptr,
            ok_ptr,
            b * k_sb + s * k_ss,
            b * ok_sb + s * ok_ss,
            k_sh,
            ok_sh,
            h_start,
            h_end,
            c1,
            c2,
            s1,
            s2,
            cols,
            col_mask,
            HALF_DIM=HALF_DIM,
            EVEN_HALF=EVEN_HALF,
            ALIGNED=ALIGNED,
            BACKWARD=BACKWARD,
        )


def _launch_rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out: torch.Tensor,
    *,
    x_strides_bsh: tuple[int, int, int],
    o_strides_bsh: tuple[int, int, int],
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    backward: bool,
) -> None:
    n_tokens = batch * seq_len
    if n_tokens == 0 or num_heads == 0:
        return
    half_dim, block_half, num_warps = _tile_shape(head_dim)
    cs_sb, cs_ss = cos.stride(0), cos.stride(1)
    aligned = (
        half_dim % 8 == 0
        and x_strides_bsh[0] % 8 == 0
        and x_strides_bsh[1] % 8 == 0
        and x_strides_bsh[2] % 8 == 0
        and o_strides_bsh[0] % 8 == 0
        and o_strides_bsh[1] % 8 == 0
        and o_strides_bsh[2] % 8 == 0
        and cs_sb % 8 == 0
        and cs_ss % 8 == 0
    )
    dev_idx = x.device.index if x.is_cuda and x.device.index is not None else -1
    cos_b_is_one = cos.shape[0] == 1
    even_half = half_dim == block_half
    n_tiles = (num_heads + _HEADS_PER_CTA - 1) // _HEADS_PER_CTA
    cache_key = (
        "g4_rotary",
        dev_idx,
        x.dtype,
        cos.dtype,
        sin.dtype,
        out.dtype,
        half_dim,
        block_half,
        _HEADS_PER_CTA,
        even_half,
        aligned,
        cos_b_is_one,
        backward,
        num_warps,
    )
    ptr_align = ((x.data_ptr() | cos.data_ptr() | sin.data_ptr() | out.data_ptr()) & 15) | (
        max(x_strides_bsh[0], o_strides_bsh[0], cs_sb) >> 31
    )
    runtime_args = (
        x,
        cos,
        sin,
        out,
        seq_len,
        num_heads,
        x_strides_bsh[0],
        x_strides_bsh[1],
        x_strides_bsh[2],
        o_strides_bsh[0],
        o_strides_bsh[1],
        o_strides_bsh[2],
        cs_sb,
        cs_ss,
    )
    if not try_direct_launch(_rotary_exact_kernel, n_tokens, n_tiles, 1, cache_key, dev_idx, ptr_align, runtime_args):
        launch_triton_kernel(
            _rotary_exact_kernel,
            (n_tokens, n_tiles),
            cache_key,
            dev_idx,
            ptr_align,
            runtime_args,
            {
                "HALF_DIM": half_dim,
                "BLOCK_HALF": block_half,
                "HEADS_PER_CTA": _HEADS_PER_CTA,
                "EVEN_HALF": even_half,
                "ALIGNED": aligned,
                "COS_B_IS_ONE": cos_b_is_one,
                "BACKWARD": backward,
                "num_warps": num_warps,
            },
        )


def _launch_rotary_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    oq: torch.Tensor,
    ok: torch.Tensor,
    *,
    q_strides_bsh: tuple[int, int, int],
    oq_strides_bsh: tuple[int, int, int],
    k_strides_bsh: tuple[int, int, int],
    ok_strides_bsh: tuple[int, int, int],
    batch: int,
    seq_len: int,
    q_heads: int,
    k_heads: int,
    head_dim: int,
    backward: bool,
) -> None:
    n_tokens = batch * seq_len
    if n_tokens == 0:
        return
    half_dim, block_half, num_warps = _tile_shape(head_dim)
    cs_sb, cs_ss = cos.stride(0), cos.stride(1)
    aligned = (
        half_dim % 8 == 0
        and q_strides_bsh[0] % 8 == 0
        and q_strides_bsh[1] % 8 == 0
        and q_strides_bsh[2] % 8 == 0
        and oq_strides_bsh[0] % 8 == 0
        and oq_strides_bsh[1] % 8 == 0
        and oq_strides_bsh[2] % 8 == 0
        and k_strides_bsh[0] % 8 == 0
        and k_strides_bsh[1] % 8 == 0
        and k_strides_bsh[2] % 8 == 0
        and ok_strides_bsh[0] % 8 == 0
        and ok_strides_bsh[1] % 8 == 0
        and ok_strides_bsh[2] % 8 == 0
        and cs_sb % 8 == 0
        and cs_ss % 8 == 0
    )
    dev_idx = q.device.index if q.is_cuda and q.device.index is not None else -1
    cos_b_is_one = cos.shape[0] == 1
    even_half = half_dim == block_half
    q_tiles = (q_heads + _HEADS_PER_CTA - 1) // _HEADS_PER_CTA
    k_tiles = (k_heads + _HEADS_PER_CTA - 1) // _HEADS_PER_CTA
    total_tiles = q_tiles + k_tiles
    if total_tiles == 0:
        return
    cache_key = (
        "g4_rotary_qk",
        dev_idx,
        q.dtype,
        k.dtype,
        cos.dtype,
        sin.dtype,
        oq.dtype,
        ok.dtype,
        half_dim,
        block_half,
        _HEADS_PER_CTA,
        even_half,
        aligned,
        cos_b_is_one,
        backward,
        num_warps,
    )
    ptr_align = (
        (q.data_ptr() | k.data_ptr() | cos.data_ptr() | sin.data_ptr() | oq.data_ptr() | ok.data_ptr()) & 15
    ) | (max(q_strides_bsh[0], oq_strides_bsh[0], k_strides_bsh[0], ok_strides_bsh[0], cs_sb) >> 31)
    runtime_args = (
        q,
        k,
        cos,
        sin,
        oq,
        ok,
        seq_len,
        q_heads,
        k_heads,
        q_tiles,
        q_strides_bsh[0],
        q_strides_bsh[1],
        q_strides_bsh[2],
        oq_strides_bsh[0],
        oq_strides_bsh[1],
        oq_strides_bsh[2],
        k_strides_bsh[0],
        k_strides_bsh[1],
        k_strides_bsh[2],
        ok_strides_bsh[0],
        ok_strides_bsh[1],
        ok_strides_bsh[2],
        cs_sb,
        cs_ss,
    )
    if not try_direct_launch(
        _rotary_qk_exact_kernel, n_tokens, total_tiles, 1, cache_key, dev_idx, ptr_align, runtime_args
    ):
        launch_triton_kernel(
            _rotary_qk_exact_kernel,
            (n_tokens, total_tiles),
            cache_key,
            dev_idx,
            ptr_align,
            runtime_args,
            {
                "HALF_DIM": half_dim,
                "BLOCK_HALF": block_half,
                "HEADS_PER_CTA": _HEADS_PER_CTA,
                "EVEN_HALF": even_half,
                "ALIGNED": aligned,
                "COS_B_IS_ONE": cos_b_is_one,
                "BACKWARD": backward,
                "num_warps": num_warps,
            },
        )


def _launch_rotary_qk_gh(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    oq: torch.Tensor,
    ok: torch.Tensor,
    *,
    q_strides_bskg: tuple[int, int, int, int],
    oq_strides_bskg: tuple[int, int, int, int],
    k_strides_bsh: tuple[int, int, int],
    ok_strides_bsh: tuple[int, int, int],
    batch: int,
    seq_len: int,
    kv_heads: int,
    group: int,
    head_dim: int,
    backward: bool,
    run_q: bool = True,
    run_k: bool = True,
) -> None:
    n_tokens = batch * seq_len
    if n_tokens == 0:
        return
    half_dim, block_half, num_warps = _tile_shape(head_dim)
    cs_sb, cs_ss = cos.stride(0), cos.stride(1)
    aligned = (
        half_dim % 8 == 0
        and cs_sb % 8 == 0
        and cs_ss % 8 == 0
        and (not run_q or all(st % 8 == 0 for st in (*q_strides_bskg, *oq_strides_bskg)))
        and (not run_k or all(st % 8 == 0 for st in (*k_strides_bsh, *ok_strides_bsh)))
    )
    dev_idx = q.device.index if q.is_cuda and q.device.index is not None else -1
    cos_b_is_one = cos.shape[0] == 1
    even_half = half_dim == block_half
    q_tiles = (kv_heads * group + _HEADS_PER_CTA - 1) // _HEADS_PER_CTA if run_q else 0
    k_tiles = (kv_heads + _HEADS_PER_CTA - 1) // _HEADS_PER_CTA if run_k else 0
    total_tiles = q_tiles + k_tiles
    if total_tiles == 0:
        return
    cache_key = (
        "g4_rotary_qk_gh",
        dev_idx,
        q.dtype,
        k.dtype,
        cos.dtype,
        sin.dtype,
        oq.dtype,
        ok.dtype,
        half_dim,
        block_half,
        _HEADS_PER_CTA,
        even_half,
        aligned,
        cos_b_is_one,
        backward,
        run_q,
        run_k,
        num_warps,
    )
    ptr_align = (
        (q.data_ptr() | k.data_ptr() | cos.data_ptr() | sin.data_ptr() | oq.data_ptr() | ok.data_ptr()) & 15
    ) | (max(q_strides_bskg[0], oq_strides_bskg[0], k_strides_bsh[0], ok_strides_bsh[0], cs_sb) >> 31)
    runtime_args = (
        q,
        k,
        cos,
        sin,
        oq,
        ok,
        seq_len,
        kv_heads,
        group,
        q_tiles,
        q_strides_bskg[0],
        q_strides_bskg[1],
        q_strides_bskg[2],
        q_strides_bskg[3],
        oq_strides_bskg[0],
        oq_strides_bskg[1],
        oq_strides_bskg[2],
        oq_strides_bskg[3],
        k_strides_bsh[0],
        k_strides_bsh[1],
        k_strides_bsh[2],
        ok_strides_bsh[0],
        ok_strides_bsh[1],
        ok_strides_bsh[2],
        cs_sb,
        cs_ss,
    )
    if not try_direct_launch(
        _rotary_qk_gh_exact_kernel, n_tokens, total_tiles, 1, cache_key, dev_idx, ptr_align, runtime_args
    ):
        launch_triton_kernel(
            _rotary_qk_gh_exact_kernel,
            (n_tokens, total_tiles),
            cache_key,
            dev_idx,
            ptr_align,
            runtime_args,
            {
                "HALF_DIM": half_dim,
                "BLOCK_HALF": block_half,
                "HEADS_PER_CTA": _HEADS_PER_CTA,
                "EVEN_HALF": even_half,
                "ALIGNED": aligned,
                "COS_B_IS_ONE": cos_b_is_one,
                "BACKWARD": backward,
                "RUN_Q": run_q,
                "RUN_K": run_k,
                "num_warps": num_warps,
            },
        )


class _FusedRotaryBSHDToBHSD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, seq_len, num_heads, head_dim = x.shape
        out = torch.empty((batch, num_heads, seq_len, head_dim), dtype=x.dtype, device=x.device)
        _launch_rotary(
            x,
            cos,
            sin,
            out,
            x_strides_bsh=(x.stride(0), x.stride(1), x.stride(2)),
            o_strides_bsh=(out.stride(0), out.stride(2), out.stride(1)),
            batch=batch,
            seq_len=seq_len,
            num_heads=num_heads,
            head_dim=head_dim,
            backward=False,
        )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(cos, sin)
            ctx.x_dtype = x.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (cos, sin) = ctx.saved_tensors
        if dy.dtype != ctx.x_dtype:
            dy = dy.to(ctx.x_dtype)
        if dy.stride(-1) != 1:
            dy = dy.contiguous()
        batch, num_heads, seq_len, head_dim = dy.shape
        dx = torch.empty((batch, seq_len, num_heads, head_dim), dtype=ctx.x_dtype, device=dy.device)
        _launch_rotary(
            dy,
            cos,
            sin,
            dx,
            x_strides_bsh=(dy.stride(0), dy.stride(2), dy.stride(1)),
            o_strides_bsh=(dx.stride(0), dx.stride(1), dx.stride(2)),
            batch=batch,
            seq_len=seq_len,
            num_heads=num_heads,
            head_dim=head_dim,
            backward=True,
        )
        return dx, None, None


class _FusedRotaryQKBSHDToBHSD(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        contiguous_bshd: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, q_heads, head_dim = q.shape
        k_heads = k.shape[2]
        if contiguous_bshd:
            oq_buf = torch.empty((batch, seq_len, q_heads, head_dim), dtype=q.dtype, device=q.device)
            ok_buf = torch.empty((batch, seq_len, k_heads, head_dim), dtype=k.dtype, device=k.device)
            oq_strides = (oq_buf.stride(0), oq_buf.stride(1), oq_buf.stride(2))
            ok_strides = (ok_buf.stride(0), ok_buf.stride(1), ok_buf.stride(2))
            oq = oq_buf.transpose(1, 2)
            ok = ok_buf.transpose(1, 2)
        else:
            oq = torch.empty((batch, q_heads, seq_len, head_dim), dtype=q.dtype, device=q.device)
            ok = torch.empty((batch, k_heads, seq_len, head_dim), dtype=k.dtype, device=k.device)
            oq_buf, ok_buf = oq, ok
            oq_strides = (oq.stride(0), oq.stride(2), oq.stride(1))
            ok_strides = (ok.stride(0), ok.stride(2), ok.stride(1))
        _launch_rotary_qk(
            q,
            k,
            cos,
            sin,
            oq_buf,
            ok_buf,
            q_strides_bsh=(q.stride(0), q.stride(1), q.stride(2)),
            oq_strides_bsh=oq_strides,
            k_strides_bsh=(k.stride(0), k.stride(1), k.stride(2)),
            ok_strides_bsh=ok_strides,
            batch=batch,
            seq_len=seq_len,
            q_heads=q_heads,
            k_heads=k_heads,
            head_dim=head_dim,
            backward=False,
        )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(cos, sin)
            ctx.q_dtype = q.dtype
            ctx.k_dtype = k.dtype
        return oq, ok

    @staticmethod
    @once_differentiable
    def backward(ctx, dq_out: torch.Tensor | None, dk_out: torch.Tensor | None):
        needs_q = ctx.needs_input_grad[0] and dq_out is not None
        needs_k = ctx.needs_input_grad[1] and dk_out is not None
        if not needs_q and not needs_k:
            return None, None, None, None, None
        (cos, sin) = ctx.saved_tensors
        if needs_q:
            if dq_out.dtype != ctx.q_dtype:
                dq_out = dq_out.to(ctx.q_dtype)
            if dq_out.stride(-1) != 1:
                dq_out = dq_out.contiguous()
        if needs_k:
            if dk_out.dtype != ctx.k_dtype:
                dk_out = dk_out.to(ctx.k_dtype)
            if dk_out.stride(-1) != 1:
                dk_out = dk_out.contiguous()
        if needs_q and needs_k:
            batch, q_heads, seq_len, head_dim = dq_out.shape
            k_heads = dk_out.shape[1]
            dq = torch.empty((batch, seq_len, q_heads, head_dim), dtype=ctx.q_dtype, device=dq_out.device)
            dk = torch.empty((batch, seq_len, k_heads, head_dim), dtype=ctx.k_dtype, device=dk_out.device)
            _launch_rotary_qk(
                dq_out,
                dk_out,
                cos,
                sin,
                dq,
                dk,
                q_strides_bsh=(dq_out.stride(0), dq_out.stride(2), dq_out.stride(1)),
                oq_strides_bsh=(dq.stride(0), dq.stride(1), dq.stride(2)),
                k_strides_bsh=(dk_out.stride(0), dk_out.stride(2), dk_out.stride(1)),
                ok_strides_bsh=(dk.stride(0), dk.stride(1), dk.stride(2)),
                batch=batch,
                seq_len=seq_len,
                q_heads=q_heads,
                k_heads=k_heads,
                head_dim=head_dim,
                backward=True,
            )
            return dq, dk, None, None, None
        dq = None
        dk = None
        if needs_q:
            batch, q_heads, seq_len, head_dim = dq_out.shape
            dq = torch.empty((batch, seq_len, q_heads, head_dim), dtype=ctx.q_dtype, device=dq_out.device)
            _launch_rotary(
                dq_out,
                cos,
                sin,
                dq,
                x_strides_bsh=(dq_out.stride(0), dq_out.stride(2), dq_out.stride(1)),
                o_strides_bsh=(dq.stride(0), dq.stride(1), dq.stride(2)),
                batch=batch,
                seq_len=seq_len,
                num_heads=q_heads,
                head_dim=head_dim,
                backward=True,
            )
        if needs_k:
            batch, k_heads, seq_len, head_dim = dk_out.shape
            dk = torch.empty((batch, seq_len, k_heads, head_dim), dtype=ctx.k_dtype, device=dk_out.device)
            _launch_rotary(
                dk_out,
                cos,
                sin,
                dk,
                x_strides_bsh=(dk_out.stride(0), dk_out.stride(2), dk_out.stride(1)),
                o_strides_bsh=(dk.stride(0), dk.stride(1), dk.stride(2)),
                batch=batch,
                seq_len=seq_len,
                num_heads=k_heads,
                head_dim=head_dim,
                backward=True,
            )
        return dq, dk, None, None, None


class _FusedRotaryQKBSHDToGHBHSD(torch.autograd.Function):
    """Bit-exact joint Q+K RoPE writing Q directly in ``[B, H_kv, S, group, D]`` for zero-copy tiled GQA."""

    @staticmethod
    def forward(
        ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, q_heads, head_dim = q.shape
        kv_heads = k.shape[2]
        group = q_heads // kv_heads
        oq_gh = torch.empty((batch, kv_heads, seq_len, group, head_dim), dtype=q.dtype, device=q.device)
        ok = torch.empty((batch, kv_heads, seq_len, head_dim), dtype=k.dtype, device=k.device)
        _launch_rotary_qk_gh(
            q,
            k,
            cos,
            sin,
            oq_gh,
            ok,
            q_strides_bskg=(q.stride(0), q.stride(1), group * q.stride(2), q.stride(2)),
            oq_strides_bskg=(oq_gh.stride(0), oq_gh.stride(2), oq_gh.stride(1), oq_gh.stride(3)),
            k_strides_bsh=(k.stride(0), k.stride(1), k.stride(2)),
            ok_strides_bsh=(ok.stride(0), ok.stride(2), ok.stride(1)),
            batch=batch,
            seq_len=seq_len,
            kv_heads=kv_heads,
            group=group,
            head_dim=head_dim,
            backward=False,
        )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(cos, sin)
            ctx.q_dtype = q.dtype
            ctx.k_dtype = k.dtype
        return oq_gh, ok

    @staticmethod
    @once_differentiable
    def backward(ctx, dq_gh: torch.Tensor | None, dk_out: torch.Tensor | None):
        needs_q = ctx.needs_input_grad[0] and dq_gh is not None
        needs_k = ctx.needs_input_grad[1] and dk_out is not None
        if not needs_q and not needs_k:
            return None, None, None, None
        (cos, sin) = ctx.saved_tensors
        if needs_q:
            if dq_gh.dtype != ctx.q_dtype:
                dq_gh = dq_gh.to(ctx.q_dtype)
            if dq_gh.stride(-1) != 1:
                dq_gh = dq_gh.contiguous()
        if needs_k:
            if dk_out.dtype != ctx.k_dtype:
                dk_out = dk_out.to(ctx.k_dtype)
            if dk_out.stride(-1) != 1:
                dk_out = dk_out.contiguous()
        if needs_q:
            batch, kv_heads, seq_len, group, head_dim = dq_gh.shape
            dq = torch.empty((batch, seq_len, kv_heads * group, head_dim), dtype=ctx.q_dtype, device=dq_gh.device)
            q_strides = (dq_gh.stride(0), dq_gh.stride(2), dq_gh.stride(1), dq_gh.stride(3))
            oq_strides = (dq.stride(0), dq.stride(1), group * dq.stride(2), dq.stride(2))
        else:
            batch, kv_heads, seq_len, head_dim = dk_out.shape
            group = 1
            dq = None
            q_strides = (0, 0, 0, 0)
            oq_strides = (0, 0, 0, 0)
        if needs_k:
            dk = torch.empty((batch, seq_len, kv_heads, head_dim), dtype=ctx.k_dtype, device=dk_out.device)
            k_strides = (dk_out.stride(0), dk_out.stride(2), dk_out.stride(1))
            ok_strides = (dk.stride(0), dk.stride(1), dk.stride(2))
        else:
            dk = None
            k_strides = (0, 0, 0)
            ok_strides = (0, 0, 0)
        dummy_q = dq_gh if needs_q else dk_out
        dummy_oq = dq if needs_q else dk
        dummy_k = dk_out if needs_k else dq_gh
        dummy_ok = dk if needs_k else dq
        _launch_rotary_qk_gh(
            dummy_q,
            dummy_k,
            cos,
            sin,
            dummy_oq,
            dummy_ok,
            q_strides_bskg=q_strides,
            oq_strides_bskg=oq_strides,
            k_strides_bsh=k_strides,
            ok_strides_bsh=ok_strides,
            batch=batch,
            seq_len=seq_len,
            kv_heads=kv_heads,
            group=group,
            head_dim=head_dim,
            backward=True,
            run_q=needs_q,
            run_k=needs_k,
        )
        return dq, dk, None, None


def _rotary_torch_bshd_to_bhsd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return ((x * cos.unsqueeze(2)) + (rot * sin.unsqueeze(2))).transpose(1, 2)


def fused_rotary_bshd_to_bhsd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Bit-exact rotary embedding on ``[B, S, H, D]`` returning contiguous ``[B, H, S, D]`` on CUDA."""
    if supports_fused_rotary(x, cos, sin):
        return _FusedRotaryBSHDToBHSD.apply(x, cos, sin)
    return _rotary_torch_bshd_to_bhsd(x, cos, sin)


def fused_rotary_qk_bshd_to_bhsd(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, contiguous_bshd: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact joint Q+K rotary embedding on ``[B, S, H, D]`` returning ``[B, H, S, D]`` views (backed by contiguous
    ``BHSD``, or contiguous ``BSHD`` when ``contiguous_bshd=True`` for FlashAttention 3/4)."""
    if (
        supports_fused_rotary(q, cos, sin)
        and supports_fused_rotary(k, cos, sin)
        and q.shape[:2] == k.shape[:2]
        and q.shape[-1] == k.shape[-1]
        and q.dtype == k.dtype
        and q.device == k.device
    ):
        return _FusedRotaryQKBSHDToBHSD.apply(q, k, cos, sin, contiguous_bshd)
    return fused_rotary_bshd_to_bhsd(q, cos, sin), fused_rotary_bshd_to_bhsd(k, cos, sin)


def fused_rotary_qk_bshd_to_gh_bhsd(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact joint Q+K rotary embedding returning Q in ``[B, H_kv, S, group, D]`` and K in ``[B, H_kv, S, D]``."""
    if (
        supports_fused_rotary(q, cos, sin)
        and supports_fused_rotary(k, cos, sin)
        and q.shape[:2] == k.shape[:2]
        and q.shape[-1] == k.shape[-1]
        and q.shape[2] % k.shape[2] == 0
        and q.dtype == k.dtype
        and q.device == k.device
    ):
        return _FusedRotaryQKBSHDToGHBHSD.apply(q, k, cos, sin)
    oq, ok = fused_rotary_qk_bshd_to_bhsd(q, k, cos, sin)
    batch, q_heads, seq_len, head_dim = oq.shape
    kv_heads = ok.shape[1]
    return oq.view(batch, kv_heads, q_heads // kv_heads, seq_len, head_dim).transpose(2, 3).contiguous(), ok


def warm_fused_rotary_kernels(
    head_dims: tuple[int, ...], *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile forward and backward Triton rotary kernels for ``head_dims`` at load so no rank compiles mid-step."""
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if dtype not in _SUPPORTED_DTYPES:
        return
    for head_dim in sorted(set(head_dims)):
        if head_dim < 2 or head_dim > _MAX_HEAD_DIM or head_dim % 2 != 0:
            continue
        for cos_b in (1, 2):
            q = torch.zeros((2, 4, 2, head_dim), dtype=dtype, device=device, requires_grad=True)
            k = torch.zeros((2, 4, 2, head_dim), dtype=dtype, device=device, requires_grad=True)
            cos = torch.ones((cos_b, 4, head_dim), dtype=dtype, device=device)
            sin = torch.zeros((cos_b, 4, head_dim), dtype=dtype, device=device)
            fused_rotary_bshd_to_bhsd(q, cos, sin).sum().backward()
            q2 = torch.zeros((2, 4, 2, head_dim), dtype=dtype, device=device, requires_grad=True)
            oq, ok = fused_rotary_qk_bshd_to_bhsd(q2, k, cos, sin)
            (oq.sum() + ok.sum()).backward()
            if head_dim > 256:
                q3 = torch.zeros((2, 4, 2, head_dim), dtype=dtype, device=device, requires_grad=True)
                k3 = torch.zeros((2, 4, 1, head_dim), dtype=dtype, device=device, requires_grad=True)
                oq_gh, ok3 = fused_rotary_qk_bshd_to_gh_bhsd(q3, k3, cos, sin)
                (oq_gh.sum() + ok3.sum()).backward()
