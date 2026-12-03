"""Exact-IEEE single-pass 2-D tiled Triton rotary and QK/V-norm kernels with fused ``[B, S, H, D] -> [B, H, S, D]``
layout.

Uses non-contracting PTX ``mul.rn.f32`` / ``add.rn.f32`` / ``sqrt.rn.f32`` / ``div.rn.f32`` to prevent ``ptxas`` from
fusing ``mul + add`` into ``fma.rn.bf16/f16`` and to match ``F.rms_norm``'s IEEE ``rstd``, eliminating separate
norm/``rotate_half``/transpose launches and copies."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_MAX_HEAD_DIM = 512
_BWD_MAX_CTAS = 264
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
    if x.stride(-1) != 1 or cos.stride(-1) != 1 or sin.stride(-1) != 1:
        return False
    return not cos.requires_grad and not sin.requires_grad


def supports_fused_qk_norm_rotary(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> bool:
    """Whether ``(x, weight, cos, sin)`` qualifies for fused exact-IEEE QK-norm + RoPE + transpose."""
    if not supports_fused_rotary(x, cos, sin):
        return False
    if not weight.is_cuda or weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        return False
    return weight.dtype == x.dtype and weight.stride(0) == 1


def supports_fused_rms_norm_transpose(x: torch.Tensor) -> bool:
    """Whether ``x`` qualifies for fused exact-IEEE weightless RMSNorm + ``[B, S, H, D] -> [B, H, S, D]`` transpose."""
    if not x.is_cuda or x.ndim != 4:
        return False
    head_dim = x.shape[-1]
    if head_dim < 2 or head_dim > _MAX_HEAD_DIM or head_dim % 2 != 0:
        return False
    return x.dtype in _SUPPORTED_DTYPES and x.stride(-1) == 1


def _tile_shape(head_dim: int) -> tuple[int, int, int, int]:
    """``(half_dim, block_half, block_m, num_warps)`` targeting ~1,024 elements per half per CTA."""
    half_dim = head_dim // 2
    block_half = triton.next_power_of_2(half_dim)
    block_m = 4 if block_half >= 256 else (8 if block_half >= 128 else 16)
    return half_dim, block_half, block_m, 4


def _full_tile_shape(head_dim: int) -> tuple[int, int, int]:
    """``(block_d, block_m, num_warps)`` for full-row weightless norm + transpose."""
    block_d = triton.next_power_of_2(head_dim)
    block_m = 4 if block_d >= 512 else (8 if block_d >= 256 else 16)
    return block_d, block_m, 4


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
def _sqrt_rn(a):
    """IEEE fp32 square root matching ``F.rms_norm``."""
    return tl.inline_asm_elementwise("sqrt.rn.f32 $0, $1;", "=r,r", [a], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _div_rn(a, b):
    """IEEE fp32 division matching ``F.rms_norm``'s ``1 / sqrt(var + eps)``."""
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit(
    do_not_specialize=[
        "n_rows",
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
    n_rows,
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
    BLOCK_M: tl.constexpr,
    COS_B_IS_ONE: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BLOCK_HALF)
    col_mask = cols < HALF_DIM
    mask = row_mask[:, None] & col_mask[None, :]

    s = rows % seq_len
    bh = rows // seq_len
    h = bh % num_heads
    b = bh // num_heads

    x_base = x_ptr + (b * x_sb + s * x_ss + h * x_sh)[:, None]
    x1 = tl.load(x_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
    c1 = tl.load(cos_ptr + cs_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cs_off[:, None] + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + cs_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + cs_off[:, None] + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    out_ty = out_ptr.dtype.element_ty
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

    o_base = out_ptr + (b * o_sb + s * o_ss + h * o_sh)[:, None]
    tl.store(o_base + cols[None, :], o1, mask=mask)
    tl.store(o_base + HALF_DIM + cols[None, :], o2, mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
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
        "eps",
    ]
)
def _qk_norm_rotary_exact_fwd_kernel(
    x_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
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
    eps,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    COS_B_IS_ONE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BLOCK_HALF)
    col_mask = cols < HALF_DIM
    mask = row_mask[:, None] & col_mask[None, :]

    s = rows % seq_len
    bh = rows // seq_len
    h = bh % num_heads
    b = bh // num_heads

    x_base = x_ptr + (b * x_sb + s * x_ss + h * x_sh)[:, None]
    x1 = tl.load(x_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    var = tl.sum(x1 * x1 + x2 * x2, axis=1) / HEAD_DIM
    rstd = _div_rn(tl.full((BLOCK_M,), 1.0, tl.float32), _sqrt_rn(_add_rn(var, eps)))
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)

    w1 = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + HALF_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)
    out_ty = out_ptr.dtype.element_ty
    n1 = _mul_rn(_mul_rn(x1, rstd[:, None]), w1[None, :]).to(out_ty).to(tl.float32)
    n2 = _mul_rn(_mul_rn(x2, rstd[:, None]), w2[None, :]).to(out_ty).to(tl.float32)

    cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
    c1 = tl.load(cos_ptr + cs_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cs_off[:, None] + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + cs_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + cs_off[:, None] + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    p1 = _mul_rn(n1, c1).to(out_ty)
    q1 = _mul_rn(-n2, s1).to(out_ty)
    o1 = _add_rn(p1.to(tl.float32), q1.to(tl.float32)).to(out_ty)
    p2 = _mul_rn(n2, c2).to(out_ty)
    q2 = _mul_rn(n1, s2).to(out_ty)
    o2 = _add_rn(p2.to(tl.float32), q2.to(tl.float32)).to(out_ty)

    o_base = out_ptr + (b * o_sb + s * o_ss + h * o_sh)[:, None]
    tl.store(o_base + cols[None, :], o1, mask=mask)
    tl.store(o_base + HALF_DIM + cols[None, :], o2, mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "rows_per_cta",
        "seq_len",
        "num_heads",
        "x_sb",
        "x_ss",
        "x_sh",
        "dy_sb",
        "dy_ss",
        "dy_sh",
        "dx_sb",
        "dx_ss",
        "dx_sh",
        "cs_sb",
        "cs_ss",
    ]
)
def _qk_norm_rotary_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    cos_ptr,
    sin_ptr,
    dx_ptr,
    dw_part_ptr,
    n_rows,
    rows_per_cta,
    seq_len,
    num_heads,
    x_sb,
    x_ss,
    x_sh,
    dy_sb,
    dy_ss,
    dy_sh,
    dx_sb,
    dx_ss,
    dx_sh,
    cs_sb,
    cs_ss,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    COS_B_IS_ONE: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    cta_id = tl.program_id(0).to(tl.int64)
    row_start = cta_id * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    if row_start >= row_end:
        if COMPUTE_DW:
            cols = tl.arange(0, BLOCK_HALF)
            col_mask = cols < HALF_DIM
            dw_base = dw_part_ptr + cta_id * HEAD_DIM
            zeros = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
            tl.store(dw_base + cols, zeros, mask=col_mask)
            tl.store(dw_base + HALF_DIM + cols, zeros, mask=col_mask)
        return

    cols = tl.arange(0, BLOCK_HALF)
    col_mask = cols < HALF_DIM
    w1 = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + HALF_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)
    dw1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    dw2_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    dy_ty = dy_ptr.dtype.element_ty

    for base_row in range(row_start, row_end, BLOCK_M):
        rows = base_row + tl.arange(0, BLOCK_M)
        row_mask = rows < row_end
        mask = row_mask[:, None] & col_mask[None, :]

        s = rows % seq_len
        bh = rows // seq_len
        h = bh % num_heads
        b = bh // num_heads

        dy_base = dy_ptr + (b * dy_sb + s * dy_ss + h * dy_sh)[:, None]
        dy1 = tl.load(dy_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dy_base + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)

        cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
        c1 = tl.load(cos_ptr + cs_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off[:, None] + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off[:, None] + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)

        p1 = _mul_rn(dy1, c1).to(dy_ty)
        q1 = _mul_rn(dy2, s2).to(dy_ty)
        dn1 = _add_rn(p1.to(tl.float32), q1.to(tl.float32)).to(dy_ty).to(tl.float32)
        p2 = _mul_rn(dy2, c2).to(dy_ty)
        q2 = (-_mul_rn(dy1, s1)).to(dy_ty)
        dn2 = _add_rn(p2.to(tl.float32), q2.to(tl.float32)).to(dy_ty).to(tl.float32)

        x_base = x_ptr + (b * x_sb + s * x_ss + h * x_sh)[:, None]
        x1 = tl.load(x_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)

        if COMPUTE_DW:
            dw1_acc += tl.sum(dn1 * (x1 * rstd[:, None]), axis=0)
            dw2_acc += tl.sum(dn2 * (x2 * rstd[:, None]), axis=0)

        if COMPUTE_DX:
            m1 = dn1 * w1[None, :]
            m2 = dn2 * w2[None, :]
            dot = tl.sum(m1 * x1 + m2 * x2, axis=1) * (rstd * rstd / HEAD_DIM)
            dx1 = rstd[:, None] * m1 - dot[:, None] * x1
            dx2 = rstd[:, None] * m2 - dot[:, None] * x2
            dx_base = dx_ptr + (b * dx_sb + s * dx_ss + h * dx_sh)[:, None]
            tl.store(dx_base + cols[None, :], dx1.to(dx_ptr.dtype.element_ty), mask=mask)
            tl.store(dx_base + HALF_DIM + cols[None, :], dx2.to(dx_ptr.dtype.element_ty), mask=mask)

    if COMPUTE_DW:
        dw_base = dw_part_ptr + cta_id * HEAD_DIM
        tl.store(dw_base + cols, dw1_acc, mask=col_mask)
        tl.store(dw_base + HALF_DIM + cols, dw2_acc, mask=col_mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "seq_len",
        "num_heads",
        "x_sb",
        "x_ss",
        "x_sh",
        "o_sb",
        "o_ss",
        "o_sh",
        "eps",
    ]
)
def _rms_norm_transpose_exact_fwd_kernel(
    x_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    seq_len,
    num_heads,
    x_sb,
    x_ss,
    x_sh,
    o_sb,
    o_ss,
    o_sh,
    eps,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < HEAD_DIM
    mask = row_mask[:, None] & col_mask[None, :]

    s = rows % seq_len
    bh = rows // seq_len
    h = bh % num_heads
    b = bh // num_heads

    x_base = x_ptr + (b * x_sb + s * x_ss + h * x_sh)[:, None]
    x = tl.load(x_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) / HEAD_DIM
    rstd = _div_rn(tl.full((BLOCK_M,), 1.0, tl.float32), _sqrt_rn(_add_rn(var, eps)))
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)

    out_ty = out_ptr.dtype.element_ty
    y = _mul_rn(x, rstd[:, None]).to(out_ty)
    o_base = out_ptr + (b * o_sb + s * o_ss + h * o_sh)[:, None]
    tl.store(o_base + cols[None, :], y, mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "seq_len",
        "num_heads",
        "x_sb",
        "x_ss",
        "x_sh",
        "dy_sb",
        "dy_ss",
        "dy_sh",
        "dx_sb",
        "dx_ss",
        "dx_sh",
    ]
)
def _rms_norm_transpose_bwd_kernel(
    dy_ptr,
    x_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    seq_len,
    num_heads,
    x_sb,
    x_ss,
    x_sh,
    dy_sb,
    dy_ss,
    dy_sh,
    dx_sb,
    dx_ss,
    dx_sh,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < HEAD_DIM
    mask = row_mask[:, None] & col_mask[None, :]

    s = rows % seq_len
    bh = rows // seq_len
    h = bh % num_heads
    b = bh // num_heads

    dy_base = dy_ptr + (b * dy_sb + s * dy_ss + h * dy_sh)[:, None]
    x_base = x_ptr + (b * x_sb + s * x_ss + h * x_sh)[:, None]
    dy = tl.load(dy_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)

    dot = tl.sum(dy * x, axis=1) * (rstd * rstd / HEAD_DIM)
    dx = rstd[:, None] * dy - dot[:, None] * x
    dx_base = dx_ptr + (b * dx_sb + s * dx_ss + h * dx_sh)[:, None]
    tl.store(dx_base + cols[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)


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
    n_rows = batch * num_heads * seq_len
    if n_rows == 0:
        return
    half_dim, block_half, block_m, num_warps = _tile_shape(head_dim)
    _rotary_exact_kernel[(triton.cdiv(n_rows, block_m),)](
        x,
        cos,
        sin,
        out,
        n_rows,
        seq_len,
        num_heads,
        x_strides_bsh[0],
        x_strides_bsh[1],
        x_strides_bsh[2],
        o_strides_bsh[0],
        o_strides_bsh[1],
        o_strides_bsh[2],
        cos.stride(0),
        cos.stride(1),
        HALF_DIM=half_dim,
        BLOCK_HALF=block_half,
        BLOCK_M=block_m,
        COS_B_IS_ONE=cos.shape[0] == 1,
        BACKWARD=backward,
        num_warps=num_warps,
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


class _FusedQKNormRotaryBSHDToBHSD(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
    ) -> torch.Tensor:
        batch, seq_len, num_heads, head_dim = x.shape
        n_rows = batch * num_heads * seq_len
        out = torch.empty((batch, num_heads, seq_len, head_dim), dtype=x.dtype, device=x.device)
        rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
        if n_rows > 0:
            half_dim, block_half, block_m, num_warps = _tile_shape(head_dim)
            _qk_norm_rotary_exact_fwd_kernel[(triton.cdiv(n_rows, block_m),)](
                x,
                weight,
                cos,
                sin,
                out,
                rstd,
                n_rows,
                seq_len,
                num_heads,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                out.stride(0),
                out.stride(2),
                out.stride(1),
                cos.stride(0),
                cos.stride(1),
                eps,
                HEAD_DIM=head_dim,
                HALF_DIM=half_dim,
                BLOCK_HALF=block_half,
                BLOCK_M=block_m,
                COS_B_IS_ONE=cos.shape[0] == 1,
                num_warps=num_warps,
            )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x, weight, rstd, cos, sin)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        needs_x, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (needs_x or needs_w):
            return None, None, None, None, None
        x, weight, rstd, cos, sin = ctx.saved_tensors
        if dy.dtype != x.dtype:
            dy = dy.to(x.dtype)
        if dy.stride(-1) != 1:
            dy = dy.contiguous()
        batch, seq_len, num_heads, head_dim = x.shape
        n_rows = batch * num_heads * seq_len
        dx = torch.empty((batch, seq_len, num_heads, head_dim), dtype=x.dtype, device=x.device) if needs_x else None
        if n_rows == 0:
            dw = torch.zeros_like(weight) if needs_w else None
            return dx, dw, None, None, None
        half_dim, block_half, block_m, num_warps = _tile_shape(head_dim)
        total_tiles = triton.cdiv(n_rows, block_m)
        n_ctas = min(_BWD_MAX_CTAS, total_tiles) if needs_w else total_tiles
        rows_per_cta = triton.cdiv(total_tiles, n_ctas) * block_m
        dw_part = torch.empty((n_ctas, head_dim), dtype=torch.float32, device=x.device) if needs_w else None
        _qk_norm_rotary_bwd_kernel[(n_ctas,)](
            dy,
            x,
            weight,
            rstd,
            cos,
            sin,
            dx if dx is not None else x,
            dw_part if dw_part is not None else rstd,
            n_rows,
            rows_per_cta,
            seq_len,
            num_heads,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            dy.stride(0),
            dy.stride(2),
            dy.stride(1),
            dx.stride(0) if dx is not None else 0,
            dx.stride(1) if dx is not None else 0,
            dx.stride(2) if dx is not None else 0,
            cos.stride(0),
            cos.stride(1),
            HEAD_DIM=head_dim,
            HALF_DIM=half_dim,
            BLOCK_HALF=block_half,
            BLOCK_M=block_m,
            COS_B_IS_ONE=cos.shape[0] == 1,
            COMPUTE_DX=needs_x,
            COMPUTE_DW=needs_w,
            num_warps=num_warps,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype) if dw_part is not None else None
        return dx, dw, None, None, None


class _FusedRMSNormBSHDToBHSD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        batch, seq_len, num_heads, head_dim = x.shape
        n_rows = batch * num_heads * seq_len
        out = torch.empty((batch, num_heads, seq_len, head_dim), dtype=x.dtype, device=x.device)
        rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
        if n_rows > 0:
            block_d, block_m, num_warps = _full_tile_shape(head_dim)
            _rms_norm_transpose_exact_fwd_kernel[(triton.cdiv(n_rows, block_m),)](
                x,
                out,
                rstd,
                n_rows,
                seq_len,
                num_heads,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                out.stride(0),
                out.stride(2),
                out.stride(1),
                eps,
                HEAD_DIM=head_dim,
                BLOCK_D=block_d,
                BLOCK_M=block_m,
                num_warps=num_warps,
            )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(x, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        x, rstd = ctx.saved_tensors
        if dy.dtype != x.dtype:
            dy = dy.to(x.dtype)
        if dy.stride(-1) != 1:
            dy = dy.contiguous()
        batch, seq_len, num_heads, head_dim = x.shape
        n_rows = batch * num_heads * seq_len
        dx = torch.empty((batch, seq_len, num_heads, head_dim), dtype=x.dtype, device=x.device)
        if n_rows > 0:
            block_d, block_m, num_warps = _full_tile_shape(head_dim)
            _rms_norm_transpose_bwd_kernel[(triton.cdiv(n_rows, block_m),)](
                dy,
                x,
                rstd,
                dx,
                n_rows,
                seq_len,
                num_heads,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                dy.stride(0),
                dy.stride(2),
                dy.stride(1),
                dx.stride(0),
                dx.stride(1),
                dx.stride(2),
                HEAD_DIM=head_dim,
                BLOCK_D=block_d,
                BLOCK_M=block_m,
                num_warps=num_warps,
            )
        return dx, None


def _rotary_torch_bshd_to_bhsd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return ((x * cos.unsqueeze(2)) + (rot * sin.unsqueeze(2))).transpose(1, 2)


def fused_rotary_bshd_to_bhsd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Bit-exact rotary embedding on ``[B, S, H, D]`` returning contiguous ``[B, H, S, D]`` on CUDA."""
    if supports_fused_rotary(x, cos, sin):
        return _FusedRotaryBSHDToBHSD.apply(x, cos, sin)
    return _rotary_torch_bshd_to_bhsd(x, cos, sin)


def fused_qk_norm_rotary_bshd_to_bhsd(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> torch.Tensor:
    """Exact-IEEE RMSNorm + rotary embedding on ``[B, S, H, D]`` returning contiguous ``[B, H, S, D]`` on CUDA."""
    if supports_fused_qk_norm_rotary(x, weight, cos, sin):
        return _FusedQKNormRotaryBSHDToBHSD.apply(x, weight, cos, sin, eps)
    normed = torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, eps)
    return _rotary_torch_bshd_to_bhsd(normed, cos, sin)


def fused_rms_norm_bshd_to_bhsd(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact-IEEE weightless RMSNorm on ``[B, S, H, D]`` returning contiguous ``[B, H, S, D]`` on CUDA."""
    if supports_fused_rms_norm_transpose(x):
        return _FusedRMSNormBSHDToBHSD.apply(x, eps)
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), None, eps).transpose(1, 2)


def warm_fused_rotary_kernels(
    head_dims: tuple[int, ...], *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile forward and backward Triton QK-norm+RoPE, RoPE, and V-norm kernels at load so no rank compiles
    mid-step."""
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if dtype not in _SUPPORTED_DTYPES:
        return
    for head_dim in sorted(set(head_dims)):
        if head_dim < 2 or head_dim > _MAX_HEAD_DIM or head_dim % 2 != 0:
            continue
        xv = torch.zeros((2, 4, 2, head_dim), dtype=dtype, device=device, requires_grad=True)
        fused_rms_norm_bshd_to_bhsd(xv, 1e-6).sum().backward()
        for cos_b in (1, 2):
            x = torch.zeros((2, 4, 2, head_dim), dtype=dtype, device=device, requires_grad=True)
            w = torch.ones((head_dim,), dtype=dtype, device=device, requires_grad=True)
            cos = torch.ones((cos_b, 4, head_dim), dtype=dtype, device=device)
            sin = torch.zeros((cos_b, 4, head_dim), dtype=dtype, device=device)
            fused_rotary_bshd_to_bhsd(x, cos, sin).sum().backward()
            fused_qk_norm_rotary_bshd_to_bhsd(x, w, cos, sin, 1e-6).sum().backward()
