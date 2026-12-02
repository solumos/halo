"""Fused single-pass 2-D tiled Triton RMSNorm + Rotary Position Embedding for ``[B, S, H, D]`` query/key tensors.

Replaces separate ``Gemma4RMSNorm`` and eager ``apply_rotary_pos_emb`` calls with one forward kernel and one
persistent-CTA backward kernel (computing ``dx`` and ``dw`` in a single pass without saving an intermediate normalized
activation tensor or allocating ``rotate_half`` copies)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_FUSED_HEAD_DIM = 512
_BWD_MAX_CTAS = 264
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def supports_fused_qk_norm_rope(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> bool:
    """Whether ``(x, weight, cos, sin)`` qualifies for the fused Triton QK-norm + RoPE kernel."""
    if not (x.is_cuda and weight.is_cuda and cos.is_cuda and sin.is_cuda):
        return False
    if x.ndim != 4 or weight.ndim != 1 or cos.ndim != 3 or sin.ndim != 3:
        return False
    head_dim = x.shape[-1]
    if head_dim < 2 or head_dim > _MAX_FUSED_HEAD_DIM or head_dim % 2 != 0:
        return False
    if weight.shape[0] != head_dim or cos.shape[-1] != head_dim or sin.shape[-1] != head_dim:
        return False
    if cos.shape != sin.shape or cos.shape[1] != x.shape[1] or cos.shape[0] not in (1, x.shape[0]):
        return False
    if x.dtype not in _SUPPORTED_DTYPES or weight.dtype not in _SUPPORTED_DTYPES or cos.dtype not in _SUPPORTED_DTYPES:
        return False
    return cos.dtype == sin.dtype and not cos.requires_grad and not sin.requires_grad


def _tile_shape(head_dim: int) -> tuple[int, int, int, int]:
    """``(half_dim, block_half, block_m, num_warps)`` keeping each 2-D tile near 1,024 elements."""
    half_dim = head_dim // 2
    block_half = triton.next_power_of_2(half_dim)
    block_m = 4 if block_half >= 256 else (8 if block_half >= 128 else 16)
    return half_dim, block_half, block_m, 4


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "seq_len",
        "num_heads",
        "x_sb",
        "x_ss",
        "x_sh",
        "cs_sb",
        "cs_ss",
        "eps",
    ]
)
def _qk_norm_rope_fwd_kernel(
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

    h = rows % num_heads
    bs = rows // num_heads
    s = bs % seq_len
    b = bs // seq_len

    x_base = x_ptr + (b * x_sb + s * x_ss + h * x_sh)[:, None]
    x1 = tl.load(x_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    rstd = tl.math.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=1) / HEAD_DIM + eps)
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)

    w1 = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + HALF_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)
    n1 = (x1 * rstd[:, None] * w1[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)
    n2 = (x2 * rstd[:, None] * w2[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)

    cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
    c1 = tl.load(cos_ptr + cs_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cs_off[:, None] + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + cs_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + cs_off[:, None] + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    o1 = n1 * c1 - n2 * s1
    o2 = n2 * c2 + n1 * s2
    o_base = out_ptr + rows[:, None] * HEAD_DIM
    tl.store(o_base + cols[None, :], o1.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(o_base + HALF_DIM + cols[None, :], o2.to(out_ptr.dtype.element_ty), mask=mask)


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
        "cs_sb",
        "cs_ss",
    ]
)
def _qk_norm_rope_bwd_kernel(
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
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_HALF)
    col_mask = cols < HALF_DIM

    w1 = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + HALF_DIM + cols, mask=col_mask, other=0.0).to(tl.float32)
    dw1_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)
    dw2_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)

    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row_base in range(start_row, end_row, BLOCK_M):
        rows = row_base + tl.arange(0, BLOCK_M)
        row_mask = rows < end_row
        mask = row_mask[:, None] & col_mask[None, :]

        h = rows % num_heads
        bs = rows // num_heads
        s = bs % seq_len
        b = bs // seq_len

        dy_base = dy_ptr + (b * dy_sb + s * dy_ss + h * dy_sh)[:, None]
        dy1 = tl.load(dy_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dy_base + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)

        cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
        c1 = tl.load(cos_ptr + cs_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off[:, None] + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off[:, None] + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)

        dn1 = dy1 * c1 + dy2 * s2
        dn2 = dy2 * c2 - dy1 * s1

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
            dot = tl.sum(m1 * x1 + m2 * x2, axis=1)
            coeff = rstd * rstd * dot / HEAD_DIM
            dx1 = rstd[:, None] * (m1 - x1 * coeff[:, None])
            dx2 = rstd[:, None] * (m2 - x2 * coeff[:, None])
            dx_base = dx_ptr + rows[:, None] * HEAD_DIM
            tl.store(dx_base + cols[None, :], dx1.to(dx_ptr.dtype.element_ty), mask=mask)
            tl.store(dx_base + HALF_DIM + cols[None, :], dx2.to(dx_ptr.dtype.element_ty), mask=mask)

    if COMPUTE_DW:
        dw_base = dw_part_ptr + pid * HEAD_DIM
        tl.store(dw_base + cols, dw1_acc, mask=col_mask)
        tl.store(dw_base + HALF_DIM + cols, dw2_acc, mask=col_mask)


class _FusedQKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        batch, seq_len, num_heads, head_dim = x.shape
        out_dtype = torch.promote_types(x.dtype, cos.dtype)
        n_rows = batch * seq_len * num_heads
        if n_rows == 0:
            ctx.save_for_backward(x, weight, torch.empty(0, device=x.device, dtype=torch.float32), cos, sin)
            ctx.eps = eps
            return torch.empty_like(x, dtype=out_dtype)

        if x.stride(-1) != 1:
            x = x.contiguous()
        if weight.stride(-1) != 1:
            weight = weight.contiguous()
        cos = cos.contiguous()
        sin = sin.contiguous()

        out = torch.empty((batch, seq_len, num_heads, head_dim), device=x.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        half_dim, block_half, block_m, num_warps = _tile_shape(head_dim)
        grid = (triton.cdiv(n_rows, block_m),)
        _qk_norm_rope_fwd_kernel[grid](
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
            cos.stride(0),
            cos.stride(1),
            eps,
            HEAD_DIM=head_dim,
            HALF_DIM=half_dim,
            BLOCK_HALF=block_half,
            BLOCK_M=block_m,
            COS_B_IS_ONE=(cos.shape[0] == 1),
            num_warps=num_warps,
        )
        ctx.save_for_backward(x, weight, rstd, cos, sin)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight, rstd, cos, sin = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        batch, seq_len, num_heads, head_dim = x.shape
        n_rows = batch * seq_len * num_heads
        if n_rows == 0:
            return (
                torch.empty_like(x) if need_dx else None,
                torch.zeros_like(weight) if need_dw else None,
                None,
                None,
                None,
            )

        if dy.stride(-1) != 1:
            dy = dy.contiguous()
        half_dim, block_half, block_m, num_warps = _tile_shape(head_dim)
        num_tiles = triton.cdiv(n_rows, block_m)
        num_ctas = min(_BWD_MAX_CTAS, num_tiles)
        rows_per_cta = triton.cdiv(num_tiles, num_ctas) * block_m

        dx = torch.empty((batch, seq_len, num_heads, head_dim), device=x.device, dtype=x.dtype) if need_dx else x
        dw_part = torch.empty((num_ctas, head_dim), device=x.device, dtype=torch.float32) if need_dw else rstd
        _qk_norm_rope_bwd_kernel[(num_ctas,)](
            dy,
            x,
            weight,
            rstd,
            cos,
            sin,
            dx,
            dw_part,
            n_rows,
            rows_per_cta,
            seq_len,
            num_heads,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            dy.stride(0),
            dy.stride(1),
            dy.stride(2),
            cos.stride(0),
            cos.stride(1),
            HEAD_DIM=head_dim,
            HALF_DIM=half_dim,
            BLOCK_HALF=block_half,
            BLOCK_M=block_m,
            COS_B_IS_ONE=(cos.shape[0] == 1),
            COMPUTE_DX=need_dx,
            COMPUTE_DW=need_dw,
            num_warps=num_warps,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype) if need_dw else None
        return (dx if need_dx else None), dw, None, None, None


def _fused_qk_norm_rope_torch(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> torch.Tensor:
    normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    normed = (normed * weight.float()).to(x.dtype)
    c, s = cos.unsqueeze(2), sin.unsqueeze(2)
    half = normed.shape[-1] // 2
    rotated = torch.cat((-normed[..., half:], normed[..., :half]), dim=-1)
    return (normed * c) + (rotated * s)


def fused_qk_norm_rope(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> torch.Tensor:
    """Apply Gemma-mode RMSNorm (fp32 normalize and weight multiply) + RoPE along dim 2 on ``[B, S, H, D]``."""
    if supports_fused_qk_norm_rope(x, weight, cos, sin):
        return _FusedQKNormRope.apply(x, weight, cos, sin, eps)
    return _fused_qk_norm_rope_torch(x, weight, cos, sin, eps)


def warm_fused_qk_norm_rope_kernels(
    head_dims: tuple[int, ...], *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Precompile the forward and backward QK-norm + RoPE kernels for each distinct ``head_dim``."""
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for head_dim in sorted(set(head_dims)):
        if head_dim < 2 or head_dim > _MAX_FUSED_HEAD_DIM or head_dim % 2 != 0:
            continue
        for cos_b in (1, 2):
            x = torch.zeros((2, 4, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
            w = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=True)
            cos = torch.ones((cos_b, 4, head_dim), device=device, dtype=dtype)
            sin = torch.zeros((cos_b, 4, head_dim), device=device, dtype=dtype)
            fused_qk_norm_rope(x, w, cos, sin, 1e-6).sum().backward()
