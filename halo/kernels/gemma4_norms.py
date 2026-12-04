"""Fused Gemma 4 decoder-layer kernels: hybrid 0-ULP triple-RMSNorm sharing native ATen ``rstd`` across the parallel
MLP/router/MoE branches, and bit-exact fused ``(residual + hidden) * layer_scalar``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_MAX_NORM_BLOCK_H = 8192
_NORM_WARPS = 8
_ADD_SCALE_BLOCK = 2048
_ADD_SCALE_WARPS = 4
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def fused_gemma4_layer_enabled() -> bool:
    return env_flag("HALO_FUSED_GEMMA4_LAYER", True)


def supports_triple_rmsnorm(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor
) -> bool:
    """Whether ``(x, w1, w2, w3)`` qualifies for hybrid 0-ULP triple-RMSNorm on CUDA."""
    if not fused_gemma4_layer_enabled():
        return False
    if not (x.is_cuda and w1.is_cuda and w2.is_cuda and w3.is_cuda):
        return False
    if x.dtype not in _SUPPORTED_DTYPES or w1.dtype != x.dtype or w2.dtype != x.dtype or w3.dtype != x.dtype:
        return False
    hidden = x.shape[-1]
    return (
        0 < hidden <= _MAX_NORM_BLOCK_H
        and w1.shape == (hidden,)
        and w2.shape == (hidden,)
        and w3.shape == (hidden,)
    )


def supports_fused_residual_add_scale(a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor) -> bool:
    """Whether ``(a + b) * scale`` qualifies for the bit-exact fused CUDA kernel."""
    return (
        fused_gemma4_layer_enabled()
        and a.is_cuda
        and b.is_cuda
        and scale.is_cuda
        and a.dtype in _SUPPORTED_DTYPES
        and a.dtype == b.dtype
        and a.shape == b.shape
        and scale.numel() == 1
        and not scale.requires_grad
    )


@triton.jit
def _add_rn(a, b):
    return tl.inline_asm_elementwise(
        asm="add.rn.f32 $0, $1, $2;",
        constraints="=r,r,r",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _mul_rn(a, b):
    return tl.inline_asm_elementwise(
        asm="mul.rn.f32 $0, $1, $2;",
        constraints="=r,r,r",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=["n_rows", "hidden"])
def _dual_rms_scale_fwd_kernel(
    x_ptr,
    rstd_ptr,
    w2_ptr,
    w3_ptr,
    y2_ptr,
    y3_ptr,
    n_rows,
    hidden,
    BLOCK_H: tl.constexpr,
):
    """Reduction-free scaling using ATen's exact ``rstd`` to emit branch 2 and branch 3 normalized outputs in one pass."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    base = row * hidden
    out_ty = y2_ptr.dtype.element_ty

    x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    x_hat = x * rstd
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w3_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y2_ptr + base + cols, (x_hat * w2).to(out_ty), mask=mask)
    tl.store(y3_ptr + base + cols, (x_hat * w3).to(out_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _triple_rmsnorm_bwd_kernel(
    x_ptr,
    rstd_ptr,
    w1_ptr,
    w2_ptr,
    w3_ptr,
    dy1_ptr,
    dy2_ptr,
    dy3_ptr,
    dx_ptr,
    dw1_part_ptr,
    dw2_part_ptr,
    dw3_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    HAS_DY1: tl.constexpr,
    HAS_DY2: tl.constexpr,
    HAS_DY3: tl.constexpr,
    NEEDS_DX: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    NEEDS_DW3: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused 3-branch RMSNorm backward: single ``dx`` reduction + deterministic per-CTA ``dw1/dw2/dw3`` partials."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    inv_h = 1.0 / hidden.to(tl.float32)
    dx_ty = dx_ptr.dtype.element_ty

    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32) if (HAS_DY1 and NEEDS_DX) else 0.0
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32) if (HAS_DY2 and NEEDS_DX) else 0.0
    w3 = tl.load(w3_ptr + cols, mask=mask, other=0.0).to(tl.float32) if (HAS_DY3 and NEEDS_DX) else 0.0

    dw1_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw2_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw3_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x_hat = x * rstd

        g_sum = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if HAS_DY1:
            dy1 = tl.load(dy1_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if NEEDS_DX:
                g_sum += dy1 * w1
            if NEEDS_DW1:
                dw1_acc += dy1 * x_hat
        if HAS_DY2:
            dy2 = tl.load(dy2_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if NEEDS_DX:
                g_sum += dy2 * w2
            if NEEDS_DW2:
                dw2_acc += dy2 * x_hat
        if HAS_DY3:
            dy3 = tl.load(dy3_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if NEEDS_DX:
                g_sum += dy3 * w3
            if NEEDS_DW3:
                dw3_acc += dy3 * x_hat

        if NEEDS_DX:
            c = tl.sum(g_sum * x_hat, axis=0) * inv_h
            dx = rstd * (g_sum - x_hat * c)
            tl.store(dx_ptr + base + cols, dx.to(dx_ty), mask=mask, eviction_policy="evict_first")

    part_base = pid * hidden
    if NEEDS_DW1:
        tl.store(dw1_part_ptr + part_base + cols, dw1_acc, mask=mask)
    if NEEDS_DW2:
        tl.store(dw2_part_ptr + part_base + cols, dw2_acc, mask=mask)
    if NEEDS_DW3:
        tl.store(dw3_part_ptr + part_base + cols, dw3_acc, mask=mask)


class _TripleRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        hidden = orig_shape[-1]
        x_2d = x.reshape(-1, hidden).contiguous()
        w1_c, w2_c, w3_c = w1.contiguous(), w2.contiguous(), w3.contiguous()
        n_rows = x_2d.shape[0]

        y1_2d, rstd = torch.ops.aten._fused_rms_norm(x_2d, (hidden,), w1_c, eps)
        y2_2d = torch.empty_like(x_2d)
        y3_2d = torch.empty_like(x_2d)
        if n_rows > 0:
            block_h = max(128, triton.next_power_of_2(hidden))
            _dual_rms_scale_fwd_kernel[(n_rows,)](
                x_2d, rstd, w2_c, w3_c, y2_2d, y3_2d, n_rows, hidden, BLOCK_H=block_h, num_warps=_NORM_WARPS
            )

        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(x_2d, rstd, w1_c, w2_c, w3_c)
            ctx.orig_shape = orig_shape
        return y1_2d.view(orig_shape), y2_2d.view(orig_shape), y3_2d.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(
        ctx, dy1: torch.Tensor | None, dy2: torch.Tensor | None, dy3: torch.Tensor | None
    ):
        needs_x, needs_w1, needs_w2, needs_w3 = ctx.needs_input_grad[:4]
        x_2d, rstd, w1_c, w2_c, w3_c = ctx.saved_tensors
        n_rows, hidden = x_2d.shape

        has_dy1 = dy1 is not None
        has_dy2 = dy2 is not None
        has_dy3 = dy3 is not None
        if not (has_dy1 or has_dy2 or has_dy3) or n_rows == 0:
            return (
                torch.zeros(ctx.orig_shape, dtype=x_2d.dtype, device=x_2d.device) if needs_x else None,
                torch.zeros_like(w1_c) if needs_w1 else None,
                torch.zeros_like(w2_c) if needs_w2 else None,
                torch.zeros_like(w3_c) if needs_w3 else None,
                None,
            )

        dy1_c = dy1.reshape(n_rows, hidden).contiguous() if has_dy1 else x_2d
        dy2_c = dy2.reshape(n_rows, hidden).contiguous() if has_dy2 else x_2d
        dy3_c = dy3.reshape(n_rows, hidden).contiguous() if has_dy3 else x_2d

        rows_per_cta = max(1, min(64, triton.cdiv(n_rows, 256)))
        n_ctas = triton.cdiv(n_rows, rows_per_cta)
        block_h = max(128, triton.next_power_of_2(hidden))

        dx_2d = torch.empty_like(x_2d) if needs_x else None
        need_dw1 = needs_w1 and has_dy1
        need_dw2 = needs_w2 and has_dy2
        need_dw3 = needs_w3 and has_dy3
        dw1_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=x_2d.device) if need_dw1 else None
        dw2_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=x_2d.device) if need_dw2 else None
        dw3_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=x_2d.device) if need_dw3 else None

        _triple_rmsnorm_bwd_kernel[(n_ctas,)](
            x_2d,
            rstd,
            w1_c,
            w2_c,
            w3_c,
            dy1_c,
            dy2_c,
            dy3_c,
            dx_2d if dx_2d is not None else x_2d,
            dw1_part if dw1_part is not None else rstd,
            dw2_part if dw2_part is not None else rstd,
            dw3_part if dw3_part is not None else rstd,
            n_rows,
            hidden,
            rows_per_cta,
            HAS_DY1=has_dy1,
            HAS_DY2=has_dy2,
            HAS_DY3=has_dy3,
            NEEDS_DX=needs_x,
            NEEDS_DW1=need_dw1,
            NEEDS_DW2=need_dw2,
            NEEDS_DW3=need_dw3,
            BLOCK_H=block_h,
            num_warps=_NORM_WARPS,
        )

        dx = None if dx_2d is None else dx_2d.view(ctx.orig_shape)
        dw1 = (
            dw1_part.sum(dim=0).to(w1_c.dtype)
            if dw1_part is not None
            else (torch.zeros_like(w1_c) if needs_w1 else None)
        )
        dw2 = (
            dw2_part.sum(dim=0).to(w2_c.dtype)
            if dw2_part is not None
            else (torch.zeros_like(w2_c) if needs_w2 else None)
        )
        dw3 = (
            dw3_part.sum(dim=0).to(w3_c.dtype)
            if dw3_part is not None
            else (torch.zeros_like(w3_c) if needs_w3 else None)
        )
        return dx, dw1, dw2, dw3, None


def triple_rmsnorm(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute three RMSNorm outputs sharing the same ``x`` and ``eps`` with native ATen ``rstd`` and 1-pass bwd."""
    return _TripleRMSNorm.apply(x, w1, w2, w3, float(eps))


@triton.jit(do_not_specialize=["n_elements"])
def _residual_add_scale_fwd_kernel(a_ptr, b_ptr, scale_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Bit-exact ``(a + b) * scale`` rounding the sum to storage dtype before multiplying by ``scale``."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    out_ty = out_ptr.dtype.element_ty

    a = tl.load(a_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    scale = tl.load(scale_ptr).to(tl.float32)
    summed = _add_rn(a, b).to(out_ty).to(tl.float32)
    out = _mul_rn(summed, scale).to(out_ty)
    tl.store(out_ptr + offs, out, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elements"])
def _scale_bwd_kernel(grad_ptr, scale_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Bit-exact ``grad * scale`` for :class:`_FusedResidualAddScale` backward."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    out_ty = out_ptr.dtype.element_ty

    g = tl.load(grad_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    scale = tl.load(scale_ptr).to(tl.float32)
    tl.store(out_ptr + offs, _mul_rn(g, scale).to(out_ty), mask=mask, eviction_policy="evict_first")


class _FusedResidualAddScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        a_c = a.contiguous()
        b_c = b.contiguous()
        out = torch.empty_like(a_c)
        n = out.numel()
        if n > 0:
            _residual_add_scale_fwd_kernel[(triton.cdiv(n, _ADD_SCALE_BLOCK),)](
                a_c, b_c, scale, out, n, BLOCK_SIZE=_ADD_SCALE_BLOCK, num_warps=_ADD_SCALE_WARPS
            )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(scale)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        needs_a, needs_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (needs_a or needs_b):
            return None, None, None
        (scale,) = ctx.saved_tensors
        grad_c = grad.contiguous()
        d_in = torch.empty_like(grad_c)
        n = d_in.numel()
        if n > 0:
            _scale_bwd_kernel[(triton.cdiv(n, _ADD_SCALE_BLOCK),)](
                grad_c, scale, d_in, n, BLOCK_SIZE=_ADD_SCALE_BLOCK, num_warps=_ADD_SCALE_WARPS
            )
        return (d_in if needs_a else None), (d_in if needs_b else None), None


def fused_residual_add_scale(a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Bit-exact ``(a + b) * scale`` for non-trainable scalar buffers (Gemma 4 ``layer_scalar``)."""
    return _FusedResidualAddScale.apply(a, b, scale)


def warm_gemma4_norm_kernels(
    hidden_size: int, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Precompile triple-RMSNorm and residual-add-scale kernels at load so no rank compiles mid-step."""
    if not fused_gemma4_layer_enabled():
        return
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if dtype not in _SUPPORTED_DTYPES or hidden_size > _MAX_NORM_BLOCK_H:
        return
    x = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
    w = [torch.ones((hidden_size,), dtype=dtype, device=device, requires_grad=True) for _ in range(3)]
    y1, y2, y3 = triple_rmsnorm(x, w[0], w[1], w[2], 1e-6)
    (y1 + y2 + y3).sum().backward()
    a = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
    b = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
    s = torch.ones((1,), dtype=dtype, device=device)
    fused_residual_add_scale(a, b, s).sum().backward()
