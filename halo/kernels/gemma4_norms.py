"""Fused Gemma 4 decoder-layer kernel: hybrid 0-ULP triple-RMSNorm sharing native ATen ``rstd`` across the parallel
MLP, MoE, and unweighted router branches on large token batches."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import uses_gemma4_fused_layer
from halo.kernels.triton_launch import launch_triton_kernel

_MAX_NORM_BLOCK_H = 8192
_NORM_WARPS = 8
# Below 16k tokens, ATen's 3x F.rms_norm launches faster than our Python autograd + Triton partial-reduce overhead;
# at >=16k tokens (16k, 32k, Bmax), sharing one rstd + one 3-branch backward is ~1.6x faster (-16..24 ms/step).
_TRIPLE_NORM_MIN_ROWS = 16384
_BWD_MAX_CTAS = 128
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def supports_triple_rmsnorm(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> bool:
    """Whether ``(x, w1, w2)`` qualifies for hybrid 0-ULP triple-RMSNorm on CUDA."""
    if not uses_gemma4_fused_layer():
        return False
    if not (x.is_cuda and w1.is_cuda and w2.is_cuda):
        return False
    if x.dtype not in _SUPPORTED_DTYPES or w1.dtype != x.dtype or w2.dtype != x.dtype:
        return False
    hidden = x.shape[-1]
    return (
        0 < hidden <= _MAX_NORM_BLOCK_H
        and x.numel() // hidden >= _TRIPLE_NORM_MIN_ROWS
        and w1.shape == (hidden,)
        and w2.shape == (hidden,)
    )


@triton.jit(do_not_specialize=["n_rows", "hidden"])
def _dual_rms_scale_fwd_kernel(
    x_ptr,
    rstd_ptr,
    w2_ptr,
    y2_ptr,
    y3_ptr,
    n_rows,
    hidden,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Reduction-free scaling using ATen's exact ``rstd`` to emit weighted ``y2`` and unweighted ``y3`` in one pass."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    base = row * hidden
    if ALIGNED_H:
        base = tl.multiple_of(base, 8)
    out_ty = y2_ptr.dtype.element_ty

    x = tl.load(x_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    x_hat = x * rstd
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y2_ptr + base + cols, (x_hat * w2).to(out_ty), mask=mask, eviction_policy="evict_first")
    tl.store(y3_ptr + base + cols, x_hat.to(out_ty), mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _triple_rmsnorm_bwd_kernel(
    x_ptr,
    rstd_ptr,
    w1_ptr,
    w2_ptr,
    dy1_ptr,
    dy2_ptr,
    dy3_ptr,
    dx_ptr,
    dw1_part_ptr,
    dw2_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    HAS_DY1: tl.constexpr,
    HAS_DY2: tl.constexpr,
    HAS_DY3: tl.constexpr,
    NEEDS_DX: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused 3-branch RMSNorm backward: single ``dx`` reduction + deterministic per-CTA ``dw1/dw2`` partials."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    inv_h = 1.0 / hidden.to(tl.float32)
    dx_ty = dx_ptr.dtype.element_ty

    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32) if (HAS_DY1 and NEEDS_DX) else 0.0
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32) if (HAS_DY2 and NEEDS_DX) else 0.0

    dw1_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw2_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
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
                g_sum += dy3
        if NEEDS_DX:
            dot = tl.sum(g_sum * x_hat, axis=0) * inv_h
            dx = (g_sum - x_hat * dot) * rstd
            tl.store(dx_ptr + base + cols, dx.to(dx_ty), mask=mask, eviction_policy="evict_first")

    part_base = pid * hidden
    if ALIGNED_H:
        part_base = tl.multiple_of(part_base, 8)
    if NEEDS_DW1:
        tl.store(dw1_part_ptr + part_base + cols, dw1_acc, mask=mask)
    if NEEDS_DW2:
        tl.store(dw2_part_ptr + part_base + cols, dw2_acc, mask=mask)


class _TripleRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_c = x.contiguous()
        w1_c = w1.contiguous()
        w2_c = w2.contiguous()
        orig_shape = x_c.shape
        hidden = orig_shape[-1]
        n_rows = x_c.numel() // hidden
        x_2d = x_c.view(n_rows, hidden)

        # Native ATen kernel guarantees exact bit-for-bit rstd and y1 parity with F.rms_norm.
        y1_2d, rstd = torch.ops.aten._fused_rms_norm(x_2d, (hidden,), w1_c, eps)
        rstd_1d = rstd.reshape(n_rows)
        y2_2d = torch.empty_like(x_2d)
        y3_2d = torch.empty_like(x_2d)

        if n_rows > 0:
            block_h = max(128, triton.next_power_of_2(hidden))
            launch_triton_kernel(
                _dual_rms_scale_fwd_kernel,
                (n_rows,),
                (x_2d, rstd_1d, w2_c, y2_2d, y3_2d, n_rows, hidden),
                constexprs=(("ALIGNED_H", hidden % 8 == 0), ("BLOCK_H", block_h)),
                num_warps=_NORM_WARPS,
            )

        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(x_2d, rstd_1d, w1_c, w2_c)
            ctx.orig_shape = orig_shape
        return y1_2d.view(orig_shape), y2_2d.view(orig_shape), y3_2d.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy1: torch.Tensor | None, dy2: torch.Tensor | None, dy3: torch.Tensor | None):
        x_2d, rstd_1d, w1_c, w2_c = ctx.saved_tensors
        needs_dx, needs_dw1, needs_dw2 = ctx.needs_input_grad[:3]
        n_rows, hidden = x_2d.shape
        has_dy1 = dy1 is not None
        has_dy2 = dy2 is not None
        has_dy3 = dy3 is not None
        needs_dw1 = needs_dw1 and has_dy1
        needs_dw2 = needs_dw2 and has_dy2

        if n_rows == 0 or not (needs_dx or needs_dw1 or needs_dw2):
            return (
                torch.zeros(ctx.orig_shape, dtype=x_2d.dtype, device=x_2d.device) if needs_dx else None,
                torch.zeros_like(w1_c) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(w2_c) if ctx.needs_input_grad[2] else None,
                None,
            )

        dy1_2d = dy1.to(x_2d.dtype).contiguous().view(n_rows, hidden) if has_dy1 else x_2d
        dy2_2d = dy2.to(x_2d.dtype).contiguous().view(n_rows, hidden) if has_dy2 else x_2d
        dy3_2d = dy3.to(x_2d.dtype).contiguous().view(n_rows, hidden) if has_dy3 else x_2d

        dx_2d = torch.empty_like(x_2d) if needs_dx else x_2d
        n_ctas = min(_BWD_MAX_CTAS, n_rows)
        rows_per_cta = triton.cdiv(n_rows, n_ctas)
        dw1_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=x_2d.device) if needs_dw1 else x_2d
        dw2_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=x_2d.device) if needs_dw2 else x_2d

        block_h = max(128, triton.next_power_of_2(hidden))
        launch_triton_kernel(
            _triple_rmsnorm_bwd_kernel,
            (n_ctas,),
            (
                x_2d,
                rstd_1d,
                w1_c,
                w2_c,
                dy1_2d,
                dy2_2d,
                dy3_2d,
                dx_2d,
                dw1_part,
                dw2_part,
                n_rows,
                hidden,
                rows_per_cta,
            ),
            constexprs=(
                ("HAS_DY1", has_dy1),
                ("HAS_DY2", has_dy2),
                ("HAS_DY3", has_dy3),
                ("NEEDS_DX", needs_dx),
                ("NEEDS_DW1", needs_dw1),
                ("NEEDS_DW2", needs_dw2),
                ("ALIGNED_H", hidden % 8 == 0),
                ("BLOCK_H", block_h),
            ),
            num_warps=_NORM_WARPS,
        )

        dx_out = dx_2d.view(ctx.orig_shape) if needs_dx else None
        dw1_out = (
            dw1_part.sum(dim=0).to(w1_c.dtype)
            if needs_dw1
            else (torch.zeros_like(w1_c) if ctx.needs_input_grad[1] else None)
        )
        dw2_out = (
            dw2_part.sum(dim=0).to(w2_c.dtype)
            if needs_dw2
            else (torch.zeros_like(w2_c) if ctx.needs_input_grad[2] else None)
        )
        return dx_out, dw1_out, dw2_out, None


def triple_rmsnorm(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(rms_norm(x, w1), rms_norm(x, w2), rms_norm(x, None))`` sharing ATen's exact ``rstd``."""
    if x.is_cuda and x.dtype in _SUPPORTED_DTYPES and x.shape[-1] <= _MAX_NORM_BLOCK_H:
        return _TripleRMSNorm.apply(x, w1, w2, eps)
    shape = (x.shape[-1],)
    return (
        torch.nn.functional.rms_norm(x, shape, w1, eps),
        torch.nn.functional.rms_norm(x, shape, w2, eps),
        torch.nn.functional.rms_norm(x, shape, None, eps),
    )


def warm_gemma4_norm_kernels(hidden_size: int, *, dtype: torch.dtype, device: torch.device | None = None) -> None:
    """Compile triple-RMSNorm forward and backward kernels at load so no rank compiles mid-step."""
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if dtype not in _SUPPORTED_DTYPES or hidden_size <= 0 or hidden_size > _MAX_NORM_BLOCK_H:
        return
    x = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
    w1 = torch.ones((hidden_size,), dtype=dtype, device=device, requires_grad=True)
    w2 = torch.ones((hidden_size,), dtype=dtype, device=device, requires_grad=True)
    y1, y2, y3 = triple_rmsnorm(x, w1, w2, 1e-6)
    (y1.sum() + y2.sum() + y3.sum()).backward()
