"""Fused Gemma 4 decoder-layer kernels: hybrid 0-ULP triple-RMSNorm (sharing native ATen ``rstd`` across MLP, MoE, and
exact-bf16-order router scaling) and vectorized 0-ULP ``(residual + hidden) * layer_scalar``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh as _libdevice_tanh

from halo.env import uses_gemma4_fused_layer
from halo.hardware import device_sm_count
from halo.kernels.triton_launch import launch_triton_kernel

_MAX_NORM_BLOCK_H = 8192
_NORM_WARPS = 8
# Below 4k tokens, ATen's F.rms_norm launches faster; from >=4k tokens (4096x1: 1.25x, 8192: 1.52x, 10240: 1.52x on
# H200), sharing one ATen rstd + exact-order router scaling + one 3-branch backward wins with 0-ULP forward parity.
_TRIPLE_NORM_MIN_ROWS = 4096
_REDUCE_BLOCK_H = 128
# Vectorized residual-add-scale beats ATen from >=8k tokens (8192: 1.04x, 10240: 1.26x on H200) with 0-ULP parity.
_RES_SCALE_MIN_ROWS = 8192
_RES_SCALE_BLOCK = 4096
_RES_SCALE_MAX_CTAS = 4096
_GEGLU_BLOCK_M = 256
_GEGLU_ROWS = 8
_GEGLU_WARPS = 4
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def supports_triple_rmsnorm(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    router_scale: torch.Tensor | None = None,
    router_root_size: torch.Tensor | None = None,
) -> bool:
    """Whether ``(x, w1, w2)`` qualifies for hybrid 0-ULP triple-RMSNorm on CUDA."""
    if not uses_gemma4_fused_layer():
        return False
    if not (x.is_cuda and w1.is_cuda and w2.is_cuda):
        return False
    if x.dtype not in _SUPPORTED_DTYPES or w1.dtype != x.dtype or w2.dtype != x.dtype:
        return False
    hidden = x.shape[-1]
    if not (
        0 < hidden <= _MAX_NORM_BLOCK_H
        and x.numel() // hidden >= _TRIPLE_NORM_MIN_ROWS
        and w1.shape == (hidden,)
        and w2.shape == (hidden,)
    ):
        return False
    return router_scale is None or (
        router_scale.is_cuda
        and router_scale.dtype == x.dtype
        and router_scale.shape == (hidden,)
        and isinstance(router_root_size, torch.Tensor)
        and router_root_size.is_cuda
        and router_root_size.numel() == 1
        and router_root_size.dtype == x.dtype
    )


def supports_fused_residual_add_scale(residual: torch.Tensor, hidden: torch.Tensor, scale: torch.Tensor) -> bool:
    """Whether ``(residual + hidden) * scale`` qualifies for the vectorized 0-ULP CUDA kernel."""
    return (
        uses_gemma4_fused_layer()
        and residual.is_cuda
        and hidden.is_cuda
        and scale.is_cuda
        and not scale.requires_grad
        and residual.shape == hidden.shape
        and residual.ndim >= 1
        and residual.shape[-1] > 0
        and residual.numel() // residual.shape[-1] >= _RES_SCALE_MIN_ROWS
        and residual.dtype in _SUPPORTED_DTYPES
        and hidden.dtype == residual.dtype
        and scale.dtype == residual.dtype
        and scale.numel() == 1
    )


@triton.jit(do_not_specialize=["n_rows", "hidden"])
def _dual_rms_scale_fwd_kernel(
    x_ptr,
    rstd_ptr,
    w2_ptr,
    r_scale_ptr,
    r_root_ptr,
    y2_ptr,
    y3_ptr,
    n_rows,
    hidden,
    HAS_ROUTER_SCALE: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Reduction-free scaling using ATen's exact ``rstd`` to emit weighted ``y2`` and exact-bf16-order ``y3``."""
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
    x_hat_q = x_hat.to(out_ty)
    if HAS_ROUTER_SCALE:
        # Preserve exact upstream bf16 rounding order: ((norm(x).bf16 * scale).bf16 * scalar_root_size).bf16.
        r_scale = tl.load(r_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        r_root = tl.load(r_root_ptr).to(tl.float32)
        step1 = (x_hat_q.to(tl.float32) * r_scale).to(out_ty)
        y3 = (step1.to(tl.float32) * r_root).to(out_ty)
        tl.store(y3_ptr + base + cols, y3, mask=mask, eviction_policy="evict_first")
    else:
        tl.store(y3_ptr + base + cols, x_hat_q, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _triple_rmsnorm_bwd_kernel(
    x_ptr,
    rstd_ptr,
    w1_ptr,
    w2_ptr,
    r_scale_ptr,
    r_root_ptr,
    dy1_ptr,
    dy2_ptr,
    dy3_ptr,
    dy_res_ptr,
    dx_ptr,
    dw1_part_ptr,
    dw2_part_ptr,
    dr_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    HAS_DY1: tl.constexpr,
    HAS_DY2: tl.constexpr,
    HAS_DY3: tl.constexpr,
    HAS_DY_RES: tl.constexpr,
    HAS_ROUTER_SCALE: tl.constexpr,
    NEEDS_DX: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    NEEDS_DR: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused 3-branch RMSNorm backward: single ``dx`` reduction + deterministic per-CTA ``dw1/dw2/dr`` partials."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    inv_h = 1.0 / hidden.to(tl.float32)
    dx_ty = dx_ptr.dtype.element_ty

    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32) if (HAS_DY1 and NEEDS_DX) else 0.0
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32) if (HAS_DY2 and NEEDS_DX) else 0.0
    r_scale = (
        tl.load(r_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if (HAS_DY3 and HAS_ROUTER_SCALE and NEEDS_DX)
        else 1.0
    )
    r_root = tl.load(r_root_ptr).to(tl.float32) if (HAS_DY3 and HAS_ROUTER_SCALE) else 1.0

    dw1_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw2_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dr_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        if HAS_DY1 or HAS_DY2 or HAS_DY3:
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
                if HAS_ROUTER_SCALE:
                    dy3_scaled = dy3 * r_root
                    if NEEDS_DX:
                        g_sum += dy3_scaled * r_scale
                    if NEEDS_DR:
                        dr_acc += dy3_scaled * x_hat.to(dx_ty).to(tl.float32)
                elif NEEDS_DX:
                    g_sum += dy3
            if NEEDS_DX:
                dot = tl.sum(g_sum * x_hat, axis=0) * inv_h
                dx_bf = ((g_sum - x_hat * dot) * rstd).to(dx_ty)
                if HAS_DY_RES:
                    dy_res = tl.load(dy_res_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first")
                    dx_bf = (dx_bf.to(tl.float32) + dy_res.to(tl.float32)).to(dx_ty)
                tl.store(dx_ptr + base + cols, dx_bf, mask=mask, eviction_policy="evict_first")
        elif NEEDS_DX:
            if HAS_DY_RES:
                dy_res = tl.load(dy_res_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first")
                tl.store(dx_ptr + base + cols, dy_res.to(dx_ty), mask=mask, eviction_policy="evict_first")
            else:
                tl.store(dx_ptr + base + cols, tl.zeros((BLOCK_H,), dtype=dx_ty), mask=mask, eviction_policy="evict_first")

    part_base = pid * hidden
    if ALIGNED_H:
        part_base = tl.multiple_of(part_base, 8)
    if NEEDS_DW1:
        tl.store(dw1_part_ptr + part_base + cols, dw1_acc, mask=mask)
    if NEEDS_DW2:
        tl.store(dw2_part_ptr + part_base + cols, dw2_acc, mask=mask)
    if NEEDS_DR:
        tl.store(dr_part_ptr + part_base + cols, dr_acc, mask=mask)


@triton.jit(do_not_specialize=["n_ctas", "hidden"])
def _reduce_partials_kernel(
    dw1_part_ptr,
    dw2_part_ptr,
    dr_part_ptr,
    dw1_out_ptr,
    dw2_out_ptr,
    dr_out_ptr,
    n_ctas,
    hidden,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    NEEDS_DR: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Reduce per-CTA fp32 weight-grad partials and cast to parameter dtype in one launch."""
    pid = tl.program_id(0).to(tl.int64)
    cols = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < hidden
    a1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    a2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    ar = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for r in range(0, n_ctas):
        off = r * hidden + cols
        if NEEDS_DW1:
            a1 += tl.load(dw1_part_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first")
        if NEEDS_DW2:
            a2 += tl.load(dw2_part_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first")
        if NEEDS_DR:
            ar += tl.load(dr_part_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first")
    if NEEDS_DW1:
        tl.store(dw1_out_ptr + cols, a1.to(dw1_out_ptr.dtype.element_ty), mask=mask)
    if NEEDS_DW2:
        tl.store(dw2_out_ptr + cols, a2.to(dw2_out_ptr.dtype.element_ty), mask=mask)
    if NEEDS_DR:
        tl.store(dr_out_ptr + cols, ar.to(dr_out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements", "stride"])
def _residual_add_scale_fwd_kernel(
    res_ptr,
    hid_ptr,
    scale_ptr,
    out_ptr,
    n_elements,
    stride,
    ALIGNED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Vectorized 0-ULP ``(residual + hidden) * scale`` with explicit intermediate rounding to prevent FMA drift."""
    pid = tl.program_id(0).to(tl.int64)
    scale = tl.load(scale_ptr).to(tl.float32)
    out_ty = out_ptr.dtype.element_ty
    base = pid * BLOCK
    while base < n_elements:
        if ALIGNED:
            base = tl.multiple_of(base, 8)
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        res = tl.load(res_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        hid = tl.load(hid_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        summed = (res + hid).to(out_ty)
        out = (summed.to(tl.float32) * scale).to(out_ty)
        tl.store(out_ptr + offs, out, mask=mask, eviction_policy="evict_first")
        base += stride


@triton.jit(do_not_specialize=["n_elements", "stride"])
def _scale_bwd_kernel(
    grad_ptr,
    scale_ptr,
    out_ptr,
    n_elements,
    stride,
    ALIGNED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Vectorized 0-ULP ``grad * scale`` for residual-add-scale backward."""
    pid = tl.program_id(0).to(tl.int64)
    scale = tl.load(scale_ptr).to(tl.float32)
    out_ty = out_ptr.dtype.element_ty
    base = pid * BLOCK
    while base < n_elements:
        if ALIGNED:
            base = tl.multiple_of(base, 8)
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(grad_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(out_ptr + offs, (g * scale).to(out_ty), mask=mask, eviction_policy="evict_first")
        base += stride


class _FusedResidualAddScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, hidden: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        res_c = residual.contiguous()
        hid_c = hidden.contiguous()
        out = torch.empty_like(res_c)
        n_elements = res_c.numel()
        if n_elements > 0:
            n_ctas = min(triton.cdiv(n_elements, _RES_SCALE_BLOCK), _RES_SCALE_MAX_CTAS)
            launch_triton_kernel(
                _residual_add_scale_fwd_kernel,
                (n_ctas,),
                (res_c, hid_c, scale, out, n_elements, n_ctas * _RES_SCALE_BLOCK),
                constexprs=(("ALIGNED", n_elements % 8 == 0), ("BLOCK", _RES_SCALE_BLOCK)),
                num_warps=_NORM_WARPS,
            )
        ctx.save_for_backward(scale)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (scale,) = ctx.saved_tensors
        need_res, need_hid = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_res or need_hid):
            return None, None, None
        g_c = grad_out.contiguous()
        out = torch.empty_like(g_c)
        n_elements = g_c.numel()
        if n_elements > 0:
            n_ctas = min(triton.cdiv(n_elements, _RES_SCALE_BLOCK), _RES_SCALE_MAX_CTAS)
            launch_triton_kernel(
                _scale_bwd_kernel,
                (n_ctas,),
                (g_c, scale, out, n_elements, n_ctas * _RES_SCALE_BLOCK),
                constexprs=(("ALIGNED", n_elements % 8 == 0), ("BLOCK", _RES_SCALE_BLOCK)),
                num_warps=_NORM_WARPS,
            )
        return (out if need_res else None), (out if need_hid else None), None


def fused_residual_add_scale(residual: torch.Tensor, hidden: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Bit-exact ``(residual + hidden) * scale`` fused into one vectorized CUDA pass when ``scale`` is a buffer."""
    if supports_fused_residual_add_scale(residual, hidden, scale):
        return _FusedResidualAddScale.apply(residual, hidden, scale)
    return (residual + hidden) * scale


class _TripleRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        router_scale: torch.Tensor | None,
        router_root_size: torch.Tensor | None,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_c = x.contiguous()
        w1_c = w1.contiguous()
        w2_c = w2.contiguous()
        has_router = router_scale is not None and router_root_size is not None
        r_scale_c = router_scale.contiguous() if has_router else w2_c
        r_root_c = router_root_size.contiguous() if has_router else w2_c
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
                (x_2d, rstd_1d, w2_c, r_scale_c, r_root_c, y2_2d, y3_2d, n_rows, hidden),
                constexprs=(
                    ("HAS_ROUTER_SCALE", has_router),
                    ("ALIGNED_H", hidden % 8 == 0),
                    ("BLOCK_H", block_h),
                ),
                num_warps=_NORM_WARPS,
            )

        res_skip = x_c.view(orig_shape)
        if not ctx.needs_input_grad[0]:
            ctx.mark_non_differentiable(res_skip)
        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(
                x_2d, rstd_1d, w1_c, w2_c, r_scale_c if has_router else None, r_root_c if has_router else None
            )
            ctx.orig_shape = orig_shape
            ctx.has_router = has_router
        return y1_2d.view(orig_shape), y2_2d.view(orig_shape), y3_2d.view(orig_shape), res_skip

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        dy1: torch.Tensor | None,
        dy2: torch.Tensor | None,
        dy3: torch.Tensor | None,
        dy_res: torch.Tensor | None,
    ):
        x_2d, rstd_1d, w1_c, w2_c, r_scale_c, r_root_c = ctx.saved_tensors
        has_router = ctx.has_router
        needs_dx, needs_dw1, needs_dw2, needs_dr = ctx.needs_input_grad[:4]
        n_rows, hidden = x_2d.shape
        has_dy1 = dy1 is not None
        has_dy2 = dy2 is not None
        has_dy3 = dy3 is not None
        has_dy_res = dy_res is not None
        needs_dw1 = needs_dw1 and has_dy1
        needs_dw2 = needs_dw2 and has_dy2
        needs_dr = needs_dr and has_dy3 and has_router

        if n_rows == 0 or not (needs_dx or needs_dw1 or needs_dw2 or needs_dr):
            return (
                torch.zeros(ctx.orig_shape, dtype=x_2d.dtype, device=x_2d.device) if needs_dx else None,
                torch.zeros_like(w1_c) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(w2_c) if ctx.needs_input_grad[2] else None,
                torch.zeros_like(r_scale_c) if (has_router and ctx.needs_input_grad[3]) else None,
                None,
                None,
            )

        dy1_2d = dy1.to(x_2d.dtype).contiguous().view(n_rows, hidden) if has_dy1 else x_2d
        dy2_2d = dy2.to(x_2d.dtype).contiguous().view(n_rows, hidden) if has_dy2 else x_2d
        dy3_2d = dy3.to(x_2d.dtype).contiguous().view(n_rows, hidden) if has_dy3 else x_2d
        dy_res_2d = dy_res.to(x_2d.dtype).contiguous().view(n_rows, hidden) if has_dy_res else x_2d

        dx_2d = torch.empty_like(x_2d) if needs_dx else x_2d
        dev_idx = x_2d.device.index if x_2d.device.index is not None else torch.cuda.current_device()
        n_ctas = min(device_sm_count(dev_idx), n_rows)
        rows_per_cta = triton.cdiv(n_rows, n_ctas)
        dw1_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=x_2d.device) if needs_dw1 else x_2d
        dw2_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=x_2d.device) if needs_dw2 else x_2d
        dr_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=x_2d.device) if needs_dr else x_2d

        block_h = max(128, triton.next_power_of_2(hidden))
        launch_triton_kernel(
            _triple_rmsnorm_bwd_kernel,
            (n_ctas,),
            (
                x_2d,
                rstd_1d,
                w1_c,
                w2_c,
                r_scale_c if has_router else w2_c,
                r_root_c if has_router else w2_c,
                dy1_2d,
                dy2_2d,
                dy3_2d,
                dy_res_2d,
                dx_2d,
                dw1_part,
                dw2_part,
                dr_part,
                n_rows,
                hidden,
                rows_per_cta,
            ),
            constexprs=(
                ("HAS_DY1", has_dy1),
                ("HAS_DY2", has_dy2),
                ("HAS_DY3", has_dy3),
                ("HAS_DY_RES", has_dy_res),
                ("HAS_ROUTER_SCALE", has_router),
                ("NEEDS_DX", needs_dx),
                ("NEEDS_DW1", needs_dw1),
                ("NEEDS_DW2", needs_dw2),
                ("NEEDS_DR", needs_dr),
                ("ALIGNED_H", hidden % 8 == 0),
                ("BLOCK_H", block_h),
            ),
            num_warps=_NORM_WARPS,
        )

        dx_out = dx_2d.view(ctx.orig_shape) if needs_dx else None
        dw1_out = torch.empty_like(w1_c) if needs_dw1 else (torch.zeros_like(w1_c) if ctx.needs_input_grad[1] else None)
        dw2_out = torch.empty_like(w2_c) if needs_dw2 else (torch.zeros_like(w2_c) if ctx.needs_input_grad[2] else None)
        dr_out = (
            torch.empty_like(r_scale_c)
            if needs_dr
            else (torch.zeros_like(r_scale_c) if (has_router and ctx.needs_input_grad[3]) else None)
        )
        if needs_dw1 or needs_dw2 or needs_dr:
            launch_triton_kernel(
                _reduce_partials_kernel,
                (triton.cdiv(hidden, _REDUCE_BLOCK_H),),
                (
                    dw1_part,
                    dw2_part,
                    dr_part,
                    dw1_out if needs_dw1 else w1_c,
                    dw2_out if needs_dw2 else w2_c,
                    dr_out if needs_dr else w2_c,
                    n_ctas,
                    hidden,
                ),
                constexprs=(
                    ("NEEDS_DW1", needs_dw1),
                    ("NEEDS_DW2", needs_dw2),
                    ("NEEDS_DR", needs_dr),
                    ("BLOCK_C", _REDUCE_BLOCK_H),
                ),
                num_warps=4,
            )
        return dx_out, dw1_out, dw2_out, dr_out, None, None


def triple_rmsnorm(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    eps: float,
    *,
    router_scale: torch.Tensor | None = None,
    router_root_size: torch.Tensor | None = None,
    return_residual: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compute ``(rms_norm(x, w1), rms_norm(x, w2), rms_norm(x, None)[* router_scale * router_root_size])`` sharing
    ATen's exact ``rstd``. When ``return_residual=True``, also returns a pass-through view of ``x`` so the caller's
    residual-skip gradient fuses into the single backward pass."""
    has_router = router_scale is not None and router_root_size is not None
    if (
        x.is_cuda
        and x.dtype in _SUPPORTED_DTYPES
        and x.shape[-1] <= _MAX_NORM_BLOCK_H
        and (
            not has_router
            or (
                router_scale.is_cuda
                and router_scale.dtype == x.dtype
                and isinstance(router_root_size, torch.Tensor)
                and router_root_size.is_cuda
                and router_root_size.dtype == x.dtype
            )
        )
    ):
        y1, y2, y3, res_skip = _TripleRMSNorm.apply(x, w1, w2, router_scale, router_root_size, eps)
        return (y1, y2, y3, res_skip) if return_residual else (y1, y2, y3)
    shape = (x.shape[-1],)
    y1 = torch.nn.functional.rms_norm(x, shape, w1, eps)
    y2 = torch.nn.functional.rms_norm(x, shape, w2, eps)
    y3 = torch.nn.functional.rms_norm(x, shape, None, eps)
    if has_router:
        y3 = y3 * router_scale * router_root_size
    return (y1, y2, y3, x) if return_residual else (y1, y2, y3)


@triton.jit(do_not_specialize=["n_rows", "width", "gate_stride", "up_stride", "out_stride"])
def _geglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    gate_stride,
    up_stride,
    out_stride,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    EVEN_W: tl.constexpr,
):
    """Bit-exact tanh-GELU GLU forward using ``libdevice.tanh`` and width-matched tiles via direct C-launch."""
    r0 = tl.program_id(0).to(tl.int64) * ROWS
    c0 = tl.program_id(1) * BLOCK_M
    rows = r0 + tl.arange(0, ROWS)
    cols = c0 + tl.arange(0, BLOCK_M)
    r_mask = rows < n_rows
    mask = r_mask[:, None] if EVEN_W else (r_mask[:, None] & (cols[None, :] < width))
    g = tl.load(gate_ptr + rows[:, None] * gate_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    u = tl.load(up_ptr + rows[:, None] * up_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    t = _libdevice_tanh(_GELU_SQRT_2_OVER_PI * (g + _GELU_TANH_COEFF * g * g * g))
    y = 0.5 * g * (1.0 + t) * u
    tl.store(out_ptr + rows[:, None] * out_stride + cols[None, :], y, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "width", "gate_stride", "up_stride", "dout_stride", "dgate_stride", "dup_stride"])
def _geglu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    gate_stride,
    up_stride,
    dout_stride,
    dgate_stride,
    dup_stride,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    EVEN_W: tl.constexpr,
):
    """Bit-exact tanh-GELU GLU backward matching ``GluCombine.gelu_tanh`` via direct C-launch."""
    r0 = tl.program_id(0).to(tl.int64) * ROWS
    c0 = tl.program_id(1) * BLOCK_M
    rows = r0 + tl.arange(0, ROWS)
    cols = c0 + tl.arange(0, BLOCK_M)
    r_mask = rows < n_rows
    mask = r_mask[:, None] if EVEN_W else (r_mask[:, None] & (cols[None, :] < width))
    g = tl.load(gate_ptr + rows[:, None] * gate_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    u = tl.load(up_ptr + rows[:, None] * up_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    dy = tl.load(
        dout_ptr + rows[:, None] * dout_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    t = _libdevice_tanh(_GELU_SQRT_2_OVER_PI * (g + _GELU_TANH_COEFF * g * g * g))
    act = 0.5 * g * (1.0 + t)
    inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (g * g))
    dact = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * inner_grad
    tl.store(dgate_ptr + rows[:, None] * dgate_stride + cols[None, :], dy * u * dact, mask=mask, eviction_policy="evict_first")
    tl.store(dup_ptr + rows[:, None] * dup_stride + cols[None, :], dy * act, mask=mask, eviction_policy="evict_first")


class _FusedGeGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g_c = gate.contiguous()
        u_c = up.contiguous()
        width = g_c.shape[-1]
        n_rows = g_c.numel() // width if width > 0 else 0
        out = torch.empty_like(g_c)
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(n_rows, _GEGLU_ROWS), triton.cdiv(width, _GEGLU_BLOCK_M))
            launch_triton_kernel(
                _geglu_fwd_kernel,
                grid,
                (g_c, u_c, out, n_rows, width, width, width, width),
                constexprs=(("BLOCK_M", _GEGLU_BLOCK_M), ("ROWS", _GEGLU_ROWS), ("EVEN_W", width % _GEGLU_BLOCK_M == 0)),
                num_warps=_GEGLU_WARPS,
            )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(g_c, u_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        if not (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            return None, None
        g_c, u_c = ctx.saved_tensors
        dout_c = dout.to(g_c.dtype).contiguous()
        width = g_c.shape[-1]
        n_rows = g_c.numel() // width if width > 0 else 0
        dgate = torch.empty_like(g_c)
        dup = torch.empty_like(u_c)
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(n_rows, _GEGLU_ROWS), triton.cdiv(width, _GEGLU_BLOCK_M))
            launch_triton_kernel(
                _geglu_bwd_kernel,
                grid,
                (g_c, u_c, dout_c, dgate, dup, n_rows, width, width, width, width, width, width),
                constexprs=(("BLOCK_M", _GEGLU_BLOCK_M), ("ROWS", _GEGLU_ROWS), ("EVEN_W", width % _GEGLU_BLOCK_M == 0)),
                num_warps=_GEGLU_WARPS,
            )
        return (dgate if ctx.needs_input_grad[0] else None), (dup if ctx.needs_input_grad[1] else None)


class _FusedGeGLUPacked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor) -> torch.Tensor:
        gu_c = gate_up.contiguous()
        orig_shape = gu_c.shape
        width = orig_shape[-1] // 2
        n_rows = gu_c.numel() // (2 * width) if width > 0 else 0
        out = torch.empty((*orig_shape[:-1], width), dtype=gu_c.dtype, device=gu_c.device)
        if n_rows > 0 and width > 0:
            gu_2d = gu_c.view(n_rows, 2 * width)
            gate_v = gu_2d[:, :width]
            up_v = gu_2d[:, width:]
            grid = (triton.cdiv(n_rows, _GEGLU_ROWS), triton.cdiv(width, _GEGLU_BLOCK_M))
            launch_triton_kernel(
                _geglu_fwd_kernel,
                grid,
                (gate_v, up_v, out, n_rows, width, 2 * width, 2 * width, width),
                constexprs=(("BLOCK_M", _GEGLU_BLOCK_M), ("ROWS", _GEGLU_ROWS), ("EVEN_W", width % _GEGLU_BLOCK_M == 0)),
                num_warps=_GEGLU_WARPS,
            )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(gu_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None
        (gu_c,) = ctx.saved_tensors
        dout_c = dout.to(gu_c.dtype).contiguous()
        width = gu_c.shape[-1] // 2
        n_rows = gu_c.numel() // (2 * width) if width > 0 else 0
        dgu = torch.empty_like(gu_c)
        if n_rows > 0 and width > 0:
            gu_2d = gu_c.view(n_rows, 2 * width)
            dgu_2d = dgu.view(n_rows, 2 * width)
            grid = (triton.cdiv(n_rows, _GEGLU_ROWS), triton.cdiv(width, _GEGLU_BLOCK_M))
            launch_triton_kernel(
                _geglu_bwd_kernel,
                grid,
                (
                    gu_2d[:, :width],
                    gu_2d[:, width:],
                    dout_c,
                    dgu_2d[:, :width],
                    dgu_2d[:, width:],
                    n_rows,
                    width,
                    2 * width,
                    2 * width,
                    width,
                    2 * width,
                    2 * width,
                ),
                constexprs=(("BLOCK_M", _GEGLU_BLOCK_M), ("ROWS", _GEGLU_ROWS), ("EVEN_W", width % _GEGLU_BLOCK_M == 0)),
                num_warps=_GEGLU_WARPS,
            )
        return dgu


def fused_geglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Bit-exact ``gelu(gate, approximate='tanh') * up`` using width-matched tiles and direct Triton C-launch."""
    if (
        gate.is_cuda
        and up.is_cuda
        and gate.device == up.device
        and gate.ndim >= 1
        and gate.shape == up.shape
        and gate.dtype == up.dtype
        and gate.dtype in _SUPPORTED_DTYPES
    ):
        return _FusedGeGLU.apply(gate, up)
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def fused_geglu_packed(gate_up: torch.Tensor) -> torch.Tensor:
    """Bit-exact ``gelu(gate, approximate='tanh') * up`` over packed ``[gate | up]`` via direct Triton C-launch."""
    if (
        gate_up.is_cuda
        and gate_up.ndim >= 1
        and gate_up.dtype in _SUPPORTED_DTYPES
        and gate_up.shape[-1] % 2 == 0
    ):
        return _FusedGeGLUPacked.apply(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def warm_gemma4_norm_kernels(
    hidden_size: int,
    *,
    dtype: torch.dtype,
    device: torch.device | None = None,
    mlp_width: int | None = None,
) -> None:
    """Compile Gemma 4 norm, GeGLU, and residual-add-scale kernels at load so no rank compiles mid-step."""
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if dtype not in _SUPPORTED_DTYPES or hidden_size <= 0 or hidden_size > _MAX_NORM_BLOCK_H:
        return
    x = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
    w1 = torch.ones((hidden_size,), dtype=dtype, device=device, requires_grad=True)
    w2 = torch.ones((hidden_size,), dtype=dtype, device=device, requires_grad=True)
    rs = torch.ones((hidden_size,), dtype=dtype, device=device, requires_grad=True)
    rr = torch.ones((1,), dtype=dtype, device=device)
    y1, y2, y3 = triple_rmsnorm(x, w1, w2, 1e-6)
    (y1.sum() + y2.sum() + y3.sum()).backward()
    x2 = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
    y1b, y2b, y3b, res_b = triple_rmsnorm(x2, w1, w2, 1e-6, router_scale=rs, router_root_size=rr, return_residual=True)
    (y1b.sum() + y2b.sum() + y3b.sum() + res_b.sum()).backward()
    r = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
    h = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
    fused_residual_add_scale(r, h, rr).sum().backward()
    if mlp_width is not None and mlp_width > 0:
        g = torch.zeros((4, mlp_width), dtype=dtype, device=device, requires_grad=True)
        u = torch.zeros((4, mlp_width), dtype=dtype, device=device, requires_grad=True)
        fused_geglu(g, u).sum().backward()
        gu = torch.zeros((4, 2 * mlp_width), dtype=dtype, device=device, requires_grad=True)
        fused_geglu_packed(gu).sum().backward()
