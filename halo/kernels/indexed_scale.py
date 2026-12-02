"""Privatized Triton ``values * scale[indices]`` for MoE router per-expert scaling.

Eliminates severe L2 bf16 atomic contention in PyTorch's ``indexing_backward_kernel_stride_1`` when tens of thousands
of routed ``(token, top_k)`` entries backprop into a small ``[num_experts]`` parameter (e.g., Gemma 4's 128-element
``per_expert_scale``)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_N = 512
_BWD_MAX_CTAS = 64
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def supports_indexed_scale(values: torch.Tensor, scale: torch.Tensor, indices: torch.Tensor) -> bool:
    """Whether ``(values, scale, indices)`` qualifies for the privatized Triton kernel."""
    return (
        values.is_cuda
        and scale.is_cuda
        and indices.is_cuda
        and scale.ndim == 1
        and values.shape == indices.shape
        and values.dtype in _SUPPORTED_DTYPES
        and scale.dtype in _SUPPORTED_DTYPES
        and indices.dtype in (torch.int32, torch.int64)
        and scale.numel() > 0
    )


@triton.jit(do_not_specialize=["n_elements"])
def _indexed_scale_fwd_kernel(
    val_ptr,
    scale_ptr,
    idx_ptr,
    out_ptr,
    n_elements,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < n_elements
    val = tl.load(val_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
    sc = tl.load(scale_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (val * sc).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements", "elems_per_cta", "num_scales"])
def _indexed_scale_bwd_kernel(
    dy_ptr,
    val_ptr,
    scale_ptr,
    idx_ptr,
    dval_ptr,
    dscale_part_ptr,
    n_elements,
    elems_per_cta,
    num_scales,
    BLOCK_N: tl.constexpr,
    COMPUTE_DVAL: tl.constexpr,
    COMPUTE_DSCALE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    start = pid * elems_per_cta
    end = tl.minimum(start + elems_per_cta, n_elements)
    part_base = dscale_part_ptr + pid * num_scales

    for base in range(start, end, BLOCK_N):
        offs = base + tl.arange(0, BLOCK_N)
        mask = offs < end
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
        if COMPUTE_DVAL:
            sc = tl.load(scale_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            tl.store(dval_ptr + offs, (dy * sc).to(dval_ptr.dtype.element_ty), mask=mask)
        if COMPUTE_DSCALE:
            val = tl.load(val_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.atomic_add(part_base + idx, dy * val, mask=mask)


class _IndexedScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values: torch.Tensor, scale: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        out_dtype = torch.promote_types(values.dtype, scale.dtype)
        n_elements = values.numel()
        if n_elements == 0:
            ctx.save_for_backward(values, scale, indices)
            return torch.empty_like(values, dtype=out_dtype)

        val_c = values.contiguous()
        scale_c = scale.contiguous()
        idx_c = indices.contiguous()
        out = torch.empty(val_c.shape, device=val_c.device, dtype=out_dtype)
        grid = (triton.cdiv(n_elements, _BLOCK_N),)
        _indexed_scale_fwd_kernel[grid](val_c, scale_c, idx_c, out, n_elements, BLOCK_N=_BLOCK_N, num_warps=4)
        ctx.save_for_backward(val_c, scale_c, idx_c)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        val_c, scale_c, idx_c = ctx.saved_tensors
        need_dval, need_dscale = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        n_elements = val_c.numel()
        if n_elements == 0:
            return (
                torch.empty_like(val_c) if need_dval else None,
                torch.zeros_like(scale_c) if need_dscale else None,
                None,
            )

        dy_c = dy.contiguous()
        num_scales = scale_c.numel()
        num_blocks = triton.cdiv(n_elements, _BLOCK_N)
        num_ctas = min(_BWD_MAX_CTAS, num_blocks)
        elems_per_cta = triton.cdiv(num_blocks, num_ctas) * _BLOCK_N

        dval = torch.empty_like(val_c) if need_dval else val_c
        dscale_part = (
            torch.zeros((num_ctas, num_scales), device=scale_c.device, dtype=torch.float32)
            if need_dscale
            else scale_c
        )
        _indexed_scale_bwd_kernel[(num_ctas,)](
            dy_c,
            val_c,
            scale_c,
            idx_c,
            dval,
            dscale_part,
            n_elements,
            elems_per_cta,
            num_scales,
            BLOCK_N=_BLOCK_N,
            COMPUTE_DVAL=need_dval,
            COMPUTE_DSCALE=need_dscale,
            num_warps=4,
        )
        dscale = dscale_part.sum(dim=0).to(scale_c.dtype) if need_dscale else None
        return (dval if need_dval else None), dscale, None


def indexed_scale(values: torch.Tensor, scale: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Compute ``values * scale[indices]`` with privatized fp32 gradient reduction into ``scale``."""
    if supports_indexed_scale(values, scale, indices):
        return _IndexedScale.apply(values, scale, indices)
    return values * scale[indices]


def warm_indexed_scale_kernels(*, dtype: torch.dtype, device: torch.device | None = None) -> None:
    """Precompile the forward and backward ``indexed_scale`` Triton kernels."""
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    values = torch.zeros((16, 4), device=device, dtype=torch.float32, requires_grad=True)
    scale = torch.ones((16,), device=device, dtype=dtype, requires_grad=True)
    indices = torch.zeros((16, 4), device=device, dtype=torch.long)
    indexed_scale(values, scale, indices).sum().backward()
