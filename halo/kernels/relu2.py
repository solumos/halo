"""Fused Triton ``ReLU^2`` activation (``relu(x)^2``) for gateless MLPs and experts. Runs forward and backward in one
memory pass each, saving only ``x`` and preserving ``x.dtype`` without outer-autocast fp32 promotion."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_BLOCK = 4096
_NUM_WARPS = 8
_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def uses_fused_relu2_kernel() -> bool:
    """Read per call so tests and A/B runs can toggle the fused ``relu2`` kernel without re-patching."""
    return env_flag("HALO_FUSED_RELU2", True)


def is_relu2_activation(act_fn: object) -> bool:
    """Behavioural probe matching ``F.relu(x).pow(2)`` bit-for-bit on fp32."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = F.relu(probe).pow(2)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against relu2; treating it as non-relu2.")
        return False


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_fwd_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    # Peel interior CTAs off the boundary mask so Triton keeps 128-bit vector loads/stores despite unspecialized n.
    if base + BLOCK <= n_elements:
        x = tl.load(x_ptr + offs, eviction_policy="evict_first").to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store(out_ptr + offs, (r * r).to(out_ptr.dtype.element_ty), eviction_policy="evict_first")
    else:
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store(out_ptr + offs, (r * r).to(out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_bwd_kernel(dy_ptr, x_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    if base + BLOCK <= n_elements:
        dy = tl.load(dy_ptr + offs, eviction_policy="evict_first").to(tl.float32)
        x = tl.load(x_ptr + offs, eviction_policy="evict_first").to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), eviction_policy="evict_first")
    else:
        mask = offs < n_elements
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")


def _launch_relu2_fwd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    n = x_c.numel()
    if n > 0:
        dev_idx = x_c.device.index if x_c.is_cuda else -1
        align_or = ((x_c.data_ptr() | out.data_ptr()) & 15) | (n >> 31)
        gx = triton.cdiv(n, _BLOCK)
        key = (_relu2_fwd_kernel, dev_idx, x_c.dtype, _BLOCK, _NUM_WARPS)
        args = (x_c, out, n)
        if not try_direct_launch(_relu2_fwd_kernel, gx, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _relu2_fwd_kernel, (gx,), key, dev_idx, align_or, args, {"BLOCK": _BLOCK, "num_warps": _NUM_WARPS}
            )
    return x_c, out


class _FusedReLU2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_c, out = _launch_relu2_fwd(x)
        ctx.save_for_backward(x_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (x_c,) = ctx.saved_tensors
        dy_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        dx = torch.empty_like(x_c)
        n = x_c.numel()
        if n > 0:
            dev_idx = x_c.device.index if x_c.is_cuda else -1
            align_or = ((dy_c.data_ptr() | x_c.data_ptr() | dx.data_ptr()) & 15) | (n >> 31)
            gx = triton.cdiv(n, _BLOCK)
            key = (_relu2_bwd_kernel, dev_idx, x_c.dtype, _BLOCK, _NUM_WARPS)
            args = (dy_c, x_c, dx, n)
            if not try_direct_launch(_relu2_bwd_kernel, gx, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _relu2_bwd_kernel, (gx,), key, dev_idx, align_or, args, {"BLOCK": _BLOCK, "num_warps": _NUM_WARPS}
                )
        return dx


@torch.compiler.disable
def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    """Fused ``relu(x)^2`` on CUDA for bf16/fp16/fp32, preserving ``x.dtype``; falls back to eager off CUDA or when
    ``HALO_FUSED_RELU2=0``."""
    if (
        x.is_cuda
        and x.dtype in _SUPPORTED_DTYPES
        and (type(x) is torch.Tensor or type(x.data) is torch.Tensor)
        and uses_fused_relu2_kernel()
    ):
        if not torch.is_grad_enabled() or not x.requires_grad:
            return _launch_relu2_fwd(x)[1]
        return _FusedReLU2.apply(x)
    with torch.amp.autocast(x.device.type, enabled=False):
        return F.relu(x).pow(2)


def warm_relu2_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile forward and backward ``relu2`` kernels for ``dtype`` so no step compiles mid-run. Rank-local."""
    if not uses_fused_relu2_kernel() or device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return
    x = torch.zeros((_BLOCK,), device=device, dtype=dtype, requires_grad=True)
    out = fused_relu2(x)
    torch.autograd.grad(out, (x,), torch.ones_like(out))
