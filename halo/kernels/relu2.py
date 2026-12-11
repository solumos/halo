"""Fused Triton ``ReLU^2`` activation (``relu(x)^2``) for gateless MLPs and experts. Runs forward and backward in one
memory pass each, saving only ``x`` and preserving ``x.dtype`` without outer-autocast fp32 promotion."""

from __future__ import annotations

import logging
import math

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
        tl.store(out_ptr + offs, (r * r).to(out_ptr.dtype.element_ty))
    else:
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store(out_ptr + offs, (r * r).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_bwd_kernel(dy_ptr, x_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr, EMIT_ACT_INPLACE: tl.constexpr = False):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    if base + BLOCK <= n_elements:
        dy = tl.load(dy_ptr + offs, eviction_policy="evict_first").to(tl.float32)
        x = tl.load(x_ptr + offs, eviction_policy="evict_first").to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty))
        if EMIT_ACT_INPLACE:
            r = tl.maximum(x, 0.0)
            tl.store(dy_ptr + offs, (r * r).to(dy_ptr.dtype.element_ty))
    else:
        mask = offs < n_elements
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        if EMIT_ACT_INPLACE:
            r = tl.maximum(x, 0.0)
            tl.store(dy_ptr + offs, (r * r).to(dy_ptr.dtype.element_ty), mask=mask)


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


def _launch_relu2_bwd(
    dy_c: torch.Tensor, x_c: torch.Tensor, dx: torch.Tensor, *, emit_act_inplace: bool = False
) -> None:
    n = x_c.numel()
    if n <= 0:
        return
    dev_idx = x_c.device.index if x_c.is_cuda else -1
    align_or = ((dy_c.data_ptr() | x_c.data_ptr() | dx.data_ptr()) & 15) | (n >> 31)
    gx = triton.cdiv(n, _BLOCK)
    key = (_relu2_bwd_kernel, dev_idx, x_c.dtype, dy_c.dtype, _BLOCK, _NUM_WARPS, emit_act_inplace)
    args = (dy_c, x_c, dx, n)
    if not try_direct_launch(_relu2_bwd_kernel, gx, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _relu2_bwd_kernel,
            (gx,),
            key,
            dev_idx,
            align_or,
            args,
            {"BLOCK": _BLOCK, "EMIT_ACT_INPLACE": emit_act_inplace, "num_warps": _NUM_WARPS},
        )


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
        _launch_relu2_bwd(dy_c, x_c, dx, emit_act_inplace=False)
        return dx


_RELU2_DOWN_BWD_CHUNK_MIN_ROWS = 32768
_RELU2_DOWN_BWD_CHUNK_ROWS = 16384


class _FusedReLU2DownProj(torch.autograd.Function):
    """Fused ``relu(x)^2 -> down_proj`` dropping ``relu2_out`` from saved activations and overwriting ``d_act``
    in-place with recomputed ``act`` during backward (zero extra HBM read or temp buffer)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, skip_fwd: bool) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(math.prod(x_shape[:-1]), x_shape[-1])
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        out_shape = (*x_shape[:-1], weight.shape[0])
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x_c, weight)
        ctx.x_shape = x_shape
        if skip_fwd:
            return x_c.new_empty(1).expand(out_shape)
        if x_c.numel() == 0:
            return x_c.new_empty(out_shape)
        _, act = _launch_relu2_fwd(x_c)
        with torch.amp.autocast(x_c.device.type, enabled=False):
            w_mm = weight if weight.dtype == act.dtype else weight.to(act.dtype)
            out = torch.mm(act, w_mm.t()).view(out_shape)
        del act
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        x_c, weight = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if grad_out is None or not (need_x or need_w):
            return None, None, None
        n_rows = math.prod(ctx.x_shape[:-1])
        inter = ctx.x_shape[-1]
        if n_rows == 0 or inter == 0:
            dx = torch.zeros(ctx.x_shape, device=x_c.device, dtype=x_c.dtype) if need_x else None
            dw = torch.zeros_like(weight) if need_w else None
            return dx, dw, None
        with torch.amp.autocast(x_c.device.type, enabled=False):
            go_2d = grad_out.reshape(n_rows, weight.shape[0])
            if go_2d.dtype != x_c.dtype:
                go_2d = go_2d.to(x_c.dtype)
            elif 0 in go_2d.stride():
                go_2d = go_2d.contiguous()
            w_mm = weight if weight.dtype == x_c.dtype else weight.to(x_c.dtype)
            if not need_x:
                _, act = _launch_relu2_fwd(x_c)
                if weight.dtype == torch.float32 and x_c.is_cuda and x_c.dtype in (torch.bfloat16, torch.float16):
                    dw = torch.mm(go_2d.t(), act, out_dtype=torch.float32)
                else:
                    dw = torch.mm(go_2d.t(), act)
                    if dw.dtype != weight.dtype:
                        dw = dw.to(weight.dtype)
                del act
                return None, dw, None
            dx_2d = torch.empty_like(x_c)
            dw: torch.Tensor | None = None
            if n_rows >= _RELU2_DOWN_BWD_CHUNK_MIN_ROWS:
                use_f32_acc = need_w and x_c.is_cuda and x_c.dtype in (torch.bfloat16, torch.float16)
                dw_acc = (
                    torch.zeros(
                        (weight.shape[0], inter),
                        device=x_c.device,
                        dtype=torch.float32 if use_f32_acc else x_c.dtype,
                    )
                    if need_w
                    else None
                )
                for start in range(0, n_rows, _RELU2_DOWN_BWD_CHUNK_ROWS):
                    end = min(start + _RELU2_DOWN_BWD_CHUNK_ROWS, n_rows)
                    go_c = go_2d[start:end]
                    d_act = torch.mm(go_c, w_mm)
                    _launch_relu2_bwd(d_act, x_c[start:end], dx_2d[start:end], emit_act_inplace=need_w)
                    if dw_acc is not None:
                        if use_f32_acc:
                            dw_acc.add_(torch.mm(go_c.t(), d_act, out_dtype=torch.float32))
                        else:
                            dw_acc.addmm_(go_c.t(), d_act)
                    del d_act
                if dw_acc is not None:
                    dw = dw_acc if dw_acc.dtype == weight.dtype else dw_acc.to(weight.dtype)
            else:
                d_act = torch.mm(go_2d, w_mm)
                _launch_relu2_bwd(d_act, x_c, dx_2d, emit_act_inplace=need_w)
                if need_w:
                    if weight.dtype == torch.float32 and x_c.is_cuda and x_c.dtype in (torch.bfloat16, torch.float16):
                        dw = torch.mm(go_2d.t(), d_act, out_dtype=torch.float32)
                    else:
                        dw = torch.mm(go_2d.t(), d_act)
                        if dw.dtype != weight.dtype:
                            dw = dw.to(weight.dtype)
                del d_act
        return dx_2d.view(ctx.x_shape), dw, None


@torch.compiler.disable
def fused_relu2_down_proj(x: torch.Tensor, weight: torch.Tensor, *, skip_fwd: bool = False) -> torch.Tensor:
    """Fused ``relu(x)^2 -> linear(weight)`` dropping ``relu2_out`` from saved activations and skipping forward on
    Pass-2 terminal recompute when ``skip_fwd=True``."""
    if (
        x.is_cuda
        and weight.is_cuda
        and weight.device == x.device
        and x.dtype in _SUPPORTED_DTYPES
        and weight.dtype in _SUPPORTED_DTYPES
        and not (torch.is_autocast_enabled("cuda") and x.dtype != torch.get_autocast_dtype("cuda"))
        and (type(x) is torch.Tensor or type(x.data) is torch.Tensor)
        and (type(weight) is torch.Tensor or type(weight.data) is torch.Tensor)
        and uses_fused_relu2_kernel()
        and torch.is_grad_enabled()
        and (x.requires_grad or weight.requires_grad)
    ):
        return _FusedReLU2DownProj.apply(x, weight, skip_fwd)
    return F.linear(fused_relu2(x), weight)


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
    """Compile forward and backward ``relu2`` kernels (including ``EMIT_ACT_INPLACE=True``) so no step JITs."""
    if not uses_fused_relu2_kernel() or device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return
    x = torch.zeros((_BLOCK,), device=device, dtype=dtype, requires_grad=True)
    out = fused_relu2(x)
    torch.autograd.grad(out, (x,), torch.ones_like(out))
    x2 = torch.zeros((32, 64), device=device, dtype=dtype, requires_grad=True)
    w2 = torch.ones((32, 64), device=device, dtype=dtype, requires_grad=True)
    out2 = fused_relu2_down_proj(x2, w2)
    torch.autograd.grad(out2, (x2, w2), torch.ones_like(out2))


def relu2_forward(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused Triton ``relu(x)^2`` forward, returning ``(x_contiguous, out)``."""
    return _launch_relu2_fwd(x)


def relu2_backward(
    grad_out: torch.Tensor, x: torch.Tensor, dx: torch.Tensor, *, emit_act_inplace: bool = False
) -> torch.Tensor:
    """Launch fused Triton ``relu(x)^2`` backward, optionally overwriting ``grad_out`` with recomputed ``relu(x)^2``."""
    go_c = grad_out.contiguous()
    _launch_relu2_bwd(go_c, x, dx, emit_act_inplace=emit_act_inplace)
    return go_c
