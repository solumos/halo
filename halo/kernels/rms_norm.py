"""Single-pass Triton Llama-mode RMSNorm and fused residual-add RMSNorm kernels. Forward and backward use fixed
grids of persistent programs (loading the weight once per program, with atomic-free partial-sum reduction in
backward), so runs stay deterministic and one compile per ``(act_dtype, weight_dtype, BLOCK_H)`` serves every shape."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_HIDDEN_SIZE = 8192
_FWD_MAX_PROGRAMS = 512
_BWD_MAX_PROGRAMS = 256
_DW_REDUCE_BLOCK_C = 256
# Below ~48 MiB (L2-resident short sequences or low-rank MLA norms), Triton dispatch exceeds C++ F.rms_norm.
_MIN_TRITON_BYTES = 48 * 1024 * 1024


def uses_triton_llama_rms_norm() -> bool:
    """Read per call so tests or A/B runs can toggle ``HALO_TRITON_LLAMA_RMS_NORM`` without reinstalling."""
    return env_flag("HALO_TRITON_LLAMA_RMS_NORM", True)


def _num_warps(block_h: int) -> int:
    if block_h <= 256:
        return 2
    if block_h <= 1024:
        return 4
    return 8


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    return type(tensor.data) is torch.Tensor and not hasattr(tensor, "_local_tensor")


def _as_strided_2d(x: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """View ``x`` as ``(n_rows, hidden_size)`` with uniform row stride without copying when possible; else ``None``."""
    if x.ndim == 0 or x.stride(-1) != 1:
        return None
    hidden = x.shape[-1]
    if x.ndim == 1:
        return x.view(1, hidden), hidden
    if x.ndim == 2:
        return x, x.stride(0)
    row_stride = x.stride(-2)
    expected = row_stride
    for dim in range(x.ndim - 2, 0, -1):
        expected *= x.shape[dim]
        if x.stride(dim - 1) != expected:
            return None
    return x.as_strided((x.numel() // hidden, hidden), (row_stride, 1)), row_stride


def supports_triton_llama_rms_norm(x: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """Whether ``(x, weight)`` can run on the single-pass Triton Llama-mode RMSNorm kernel."""
    if not uses_triton_llama_rms_norm() or weight is None:
        return False
    if not x.is_cuda or x.numel() == 0 or not _is_plain_tensor(x) or not _is_plain_tensor(weight):
        return False
    if x.dtype not in _SUPPORTED_DTYPES or weight.dtype not in _SUPPORTED_DTYPES:
        return False
    if not weight.is_contiguous() or weight.ndim != 1 or x.shape[-1] != weight.shape[0]:
        return False
    if x.numel() * x.element_size() < _MIN_TRITON_BYTES:
        return False
    return 0 < x.shape[-1] <= _MAX_HIDDEN_SIZE and _as_strided_2d(x) is not None


@triton.jit(do_not_specialize=["n_rows", "n_programs", "x_row_stride"])
def _llama_rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    n_programs,
    x_row_stride,
    hidden_size,
    eps,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    zero64 = tl.zeros((), dtype=tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden_size
    x_dtype = x_ptr.dtype.element_ty
    y_dtype = y_ptr.dtype.element_ty
    inv_h = 1.0 / hidden_size

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    for row in range(pid, n_rows, n_programs):
        row64 = row + zero64
        x = tl.load(x_ptr + row64 * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) * inv_h + eps)
        tl.store(rstd_ptr + row64, rstd)
        normed = (x * rstd).to(x_dtype).to(tl.float32)
        tl.store(y_ptr + row64 * hidden_size + cols, (normed * w).to(y_dtype), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_programs"])
def _residual_add_llama_rms_norm_fwd_kernel(
    res_ptr,
    delta_ptr,
    w_ptr,
    res_out_ptr,
    norm_out_ptr,
    rstd_ptr,
    n_rows,
    n_programs,
    hidden_size,
    eps,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    zero64 = tl.zeros((), dtype=tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden_size
    x_dtype = res_out_ptr.dtype.element_ty
    y_dtype = norm_out_ptr.dtype.element_ty
    inv_h = 1.0 / hidden_size

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    for row in range(pid, n_rows, n_programs):
        row64 = row + zero64
        off = row64 * hidden_size + cols
        r = tl.load(res_ptr + off, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(delta_ptr + off, mask=mask, other=0.0).to(tl.float32)
        res_val = (r + d).to(x_dtype)
        tl.store(res_out_ptr + off, res_val, mask=mask)

        x = res_val.to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) * inv_h + eps)
        tl.store(rstd_ptr + row64, rstd)
        normed = (x * rstd).to(x_dtype).to(tl.float32)
        tl.store(norm_out_ptr + off, (normed * w).to(y_dtype), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_programs", "x_row_stride"])
def _llama_rms_norm_bwd_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dres_ptr,
    dx_ptr,
    dw_partial_ptr,
    n_rows,
    n_programs,
    x_row_stride,
    hidden_size,
    HAS_D_RES: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    pid64 = pid.to(tl.int64)
    zero64 = tl.zeros((), dtype=tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden_size
    x_dtype = x_ptr.dtype.element_ty

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if COMPUTE_DW:
        dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    inv_h = 1.0 / hidden_size
    for row in range(pid, n_rows, n_programs):
        row64 = row + zero64
        rstd = tl.load(rstd_ptr + row64)
        x = tl.load(x_ptr + row64 * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row64 * hidden_size + cols, mask=mask, other=0.0).to(tl.float32)
        if COMPUTE_DW:
            normed = (x * rstd).to(x_dtype).to(tl.float32)
            dw_acc += dy * normed
        m = dy * w
        c = tl.sum(m * x, axis=0) * (rstd * rstd * inv_h)
        dx = ((m - x * c) * rstd).to(x_dtype)
        if HAS_D_RES:
            dres = tl.load(dres_ptr + row64 * hidden_size + cols, mask=mask, other=0.0).to(tl.float32)
            dx = (dx.to(tl.float32) + dres).to(x_dtype)
        tl.store(dx_ptr + row64 * hidden_size + cols, dx, mask=mask)

    if COMPUTE_DW:
        tl.store(dw_partial_ptr + pid64 * hidden_size + cols, dw_acc, mask=mask)


@triton.jit(do_not_specialize=["n_partials", "hidden_size"])
def _sum_dw_partial_kernel(
    dw_partial_ptr,
    dw_out_ptr,
    n_partials,
    hidden_size,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < hidden_size
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for p in range(0, n_partials):
        acc += tl.load(dw_partial_ptr + p * hidden_size + cols, mask=mask, other=0.0)
    tl.store(dw_out_ptr + cols, acc.to(dw_out_ptr.dtype.element_ty), mask=mask)


def _run_backward(
    x_2d: torch.Tensor,
    x_row_stride: int,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    grad_out: torch.Tensor,
    grad_res: torch.Tensor | None,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_rows, hidden = x_2d.shape
    dy_2d = grad_out.contiguous().view(n_rows, hidden)
    dres_2d = grad_res.contiguous().view(n_rows, hidden) if grad_res is not None else dy_2d
    dx_2d = torch.empty((n_rows, hidden), device=x_2d.device, dtype=x_2d.dtype)
    n_programs = min(n_rows, _BWD_MAX_PROGRAMS)
    dw_partial = (
        torch.empty((n_programs, hidden), device=x_2d.device, dtype=torch.float32)
        if need_dw
        else weight
    )
    block_h = triton.next_power_of_2(hidden)
    _llama_rms_norm_bwd_kernel[(n_programs,)](
        x_2d,
        weight,
        rstd,
        dy_2d,
        dres_2d,
        dx_2d,
        dw_partial,
        n_rows,
        n_programs,
        x_row_stride,
        hidden,
        HAS_D_RES=grad_res is not None,
        COMPUTE_DW=need_dw,
        BLOCK_H=block_h,
        num_warps=_num_warps(block_h),
    )
    if not need_dw:
        return dx_2d, None
    dw = torch.empty_like(weight)
    _sum_dw_partial_kernel[(triton.cdiv(hidden, _DW_REDUCE_BLOCK_C),)](
        dw_partial,
        dw,
        n_programs,
        hidden,
        BLOCK_C=_DW_REDUCE_BLOCK_C,
        num_warps=4,
    )
    return dx_2d, dw


class _LlamaRmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        strided = _as_strided_2d(x.detach())
        if strided is None:
            x_c = x.contiguous()
            x_2d, row_stride = x_c.view(-1, x.shape[-1]), x.shape[-1]
            saved_x = x_c
        else:
            x_2d, row_stride = strided
            saved_x = x
        n_rows, hidden = x_2d.shape
        out_dtype = torch.promote_types(x.dtype, weight.dtype)
        y_2d = torch.empty((n_rows, hidden), device=x.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_h = triton.next_power_of_2(hidden)
        n_programs = min(n_rows, _FWD_MAX_PROGRAMS)
        _llama_rms_norm_fwd_kernel[(n_programs,)](
            x_2d,
            weight,
            y_2d,
            rstd,
            n_rows,
            n_programs,
            row_stride,
            hidden,
            float(eps),
            BLOCK_H=block_h,
            num_warps=_num_warps(block_h),
        )
        ctx.save_for_backward(saved_x, weight, rstd)
        return y_2d.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        saved_x, weight, rstd = ctx.saved_tensors
        strided = _as_strided_2d(saved_x.detach())
        if strided is None:
            x_c = saved_x.contiguous()
            x_2d, row_stride = x_c.view(-1, saved_x.shape[-1]), saved_x.shape[-1]
        else:
            x_2d, row_stride = strided
        dx_2d, dw = _run_backward(x_2d, row_stride, weight, rstd, grad_out, None, ctx.needs_input_grad[1])
        return dx_2d.view(saved_x.shape), dw, None


class _ResidualAddLlamaRmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res_c = residual.contiguous()
        delta_c = delta.contiguous()
        hidden = res_c.shape[-1]
        n_rows = res_c.numel() // hidden
        out_dtype = torch.promote_types(res_c.dtype, weight.dtype)
        res_out = torch.empty_like(res_c)
        norm_out = torch.empty(res_c.shape, device=res_c.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=res_c.device, dtype=torch.float32)
        block_h = triton.next_power_of_2(hidden)
        n_programs = min(n_rows, _FWD_MAX_PROGRAMS)
        _residual_add_llama_rms_norm_fwd_kernel[(n_programs,)](
            res_c.view(n_rows, hidden),
            delta_c.view(n_rows, hidden),
            weight,
            res_out.view(n_rows, hidden),
            norm_out.view(n_rows, hidden),
            rstd,
            n_rows,
            n_programs,
            hidden,
            float(eps),
            BLOCK_H=block_h,
            num_warps=_num_warps(block_h),
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(res_out, weight, rstd)
        return res_out, norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res: torch.Tensor | None, grad_norm: torch.Tensor | None):
        res_out, weight, rstd = ctx.saved_tensors
        if grad_norm is None:
            return grad_res, grad_res, None, None
        hidden = res_out.shape[-1]
        n_rows = res_out.numel() // hidden
        dx_2d, dw = _run_backward(
            res_out.view(n_rows, hidden),
            hidden,
            weight,
            rstd,
            grad_norm,
            grad_res,
            ctx.needs_input_grad[2],
        )
        d_total = dx_2d.view(res_out.shape)
        return d_total, d_total, dw, None


def llama_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-pass Llama-mode RMSNorm: ``(x_fp32 * rsqrt(mean(x_fp32²) + eps)).to(x.dtype) * weight``."""
    return _LlamaRmsNorm.apply(x, weight, eps)


def residual_add_llama_rms_norm(
    residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``res = residual + delta`` and Llama-mode RMSNorm of ``res`` in one pass; returns ``(res, norm)``."""
    return _ResidualAddLlamaRmsNorm.apply(residual, delta, weight, eps)


def warm_llama_rms_norm_kernels(
    device: torch.device,
    act_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    hidden_size: int,
    *,
    fused_residual: bool = False,
) -> None:
    """Compile forward and backward Triton Llama-mode RMSNorm kernels for one row so training steps never JIT."""
    if (
        not uses_triton_llama_rms_norm()
        or act_dtype not in _SUPPORTED_DTYPES
        or weight_dtype not in _SUPPORTED_DTYPES
        or not (0 < hidden_size <= _MAX_HIDDEN_SIZE)
    ):
        return
    x = torch.zeros(1, hidden_size, device=device, dtype=act_dtype, requires_grad=True)
    w = torch.ones(hidden_size, device=device, dtype=weight_dtype, requires_grad=True)
    y = llama_rms_norm(x, w, 1e-6)
    torch.autograd.grad(y.sum(), (x, w))
    if fused_residual:
        r = torch.zeros(1, hidden_size, device=device, dtype=act_dtype, requires_grad=True)
        d = torch.zeros(1, hidden_size, device=device, dtype=act_dtype, requires_grad=True)
        res_out, norm_out = residual_add_llama_rms_norm(r, d, w, 1e-6)
        torch.autograd.grad(res_out.sum() + norm_out.sum(), (r, d, w))
