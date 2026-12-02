"""Single-pass Triton RMSNorm supporting llama and gemma casting modes and mixed bf16/fp32 weights without
materializing fp32 activation copies or an extra normalized-activation buffer for backward."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

_MAX_FUSED_HIDDEN = 8192
_NARROW_256_MAX = 256
_NARROW_512_MAX = 512
_NARROW_256_BLOCK_M = 16
_NARROW_512_BLOCK_M = 8
_NARROW_MIN_ROWS = 4096
_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _rms_norm_fwd_1d_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    hidden,
    eps,
    BLOCK_H: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
):
    """Single-row forward for hidden norms (``H > 512``)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    x_raw = tl.load(x_ptr + row * hidden + cols, mask=mask, other=0.0)
    x = x_raw.to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    normed = x * rstd
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if OFFSET_ONE:
        w = w + 1.0
    if LLAMA_CAST:
        normed_cast = normed.to(x_raw.dtype)
        y = (normed_cast.to(tl.float32) * w).to(y_ptr.dtype.element_ty)
    else:
        y = (normed * w).to(x_raw.dtype)
    tl.store(y_ptr + row * hidden + cols, y, mask=mask)


@triton.jit
def _rms_norm_fwd_2d_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
):
    """Multi-row forward for narrow QK-norms (``H <= 512``)."""
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    mask = row_mask[:, None] & col_mask[None, :]
    x_raw = tl.load(x_ptr + rows[:, None] * hidden + cols[None, :], mask=mask, other=0.0)
    x = x_raw.to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=1) / hidden + eps)
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)
    normed = x * rstd[:, None]
    w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    if OFFSET_ONE:
        w = w + 1.0
    if LLAMA_CAST:
        normed_cast = normed.to(x_raw.dtype)
        y = (normed_cast.to(tl.float32) * w[None, :]).to(y_ptr.dtype.element_ty)
    else:
        y = (normed * w[None, :]).to(x_raw.dtype)
    tl.store(y_ptr + rows[:, None] * hidden + cols[None, :], y, mask=mask)


@triton.jit
def _rms_norm_bwd_1d_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    BLOCK_H: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    """Persistent-CTA 1-D backward for hidden norms (``H > 512``)."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    if OFFSET_ONE:
        w = w + 1.0
    dw_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        x_raw = tl.load(x_ptr + row * hidden + cols, mask=col_mask, other=0.0)
        dy_raw = tl.load(dy_ptr + row * hidden + cols, mask=col_mask, other=0.0)
        rstd = tl.load(rstd_ptr + row)
        x = x_raw.to(tl.float32)
        dy = dy_raw.to(tl.float32)
        if COMPUTE_DW:
            normed = (x * rstd).to(x_raw.dtype).to(tl.float32) if LLAMA_CAST else (x * rstd)
            dw_acc += dy * normed
        if COMPUTE_DX:
            m = dy * w
            dot = tl.sum(m * x, axis=0)
            dx = rstd * (m - x * (rstd * rstd * dot / hidden))
            tl.store(dx_ptr + row * hidden + cols, dx.to(x_raw.dtype), mask=col_mask)
    if COMPUTE_DW:
        tl.store(dw_part_ptr + pid * hidden + cols, dw_acc, mask=col_mask)


@triton.jit
def _rms_norm_bwd_2d_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    """Persistent-CTA 2-D backward for narrow QK-norms (``H <= 512``)."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    if OFFSET_ONE:
        w = w + 1.0
    dw_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row_base in range(start_row, end_row, BLOCK_M):
        rows = row_base + tl.arange(0, BLOCK_M)
        row_mask = rows < end_row
        mask = row_mask[:, None] & col_mask[None, :]
        x_raw = tl.load(x_ptr + rows[:, None] * hidden + cols[None, :], mask=mask, other=0.0)
        dy_raw = tl.load(dy_ptr + rows[:, None] * hidden + cols[None, :], mask=mask, other=0.0)
        rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)
        x = x_raw.to(tl.float32)
        dy = dy_raw.to(tl.float32)
        if COMPUTE_DW:
            normed = (x * rstd[:, None]).to(x_raw.dtype).to(tl.float32) if LLAMA_CAST else (x * rstd[:, None])
            dw_acc += tl.sum(dy * normed, axis=0)
        if COMPUTE_DX:
            m = dy * w[None, :]
            dot = tl.sum(m * x, axis=1)
            dx = rstd[:, None] * (m - x * (rstd * rstd * dot / hidden)[:, None])
            tl.store(dx_ptr + rows[:, None] * hidden + cols[None, :], dx.to(x_raw.dtype), mask=mask)
    if COMPUTE_DW:
        tl.store(dw_part_ptr + pid * hidden + cols, dw_acc, mask=col_mask)


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _launch_shape(hidden: int) -> tuple[int, int, int]:
    block_h = max(32, triton.next_power_of_2(hidden))
    if hidden <= _NARROW_256_MAX:
        block_m = _NARROW_256_BLOCK_M
    elif hidden <= _NARROW_512_MAX:
        block_m = _NARROW_512_BLOCK_M
    else:
        block_m = 1
    num_warps = 4 if block_h <= 1024 else 8
    return block_m, block_h, num_warps


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, llama_cast: bool, offset_one: bool
    ) -> torch.Tensor:
        shape = x.shape
        hidden = shape[-1]
        x2d = x.reshape(-1, hidden)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        w = weight if weight.is_contiguous() else weight.contiguous()
        n_rows = x2d.shape[0]
        out_dtype = torch.promote_types(x2d.dtype, w.dtype) if llama_cast else x2d.dtype
        if n_rows == 0 or hidden == 0:
            ctx.save_for_backward(x2d, w, x2d.new_empty((0,), dtype=torch.float32))
            ctx.llama_cast = llama_cast
            ctx.offset_one = offset_one
            return x2d.new_empty(shape, dtype=out_dtype)

        y = torch.empty((n_rows, hidden), device=x2d.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=x2d.device, dtype=torch.float32)
        block_m, block_h, num_warps = _launch_shape(hidden)
        if block_m == 1:
            _rms_norm_fwd_1d_kernel[(n_rows,)](
                x2d,
                w,
                y,
                rstd,
                hidden,
                eps,
                BLOCK_H=block_h,
                LLAMA_CAST=llama_cast,
                OFFSET_ONE=offset_one,
                num_warps=num_warps,
            )
        else:
            _rms_norm_fwd_2d_kernel[(triton.cdiv(n_rows, block_m),)](
                x2d,
                w,
                y,
                rstd,
                n_rows,
                hidden,
                eps,
                BLOCK_M=block_m,
                BLOCK_H=block_h,
                LLAMA_CAST=llama_cast,
                OFFSET_ONE=offset_one,
                num_warps=num_warps,
            )
        ctx.save_for_backward(x2d, w, rstd)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        return y.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        compute_dx, compute_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        n_rows, hidden = x2d.shape
        if n_rows == 0 or hidden == 0 or not (compute_dx or compute_dw):
            dx = torch.zeros_like(x2d).view(grad_out.shape) if compute_dx else None
            dw = torch.zeros_like(w) if compute_dw else None
            return dx, dw, None, None, None

        dy2d = grad_out.reshape(n_rows, hidden)
        if not dy2d.is_contiguous():
            dy2d = dy2d.contiguous()
        block_m, block_h, num_warps = _launch_shape(hidden)
        sm_count = _sm_count(x2d.device.index or 0) if x2d.is_cuda else 1
        rows_per_cta = max(block_m, triton.cdiv(n_rows, sm_count * 2))
        n_ctas = triton.cdiv(n_rows, rows_per_cta)
        dx = torch.empty_like(x2d) if compute_dx else x2d
        dw_part = torch.empty((n_ctas, hidden), device=x2d.device, dtype=torch.float32) if compute_dw else x2d
        if block_m == 1:
            _rms_norm_bwd_1d_kernel[(n_ctas,)](
                dy2d,
                x2d,
                w,
                rstd,
                dx,
                dw_part,
                n_rows,
                hidden,
                rows_per_cta,
                BLOCK_H=block_h,
                LLAMA_CAST=ctx.llama_cast,
                OFFSET_ONE=ctx.offset_one,
                COMPUTE_DX=compute_dx,
                COMPUTE_DW=compute_dw,
                num_warps=num_warps,
            )
        else:
            _rms_norm_bwd_2d_kernel[(n_ctas,)](
                dy2d,
                x2d,
                w,
                rstd,
                dx,
                dw_part,
                n_rows,
                hidden,
                rows_per_cta,
                BLOCK_M=block_m,
                BLOCK_H=block_h,
                LLAMA_CAST=ctx.llama_cast,
                OFFSET_ONE=ctx.offset_one,
                COMPUTE_DX=compute_dx,
                COMPUTE_DW=compute_dw,
                num_warps=num_warps,
            )
        out_dx = dx.view(grad_out.shape) if compute_dx else None
        out_dw = dw_part.sum(dim=0).to(w.dtype) if compute_dw else None
        return out_dx, out_dw, None, None, None


def is_narrow_rms_norm(hidden_states: torch.Tensor) -> bool:
    """True for multi-row narrow QK-norms (``H <= 512``, ``rows >= 4096``) where 2-D Triton beats ``F.rms_norm``
    even on same-dtype bf16 inputs by avoiding PyTorch's slow two-pass ``GammaBetaBackward``."""
    hidden = hidden_states.shape[-1]
    return 0 < hidden <= _NARROW_512_MAX and (hidden_states.numel() // hidden) >= _NARROW_MIN_ROWS


def supports_fused_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor) -> bool:
    """Plain CUDA tensors within the single-block hidden width ceiling."""
    return (
        hidden_states.is_cuda
        and weight.is_cuda
        and type(hidden_states) is torch.Tensor
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
        and hidden_states.dtype in _TRITON_DTYPES
        and weight.dtype in _TRITON_DTYPES
        and 0 < hidden_states.shape[-1] <= _MAX_FUSED_HIDDEN
    )


def fused_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    casting_mode: str,
    offset: float = 0.0,
) -> torch.Tensor:
    """Single-pass Triton RMSNorm matching ``native_rms_norm_forward`` under ``casting_mode`` (``'llama'`` or
    ``'gemma'``) and ``offset`` (``0.0`` or ``1.0``)."""
    return _FusedRMSNorm.apply(hidden_states, weight, eps, casting_mode == "llama", offset == 1.0)
