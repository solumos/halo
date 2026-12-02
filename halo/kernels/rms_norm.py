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
_DW_REDUCE_BLOCK_R = 32
_DW_REDUCE_BLOCK_C = 128
_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _rms_norm_fwd_1d_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    x_row_stride,
    hidden,
    eps,
    BLOCK_H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
):
    """Single-row forward for hidden norms (``H > 512``)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    x_raw = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0)
    x = x_raw.to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    normed = x * rstd
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if OFFSET_ONE:
            w = w + 1.0
        if LLAMA_CAST:
            normed_cast = normed.to(x_raw.dtype)
            y = (normed_cast.to(tl.float32) * w).to(y_ptr.dtype.element_ty)
        else:
            y = (normed * w).to(x_raw.dtype)
    else:
        y = normed.to(x_raw.dtype)
    tl.store(y_ptr + row * hidden + cols, y, mask=mask)


@triton.jit
def _rms_norm_fwd_2d_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    x_row_stride,
    hidden,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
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
    x_raw = tl.load(x_ptr + rows[:, None] * x_row_stride + cols[None, :], mask=mask, other=0.0)
    x = x_raw.to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=1) / hidden + eps)
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)
    normed = x * rstd[:, None]
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        if OFFSET_ONE:
            w = w + 1.0
        if LLAMA_CAST:
            normed_cast = normed.to(x_raw.dtype)
            y = (normed_cast.to(tl.float32) * w[None, :]).to(y_ptr.dtype.element_ty)
        else:
            y = (normed * w[None, :]).to(x_raw.dtype)
    else:
        y = normed.to(x_raw.dtype)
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
    dy_row_stride,
    x_row_stride,
    hidden,
    rows_per_cta,
    BLOCK_H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    """Persistent-CTA 1-D backward for hidden norms (``H > 512``)."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        if OFFSET_ONE:
            w = w + 1.0
    dw_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        x_raw = tl.load(x_ptr + row * x_row_stride + cols, mask=col_mask, other=0.0)
        dy_raw = tl.load(dy_ptr + row * dy_row_stride + cols, mask=col_mask, other=0.0)
        rstd = tl.load(rstd_ptr + row)
        x = x_raw.to(tl.float32)
        dy = dy_raw.to(tl.float32)
        if COMPUTE_DW:
            normed = (x * rstd).to(x_raw.dtype).to(tl.float32) if LLAMA_CAST else (x * rstd)
            dw_acc += dy * normed
        if COMPUTE_DX:
            m = dy * w if HAS_WEIGHT else dy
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
    dy_row_stride,
    x_row_stride,
    hidden,
    rows_per_cta,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    """Persistent-CTA 2-D backward for narrow QK-norms (``H <= 512``)."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    if HAS_WEIGHT:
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
        x_raw = tl.load(x_ptr + rows[:, None] * x_row_stride + cols[None, :], mask=mask, other=0.0)
        dy_raw = tl.load(dy_ptr + rows[:, None] * dy_row_stride + cols[None, :], mask=mask, other=0.0)
        rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)
        x = x_raw.to(tl.float32)
        dy = dy_raw.to(tl.float32)
        if COMPUTE_DW:
            normed = (x * rstd[:, None]).to(x_raw.dtype).to(tl.float32) if LLAMA_CAST else (x * rstd[:, None])
            dw_acc += tl.sum(dy * normed, axis=0)
        if COMPUTE_DX:
            m = dy * w[None, :] if HAS_WEIGHT else dy
            dot = tl.sum(m * x, axis=1)
            dx = rstd[:, None] * (m - x * (rstd * rstd * dot / hidden)[:, None])
            tl.store(dx_ptr + rows[:, None] * hidden + cols[None, :], dx.to(x_raw.dtype), mask=mask)
    if COMPUTE_DW:
        tl.store(dw_part_ptr + pid * hidden + cols, dw_acc, mask=col_mask)


@triton.jit
def _rms_norm_dw_reduce_kernel(
    dw_part_ptr,
    dw_ptr,
    n_ctas,
    hidden,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-launch fp32 reduction + cast of partial CTA weight gradients into ``dw_ptr.dtype``."""
    col_start = tl.program_id(0) * BLOCK_C
    cols = col_start + tl.arange(0, BLOCK_C)
    col_mask = cols < hidden
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for r_base in range(0, n_ctas, BLOCK_R):
        rows = r_base + tl.arange(0, BLOCK_R)
        row_mask = rows < n_ctas
        mask = row_mask[:, None] & col_mask[None, :]
        tile = tl.load(dw_part_ptr + rows[:, None] * hidden + cols[None, :], mask=mask, other=0.0)
        acc += tl.sum(tile, axis=0)
    tl.store(dw_ptr + cols, acc.to(dw_ptr.dtype.element_ty), mask=col_mask)


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _as_strided_2d(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """View ``(*leading, hidden)`` as a 2-D ``(n_rows, hidden)`` tensor with uniform row stride and unit last-dim
    stride without copying (e.g. split/chunk outputs such as MLA ``compressed_kv`` or Qwen3.5 ``q_norm``)."""
    hidden = x.shape[-1]
    n_rows = x.numel() // hidden if hidden > 0 else 0
    if x.is_contiguous():
        return x.view(n_rows, hidden), hidden
    if n_rows > 0 and x.stride(-1) == 1:
        row_stride: int | None = None
        expected = 0
        uniform = True
        for dim in range(x.ndim - 2, -1, -1):
            size = x.shape[dim]
            if size == 1:
                continue
            stride = x.stride(dim)
            if row_stride is None:
                row_stride = stride
                expected = stride * size
            elif stride == expected:
                expected *= size
            else:
                uniform = False
                break
        if uniform:
            eff_stride = hidden if row_stride is None else row_stride
            return x.as_strided((n_rows, hidden), (eff_stride, 1)), eff_stride
    contig = x.contiguous()
    return contig.view(n_rows, hidden), hidden


def _launch_shape(hidden: int) -> tuple[int, int, int]:
    block_h = max(32, triton.next_power_of_2(hidden))
    if hidden <= _NARROW_256_MAX:
        block_m = _NARROW_256_BLOCK_M
    elif hidden <= _NARROW_512_MAX:
        block_m = _NARROW_512_BLOCK_M
    else:
        block_m = 1
    num_warps = 4 if block_h <= 1024 else (8 if block_h <= 4096 else 16)
    return block_m, block_h, num_warps


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, llama_cast: bool, offset_one: bool
    ) -> torch.Tensor:
        shape = x.shape
        hidden = shape[-1]
        x2d, x_row_stride = _as_strided_2d(x)
        has_weight = weight is not None
        w = (weight if weight.is_contiguous() else weight.contiguous()) if has_weight else None
        n_rows = x2d.shape[0]
        out_dtype = torch.promote_types(x2d.dtype, w.dtype) if (has_weight and llama_cast) else x2d.dtype
        if n_rows == 0 or hidden == 0:
            ctx.save_for_backward(x2d, w, x2d.new_empty((0,), dtype=torch.float32))
            ctx.x_row_stride = x_row_stride
            ctx.has_weight = has_weight
            ctx.llama_cast = llama_cast
            ctx.offset_one = offset_one
            return x2d.new_empty(shape, dtype=out_dtype)

        y = torch.empty((n_rows, hidden), device=x2d.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=x2d.device, dtype=torch.float32)
        w_ptr = w if has_weight else x2d
        block_m, block_h, num_warps = _launch_shape(hidden)
        if block_m == 1:
            _rms_norm_fwd_1d_kernel[(n_rows,)](
                x2d,
                w_ptr,
                y,
                rstd,
                x_row_stride,
                hidden,
                eps,
                BLOCK_H=block_h,
                HAS_WEIGHT=has_weight,
                LLAMA_CAST=llama_cast,
                OFFSET_ONE=offset_one,
                num_warps=num_warps,
            )
        else:
            _rms_norm_fwd_2d_kernel[(triton.cdiv(n_rows, block_m),)](
                x2d,
                w_ptr,
                y,
                rstd,
                n_rows,
                x_row_stride,
                hidden,
                eps,
                BLOCK_M=block_m,
                BLOCK_H=block_h,
                HAS_WEIGHT=has_weight,
                LLAMA_CAST=llama_cast,
                OFFSET_ONE=offset_one,
                num_warps=num_warps,
            )
        ctx.save_for_backward(x2d, w, rstd)
        ctx.x_row_stride = x_row_stride
        ctx.has_weight = has_weight
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        return y.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        has_weight = ctx.has_weight
        compute_dx = ctx.needs_input_grad[0]
        compute_dw = has_weight and ctx.needs_input_grad[1]
        n_rows, hidden = x2d.shape
        if n_rows == 0 or hidden == 0 or not (compute_dx or compute_dw):
            dx = torch.zeros(grad_out.shape, device=x2d.device, dtype=x2d.dtype) if compute_dx else None
            dw = torch.zeros_like(w) if compute_dw else None
            return dx, dw, None, None, None

        dy2d, dy_row_stride = _as_strided_2d(grad_out)
        x_row_stride = ctx.x_row_stride
        w_ptr = w if has_weight else x2d
        block_m, block_h, num_warps = _launch_shape(hidden)
        if not compute_dw:
            rows_per_cta = block_m
            n_ctas = triton.cdiv(n_rows, block_m)
        else:
            sm_count = _sm_count(x2d.device.index or 0) if x2d.is_cuda else 1
            ctas_per_sm = 8 if num_warps <= 4 else (4 if num_warps <= 8 else 2)
            raw_rows = max(block_m, triton.cdiv(n_rows, sm_count * ctas_per_sm))
            rows_per_cta = triton.cdiv(raw_rows, block_m) * block_m
            n_ctas = triton.cdiv(n_rows, rows_per_cta)
        dx = torch.empty((n_rows, hidden), device=x2d.device, dtype=x2d.dtype) if compute_dx else x2d
        dw_part = torch.empty((n_ctas, hidden), device=x2d.device, dtype=torch.float32) if compute_dw else x2d
        if block_m == 1:
            _rms_norm_bwd_1d_kernel[(n_ctas,)](
                dy2d,
                x2d,
                w_ptr,
                rstd,
                dx,
                dw_part,
                n_rows,
                dy_row_stride,
                x_row_stride,
                hidden,
                rows_per_cta,
                BLOCK_H=block_h,
                HAS_WEIGHT=has_weight,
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
                w_ptr,
                rstd,
                dx,
                dw_part,
                n_rows,
                dy_row_stride,
                x_row_stride,
                hidden,
                rows_per_cta,
                BLOCK_M=block_m,
                BLOCK_H=block_h,
                HAS_WEIGHT=has_weight,
                LLAMA_CAST=ctx.llama_cast,
                OFFSET_ONE=ctx.offset_one,
                COMPUTE_DX=compute_dx,
                COMPUTE_DW=compute_dw,
                num_warps=num_warps,
            )
        out_dx = dx.view(grad_out.shape) if compute_dx else None
        if compute_dw:
            out_dw = torch.empty_like(w)
            block_c = min(_DW_REDUCE_BLOCK_C, max(32, triton.next_power_of_2(hidden)))
            _rms_norm_dw_reduce_kernel[(triton.cdiv(hidden, block_c),)](
                dw_part,
                out_dw,
                n_ctas,
                hidden,
                BLOCK_R=_DW_REDUCE_BLOCK_R,
                BLOCK_C=block_c,
                num_warps=4,
            )
        else:
            out_dw = None
        return out_dx, out_dw, None, None, None


def is_narrow_rms_norm(hidden_states: torch.Tensor) -> bool:
    """True for multi-row narrow QK-norms (``H <= 512``, ``rows >= 4096``) where 2-D Triton beats ``F.rms_norm``
    even on same-dtype bf16 inputs by avoiding PyTorch's slow two-pass ``GammaBetaBackward``."""
    hidden = hidden_states.shape[-1]
    return 0 < hidden <= _NARROW_512_MAX and (hidden_states.numel() // hidden) >= _NARROW_MIN_ROWS


def supports_fused_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """Plain CUDA tensors within the single-block hidden width ceiling (``weight=None`` for weightless norms)."""
    if not (
        hidden_states.is_cuda
        and type(hidden_states) is torch.Tensor
        and hidden_states.dtype in _TRITON_DTYPES
        and 0 < hidden_states.shape[-1] <= _MAX_FUSED_HIDDEN
    ):
        return False
    if weight is None:
        return True
    return weight.is_cuda and type(weight) in (torch.Tensor, torch.nn.Parameter) and weight.dtype in _TRITON_DTYPES


def fused_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    casting_mode: str,
    offset: float = 0.0,
) -> torch.Tensor:
    """Single-pass Triton RMSNorm matching ``native_rms_norm_forward`` under ``casting_mode`` (``'llama'`` or
    ``'gemma'``) and ``offset`` (``0.0`` or ``1.0``); ``weight=None`` runs weightless RMSNorm."""
    return _FusedRMSNorm.apply(hidden_states, weight, eps, casting_mode == "llama", offset == 1.0)
