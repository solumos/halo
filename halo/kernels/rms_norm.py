"""Single-pass Triton RMSNorm supporting llama and gemma casting modes, mixed bf16/fp32 weights, narrow 2-D
QK-norms, and fused residual-add Llama-mode RMSNorm without materializing extra normalized buffers for backward."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_MAX_FUSED_HIDDEN = 8192
_NARROW_256_MAX = 256
_NARROW_512_MAX = 512
_NARROW_256_BLOCK_M = 16
_NARROW_512_BLOCK_M = 8
_NARROW_MIN_ROWS = 4096
# Below ~48 MiB on same-dtype offset-0 inputs, C++ F.rms_norm has lower dispatch overhead than Triton.
_MIN_SAME_DTYPE_TRITON_BYTES = 48 * 1024 * 1024
_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def uses_triton_llama_rms_norm() -> bool:
    """Read per call so tests or A/B runs can toggle ``HALO_TRITON_LLAMA_RMS_NORM`` without reinstalling."""
    return env_flag("HALO_TRITON_LLAMA_RMS_NORM", True)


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
    EVEN_H: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
):
    """Single-row forward for hidden norms (``H > 512``)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    if EVEN_H:
        x_raw = tl.load(x_ptr + row * x_row_stride + cols, eviction_policy="evict_first")
        w = tl.load(w_ptr + cols).to(tl.float32)
    else:
        mask = cols < hidden
        x_raw = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    x = x_raw.to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    normed = x * rstd
    if OFFSET_ONE:
        w = w + 1.0
    if LLAMA_CAST:
        normed_cast = normed.to(x_raw.dtype)
        y = (normed_cast.to(tl.float32) * w).to(y_ptr.dtype.element_ty)
    else:
        y = (normed * w).to(x_raw.dtype)
    if EVEN_H:
        tl.store(y_ptr + row * hidden + cols, y, eviction_policy="evict_first")
    else:
        tl.store(y_ptr + row * hidden + cols, y, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows"])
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
    EVEN_H: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
):
    """Multi-row forward for narrow QK-norms (``H <= 512``)."""
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BLOCK_H)
    if EVEN_H:
        mask = row_mask[:, None]
        w = tl.load(w_ptr + cols).to(tl.float32)
    else:
        col_mask = cols < hidden
        mask = row_mask[:, None] & col_mask[None, :]
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    x_raw = tl.load(
        x_ptr + rows[:, None] * x_row_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
    )
    x = x_raw.to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=1) / hidden + eps)
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)
    normed = x * rstd[:, None]
    if OFFSET_ONE:
        w = w + 1.0
    if LLAMA_CAST:
        normed_cast = normed.to(x_raw.dtype)
        y = (normed_cast.to(tl.float32) * w[None, :]).to(y_ptr.dtype.element_ty)
    else:
        y = (normed * w[None, :]).to(x_raw.dtype)
    tl.store(y_ptr + rows[:, None] * hidden + cols[None, :], y, mask=mask, eviction_policy="evict_first")


@triton.jit
def _residual_add_llama_rms_norm_fwd_kernel(
    res_ptr,
    delta_ptr,
    w_ptr,
    res_out_ptr,
    norm_out_ptr,
    rstd_ptr,
    hidden,
    eps,
    BLOCK_H: tl.constexpr,
    EVEN_H: tl.constexpr,
):
    """Single-row fused ``res_out = res + delta`` and Llama-mode RMSNorm of ``res_out``."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    off = row * hidden + cols
    x_dtype = res_out_ptr.dtype.element_ty
    y_dtype = norm_out_ptr.dtype.element_ty
    if EVEN_H:
        r = tl.load(res_ptr + off, eviction_policy="evict_first").to(tl.float32)
        d = tl.load(delta_ptr + off, eviction_policy="evict_first").to(tl.float32)
        w = tl.load(w_ptr + cols).to(tl.float32)
    else:
        mask = cols < hidden
        r = tl.load(res_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        d = tl.load(delta_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    res_val = (r + d).to(x_dtype)
    x = res_val.to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    normed = (x * rstd).to(x_dtype).to(tl.float32)
    if EVEN_H:
        tl.store(res_out_ptr + off, res_val, eviction_policy="evict_first")
        tl.store(norm_out_ptr + off, (normed * w).to(y_dtype), eviction_policy="evict_first")
    else:
        tl.store(res_out_ptr + off, res_val, mask=mask, eviction_policy="evict_first")
        tl.store(norm_out_ptr + off, (normed * w).to(y_dtype), mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _rms_norm_bwd_1d_kernel(
    dy_ptr,
    dres_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_part_ptr,
    n_rows,
    dy_row_stride,
    dres_row_stride,
    x_row_stride,
    hidden,
    rows_per_cta,
    BLOCK_H: tl.constexpr,
    EVEN_H: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
    HAS_D_RES: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    """Persistent-CTA 1-D backward for hidden norms (``H > 512``) and fused residual-add RMSNorm."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    if EVEN_H:
        w = tl.load(w_ptr + cols).to(tl.float32)
    else:
        col_mask = cols < hidden
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    if OFFSET_ONE:
        w = w + 1.0
    dw_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        if EVEN_H:
            x_raw = tl.load(x_ptr + row * x_row_stride + cols, eviction_policy="evict_first")
            dy_raw = tl.load(dy_ptr + row * dy_row_stride + cols, eviction_policy="evict_first")
            if COMPUTE_DX and HAS_D_RES:
                dres = tl.load(dres_ptr + row * dres_row_stride + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            x_raw = tl.load(x_ptr + row * x_row_stride + cols, mask=col_mask, other=0.0, eviction_policy="evict_first")
            dy_raw = tl.load(
                dy_ptr + row * dy_row_stride + cols, mask=col_mask, other=0.0, eviction_policy="evict_first"
            )
            if COMPUTE_DX and HAS_D_RES:
                dres = tl.load(
                    dres_ptr + row * dres_row_stride + cols, mask=col_mask, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x = x_raw.to(tl.float32)
        dy = dy_raw.to(tl.float32)
        if COMPUTE_DW:
            normed = (x * rstd).to(x_raw.dtype).to(tl.float32) if LLAMA_CAST else (x * rstd)
            dw_acc += dy * normed
        if COMPUTE_DX:
            m = dy * w
            dot = tl.sum(m * x, axis=0)
            dx = (rstd * (m - x * (rstd * rstd * dot / hidden))).to(x_raw.dtype)
            if HAS_D_RES:
                dx = (dx.to(tl.float32) + dres).to(x_raw.dtype)
            if EVEN_H:
                tl.store(dx_ptr + row * hidden + cols, dx, eviction_policy="evict_first")
            else:
                tl.store(dx_ptr + row * hidden + cols, dx, mask=col_mask, eviction_policy="evict_first")
    if COMPUTE_DW:
        if EVEN_H:
            tl.store(dw_part_ptr + pid * hidden + cols, dw_acc)
        else:
            tl.store(dw_part_ptr + pid * hidden + cols, dw_acc, mask=col_mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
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
    EVEN_H: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    """Persistent-CTA 2-D backward for narrow QK-norms (``H <= 512``)."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    if EVEN_H:
        w = tl.load(w_ptr + cols).to(tl.float32)
    else:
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
        mask = row_mask[:, None] if EVEN_H else (row_mask[:, None] & col_mask[None, :])
        x_raw = tl.load(
            x_ptr + rows[:, None] * x_row_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
        )
        dy_raw = tl.load(
            dy_ptr + rows[:, None] * dy_row_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
        )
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
            tl.store(
                dx_ptr + rows[:, None] * hidden + cols[None, :],
                dx.to(x_raw.dtype),
                mask=mask,
                eviction_policy="evict_first",
            )
    if COMPUTE_DW:
        if EVEN_H:
            tl.store(dw_part_ptr + pid * hidden + cols, dw_acc)
        else:
            tl.store(dw_part_ptr + pid * hidden + cols, dw_acc, mask=col_mask)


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


def _bwd_grid(device: torch.device, n_rows: int, block_m: int, num_warps: int, compute_dw: bool) -> tuple[int, int]:
    if not compute_dw:
        return block_m, triton.cdiv(n_rows, block_m)
    sm_count = _sm_count(device.index or 0) if device.type == "cuda" else 1
    ctas_per_sm = 8 if num_warps <= 4 else (4 if num_warps <= 8 else 2)
    raw_rows = max(block_m, triton.cdiv(n_rows, sm_count * ctas_per_sm))
    rows_per_cta = triton.cdiv(raw_rows, block_m) * block_m
    return rows_per_cta, triton.cdiv(n_rows, rows_per_cta)


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, llama_cast: bool, offset_one: bool
    ) -> torch.Tensor:
        shape = x.shape
        hidden = shape[-1]
        x2d, x_row_stride = _as_strided_2d(x)
        w = weight if weight.is_contiguous() else weight.contiguous()
        n_rows = x2d.shape[0]
        out_dtype = torch.promote_types(x2d.dtype, w.dtype) if llama_cast else x2d.dtype
        if n_rows == 0 or hidden == 0:
            ctx.save_for_backward(x2d, w, x2d.new_empty((0,), dtype=torch.float32))
            ctx.x_row_stride = x_row_stride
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
                x_row_stride,
                hidden,
                eps,
                BLOCK_H=block_h,
                EVEN_H=hidden == block_h,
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
                x_row_stride,
                hidden,
                eps,
                BLOCK_M=block_m,
                BLOCK_H=block_h,
                EVEN_H=hidden == block_h,
                LLAMA_CAST=llama_cast,
                OFFSET_ONE=offset_one,
                num_warps=num_warps,
            )
        ctx.save_for_backward(x2d, w, rstd)
        ctx.x_row_stride = x_row_stride
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        return y.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        compute_dx, compute_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        n_rows, hidden = x2d.shape
        if n_rows == 0 or hidden == 0 or not (compute_dx or compute_dw):
            dx = torch.zeros(grad_out.shape, device=x2d.device, dtype=x2d.dtype) if compute_dx else None
            dw = torch.zeros_like(w) if compute_dw else None
            return dx, dw, None, None, None

        dy2d, dy_row_stride = _as_strided_2d(grad_out)
        x_row_stride = ctx.x_row_stride
        block_m, block_h, num_warps = _launch_shape(hidden)
        rows_per_cta, n_ctas = _bwd_grid(x2d.device, n_rows, block_m, num_warps, compute_dw)
        dx = torch.empty((n_rows, hidden), device=x2d.device, dtype=x2d.dtype) if compute_dx else x2d
        dw_part = torch.empty((n_ctas, hidden), device=x2d.device, dtype=torch.float32) if compute_dw else x2d
        if block_m == 1:
            _rms_norm_bwd_1d_kernel[(n_ctas,)](
                dy2d,
                dy2d,
                x2d,
                w,
                rstd,
                dx,
                dw_part,
                n_rows,
                dy_row_stride,
                dy_row_stride,
                x_row_stride,
                hidden,
                rows_per_cta,
                BLOCK_H=block_h,
                EVEN_H=hidden == block_h,
                LLAMA_CAST=ctx.llama_cast,
                OFFSET_ONE=ctx.offset_one,
                HAS_D_RES=False,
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
                dy_row_stride,
                x_row_stride,
                hidden,
                rows_per_cta,
                BLOCK_M=block_m,
                BLOCK_H=block_h,
                EVEN_H=hidden == block_h,
                LLAMA_CAST=ctx.llama_cast,
                OFFSET_ONE=ctx.offset_one,
                COMPUTE_DX=compute_dx,
                COMPUTE_DW=compute_dw,
                num_warps=num_warps,
            )
        out_dx = dx.view(grad_out.shape) if compute_dx else None
        if compute_dw:
            out_dw = dw_part.sum(dim=0)
            if out_dw.dtype != w.dtype:
                out_dw = out_dw.to(w.dtype)
        else:
            out_dw = None
        return out_dx, out_dw, None, None, None


class _ResidualAddLlamaRmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res_c = residual if residual.is_contiguous() else residual.contiguous()
        delta_c = delta if delta.is_contiguous() else delta.contiguous()
        w = weight if weight.is_contiguous() else weight.contiguous()
        hidden = res_c.shape[-1]
        n_rows = res_c.numel() // hidden if hidden > 0 else 0
        out_dtype = torch.promote_types(res_c.dtype, w.dtype)
        if n_rows == 0 or hidden == 0:
            res_out = res_c.new_empty(res_c.shape)
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(res_out, w, res_c.new_empty((0,), dtype=torch.float32))
            return res_out, res_c.new_empty(res_c.shape, dtype=out_dtype)

        res_out = torch.empty_like(res_c)
        norm_out = torch.empty(res_c.shape, device=res_c.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=res_c.device, dtype=torch.float32)
        _, block_h, num_warps = _launch_shape(hidden)
        _residual_add_llama_rms_norm_fwd_kernel[(n_rows,)](
            res_c.view(n_rows, hidden),
            delta_c.view(n_rows, hidden),
            w,
            res_out.view(n_rows, hidden),
            norm_out.view(n_rows, hidden),
            rstd,
            hidden,
            float(eps),
            BLOCK_H=block_h,
            EVEN_H=hidden == block_h,
            num_warps=num_warps,
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(res_out, w, rstd)
        return res_out, norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res: torch.Tensor | None, grad_norm: torch.Tensor | None):
        res_out, w, rstd = ctx.saved_tensors
        compute_dx = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        compute_dw = ctx.needs_input_grad[2]
        if grad_norm is None:
            return (
                grad_res if ctx.needs_input_grad[0] else None,
                grad_res if ctx.needs_input_grad[1] else None,
                None,
                None,
            )
        hidden = res_out.shape[-1]
        n_rows = res_out.numel() // hidden if hidden > 0 else 0
        if n_rows == 0 or hidden == 0 or not (compute_dx or compute_dw):
            d_total = torch.zeros_like(res_out) if compute_dx else None
            dw = torch.zeros_like(w) if compute_dw else None
            return (
                d_total if ctx.needs_input_grad[0] else None,
                d_total if ctx.needs_input_grad[1] else None,
                dw,
                None,
            )
        dy2d, dy_row_stride = _as_strided_2d(grad_norm)
        if grad_res is not None:
            dres2d, dres_row_stride = _as_strided_2d(grad_res)
        else:
            dres2d, dres_row_stride = dy2d, dy_row_stride
        x2d = res_out.view(n_rows, hidden)
        _, block_h, num_warps = _launch_shape(hidden)
        rows_per_cta, n_ctas = _bwd_grid(x2d.device, n_rows, 1, num_warps, compute_dw)
        dx = torch.empty((n_rows, hidden), device=x2d.device, dtype=x2d.dtype) if compute_dx else x2d
        dw_part = torch.empty((n_ctas, hidden), device=x2d.device, dtype=torch.float32) if compute_dw else x2d
        _rms_norm_bwd_1d_kernel[(n_ctas,)](
            dy2d,
            dres2d,
            x2d,
            w,
            rstd,
            dx,
            dw_part,
            n_rows,
            dy_row_stride,
            dres_row_stride,
            hidden,
            hidden,
            rows_per_cta,
            BLOCK_H=block_h,
            EVEN_H=hidden == block_h,
            LLAMA_CAST=True,
            OFFSET_ONE=False,
            HAS_D_RES=grad_res is not None,
            COMPUTE_DX=compute_dx,
            COMPUTE_DW=compute_dw,
            num_warps=num_warps,
        )
        d_total = dx.view(res_out.shape) if compute_dx else None
        if compute_dw:
            out_dw = dw_part.sum(dim=0)
            if out_dw.dtype != w.dtype:
                out_dw = out_dw.to(w.dtype)
        else:
            out_dw = None
        return (
            d_total if ctx.needs_input_grad[0] else None,
            d_total if ctx.needs_input_grad[1] else None,
            out_dw,
            None,
        )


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


def uses_fused_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor, *, offset: float = 0.0) -> bool:
    """True when Triton beats ``F.rms_norm``: mixed-dtype weights, non-zero offset, non-contiguous strided views
    (e.g. MLA ``kv_pass``), narrow multi-row QK-norms, or tensors past L2 size."""
    if (
        weight.dtype != hidden_states.dtype
        or offset != 0.0
        or not hidden_states.is_contiguous()
        or is_narrow_rms_norm(hidden_states)
    ):
        return True
    return hidden_states.numel() * hidden_states.element_size() >= _MIN_SAME_DTYPE_TRITON_BYTES


def supports_triton_llama_rms_norm(x: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """Whether ``(x, weight)`` can run on the single-pass Triton Llama-mode or residual-add RMSNorm kernel."""
    if not uses_triton_llama_rms_norm() or weight is None:
        return False
    return (
        x.numel() > 0
        and weight.ndim == 1
        and x.shape[-1] == weight.shape[0]
        and supports_fused_rms_norm(x, weight)
        and uses_fused_rms_norm(x, weight)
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


def llama_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-pass Llama-mode RMSNorm: ``(x_fp32 * rsqrt(mean(x_fp32²) + eps)).to(x.dtype) * weight``."""
    return fused_rms_norm(x, weight, eps, casting_mode="llama")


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
        or act_dtype not in _TRITON_DTYPES
        or weight_dtype not in _TRITON_DTYPES
        or not (0 < hidden_size <= _MAX_FUSED_HIDDEN)
    ):
        return
    x = torch.zeros(16, hidden_size, device=device, dtype=act_dtype, requires_grad=True)
    w = torch.ones(hidden_size, device=device, dtype=weight_dtype, requires_grad=True)
    y = llama_rms_norm(x, w, 1e-6)
    torch.autograd.grad(y.sum(), (x, w))
    if fused_residual:
        r = torch.zeros(16, hidden_size, device=device, dtype=act_dtype, requires_grad=True)
        d = torch.zeros(16, hidden_size, device=device, dtype=act_dtype, requires_grad=True)
        res_out, norm_out = residual_add_llama_rms_norm(r, d, w, 1e-6)
        torch.autograd.grad(res_out.sum() + norm_out.sum(), (r, d, w))
