"""Single-pass Triton RMSNorm supporting llama and gemma casting modes, mixed bf16/fp32 weights, narrow 2-D
QK-norms, fused residual-add Llama-mode RMSNorm, and fused dual MLA Q/KV-norm + split without extra buffers."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.hardware import device_sm_count
from halo.kernels.triton_launch import launch_triton_kernel, supports_pdl, try_direct_launch

_MAX_FUSED_HIDDEN = 8192
_ATEN_FWD_MAX_HIDDEN = 4096
_NARROW_256_MAX = 256
_NARROW_512_MAX = 512
_NARROW_256_BLOCK_M = 16
_NARROW_512_BLOCK_M = 8
_NARROW_MIN_ROWS = 4096
# Below ~48 MiB on same-dtype gemma inputs, single-kernel C++ F.rms_norm has lower dispatch overhead than Triton.
_MIN_SAME_DTYPE_TRITON_BYTES = 48 * 1024 * 1024
# Llama mode falls back to 2-fwd/3-bwd F.rms_norm(x, None) * weight; direct-launched Triton wins from 32 MiB (T>=4096)
# with grad and 16 MiB (T>=2048) under no_grad (Pass 1).
_MIN_SAME_DTYPE_LLAMA_TRITON_BYTES = 32 * 1024 * 1024
_MIN_SAME_DTYPE_LLAMA_NO_GRAD_BYTES = 16 * 1024 * 1024
# Fused residual-add + RMSNorm saves a full residual R+W pass and 5+ launches, winning from T >= 1024 (8 MiB @ H=4096)
# in llama mode and above 52 MiB (~10k+ tokens @ H=2816/2880) in same-dtype gemma mode where ATen wins below.
_MIN_SAME_DTYPE_RES_NORM_BYTES = 8 * 1024 * 1024
_MIN_SAME_DTYPE_GEMMA_RES_NORM_BYTES = 52 * 1024 * 1024
_RES_NORM_MULTI_ROW_MIN_ROWS = 4096
_RES_NORM_ROWS_PER_CTA = 4
_SPLIT_TILE_BLOCK_0 = 2048
_SPLIT_TILE_BLOCK_1 = 1024
_SPLIT_TILE_MAX_HIDDEN = _SPLIT_TILE_BLOCK_0 + _SPLIT_TILE_BLOCK_1
_TRITON_DTYPES = frozenset((torch.bfloat16, torch.float16, torch.float32))


def _uses_split_tile(hidden: int) -> bool:
    """True for ``2048 < hidden <= 3072`` (e.g. GPT-OSS 2880, Gemma 4 2816) where ``2048 + 1024`` avoids 30% padding."""
    return _SPLIT_TILE_BLOCK_0 < hidden <= _SPLIT_TILE_MAX_HIDDEN


def uses_triton_llama_rms_norm() -> bool:
    """Read per call so tests or A/B runs can toggle ``HALO_TRITON_LLAMA_RMS_NORM`` without reinstalling."""
    return env_flag("HALO_TRITON_LLAMA_RMS_NORM", True)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _rms_norm_fwd_1d_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    x_row_stride,
    hidden,
    rows_per_cta,
    eps,
    BLOCK_H: tl.constexpr,
    EVEN_H: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
):
    """Multi-row forward for hidden norms (``H > 512``) with hoisted weight ``w``."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    inv_hidden = (1.0 / BLOCK_H) if EVEN_H else (1.0 / hidden)
    if EVEN_H:
        w = tl.load(w_ptr + cols).to(tl.float32)
    else:
        mask = cols < hidden
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if OFFSET_ONE:
        w = w + 1.0
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        if EVEN_H:
            x_raw = tl.load(x_ptr + row * x_row_stride + cols, eviction_policy="evict_first")
        else:
            x_raw = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        x = x_raw.to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) * inv_hidden + eps)
        if SAVE_RSTD:
            tl.store(rstd_ptr + row, rstd)
        normed = x * rstd
        if LLAMA_CAST:
            normed_cast = normed.to(x_raw.dtype)
            y = (normed_cast.to(tl.float32) * w).to(y_ptr.dtype.element_ty)
        else:
            y = (normed * w).to(x_raw.dtype)
        if EVEN_H:
            tl.store(y_ptr + row * hidden + cols, y)
        else:
            tl.store(y_ptr + row * hidden + cols, y, mask=mask)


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
    SAVE_RSTD: tl.constexpr,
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
    if SAVE_RSTD:
        tl.store(rstd_ptr + rows, rstd, mask=row_mask)
    normed = x * rstd[:, None]
    if OFFSET_ONE:
        w = w + 1.0
    if LLAMA_CAST:
        normed_cast = normed.to(x_raw.dtype)
        y = (normed_cast.to(tl.float32) * w[None, :]).to(y_ptr.dtype.element_ty)
    else:
        y = (normed * w[None, :]).to(x_raw.dtype)
    tl.store(y_ptr + rows[:, None] * hidden + cols[None, :], y, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _residual_add_rms_norm_fwd_kernel(
    res_ptr,
    delta_ptr,
    w_ptr,
    res_out_ptr,
    norm_out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    eps,
    BLOCK_H: tl.constexpr,
    EVEN_H: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
):
    """Multi-row fused ``res_out = res + delta`` and llama/gemma-mode RMSNorm of ``res_out`` with hoisted ``w``."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    x_dtype = res_out_ptr.dtype.element_ty
    y_dtype = norm_out_ptr.dtype.element_ty
    inv_hidden = (1.0 / BLOCK_H) if EVEN_H else (1.0 / hidden)
    if EVEN_H:
        w = tl.load(w_ptr + cols).to(tl.float32)
    else:
        mask = cols < hidden
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if OFFSET_ONE:
        w = w + 1.0
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        off = row * hidden + cols
        if EVEN_H:
            r = tl.load(res_ptr + off, eviction_policy="evict_first").to(tl.float32)
            d = tl.load(delta_ptr + off, eviction_policy="evict_first").to(tl.float32)
        else:
            r = tl.load(res_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            d = tl.load(delta_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        res_val = (r + d).to(x_dtype)
        # Store res_out with evict_first before tl.sum so the write overlaps reduction while norm_out stays L2-hot.
        if EVEN_H:
            tl.store(res_out_ptr + off, res_val, eviction_policy="evict_first")
        else:
            tl.store(res_out_ptr + off, res_val, mask=mask, eviction_policy="evict_first")
        x = res_val.to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) * inv_hidden + eps)
        if SAVE_RSTD:
            tl.store(rstd_ptr + row, rstd)
        if LLAMA_CAST:
            normed = (x * rstd).to(x_dtype).to(tl.float32)
            y = (normed * w).to(y_dtype)
        else:
            y = (x * rstd * w).to(y_dtype)
        if EVEN_H:
            tl.store(norm_out_ptr + off, y)
        else:
            tl.store(norm_out_ptr + off, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _residual_add_rms_norm_split_fwd_kernel(
    res_ptr,
    delta_ptr,
    w_ptr,
    res_out_ptr,
    norm_out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    eps,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
    EVEN_1: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
):
    """Split-tile (``2048 + 1024``) fused residual-add + RMSNorm: 100% unmasked prefix and minimal tail padding."""
    pid = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, BLOCK_0)
    cols1 = tl.arange(0, BLOCK_1)
    rem = hidden - BLOCK_0
    x_dtype = res_out_ptr.dtype.element_ty
    y_dtype = norm_out_ptr.dtype.element_ty
    inv_hidden = 1.0 / hidden
    W_IS_FP32: tl.constexpr = w_ptr.dtype.element_ty == tl.float32
    w0_raw = tl.load(w_ptr + cols0)
    if EVEN_1:
        w1_raw = tl.load(w_ptr + BLOCK_0 + cols1)
    else:
        mask1 = cols1 < rem
        w1_raw = tl.load(w_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0)
    if W_IS_FP32 and OFFSET_ONE:
        w0_raw = w0_raw + 1.0
        w1_raw = w1_raw + 1.0
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        row_off = row * hidden
        off0 = row_off + cols0
        off1 = row_off + BLOCK_0 + cols1
        # Overlap tile-0 and tile-1 loads in flight before storing res_out so 1-CTA/SM grids avoid load serialization.
        r0 = tl.load(res_ptr + off0, eviction_policy="evict_first").to(tl.float32)
        d0 = tl.load(delta_ptr + off0, eviction_policy="evict_first").to(tl.float32)
        if EVEN_1:
            r1 = tl.load(res_ptr + off1, eviction_policy="evict_first").to(tl.float32)
            d1 = tl.load(delta_ptr + off1, eviction_policy="evict_first").to(tl.float32)
        else:
            r1 = tl.load(res_ptr + off1, mask=mask1, other=0.0, eviction_policy="evict_first").to(tl.float32)
            d1 = tl.load(delta_ptr + off1, mask=mask1, other=0.0, eviction_policy="evict_first").to(tl.float32)
        res0 = (r0 + d0).to(x_dtype)
        res1 = (r1 + d1).to(x_dtype)
        tl.store(res_out_ptr + off0, res0, eviction_policy="evict_first")
        if EVEN_1:
            tl.store(res_out_ptr + off1, res1, eviction_policy="evict_first")
        else:
            tl.store(res_out_ptr + off1, res1, mask=mask1, eviction_policy="evict_first")
        x0 = res0.to(tl.float32)
        x1 = res1.to(tl.float32)
        ss = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
        rstd = tl.math.rsqrt(ss * inv_hidden + eps)
        if SAVE_RSTD:
            tl.store(rstd_ptr + row, rstd)
        w0 = w0_raw if W_IS_FP32 else w0_raw.to(tl.float32)
        if (not W_IS_FP32) and OFFSET_ONE:
            w0 = w0 + 1.0
        y0 = ((x0 * rstd).to(x_dtype).to(tl.float32) * w0).to(y_dtype) if LLAMA_CAST else (x0 * rstd * w0).to(x_dtype)
        tl.store(norm_out_ptr + off0, y0)
        w1 = w1_raw if W_IS_FP32 else w1_raw.to(tl.float32)
        if (not W_IS_FP32) and OFFSET_ONE:
            w1 = w1 + 1.0
        y1 = ((x1 * rstd).to(x_dtype).to(tl.float32) * w1).to(y_dtype) if LLAMA_CAST else (x1 * rstd * w1).to(x_dtype)
        if EVEN_1:
            tl.store(norm_out_ptr + off1, y1)
        else:
            tl.store(norm_out_ptr + off1, y1, mask=mask1)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _rms_norm_scale_with_rstd_fwd_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    y_ptr,
    n_rows,
    x_row_stride,
    hidden,
    rows_per_cta,
    BLOCK_H: tl.constexpr,
    EVEN_H: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
):
    """Reduction-free RMSNorm scaling from Pass-1 ``(x, rstd)``: zero ``tl.sum``, zero ``rsqrt``, zero barriers."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    x_dtype = x_ptr.dtype.element_ty
    y_dtype = y_ptr.dtype.element_ty
    if EVEN_H:
        w = tl.load(w_ptr + cols).to(tl.float32)
    else:
        mask = cols < hidden
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if OFFSET_ONE:
        w = w + 1.0
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        x_off = row * x_row_stride + cols
        y_off = row * hidden + cols
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        if EVEN_H:
            x = tl.load(x_ptr + x_off, eviction_policy="evict_first").to(tl.float32)
        else:
            x = tl.load(x_ptr + x_off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if LLAMA_CAST:
            normed = (x * rstd).to(x_dtype).to(tl.float32)
            y = (normed * w).to(y_dtype)
        else:
            y = (x * rstd * w).to(y_dtype)
        if EVEN_H:
            tl.store(y_ptr + y_off, y)
        else:
            tl.store(y_ptr + y_off, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _rms_norm_scale_with_rstd_split_fwd_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    y_ptr,
    n_rows,
    x_row_stride,
    hidden,
    rows_per_cta,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
    EVEN_1: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
):
    """Split-tile (2048+1024) reduction-free RMSNorm scaling from Pass-1 ``(x, rstd)``: zero barriers."""
    pid = tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, BLOCK_0)
    c1 = BLOCK_0 + tl.arange(0, BLOCK_1)
    m1 = c1 < hidden
    x_dtype = x_ptr.dtype.element_ty
    y_dtype = y_ptr.dtype.element_ty
    W_IS_FP32: tl.constexpr = w_ptr.dtype.element_ty == tl.float32
    w0_raw = tl.load(w_ptr + c0)
    w1_raw = tl.load(w_ptr + c1) if EVEN_1 else tl.load(w_ptr + c1, mask=m1, other=0.0)
    if W_IS_FP32 and OFFSET_ONE:
        w0_raw = w0_raw + 1.0
        w1_raw = w1_raw + 1.0
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        x_base = row * x_row_stride
        y_base = row * hidden
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x0 = tl.load(x_ptr + x_base + c0, eviction_policy="evict_first").to(tl.float32)
        w0 = w0_raw if W_IS_FP32 else w0_raw.to(tl.float32)
        if (not W_IS_FP32) and OFFSET_ONE:
            w0 = w0 + 1.0
        y0 = ((x0 * rstd).to(x_dtype).to(tl.float32) * w0).to(y_dtype) if LLAMA_CAST else (x0 * rstd * w0).to(y_dtype)
        tl.store(y_ptr + y_base + c0, y0)
        x1 = (
            tl.load(x_ptr + x_base + c1, eviction_policy="evict_first")
            if EVEN_1
            else tl.load(x_ptr + x_base + c1, mask=m1, other=0.0, eviction_policy="evict_first")
        ).to(tl.float32)
        w1 = w1_raw if W_IS_FP32 else w1_raw.to(tl.float32)
        if (not W_IS_FP32) and OFFSET_ONE:
            w1 = w1 + 1.0
        y1 = ((x1 * rstd).to(x_dtype).to(tl.float32) * w1).to(y_dtype) if LLAMA_CAST else (x1 * rstd * w1).to(y_dtype)
        if EVEN_1:
            tl.store(y_ptr + y_base + c1, y1)
        else:
            tl.store(y_ptr + y_base + c1, y1, mask=m1)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _residual_add_rms_norm_scale_with_rstd_fwd_kernel(
    res_ptr,
    delta_ptr,
    w_ptr,
    rstd_ptr,
    res_out_ptr,
    norm_out_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    BLOCK_H: tl.constexpr,
    EVEN_H: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
):
    """Reduction-free chained Pass-2 replay: ``res_out = (r + d).to(x_dtype)`` + scaling from Pass-1 ``rstd``."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    x_dtype = res_out_ptr.dtype.element_ty
    y_dtype = norm_out_ptr.dtype.element_ty
    if EVEN_H:
        w = tl.load(w_ptr + cols).to(tl.float32)
    else:
        mask = cols < hidden
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if OFFSET_ONE:
        w = w + 1.0
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        off = row * hidden + cols
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        if EVEN_H:
            r = tl.load(res_ptr + off, eviction_policy="evict_first").to(tl.float32)
            d = tl.load(delta_ptr + off, eviction_policy="evict_first").to(tl.float32)
        else:
            r = tl.load(res_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            d = tl.load(delta_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        res_val = (r + d).to(x_dtype)
        if EVEN_H:
            tl.store(res_out_ptr + off, res_val, eviction_policy="evict_first")
        else:
            tl.store(res_out_ptr + off, res_val, mask=mask, eviction_policy="evict_first")
        x = res_val.to(tl.float32)
        y = ((x * rstd).to(x_dtype).to(tl.float32) * w).to(y_dtype) if LLAMA_CAST else (x * rstd * w).to(x_dtype)
        if EVEN_H:
            tl.store(norm_out_ptr + off, y)
        else:
            tl.store(norm_out_ptr + off, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _residual_add_rms_norm_scale_with_rstd_split_fwd_kernel(
    res_ptr,
    delta_ptr,
    w_ptr,
    rstd_ptr,
    res_out_ptr,
    norm_out_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
    EVEN_1: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
):
    """Split-tile (2048+1024) reduction-free chained Pass-2 replay from Pass-1 ``rstd``: zero barriers."""
    pid = tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, BLOCK_0)
    c1 = BLOCK_0 + tl.arange(0, BLOCK_1)
    m1 = c1 < hidden
    x_dtype = res_out_ptr.dtype.element_ty
    y_dtype = norm_out_ptr.dtype.element_ty
    W_IS_FP32: tl.constexpr = w_ptr.dtype.element_ty == tl.float32
    w0_raw = tl.load(w_ptr + c0)
    w1_raw = tl.load(w_ptr + c1) if EVEN_1 else tl.load(w_ptr + c1, mask=m1, other=0.0)
    if W_IS_FP32 and OFFSET_ONE:
        w0_raw = w0_raw + 1.0
        w1_raw = w1_raw + 1.0
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        base = row * hidden
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        # Complete tile 0 before loading tile 1 (no reduction) to stay well under the 4-warp register ceiling.
        r0 = tl.load(res_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        d0 = tl.load(delta_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        rv0 = (r0 + d0).to(x_dtype)
        tl.store(res_out_ptr + base + c0, rv0, eviction_policy="evict_first")
        x0 = rv0.to(tl.float32)
        w0 = w0_raw if W_IS_FP32 else w0_raw.to(tl.float32)
        if (not W_IS_FP32) and OFFSET_ONE:
            w0 = w0 + 1.0
        y0 = ((x0 * rstd).to(x_dtype).to(tl.float32) * w0).to(y_dtype) if LLAMA_CAST else (x0 * rstd * w0).to(y_dtype)
        tl.store(norm_out_ptr + base + c0, y0)
        if EVEN_1:
            r1 = tl.load(res_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
            d1 = tl.load(delta_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        else:
            r1 = tl.load(res_ptr + base + c1, mask=m1, other=0.0, eviction_policy="evict_first").to(tl.float32)
            d1 = tl.load(delta_ptr + base + c1, mask=m1, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rv1 = (r1 + d1).to(x_dtype)
        if EVEN_1:
            tl.store(res_out_ptr + base + c1, rv1, eviction_policy="evict_first")
        else:
            tl.store(res_out_ptr + base + c1, rv1, mask=m1, eviction_policy="evict_first")
        x1 = rv1.to(tl.float32)
        w1 = w1_raw if W_IS_FP32 else w1_raw.to(tl.float32)
        if (not W_IS_FP32) and OFFSET_ONE:
            w1 = w1 + 1.0
        y1 = ((x1 * rstd).to(x_dtype).to(tl.float32) * w1).to(y_dtype) if LLAMA_CAST else (x1 * rstd * w1).to(y_dtype)
        if EVEN_1:
            tl.store(norm_out_ptr + base + c1, y1)
        else:
            tl.store(norm_out_ptr + base + c1, y1, mask=m1)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _rms_norm_bwd_1d_kernel(
    dy_ptr,
    dres_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_part_ptr,
    db_part_ptr,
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
    COMPUTE_DB: tl.constexpr,
    FUSED_DW_DB: tl.constexpr,
    EMIT_Y_INPLACE: tl.constexpr = False,
):
    """Persistent-CTA 1-D backward for hidden norms (``H > 512``) and fused residual-add RMSNorm."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    W_IS_FP32: tl.constexpr = w_ptr.dtype.element_ty == tl.float32
    if EVEN_H:
        w_raw = tl.load(w_ptr + cols)
    else:
        col_mask = cols < hidden
        w_raw = tl.load(w_ptr + cols, mask=col_mask, other=0.0)
    if W_IS_FP32 and OFFSET_ONE:
        w_raw = w_raw + 1.0
    dw_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    if COMPUTE_DB:
        db_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    inv_hidden = (1.0 / BLOCK_H) if EVEN_H else (1.0 / hidden)
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        if EVEN_H:
            x_raw = tl.load(x_ptr + row * x_row_stride + cols, eviction_policy="evict_first")
            dy_raw = tl.load(dy_ptr + row * dy_row_stride + cols, eviction_policy="evict_first")
            if HAS_D_RES and COMPUTE_DX:
                dres_raw = tl.load(dres_ptr + row * dres_row_stride + cols, eviction_policy="evict_first")
        else:
            x_raw = tl.load(x_ptr + row * x_row_stride + cols, mask=col_mask, other=0.0, eviction_policy="evict_first")
            dy_raw = tl.load(
                dy_ptr + row * dy_row_stride + cols, mask=col_mask, other=0.0, eviction_policy="evict_first"
            )
            if HAS_D_RES and COMPUTE_DX:
                dres_raw = tl.load(
                    dres_ptr + row * dres_row_stride + cols,
                    mask=col_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                )
        rstd = tl.load(rstd_ptr + row)
        x = x_raw.to(tl.float32)
        dy = dy_raw.to(tl.float32)
        if COMPUTE_DW or EMIT_Y_INPLACE:
            normed = (x * rstd).to(x_raw.dtype).to(tl.float32) if LLAMA_CAST else (x * rstd)
        if COMPUTE_DW:
            dw_acc += dy * normed
        if COMPUTE_DX or EMIT_Y_INPLACE:
            w = w_raw if W_IS_FP32 else w_raw.to(tl.float32)
            if (not W_IS_FP32) and OFFSET_ONE:
                w = w + 1.0
        if EMIT_Y_INPLACE:
            y_val = (normed * w).to(dy_ptr.dtype.element_ty)
            if EVEN_H:
                tl.store(dy_ptr + row * dy_row_stride + cols, y_val)
            else:
                tl.store(dy_ptr + row * dy_row_stride + cols, y_val, mask=col_mask)
        if COMPUTE_DX:
            m = dy * w
            dot = tl.sum(m * x, axis=0)
            dx = (rstd * (m - x * (rstd * rstd * dot * inv_hidden))).to(x_raw.dtype)
            if HAS_D_RES:
                dx = (dx.to(tl.float32) + dres_raw.to(tl.float32)).to(x_raw.dtype)
            if COMPUTE_DB:
                db_acc += dx.to(tl.float32)
            if EVEN_H:
                tl.store(dx_ptr + row * hidden + cols, dx)
            else:
                tl.store(dx_ptr + row * hidden + cols, dx, mask=col_mask)
    if FUSED_DW_DB:
        row_off = pid * (2 * hidden)
        if EVEN_H:
            tl.store(dw_part_ptr + row_off + cols, dw_acc)
            tl.store(dw_part_ptr + row_off + hidden + cols, db_acc)
        else:
            tl.store(dw_part_ptr + row_off + cols, dw_acc, mask=col_mask)
            tl.store(dw_part_ptr + row_off + hidden + cols, db_acc, mask=col_mask)
    else:
        if COMPUTE_DW:
            if EVEN_H:
                tl.store(dw_part_ptr + pid * hidden + cols, dw_acc)
            else:
                tl.store(dw_part_ptr + pid * hidden + cols, dw_acc, mask=col_mask)
        if COMPUTE_DB:
            if EVEN_H:
                tl.store(db_part_ptr + pid * hidden + cols, db_acc)
            else:
                tl.store(db_part_ptr + pid * hidden + cols, db_acc, mask=col_mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _rms_norm_bwd_split_1d_kernel(
    dy_ptr,
    dres_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_part_ptr,
    db_part_ptr,
    n_rows,
    dy_row_stride,
    dres_row_stride,
    x_row_stride,
    hidden,
    rows_per_cta,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
    EVEN_1: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    OFFSET_ONE: tl.constexpr,
    HAS_D_RES: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    COMPUTE_DB: tl.constexpr,
    FUSED_DW_DB: tl.constexpr,
    EMIT_Y_INPLACE: tl.constexpr = False,
):
    """Split-tile (``2048 + 1024``) persistent-CTA backward: unmasked prefix, zero dead warps, fused ``dw_db``."""
    pid = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, BLOCK_0)
    cols1 = tl.arange(0, BLOCK_1)
    rem = hidden - BLOCK_0
    W_IS_FP32: tl.constexpr = w_ptr.dtype.element_ty == tl.float32
    w0_raw = tl.load(w_ptr + cols0)
    if EVEN_1:
        w1_raw = tl.load(w_ptr + BLOCK_0 + cols1)
    else:
        mask1 = cols1 < rem
        w1_raw = tl.load(w_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0)
    if W_IS_FP32 and OFFSET_ONE:
        w0_raw = w0_raw + 1.0
        w1_raw = w1_raw + 1.0
    dw0_acc = tl.zeros([BLOCK_0], dtype=tl.float32)
    dw1_acc = tl.zeros([BLOCK_1], dtype=tl.float32)
    if COMPUTE_DB:
        db0_acc = tl.zeros([BLOCK_0], dtype=tl.float32)
        db1_acc = tl.zeros([BLOCK_1], dtype=tl.float32)
    inv_hidden = 1.0 / hidden
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        x_base = row * x_row_stride
        dy_base = row * dy_row_stride
        rstd = tl.load(rstd_ptr + row)
        # Overlap tile-0 and tile-1 loads before the reduction barriers while keeping w0_raw/w1_raw in native dtype.
        x0_raw = tl.load(x_ptr + x_base + cols0, eviction_policy="evict_first")
        dy0_raw = tl.load(dy_ptr + dy_base + cols0, eviction_policy="evict_first")
        if EVEN_1:
            x1_raw = tl.load(x_ptr + x_base + BLOCK_0 + cols1, eviction_policy="evict_first")
            dy1_raw = tl.load(dy_ptr + dy_base + BLOCK_0 + cols1, eviction_policy="evict_first")
        else:
            x1_raw = tl.load(x_ptr + x_base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first")
            dy1_raw = tl.load(dy_ptr + dy_base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first")
        x0 = x0_raw.to(tl.float32)
        dy0 = dy0_raw.to(tl.float32)
        x1 = x1_raw.to(tl.float32)
        dy1 = dy1_raw.to(tl.float32)
        if COMPUTE_DW or EMIT_Y_INPLACE:
            norm0 = (x0 * rstd).to(x0_raw.dtype).to(tl.float32) if LLAMA_CAST else (x0 * rstd)
            if COMPUTE_DW:
                dw0_acc += dy0 * norm0
            if EMIT_Y_INPLACE:
                w0_e = w0_raw if W_IS_FP32 else w0_raw.to(tl.float32)
                if (not W_IS_FP32) and OFFSET_ONE:
                    w0_e = w0_e + 1.0
                tl.store(dy_ptr + dy_base + cols0, (norm0 * w0_e).to(dy_ptr.dtype.element_ty))
            norm1 = (x1 * rstd).to(x1_raw.dtype).to(tl.float32) if LLAMA_CAST else (x1 * rstd)
            if COMPUTE_DW:
                dw1_acc += dy1 * norm1
            if EMIT_Y_INPLACE:
                w1_e = w1_raw if W_IS_FP32 else w1_raw.to(tl.float32)
                if (not W_IS_FP32) and OFFSET_ONE:
                    w1_e = w1_e + 1.0
                y1 = (norm1 * w1_e).to(dy_ptr.dtype.element_ty)
                if EVEN_1:
                    tl.store(dy_ptr + dy_base + BLOCK_0 + cols1, y1)
                else:
                    tl.store(dy_ptr + dy_base + BLOCK_0 + cols1, y1, mask=mask1)
        if COMPUTE_DX:
            w0 = w0_raw if W_IS_FP32 else w0_raw.to(tl.float32)
            w1 = w1_raw if W_IS_FP32 else w1_raw.to(tl.float32)
            if (not W_IS_FP32) and OFFSET_ONE:
                w0 = w0 + 1.0
                w1 = w1 + 1.0
            m0 = dy0 * w0
            m1 = dy1 * w1
            dot = tl.sum(m0 * x0, axis=0) + tl.sum(m1 * x1, axis=0)
            scale = rstd * rstd * dot * inv_hidden
            dx_base = row * hidden
            dres_base = row * dres_row_stride
            dx0 = (rstd * (m0 - x0 * scale)).to(x0_raw.dtype)
            dx1 = (rstd * (m1 - x1 * scale)).to(x1_raw.dtype)
            if HAS_D_RES:
                dres0_raw = tl.load(dres_ptr + dres_base + cols0, eviction_policy="evict_first")
                if EVEN_1:
                    dres1_raw = tl.load(dres_ptr + dres_base + BLOCK_0 + cols1, eviction_policy="evict_first")
                else:
                    dres1_raw = tl.load(
                        dres_ptr + dres_base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                    )
                dx0 = (dx0.to(tl.float32) + dres0_raw.to(tl.float32)).to(x0_raw.dtype)
                dx1 = (dx1.to(tl.float32) + dres1_raw.to(tl.float32)).to(x1_raw.dtype)
            if COMPUTE_DB:
                db0_acc += dx0.to(tl.float32)
                db1_acc += dx1.to(tl.float32)
            tl.store(dx_ptr + dx_base + cols0, dx0)
            if EVEN_1:
                tl.store(dx_ptr + dx_base + BLOCK_0 + cols1, dx1)
            else:
                tl.store(dx_ptr + dx_base + BLOCK_0 + cols1, dx1, mask=mask1)
    if FUSED_DW_DB:
        row_off = pid * (2 * hidden)
        tl.store(dw_part_ptr + row_off + cols0, dw0_acc)
        tl.store(dw_part_ptr + row_off + hidden + cols0, db0_acc)
        if EVEN_1:
            tl.store(dw_part_ptr + row_off + BLOCK_0 + cols1, dw1_acc)
            tl.store(dw_part_ptr + row_off + hidden + BLOCK_0 + cols1, db1_acc)
        else:
            tl.store(dw_part_ptr + row_off + BLOCK_0 + cols1, dw1_acc, mask=mask1)
            tl.store(dw_part_ptr + row_off + hidden + BLOCK_0 + cols1, db1_acc, mask=mask1)
    else:
        if COMPUTE_DW:
            tl.store(dw_part_ptr + pid * hidden + cols0, dw0_acc)
            if EVEN_1:
                tl.store(dw_part_ptr + pid * hidden + BLOCK_0 + cols1, dw1_acc)
            else:
                tl.store(dw_part_ptr + pid * hidden + BLOCK_0 + cols1, dw1_acc, mask=mask1)
        if COMPUTE_DB:
            tl.store(db_part_ptr + pid * hidden + cols0, db0_acc)
            if EVEN_1:
                tl.store(db_part_ptr + pid * hidden + BLOCK_0 + cols1, db1_acc)
            else:
                tl.store(db_part_ptr + pid * hidden + BLOCK_0 + cols1, db1_acc, mask=mask1)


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
            tl.store(dx_ptr + rows[:, None] * hidden + cols[None, :], dx.to(x_raw.dtype), mask=mask)
    if COMPUTE_DW:
        if EVEN_H:
            tl.store(dw_part_ptr + pid * hidden + cols, dw_acc)
        else:
            tl.store(dw_part_ptr + pid * hidden + cols, dw_acc, mask=col_mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _dual_llama_rms_norm_split_fwd_kernel(
    x_ptr,
    wq_ptr,
    wkv_ptr,
    yq_ptr,
    ykv_ptr,
    yrot_ptr,
    rstd_q_ptr,
    rstd_kv_ptr,
    n_rows,
    x_row_stride,
    d_q,
    d_kv,
    d_rot,
    rows_per_cta,
    eps_q,
    eps_kv,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_ROT: tl.constexpr,
    EVEN_Q: tl.constexpr,
    EVEN_KV: tl.constexpr,
    EVEN_ROT: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
):
    """Multi-row fused split + dual Llama-mode RMSNorm over packed ``[q_a | kv_pass | k_rot]`` with hoisted weights."""
    pid = tl.program_id(0).to(tl.int64)
    cols_q = tl.arange(0, BLOCK_Q)
    cols_kv = tl.arange(0, BLOCK_KV)
    cols_rot = tl.arange(0, BLOCK_ROT)
    if EVEN_Q:
        wq_raw = tl.load(wq_ptr + cols_q)
    else:
        mask_q = cols_q < d_q
        wq_raw = tl.load(wq_ptr + cols_q, mask=mask_q, other=0.0)
    if EVEN_KV:
        wkv_raw = tl.load(wkv_ptr + cols_kv)
    else:
        mask_kv = cols_kv < d_kv
        wkv_raw = tl.load(wkv_ptr + cols_kv, mask=mask_kv, other=0.0)
    if not EVEN_ROT:
        mask_rot = cols_rot < d_rot

    inv_dq = 1.0 / BLOCK_Q if EVEN_Q else (1.0 / d_q)
    inv_dkv = 1.0 / BLOCK_KV if EVEN_KV else (1.0 / d_kv)
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        row_off = row * x_row_stride
        kv_off = row_off + d_q
        rot_off = kv_off + d_kv
        # Issue Q, KV, and ROT global loads upfront before the Q reduction so HBM latency overlaps across slices.
        if EVEN_Q:
            xq_raw = tl.load(x_ptr + row_off + cols_q, eviction_policy="evict_first")
        else:
            xq_raw = tl.load(x_ptr + row_off + cols_q, mask=mask_q, other=0.0, eviction_policy="evict_first")
        if EVEN_KV:
            xkv_raw = tl.load(x_ptr + kv_off + cols_kv, eviction_policy="evict_first")
        else:
            xkv_raw = tl.load(x_ptr + kv_off + cols_kv, mask=mask_kv, other=0.0, eviction_policy="evict_first")
        if EVEN_ROT:
            rot = tl.load(x_ptr + rot_off + cols_rot, eviction_policy="evict_first")
            tl.store(yrot_ptr + row * d_rot + cols_rot, rot)
        else:
            rot = tl.load(x_ptr + rot_off + cols_rot, mask=mask_rot, other=0.0, eviction_policy="evict_first")
            tl.store(yrot_ptr + row * d_rot + cols_rot, rot, mask=mask_rot)

        xq = xq_raw.to(tl.float32)
        rstd_q = tl.math.rsqrt(tl.sum(xq * xq, axis=0) * inv_dq + eps_q)
        if SAVE_RSTD:
            tl.store(rstd_q_ptr + row, rstd_q)
        yq = ((xq * rstd_q).to(xq_raw.dtype).to(tl.float32) * wq_raw.to(tl.float32)).to(yq_ptr.dtype.element_ty)
        if EVEN_Q:
            tl.store(yq_ptr + row * d_q + cols_q, yq)
        else:
            tl.store(yq_ptr + row * d_q + cols_q, yq, mask=mask_q)

        xkv = xkv_raw.to(tl.float32)
        rstd_kv = tl.math.rsqrt(tl.sum(xkv * xkv, axis=0) * inv_dkv + eps_kv)
        if SAVE_RSTD:
            tl.store(rstd_kv_ptr + row, rstd_kv)
        ykv = ((xkv * rstd_kv).to(xkv_raw.dtype).to(tl.float32) * wkv_raw.to(tl.float32)).to(ykv_ptr.dtype.element_ty)
        if EVEN_KV:
            tl.store(ykv_ptr + row * d_kv + cols_kv, ykv)
        else:
            tl.store(ykv_ptr + row * d_kv + cols_kv, ykv, mask=mask_kv)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _dual_llama_rms_norm_split_scale_with_rstd_kernel(
    x_ptr,
    wq_ptr,
    wkv_ptr,
    yq_ptr,
    ykv_ptr,
    yrot_ptr,
    rstd_q_ptr,
    rstd_kv_ptr,
    n_rows,
    x_row_stride,
    d_q,
    d_kv,
    d_rot,
    rows_per_cta,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_ROT: tl.constexpr,
    EVEN_Q: tl.constexpr,
    EVEN_KV: tl.constexpr,
    EVEN_ROT: tl.constexpr,
):
    """Reduction-free Pass-2 replay for split + dual Llama-mode RMSNorm reusing Pass-1 ``(rstd_q, rstd_kv)``."""
    pid = tl.program_id(0).to(tl.int64)
    cols_q = tl.arange(0, BLOCK_Q)
    cols_kv = tl.arange(0, BLOCK_KV)
    cols_rot = tl.arange(0, BLOCK_ROT)
    if EVEN_Q:
        wq_raw = tl.load(wq_ptr + cols_q)
    else:
        mask_q = cols_q < d_q
        wq_raw = tl.load(wq_ptr + cols_q, mask=mask_q, other=0.0)
    if EVEN_KV:
        wkv_raw = tl.load(wkv_ptr + cols_kv)
    else:
        mask_kv = cols_kv < d_kv
        wkv_raw = tl.load(wkv_ptr + cols_kv, mask=mask_kv, other=0.0)
    if not EVEN_ROT:
        mask_rot = cols_rot < d_rot

    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        row_off = row * x_row_stride
        kv_off = row_off + d_q
        rot_off = kv_off + d_kv
        if EVEN_Q:
            xq_raw = tl.load(x_ptr + row_off + cols_q, eviction_policy="evict_first")
        else:
            xq_raw = tl.load(x_ptr + row_off + cols_q, mask=mask_q, other=0.0, eviction_policy="evict_first")
        if EVEN_KV:
            xkv_raw = tl.load(x_ptr + kv_off + cols_kv, eviction_policy="evict_first")
        else:
            xkv_raw = tl.load(x_ptr + kv_off + cols_kv, mask=mask_kv, other=0.0, eviction_policy="evict_first")
        if EVEN_ROT:
            rot = tl.load(x_ptr + rot_off + cols_rot, eviction_policy="evict_first")
            tl.store(yrot_ptr + row * d_rot + cols_rot, rot)
        else:
            rot = tl.load(x_ptr + rot_off + cols_rot, mask=mask_rot, other=0.0, eviction_policy="evict_first")
            tl.store(yrot_ptr + row * d_rot + cols_rot, rot, mask=mask_rot)
        rstd_q = tl.load(rstd_q_ptr + row)
        rstd_kv = tl.load(rstd_kv_ptr + row)
        yq = ((xq_raw.to(tl.float32) * rstd_q).to(xq_raw.dtype).to(tl.float32) * wq_raw.to(tl.float32)).to(
            yq_ptr.dtype.element_ty
        )
        if EVEN_Q:
            tl.store(yq_ptr + row * d_q + cols_q, yq)
        else:
            tl.store(yq_ptr + row * d_q + cols_q, yq, mask=mask_q)
        ykv = ((xkv_raw.to(tl.float32) * rstd_kv).to(xkv_raw.dtype).to(tl.float32) * wkv_raw.to(tl.float32)).to(
            ykv_ptr.dtype.element_ty
        )
        if EVEN_KV:
            tl.store(ykv_ptr + row * d_kv + cols_kv, ykv)
        else:
            tl.store(ykv_ptr + row * d_kv + cols_kv, ykv, mask=mask_kv)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _dual_llama_rms_norm_split_bwd_kernel(
    dy_q_ptr,
    dy_kv_ptr,
    dy_rot_ptr,
    x_ptr,
    wq_ptr,
    wkv_ptr,
    rstd_q_ptr,
    rstd_kv_ptr,
    dx_ptr,
    dw_part_ptr,
    n_rows,
    dy_q_row_stride,
    dy_kv_row_stride,
    dy_rot_row_stride,
    x_row_stride,
    d_q,
    d_kv,
    d_rot,
    rows_per_cta,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_ROT: tl.constexpr,
    EVEN_Q: tl.constexpr,
    EVEN_KV: tl.constexpr,
    EVEN_ROT: tl.constexpr,
    HAS_DQ: tl.constexpr,
    HAS_DKV: tl.constexpr,
    HAS_DROT: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DW_Q: tl.constexpr,
    COMPUTE_DW_KV: tl.constexpr,
):
    """Persistent-CTA backward for packed ``[q_a | kv_pass | k_rot]`` dual Llama-mode RMSNorm + split."""
    pid = tl.program_id(0).to(tl.int64)
    cols_q = tl.arange(0, BLOCK_Q)
    cols_kv = tl.arange(0, BLOCK_KV)
    cols_rot = tl.arange(0, BLOCK_ROT)
    if not EVEN_Q:
        mask_q = cols_q < d_q
    if not EVEN_KV:
        mask_kv = cols_kv < d_kv
    if not EVEN_ROT:
        mask_rot = cols_rot < d_rot
    if HAS_DQ and COMPUTE_DX:
        if EVEN_Q:
            wq = tl.load(wq_ptr + cols_q).to(tl.float32)
        else:
            wq = tl.load(wq_ptr + cols_q, mask=mask_q, other=0.0).to(tl.float32)
    if HAS_DKV and COMPUTE_DX:
        if EVEN_KV:
            wkv = tl.load(wkv_ptr + cols_kv).to(tl.float32)
        else:
            wkv = tl.load(wkv_ptr + cols_kv, mask=mask_kv, other=0.0).to(tl.float32)
    if COMPUTE_DW_Q:
        dw_q_acc = tl.zeros([BLOCK_Q], dtype=tl.float32)
    if COMPUTE_DW_KV:
        dw_kv_acc = tl.zeros([BLOCK_KV], dtype=tl.float32)

    dx_row_stride = d_q + d_kv + d_rot
    dx_dtype = dx_ptr.dtype.element_ty
    inv_dq = 1.0 / BLOCK_Q if EVEN_Q else (1.0 / d_q)
    inv_dkv = 1.0 / BLOCK_KV if EVEN_KV else (1.0 / d_kv)
    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_rows)
    for row in range(start_row, end_row):
        x_off = row * x_row_stride
        dx_off = row * dx_row_stride
        kv_off = x_off + d_q
        dx_kv_off = dx_off + d_q
        # Issue Q, KV, and ROT global loads before the Q reduction barrier so HBM latency overlaps across slices.
        if HAS_DQ and (COMPUTE_DX or COMPUTE_DW_Q):
            if EVEN_Q:
                xq_raw = tl.load(x_ptr + x_off + cols_q, eviction_policy="evict_first")
                dyq_raw = tl.load(dy_q_ptr + row * dy_q_row_stride + cols_q, eviction_policy="evict_first")
            else:
                xq_raw = tl.load(x_ptr + x_off + cols_q, mask=mask_q, other=0.0, eviction_policy="evict_first")
                dyq_raw = tl.load(
                    dy_q_ptr + row * dy_q_row_stride + cols_q, mask=mask_q, other=0.0, eviction_policy="evict_first"
                )
            rstd_q = tl.load(rstd_q_ptr + row)
        if HAS_DKV and (COMPUTE_DX or COMPUTE_DW_KV):
            if EVEN_KV:
                xkv_raw = tl.load(x_ptr + kv_off + cols_kv, eviction_policy="evict_first")
                dykv_raw = tl.load(dy_kv_ptr + row * dy_kv_row_stride + cols_kv, eviction_policy="evict_first")
            else:
                xkv_raw = tl.load(x_ptr + kv_off + cols_kv, mask=mask_kv, other=0.0, eviction_policy="evict_first")
                dykv_raw = tl.load(
                    dy_kv_ptr + row * dy_kv_row_stride + cols_kv,
                    mask=mask_kv,
                    other=0.0,
                    eviction_policy="evict_first",
                )
            rstd_kv = tl.load(rstd_kv_ptr + row)
        if COMPUTE_DX:
            dx_rot_off = dx_kv_off + d_kv
            if HAS_DROT:
                if EVEN_ROT:
                    drot = tl.load(dy_rot_ptr + row * dy_rot_row_stride + cols_rot, eviction_policy="evict_first").to(
                        dx_dtype
                    )
                    tl.store(dx_ptr + dx_rot_off + cols_rot, drot)
                else:
                    drot = tl.load(
                        dy_rot_ptr + row * dy_rot_row_stride + cols_rot,
                        mask=mask_rot,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(dx_dtype)
                    tl.store(dx_ptr + dx_rot_off + cols_rot, drot, mask=mask_rot)
            else:
                zero_rot = tl.zeros([BLOCK_ROT], dtype=tl.float32).to(dx_dtype)
                if EVEN_ROT:
                    tl.store(dx_ptr + dx_rot_off + cols_rot, zero_rot)
                else:
                    tl.store(dx_ptr + dx_rot_off + cols_rot, zero_rot, mask=mask_rot)

        if HAS_DQ and (COMPUTE_DX or COMPUTE_DW_Q):
            xq = xq_raw.to(tl.float32)
            dyq = dyq_raw.to(tl.float32)
            if COMPUTE_DW_Q:
                dw_q_acc += dyq * (xq * rstd_q).to(xq_raw.dtype).to(tl.float32)
            if COMPUTE_DX:
                mq = dyq * wq
                dot_q = tl.sum(mq * xq, axis=0)
                dxq = (rstd_q * (mq - xq * (rstd_q * rstd_q * dot_q * inv_dq))).to(dx_dtype)
                if EVEN_Q:
                    tl.store(dx_ptr + dx_off + cols_q, dxq)
                else:
                    tl.store(dx_ptr + dx_off + cols_q, dxq, mask=mask_q)
        elif COMPUTE_DX:
            zero_q = tl.zeros([BLOCK_Q], dtype=tl.float32).to(dx_dtype)
            if EVEN_Q:
                tl.store(dx_ptr + dx_off + cols_q, zero_q)
            else:
                tl.store(dx_ptr + dx_off + cols_q, zero_q, mask=mask_q)

        if HAS_DKV and (COMPUTE_DX or COMPUTE_DW_KV):
            xkv = xkv_raw.to(tl.float32)
            dykv = dykv_raw.to(tl.float32)
            if COMPUTE_DW_KV:
                dw_kv_acc += dykv * (xkv * rstd_kv).to(xkv_raw.dtype).to(tl.float32)
            if COMPUTE_DX:
                mkv = dykv * wkv
                dot_kv = tl.sum(mkv * xkv, axis=0)
                dxkv = (rstd_kv * (mkv - xkv * (rstd_kv * rstd_kv * dot_kv * inv_dkv))).to(dx_dtype)
                if EVEN_KV:
                    tl.store(dx_ptr + dx_kv_off + cols_kv, dxkv)
                else:
                    tl.store(dx_ptr + dx_kv_off + cols_kv, dxkv, mask=mask_kv)
        elif COMPUTE_DX:
            zero_kv = tl.zeros([BLOCK_KV], dtype=tl.float32).to(dx_dtype)
            if EVEN_KV:
                tl.store(dx_ptr + dx_kv_off + cols_kv, zero_kv)
            else:
                tl.store(dx_ptr + dx_kv_off + cols_kv, zero_kv, mask=mask_kv)

    dw_row_stride = d_q + d_kv
    if COMPUTE_DW_Q:
        if EVEN_Q:
            tl.store(dw_part_ptr + pid * dw_row_stride + cols_q, dw_q_acc)
        else:
            tl.store(dw_part_ptr + pid * dw_row_stride + cols_q, dw_q_acc, mask=mask_q)
    if COMPUTE_DW_KV:
        if EVEN_KV:
            tl.store(dw_part_ptr + pid * dw_row_stride + d_q + cols_kv, dw_kv_acc)
        else:
            tl.store(dw_part_ptr + pid * dw_row_stride + d_q + cols_kv, dw_kv_acc, mask=mask_kv)


@triton.jit(do_not_specialize=["n_rows"])
def _reduce_dw_part_kernel(
    dw_part_ptr,
    out_dw_ptr,
    n_rows,
    width,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
    EVEN_W: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Reduce ``[n_rows, width]`` fp32 partial weight grads in fp32 and cast directly to ``out_dw_ptr`` dtype."""
    pid = tl.program_id(0).to(tl.int64)
    cols = pid * BLOCK_W + tl.arange(0, BLOCK_W)
    if not EVEN_W:
        col_mask = cols < width
    acc = tl.zeros([BLOCK_W], dtype=tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    for row_base in range(0, n_rows, BLOCK_R):
        rows = row_base + tl.arange(0, BLOCK_R)
        row_mask = rows < n_rows
        mask = row_mask[:, None] if EVEN_W else (row_mask[:, None] & col_mask[None, :])
        vals = tl.load(
            dw_part_ptr + rows[:, None] * width + cols[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        )
        acc += tl.sum(vals, axis=0)
    out = acc.to(out_dw_ptr.dtype.element_ty)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    if EVEN_W:
        tl.store(out_dw_ptr + cols, out)
    else:
        tl.store(out_dw_ptr + cols, out, mask=col_mask)


def reduce_dw_part(dw_part: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Sum ``dw_part [n_ctas, width]`` in fp32 and cast to ``out_dtype`` in one launch."""
    n_ctas, width = dw_part.shape
    if n_ctas == 1:
        row0 = dw_part[0]
        return row0 if row0.dtype == out_dtype else row0.to(out_dtype)
    out = torch.empty((width,), device=dw_part.device, dtype=out_dtype)
    block_w, num_warps = (
        (16, 2)
        if (1024 <= width <= 3072 or (n_ctas <= 64 and 1024 <= width <= 6144))
        else ((32, 2) if width > 3072 else (32, 4))
    )
    gx = (width + block_w - 1) // block_w
    dev_idx = (dw_part.device.index or 0) if dw_part.device.type == "cuda" else -1
    use_pdl = supports_pdl(dev_idx)
    align_or = ((dw_part.data_ptr() | out.data_ptr()) & 15) | ((n_ctas | width) >> 31)
    cache_key = (_reduce_dw_part_kernel, dev_idx, dw_part.dtype, out_dtype, width, block_w, use_pdl)
    runtime_args = (dw_part, out, n_ctas, width)
    if not try_direct_launch(_reduce_dw_part_kernel, gx, 1, 1, cache_key, dev_idx, align_or, runtime_args):
        launch_triton_kernel(
            _reduce_dw_part_kernel,
            (gx,),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "BLOCK_R": 64,
                "BLOCK_W": block_w,
                "EVEN_W": (width % block_w) == 0,
                "USE_PDL": use_pdl,
                "num_warps": num_warps,
                "launch_pdl": use_pdl,
            },
        )
    return out


@triton.jit(do_not_specialize=["n_rows"])
def _reduce_dw_pair_part_kernel(
    dw_part_ptr,
    db_part_ptr,
    out_dw_ptr,
    out_db_ptr,
    n_rows,
    width,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
    EVEN_W: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Reduce two ``[n_rows, width]`` fp32 partial grad buffers into distinct output dtypes in one launch."""
    pid = tl.program_id(0).to(tl.int64)
    cols = pid * BLOCK_W + tl.arange(0, BLOCK_W)
    if not EVEN_W:
        col_mask = cols < width
    acc_w = tl.zeros([BLOCK_W], dtype=tl.float32)
    acc_b = tl.zeros([BLOCK_W], dtype=tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    for row_base in range(0, n_rows, BLOCK_R):
        rows = row_base + tl.arange(0, BLOCK_R)
        row_mask = rows < n_rows
        mask = row_mask[:, None] if EVEN_W else (row_mask[:, None] & col_mask[None, :])
        offs = rows[:, None] * width + cols[None, :]
        acc_w += tl.sum(tl.load(dw_part_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first"), axis=0)
        acc_b += tl.sum(tl.load(db_part_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first"), axis=0)
    out_w = acc_w.to(out_dw_ptr.dtype.element_ty)
    out_b = acc_b.to(out_db_ptr.dtype.element_ty)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    if EVEN_W:
        tl.store(out_dw_ptr + cols, out_w)
        tl.store(out_db_ptr + cols, out_b)
    else:
        tl.store(out_dw_ptr + cols, out_w, mask=col_mask)
        tl.store(out_db_ptr + cols, out_b, mask=col_mask)


def reduce_dw_pair_part(
    dw_part: torch.Tensor, db_part: torch.Tensor, dw_dtype: torch.dtype, db_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum two ``[n_ctas, width]`` fp32 partial buffers into ``(dw_dtype, db_dtype)`` in one launch."""
    n_ctas, width = dw_part.shape
    if n_ctas == 1:
        rw, rb = dw_part[0], db_part[0]
        return (rw if rw.dtype == dw_dtype else rw.to(dw_dtype)), (rb if rb.dtype == db_dtype else rb.to(db_dtype))
    out_w = torch.empty((width,), device=dw_part.device, dtype=dw_dtype)
    out_b = torch.empty((width,), device=db_part.device, dtype=db_dtype)
    block_w, num_warps = (
        (16, 2)
        if (1024 <= width <= 3072 or (n_ctas <= 64 and 1024 <= width <= 6144))
        else ((32, 2) if width > 3072 else (32, 4))
    )
    gx = (width + block_w - 1) // block_w
    dev_idx = (dw_part.device.index or 0) if dw_part.device.type == "cuda" else -1
    use_pdl = supports_pdl(dev_idx)
    align_or = ((dw_part.data_ptr() | db_part.data_ptr() | out_w.data_ptr() | out_b.data_ptr()) & 15) | (
        (n_ctas | width) >> 31
    )
    cache_key = (
        _reduce_dw_pair_part_kernel,
        dev_idx,
        dw_part.dtype,
        db_part.dtype,
        dw_dtype,
        db_dtype,
        width,
        block_w,
        use_pdl,
    )
    runtime_args = (dw_part, db_part, out_w, out_b, n_ctas, width)
    if not try_direct_launch(_reduce_dw_pair_part_kernel, gx, 1, 1, cache_key, dev_idx, align_or, runtime_args):
        launch_triton_kernel(
            _reduce_dw_pair_part_kernel,
            (gx,),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "BLOCK_R": 64,
                "BLOCK_W": block_w,
                "EVEN_W": (width % block_w) == 0,
                "USE_PDL": use_pdl,
                "num_warps": num_warps,
                "launch_pdl": use_pdl,
            },
        )
    return out_w, out_b


def _sm_count(device_index: int) -> int:
    return device_sm_count(device_index)


def _as_strided_2d(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """View ``(*leading, hidden)`` as a 2-D ``(n_rows, hidden)`` tensor with uniform row stride and unit last-dim
    stride without copying (e.g. split/chunk outputs such as MLA ``compressed_kv`` or Qwen3.5 ``q_norm``)."""
    if x.ndim == 2 and x.is_contiguous():
        return x, x.shape[1]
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


@functools.cache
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


@functools.lru_cache(maxsize=128)
def _bwd_grid_cached(
    dev_index: int, n_rows: int, block_m: int, num_warps: int, compute_dw: bool, max_ctas_per_sm: int = 2
) -> tuple[int, int]:
    if not compute_dw:
        return block_m, triton.cdiv(n_rows, block_m)
    sm_count = _sm_count(dev_index) if dev_index >= 0 else 1
    # Narrow 2-warp norms (MLA dual_rms) use min_rows=8 for <=8k; wide norms keep min_rows=16 so 1k avoids dw_part bloat.
    ctas_per_sm = min(
        max_ctas_per_sm, 12 if num_warps <= 2 else (8 if num_warps <= 4 else (4 if num_warps == 8 else 2))
    )
    min_rows = max(block_m, 8 if (num_warps <= 2 and n_rows <= 8192) else 16)
    raw_rows = max(min_rows, triton.cdiv(n_rows, sm_count * ctas_per_sm))
    rows_per_cta = triton.cdiv(raw_rows, block_m) * block_m
    return rows_per_cta, triton.cdiv(n_rows, rows_per_cta)


def _bwd_grid(
    device: torch.device,
    n_rows: int,
    block_m: int,
    num_warps: int,
    compute_dw: bool,
    *,
    max_ctas_per_sm: int = 2,
) -> tuple[int, int]:
    dev_index = (device.index or 0) if device.type == "cuda" else -1
    return _bwd_grid_cached(dev_index, n_rows, block_m, num_warps, compute_dw, max_ctas_per_sm)


def _rms_norm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    llama_cast: bool,
    offset_one: bool,
    out_dtype: torch.dtype | None = None,
    *,
    save_rstd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    shape = x.shape
    hidden = shape[-1]
    x2d, x_row_stride = _as_strided_2d(x)
    w = weight if weight.is_contiguous() else weight.contiguous()
    n_rows = x2d.shape[0]
    if out_dtype is None:
        out_dtype = x2d.dtype if (not llama_cast or x2d.dtype == w.dtype) else torch.promote_types(x2d.dtype, w.dtype)
    if n_rows == 0 or hidden == 0:
        rstd = x2d.new_empty((0,), dtype=torch.float32) if save_rstd else None
        return x2d.new_empty(shape, dtype=out_dtype), x2d, w, rstd, x_row_stride

    # Contiguous same-dtype gemma-mode CUDA inputs use ATen's exact 0-ULP forward while keeping our faster Triton
    # backward kernels (both faster than Triton fwd on narrow QK-norms and bit-identical to F.rms_norm).
    if (
        not llama_cast
        and not offset_one
        and x2d.is_cuda
        and w.ndim == 1
        and x2d.dtype == w.dtype
        and out_dtype == x2d.dtype
        and x_row_stride == hidden
        and hidden <= _ATEN_FWD_MAX_HIDDEN
    ):
        with torch.no_grad():
            y2d, rstd_2d = torch.ops.aten._fused_rms_norm(x2d, (hidden,), w, float(eps))
        rstd_out = rstd_2d.reshape(n_rows) if save_rstd else None
        if rstd_out is not None and rstd_out.dtype != torch.float32:
            rstd_out = rstd_out.to(torch.float32)
        return y2d.view(shape), x2d, w, rstd_out, x_row_stride

    y = torch.empty(shape, device=x2d.device, dtype=out_dtype)
    rstd = torch.empty((n_rows,), device=x2d.device, dtype=torch.float32) if save_rstd else x2d
    block_m, block_h, num_warps = _launch_shape(hidden)
    dev_idx = (x2d.device.index or 0) if x2d.device.type == "cuda" else -1
    align_or = ((x2d.data_ptr() | w.data_ptr() | y.data_ptr() | rstd.data_ptr()) & 15) | (
        (n_rows | x_row_stride | hidden) >> 31
    )
    eps_f = float(eps)
    if block_m == 1:
        rows_per_cta = _RES_NORM_ROWS_PER_CTA if n_rows >= _RES_NORM_MULTI_ROW_MIN_ROWS else 1
        n_ctas = triton.cdiv(n_rows, rows_per_cta)
        align_or_1d = align_or | (rows_per_cta >> 31)
        cache_key = (
            _rms_norm_fwd_1d_kernel,
            dev_idx,
            x2d.dtype,
            w.dtype,
            out_dtype,
            rstd.dtype,
            x_row_stride,
            hidden,
            llama_cast,
            offset_one,
            save_rstd,
        )
        runtime_args = (x2d, w, y, rstd, n_rows, x_row_stride, hidden, rows_per_cta, eps_f)
        if not try_direct_launch(_rms_norm_fwd_1d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or_1d, runtime_args):
            launch_triton_kernel(
                _rms_norm_fwd_1d_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                align_or_1d,
                runtime_args,
                {
                    "BLOCK_H": block_h,
                    "EVEN_H": hidden == block_h,
                    "LLAMA_CAST": llama_cast,
                    "OFFSET_ONE": offset_one,
                    "SAVE_RSTD": save_rstd,
                    "num_warps": num_warps,
                },
            )
    else:
        gx = triton.cdiv(n_rows, block_m)
        cache_key = (
            _rms_norm_fwd_2d_kernel,
            dev_idx,
            x2d.dtype,
            w.dtype,
            out_dtype,
            rstd.dtype,
            x_row_stride,
            hidden,
            llama_cast,
            offset_one,
            save_rstd,
        )
        runtime_args = (x2d, w, y, rstd, n_rows, x_row_stride, hidden, eps_f)
        if not try_direct_launch(_rms_norm_fwd_2d_kernel, gx, 1, 1, cache_key, dev_idx, align_or, runtime_args):
            launch_triton_kernel(
                _rms_norm_fwd_2d_kernel,
                (gx,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "BLOCK_M": block_m,
                    "BLOCK_H": block_h,
                    "EVEN_H": hidden == block_h,
                    "LLAMA_CAST": llama_cast,
                    "OFFSET_ONE": offset_one,
                    "SAVE_RSTD": save_rstd,
                    "num_warps": num_warps,
                },
            )
    return y, x2d, w, (rstd if save_rstd else None), x_row_stride


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        llama_cast: bool,
        offset_one: bool,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        y, x2d, w, rstd, _ = _rms_norm_fwd(x, weight, eps, llama_cast, offset_one, out_dtype, save_rstd=True)
        ctx.save_for_backward(x2d, w, rstd)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        compute_dx, compute_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        n_rows, hidden = x2d.shape
        if n_rows == 0 or hidden == 0 or not (compute_dx or compute_dw):
            dx = torch.zeros(grad_out.shape, device=x2d.device, dtype=x2d.dtype) if compute_dx else None
            dw = torch.zeros_like(w) if compute_dw else None
            return dx, dw, None, None, None, None

        dy2d, dy_row_stride = _as_strided_2d(grad_out)
        # Re-derive stride on unpacked x2d: save_on_cpu activation offloading repacks strided tensors contiguously.
        x2d, x_row_stride = _as_strided_2d(x2d)
        block_m, block_h, num_warps = _launch_shape(hidden)
        use_split = block_m == 1 and _uses_split_tile(hidden)
        max_ctas = 4 if (use_split and n_rows >= 16384) else 2
        rows_per_cta, n_ctas = _bwd_grid(x2d.device, n_rows, block_m, num_warps, compute_dw, max_ctas_per_sm=max_ctas)
        dx = torch.empty(grad_out.shape, device=x2d.device, dtype=x2d.dtype) if compute_dx else x2d
        dw_part = torch.empty((n_ctas, hidden), device=x2d.device, dtype=torch.float32) if compute_dw else x2d
        dev_idx = (x2d.device.index or 0) if x2d.device.type == "cuda" else -1
        align_or = (
            (dy2d.data_ptr() | x2d.data_ptr() | w.data_ptr() | rstd.data_ptr() | dx.data_ptr() | dw_part.data_ptr())
            & 15
        ) | ((n_rows | dy_row_stride | x_row_stride | hidden | rows_per_cta) >> 31)
        if use_split:
            cache_key = (
                _rms_norm_bwd_split_1d_kernel,
                dev_idx,
                dy2d.dtype,
                dy2d.dtype,
                x2d.dtype,
                w.dtype,
                dx.dtype,
                dw_part.dtype,
                x2d.dtype,
                dy_row_stride,
                dy_row_stride,
                x_row_stride,
                hidden,
                ctx.llama_cast,
                ctx.offset_one,
                False,
                compute_dx,
                compute_dw,
                False,
                False,
                num_warps,
            )
            runtime_args = (
                dy2d,
                dy2d,
                x2d,
                w,
                rstd,
                dx,
                dw_part,
                x2d,
                n_rows,
                dy_row_stride,
                dy_row_stride,
                x_row_stride,
                hidden,
                rows_per_cta,
            )
            if not try_direct_launch(
                _rms_norm_bwd_split_1d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
            ):
                launch_triton_kernel(
                    _rms_norm_bwd_split_1d_kernel,
                    (n_ctas,),
                    cache_key,
                    dev_idx,
                    align_or,
                    runtime_args,
                    {
                        "BLOCK_0": _SPLIT_TILE_BLOCK_0,
                        "BLOCK_1": _SPLIT_TILE_BLOCK_1,
                        "EVEN_1": (hidden - _SPLIT_TILE_BLOCK_0) == _SPLIT_TILE_BLOCK_1,
                        "LLAMA_CAST": ctx.llama_cast,
                        "OFFSET_ONE": ctx.offset_one,
                        "HAS_D_RES": False,
                        "COMPUTE_DX": compute_dx,
                        "COMPUTE_DW": compute_dw,
                        "COMPUTE_DB": False,
                        "FUSED_DW_DB": False,
                        "num_warps": num_warps,
                    },
                )
        elif block_m == 1:
            cache_key = (
                _rms_norm_bwd_1d_kernel,
                dev_idx,
                dy2d.dtype,
                dy2d.dtype,
                x2d.dtype,
                w.dtype,
                dx.dtype,
                dw_part.dtype,
                x2d.dtype,
                dy_row_stride,
                dy_row_stride,
                x_row_stride,
                hidden,
                ctx.llama_cast,
                ctx.offset_one,
                False,
                compute_dx,
                compute_dw,
                False,
                False,
                num_warps,
            )
            runtime_args = (
                dy2d,
                dy2d,
                x2d,
                w,
                rstd,
                dx,
                dw_part,
                x2d,
                n_rows,
                dy_row_stride,
                dy_row_stride,
                x_row_stride,
                hidden,
                rows_per_cta,
            )
            if not try_direct_launch(
                _rms_norm_bwd_1d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
            ):
                launch_triton_kernel(
                    _rms_norm_bwd_1d_kernel,
                    (n_ctas,),
                    cache_key,
                    dev_idx,
                    align_or,
                    runtime_args,
                    {
                        "BLOCK_H": block_h,
                        "EVEN_H": hidden == block_h,
                        "LLAMA_CAST": ctx.llama_cast,
                        "OFFSET_ONE": ctx.offset_one,
                        "HAS_D_RES": False,
                        "COMPUTE_DX": compute_dx,
                        "COMPUTE_DW": compute_dw,
                        "COMPUTE_DB": False,
                        "FUSED_DW_DB": False,
                        "num_warps": num_warps,
                    },
                )
        else:
            cache_key = (
                _rms_norm_bwd_2d_kernel,
                dev_idx,
                dy2d.dtype,
                x2d.dtype,
                w.dtype,
                dx.dtype,
                dw_part.dtype,
                dy_row_stride,
                x_row_stride,
                hidden,
                ctx.llama_cast,
                ctx.offset_one,
                compute_dx,
                compute_dw,
            )
            runtime_args = (dy2d, x2d, w, rstd, dx, dw_part, n_rows, dy_row_stride, x_row_stride, hidden, rows_per_cta)
            if not try_direct_launch(
                _rms_norm_bwd_2d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
            ):
                launch_triton_kernel(
                    _rms_norm_bwd_2d_kernel,
                    (n_ctas,),
                    cache_key,
                    dev_idx,
                    align_or,
                    runtime_args,
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_H": block_h,
                        "EVEN_H": hidden == block_h,
                        "LLAMA_CAST": ctx.llama_cast,
                        "OFFSET_ONE": ctx.offset_one,
                        "COMPUTE_DX": compute_dx,
                        "COMPUTE_DW": compute_dw,
                        "num_warps": num_warps,
                    },
                )
        out_dx = dx if compute_dx else None
        out_dw = reduce_dw_part(dw_part, w.dtype) if compute_dw else None
        return out_dx, out_dw, None, None, None, None


class _ReplayFusedRMSNorm(torch.autograd.Function):
    """Pass-2 reduction-free replay for standalone RMSNorm reusing Pass-1 ``saved_rstd``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        saved_rstd: torch.Tensor,
        llama_cast: bool,
        offset_one: bool,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        rstd_d = saved_rstd.detach()
        if rstd_d.is_cuda:
            rstd_d.record_stream(torch.cuda.current_stream(rstd_d.device))
        rstd_c = rstd_d if rstd_d.is_contiguous() else rstd_d.contiguous()
        y, x2d, w = _rms_norm_scale_with_rstd_fwd(x, weight, rstd_c, llama_cast, offset_one, out_dtype)
        ctx.save_for_backward(x2d, w, rstd_c)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return _FusedRMSNorm.backward(ctx, grad_out)


class _FusedRMSNormWithRes(torch.autograd.Function):
    """RMSNorm returning ``(norm_out, residual_passthrough)`` so backward fuses ``dx + grad_res`` in one pass."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        llama_cast: bool,
        offset_one: bool,
        rstd_slot: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y, x2d, w, rstd, _ = _rms_norm_fwd(
            x, weight, eps, llama_cast=llama_cast, offset_one=offset_one, save_rstd=True
        )
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd.detach()
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x2d, w, rstd)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        ctx.in_shape = x.shape
        res = x.view_as(x)
        if not ctx.needs_input_grad[0]:
            ctx.mark_non_differentiable(res)
        return y, res

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_norm: torch.Tensor | None, grad_res: torch.Tensor | None):
        return (*_ReplayFusedRMSNormWithRes.backward(ctx, grad_norm, grad_res), None)


class _ReplayFusedRMSNormWithRes(torch.autograd.Function):
    """Pass-2 reduction-free replay for standalone RMSNorm returning ``(norm_out, residual_passthrough)`` so
    backward folds ``d_residual`` directly into ``_rms_norm_bwd_1d_kernel`` (eliminating standalone ``aten::add``)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        saved_rstd: torch.Tensor,
        llama_cast: bool,
        offset_one: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rstd_d = saved_rstd.detach()
        if rstd_d.is_cuda:
            rstd_d.record_stream(torch.cuda.current_stream(rstd_d.device))
        rstd_c = (
            rstd_d
            if (rstd_d.is_contiguous() and rstd_d.dtype == torch.float32)
            else rstd_d.to(torch.float32).contiguous()
        )
        y, x2d, w = _rms_norm_scale_with_rstd_fwd(x, weight, rstd_c, llama_cast, offset_one, None)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x2d, w, rstd_c)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        ctx.in_shape = x.shape
        res = x.view_as(x)
        if not ctx.needs_input_grad[0]:
            ctx.mark_non_differentiable(res)
        return y, res

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_norm: torch.Tensor | None, grad_res: torch.Tensor | None):
        compute_dx, compute_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if grad_norm is None:
            d_x = None
            if grad_res is not None and compute_dx:
                x2d = ctx.saved_tensors[0]
                d_x = grad_res if grad_res.dtype == x2d.dtype else grad_res.to(x2d.dtype)
            return d_x, None, None, None, None
        if grad_res is None:
            dx, dw, *_ = _FusedRMSNorm.backward(ctx, grad_norm)
            return dx, dw, None, None, None
        x2d, w, rstd = ctx.saved_tensors
        n_rows, hidden = x2d.shape
        if n_rows == 0 or hidden == 0 or not (compute_dx or compute_dw):
            dx = torch.zeros(ctx.in_shape, device=x2d.device, dtype=x2d.dtype) if compute_dx else None
            dw = torch.zeros_like(w) if compute_dw else None
            return dx, dw, None, None, None
        block_m, block_h, base_warps = _launch_shape(hidden)
        if block_m != 1:
            dx, dw, *_ = _FusedRMSNorm.backward(ctx, grad_norm)
            if dx is not None:
                dx = dx + (grad_res if grad_res.dtype == dx.dtype else grad_res.to(dx.dtype))
            return dx, dw, None, None, None
        dy2d, dy_row_stride = _as_strided_2d(grad_norm)
        dres2d, dres_row_stride = _as_strided_2d(grad_res)
        x2d, x_row_stride = _as_strided_2d(x2d)
        use_split = _uses_split_tile(hidden)
        bwd_warps = 8 if use_split else (16 if block_h >= 4096 else base_warps)
        max_ctas = 4 if (use_split and n_rows >= 16384) else 2
        rows_per_cta, n_ctas = _bwd_grid(x2d.device, n_rows, 1, bwd_warps, compute_dw, max_ctas_per_sm=max_ctas)
        dx = torch.empty(ctx.in_shape, device=x2d.device, dtype=x2d.dtype) if compute_dx else x2d
        dw_part = torch.empty((n_ctas, hidden), device=x2d.device, dtype=torch.float32) if compute_dw else x2d
        dev_idx = (x2d.device.index or 0) if x2d.device.type == "cuda" else -1
        align_or = (
            (
                dy2d.data_ptr()
                | dres2d.data_ptr()
                | x2d.data_ptr()
                | w.data_ptr()
                | rstd.data_ptr()
                | dx.data_ptr()
                | dw_part.data_ptr()
            )
            & 15
        ) | ((n_rows | dy_row_stride | dres_row_stride | x_row_stride | hidden | rows_per_cta) >> 31)
        runtime_args = (
            dy2d,
            dres2d,
            x2d,
            w,
            rstd,
            dx,
            dw_part,
            x2d,
            n_rows,
            dy_row_stride,
            dres_row_stride,
            x_row_stride,
            hidden,
            rows_per_cta,
        )
        if use_split:
            cache_key = (
                _rms_norm_bwd_split_1d_kernel,
                dev_idx,
                dy2d.dtype,
                dres2d.dtype,
                x2d.dtype,
                w.dtype,
                dx.dtype,
                dw_part.dtype,
                x2d.dtype,
                dy_row_stride,
                dres_row_stride,
                x_row_stride,
                hidden,
                ctx.llama_cast,
                ctx.offset_one,
                True,
                compute_dx,
                compute_dw,
                False,
                False,
                bwd_warps,
            )
            if not try_direct_launch(
                _rms_norm_bwd_split_1d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
            ):
                launch_triton_kernel(
                    _rms_norm_bwd_split_1d_kernel,
                    (n_ctas,),
                    cache_key,
                    dev_idx,
                    align_or,
                    runtime_args,
                    {
                        "BLOCK_0": _SPLIT_TILE_BLOCK_0,
                        "BLOCK_1": _SPLIT_TILE_BLOCK_1,
                        "EVEN_1": (hidden - _SPLIT_TILE_BLOCK_0) == _SPLIT_TILE_BLOCK_1,
                        "LLAMA_CAST": ctx.llama_cast,
                        "OFFSET_ONE": ctx.offset_one,
                        "HAS_D_RES": True,
                        "COMPUTE_DX": compute_dx,
                        "COMPUTE_DW": compute_dw,
                        "COMPUTE_DB": False,
                        "FUSED_DW_DB": False,
                        "num_warps": bwd_warps,
                    },
                )
        else:
            cache_key = (
                _rms_norm_bwd_1d_kernel,
                dev_idx,
                dy2d.dtype,
                dres2d.dtype,
                x2d.dtype,
                w.dtype,
                dx.dtype,
                dw_part.dtype,
                x2d.dtype,
                dy_row_stride,
                dres_row_stride,
                x_row_stride,
                hidden,
                ctx.llama_cast,
                ctx.offset_one,
                True,
                compute_dx,
                compute_dw,
                False,
                False,
                bwd_warps,
            )
            if not try_direct_launch(
                _rms_norm_bwd_1d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
            ):
                launch_triton_kernel(
                    _rms_norm_bwd_1d_kernel,
                    (n_ctas,),
                    cache_key,
                    dev_idx,
                    align_or,
                    runtime_args,
                    {
                        "BLOCK_H": block_h,
                        "EVEN_H": hidden == block_h,
                        "LLAMA_CAST": ctx.llama_cast,
                        "OFFSET_ONE": ctx.offset_one,
                        "HAS_D_RES": True,
                        "COMPUTE_DX": compute_dx,
                        "COMPUTE_DW": compute_dw,
                        "COMPUTE_DB": False,
                        "FUSED_DW_DB": False,
                        "num_warps": bwd_warps,
                    },
                )
        out_dx = dx if compute_dx else None
        out_dw = reduce_dw_part(dw_part, w.dtype) if compute_dw else None
        return out_dx, out_dw, None, None, None


def _residual_add_rms_norm_fwd(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    llama_cast: bool,
    offset_one: bool,
    *,
    save_rstd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    delta_c = delta if delta.is_contiguous() else delta.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    hidden = res_c.shape[-1]
    n_rows = res_c.numel() // hidden if hidden > 0 else 0
    res_dtype = res_c.dtype if res_c.dtype == delta_c.dtype else torch.promote_types(res_c.dtype, delta_c.dtype)
    out_dtype = res_dtype if (not llama_cast or res_dtype == w.dtype) else torch.promote_types(res_dtype, w.dtype)
    if n_rows == 0 or hidden == 0:
        res_out = res_c.new_empty(res_c.shape, dtype=res_dtype)
        rstd = res_c.new_empty((0,), dtype=torch.float32) if save_rstd else None
        return res_out, res_c.new_empty(res_c.shape, dtype=out_dtype), w, rstd

    dev = res_c.device
    res_out = torch.empty(res_c.shape, device=dev, dtype=res_dtype)
    norm_out = torch.empty(res_c.shape, device=dev, dtype=out_dtype)
    rstd = torch.empty((n_rows,), device=dev, dtype=torch.float32) if save_rstd else res_out
    dev_idx = res_c.get_device()
    rows_per_cta = _RES_NORM_ROWS_PER_CTA if n_rows >= _RES_NORM_MULTI_ROW_MIN_ROWS else 1
    n_ctas = n_rows if rows_per_cta == 1 else (n_rows + rows_per_cta - 1) // rows_per_cta
    align_or = (
        (
            (res_c.data_ptr() | delta_c.data_ptr() | w.data_ptr())
            if dev_idx >= 0
            else (
                res_c.data_ptr()
                | delta_c.data_ptr()
                | w.data_ptr()
                | res_out.data_ptr()
                | norm_out.data_ptr()
                | rstd.data_ptr()
            )
        )
        & 15
    ) | ((n_rows | hidden | rows_per_cta) >> 31)
    runtime_args = (res_c, delta_c, w, res_out, norm_out, rstd, n_rows, hidden, rows_per_cta, float(eps))
    if _uses_split_tile(hidden):
        cache_key = (
            _residual_add_rms_norm_split_fwd_kernel,
            dev_idx,
            res_c.dtype,
            delta_c.dtype,
            w.dtype,
            out_dtype,
            rstd.dtype,
            hidden,
            llama_cast,
            offset_one,
            save_rstd,
        )
        if not try_direct_launch(
            _residual_add_rms_norm_split_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
        ):
            launch_triton_kernel(
                _residual_add_rms_norm_split_fwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "BLOCK_0": _SPLIT_TILE_BLOCK_0,
                    "BLOCK_1": _SPLIT_TILE_BLOCK_1,
                    "EVEN_1": (hidden - _SPLIT_TILE_BLOCK_0) == _SPLIT_TILE_BLOCK_1,
                    "LLAMA_CAST": llama_cast,
                    "OFFSET_ONE": offset_one,
                    "SAVE_RSTD": save_rstd,
                    "num_warps": 8,
                },
            )
    else:
        _, block_h, num_warps = _launch_shape(hidden)
        cache_key = (
            _residual_add_rms_norm_fwd_kernel,
            dev_idx,
            res_c.dtype,
            delta_c.dtype,
            w.dtype,
            out_dtype,
            rstd.dtype,
            hidden,
            llama_cast,
            offset_one,
            save_rstd,
        )
        if not try_direct_launch(
            _residual_add_rms_norm_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
        ):
            launch_triton_kernel(
                _residual_add_rms_norm_fwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "BLOCK_H": block_h,
                    "EVEN_H": hidden == block_h,
                    "LLAMA_CAST": llama_cast,
                    "OFFSET_ONE": offset_one,
                    "SAVE_RSTD": save_rstd,
                    "num_warps": num_warps,
                },
            )
    return res_out, norm_out, w, (rstd if save_rstd else None)


def _rms_norm_scale_with_rstd_fwd(
    res_out: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    llama_cast: bool,
    offset_one: bool,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x2d, x_row_stride = _as_strided_2d(res_out)
    w = weight if weight.is_contiguous() else weight.contiguous()
    rstd_c = rstd if rstd.is_contiguous() else rstd.contiguous()
    hidden = res_out.shape[-1]
    n_rows = x2d.shape[0]
    if out_dtype is None:
        out_dtype = x2d.dtype if (not llama_cast or x2d.dtype == w.dtype) else torch.promote_types(x2d.dtype, w.dtype)
    if n_rows == 0 or hidden == 0:
        return x2d.new_empty(res_out.shape, dtype=out_dtype), x2d, w
    norm_out = torch.empty(res_out.shape, device=x2d.device, dtype=out_dtype)
    dev_idx = x2d.get_device()
    rows_per_cta = _RES_NORM_ROWS_PER_CTA if n_rows >= _RES_NORM_MULTI_ROW_MIN_ROWS else 1
    n_ctas = n_rows if rows_per_cta == 1 else (n_rows + rows_per_cta - 1) // rows_per_cta
    align_or = (
        (x2d.data_ptr() | w.data_ptr() | rstd_c.data_ptr() | (0 if dev_idx >= 0 else norm_out.data_ptr())) & 15
    ) | ((n_rows | x_row_stride | hidden | rows_per_cta) >> 31)
    runtime_args = (x2d, w, rstd_c, norm_out, n_rows, x_row_stride, hidden, rows_per_cta)
    if _uses_split_tile(hidden):
        num_warps = 4
        even_1 = (hidden - _SPLIT_TILE_BLOCK_0) == _SPLIT_TILE_BLOCK_1
        cache_key = (
            _rms_norm_scale_with_rstd_split_fwd_kernel,
            dev_idx,
            x2d.dtype,
            w.dtype,
            rstd_c.dtype,
            out_dtype,
            x_row_stride,
            hidden,
            llama_cast,
            offset_one,
            num_warps,
        )
        if not try_direct_launch(
            _rms_norm_scale_with_rstd_split_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
        ):
            launch_triton_kernel(
                _rms_norm_scale_with_rstd_split_fwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "BLOCK_0": _SPLIT_TILE_BLOCK_0,
                    "BLOCK_1": _SPLIT_TILE_BLOCK_1,
                    "EVEN_1": even_1,
                    "LLAMA_CAST": llama_cast,
                    "OFFSET_ONE": offset_one,
                    "num_warps": num_warps,
                },
            )
    else:
        _, block_h, base_warps = _launch_shape(hidden)
        num_warps = 4 if block_h >= 1024 else base_warps
        cache_key = (
            _rms_norm_scale_with_rstd_fwd_kernel,
            dev_idx,
            x2d.dtype,
            w.dtype,
            rstd_c.dtype,
            out_dtype,
            x_row_stride,
            hidden,
            llama_cast,
            offset_one,
            num_warps,
        )
        if not try_direct_launch(
            _rms_norm_scale_with_rstd_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
        ):
            launch_triton_kernel(
                _rms_norm_scale_with_rstd_fwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "BLOCK_H": block_h,
                    "EVEN_H": hidden == block_h,
                    "LLAMA_CAST": llama_cast,
                    "OFFSET_ONE": offset_one,
                    "num_warps": num_warps,
                },
            )
    return norm_out, x2d, w


def _residual_add_rms_norm_scale_with_rstd_fwd(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    llama_cast: bool,
    offset_one: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    delta_c = delta if delta.is_contiguous() else delta.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    rstd_c = rstd if rstd.is_contiguous() else rstd.contiguous()
    hidden = res_c.shape[-1]
    n_rows = res_c.numel() // hidden if hidden > 0 else 0
    res_dtype = res_c.dtype if res_c.dtype == delta_c.dtype else torch.promote_types(res_c.dtype, delta_c.dtype)
    out_dtype = res_dtype if (not llama_cast or res_dtype == w.dtype) else torch.promote_types(res_dtype, w.dtype)
    if n_rows == 0 or hidden == 0:
        return res_c.new_empty(res_c.shape, dtype=res_dtype), res_c.new_empty(res_c.shape, dtype=out_dtype), w
    dev = res_c.device
    res_out = torch.empty(res_c.shape, device=dev, dtype=res_dtype)
    norm_out = torch.empty(res_c.shape, device=dev, dtype=out_dtype)
    dev_idx = res_c.get_device()
    rows_per_cta = _RES_NORM_ROWS_PER_CTA if n_rows >= _RES_NORM_MULTI_ROW_MIN_ROWS else 1
    n_ctas = n_rows if rows_per_cta == 1 else (n_rows + rows_per_cta - 1) // rows_per_cta
    align_or = (
        (
            (res_c.data_ptr() | delta_c.data_ptr() | w.data_ptr() | rstd_c.data_ptr())
            if dev_idx >= 0
            else (
                res_c.data_ptr()
                | delta_c.data_ptr()
                | w.data_ptr()
                | rstd_c.data_ptr()
                | res_out.data_ptr()
                | norm_out.data_ptr()
            )
        )
        & 15
    ) | ((n_rows | hidden | rows_per_cta) >> 31)
    runtime_args = (res_c, delta_c, w, rstd_c, res_out, norm_out, n_rows, hidden, rows_per_cta)
    if _uses_split_tile(hidden):
        num_warps = 4
        even_1 = (hidden - _SPLIT_TILE_BLOCK_0) == _SPLIT_TILE_BLOCK_1
        cache_key = (
            _residual_add_rms_norm_scale_with_rstd_split_fwd_kernel,
            dev_idx,
            res_c.dtype,
            delta_c.dtype,
            w.dtype,
            rstd_c.dtype,
            out_dtype,
            hidden,
            llama_cast,
            offset_one,
            num_warps,
        )
        if not try_direct_launch(
            _residual_add_rms_norm_scale_with_rstd_split_fwd_kernel,
            n_ctas,
            1,
            1,
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
        ):
            launch_triton_kernel(
                _residual_add_rms_norm_scale_with_rstd_split_fwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "BLOCK_0": _SPLIT_TILE_BLOCK_0,
                    "BLOCK_1": _SPLIT_TILE_BLOCK_1,
                    "EVEN_1": even_1,
                    "LLAMA_CAST": llama_cast,
                    "OFFSET_ONE": offset_one,
                    "num_warps": num_warps,
                },
            )
    else:
        _, block_h, base_warps = _launch_shape(hidden)
        num_warps = 4 if block_h >= 1024 else base_warps
        cache_key = (
            _residual_add_rms_norm_scale_with_rstd_fwd_kernel,
            dev_idx,
            res_c.dtype,
            delta_c.dtype,
            w.dtype,
            rstd_c.dtype,
            out_dtype,
            hidden,
            llama_cast,
            offset_one,
            num_warps,
        )
        if not try_direct_launch(
            _residual_add_rms_norm_scale_with_rstd_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
        ):
            launch_triton_kernel(
                _residual_add_rms_norm_scale_with_rstd_fwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "BLOCK_H": block_h,
                    "EVEN_H": hidden == block_h,
                    "LLAMA_CAST": llama_cast,
                    "OFFSET_ONE": offset_one,
                    "num_warps": num_warps,
                },
            )
    return res_out, norm_out, w


def _residual_add_rms_norm_bwd_core(
    ctx, grad_res: torch.Tensor | None, grad_norm: torch.Tensor | None, *, has_bias: bool = False
) -> tuple[torch.Tensor | None, ...]:
    res_out, w, rstd = ctx.saved_tensors
    compute_dx = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
    compute_dw = ctx.needs_input_grad[2]
    compute_db = has_bias and ctx.needs_input_grad[3]
    if grad_norm is None:
        d_res = None
        d_delta = None
        d_bias = None
        if grad_res is not None:
            if ctx.needs_input_grad[0]:
                d_res = grad_res if grad_res.dtype == ctx.res_dtype else grad_res.to(ctx.res_dtype)
            if ctx.needs_input_grad[1]:
                d_delta = grad_res if grad_res.dtype == ctx.delta_dtype else grad_res.to(ctx.delta_dtype)
            if compute_db:
                g_for_b = grad_res if grad_res.dtype == ctx.delta_dtype else grad_res.to(ctx.delta_dtype)
                d_bias = g_for_b.reshape(-1, g_for_b.shape[-1]).sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype)
        return (d_res, d_delta, None, d_bias) if has_bias else (d_res, d_delta, None)
    hidden = res_out.shape[-1]
    n_rows = res_out.numel() // hidden if hidden > 0 else 0
    if n_rows == 0 or hidden == 0 or not (compute_dx or compute_dw or compute_db):
        d_total = torch.zeros_like(res_out) if compute_dx else None
        dw = torch.zeros_like(w) if compute_dw else None
        db = torch.zeros((hidden,), device=res_out.device, dtype=ctx.bias_dtype) if compute_db else None
        base = (
            (d_total if d_total.dtype == ctx.res_dtype else d_total.to(ctx.res_dtype))
            if (d_total is not None and ctx.needs_input_grad[0])
            else None,
            (d_total if d_total.dtype == ctx.delta_dtype else d_total.to(ctx.delta_dtype))
            if (d_total is not None and ctx.needs_input_grad[1])
            else None,
            dw,
        )
        return (*base, db) if has_bias else base
    dy2d, dy_row_stride = _as_strided_2d(grad_norm)
    if grad_res is not None:
        dres2d, dres_row_stride = _as_strided_2d(grad_res)
    else:
        dres2d, dres_row_stride = dy2d, dy_row_stride
    x2d = res_out
    has_d_res = grad_res is not None
    use_split = _uses_split_tile(hidden)
    # Split-tile (2048+1024) cuts register footprint 25% with zero dead warps, restoring 8 warps and up to 4 CTAs/SM.
    # For full 4096-wide rows with HAS_D_RES=True, 16 warps halves per-thread elements (16 -> 8) for high occupancy.
    if use_split:
        block_h = 0
        bwd_warps = 8
    else:
        _, block_h, base_warps = _launch_shape(hidden)
        bwd_warps = 16 if (has_d_res and block_h >= 4096) else base_warps
    max_ctas = 4 if (use_split and n_rows >= 16384) else 2
    fuse_db = compute_db and ctx.delta_dtype == res_out.dtype
    fuse_dw_db = compute_dw and fuse_db and w.dtype == ctx.bias_dtype
    need_dx_val = compute_dx or compute_db
    dev = x2d.device
    dev_idx = x2d.get_device()
    rows_per_cta, n_ctas = _bwd_grid_cached(dev_idx, n_rows, 1, bwd_warps, compute_dw or fuse_db, max_ctas)
    dx = torch.empty(res_out.shape, device=dev, dtype=x2d.dtype) if need_dx_val else x2d
    dw_width = 2 * hidden if fuse_dw_db else hidden
    dw_part = torch.empty((n_ctas, dw_width), device=dev, dtype=torch.float32) if compute_dw else x2d
    db_part = torch.empty((n_ctas, hidden), device=dev, dtype=torch.float32) if (fuse_db and not fuse_dw_db) else x2d
    align_or = (
        (
            (dy2d.data_ptr() | dres2d.data_ptr() | x2d.data_ptr() | w.data_ptr() | rstd.data_ptr())
            if dev_idx >= 0
            else (
                dy2d.data_ptr()
                | dres2d.data_ptr()
                | x2d.data_ptr()
                | w.data_ptr()
                | rstd.data_ptr()
                | dx.data_ptr()
                | dw_part.data_ptr()
                | db_part.data_ptr()
            )
        )
        & 15
    ) | ((n_rows | dy_row_stride | dres_row_stride | dw_width | rows_per_cta) >> 31)
    runtime_args = (
        dy2d,
        dres2d,
        x2d,
        w,
        rstd,
        dx,
        dw_part,
        db_part,
        n_rows,
        dy_row_stride,
        dres_row_stride,
        hidden,
        hidden,
        rows_per_cta,
    )
    if use_split:
        cache_key = (
            _rms_norm_bwd_split_1d_kernel,
            dev_idx,
            dy2d.dtype,
            dres2d.dtype,
            x2d.dtype,
            w.dtype,
            dx.dtype,
            dw_part.dtype,
            db_part.dtype,
            dy_row_stride,
            dres_row_stride,
            hidden,
            hidden,
            ctx.llama_cast,
            ctx.offset_one,
            has_d_res,
            need_dx_val,
            compute_dw,
            fuse_db,
            fuse_dw_db,
            bwd_warps,
        )
        if not try_direct_launch(
            _rms_norm_bwd_split_1d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
        ):
            launch_triton_kernel(
                _rms_norm_bwd_split_1d_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "BLOCK_0": _SPLIT_TILE_BLOCK_0,
                    "BLOCK_1": _SPLIT_TILE_BLOCK_1,
                    "EVEN_1": (hidden - _SPLIT_TILE_BLOCK_0) == _SPLIT_TILE_BLOCK_1,
                    "LLAMA_CAST": ctx.llama_cast,
                    "OFFSET_ONE": ctx.offset_one,
                    "HAS_D_RES": has_d_res,
                    "COMPUTE_DX": need_dx_val,
                    "COMPUTE_DW": compute_dw,
                    "COMPUTE_DB": fuse_db,
                    "FUSED_DW_DB": fuse_dw_db,
                    "num_warps": bwd_warps,
                },
            )
    else:
        cache_key = (
            _rms_norm_bwd_1d_kernel,
            dev_idx,
            dy2d.dtype,
            dres2d.dtype,
            x2d.dtype,
            w.dtype,
            dx.dtype,
            dw_part.dtype,
            db_part.dtype,
            dy_row_stride,
            dres_row_stride,
            hidden,
            hidden,
            ctx.llama_cast,
            ctx.offset_one,
            has_d_res,
            need_dx_val,
            compute_dw,
            fuse_db,
            fuse_dw_db,
            bwd_warps,
        )
        if not try_direct_launch(_rms_norm_bwd_1d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args):
            launch_triton_kernel(
                _rms_norm_bwd_1d_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "BLOCK_H": block_h,
                    "EVEN_H": hidden == block_h,
                    "LLAMA_CAST": ctx.llama_cast,
                    "OFFSET_ONE": ctx.offset_one,
                    "HAS_D_RES": has_d_res,
                    "COMPUTE_DX": need_dx_val,
                    "COMPUTE_DW": compute_dw,
                    "COMPUTE_DB": fuse_db,
                    "FUSED_DW_DB": fuse_dw_db,
                    "num_warps": bwd_warps,
                },
            )
    d_total = dx if compute_dx else None
    if fuse_dw_db:
        dw_db = reduce_dw_part(dw_part, w.dtype)
        out_dw, out_db = dw_db.split((hidden, hidden), dim=0)
    elif compute_dw and fuse_db:
        out_dw, out_db = reduce_dw_pair_part(dw_part, db_part, w.dtype, ctx.bias_dtype)
    else:
        out_dw = reduce_dw_part(dw_part, w.dtype) if compute_dw else None
        out_db = None
    base = (
        (d_total if d_total.dtype == ctx.res_dtype else d_total.to(ctx.res_dtype))
        if (d_total is not None and ctx.needs_input_grad[0])
        else None,
        (d_total if d_total.dtype == ctx.delta_dtype else d_total.to(ctx.delta_dtype))
        if (d_total is not None and ctx.needs_input_grad[1])
        else None,
        out_dw,
    )
    if not has_bias:
        return base
    if fuse_dw_db or (compute_dw and fuse_db):
        return (*base, out_db)
    if fuse_db:
        out_db = reduce_dw_part(db_part, ctx.bias_dtype)
    elif compute_db:
        d_for_b = dx if dx.dtype == ctx.delta_dtype else dx.to(ctx.delta_dtype)
        out_db = d_for_b.reshape(-1, hidden).sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype)
    else:
        out_db = None
    return (*base, out_db)


class _ResidualAddRmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        llama_cast: bool,
        offset_one: bool,
        rstd_slot: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res_out, norm_out, w, rstd = _residual_add_rms_norm_fwd(
            residual, delta, weight, eps, llama_cast, offset_one, save_rstd=True
        )
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd.detach()
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(res_out, w, rstd)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        ctx.res_dtype = residual.dtype
        ctx.delta_dtype = delta.dtype
        return res_out, norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res: torch.Tensor | None, grad_norm: torch.Tensor | None):
        return (*_residual_add_rms_norm_bwd_core(ctx, grad_res, grad_norm), None, None, None, None)


class _ResidualAddRmsNormWithBiasGrad(torch.autograd.Function):
    """Fused residual-add + RMSNorm whose backward also reduces ``d_delta.sum(0)`` for an upstream linear bias
    in registers without reading ``d_delta`` back from HBM."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        delta_bias: torch.Tensor,
        eps: float,
        llama_cast: bool,
        offset_one: bool,
        rstd_slot: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res_out, norm_out, w, rstd = _residual_add_rms_norm_fwd(
            residual, delta, weight, eps, llama_cast, offset_one, save_rstd=True
        )
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd.detach()
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(res_out, w, rstd)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        ctx.res_dtype = residual.dtype
        ctx.delta_dtype = delta.dtype
        ctx.bias_dtype = delta_bias.dtype
        return res_out, norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res: torch.Tensor | None, grad_norm: torch.Tensor | None):
        return (*_residual_add_rms_norm_bwd_core(ctx, grad_res, grad_norm, has_bias=True), None, None, None, None)


class _ReplayResidualAddRmsNormFromRstd(torch.autograd.Function):
    """Pass-2 reduction-free replay for chained residual-add + RMSNorm reusing only Pass-1 ``saved_rstd``
    (4 B/token): recomputes ``res_out = residual + delta`` and scales without ``tl.sum``/``rsqrt``/barriers."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        saved_rstd: torch.Tensor,
        llama_cast: bool,
        offset_one: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rstd_d = saved_rstd.detach()
        if rstd_d.is_cuda:
            rstd_d.record_stream(torch.cuda.current_stream(rstd_d.device))
        rstd_c = (
            rstd_d
            if (rstd_d.is_contiguous() and rstd_d.dtype == torch.float32)
            else rstd_d.to(torch.float32).contiguous()
        )
        res_out, norm_out, w = _residual_add_rms_norm_scale_with_rstd_fwd(
            residual, delta, weight, rstd_c, llama_cast, offset_one
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(res_out, w, rstd_c)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        ctx.res_dtype = residual.dtype
        ctx.delta_dtype = delta.dtype
        return res_out, norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res: torch.Tensor | None, grad_norm: torch.Tensor | None):
        return (*_residual_add_rms_norm_bwd_core(ctx, grad_res, grad_norm), None, None, None)


class _ReplayResidualAddRmsNorm(torch.autograd.Function):
    """Pass-2 recompute replay for residual-add + RMSNorm: reuses Pass-1 ``(saved_res_out, saved_rstd)`` via
    reduction-free scaling (skipping ``residual + delta`` and ``tl.sum``/``rsqrt``) and routes exact backward grads
    to ``residual``, ``delta``, and Pass-2's live ``weight``."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        saved_res_out: torch.Tensor,
        saved_rstd: torch.Tensor,
        llama_cast: bool,
        offset_one: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res_d = saved_res_out.detach()
        rstd_d = saved_rstd.detach()
        if res_d.is_cuda:
            stream = torch.cuda.current_stream(res_d.device)
            res_d.record_stream(stream)
            rstd_d.record_stream(stream)
        res_c = res_d if res_d.is_contiguous() else res_d.contiguous()
        rstd_c = rstd_d if rstd_d.is_contiguous() else rstd_d.contiguous()
        norm_out, _, w = _rms_norm_scale_with_rstd_fwd(res_c, weight, rstd_c, llama_cast, offset_one)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(res_c, w, rstd_c)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        ctx.res_dtype = residual.dtype
        ctx.delta_dtype = delta.dtype
        return res_c.view_as(res_c), norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res: torch.Tensor | None, grad_norm: torch.Tensor | None):
        return (*_residual_add_rms_norm_bwd_core(ctx, grad_res, grad_norm), None, None, None, None)


class _ReplayResidualAddRmsNormFull(torch.autograd.Function):
    """Zero-kernel Pass-2 replay for residual-add + RMSNorm reusing Pass-1 ``(saved_res_out, saved_norm_out, saved_rstd)``."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        saved_res_out: torch.Tensor,
        saved_norm_out: torch.Tensor,
        saved_rstd: torch.Tensor,
        llama_cast: bool,
        offset_one: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res_d = saved_res_out.detach()
        norm_d = saved_norm_out.detach()
        rstd_d = saved_rstd.detach()
        if res_d.is_cuda:
            stream = torch.cuda.current_stream(res_d.device)
            res_d.record_stream(stream)
            norm_d.record_stream(stream)
            rstd_d.record_stream(stream)
        res_c = res_d if res_d.is_contiguous() else res_d.contiguous()
        rstd_c = (
            rstd_d
            if (rstd_d.is_contiguous() and rstd_d.dtype == torch.float32)
            else rstd_d.to(torch.float32).contiguous()
        )
        w = weight if weight.is_contiguous() else weight.contiguous()
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(res_c, w, rstd_c)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        ctx.res_dtype = residual.dtype
        ctx.delta_dtype = delta.dtype
        return res_c.view_as(res_c), norm_d.view_as(norm_d)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res: torch.Tensor | None, grad_norm: torch.Tensor | None):
        return (*_residual_add_rms_norm_bwd_core(ctx, grad_res, grad_norm), None, None, None, None, None)


class _ReplayResidualAddRmsNormWithBiasGrad(torch.autograd.Function):
    """Pass-2 recompute replay for residual-add + RMSNorm that also accumulates ``d_delta.sum(0)`` for a deferred
    upstream linear bias in registers during backward."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        delta_bias: torch.Tensor,
        saved_res_out: torch.Tensor,
        saved_rstd: torch.Tensor,
        llama_cast: bool,
        offset_one: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res_d = saved_res_out.detach()
        rstd_d = saved_rstd.detach()
        if res_d.is_cuda:
            stream = torch.cuda.current_stream(res_d.device)
            res_d.record_stream(stream)
            rstd_d.record_stream(stream)
        res_c = res_d if res_d.is_contiguous() else res_d.contiguous()
        rstd_c = rstd_d if rstd_d.is_contiguous() else rstd_d.contiguous()
        norm_out, _, w = _rms_norm_scale_with_rstd_fwd(res_c, weight, rstd_c, llama_cast, offset_one)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(res_c, w, rstd_c)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        ctx.res_dtype = residual.dtype
        ctx.delta_dtype = delta.dtype
        ctx.bias_dtype = delta_bias.dtype
        return res_c.view_as(res_c), norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res: torch.Tensor | None, grad_norm: torch.Tensor | None):
        return (*_residual_add_rms_norm_bwd_core(ctx, grad_res, grad_norm, has_bias=True), None, None, None, None)


@functools.cache
def _dual_split_launch_shape(d_q: int, d_kv: int, d_rot: int) -> tuple[int, int, int, int]:
    block_q = max(32, triton.next_power_of_2(d_q))
    block_kv = max(32, triton.next_power_of_2(d_kv))
    block_rot = max(16, triton.next_power_of_2(d_rot))
    max_block = max(block_q, block_kv, block_rot)
    num_warps = 2 if max_block <= 1024 else (8 if max_block <= 4096 else 16)
    return block_q, block_kv, block_rot, num_warps


def _dual_llama_rms_norm_split_fwd(
    x2d: torch.Tensor,
    x_row_stride: int,
    lead: tuple[int, ...],
    w_q: torch.Tensor,
    w_kv: torch.Tensor,
    d_q: int,
    d_kv: int,
    d_rot: int,
    eps_q: float,
    eps_kv: float,
    *,
    save_rstd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    n_rows = x2d.shape[0]
    out_q_dtype = x2d.dtype if x2d.dtype == w_q.dtype else torch.promote_types(x2d.dtype, w_q.dtype)
    out_kv_dtype = x2d.dtype if x2d.dtype == w_kv.dtype else torch.promote_types(x2d.dtype, w_kv.dtype)
    y_q = torch.empty((*lead, d_q), device=x2d.device, dtype=out_q_dtype)
    y_kv = torch.empty((*lead, d_kv), device=x2d.device, dtype=out_kv_dtype)
    y_rot = torch.empty((*lead, d_rot), device=x2d.device, dtype=x2d.dtype)
    if n_rows == 0:
        rstd_pair = x2d.new_empty((2, 0), dtype=torch.float32) if save_rstd else None
        return y_q, y_kv, y_rot, rstd_pair
    if save_rstd:
        # Pad row stride to a multiple of 4 floats (16 bytes) so rstd_kv keeps 16-byte alignment for direct launch
        # even when n_rows % 4 != 0.
        rstd_stride = (n_rows + 3) & ~3
        rstd_pair = torch.empty((2, rstd_stride), device=x2d.device, dtype=torch.float32)
        rstd_q = rstd_pair[0]
        rstd_kv = rstd_pair[1]
    else:
        rstd_pair = None
        rstd_q = x2d
        rstd_kv = x2d
    dev_idx = (x2d.device.index or 0) if x2d.device.type == "cuda" else -1
    rows_per_cta = 8 if n_rows >= 16384 else (4 if n_rows >= 4096 else 1)
    n_ctas = (n_rows + rows_per_cta - 1) // rows_per_cta
    align_or = (
        (
            x2d.data_ptr()
            | w_q.data_ptr()
            | w_kv.data_ptr()
            | y_q.data_ptr()
            | y_kv.data_ptr()
            | y_rot.data_ptr()
            | rstd_q.data_ptr()
            | rstd_kv.data_ptr()
        )
        & 15
    ) | ((n_rows | x_row_stride | d_q | d_kv | d_rot | rows_per_cta) >> 31)
    cache_key = (
        _dual_llama_rms_norm_split_fwd_kernel,
        dev_idx,
        x2d.dtype,
        w_q.dtype,
        w_kv.dtype,
        out_q_dtype,
        out_kv_dtype,
        rstd_q.dtype,
        x_row_stride,
        d_q,
        d_kv,
        d_rot,
        save_rstd,
    )
    runtime_args = (
        x2d,
        w_q,
        w_kv,
        y_q,
        y_kv,
        y_rot,
        rstd_q,
        rstd_kv,
        n_rows,
        x_row_stride,
        d_q,
        d_kv,
        d_rot,
        rows_per_cta,
        float(eps_q),
        float(eps_kv),
    )
    if not try_direct_launch(
        _dual_llama_rms_norm_split_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
    ):
        block_q, block_kv, block_rot, bwd_warps = _dual_split_launch_shape(d_q, d_kv, d_rot)
        # 1 warp/CTA for <= 1024 widths eliminates inter-warp SMEM bar.sync and enables 128-bit vector loads.
        fwd_warps = 1 if max(block_q, block_kv, block_rot) <= 1024 else bwd_warps
        launch_triton_kernel(
            _dual_llama_rms_norm_split_fwd_kernel,
            (n_ctas,),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "BLOCK_Q": block_q,
                "BLOCK_KV": block_kv,
                "BLOCK_ROT": block_rot,
                "EVEN_Q": d_q == block_q,
                "EVEN_KV": d_kv == block_kv,
                "EVEN_ROT": d_rot == block_rot,
                "SAVE_RSTD": save_rstd,
                "num_warps": fwd_warps,
            },
        )
    return y_q, y_kv, y_rot, rstd_pair


def _dual_llama_rms_norm_split_scale_with_rstd_fwd(
    x2d: torch.Tensor,
    x_row_stride: int,
    lead: tuple[int, ...],
    w_q: torch.Tensor,
    w_kv: torch.Tensor,
    rstd_pair: torch.Tensor,
    d_q: int,
    d_kv: int,
    d_rot: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows = x2d.shape[0]
    out_q_dtype = x2d.dtype if x2d.dtype == w_q.dtype else torch.promote_types(x2d.dtype, w_q.dtype)
    out_kv_dtype = x2d.dtype if x2d.dtype == w_kv.dtype else torch.promote_types(x2d.dtype, w_kv.dtype)
    y_q = torch.empty((*lead, d_q), device=x2d.device, dtype=out_q_dtype)
    y_kv = torch.empty((*lead, d_kv), device=x2d.device, dtype=out_kv_dtype)
    y_rot = torch.empty((*lead, d_rot), device=x2d.device, dtype=x2d.dtype)
    if n_rows == 0:
        return y_q, y_kv, y_rot
    rstd_q = rstd_pair[0]
    rstd_kv = rstd_pair[1]
    dev_idx = (x2d.device.index or 0) if x2d.device.type == "cuda" else -1
    rows_per_cta = 8 if n_rows >= 16384 else (4 if n_rows >= 4096 else 1)
    n_ctas = (n_rows + rows_per_cta - 1) // rows_per_cta
    align_or = (
        (
            x2d.data_ptr()
            | w_q.data_ptr()
            | w_kv.data_ptr()
            | y_q.data_ptr()
            | y_kv.data_ptr()
            | y_rot.data_ptr()
            | rstd_q.data_ptr()
            | rstd_kv.data_ptr()
        )
        & 15
    ) | ((n_rows | x_row_stride | d_q | d_kv | d_rot | rows_per_cta) >> 31)
    cache_key = (
        _dual_llama_rms_norm_split_scale_with_rstd_kernel,
        dev_idx,
        x2d.dtype,
        w_q.dtype,
        w_kv.dtype,
        out_q_dtype,
        out_kv_dtype,
        rstd_q.dtype,
        x_row_stride,
        d_q,
        d_kv,
        d_rot,
    )
    runtime_args = (
        x2d,
        w_q,
        w_kv,
        y_q,
        y_kv,
        y_rot,
        rstd_q,
        rstd_kv,
        n_rows,
        x_row_stride,
        d_q,
        d_kv,
        d_rot,
        rows_per_cta,
    )
    if not try_direct_launch(
        _dual_llama_rms_norm_split_scale_with_rstd_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
    ):
        block_q, block_kv, block_rot, bwd_warps = _dual_split_launch_shape(d_q, d_kv, d_rot)
        fwd_warps = 1 if max(block_q, block_kv, block_rot) <= 1024 else bwd_warps
        launch_triton_kernel(
            _dual_llama_rms_norm_split_scale_with_rstd_kernel,
            (n_ctas,),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "BLOCK_Q": block_q,
                "BLOCK_KV": block_kv,
                "BLOCK_ROT": block_rot,
                "EVEN_Q": d_q == block_q,
                "EVEN_KV": d_kv == block_kv,
                "EVEN_ROT": d_rot == block_rot,
                "num_warps": fwd_warps,
            },
        )
    return y_q, y_kv, y_rot


class _ReplayDualLlamaRmsNormSplit(torch.autograd.Function):
    """Pass-2 reduction-free replay for :class:`_DualLlamaRmsNormSplit` reusing Pass-1 ``rstd_pair``."""

    @staticmethod
    def forward(
        ctx,
        qkv_a: torch.Tensor,
        w_q: torch.Tensor,
        w_kv: torch.Tensor,
        saved_rstd_pair: torch.Tensor,
        d_q: int,
        d_kv: int,
        d_rot: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead = qkv_a.shape[:-1]
        x2d, x_row_stride = _as_strided_2d(qkv_a)
        wq = w_q if w_q.is_contiguous() else w_q.contiguous()
        wkv = w_kv if w_kv.is_contiguous() else w_kv.contiguous()
        rstd_d = saved_rstd_pair.detach()
        if rstd_d.is_cuda:
            rstd_d.record_stream(torch.cuda.current_stream(rstd_d.device))
        rstd_c = rstd_d if rstd_d.is_contiguous() else rstd_d.contiguous()
        y_q, y_kv, y_rot = _dual_llama_rms_norm_split_scale_with_rstd_fwd(
            x2d, x_row_stride, lead, wq, wkv, rstd_c, d_q, d_kv, d_rot
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x2d, wq, wkv, rstd_c)
        ctx.in_shape = qkv_a.shape
        ctx.dims = (d_q, d_kv, d_rot)
        return y_q, y_kv, y_rot

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_kv: torch.Tensor | None, grad_rot: torch.Tensor | None):
        dx, dw_q, dw_kv, *_ = _DualLlamaRmsNormSplit.backward(ctx, grad_q, grad_kv, grad_rot)
        return dx, dw_q, dw_kv, None, None, None, None


class _ReplayDualLlamaRmsNormSplitFull(torch.autograd.Function):
    """Zero-kernel Pass-2 replay for :class:`_DualLlamaRmsNormSplit` reusing Pass-1 ``(y_q, y_kv, y_rot, rstd_pair)``."""

    @staticmethod
    def forward(
        ctx,
        qkv_a: torch.Tensor,
        w_q: torch.Tensor,
        w_kv: torch.Tensor,
        saved_y_q: torch.Tensor,
        saved_y_kv: torch.Tensor,
        saved_y_rot: torch.Tensor,
        saved_rstd_pair: torch.Tensor,
        d_q: int,
        d_kv: int,
        d_rot: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x2d, _ = _as_strided_2d(qkv_a)
        wq = w_q if w_q.is_contiguous() else w_q.contiguous()
        wkv = w_kv if w_kv.is_contiguous() else w_kv.contiguous()
        yq_d = saved_y_q.detach()
        ykv_d = saved_y_kv.detach()
        yrot_d = saved_y_rot.detach()
        rstd_d = saved_rstd_pair.detach()
        if rstd_d.is_cuda:
            stream = torch.cuda.current_stream(rstd_d.device)
            yq_d.record_stream(stream)
            ykv_d.record_stream(stream)
            yrot_d.record_stream(stream)
            rstd_d.record_stream(stream)
        rstd_c = (
            rstd_d
            if (rstd_d.is_contiguous() and rstd_d.dtype == torch.float32)
            else rstd_d.to(torch.float32).contiguous()
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x2d, wq, wkv, rstd_c)
        ctx.in_shape = qkv_a.shape
        ctx.dims = (d_q, d_kv, d_rot)
        return yq_d.view_as(yq_d), ykv_d.view_as(ykv_d), yrot_d.view_as(yrot_d)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_kv: torch.Tensor | None, grad_rot: torch.Tensor | None):
        dx, dw_q, dw_kv, *_ = _DualLlamaRmsNormSplit.backward(ctx, grad_q, grad_kv, grad_rot)
        return dx, dw_q, dw_kv, None, None, None, None, None, None, None


def dual_llama_rms_norm_split_fwd(
    qkv_a: torch.Tensor,
    w_q: torch.Tensor,
    w_kv: torch.Tensor,
    d_q: int,
    d_kv: int,
    d_rot: int,
    eps_q: float,
    eps_kv: float,
    *,
    save_rstd: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Run fused split + dual Llama-mode RMSNorm forward on packed ``[q_a | kv_pass | k_rot]`` and return
    ``(x2d, w_q_c, w_kv_c, y_q, y_kv, y_rot, rstd_pair)`` for callers fusing downstream autograd nodes."""
    lead = qkv_a.shape[:-1]
    x2d, x_row_stride = _as_strided_2d(qkv_a)
    wq = w_q if w_q.is_contiguous() else w_q.contiguous()
    wkv = w_kv if w_kv.is_contiguous() else w_kv.contiguous()
    y_q, y_kv, y_rot, rstd_pair = _dual_llama_rms_norm_split_fwd(
        x2d, x_row_stride, lead, wq, wkv, d_q, d_kv, d_rot, eps_q, eps_kv, save_rstd=save_rstd
    )
    return x2d, wq, wkv, y_q, y_kv, y_rot, rstd_pair


def dual_llama_rms_norm_split_scale_with_rstd(
    x2d: torch.Tensor,
    lead: tuple[int, ...],
    w_q: torch.Tensor,
    w_kv: torch.Tensor,
    rstd_pair: torch.Tensor,
    d_q: int,
    d_kv: int,
    d_rot: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduction-free split + dual Llama-mode RMSNorm scaling from saved ``(x2d, w_q, w_kv, rstd_pair)``."""
    x2d_strided, x_row_stride = _as_strided_2d(x2d)
    wq = w_q if w_q.is_contiguous() else w_q.contiguous()
    wkv = w_kv if w_kv.is_contiguous() else w_kv.contiguous()
    rstd_c = rstd_pair if rstd_pair.is_contiguous() else rstd_pair.contiguous()
    return _dual_llama_rms_norm_split_scale_with_rstd_fwd(
        x2d_strided, x_row_stride, lead, wq, wkv, rstd_c, d_q, d_kv, d_rot
    )


def dual_llama_rms_norm_split_bwd(
    x2d: torch.Tensor,
    in_shape: tuple[int, ...],
    wq: torch.Tensor,
    wkv: torch.Tensor,
    rstd_pair: torch.Tensor,
    d_q: int,
    d_kv: int,
    d_rot: int,
    grad_q: torch.Tensor | None,
    grad_kv: torch.Tensor | None,
    grad_rot: torch.Tensor | None,
    *,
    compute_dx: bool,
    compute_dw_q: bool,
    compute_dw_kv: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Fused backward for split + dual Llama-mode RMSNorm returning ``(dx, dw_q, dw_kv)``."""
    has_dq = grad_q is not None
    has_dkv = grad_kv is not None
    has_drot = grad_rot is not None
    compute_dw_q = compute_dw_q and has_dq
    compute_dw_kv = compute_dw_kv and has_dkv
    n_rows = x2d.shape[0]
    if not (has_dq or has_dkv or has_drot) or not (compute_dx or compute_dw_q or compute_dw_kv):
        return None, None, None
    if n_rows == 0:
        dx = torch.zeros(in_shape, device=x2d.device, dtype=x2d.dtype) if compute_dx else None
        dw_q = torch.zeros_like(wq) if compute_dw_q else None
        dw_kv = torch.zeros_like(wkv) if compute_dw_kv else None
        return dx, dw_q, dw_kv

    wq = wq if wq.is_contiguous() else wq.contiguous()
    wkv = wkv if wkv.is_contiguous() else wkv.contiguous()
    rstd_c = rstd_pair if rstd_pair.is_contiguous() else rstd_pair.contiguous()
    rstd_q = rstd_c[0]
    rstd_kv = rstd_c[1]
    x2d, x_row_stride = _as_strided_2d(x2d)
    dy_q2d, dy_q_stride = _as_strided_2d(grad_q) if has_dq else (x2d, x_row_stride)
    dy_kv2d, dy_kv_stride = _as_strided_2d(grad_kv) if has_dkv else (x2d, x_row_stride)
    dy_rot2d, dy_rot_stride = _as_strided_2d(grad_rot) if has_drot else (x2d, x_row_stride)
    block_q, block_kv, block_rot, num_warps = _dual_split_launch_shape(d_q, d_kv, d_rot)
    compute_any_dw = compute_dw_q or compute_dw_kv
    # Scale CTA occupancy with n_rows (and 2-warp CTAs) so dual_rms saturates HBM bandwidth while dw_part fits L2.
    if num_warps <= 2:
        max_ctas = 12 if n_rows >= 16384 else (8 if n_rows >= 4096 else 4)
    else:
        max_ctas = 8 if n_rows >= 16384 else (4 if n_rows >= 4096 else 2)
    rows_per_cta, n_ctas = _bwd_grid(x2d.device, n_rows, 1, num_warps, compute_any_dw, max_ctas_per_sm=max_ctas)
    dx = torch.empty(in_shape, device=x2d.device, dtype=x2d.dtype) if compute_dx else x2d
    dw_part = torch.empty((n_ctas, d_q + d_kv), device=x2d.device, dtype=torch.float32) if compute_any_dw else x2d
    dev_idx = (x2d.device.index or 0) if x2d.device.type == "cuda" else -1
    align_or = (
        (
            dy_q2d.data_ptr()
            | dy_kv2d.data_ptr()
            | dy_rot2d.data_ptr()
            | x2d.data_ptr()
            | wq.data_ptr()
            | wkv.data_ptr()
            | rstd_q.data_ptr()
            | rstd_kv.data_ptr()
            | dx.data_ptr()
            | dw_part.data_ptr()
        )
        & 15
    ) | (
        (n_rows | dy_q_stride | dy_kv_stride | dy_rot_stride | x_row_stride | d_q | d_kv | d_rot | rows_per_cta) >> 31
    )
    cache_key = (
        _dual_llama_rms_norm_split_bwd_kernel,
        dev_idx,
        dy_q2d.dtype,
        dy_kv2d.dtype,
        dy_rot2d.dtype,
        x2d.dtype,
        wq.dtype,
        wkv.dtype,
        dx.dtype,
        dw_part.dtype,
        dy_q_stride,
        dy_kv_stride,
        dy_rot_stride,
        x_row_stride,
        d_q,
        d_kv,
        d_rot,
        has_dq,
        has_dkv,
        has_drot,
        compute_dx,
        compute_dw_q,
        compute_dw_kv,
    )
    runtime_args = (
        dy_q2d,
        dy_kv2d,
        dy_rot2d,
        x2d,
        wq,
        wkv,
        rstd_q,
        rstd_kv,
        dx,
        dw_part,
        n_rows,
        dy_q_stride,
        dy_kv_stride,
        dy_rot_stride,
        x_row_stride,
        d_q,
        d_kv,
        d_rot,
        rows_per_cta,
    )
    if not try_direct_launch(
        _dual_llama_rms_norm_split_bwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
    ):
        launch_triton_kernel(
            _dual_llama_rms_norm_split_bwd_kernel,
            (n_ctas,),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "BLOCK_Q": block_q,
                "BLOCK_KV": block_kv,
                "BLOCK_ROT": block_rot,
                "EVEN_Q": d_q == block_q,
                "EVEN_KV": d_kv == block_kv,
                "EVEN_ROT": d_rot == block_rot,
                "HAS_DQ": has_dq,
                "HAS_DKV": has_dkv,
                "HAS_DROT": has_drot,
                "COMPUTE_DX": compute_dx,
                "COMPUTE_DW_Q": compute_dw_q,
                "COMPUTE_DW_KV": compute_dw_kv,
                "num_warps": num_warps,
            },
        )
    out_dx = dx if compute_dx else None
    out_dw_q: torch.Tensor | None = None
    out_dw_kv: torch.Tensor | None = None
    if compute_any_dw:
        if compute_dw_q and compute_dw_kv and wq.dtype == wkv.dtype:
            dw_sum = reduce_dw_part(dw_part, wq.dtype)
            out_dw_q = dw_sum[:d_q]
            out_dw_kv = dw_sum[d_q:]
        else:
            dw_sum = reduce_dw_part(dw_part, torch.float32)
            if compute_dw_q:
                out_dw_q = dw_sum[:d_q] if wq.dtype == torch.float32 else dw_sum[:d_q].to(wq.dtype)
            if compute_dw_kv:
                out_dw_kv = dw_sum[d_q:] if wkv.dtype == torch.float32 else dw_sum[d_q:].to(wkv.dtype)
    return out_dx, out_dw_q, out_dw_kv


class _DualLlamaRmsNormSplit(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv_a: torch.Tensor,
        w_q: torch.Tensor,
        w_kv: torch.Tensor,
        d_q: int,
        d_kv: int,
        d_rot: int,
        eps_q: float,
        eps_kv: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x2d, wq, wkv, y_q, y_kv, y_rot, rstd_pair = dual_llama_rms_norm_split_fwd(
            qkv_a, w_q, w_kv, d_q, d_kv, d_rot, eps_q, eps_kv, save_rstd=True
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x2d, wq, wkv, rstd_pair)
        ctx.in_shape = qkv_a.shape
        ctx.dims = (d_q, d_kv, d_rot)
        return y_q, y_kv, y_rot

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_kv: torch.Tensor | None, grad_rot: torch.Tensor | None):
        x2d, wq, wkv, rstd_pair = ctx.saved_tensors
        d_q, d_kv, d_rot = ctx.dims
        out_dx, out_dw_q, out_dw_kv = dual_llama_rms_norm_split_bwd(
            x2d,
            ctx.in_shape,
            wq,
            wkv,
            rstd_pair,
            d_q,
            d_kv,
            d_rot,
            grad_q,
            grad_kv,
            grad_rot,
            compute_dx=ctx.needs_input_grad[0],
            compute_dw_q=ctx.needs_input_grad[1],
            compute_dw_kv=ctx.needs_input_grad[2],
        )
        return out_dx, out_dw_q, out_dw_kv, None, None, None, None, None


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
        and hidden_states.get_device() == weight.get_device()
        and type(hidden_states) is torch.Tensor
        and (
            type(weight) is torch.Tensor or (type(weight) is torch.nn.Parameter and type(weight.data) is torch.Tensor)
        )
        and not hasattr(weight, "_local_tensor")
        and hidden_states.dtype in _TRITON_DTYPES
        and weight.dtype in _TRITON_DTYPES
        and 0 < hidden_states.shape[-1] <= _MAX_FUSED_HIDDEN
    )


def uses_fused_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    offset: float = 0.0,
    casting_mode: str = "gemma",
) -> bool:
    """True when Triton beats ``F.rms_norm``: mixed-dtype weights, non-zero offset, or tensors past the mode's
    empirically measured HBM/launch crossover."""
    if weight.dtype != hidden_states.dtype or offset != 0.0:
        return True
    nbytes = hidden_states.numel() * hidden_states.element_size()
    if casting_mode == "llama":
        if not torch.is_grad_enabled() or not (hidden_states.requires_grad or weight.requires_grad):
            return nbytes >= _MIN_SAME_DTYPE_LLAMA_NO_GRAD_BYTES
        return nbytes >= _MIN_SAME_DTYPE_LLAMA_TRITON_BYTES
    return nbytes >= _MIN_SAME_DTYPE_TRITON_BYTES


def supports_triton_llama_rms_norm(x: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """Whether ``(x, weight)`` can run on the single-pass Triton Llama-mode RMSNorm kernel."""
    if not uses_triton_llama_rms_norm() or weight is None:
        return False
    return (
        x.numel() > 0
        and weight.ndim == 1
        and x.shape[-1] == weight.shape[0]
        and supports_fused_rms_norm(x, weight)
        and uses_fused_rms_norm(x, weight, casting_mode="llama")
    )


def supports_residual_add_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    casting_mode: str = "gemma",
    min_bytes: int | None = None,
) -> bool:
    """Whether ``(x, weight)`` should run on the fused residual-add + RMSNorm kernel under ``casting_mode``."""
    if weight is None:
        return False
    if casting_mode == "llama" and not uses_triton_llama_rms_norm():
        return False
    threshold = (
        min_bytes
        if min_bytes is not None
        else (_MIN_SAME_DTYPE_RES_NORM_BYTES if casting_mode == "llama" else _MIN_SAME_DTYPE_GEMMA_RES_NORM_BYTES)
    )
    return (
        x.numel() > 0
        and weight.ndim == 1
        and x.shape[-1] == weight.shape[0]
        and supports_fused_rms_norm(x, weight)
        and (weight.dtype != x.dtype or x.numel() * x.element_size() >= threshold)
    )


def supports_residual_add_llama_rms_norm(x: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """Whether ``(x, weight)`` should run on the fused residual-add + Llama-mode RMSNorm kernel."""
    return supports_residual_add_rms_norm(x, weight, casting_mode="llama")


def fused_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    casting_mode: str,
    offset: float = 0.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Single-pass Triton RMSNorm matching ``native_rms_norm_forward`` under ``casting_mode`` (``'llama'`` or
    ``'gemma'``) and ``offset`` (``0.0`` or ``1.0``), optionally casting output to ``out_dtype``."""
    llama_cast = casting_mode == "llama"
    offset_one = offset == 1.0
    if not torch.is_grad_enabled() or not (hidden_states.requires_grad or weight.requires_grad):
        y, *_ = _rms_norm_fwd(hidden_states, weight, eps, llama_cast, offset_one, out_dtype, save_rstd=False)
        return y
    return _FusedRMSNorm.apply(hidden_states, weight, eps, llama_cast, offset_one, out_dtype)


def llama_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-pass Llama-mode RMSNorm: ``(x_fp32 * rsqrt(mean(x_fp32²) + eps)).to(x.dtype) * weight``."""
    return fused_rms_norm(x, weight, eps, casting_mode="llama")


def llama_rms_norm_with_rstd(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass-1 no-grad helper: Llama-mode RMSNorm returning ``(y, rstd)`` for reduction-free Pass-2 replay."""
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise RuntimeError("llama_rms_norm_with_rstd is a Pass-1 no-grad helper; use llama_rms_norm under grad")
    y, _, _, rstd, _ = _rms_norm_fwd(x, weight, eps, llama_cast=True, offset_one=False, save_rstd=True)
    assert rstd is not None
    return y, rstd


def replay_llama_rms_norm(x: torch.Tensor, weight: torch.Tensor, saved_rstd: torch.Tensor) -> torch.Tensor:
    """Pass-2 reduction-free replay for Llama-mode RMSNorm reusing Pass-1 ``saved_rstd``."""
    return _ReplayFusedRMSNorm.apply(x, weight, saved_rstd, True, False, None)


def fused_rms_norm_with_rstd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    casting_mode: str = "gemma",
    offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass-1 no-grad helper: RMSNorm returning ``(y, rstd)`` for reduction-free Pass-2 replay."""
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise RuntimeError("fused_rms_norm_with_rstd is a Pass-1 no-grad helper; use fused_rms_norm under grad")
    y, _, _, rstd, _ = _rms_norm_fwd(
        x, weight, eps, llama_cast=casting_mode == "llama", offset_one=offset == 1.0, save_rstd=True
    )
    assert rstd is not None
    return y, rstd


def fused_rms_norm_with_residual(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    casting_mode: str = "gemma",
    offset: float = 0.0,
    rstd_slot: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm returning ``(norm_out, residual_passthrough)`` so backward fuses ``dx + grad_res`` in one pass."""
    llama_cast = casting_mode == "llama"
    offset_one = offset == 1.0
    if not torch.is_grad_enabled() or not (x.requires_grad or weight.requires_grad):
        want_rstd = rstd_slot is not None
        y, _, _, rstd, _ = _rms_norm_fwd(
            x, weight, eps, llama_cast=llama_cast, offset_one=offset_one, save_rstd=want_rstd
        )
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd.detach()
        return y, x
    return _FusedRMSNormWithRes.apply(x, weight, eps, llama_cast, offset_one, rstd_slot)


def rms_norm_scale_with_rstd(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    *,
    casting_mode: str = "gemma",
    offset: float = 0.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reduction-free RMSNorm scaling from saved ``(x, weight, rstd)`` without ``tl.sum`` or ``rsqrt``."""
    norm_out, _, _ = _rms_norm_scale_with_rstd_fwd(
        x,
        weight,
        rstd,
        llama_cast=casting_mode == "llama",
        offset_one=offset == 1.0,
        out_dtype=out_dtype,
    )
    return norm_out


def replay_fused_rms_norm_with_residual(
    x: torch.Tensor,
    weight: torch.Tensor,
    saved_rstd: torch.Tensor,
    *,
    casting_mode: str = "gemma",
    offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass-2 reduction-free replay returning ``(norm_out, residual_passthrough)`` with fused ``d_residual`` backward."""
    return _ReplayFusedRMSNormWithRes.apply(x, weight, saved_rstd, casting_mode == "llama", offset == 1.0)


def residual_add_rms_norm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    casting_mode: str = "gemma",
    offset: float = 0.0,
    delta_bias: torch.Tensor | None = None,
    rstd_slot: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``res = residual + delta`` and llama/gemma-mode RMSNorm of ``res`` in one pass; returns ``(res, norm)``.

    When ``delta_bias`` is passed, forward assumes the bias was already folded into ``delta`` (e.g. via cuBLAS linear
    epilogue) and accumulates ``d_delta.sum(0)`` for ``delta_bias`` inside the RMSNorm backward kernel."""
    llama_cast = casting_mode == "llama"
    offset_one = offset == 1.0
    if delta_bias is not None:
        if not torch.is_grad_enabled() or not (
            residual.requires_grad or delta.requires_grad or weight.requires_grad or delta_bias.requires_grad
        ):
            want_rstd = rstd_slot is not None
            res_out, norm_out, _, rstd = _residual_add_rms_norm_fwd(
                residual, delta, weight, eps, llama_cast, offset_one, save_rstd=want_rstd
            )
            if rstd_slot is not None and rstd is not None:
                rstd_slot["rstd"] = rstd.detach()
            return res_out, norm_out
        return _ResidualAddRmsNormWithBiasGrad.apply(
            residual, delta, weight, delta_bias, eps, llama_cast, offset_one, rstd_slot
        )
    if not torch.is_grad_enabled() or not (residual.requires_grad or delta.requires_grad or weight.requires_grad):
        want_rstd = rstd_slot is not None
        res_out, norm_out, _, rstd = _residual_add_rms_norm_fwd(
            residual, delta, weight, eps, llama_cast, offset_one, save_rstd=want_rstd
        )
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd.detach()
        return res_out, norm_out
    return _ResidualAddRmsNorm.apply(residual, delta, weight, eps, llama_cast, offset_one, rstd_slot)


def residual_add_llama_rms_norm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    rstd_slot: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``res = residual + delta`` and Llama-mode RMSNorm of ``res`` in one pass; returns ``(res, norm)``."""
    return residual_add_rms_norm(residual, delta, weight, eps, casting_mode="llama", rstd_slot=rstd_slot)


def residual_add_rms_norm_with_rstd(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    casting_mode: str = "gemma",
    offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pass-1 no-grad helper: fused ``res = residual + delta`` and RMSNorm returning ``(res, norm, rstd)``."""
    if torch.is_grad_enabled() and (residual.requires_grad or delta.requires_grad or weight.requires_grad):
        raise RuntimeError(
            "residual_add_rms_norm_with_rstd is a Pass-1 no-grad helper; use residual_add_rms_norm under grad"
        )
    res_out, norm_out, _, rstd = _residual_add_rms_norm_fwd(
        residual, delta, weight, eps, llama_cast=casting_mode == "llama", offset_one=offset == 1.0, save_rstd=True
    )
    assert rstd is not None
    return res_out, norm_out, rstd


def residual_add_llama_rms_norm_with_rstd(
    residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pass-1 no-grad helper: fused ``res = residual + delta`` and Llama-mode RMSNorm returning ``(res, norm, rstd)``."""
    return residual_add_rms_norm_with_rstd(residual, delta, weight, eps, casting_mode="llama")


def replay_residual_add_rms_norm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    saved_res_out: torch.Tensor,
    saved_rstd: torch.Tensor,
    *,
    casting_mode: str = "gemma",
    offset: float = 0.0,
    delta_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass-2 recompute replay for residual-add RMSNorm using Pass-1 ``(saved_res_out, saved_rstd)``."""
    llama_cast = casting_mode == "llama"
    offset_one = offset == 1.0
    if delta_bias is not None:
        return _ReplayResidualAddRmsNormWithBiasGrad.apply(
            residual, delta, weight, delta_bias, saved_res_out, saved_rstd, llama_cast, offset_one
        )
    return _ReplayResidualAddRmsNorm.apply(residual, delta, weight, saved_res_out, saved_rstd, llama_cast, offset_one)


def replay_residual_add_llama_rms_norm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    saved_res_out: torch.Tensor,
    saved_rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass-2 recompute replay for Llama-mode residual-add RMSNorm using Pass-1 ``(saved_res_out, saved_rstd)``."""
    return replay_residual_add_rms_norm(residual, delta, weight, saved_res_out, saved_rstd, casting_mode="llama")


def replay_residual_add_rms_norm_from_rstd(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    saved_rstd: torch.Tensor,
    *,
    casting_mode: str = "gemma",
    offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass-2 reduction-free replay for chained residual-add RMSNorm reusing only Pass-1 ``saved_rstd``."""
    return _ReplayResidualAddRmsNormFromRstd.apply(
        residual, delta, weight, saved_rstd, casting_mode == "llama", offset == 1.0
    )


def replay_residual_add_rms_norm_full(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    saved_res_out: torch.Tensor,
    saved_norm_out: torch.Tensor,
    saved_rstd: torch.Tensor,
    *,
    casting_mode: str = "gemma",
    offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-kernel Pass-2 replay for residual-add RMSNorm reusing Pass-1 ``(saved_res_out, saved_norm_out, saved_rstd)``."""
    return _ReplayResidualAddRmsNormFull.apply(
        residual, delta, weight, saved_res_out, saved_norm_out, saved_rstd, casting_mode == "llama", offset == 1.0
    )


def replay_residual_add_llama_rms_norm_from_rstd(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    saved_rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass-2 reduction-free replay for chained Llama-mode residual-add RMSNorm reusing only Pass-1 ``saved_rstd``."""
    return _ReplayResidualAddRmsNormFromRstd.apply(residual, delta, weight, saved_rstd, True, False)


def fused_dual_llama_rms_norm_split(
    qkv_a: torch.Tensor,
    w_q: torch.Tensor,
    w_kv: torch.Tensor,
    d_q: int,
    d_kv: int,
    d_rot: int,
    eps_q: float,
    eps_kv: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused split + dual Llama-mode RMSNorm on packed ``[q_a | kv_pass | k_rot]``; returns
    ``(q_normed, kv_normed, k_rot)`` without intermediate strided copies or split backward cat."""
    if not torch.is_grad_enabled() or not (qkv_a.requires_grad or w_q.requires_grad or w_kv.requires_grad):
        lead = qkv_a.shape[:-1]
        x2d, x_row_stride = _as_strided_2d(qkv_a)
        wq = w_q if w_q.is_contiguous() else w_q.contiguous()
        wkv = w_kv if w_kv.is_contiguous() else w_kv.contiguous()
        y_q, y_kv, y_rot, _ = _dual_llama_rms_norm_split_fwd(
            x2d, x_row_stride, lead, wq, wkv, d_q, d_kv, d_rot, eps_q, eps_kv, save_rstd=False
        )
        return y_q, y_kv, y_rot
    return _DualLlamaRmsNormSplit.apply(qkv_a, w_q, w_kv, d_q, d_kv, d_rot, eps_q, eps_kv)


def fused_dual_llama_rms_norm_split_with_rstd(
    qkv_a: torch.Tensor,
    w_q: torch.Tensor,
    w_kv: torch.Tensor,
    d_q: int,
    d_kv: int,
    d_rot: int,
    eps_q: float,
    eps_kv: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pass-1 no-grad helper returning ``(q_normed, kv_normed, k_rot, rstd_pair)`` for Pass-2 replay."""
    if torch.is_grad_enabled() and (qkv_a.requires_grad or w_q.requires_grad or w_kv.requires_grad):
        raise RuntimeError(
            "fused_dual_llama_rms_norm_split_with_rstd is a Pass-1 no-grad helper; use fused_dual_llama_rms_norm_split"
        )
    lead = qkv_a.shape[:-1]
    x2d, x_row_stride = _as_strided_2d(qkv_a)
    wq = w_q if w_q.is_contiguous() else w_q.contiguous()
    wkv = w_kv if w_kv.is_contiguous() else w_kv.contiguous()
    y_q, y_kv, y_rot, rstd_pair = _dual_llama_rms_norm_split_fwd(
        x2d, x_row_stride, lead, wq, wkv, d_q, d_kv, d_rot, eps_q, eps_kv, save_rstd=True
    )
    assert rstd_pair is not None
    return y_q, y_kv, y_rot, rstd_pair


def replay_dual_llama_rms_norm_split(
    qkv_a: torch.Tensor,
    w_q: torch.Tensor,
    w_kv: torch.Tensor,
    saved_rstd_pair: torch.Tensor,
    d_q: int,
    d_kv: int,
    d_rot: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pass-2 reduction-free replay for ``fused_dual_llama_rms_norm_split`` reusing Pass-1 ``rstd_pair``."""
    return _ReplayDualLlamaRmsNormSplit.apply(qkv_a, w_q, w_kv, saved_rstd_pair, d_q, d_kv, d_rot)


def replay_dual_llama_rms_norm_split_full(
    qkv_a: torch.Tensor,
    w_q: torch.Tensor,
    w_kv: torch.Tensor,
    saved_y_q: torch.Tensor,
    saved_y_kv: torch.Tensor,
    saved_y_rot: torch.Tensor,
    saved_rstd_pair: torch.Tensor,
    d_q: int,
    d_kv: int,
    d_rot: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-kernel Pass-2 replay for ``fused_dual_llama_rms_norm_split`` reusing Pass-1 outputs and ``rstd_pair``."""
    return _ReplayDualLlamaRmsNormSplitFull.apply(
        qkv_a, w_q, w_kv, saved_y_q, saved_y_kv, saved_y_rot, saved_rstd_pair, d_q, d_kv, d_rot
    )


def warm_dual_llama_rms_norm_split_kernels(
    device: torch.device,
    act_dtype: torch.dtype,
    w_q_dtype: torch.dtype,
    w_kv_dtype: torch.dtype,
    d_q: int,
    d_kv: int,
    d_rot: int,
) -> None:
    """Compile no-grad forward, grad forward, and backward kernels for ``fused_dual_llama_rms_norm_split``."""
    if (
        not uses_triton_llama_rms_norm()
        or device.type != "cuda"
        or act_dtype not in _TRITON_DTYPES
        or w_q_dtype not in _TRITON_DTYPES
        or w_kv_dtype not in _TRITON_DTYPES
        or d_q <= 0
        or d_kv <= 0
        or d_rot <= 0
        or (d_q + d_kv + d_rot) > _MAX_FUSED_HIDDEN
    ):
        return
    x_ng = torch.zeros(32, d_q + d_kv + d_rot, device=device, dtype=act_dtype)
    wq = torch.ones(d_q, device=device, dtype=w_q_dtype)
    wkv = torch.ones(d_kv, device=device, dtype=w_kv_dtype)
    with torch.no_grad():
        fused_dual_llama_rms_norm_split(x_ng, wq, wkv, d_q, d_kv, d_rot, 1e-6, 1e-6)
        _, _, _, rstd_s = fused_dual_llama_rms_norm_split_with_rstd(x_ng, wq, wkv, d_q, d_kv, d_rot, 1e-6, 1e-6)
    with torch.enable_grad():
        x = x_ng.detach().clone().requires_grad_(True)
        wq_g = wq.detach().clone().requires_grad_(True)
        wkv_g = wkv.detach().clone().requires_grad_(True)
        yq, ykv, yrot = fused_dual_llama_rms_norm_split(x, wq_g, wkv_g, d_q, d_kv, d_rot, 1e-6, 1e-6)
        torch.autograd.grad(yq.sum() + ykv.sum() + yrot.sum(), (x, wq_g, wkv_g))
        yqr, ykvr, yrotr = replay_dual_llama_rms_norm_split(x, wq_g, wkv_g, rstd_s, d_q, d_kv, d_rot)
        torch.autograd.grad(yqr.sum() + ykvr.sum() + yrotr.sum(), (x, wq_g, wkv_g))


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
        or device.type != "cuda"
        or act_dtype not in _TRITON_DTYPES
        or weight_dtype not in _TRITON_DTYPES
        or not (0 < hidden_size <= _MAX_FUSED_HIDDEN)
    ):
        return
    x = torch.zeros(32, hidden_size, device=device, dtype=act_dtype, requires_grad=True)
    w = torch.ones(hidden_size, device=device, dtype=weight_dtype, requires_grad=True)
    with torch.no_grad():
        llama_rms_norm(x, w, 1e-6)
        _, rstd_plain = llama_rms_norm_with_rstd(x, w, 1e-6)
    with torch.enable_grad():
        y = llama_rms_norm(x, w, 1e-6)
        torch.autograd.grad(y.sum(), (x, w))
        yr = replay_llama_rms_norm(x, w, rstd_plain)
        torch.autograd.grad(yr.sum(), (x, w))
    if fused_residual:
        r = torch.zeros(32, hidden_size, device=device, dtype=act_dtype, requires_grad=True)
        d = torch.zeros(32, hidden_size, device=device, dtype=act_dtype, requires_grad=True)
        with torch.no_grad():
            residual_add_llama_rms_norm(r, d, w, 1e-6)
            res_s, _, rstd_s = residual_add_llama_rms_norm_with_rstd(r, d, w, 1e-6)
        with torch.enable_grad():
            res_out, norm_out = residual_add_llama_rms_norm(r, d, w, 1e-6)
            torch.autograd.grad(res_out.sum() + norm_out.sum(), (r, d, w))
            res_r, norm_r = replay_residual_add_llama_rms_norm(r, d, w, res_s, rstd_s)
            torch.autograd.grad(res_r.sum() + norm_r.sum(), (r, d, w))
            res_rf, norm_rf = replay_residual_add_llama_rms_norm_from_rstd(r, d, w, rstd_s)
            torch.autograd.grad(res_rf.sum() + norm_rf.sum(), (r, d, w))
            if act_dtype == weight_dtype:
                w_p = torch.ones(32, hidden_size, device=device, dtype=act_dtype, requires_grad=True)
                res_s1, out_s1 = fused_rms_norm_stacked_linear(r, w, 1e-6, (w_p,), casting_mode="llama")
                torch.autograd.grad(res_s1.sum() + out_s1.sum(), (r, w, w_p))
                res_s2, out_s2 = fused_residual_add_rms_norm_stacked_linear(
                    r, d, w, 1e-6, (w_p,), casting_mode="llama"
                )
                torch.autograd.grad(res_s2.sum() + out_s2.sum(), (r, d, w, w_p))


def _can_alias_cat_dim0(tensors: tuple[torch.Tensor, ...]) -> bool:
    if len(tensors) < 2:
        return False
    t0 = tensors[0]
    if type(t0.data) is not torch.Tensor or t0.ndim != 2 or t0.numel() <= 0 or not t0.is_contiguous():
        return False
    storage = t0.untyped_storage()
    base_ptr = storage.data_ptr()
    dtype = t0.dtype
    device = t0.device
    cols = t0.shape[1]
    expected_off = t0.storage_offset() + t0.numel()
    for t in tensors[1:]:
        if (
            type(t.data) is not torch.Tensor
            or t.ndim != 2
            or t.numel() <= 0
            or not t.is_contiguous()
            or t.dtype != dtype
            or t.device != device
            or t.shape[1] != cols
            or t.untyped_storage().data_ptr() != base_ptr
            or t.storage_offset() != expected_off
        ):
            return False
        expected_off += t.numel()
    return storage.nbytes() >= expected_off * t0.element_size()


def _try_alias_cat_dim0_no_grad(tensors: tuple[torch.Tensor, ...]) -> torch.Tensor | None:
    if not _can_alias_cat_dim0(tensors):
        return None
    t0 = tensors[0]
    total_rows = sum(t.shape[0] for t in tensors)
    with torch.no_grad():
        return t0.as_strided((total_rows, t0.shape[1]), (t0.shape[1], 1), t0.storage_offset())


def _stacked_linear_fwd(norm_out: torch.Tensor, weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
    if len(weights) == 1:
        return F.linear(norm_out, weights[0])
    w_alias = _try_alias_cat_dim0_no_grad(weights)
    if w_alias is not None:
        return F.linear(norm_out, w_alias)
    total_w_bytes = sum(w.nbytes for w in weights)
    if norm_out.nbytes > 2 * total_w_bytes:
        return F.linear(norm_out, torch.cat(weights, dim=0))
    x2d = norm_out.reshape(-1, norm_out.shape[-1])
    total_out = sum(w.shape[0] for w in weights)
    out = norm_out.new_empty((*norm_out.shape[:-1], total_out))
    out2d = out.reshape(-1, total_out)
    off = 0
    for w in weights:
        d = w.shape[0]
        torch.mm(x2d, w.t(), out=out2d[:, off : off + d])
        off += d
    return out


def _stacked_linear_dx(go_2d: torch.Tensor, weights: tuple[torch.Tensor, ...], x_nbytes: int) -> torch.Tensor:
    if len(weights) == 1:
        return torch.mm(go_2d, weights[0])
    w_alias = _try_alias_cat_dim0_no_grad(weights)
    if w_alias is not None:
        return torch.mm(go_2d, w_alias)
    total_w_bytes = sum(w.nbytes for w in weights)
    if x_nbytes > 2 * total_w_bytes:
        return torch.mm(go_2d, torch.cat(weights, dim=0))
    dims = tuple(w.shape[0] for w in weights)
    splits = go_2d.split(dims, dim=-1)
    dx = torch.mm(splits[0], weights[0])
    for g_part, w in zip(splits[1:], weights[1:], strict=True):
        dx.addmm_(g_part, w)
    return dx


def _stacked_linear_dw(
    go_2d: torch.Tensor,
    y_2d: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    need_ws: tuple[bool, ...],
) -> tuple[torch.Tensor | None, ...]:
    if len(weights) == 1:
        return (torch.mm(go_2d.t(), y_2d) if need_ws[0] else None,)
    dims = tuple(w.shape[0] for w in weights)
    if all(need_ws):
        return tuple(torch.mm(go_2d.t(), y_2d).split(dims, dim=0))
    splits = go_2d.split(dims, dim=-1)
    return tuple(torch.mm(g_part.t(), y_2d) if req else None for g_part, req in zip(splits, need_ws, strict=True))


def _rms_norm_bwd_with_res_and_y(
    x2d: torch.Tensor,
    w: torch.Tensor,
    rstd: torch.Tensor,
    dy2d: torch.Tensor | None,
    grad_res: torch.Tensor | None,
    in_shape: tuple[int, ...],
    *,
    llama_cast: bool,
    offset_one: bool,
    compute_dx: bool,
    compute_dw: bool,
    emit_y: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Run RMSNorm backward (fusing ``grad_res``) and optionally emit recomputed ``norm_out`` in-place into ``dy2d``."""
    n_rows, hidden = x2d.shape
    y_dtype = x2d.dtype if (not llama_cast or x2d.dtype == w.dtype) else torch.promote_types(x2d.dtype, w.dtype)
    if n_rows == 0 or hidden == 0:
        dx = torch.zeros(in_shape, device=x2d.device, dtype=x2d.dtype) if compute_dx else None
        dw = torch.zeros_like(w) if compute_dw else None
        y_2d = x2d.new_empty((n_rows, hidden), dtype=y_dtype) if emit_y else None
        return dx, dw, y_2d
    if not compute_dx and not compute_dw:
        y_2d = (
            _rms_norm_scale_with_rstd_fwd(x2d, w, rstd, llama_cast, offset_one, out_dtype=y_dtype)[0]
            if emit_y
            else None
        )
        return None, None, y_2d
    assert dy2d is not None
    block_m, block_h, base_warps = _launch_shape(hidden)
    if block_m != 1:
        y_2d = (
            _rms_norm_scale_with_rstd_fwd(x2d, w, rstd, llama_cast, offset_one, out_dtype=y_dtype)[0]
            if emit_y
            else None
        )
        dy2d_s, dy_row_stride = _as_strided_2d(dy2d)
        x2d_s, x_row_stride = _as_strided_2d(x2d)
        rows_per_cta, n_ctas = _bwd_grid(x2d_s.device, n_rows, block_m, base_warps, compute_dw)
        dx = torch.empty(in_shape, device=x2d_s.device, dtype=x2d_s.dtype) if compute_dx else x2d_s
        dw_part = torch.empty((n_ctas, hidden), device=x2d_s.device, dtype=torch.float32) if compute_dw else x2d_s
        dev_idx = (x2d_s.device.index or 0) if x2d_s.device.type == "cuda" else -1
        align_or = (
            (
                dy2d_s.data_ptr()
                | x2d_s.data_ptr()
                | w.data_ptr()
                | rstd.data_ptr()
                | dx.data_ptr()
                | dw_part.data_ptr()
            )
            & 15
        ) | ((n_rows | dy_row_stride | x_row_stride | hidden | rows_per_cta) >> 31)
        cache_key = (
            _rms_norm_bwd_2d_kernel,
            dev_idx,
            dy2d_s.dtype,
            x2d_s.dtype,
            w.dtype,
            dx.dtype,
            dw_part.dtype,
            dy_row_stride,
            x_row_stride,
            hidden,
            llama_cast,
            offset_one,
            compute_dx,
            compute_dw,
        )
        runtime_args = (dy2d_s, x2d_s, w, rstd, dx, dw_part, n_rows, dy_row_stride, x_row_stride, hidden, rows_per_cta)
        if not try_direct_launch(_rms_norm_bwd_2d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args):
            launch_triton_kernel(
                _rms_norm_bwd_2d_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "BLOCK_M": block_m,
                    "BLOCK_H": block_h,
                    "EVEN_H": hidden == block_h,
                    "LLAMA_CAST": llama_cast,
                    "OFFSET_ONE": offset_one,
                    "COMPUTE_DX": compute_dx,
                    "COMPUTE_DW": compute_dw,
                    "num_warps": base_warps,
                },
            )
        out_dx = dx if compute_dx else None
        if out_dx is not None and grad_res is not None:
            out_dx = out_dx + (grad_res if grad_res.dtype == out_dx.dtype else grad_res.to(out_dx.dtype))
        out_dw = reduce_dw_part(dw_part, w.dtype) if compute_dw else None
        return out_dx, out_dw, y_2d
    dy2d_s, dy_row_stride = _as_strided_2d(dy2d)
    x2d_s, x_row_stride = _as_strided_2d(x2d)
    has_d_res = grad_res is not None and compute_dx
    if has_d_res:
        assert grad_res is not None
        dres2d_s, dres_row_stride = _as_strided_2d(grad_res)
    else:
        dres2d_s, dres_row_stride = x2d_s, x_row_stride
    can_emit_inplace = emit_y and dy2d_s.is_contiguous() and dy_row_stride == hidden and dy2d_s.dtype == y_dtype
    use_split = _uses_split_tile(hidden)
    bwd_warps = 8 if use_split else (16 if block_h >= 4096 else base_warps)
    max_ctas = 4 if (use_split and n_rows >= 16384) else 2
    rows_per_cta, n_ctas = _bwd_grid(x2d_s.device, n_rows, 1, bwd_warps, compute_dw, max_ctas_per_sm=max_ctas)
    dx = torch.empty(in_shape, device=x2d_s.device, dtype=x2d_s.dtype) if compute_dx else x2d_s
    dw_part = torch.empty((n_ctas, hidden), device=x2d_s.device, dtype=torch.float32) if compute_dw else x2d_s
    dev_idx = (x2d_s.device.index or 0) if x2d_s.device.type == "cuda" else -1
    align_or = (
        (
            dy2d_s.data_ptr()
            | dres2d_s.data_ptr()
            | x2d_s.data_ptr()
            | w.data_ptr()
            | rstd.data_ptr()
            | dx.data_ptr()
            | dw_part.data_ptr()
        )
        & 15
    ) | ((n_rows | dy_row_stride | dres_row_stride | x_row_stride | hidden | rows_per_cta) >> 31)
    runtime_args = (
        dy2d_s,
        dres2d_s,
        x2d_s,
        w,
        rstd,
        dx,
        dw_part,
        x2d_s,
        n_rows,
        dy_row_stride,
        dres_row_stride,
        x_row_stride,
        hidden,
        rows_per_cta,
    )
    if use_split:
        cache_key = (
            _rms_norm_bwd_split_1d_kernel,
            dev_idx,
            dy2d_s.dtype,
            dres2d_s.dtype,
            x2d_s.dtype,
            w.dtype,
            dx.dtype,
            dw_part.dtype,
            x2d_s.dtype,
            dy_row_stride,
            dres_row_stride,
            x_row_stride,
            hidden,
            llama_cast,
            offset_one,
            has_d_res,
            compute_dx,
            compute_dw,
            False,
            False,
            can_emit_inplace,
            bwd_warps,
        )
        if not try_direct_launch(
            _rms_norm_bwd_split_1d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
        ):
            launch_triton_kernel(
                _rms_norm_bwd_split_1d_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "BLOCK_0": _SPLIT_TILE_BLOCK_0,
                    "BLOCK_1": _SPLIT_TILE_BLOCK_1,
                    "EVEN_1": (hidden - _SPLIT_TILE_BLOCK_0) == _SPLIT_TILE_BLOCK_1,
                    "LLAMA_CAST": llama_cast,
                    "OFFSET_ONE": offset_one,
                    "HAS_D_RES": has_d_res,
                    "COMPUTE_DX": compute_dx,
                    "COMPUTE_DW": compute_dw,
                    "COMPUTE_DB": False,
                    "FUSED_DW_DB": False,
                    "EMIT_Y_INPLACE": can_emit_inplace,
                    "num_warps": bwd_warps,
                },
            )
    else:
        cache_key = (
            _rms_norm_bwd_1d_kernel,
            dev_idx,
            dy2d_s.dtype,
            dres2d_s.dtype,
            x2d_s.dtype,
            w.dtype,
            dx.dtype,
            dw_part.dtype,
            x2d_s.dtype,
            dy_row_stride,
            dres_row_stride,
            x_row_stride,
            hidden,
            llama_cast,
            offset_one,
            has_d_res,
            compute_dx,
            compute_dw,
            False,
            False,
            can_emit_inplace,
            bwd_warps,
        )
        if not try_direct_launch(_rms_norm_bwd_1d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args):
            launch_triton_kernel(
                _rms_norm_bwd_1d_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "BLOCK_H": block_h,
                    "EVEN_H": hidden == block_h,
                    "LLAMA_CAST": llama_cast,
                    "OFFSET_ONE": offset_one,
                    "HAS_D_RES": has_d_res,
                    "COMPUTE_DX": compute_dx,
                    "COMPUTE_DW": compute_dw,
                    "COMPUTE_DB": False,
                    "FUSED_DW_DB": False,
                    "EMIT_Y_INPLACE": can_emit_inplace,
                    "num_warps": bwd_warps,
                },
            )
    out_dx = dx if compute_dx else None
    out_dw = reduce_dw_part(dw_part, w.dtype) if compute_dw else None
    if not emit_y:
        y_2d = None
    elif can_emit_inplace:
        y_2d = dy2d_s
    else:
        y_2d = _rms_norm_scale_with_rstd_fwd(x2d_s, w, rstd, llama_cast, offset_one, out_dtype=y_dtype)[0]
    return out_dx, out_dw, y_2d


class _FusedRmsNormStackedLinear(torch.autograd.Function):
    """Fused RMSNorm + stacked bias-free linear dropping ``norm_out`` from saved activations."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
        llama_cast: bool,
        offset_one: bool,
        *weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        norm_out, x2d, w_n, rstd, _ = _rms_norm_fwd(
            x, norm_w, eps, llama_cast=llama_cast, offset_one=offset_one, save_rstd=True
        )
        out = _stacked_linear_fwd(norm_out, weights)
        del norm_out
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x2d, w_n, rstd, *weights)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        ctx.in_shape = x.shape
        ctx.x_nbytes = x.nbytes
        res = x.view_as(x)
        if not ctx.needs_input_grad[0]:
            ctx.mark_non_differentiable(res)
        return res, out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res: torch.Tensor | None, grad_out: torch.Tensor | None):
        x2d, w_n, rstd, *weights_list = ctx.saved_tensors
        weights = tuple(weights_list)
        need_x = ctx.needs_input_grad[0]
        need_nw = ctx.needs_input_grad[1]
        need_ws = tuple(ctx.needs_input_grad[5:])
        if grad_out is None:
            dx = None
            if grad_res is not None and need_x:
                dx = grad_res if grad_res.dtype == x2d.dtype else grad_res.to(x2d.dtype)
            return dx, None, None, None, None, *((None,) * len(weights))
        go_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if go_2d.dtype != weights[0].dtype:
            go_2d = go_2d.to(weights[0].dtype)
        elif 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        need_any_w = any(need_ws)
        d_norm_out = _stacked_linear_dx(go_2d, weights, ctx.x_nbytes) if (need_x or need_nw) else None
        dx, dw_norm, y_2d = _rms_norm_bwd_with_res_and_y(
            x2d,
            w_n,
            rstd,
            d_norm_out,
            grad_res,
            ctx.in_shape,
            llama_cast=ctx.llama_cast,
            offset_one=ctx.offset_one,
            compute_dx=need_x,
            compute_dw=need_nw,
            emit_y=need_any_w,
        )
        if need_any_w:
            assert y_2d is not None
            y_mm = y_2d if y_2d.dtype == go_2d.dtype else y_2d.to(go_2d.dtype)
            d_weights = _stacked_linear_dw(go_2d, y_mm, weights, need_ws)
            del y_2d, y_mm
        else:
            d_weights = (None,) * len(weights)
        return dx, dw_norm, None, None, None, *d_weights


class _FusedResidualAddRmsNormStackedLinear(torch.autograd.Function):
    """Fused residual-add + RMSNorm + stacked bias-free linear dropping ``norm_out`` from saved activations."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        delta: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
        llama_cast: bool,
        offset_one: bool,
        *weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res_out, norm_out, w_n, rstd = _residual_add_rms_norm_fwd(
            residual, delta, norm_w, eps, llama_cast, offset_one, save_rstd=True
        )
        out = _stacked_linear_fwd(norm_out, weights)
        del norm_out
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(res_out, w_n, rstd, *weights)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        ctx.res_dtype = residual.dtype
        ctx.delta_dtype = delta.dtype
        ctx.in_shape = res_out.shape
        ctx.x_nbytes = res_out.nbytes
        if not (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            ctx.mark_non_differentiable(res_out)
        return res_out, out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res: torch.Tensor | None, grad_out: torch.Tensor | None):
        res_out, w_n, rstd, *weights_list = ctx.saved_tensors
        weights = tuple(weights_list)
        need_res = ctx.needs_input_grad[0]
        need_delta = ctx.needs_input_grad[1]
        need_x = need_res or need_delta
        need_nw = ctx.needs_input_grad[2]
        need_ws = tuple(ctx.needs_input_grad[6:])
        if grad_out is None:
            d_res = (
                (grad_res if grad_res.dtype == ctx.res_dtype else grad_res.to(ctx.res_dtype))
                if (grad_res is not None and need_res)
                else None
            )
            d_delta = (
                (grad_res if grad_res.dtype == ctx.delta_dtype else grad_res.to(ctx.delta_dtype))
                if (grad_res is not None and need_delta)
                else None
            )
            return d_res, d_delta, None, None, None, None, *((None,) * len(weights))
        go_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if go_2d.dtype != weights[0].dtype:
            go_2d = go_2d.to(weights[0].dtype)
        elif 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        need_any_w = any(need_ws)
        d_norm_out = _stacked_linear_dx(go_2d, weights, ctx.x_nbytes) if (need_x or need_nw) else None
        res_2d = res_out.reshape(-1, res_out.shape[-1])
        dx, dw_norm, y_2d = _rms_norm_bwd_with_res_and_y(
            res_2d,
            w_n,
            rstd,
            d_norm_out,
            grad_res,
            ctx.in_shape,
            llama_cast=ctx.llama_cast,
            offset_one=ctx.offset_one,
            compute_dx=need_x,
            compute_dw=need_nw,
            emit_y=need_any_w,
        )
        if need_any_w:
            assert y_2d is not None
            y_mm = y_2d if y_2d.dtype == go_2d.dtype else y_2d.to(go_2d.dtype)
            d_weights = _stacked_linear_dw(go_2d, y_mm, weights, need_ws)
            del y_2d, y_mm
        else:
            d_weights = (None,) * len(weights)
        d_res = (dx if dx.dtype == ctx.res_dtype else dx.to(ctx.res_dtype)) if (dx is not None and need_res) else None
        d_delta = (
            (dx if dx.dtype == ctx.delta_dtype else dx.to(ctx.delta_dtype))
            if (dx is not None and need_delta)
            else None
        )
        return d_res, d_delta, dw_norm, None, None, None, *d_weights


class _FusedRmsNormQAndStackedKVLinear(torch.autograd.Function):
    """Fused RMSNorm + separate Q linear and stacked KV linear dropping ``norm_out`` from saved activations."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
        llama_cast: bool,
        offset_one: bool,
        w_q: torch.Tensor,
        w_kv0: torch.Tensor,
        w_kv1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        norm_out, x2d, w_n, rstd, _ = _rms_norm_fwd(
            x, norm_w, eps, llama_cast=llama_cast, offset_one=offset_one, save_rstd=True
        )
        q_out = F.linear(norm_out, w_q)
        kv_out = _stacked_linear_fwd(norm_out, (w_kv0, w_kv1))
        del norm_out
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x2d, w_n, rstd, w_q, w_kv0, w_kv1)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        ctx.in_shape = x.shape
        ctx.x_nbytes = x.nbytes
        res = x.view_as(x)
        if not ctx.needs_input_grad[0]:
            ctx.mark_non_differentiable(res)
        return res, q_out, kv_out

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        grad_res: torch.Tensor | None,
        grad_q: torch.Tensor | None,
        grad_kv: torch.Tensor | None,
    ):
        x2d, w_n, rstd, w_q, w_kv0, w_kv1 = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_nw = ctx.needs_input_grad[1]
        need_q, need_kv0, need_kv1 = ctx.needs_input_grad[5], ctx.needs_input_grad[6], ctx.needs_input_grad[7]
        if grad_q is None and grad_kv is None:
            dx = None
            if grad_res is not None and need_x:
                dx = grad_res if grad_res.dtype == x2d.dtype else grad_res.to(x2d.dtype)
            return dx, None, None, None, None, None, None, None
        gq_2d = grad_q.reshape(-1, grad_q.shape[-1]) if grad_q is not None else None
        if gq_2d is not None:
            if gq_2d.dtype != w_q.dtype:
                gq_2d = gq_2d.to(w_q.dtype)
            elif 0 in gq_2d.stride():
                gq_2d = gq_2d.contiguous()
        gkv_2d = grad_kv.reshape(-1, grad_kv.shape[-1]) if grad_kv is not None else None
        if gkv_2d is not None:
            if gkv_2d.dtype != w_kv0.dtype:
                gkv_2d = gkv_2d.to(w_kv0.dtype)
            elif 0 in gkv_2d.stride():
                gkv_2d = gkv_2d.contiguous()
        d_norm_out = None
        if need_x or need_nw:
            if gkv_2d is not None:
                d_norm_out = _stacked_linear_dx(gkv_2d, (w_kv0, w_kv1), ctx.x_nbytes)
                if gq_2d is not None:
                    d_norm_out.addmm_(gq_2d, w_q)
            elif gq_2d is not None:
                d_norm_out = torch.mm(gq_2d, w_q)
        need_any_w = (need_q and gq_2d is not None) or ((need_kv0 or need_kv1) and gkv_2d is not None)
        dx, dw_norm, y_2d = _rms_norm_bwd_with_res_and_y(
            x2d,
            w_n,
            rstd,
            d_norm_out,
            grad_res,
            ctx.in_shape,
            llama_cast=ctx.llama_cast,
            offset_one=ctx.offset_one,
            compute_dx=need_x,
            compute_dw=need_nw,
            emit_y=need_any_w,
        )
        dw_q = dw_kv0 = dw_kv1 = None
        if need_any_w:
            assert y_2d is not None
            if need_q and gq_2d is not None:
                y_q = y_2d if y_2d.dtype == gq_2d.dtype else y_2d.to(gq_2d.dtype)
                dw_q = torch.mm(gq_2d.t(), y_q)
            if (need_kv0 or need_kv1) and gkv_2d is not None:
                y_kv = y_2d if y_2d.dtype == gkv_2d.dtype else y_2d.to(gkv_2d.dtype)
                dw_kv0, dw_kv1 = _stacked_linear_dw(gkv_2d, y_kv, (w_kv0, w_kv1), (need_kv0, need_kv1))
            del y_2d
        return dx, dw_norm, None, None, None, dw_q, dw_kv0, dw_kv1


class _FusedRmsNormMultiProjLinear(torch.autograd.Function):
    """Fused RMSNorm + N separate bias-free projections dropping ``norm_out`` from saved activations."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
        llama_cast: bool,
        offset_one: bool,
        *weights: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        norm_out, x2d, w_n, rstd, _ = _rms_norm_fwd(
            x, norm_w, eps, llama_cast=llama_cast, offset_one=offset_one, save_rstd=True
        )
        outs = tuple(F.linear(norm_out, w) for w in weights)
        del norm_out
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x2d, w_n, rstd, *weights)
        ctx.llama_cast = llama_cast
        ctx.offset_one = offset_one
        ctx.in_shape = x.shape
        res = x.view_as(x)
        if not ctx.needs_input_grad[0]:
            ctx.mark_non_differentiable(res)
        return (res, *outs)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res: torch.Tensor | None, *grads: torch.Tensor | None):
        x2d, w_n, rstd, *weights_list = ctx.saved_tensors
        weights = tuple(weights_list)
        need_x = ctx.needs_input_grad[0]
        need_nw = ctx.needs_input_grad[1]
        need_ws = tuple(ctx.needs_input_grad[5:])
        if all(g is None for g in grads):
            dx = None
            if grad_res is not None and need_x:
                dx = grad_res if grad_res.dtype == x2d.dtype else grad_res.to(x2d.dtype)
            return dx, None, None, None, None, *((None,) * len(weights))
        grads_2d_list: list[torch.Tensor | None] = []
        for g, w in zip(grads, weights, strict=True):
            if g is None:
                grads_2d_list.append(None)
                continue
            g2 = g.reshape(-1, g.shape[-1])
            if g2.dtype != w.dtype:
                g2 = g2.to(w.dtype)
            elif 0 in g2.stride():
                g2 = g2.contiguous()
            grads_2d_list.append(g2)
        grads_2d = tuple(grads_2d_list)
        d_norm_out = None
        if need_x or need_nw:
            for g2d, w in zip(grads_2d, weights, strict=True):
                if g2d is None:
                    continue
                if d_norm_out is None:
                    d_norm_out = torch.mm(g2d, w)
                else:
                    d_norm_out.addmm_(g2d, w)
        need_any_w = any(req and g2d is not None for req, g2d in zip(need_ws, grads_2d, strict=True))
        dx, dw_norm, y_2d = _rms_norm_bwd_with_res_and_y(
            x2d,
            w_n,
            rstd,
            d_norm_out,
            grad_res,
            ctx.in_shape,
            llama_cast=ctx.llama_cast,
            offset_one=ctx.offset_one,
            compute_dx=need_x,
            compute_dw=need_nw,
            emit_y=need_any_w,
        )
        if need_any_w:
            assert y_2d is not None
            d_weights = tuple(
                torch.mm(g2d.t(), y_2d if y_2d.dtype == g2d.dtype else y_2d.to(g2d.dtype))
                if (req and g2d is not None)
                else None
                for req, g2d in zip(need_ws, grads_2d, strict=True)
            )
            del y_2d
        else:
            d_weights = (None,) * len(weights)
        return dx, dw_norm, None, None, None, *d_weights


def fused_rms_norm_stacked_linear(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    weights: tuple[torch.Tensor, ...],
    *,
    casting_mode: str = "gemma",
    offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + stacked bias-free linear returning ``(residual_passthrough, packed_out)`` without saving ``norm_out``."""
    llama_cast = casting_mode == "llama"
    offset_one = offset == 1.0
    if not torch.is_grad_enabled() or not (
        x.requires_grad or norm_w.requires_grad or any(w.requires_grad for w in weights)
    ):
        norm_out, *_ = _rms_norm_fwd(x, norm_w, eps, llama_cast=llama_cast, offset_one=offset_one, save_rstd=False)
        return x, _stacked_linear_fwd(norm_out, weights)
    return _FusedRmsNormStackedLinear.apply(x, norm_w, eps, llama_cast, offset_one, *weights)


def fused_residual_add_rms_norm_stacked_linear(
    residual: torch.Tensor,
    delta: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    weights: tuple[torch.Tensor, ...],
    *,
    casting_mode: str = "llama",
    offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual-add + RMSNorm + stacked bias-free linear returning ``(res_out, packed_out)`` without saving ``norm_out``."""
    llama_cast = casting_mode == "llama"
    offset_one = offset == 1.0
    if not torch.is_grad_enabled() or not (
        residual.requires_grad or delta.requires_grad or norm_w.requires_grad or any(w.requires_grad for w in weights)
    ):
        res_out, norm_out, *_ = _residual_add_rms_norm_fwd(
            residual, delta, norm_w, eps, llama_cast, offset_one, save_rstd=False
        )
        return res_out, _stacked_linear_fwd(norm_out, weights)
    return _FusedResidualAddRmsNormStackedLinear.apply(residual, delta, norm_w, eps, llama_cast, offset_one, *weights)


def fused_rms_norm_q_and_stacked_kv_linear(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    w_q: torch.Tensor,
    w_kv0: torch.Tensor,
    w_kv1: torch.Tensor,
    *,
    casting_mode: str = "gemma",
    offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + separate Q and stacked KV linears returning ``(res, q_out, kv_packed)`` without saving ``norm_out``."""
    llama_cast = casting_mode == "llama"
    offset_one = offset == 1.0
    if not torch.is_grad_enabled() or not (
        x.requires_grad or norm_w.requires_grad or w_q.requires_grad or w_kv0.requires_grad or w_kv1.requires_grad
    ):
        norm_out, *_ = _rms_norm_fwd(x, norm_w, eps, llama_cast=llama_cast, offset_one=offset_one, save_rstd=False)
        return x, F.linear(norm_out, w_q), _stacked_linear_fwd(norm_out, (w_kv0, w_kv1))
    return _FusedRmsNormQAndStackedKVLinear.apply(x, norm_w, eps, llama_cast, offset_one, w_q, w_kv0, w_kv1)


def fused_rms_norm_multi_proj_linear(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    weights: tuple[torch.Tensor, ...],
    *,
    casting_mode: str = "gemma",
    offset: float = 0.0,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Fused RMSNorm + N separate bias-free linears returning ``(res, (out_0, ...))`` without saving ``norm_out``."""
    llama_cast = casting_mode == "llama"
    offset_one = offset == 1.0
    if not torch.is_grad_enabled() or not (
        x.requires_grad or norm_w.requires_grad or any(w.requires_grad for w in weights)
    ):
        norm_out, *_ = _rms_norm_fwd(x, norm_w, eps, llama_cast=llama_cast, offset_one=offset_one, save_rstd=False)
        return x, tuple(F.linear(norm_out, w) for w in weights)
    res, *outs = _FusedRmsNormMultiProjLinear.apply(x, norm_w, eps, llama_cast, offset_one, *weights)
    return res, tuple(outs)
