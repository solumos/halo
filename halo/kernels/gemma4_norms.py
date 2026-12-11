"""Fused Gemma 4 decoder-layer kernels: hybrid 0-ULP triple-RMSNorm, direct C-launched bit-exact GeGLU, post-topk router
renorm+scale, shared-ATen-rstd ``k_eq_v`` norm, and vectorized 0-ULP ``(residual + hidden) * layer_scalar``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh as _libdevice_tanh

from halo.env import uses_gemma4_fused_layer
from halo.hardware import device_sm_count
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_MAX_NORM_BLOCK_H = 8192
_NORM_WARPS = 8
_SPLIT_BLOCK_0 = 2048
_SPLIT_BLOCK_1 = 1024
_SPLIT_MAX_HIDDEN = _SPLIT_BLOCK_0 + _SPLIT_BLOCK_1
_FWD_MULTI_ROW_MIN_ROWS = 2048
_FWD_ROWS_PER_CTA = 4
# Split-tile 2048+1024 triple_rmsnorm avoids 31% dead lanes on H=2816 and beats 3 separate ATen norms from >=1k rows.
_TRIPLE_NORM_MIN_ROWS = 1024
TRIPLE_NORM_REPLAY_MIN_ROWS = 1024


def _uses_split_tile(hidden: int) -> bool:
    """True for ``2048 < hidden <= 3072`` (e.g. Gemma 4 ``H=2816``) where ``2048 + 1024`` avoids 31% dead lanes."""
    return _SPLIT_BLOCK_0 < hidden <= _SPLIT_MAX_HIDDEN


# Fused 5-op post-FFN tail with 8w 0-spill split-tile beats ATen from >=1k tokens (128 CTAs = 1 full wave on H200).
_POST_FFN_MIN_ROWS = 1024
POST_FFN_REPLAY_MIN_ROWS = 1024
_REDUCE_BLOCK_H = 32
_REDUCE_WARPS = 1
_REDUCE_QKV_BLOCK_C = 32
# Vectorized residual-add-scale beats ATen from >=8k tokens (8192: 1.04x, 10240: 1.26x on H200) with 0-ULP parity.
_RES_SCALE_MIN_ROWS = 8192
_RES_SCALE_BLOCK = 4096
_RES_SCALE_MAX_CTAS = 4096
_GEGLU_BLOCK_M = 512
_GEGLU_ROWS = 1
_GEGLU_MULTI_ROWS = 4
_GEGLU_MULTI_MIN_ROWS = 256
_GEGLU_WARPS = 4
_ROUTER_ROWS = 64
_ROUTER_MAX_K = 64
_KV_SHARED_MAX_D = 1024
QKV_ROTARY_MIN_HEAD_DIM = 16
QKV_ROTARY_MAX_HEAD_DIM = 512
_QKV_ROTARY_HEADS_PER_CTA = 4
QKV_ROTARY_DTYPES = (torch.bfloat16, torch.float16)
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_scalar_tensor_cache: dict[tuple[float, torch.dtype, torch.device], torch.Tensor] = {}


def _resolve_scalar_tensor(
    val: torch.Tensor | float | int | None, dtype: torch.dtype, device: torch.device
) -> torch.Tensor | None:
    """Accept a 1-element non-grad plain tensor or a Python scalar (kept in fp32 to match ATen ``opmath_t``)."""
    if isinstance(val, torch.Tensor):
        if (
            val.device == device
            and type(val.data) is torch.Tensor
            and not val.requires_grad
            and val.numel() == 1
            and val.dtype in (dtype, torch.float32)
        ):
            return val
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        scalar_dtype = torch.float32
        key = (fval, scalar_dtype, device)
        cached = _scalar_tensor_cache.get(key)
        if cached is None:
            if len(_scalar_tensor_cache) >= 64:
                _scalar_tensor_cache.clear()
            with torch.inference_mode(False), torch.no_grad():
                cached = torch.tensor([fval], dtype=scalar_dtype, device=device)
            _scalar_tensor_cache[key] = cached
        return cached
    return None


def supports_triple_rmsnorm_input(x: torch.Tensor, *, min_rows: int | None = None) -> bool:
    """Fast shape/device/dtype gate for ``triple_rmsnorm`` before inspecting module attributes or weights."""
    if not x.is_cuda or x.ndim < 1 or x.dtype not in _SUPPORTED_DTYPES:
        return False
    hidden = x.shape[-1]
    threshold = _TRIPLE_NORM_MIN_ROWS if min_rows is None else min_rows
    return 0 < hidden <= _MAX_NORM_BLOCK_H and x.numel() // hidden >= threshold


def supports_triple_rmsnorm(
    x: torch.Tensor,
    w1: torch.Tensor | None,
    w2: torch.Tensor | None,
    router_scale: torch.Tensor | None = None,
    router_root_size: torch.Tensor | float | int | None = None,
    *,
    min_rows: int | None = None,
) -> bool:
    """Whether ``(x, w1, w2)`` qualifies for hybrid 0-ULP triple-RMSNorm on CUDA."""
    if not supports_triple_rmsnorm_input(x, min_rows=min_rows):
        return False
    hidden = x.shape[-1]
    if (
        w1 is None
        or w2 is None
        or not (w1.is_cuda and w2.is_cuda)
        or type(w1.data) is not torch.Tensor
        or type(w2.data) is not torch.Tensor
        or not uses_gemma4_fused_layer()
    ):
        return False
    if w1.dtype != x.dtype or w2.dtype != x.dtype:
        return False
    if not (w1.shape == (hidden,) and w2.shape == (hidden,)):
        return False
    return router_scale is None or (
        router_scale.is_cuda
        and type(router_scale.data) is torch.Tensor
        and router_scale.dtype == x.dtype
        and router_scale.shape == (hidden,)
        and _resolve_scalar_tensor(router_root_size, x.dtype, x.device) is not None
    )


def supports_fused_post_ffn_norm_res_scale(
    m1: torch.Tensor,
    m2: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor | None,
    w2: torch.Tensor | None,
    w3: torch.Tensor | None,
    scale: torch.Tensor | None,
    *,
    min_rows: int | None = None,
) -> bool:
    """Whether ``(residual + RMSNorm(RMSNorm(m1, w1) + RMSNorm(m2, w2), w3)) * scale`` qualifies for the fused kernel."""
    if (
        not uses_gemma4_fused_layer()
        or w1 is None
        or w2 is None
        or w3 is None
        or scale is None
        or not (
            m1.is_cuda
            and m2.is_cuda
            and residual.is_cuda
            and w1.is_cuda
            and w2.is_cuda
            and w3.is_cuda
            and scale.is_cuda
        )
        or type(m1) is not torch.Tensor
        or type(m2) is not torch.Tensor
        or type(residual) is not torch.Tensor
        or type(w1.data) is not torch.Tensor
        or type(w2.data) is not torch.Tensor
        or type(w3.data) is not torch.Tensor
        or type(scale.data) is not torch.Tensor
        or not (m1.device == m2.device == residual.device == w1.device == w2.device == w3.device == scale.device)
        or scale.requires_grad
        or m1.shape != residual.shape
        or m2.shape != residual.shape
        or residual.ndim < 1
        or residual.dtype not in _SUPPORTED_DTYPES
        or m1.dtype != residual.dtype
        or m2.dtype != residual.dtype
        or w1.dtype != residual.dtype
        or w2.dtype != residual.dtype
        or w3.dtype != residual.dtype
        or scale.dtype != residual.dtype
        or scale.numel() != 1
    ):
        return False
    hidden = residual.shape[-1]
    threshold = _POST_FFN_MIN_ROWS if min_rows is None else min_rows
    return (
        0 < hidden <= _MAX_NORM_BLOCK_H
        and residual.numel() // hidden >= threshold
        and w1.shape == (hidden,)
        and w2.shape == (hidden,)
        and w3.shape == (hidden,)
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


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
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
    rows_per_cta,
    HAS_ROUTER_SCALE: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Multi-row reduction-free scaling using ATen's exact ``rstd`` with hoisted weights."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    out_ty = y2_ptr.dtype.element_ty
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_ROUTER_SCALE:
        r_scale = tl.load(r_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        r_root = tl.load(r_root_ptr).to(tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x_hat = x * rstd
        tl.store(y2_ptr + base + cols, (x_hat * w2).to(out_ty), mask=mask)
        x_hat_q = x_hat.to(out_ty)
        if HAS_ROUTER_SCALE:
            # Preserve exact upstream bf16 rounding order: ((norm(x).bf16 * scale).bf16 * scalar_root_size).bf16.
            step1 = (x_hat_q.to(tl.float32) * r_scale).to(out_ty)
            y3 = (step1.to(tl.float32) * r_root).to(out_ty)
            tl.store(y3_ptr + base + cols, y3, mask=mask)
        else:
            tl.store(y3_ptr + base + cols, x_hat_q, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _dual_rms_scale_split_fwd_kernel(
    x_ptr,
    rstd_ptr,
    w2_ptr,
    r_scale_ptr,
    r_root_ptr,
    y2_ptr,
    y3_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    HAS_ROUTER_SCALE: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    EVEN_1: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
):
    """Split-tile (``2048 + 1024``) multi-row reduction-free scaling with unmasked prefix and hoisted weights."""
    pid = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, BLOCK_0)
    cols1 = tl.arange(0, BLOCK_1)
    rem = hidden - BLOCK_0
    if not EVEN_1:
        mask1 = cols1 < rem
    out_ty = y2_ptr.dtype.element_ty
    w2_0 = tl.load(w2_ptr + cols0).to(tl.float32)
    w2_1 = (
        tl.load(w2_ptr + BLOCK_0 + cols1).to(tl.float32)
        if EVEN_1
        else tl.load(w2_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
    )
    if HAS_ROUTER_SCALE:
        rs_0 = tl.load(r_scale_ptr + cols0).to(tl.float32)
        rs_1 = (
            tl.load(r_scale_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(r_scale_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
        r_root = tl.load(r_root_ptr).to(tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        x0 = tl.load(x_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        x1 = (
            tl.load(x_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
            if EVEN_1
            else tl.load(x_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        )
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        xh0 = x0 * rstd
        xh1 = x1 * rstd
        tl.store(y2_ptr + base + cols0, (xh0 * w2_0).to(out_ty))
        if EVEN_1:
            tl.store(y2_ptr + base + BLOCK_0 + cols1, (xh1 * w2_1).to(out_ty))
        else:
            tl.store(y2_ptr + base + BLOCK_0 + cols1, (xh1 * w2_1).to(out_ty), mask=mask1)
        xh0_q = xh0.to(out_ty)
        xh1_q = xh1.to(out_ty)
        if HAS_ROUTER_SCALE:
            y3_0 = ((xh0_q.to(tl.float32) * rs_0).to(out_ty).to(tl.float32) * r_root).to(out_ty)
            y3_1 = ((xh1_q.to(tl.float32) * rs_1).to(out_ty).to(tl.float32) * r_root).to(out_ty)
        else:
            y3_0 = xh0_q
            y3_1 = xh1_q
        tl.store(y3_ptr + base + cols0, y3_0)
        if EVEN_1:
            tl.store(y3_ptr + base + BLOCK_0 + cols1, y3_1)
        else:
            tl.store(y3_ptr + base + BLOCK_0 + cols1, y3_1, mask=mask1)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _selective_rms_scale_fwd_kernel(
    x_ptr,
    rstd_ptr,
    w1_ptr,
    w2_ptr,
    r_scale_ptr,
    r_root_ptr,
    y1_ptr,
    y2_ptr,
    y3_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    EMIT_Y1: tl.constexpr,
    EMIT_Y2: tl.constexpr,
    EMIT_Y3: tl.constexpr,
    HAS_ROUTER_SCALE: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Multi-row reduction-free Pass-2 scaling using Pass-1 ``rstd`` with hoisted weights."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    out_ty = x_ptr.dtype.element_ty
    if EMIT_Y1:
        w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if EMIT_Y2:
        w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if EMIT_Y3 and HAS_ROUTER_SCALE:
        r_scale = tl.load(r_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        r_root = tl.load(r_root_ptr).to(tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x_hat = x * rstd
        if EMIT_Y1:
            tl.store(y1_ptr + base + cols, (x_hat * w1).to(out_ty), mask=mask)
        if EMIT_Y2:
            tl.store(y2_ptr + base + cols, (x_hat * w2).to(out_ty), mask=mask)
        if EMIT_Y3:
            x_hat_q = x_hat.to(out_ty)
            if HAS_ROUTER_SCALE:
                step1 = (x_hat_q.to(tl.float32) * r_scale).to(out_ty)
                y3 = (step1.to(tl.float32) * r_root).to(out_ty)
                tl.store(y3_ptr + base + cols, y3, mask=mask)
            else:
                tl.store(y3_ptr + base + cols, x_hat_q, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _selective_rms_scale_split_fwd_kernel(
    x_ptr,
    rstd_ptr,
    w1_ptr,
    w2_ptr,
    r_scale_ptr,
    r_root_ptr,
    y1_ptr,
    y2_ptr,
    y3_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    EMIT_Y1: tl.constexpr,
    EMIT_Y2: tl.constexpr,
    EMIT_Y3: tl.constexpr,
    HAS_ROUTER_SCALE: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    EVEN_1: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
):
    """Split-tile (``2048 + 1024``) multi-row reduction-free Pass-2 scaling with hoisted weights."""
    pid = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, BLOCK_0)
    cols1 = tl.arange(0, BLOCK_1)
    rem = hidden - BLOCK_0
    if not EVEN_1:
        mask1 = cols1 < rem
    out_ty = x_ptr.dtype.element_ty
    if EMIT_Y1:
        w1_0 = tl.load(w1_ptr + cols0).to(tl.float32)
        w1_1 = (
            tl.load(w1_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(w1_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
    if EMIT_Y2:
        w2_0 = tl.load(w2_ptr + cols0).to(tl.float32)
        w2_1 = (
            tl.load(w2_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(w2_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
    if EMIT_Y3 and HAS_ROUTER_SCALE:
        rs_0 = tl.load(r_scale_ptr + cols0).to(tl.float32)
        rs_1 = (
            tl.load(r_scale_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(r_scale_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
        r_root = tl.load(r_root_ptr).to(tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        x0 = tl.load(x_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        x1 = (
            tl.load(x_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
            if EVEN_1
            else tl.load(x_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        )
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        xh0 = x0 * rstd
        xh1 = x1 * rstd
        if EMIT_Y1:
            tl.store(y1_ptr + base + cols0, (xh0 * w1_0).to(out_ty))
            if EVEN_1:
                tl.store(y1_ptr + base + BLOCK_0 + cols1, (xh1 * w1_1).to(out_ty))
            else:
                tl.store(y1_ptr + base + BLOCK_0 + cols1, (xh1 * w1_1).to(out_ty), mask=mask1)
        if EMIT_Y2:
            tl.store(y2_ptr + base + cols0, (xh0 * w2_0).to(out_ty))
            if EVEN_1:
                tl.store(y2_ptr + base + BLOCK_0 + cols1, (xh1 * w2_1).to(out_ty))
            else:
                tl.store(y2_ptr + base + BLOCK_0 + cols1, (xh1 * w2_1).to(out_ty), mask=mask1)
        if EMIT_Y3:
            xh0_q = xh0.to(out_ty)
            xh1_q = xh1.to(out_ty)
            if HAS_ROUTER_SCALE:
                y3_0 = ((xh0_q.to(tl.float32) * rs_0).to(out_ty).to(tl.float32) * r_root).to(out_ty)
                y3_1 = ((xh1_q.to(tl.float32) * rs_1).to(out_ty).to(tl.float32) * r_root).to(out_ty)
            else:
                y3_0 = xh0_q
                y3_1 = xh1_q
            tl.store(y3_ptr + base + cols0, y3_0)
            if EVEN_1:
                tl.store(y3_ptr + base + BLOCK_0 + cols1, y3_1)
            else:
                tl.store(y3_ptr + base + BLOCK_0 + cols1, y3_1, mask=mask1)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _post_attn_norm_res_add_bwd_kernel(
    o_ptr,
    rstd_ptr,
    w_ptr,
    dy_ptr,
    do_ptr,
    dw_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    NEEDS_DO: tl.constexpr,
    NEEDS_DW: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Persistent-CTA backward for ``r_mid = residual + RMSNorm(o, w)`` (``d_residual == dy`` directly)."""
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    out_ty = o_ptr.dtype.element_ty
    inv_h = 1.0 / hidden
    w = (
        tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if NEEDS_DO
        else tl.zeros((BLOCK_H,), dtype=tl.float32)
    )
    if NEEDS_DW:
        dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    row = row_start
    while row < row_end:
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        o = tl.load(o_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x_hat = o * rstd
        if NEEDS_DW:
            dw_acc += dy * x_hat
        if NEEDS_DO:
            g = dy * w
            mean_gx = tl.sum(g * x_hat, axis=0) * inv_h
            d_o = (g - x_hat * mean_gx) * rstd
            tl.store(do_ptr + base + cols, d_o.to(out_ty), mask=mask)
        row += 1

    if NEEDS_DW:
        tl.store(dw_part_ptr + pid * hidden + cols, dw_acc, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _post_attn_norm_res_add_bwd_split_kernel(
    o_ptr,
    rstd_ptr,
    w_ptr,
    dy_ptr,
    do_ptr,
    dw_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    NEEDS_DO: tl.constexpr,
    NEEDS_DW: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    EVEN_1: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
):
    """Split-tile (``2048 + 1024``) persistent-CTA backward for ``r_mid = residual + RMSNorm(o, w)``."""
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    cols0 = tl.arange(0, BLOCK_0)
    cols1 = tl.arange(0, BLOCK_1)
    rem = hidden - BLOCK_0
    if not EVEN_1:
        mask1 = cols1 < rem
    out_ty = o_ptr.dtype.element_ty
    inv_h = 1.0 / hidden
    w0 = tl.load(w_ptr + cols0).to(tl.float32) if NEEDS_DO else tl.zeros((BLOCK_0,), dtype=tl.float32)
    w1 = (
        (
            tl.load(w_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(w_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
        if NEEDS_DO
        else tl.zeros((BLOCK_1,), dtype=tl.float32)
    )
    if NEEDS_DW:
        dw0_acc = tl.zeros((BLOCK_0,), dtype=tl.float32)
        dw1_acc = tl.zeros((BLOCK_1,), dtype=tl.float32)

    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        o0 = tl.load(o_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        dy0 = tl.load(dy_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        if EVEN_1:
            o1 = tl.load(o_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
            dy1 = tl.load(dy_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
        else:
            o1 = tl.load(o_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dy1 = tl.load(dy_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        xh0 = o0 * rstd
        xh1 = o1 * rstd
        if NEEDS_DW:
            dw0_acc += dy0 * xh0
            dw1_acc += dy1 * xh1
        if NEEDS_DO:
            g0 = dy0 * w0
            g1 = dy1 * w1
            mean_gx = (tl.sum(g0 * xh0, axis=0) + tl.sum(g1 * xh1, axis=0)) * inv_h
            tl.store(do_ptr + base + cols0, ((g0 - xh0 * mean_gx) * rstd).to(out_ty))
            if EVEN_1:
                tl.store(
                    do_ptr + base + BLOCK_0 + cols1,
                    ((g1 - xh1 * mean_gx) * rstd).to(out_ty),
                )
            else:
                tl.store(
                    do_ptr + base + BLOCK_0 + cols1,
                    ((g1 - xh1 * mean_gx) * rstd).to(out_ty),
                    mask=mask1,
                )

    if NEEDS_DW:
        part_base = pid * hidden
        tl.store(dw_part_ptr + part_base + cols0, dw0_acc)
        if EVEN_1:
            tl.store(dw_part_ptr + part_base + BLOCK_0 + cols1, dw1_acc)
        else:
            tl.store(dw_part_ptr + part_base + BLOCK_0 + cols1, dw1_acc, mask=mask1)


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
                dy1 = tl.load(dy1_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                if NEEDS_DX:
                    g_sum += dy1 * w1
                if NEEDS_DW1:
                    dw1_acc += dy1 * x_hat
            if HAS_DY2:
                dy2 = tl.load(dy2_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                if NEEDS_DX:
                    g_sum += dy2 * w2
                if NEEDS_DW2:
                    dw2_acc += dy2 * x_hat
            if HAS_DY3:
                dy3 = tl.load(dy3_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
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
                tl.store(dx_ptr + base + cols, dx_bf, mask=mask)
        elif NEEDS_DX:
            if HAS_DY_RES:
                dy_res = tl.load(dy_res_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first")
                tl.store(dx_ptr + base + cols, dy_res.to(dx_ty), mask=mask)
            else:
                tl.store(dx_ptr + base + cols, tl.zeros((BLOCK_H,), dtype=dx_ty), mask=mask)

    part_base = pid * hidden
    if ALIGNED_H:
        part_base = tl.multiple_of(part_base, 8)
    if NEEDS_DW1:
        tl.store(dw1_part_ptr + part_base + cols, dw1_acc, mask=mask)
    if NEEDS_DW2:
        tl.store(dw2_part_ptr + part_base + cols, dw2_acc, mask=mask)
    if NEEDS_DR:
        tl.store(dr_part_ptr + part_base + cols, dr_acc, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _triple_rmsnorm_bwd_split_kernel(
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
    EVEN_1: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
):
    """Split-tile (``2048 + 1024``) fused 3-branch RMSNorm backward cutting accumulator regs by 25%."""
    pid = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, BLOCK_0)
    cols1 = tl.arange(0, BLOCK_1)
    rem = hidden - BLOCK_0
    if not EVEN_1:
        mask1 = cols1 < rem
    inv_h = 1.0 / hidden.to(tl.float32)
    dx_ty = dx_ptr.dtype.element_ty

    w1_0 = tl.load(w1_ptr + cols0).to(tl.float32) if (HAS_DY1 and NEEDS_DX) else 0.0
    w1_1 = (
        (
            tl.load(w1_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(w1_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
        if (HAS_DY1 and NEEDS_DX)
        else 0.0
    )
    w2_0 = tl.load(w2_ptr + cols0).to(tl.float32) if (HAS_DY2 and NEEDS_DX) else 0.0
    w2_1 = (
        (
            tl.load(w2_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(w2_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
        if (HAS_DY2 and NEEDS_DX)
        else 0.0
    )
    rs_0 = tl.load(r_scale_ptr + cols0).to(tl.float32) if (HAS_DY3 and HAS_ROUTER_SCALE and NEEDS_DX) else 1.0
    rs_1 = (
        (
            tl.load(r_scale_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(r_scale_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
        if (HAS_DY3 and HAS_ROUTER_SCALE and NEEDS_DX)
        else 1.0
    )
    r_root = tl.load(r_root_ptr).to(tl.float32) if (HAS_DY3 and HAS_ROUTER_SCALE) else 1.0

    dw1_0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
    dw1_1 = tl.zeros((BLOCK_1,), dtype=tl.float32)
    dw2_0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
    dw2_1 = tl.zeros((BLOCK_1,), dtype=tl.float32)
    dr_0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
    dr_1 = tl.zeros((BLOCK_1,), dtype=tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        if HAS_DY1 or HAS_DY2 or HAS_DY3:
            x0 = tl.load(x_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
            x1 = (
                tl.load(x_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
                if EVEN_1
                else tl.load(x_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            )
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            xh0 = x0 * rstd
            xh1 = x1 * rstd

            g0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
            g1 = tl.zeros((BLOCK_1,), dtype=tl.float32)
            if HAS_DY1:
                d0 = tl.load(dy1_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
                d1 = (
                    tl.load(dy1_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
                    if EVEN_1
                    else tl.load(
                        dy1_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                )
                if NEEDS_DX:
                    g0 += d0 * w1_0
                    g1 += d1 * w1_1
                if NEEDS_DW1:
                    dw1_0 += d0 * xh0
                    dw1_1 += d1 * xh1
            if HAS_DY2:
                d0 = tl.load(dy2_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
                d1 = (
                    tl.load(dy2_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
                    if EVEN_1
                    else tl.load(
                        dy2_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                )
                if NEEDS_DX:
                    g0 += d0 * w2_0
                    g1 += d1 * w2_1
                if NEEDS_DW2:
                    dw2_0 += d0 * xh0
                    dw2_1 += d1 * xh1
            if HAS_DY3:
                d0 = tl.load(dy3_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
                d1 = (
                    tl.load(dy3_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
                    if EVEN_1
                    else tl.load(
                        dy3_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                )
                if HAS_ROUTER_SCALE:
                    ds0 = d0 * r_root
                    ds1 = d1 * r_root
                    if NEEDS_DX:
                        g0 += ds0 * rs_0
                        g1 += ds1 * rs_1
                    if NEEDS_DR:
                        dr_0 += ds0 * xh0.to(dx_ty).to(tl.float32)
                        dr_1 += ds1 * xh1.to(dx_ty).to(tl.float32)
                elif NEEDS_DX:
                    g0 += d0
                    g1 += d1
            if NEEDS_DX:
                dot = (tl.sum(g0 * xh0, axis=0) + tl.sum(g1 * xh1, axis=0)) * inv_h
                dx0 = ((g0 - xh0 * dot) * rstd).to(dx_ty)
                dx1 = ((g1 - xh1 * dot) * rstd).to(dx_ty)
                if HAS_DY_RES:
                    dr_in0 = tl.load(dy_res_ptr + base + cols0, eviction_policy="evict_first")
                    dr_in1 = (
                        tl.load(dy_res_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first")
                        if EVEN_1
                        else tl.load(
                            dy_res_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                        )
                    )
                    dx0 = (dx0.to(tl.float32) + dr_in0.to(tl.float32)).to(dx_ty)
                    dx1 = (dx1.to(tl.float32) + dr_in1.to(tl.float32)).to(dx_ty)
                tl.store(dx_ptr + base + cols0, dx0)
                if EVEN_1:
                    tl.store(dx_ptr + base + BLOCK_0 + cols1, dx1)
                else:
                    tl.store(dx_ptr + base + BLOCK_0 + cols1, dx1, mask=mask1)
        elif NEEDS_DX:
            if HAS_DY_RES:
                dr_in0 = tl.load(dy_res_ptr + base + cols0, eviction_policy="evict_first").to(dx_ty)
                dr_in1 = (
                    tl.load(dy_res_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(dx_ty)
                    if EVEN_1
                    else tl.load(
                        dy_res_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                    ).to(dx_ty)
                )
            else:
                dr_in0 = tl.zeros((BLOCK_0,), dtype=dx_ty)
                dr_in1 = tl.zeros((BLOCK_1,), dtype=dx_ty)
            tl.store(dx_ptr + base + cols0, dr_in0, eviction_policy="evict_first")
            if EVEN_1:
                tl.store(dx_ptr + base + BLOCK_0 + cols1, dr_in1, eviction_policy="evict_first")
            else:
                tl.store(dx_ptr + base + BLOCK_0 + cols1, dr_in1, mask=mask1, eviction_policy="evict_first")

    part_base = pid * hidden
    if ALIGNED_H:
        part_base = tl.multiple_of(part_base, 8)
    if NEEDS_DW1:
        tl.store(dw1_part_ptr + part_base + cols0, dw1_0)
        if EVEN_1:
            tl.store(dw1_part_ptr + part_base + BLOCK_0 + cols1, dw1_1)
        else:
            tl.store(dw1_part_ptr + part_base + BLOCK_0 + cols1, dw1_1, mask=mask1)
    if NEEDS_DW2:
        tl.store(dw2_part_ptr + part_base + cols0, dw2_0)
        if EVEN_1:
            tl.store(dw2_part_ptr + part_base + BLOCK_0 + cols1, dw2_1)
        else:
            tl.store(dw2_part_ptr + part_base + BLOCK_0 + cols1, dw2_1, mask=mask1)
    if NEEDS_DR:
        tl.store(dr_part_ptr + part_base + cols0, dr_0)
        if EVEN_1:
            tl.store(dr_part_ptr + part_base + BLOCK_0 + cols1, dr_1)
        else:
            tl.store(dr_part_ptr + part_base + BLOCK_0 + cols1, dr_1, mask=mask1)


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


@triton.jit(do_not_specialize=["n_ctas", "hidden"])
def _reduce_4_partials_kernel(
    dw0_part_ptr,
    dw1_part_ptr,
    dw2_part_ptr,
    dw3_part_ptr,
    dw0_out_ptr,
    dw1_out_ptr,
    dw2_out_ptr,
    dw3_out_ptr,
    n_ctas,
    hidden,
    NEEDS_DW0: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    NEEDS_DW3: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Reduce 4 per-CTA fp32 weight-grad partials in one 1-warp launch."""
    pid = tl.program_id(0).to(tl.int64)
    cols = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < hidden
    a0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    a1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    a2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    a3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for r in range(0, n_ctas):
        off = r * hidden + cols
        if NEEDS_DW0:
            a0 += tl.load(dw0_part_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first")
        if NEEDS_DW1:
            a1 += tl.load(dw1_part_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first")
        if NEEDS_DW2:
            a2 += tl.load(dw2_part_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first")
        if NEEDS_DW3:
            a3 += tl.load(dw3_part_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first")
    if NEEDS_DW0:
        tl.store(dw0_out_ptr + cols, a0.to(dw0_out_ptr.dtype.element_ty), mask=mask)
    if NEEDS_DW1:
        tl.store(dw1_out_ptr + cols, a1.to(dw1_out_ptr.dtype.element_ty), mask=mask)
    if NEEDS_DW2:
        tl.store(dw2_out_ptr + cols, a2.to(dw2_out_ptr.dtype.element_ty), mask=mask)
    if NEEDS_DW3:
        tl.store(dw3_out_ptr + cols, a3.to(dw3_out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _post_attn_triple_rmsnorm_bwd_split_kernel(
    o_ptr,
    r_mid_ptr,
    rstd_post_ptr,
    rstd_triple_ptr,
    w_post_ptr,
    w1_ptr,
    w2_ptr,
    r_scale_ptr,
    r_root_ptr,
    dy_rmid_ptr,
    dy1_ptr,
    dy2_ptr,
    dy3_ptr,
    do_ptr,
    dres_ptr,
    dwp_part_ptr,
    dw1_part_ptr,
    dw2_part_ptr,
    dr_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    HAS_DY_RMID: tl.constexpr,
    HAS_DY1: tl.constexpr,
    HAS_DY2: tl.constexpr,
    HAS_DY3: tl.constexpr,
    NEEDS_DO: tl.constexpr,
    NEEDS_DRES: tl.constexpr,
    NEEDS_DWP: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    NEEDS_DR: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    EVEN_1: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
):
    """Split-tile (``2048 + 1024``) fused backward for ``post_attn_norm(o) + residual`` + ``triple_rmsnorm(r_mid)``
    with on-demand L1 weight loads so peak registers stay <=128/thread (0 local spills at 8 warps)."""
    pid = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, BLOCK_0)
    cols1 = tl.arange(0, BLOCK_1)
    rem = hidden - BLOCK_0
    if not EVEN_1:
        mask1 = cols1 < rem
    inv_h = 1.0 / hidden.to(tl.float32)
    out_ty = o_ptr.dtype.element_ty
    r_root = tl.load(r_root_ptr).to(tl.float32) if HAS_DY3 else 1.0

    if NEEDS_DWP:
        dwp_0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
        dwp_1 = tl.zeros((BLOCK_1,), dtype=tl.float32)
    if NEEDS_DW1:
        dw1_0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
        dw1_1 = tl.zeros((BLOCK_1,), dtype=tl.float32)
    if NEEDS_DW2:
        dw2_0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
        dw2_1 = tl.zeros((BLOCK_1,), dtype=tl.float32)
    if NEEDS_DR:
        dr_0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
        dr_1 = tl.zeros((BLOCK_1,), dtype=tl.float32)

    needs_rmid_grad: tl.constexpr = NEEDS_DO or NEEDS_DRES or NEEDS_DWP
    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        # Stage A: triple_rmsnorm backward -> d_rmid (in native out_ty for exact boundary parity).
        if HAS_DY1 or HAS_DY2 or HAS_DY3:
            rm0 = tl.load(r_mid_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
            rm1 = (
                tl.load(r_mid_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
                if EVEN_1
                else tl.load(
                    r_mid_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
            )
            rstd_t = tl.load(rstd_triple_ptr + row).to(tl.float32)
            xh0 = rm0 * rstd_t
            xh1 = rm1 * rstd_t
            g0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
            g1 = tl.zeros((BLOCK_1,), dtype=tl.float32)
            if HAS_DY1:
                d0 = tl.load(dy1_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
                d1 = (
                    tl.load(dy1_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
                    if EVEN_1
                    else tl.load(
                        dy1_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                )
                if needs_rmid_grad:
                    w1_0 = tl.load(w1_ptr + cols0).to(tl.float32)
                    w1_1 = (
                        tl.load(w1_ptr + BLOCK_0 + cols1).to(tl.float32)
                        if EVEN_1
                        else tl.load(w1_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
                    )
                    g0 += d0 * w1_0
                    g1 += d1 * w1_1
                if NEEDS_DW1:
                    dw1_0 += d0 * xh0
                    dw1_1 += d1 * xh1
            if HAS_DY2:
                d0 = tl.load(dy2_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
                d1 = (
                    tl.load(dy2_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
                    if EVEN_1
                    else tl.load(
                        dy2_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                )
                if needs_rmid_grad:
                    w2_0 = tl.load(w2_ptr + cols0).to(tl.float32)
                    w2_1 = (
                        tl.load(w2_ptr + BLOCK_0 + cols1).to(tl.float32)
                        if EVEN_1
                        else tl.load(w2_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
                    )
                    g0 += d0 * w2_0
                    g1 += d1 * w2_1
                if NEEDS_DW2:
                    dw2_0 += d0 * xh0
                    dw2_1 += d1 * xh1
            if HAS_DY3:
                d0 = tl.load(dy3_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
                d1 = (
                    tl.load(dy3_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
                    if EVEN_1
                    else tl.load(
                        dy3_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                )
                ds0 = d0 * r_root
                ds1 = d1 * r_root
                if needs_rmid_grad:
                    rs_0 = tl.load(r_scale_ptr + cols0).to(tl.float32)
                    rs_1 = (
                        tl.load(r_scale_ptr + BLOCK_0 + cols1).to(tl.float32)
                        if EVEN_1
                        else tl.load(r_scale_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
                    )
                    g0 += ds0 * rs_0
                    g1 += ds1 * rs_1
                if NEEDS_DR:
                    dr_0 += ds0 * xh0.to(out_ty).to(tl.float32)
                    dr_1 += ds1 * xh1.to(out_ty).to(tl.float32)
            if needs_rmid_grad:
                dot_t = (tl.sum(g0 * xh0, axis=0) + tl.sum(g1 * xh1, axis=0)) * inv_h
                drm0 = ((g0 - xh0 * dot_t) * rstd_t).to(out_ty)
                drm1 = ((g1 - xh1 * dot_t) * rstd_t).to(out_ty)
                if HAS_DY_RMID:
                    dr_in0 = tl.load(dy_rmid_ptr + base + cols0, eviction_policy="evict_first")
                    dr_in1 = (
                        tl.load(dy_rmid_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first")
                        if EVEN_1
                        else tl.load(
                            dy_rmid_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                        )
                    )
                    drm0 = (drm0.to(tl.float32) + dr_in0.to(tl.float32)).to(out_ty)
                    drm1 = (drm1.to(tl.float32) + dr_in1.to(tl.float32)).to(out_ty)
        elif needs_rmid_grad:
            if HAS_DY_RMID:
                drm0 = tl.load(dy_rmid_ptr + base + cols0, eviction_policy="evict_first").to(out_ty)
                drm1 = (
                    tl.load(dy_rmid_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(out_ty)
                    if EVEN_1
                    else tl.load(
                        dy_rmid_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                    ).to(out_ty)
                )
            else:
                drm0 = tl.zeros((BLOCK_0,), dtype=out_ty)
                drm1 = tl.zeros((BLOCK_1,), dtype=out_ty)

        # Stage B: store d_res (= d_rmid) and fuse post_attention_layernorm backward without re-reading d_rmid.
        if NEEDS_DRES:
            tl.store(dres_ptr + base + cols0, drm0)
            if EVEN_1:
                tl.store(dres_ptr + base + BLOCK_0 + cols1, drm1)
            else:
                tl.store(dres_ptr + base + BLOCK_0 + cols1, drm1, mask=mask1)
        if NEEDS_DO or NEEDS_DWP:
            drm0_f = drm0.to(tl.float32)
            drm1_f = drm1.to(tl.float32)
            o0 = tl.load(o_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
            o1 = (
                tl.load(o_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
                if EVEN_1
                else tl.load(o_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            )
            rstd_p = tl.load(rstd_post_ptr + row).to(tl.float32)
            oh0 = o0 * rstd_p
            oh1 = o1 * rstd_p
            if NEEDS_DWP:
                dwp_0 += drm0_f * oh0
                dwp_1 += drm1_f * oh1
            if NEEDS_DO:
                wp0 = tl.load(w_post_ptr + cols0).to(tl.float32)
                wp1 = (
                    tl.load(w_post_ptr + BLOCK_0 + cols1).to(tl.float32)
                    if EVEN_1
                    else tl.load(w_post_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
                )
                gp0 = drm0_f * wp0
                gp1 = drm1_f * wp1
                dot_p = (tl.sum(gp0 * oh0, axis=0) + tl.sum(gp1 * oh1, axis=0)) * inv_h
                tl.store(do_ptr + base + cols0, ((gp0 - oh0 * dot_p) * rstd_p).to(out_ty))
                if EVEN_1:
                    tl.store(do_ptr + base + BLOCK_0 + cols1, ((gp1 - oh1 * dot_p) * rstd_p).to(out_ty))
                else:
                    tl.store(do_ptr + base + BLOCK_0 + cols1, ((gp1 - oh1 * dot_p) * rstd_p).to(out_ty), mask=mask1)

    part_base = pid * hidden
    if NEEDS_DWP:
        tl.store(dwp_part_ptr + part_base + cols0, dwp_0)
        if EVEN_1:
            tl.store(dwp_part_ptr + part_base + BLOCK_0 + cols1, dwp_1)
        else:
            tl.store(dwp_part_ptr + part_base + BLOCK_0 + cols1, dwp_1, mask=mask1)
    if NEEDS_DW1:
        tl.store(dw1_part_ptr + part_base + cols0, dw1_0)
        if EVEN_1:
            tl.store(dw1_part_ptr + part_base + BLOCK_0 + cols1, dw1_1)
        else:
            tl.store(dw1_part_ptr + part_base + BLOCK_0 + cols1, dw1_1, mask=mask1)
    if NEEDS_DW2:
        tl.store(dw2_part_ptr + part_base + cols0, dw2_0)
        if EVEN_1:
            tl.store(dw2_part_ptr + part_base + BLOCK_0 + cols1, dw2_1)
        else:
            tl.store(dw2_part_ptr + part_base + BLOCK_0 + cols1, dw2_1, mask=mask1)
    if NEEDS_DR:
        tl.store(dr_part_ptr + part_base + cols0, dr_0)
        if EVEN_1:
            tl.store(dr_part_ptr + part_base + BLOCK_0 + cols1, dr_1)
        else:
            tl.store(dr_part_ptr + part_base + BLOCK_0 + cols1, dr_1, mask=mask1)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _post_attn_triple_rmsnorm_bwd_kernel(
    o_ptr,
    r_mid_ptr,
    rstd_post_ptr,
    rstd_triple_ptr,
    w_post_ptr,
    w1_ptr,
    w2_ptr,
    r_scale_ptr,
    r_root_ptr,
    dy_rmid_ptr,
    dy1_ptr,
    dy2_ptr,
    dy3_ptr,
    do_ptr,
    dres_ptr,
    dwp_part_ptr,
    dw1_part_ptr,
    dw2_part_ptr,
    dr_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    HAS_DY_RMID: tl.constexpr,
    HAS_DY1: tl.constexpr,
    HAS_DY2: tl.constexpr,
    HAS_DY3: tl.constexpr,
    NEEDS_DO: tl.constexpr,
    NEEDS_DRES: tl.constexpr,
    NEEDS_DWP: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    NEEDS_DR: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """General-width fused backward for ``post_attn_norm(o) + residual`` + ``triple_rmsnorm(r_mid)``."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    inv_h = 1.0 / hidden.to(tl.float32)
    out_ty = o_ptr.dtype.element_ty
    r_root = tl.load(r_root_ptr).to(tl.float32) if HAS_DY3 else 1.0

    if NEEDS_DWP:
        dwp_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NEEDS_DW1:
        dw1_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NEEDS_DW2:
        dw2_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NEEDS_DR:
        dr_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    needs_rmid_grad: tl.constexpr = NEEDS_DO or NEEDS_DRES or NEEDS_DWP
    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        if HAS_DY1 or HAS_DY2 or HAS_DY3:
            rm = tl.load(r_mid_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd_t = tl.load(rstd_triple_ptr + row).to(tl.float32)
            xh = rm * rstd_t
            g = tl.zeros((BLOCK_H,), dtype=tl.float32)
            if HAS_DY1:
                d = tl.load(dy1_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if needs_rmid_grad:
                    g += d * tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if NEEDS_DW1:
                    dw1_acc += d * xh
            if HAS_DY2:
                d = tl.load(dy2_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if needs_rmid_grad:
                    g += d * tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if NEEDS_DW2:
                    dw2_acc += d * xh
            if HAS_DY3:
                d = tl.load(dy3_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                ds = d * r_root
                if needs_rmid_grad:
                    g += ds * tl.load(r_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if NEEDS_DR:
                    dr_acc += ds * xh.to(out_ty).to(tl.float32)
            if needs_rmid_grad:
                dot_t = tl.sum(g * xh, axis=0) * inv_h
                drm = ((g - xh * dot_t) * rstd_t).to(out_ty)
                if HAS_DY_RMID:
                    dr_in = tl.load(dy_rmid_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first")
                    drm = (drm.to(tl.float32) + dr_in.to(tl.float32)).to(out_ty)
        elif needs_rmid_grad:
            if HAS_DY_RMID:
                drm = tl.load(dy_rmid_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    out_ty
                )
            else:
                drm = tl.zeros((BLOCK_H,), dtype=out_ty)

        if NEEDS_DRES:
            tl.store(dres_ptr + base + cols, drm, mask=mask)
        if NEEDS_DO or NEEDS_DWP:
            drm_f = drm.to(tl.float32)
            o_v = tl.load(o_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd_p = tl.load(rstd_post_ptr + row).to(tl.float32)
            oh = o_v * rstd_p
            if NEEDS_DWP:
                dwp_acc += drm_f * oh
            if NEEDS_DO:
                gp = drm_f * tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                dot_p = tl.sum(gp * oh, axis=0) * inv_h
                tl.store(do_ptr + base + cols, ((gp - oh * dot_p) * rstd_p).to(out_ty), mask=mask)

    part_base = pid * hidden
    if NEEDS_DWP:
        tl.store(dwp_part_ptr + part_base + cols, dwp_acc, mask=mask)
    if NEEDS_DW1:
        tl.store(dw1_part_ptr + part_base + cols, dw1_acc, mask=mask)
    if NEEDS_DW2:
        tl.store(dw2_part_ptr + part_base + cols, dw2_acc, mask=mask)
    if NEEDS_DR:
        tl.store(dr_part_ptr + part_base + cols, dr_acc, mask=mask)


@triton.jit(do_not_specialize=["n_ctas", "hidden"])
def _reduce_qkv_dw_kernel(
    dwq_part_ptr,
    dwk_part_ptr,
    dwq_out_ptr,
    dwk_out_ptr,
    n_ctas,
    hidden,
    Q_SPLITS: tl.constexpr,
    NEEDS_DWQ: tl.constexpr,
    NEEDS_DWK: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Reduce per-CTA fp32 ``dwq`` (``n_ctas * Q_SPLITS`` rows) and ``dwk`` (``n_ctas`` rows) in a single launch."""
    pid = tl.program_id(0).to(tl.int64)
    cols = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < hidden
    aq = tl.zeros((BLOCK_C,), dtype=tl.float32)
    ak = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for r in range(0, n_ctas):
        if NEEDS_DWQ:
            q_base = r * Q_SPLITS
            for s in tl.static_range(Q_SPLITS):
                aq += tl.load(
                    dwq_part_ptr + (q_base + s) * hidden + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                )
        if NEEDS_DWK:
            ak += tl.load(dwk_part_ptr + r * hidden + cols, mask=mask, other=0.0, eviction_policy="evict_first")
    if NEEDS_DWQ:
        tl.store(dwq_out_ptr + cols, aq.to(dwq_out_ptr.dtype.element_ty), mask=mask)
    if NEEDS_DWK:
        tl.store(dwk_out_ptr + cols, ak.to(dwk_out_ptr.dtype.element_ty), mask=mask)


def _reduce_qkv_dw(
    dwq_part: torch.Tensor,
    dwq_out: torch.Tensor,
    dwk_part: torch.Tensor,
    dwk_out: torch.Tensor,
    n_ctas: int,
    q_splits: int,
    hidden: int,
    dev_idx: int,
    *,
    needs_dwq: bool,
    needs_dwk: bool,
) -> None:
    if not (needs_dwq or needs_dwk):
        return
    red_gx = triton.cdiv(hidden, _REDUCE_QKV_BLOCK_C)
    red_key = (
        "g4_reduce_qkv_dw",
        dev_idx,
        dwq_part.dtype,
        dwk_part.dtype,
        dwq_out.dtype,
        dwk_out.dtype,
        q_splits,
        needs_dwq,
        needs_dwk,
        _REDUCE_QKV_BLOCK_C,
    )
    red_align = (dwq_part.data_ptr() | dwk_part.data_ptr() | dwq_out.data_ptr() | dwk_out.data_ptr()) & 15
    red_args = (dwq_part, dwk_part, dwq_out, dwk_out, n_ctas, hidden)
    if not try_direct_launch(_reduce_qkv_dw_kernel, red_gx, 1, 1, red_key, dev_idx, red_align, red_args):
        launch_triton_kernel(
            _reduce_qkv_dw_kernel,
            (red_gx,),
            red_key,
            dev_idx,
            red_align,
            red_args,
            {
                "Q_SPLITS": q_splits,
                "NEEDS_DWQ": needs_dwq,
                "NEEDS_DWK": needs_dwk,
                "BLOCK_C": _REDUCE_QKV_BLOCK_C,
                "num_warps": 1,
            },
        )


def _reduce_single_partial(part: torch.Tensor, dst: torch.Tensor, n_ctas: int, hidden: int, dev_idx: int) -> None:
    """Reduce one per-CTA fp32 partial buffer into ``dst`` via ``_reduce_partials_kernel`` in a single launch."""
    red_gx = triton.cdiv(hidden, _REDUCE_BLOCK_H)
    red_key = (
        "g4_reduce_part",
        dev_idx,
        part.dtype,
        part.dtype,
        part.dtype,
        dst.dtype,
        dst.dtype,
        dst.dtype,
        True,
        False,
        False,
    )
    red_align = (part.data_ptr() | dst.data_ptr()) & 15
    red_args = (part, part, part, dst, dst, dst, n_ctas, hidden)
    if not try_direct_launch(_reduce_partials_kernel, red_gx, 1, 1, red_key, dev_idx, red_align, red_args):
        launch_triton_kernel(
            _reduce_partials_kernel,
            (red_gx,),
            red_key,
            dev_idx,
            red_align,
            red_args,
            {
                "NEEDS_DW1": True,
                "NEEDS_DW2": False,
                "NEEDS_DR": False,
                "BLOCK_C": _REDUCE_BLOCK_H,
                "num_warps": _REDUCE_WARPS,
            },
        )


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


def _launch_scale_bwd(grad_out: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    g_c = grad_out.contiguous()
    out = torch.empty_like(g_c)
    n_elements = g_c.numel()
    if n_elements > 0:
        n_ctas = min(triton.cdiv(n_elements, _RES_SCALE_BLOCK), _RES_SCALE_MAX_CTAS)
        dev_idx = g_c.device.index if g_c.is_cuda and g_c.device.index is not None else -1
        aligned = n_elements % 8 == 0
        cache_key = ("g4_scale_bwd", dev_idx, g_c.dtype, scale.dtype, aligned, n_elements >= (1 << 31))
        ptr_align = (g_c.data_ptr() | scale.data_ptr() | out.data_ptr()) & 15
        runtime_args = (g_c, scale, out, n_elements, n_ctas * _RES_SCALE_BLOCK)
        if not try_direct_launch(_scale_bwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args):
            launch_triton_kernel(
                _scale_bwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {"ALIGNED": aligned, "BLOCK": _RES_SCALE_BLOCK, "num_warps": _NORM_WARPS},
            )
    return out


class _FusedResidualAddScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, hidden: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        res_c = residual.contiguous()
        hid_c = hidden.contiguous()
        out = torch.empty_like(res_c)
        n_elements = res_c.numel()
        if n_elements > 0:
            n_ctas = min(triton.cdiv(n_elements, _RES_SCALE_BLOCK), _RES_SCALE_MAX_CTAS)
            dev_idx = res_c.device.index if res_c.is_cuda and res_c.device.index is not None else -1
            aligned = n_elements % 8 == 0
            cache_key = ("g4_res_add_scale", dev_idx, res_c.dtype, scale.dtype, aligned, n_elements >= (1 << 31))
            ptr_align = (res_c.data_ptr() | hid_c.data_ptr() | scale.data_ptr() | out.data_ptr()) & 15
            runtime_args = (res_c, hid_c, scale, out, n_elements, n_ctas * _RES_SCALE_BLOCK)
            if not try_direct_launch(
                _residual_add_scale_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _residual_add_scale_fwd_kernel,
                    (n_ctas,),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {"ALIGNED": aligned, "BLOCK": _RES_SCALE_BLOCK, "num_warps": _NORM_WARPS},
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
        out = _launch_scale_bwd(grad_out, scale)
        return (out if need_res else None), (out if need_hid else None), None


class _SkipFwdResidualAddScale(torch.autograd.Function):
    """Skips the discarded terminal ``(residual + hidden) * scale`` forward during Pass-2 reentrant recompute."""

    @staticmethod
    def forward(ctx, residual: torch.Tensor, hidden: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(scale)
        return torch.empty_like(residual)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (scale,) = ctx.saved_tensors
        need_res, need_hid = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_res or need_hid):
            return None, None, None
        out = (
            _launch_scale_bwd(grad_out, scale)
            if supports_fused_residual_add_scale(grad_out, grad_out, scale)
            else grad_out * scale
        )
        return (out if need_res else None), (out if need_hid else None), None


def fused_residual_add_scale(
    residual: torch.Tensor,
    hidden: torch.Tensor,
    scale: torch.Tensor,
    *,
    skip_terminal: bool = False,
) -> torch.Tensor:
    """Bit-exact ``(residual + hidden) * scale`` fused into one vectorized CUDA pass when ``scale`` is a buffer."""
    if (
        skip_terminal
        and type(residual) is torch.Tensor
        and type(hidden) is torch.Tensor
        and type(scale.data) is torch.Tensor
        and not scale.requires_grad
        and scale.numel() == 1
        and residual.device == hidden.device == scale.device
        and residual.shape == hidden.shape
        and residual.dtype == hidden.dtype == scale.dtype
        and (residual.requires_grad or hidden.requires_grad)
    ):
        return _SkipFwdResidualAddScale.apply(residual, hidden, scale)
    if supports_fused_residual_add_scale(residual, hidden, scale):
        return _FusedResidualAddScale.apply(residual, hidden, scale)
    return (residual + hidden) * scale


def _launch_dual_rms_scale_fwd(
    x_2d: torch.Tensor,
    rstd_1d: torch.Tensor,
    w2_c: torch.Tensor,
    r_scale_c: torch.Tensor,
    r_root_c: torch.Tensor,
    y2_2d: torch.Tensor,
    y3_2d: torch.Tensor,
    has_router: bool,
) -> None:
    n_rows, hidden = x_2d.shape
    if n_rows <= 0:
        return
    dev_idx = x_2d.device.index if x_2d.is_cuda and x_2d.device.index is not None else -1
    aligned_h = hidden % 8 == 0
    rows_per_cta = _FWD_ROWS_PER_CTA if n_rows >= _FWD_MULTI_ROW_MIN_ROWS else 1
    n_ctas = triton.cdiv(n_rows, rows_per_cta)
    ptr_align = (
        (
            x_2d.data_ptr()
            | rstd_1d.data_ptr()
            | w2_c.data_ptr()
            | r_scale_c.data_ptr()
            | r_root_c.data_ptr()
            | y2_2d.data_ptr()
            | y3_2d.data_ptr()
        )
        & 15
    ) | ((n_rows | hidden | rows_per_cta) >> 31)
    runtime_args = (x_2d, rstd_1d, w2_c, r_scale_c, r_root_c, y2_2d, y3_2d, n_rows, hidden, rows_per_cta)
    if _uses_split_tile(hidden):
        even_1 = (hidden - _SPLIT_BLOCK_0) == _SPLIT_BLOCK_1
        cache_key = (
            "g4_dual_rms_split",
            dev_idx,
            x_2d.dtype,
            rstd_1d.dtype,
            w2_c.dtype,
            r_scale_c.dtype,
            r_root_c.dtype,
            has_router,
            aligned_h,
            even_1,
        )
        if not try_direct_launch(
            _dual_rms_scale_split_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _dual_rms_scale_split_fwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {
                    "HAS_ROUTER_SCALE": has_router,
                    "ALIGNED_H": aligned_h,
                    "EVEN_1": even_1,
                    "BLOCK_0": _SPLIT_BLOCK_0,
                    "BLOCK_1": _SPLIT_BLOCK_1,
                    "num_warps": _NORM_WARPS,
                },
            )
    else:
        block_h = max(128, triton.next_power_of_2(hidden))
        cache_key = (
            "g4_dual_rms",
            dev_idx,
            x_2d.dtype,
            rstd_1d.dtype,
            w2_c.dtype,
            r_scale_c.dtype,
            r_root_c.dtype,
            has_router,
            aligned_h,
            block_h,
        )
        if not try_direct_launch(
            _dual_rms_scale_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _dual_rms_scale_fwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {
                    "HAS_ROUTER_SCALE": has_router,
                    "ALIGNED_H": aligned_h,
                    "BLOCK_H": block_h,
                    "num_warps": _NORM_WARPS,
                },
            )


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
        rstd_slot: dict[str, torch.Tensor] | None = None,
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
        if rstd_slot is not None:
            rstd_slot["rstd"] = rstd_1d.detach()
        y2_2d = torch.empty_like(x_2d)
        y3_2d = torch.empty_like(x_2d)

        _launch_dual_rms_scale_fwd(x_2d, rstd_1d, w2_c, r_scale_c, r_root_c, y2_2d, y3_2d, has_router)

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
                None,
            )

        dy1_2d = dy1.to(x_2d.dtype).contiguous().view(n_rows, hidden) if has_dy1 else x_2d
        dy2_2d = dy2.to(x_2d.dtype).contiguous().view(n_rows, hidden) if has_dy2 else x_2d
        dy3_2d = dy3.to(x_2d.dtype).contiguous().view(n_rows, hidden) if has_dy3 else x_2d
        dy_res_2d = dy_res.to(x_2d.dtype).contiguous().view(n_rows, hidden) if has_dy_res else x_2d

        dx_2d = torch.empty_like(x_2d) if needs_dx else x_2d
        if x_2d.is_cuda:
            bwd_dev_idx = x_2d.device.index if x_2d.device.index is not None else torch.cuda.current_device()
            sm_count = device_sm_count(bwd_dev_idx)
        else:
            bwd_dev_idx = -1
            sm_count = 1
        cta_cap = sm_count * 2 if (_uses_split_tile(hidden) and n_rows >= 4096) else sm_count
        min_rows = 8 if n_rows <= 4096 else 16
        n_ctas = min(cta_cap, max(1, triton.cdiv(n_rows, min_rows)))
        rows_per_cta = triton.cdiv(n_rows, n_ctas)
        n_ctas = triton.cdiv(n_rows, rows_per_cta)
        dw1_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=x_2d.device) if needs_dw1 else x_2d
        dw2_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=x_2d.device) if needs_dw2 else x_2d
        dr_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=x_2d.device) if needs_dr else x_2d

        r_scale_arg = r_scale_c if has_router else w2_c
        r_root_arg = r_root_c if has_router else w2_c
        aligned_h = hidden % 8 == 0
        ptr_align = (
            (
                x_2d.data_ptr()
                | rstd_1d.data_ptr()
                | w1_c.data_ptr()
                | w2_c.data_ptr()
                | r_scale_arg.data_ptr()
                | r_root_arg.data_ptr()
                | dy1_2d.data_ptr()
                | dy2_2d.data_ptr()
                | dy3_2d.data_ptr()
                | dy_res_2d.data_ptr()
                | dx_2d.data_ptr()
                | dw1_part.data_ptr()
                | dw2_part.data_ptr()
                | dr_part.data_ptr()
            )
            & 15
        ) | ((n_rows | hidden | rows_per_cta) >> 31)
        runtime_args = (
            x_2d,
            rstd_1d,
            w1_c,
            w2_c,
            r_scale_arg,
            r_root_arg,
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
        )
        if _uses_split_tile(hidden):
            even_1 = (hidden - _SPLIT_BLOCK_0) == _SPLIT_BLOCK_1
            cache_key = (
                "g4_triple_bwd_split",
                bwd_dev_idx,
                x_2d.dtype,
                rstd_1d.dtype,
                w1_c.dtype,
                w2_c.dtype,
                r_scale_arg.dtype,
                r_root_arg.dtype,
                dw1_part.dtype,
                dw2_part.dtype,
                dr_part.dtype,
                has_dy1,
                has_dy2,
                has_dy3,
                has_dy_res,
                has_router,
                needs_dx,
                needs_dw1,
                needs_dw2,
                needs_dr,
                aligned_h,
                even_1,
            )
            if not try_direct_launch(
                _triple_rmsnorm_bwd_split_kernel, n_ctas, 1, 1, cache_key, bwd_dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _triple_rmsnorm_bwd_split_kernel,
                    (n_ctas,),
                    cache_key,
                    bwd_dev_idx,
                    ptr_align,
                    runtime_args,
                    {
                        "HAS_DY1": has_dy1,
                        "HAS_DY2": has_dy2,
                        "HAS_DY3": has_dy3,
                        "HAS_DY_RES": has_dy_res,
                        "HAS_ROUTER_SCALE": has_router,
                        "NEEDS_DX": needs_dx,
                        "NEEDS_DW1": needs_dw1,
                        "NEEDS_DW2": needs_dw2,
                        "NEEDS_DR": needs_dr,
                        "ALIGNED_H": aligned_h,
                        "EVEN_1": even_1,
                        "BLOCK_0": _SPLIT_BLOCK_0,
                        "BLOCK_1": _SPLIT_BLOCK_1,
                        "num_warps": _NORM_WARPS,
                    },
                )
        else:
            block_h = max(128, triton.next_power_of_2(hidden))
            cache_key = (
                "g4_triple_bwd",
                bwd_dev_idx,
                x_2d.dtype,
                rstd_1d.dtype,
                w1_c.dtype,
                w2_c.dtype,
                r_scale_arg.dtype,
                r_root_arg.dtype,
                dw1_part.dtype,
                dw2_part.dtype,
                dr_part.dtype,
                has_dy1,
                has_dy2,
                has_dy3,
                has_dy_res,
                has_router,
                needs_dx,
                needs_dw1,
                needs_dw2,
                needs_dr,
                aligned_h,
                block_h,
            )
            if not try_direct_launch(
                _triple_rmsnorm_bwd_kernel, n_ctas, 1, 1, cache_key, bwd_dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _triple_rmsnorm_bwd_kernel,
                    (n_ctas,),
                    cache_key,
                    bwd_dev_idx,
                    ptr_align,
                    runtime_args,
                    {
                        "HAS_DY1": has_dy1,
                        "HAS_DY2": has_dy2,
                        "HAS_DY3": has_dy3,
                        "HAS_DY_RES": has_dy_res,
                        "HAS_ROUTER_SCALE": has_router,
                        "NEEDS_DX": needs_dx,
                        "NEEDS_DW1": needs_dw1,
                        "NEEDS_DW2": needs_dw2,
                        "NEEDS_DR": needs_dr,
                        "ALIGNED_H": aligned_h,
                        "BLOCK_H": block_h,
                        "num_warps": _NORM_WARPS,
                    },
                )

        dx_out = dx_2d.view(ctx.orig_shape) if needs_dx else None
        dw1_out = (
            torch.empty_like(w1_c) if needs_dw1 else (torch.zeros_like(w1_c) if ctx.needs_input_grad[1] else None)
        )
        dw2_out = (
            torch.empty_like(w2_c) if needs_dw2 else (torch.zeros_like(w2_c) if ctx.needs_input_grad[2] else None)
        )
        dr_out = (
            torch.empty_like(r_scale_c)
            if needs_dr
            else (torch.zeros_like(r_scale_c) if (has_router and ctx.needs_input_grad[3]) else None)
        )
        if needs_dw1 or needs_dw2 or needs_dr:
            dw1_dst = dw1_out if needs_dw1 else w1_c
            dw2_dst = dw2_out if needs_dw2 else w2_c
            dr_dst = dr_out if needs_dr else w2_c
            red_gx = triton.cdiv(hidden, _REDUCE_BLOCK_H)
            red_key = (
                "g4_reduce_part",
                bwd_dev_idx,
                dw1_part.dtype,
                dw2_part.dtype,
                dr_part.dtype,
                dw1_dst.dtype,
                dw2_dst.dtype,
                dr_dst.dtype,
                needs_dw1,
                needs_dw2,
                needs_dr,
            )
            red_align = (
                dw1_part.data_ptr()
                | dw2_part.data_ptr()
                | dr_part.data_ptr()
                | dw1_dst.data_ptr()
                | dw2_dst.data_ptr()
                | dr_dst.data_ptr()
            ) & 15
            red_args = (dw1_part, dw2_part, dr_part, dw1_dst, dw2_dst, dr_dst, n_ctas, hidden)
            if not try_direct_launch(_reduce_partials_kernel, red_gx, 1, 1, red_key, bwd_dev_idx, red_align, red_args):
                launch_triton_kernel(
                    _reduce_partials_kernel,
                    (red_gx,),
                    red_key,
                    bwd_dev_idx,
                    red_align,
                    red_args,
                    {
                        "NEEDS_DW1": needs_dw1,
                        "NEEDS_DW2": needs_dw2,
                        "NEEDS_DR": needs_dr,
                        "BLOCK_C": _REDUCE_BLOCK_H,
                        "num_warps": _REDUCE_WARPS,
                    },
                )
        return dx_out, dw1_out, dw2_out, dr_out, None, None, None


def triple_rmsnorm(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    eps: float,
    *,
    router_scale: torch.Tensor | None = None,
    router_root_size: torch.Tensor | float | int | None = None,
    return_residual: bool = False,
    rstd_slot: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Compute ``(rms_norm(x, w1), rms_norm(x, w2), rms_norm(x, None)[* router_scale * router_root_size])`` sharing
    ATen's exact ``rstd``. When ``return_residual=True``, also returns a pass-through view of ``x`` so the caller's
    residual-skip gradient fuses into the single backward pass."""
    has_router = router_scale is not None and router_root_size is not None
    resolved_root = _resolve_scalar_tensor(router_root_size, x.dtype, x.device) if has_router else None
    if (
        x.is_cuda
        and x.dtype in _SUPPORTED_DTYPES
        and x.shape[-1] <= _MAX_NORM_BLOCK_H
        and (not has_router or (router_scale.is_cuda and router_scale.dtype == x.dtype and resolved_root is not None))
    ):
        y1, y2, y3, res_skip = _TripleRMSNorm.apply(x, w1, w2, router_scale, resolved_root, eps, rstd_slot)
        return (y1, y2, y3, res_skip) if return_residual else (y1, y2, y3)
    shape = (x.shape[-1],)
    y1 = torch.nn.functional.rms_norm(x, shape, w1, eps)
    y2 = torch.nn.functional.rms_norm(x, shape, w2, eps)
    y3 = torch.nn.functional.rms_norm(x, shape, None, eps)
    if has_router:
        y3 = y3 * router_scale * router_root_size
    return (y1, y2, y3, x) if return_residual else (y1, y2, y3)


def triple_rmsnorm_with_rstd(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    eps: float,
    *,
    router_scale: torch.Tensor | None = None,
    router_root_size: torch.Tensor | float | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pass-1 no-grad helper returning ``(y1, y2, y3, rstd_1d)`` using ATen's exact ``rstd``."""
    x_c = x.contiguous()
    w1_c = w1.contiguous()
    w2_c = w2.contiguous()
    resolved_root = (
        _resolve_scalar_tensor(router_root_size, x.dtype, x.device)
        if (router_scale is not None and router_root_size is not None)
        else None
    )
    has_router = router_scale is not None and resolved_root is not None
    r_scale_c = router_scale.contiguous() if has_router and router_scale is not None else w2_c
    r_root_c = resolved_root.contiguous() if has_router and resolved_root is not None else w2_c
    orig_shape = x_c.shape
    hidden = orig_shape[-1]
    n_rows = x_c.numel() // hidden
    x_2d = x_c.view(n_rows, hidden)
    y1_2d, rstd = torch.ops.aten._fused_rms_norm(x_2d, (hidden,), w1_c, eps)
    rstd_1d = rstd.reshape(n_rows)
    if not x_2d.is_cuda:
        xh = x_2d.float() * rstd_1d.float().unsqueeze(-1)
        y2_2d = (xh * w2_c.float()).to(x_2d.dtype)
        y3_2d = xh.to(x_2d.dtype)
        if has_router:
            y3_2d = (y3_2d.float() * r_scale_c.float()).to(x_2d.dtype)
            y3_2d = (y3_2d.float() * r_root_c.reshape(()).float()).to(x_2d.dtype)
        return y1_2d.view(orig_shape), y2_2d.view(orig_shape), y3_2d.view(orig_shape), rstd_1d
    y2_2d = torch.empty_like(x_2d)
    y3_2d = torch.empty_like(x_2d)
    _launch_dual_rms_scale_fwd(x_2d, rstd_1d, w2_c, r_scale_c, r_root_c, y2_2d, y3_2d, has_router)
    return y1_2d.view(orig_shape), y2_2d.view(orig_shape), y3_2d.view(orig_shape), rstd_1d


class _ReplayTripleRMSNorm(torch.autograd.Function):
    """2-tier Pass-2 replay for :class:`_TripleRMSNorm` reusing Pass-1 ``rstd_1d`` and optional stashed outputs."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        router_scale: torch.Tensor | None,
        router_root_size: torch.Tensor | None,
        saved_rstd: torch.Tensor,
        saved_y1: torch.Tensor | None,
        saved_y2: torch.Tensor | None,
        saved_y3: torch.Tensor | None,
        need_y1: bool,
        need_y2: bool,
        need_y3: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_c = x.contiguous()
        w1_c = w1.contiguous()
        w2_c = w2.contiguous()
        has_router = router_scale is not None and router_root_size is not None
        r_scale_c = router_scale.contiguous() if has_router and router_scale is not None else w2_c
        r_root_c = router_root_size.contiguous() if has_router and router_root_size is not None else w2_c
        orig_shape = x_c.shape
        hidden = orig_shape[-1]
        n_rows = x_c.numel() // hidden
        x_2d = x_c.view(n_rows, hidden)
        rstd_d = saved_rstd.detach()
        cur_stream = torch.cuda.current_stream(x_c.device) if x_c.is_cuda else None
        if cur_stream is not None and rstd_d.is_cuda:
            rstd_d.record_stream(cur_stream)
        rstd_1d = rstd_d.contiguous().reshape(n_rows)

        emit_y1 = need_y1 and saved_y1 is None
        emit_y2 = need_y2 and saved_y2 is None
        emit_y3 = need_y3 and saved_y3 is None

        if emit_y1 or emit_y2 or emit_y3:
            y1_2d = torch.empty_like(x_2d) if emit_y1 else x_2d
            y2_2d = torch.empty_like(x_2d) if emit_y2 else x_2d
            y3_2d = torch.empty_like(x_2d) if emit_y3 else x_2d
            if n_rows > 0:
                dev_idx = x_2d.device.index if x_2d.is_cuda and x_2d.device.index is not None else -1
                aligned_h = hidden % 8 == 0
                rows_per_cta = _FWD_ROWS_PER_CTA if n_rows >= _FWD_MULTI_ROW_MIN_ROWS else 1
                n_ctas = triton.cdiv(n_rows, rows_per_cta)
                ptr_align = (
                    (
                        x_2d.data_ptr()
                        | rstd_1d.data_ptr()
                        | w1_c.data_ptr()
                        | w2_c.data_ptr()
                        | r_scale_c.data_ptr()
                        | r_root_c.data_ptr()
                        | y1_2d.data_ptr()
                        | y2_2d.data_ptr()
                        | y3_2d.data_ptr()
                    )
                    & 15
                ) | ((n_rows | hidden | rows_per_cta) >> 31)
                runtime_args = (
                    x_2d,
                    rstd_1d,
                    w1_c,
                    w2_c,
                    r_scale_c,
                    r_root_c,
                    y1_2d,
                    y2_2d,
                    y3_2d,
                    n_rows,
                    hidden,
                    rows_per_cta,
                )
                if _uses_split_tile(hidden):
                    even_1 = (hidden - _SPLIT_BLOCK_0) == _SPLIT_BLOCK_1
                    cache_key = (
                        "g4_sel_rms_split",
                        dev_idx,
                        x_2d.dtype,
                        rstd_1d.dtype,
                        w1_c.dtype,
                        w2_c.dtype,
                        r_scale_c.dtype,
                        r_root_c.dtype,
                        emit_y1,
                        emit_y2,
                        emit_y3,
                        has_router,
                        aligned_h,
                        even_1,
                    )
                    if not try_direct_launch(
                        _selective_rms_scale_split_fwd_kernel,
                        n_ctas,
                        1,
                        1,
                        cache_key,
                        dev_idx,
                        ptr_align,
                        runtime_args,
                    ):
                        launch_triton_kernel(
                            _selective_rms_scale_split_fwd_kernel,
                            (n_ctas,),
                            cache_key,
                            dev_idx,
                            ptr_align,
                            runtime_args,
                            {
                                "EMIT_Y1": emit_y1,
                                "EMIT_Y2": emit_y2,
                                "EMIT_Y3": emit_y3,
                                "HAS_ROUTER_SCALE": has_router,
                                "ALIGNED_H": aligned_h,
                                "EVEN_1": even_1,
                                "BLOCK_0": _SPLIT_BLOCK_0,
                                "BLOCK_1": _SPLIT_BLOCK_1,
                                "num_warps": _NORM_WARPS,
                            },
                        )
                else:
                    block_h = max(128, triton.next_power_of_2(hidden))
                    cache_key = (
                        "g4_sel_rms",
                        dev_idx,
                        x_2d.dtype,
                        rstd_1d.dtype,
                        w1_c.dtype,
                        w2_c.dtype,
                        r_scale_c.dtype,
                        r_root_c.dtype,
                        emit_y1,
                        emit_y2,
                        emit_y3,
                        has_router,
                        aligned_h,
                        block_h,
                    )
                    if not try_direct_launch(
                        _selective_rms_scale_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
                    ):
                        launch_triton_kernel(
                            _selective_rms_scale_fwd_kernel,
                            (n_ctas,),
                            cache_key,
                            dev_idx,
                            ptr_align,
                            runtime_args,
                            {
                                "EMIT_Y1": emit_y1,
                                "EMIT_Y2": emit_y2,
                                "EMIT_Y3": emit_y3,
                                "HAS_ROUTER_SCALE": has_router,
                                "ALIGNED_H": aligned_h,
                                "BLOCK_H": block_h,
                                "num_warps": _NORM_WARPS,
                            },
                        )
        else:
            y1_2d = y2_2d = y3_2d = x_2d

        stub_base = x_c.new_empty(1) if (not need_y1 or not need_y2 or not need_y3) else None

        if not need_y1:
            out1 = stub_base.expand(orig_shape)
        elif saved_y1 is not None:
            y1_d = saved_y1.detach()
            if cur_stream is not None and y1_d.is_cuda:
                y1_d.record_stream(cur_stream)
            out1 = y1_d.view_as(y1_d)
        else:
            out1 = y1_2d.view(orig_shape)

        if not need_y2:
            out2 = stub_base.expand(orig_shape)
        elif saved_y2 is not None:
            y2_d = saved_y2.detach()
            if cur_stream is not None and y2_d.is_cuda:
                y2_d.record_stream(cur_stream)
            out2 = y2_d.view_as(y2_d)
        else:
            out2 = y2_2d.view(orig_shape)

        if not need_y3:
            out3 = stub_base.expand(orig_shape)
        elif saved_y3 is not None:
            y3_d = saved_y3.detach()
            if cur_stream is not None and y3_d.is_cuda:
                y3_d.record_stream(cur_stream)
            out3 = y3_d.view_as(y3_d)
        else:
            out3 = y3_2d.view(orig_shape)

        res_skip = x_c.view(orig_shape)
        if not ctx.needs_input_grad[0]:
            ctx.mark_non_differentiable(res_skip)
        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(
                x_2d, rstd_1d, w1_c, w2_c, r_scale_c if has_router else None, r_root_c if has_router else None
            )
            ctx.orig_shape = orig_shape
            ctx.has_router = has_router
        return out1, out2, out3, res_skip

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        dy1: torch.Tensor | None,
        dy2: torch.Tensor | None,
        dy3: torch.Tensor | None,
        dy_res: torch.Tensor | None,
    ):
        dx, dw1, dw2, dr, *_ = _TripleRMSNorm.backward(ctx, dy1, dy2, dy3, dy_res)
        return dx, dw1, dw2, dr, None, None, None, None, None, None, None, None


def replay_triple_rmsnorm(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    saved_rstd: torch.Tensor,
    *,
    router_scale: torch.Tensor | None = None,
    router_root_size: torch.Tensor | float | int | None = None,
    saved_y1: torch.Tensor | None = None,
    saved_y2: torch.Tensor | None = None,
    saved_y3: torch.Tensor | None = None,
    need_y1: bool = True,
    need_y2: bool = True,
    need_y3: bool = True,
    return_residual: bool = False,
) -> tuple[torch.Tensor, ...]:
    """2-tier Pass-2 replay for :func:`triple_rmsnorm`."""
    has_router = router_scale is not None and router_root_size is not None
    resolved_root = _resolve_scalar_tensor(router_root_size, x.dtype, x.device) if has_router else None
    y1, y2, y3, res_skip = _ReplayTripleRMSNorm.apply(
        x,
        w1,
        w2,
        router_scale,
        resolved_root,
        saved_rstd,
        saved_y1,
        saved_y2,
        saved_y3,
        need_y1,
        need_y2,
        need_y3,
    )
    return (y1, y2, y3, res_skip) if return_residual else (y1, y2, y3)


def post_attn_norm_res_add_with_rstd(
    o: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass-1 0-ULP no-grad ``residual + RMSNorm(o, w_post)`` returning ``(r_mid, rstd_1d)``."""
    orig_shape = o.shape
    hidden = orig_shape[-1]
    n_rows = o.numel() // hidden
    o_2d = o.contiguous().view(n_rows, hidden)
    w_c = w_post.contiguous()
    h_post_2d, rstd = torch.ops.aten._fused_rms_norm(o_2d, (hidden,), w_c, eps)
    r_mid = residual + h_post_2d.view(orig_shape)
    return r_mid, rstd.reshape(n_rows)


class _ReplayPostAttnNormResAdd(torch.autograd.Function):
    """Zero-kernel Pass-2 replay for ``residual + post_attention_layernorm(o)`` with persistent backward."""

    @staticmethod
    def forward(
        ctx,
        o_stub: torch.Tensor,
        residual: torch.Tensor,
        w_post: torch.Tensor,
        saved_o: torch.Tensor,
        saved_r_mid: torch.Tensor,
        saved_rstd: torch.Tensor,
    ) -> torch.Tensor:
        del o_stub
        o_d = saved_o.detach()
        r_mid_d = saved_r_mid.detach()
        rstd_d = saved_rstd.detach()
        if o_d.is_cuda:
            cur_stream = torch.cuda.current_stream(o_d.device)
            o_d.record_stream(cur_stream)
            r_mid_d.record_stream(cur_stream)
            rstd_d.record_stream(cur_stream)
        orig_shape = r_mid_d.shape
        hidden = orig_shape[-1]
        n_rows = r_mid_d.numel() // hidden
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
            o_2d = o_d.contiguous().view(n_rows, hidden)
            rstd_1d = rstd_d.contiguous().reshape(n_rows)
            w_c = w_post.contiguous()
            ctx.save_for_backward(o_2d, rstd_1d, w_c)
            ctx.orig_shape = orig_shape
        return r_mid_d.view_as(r_mid_d)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_o, need_res, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        d_res = grad_out if need_res else None
        if not (need_o or need_w):
            return None, d_res, None, None, None, None
        o_2d, rstd_1d, w_c = ctx.saved_tensors
        n_rows, hidden = o_2d.shape
        if n_rows == 0:
            d_o = torch.empty(ctx.orig_shape, dtype=o_2d.dtype, device=o_2d.device) if need_o else None
            d_w = torch.zeros_like(w_c) if need_w else None
            return d_o, d_res, d_w, None, None, None
        dy_2d = grad_out.to(o_2d.dtype).contiguous().view(n_rows, hidden)
        do_2d = torch.empty_like(o_2d) if need_o else o_2d
        if o_2d.is_cuda:
            dev_idx = o_2d.device.index if o_2d.device.index is not None else torch.cuda.current_device()
            sm_count = device_sm_count(dev_idx)
        else:
            dev_idx = -1
            sm_count = 1
        use_split = _uses_split_tile(hidden)
        cta_cap = sm_count * 2 if (use_split and n_rows >= 4096) else sm_count
        min_rows = 8 if n_rows <= 4096 else 16
        n_ctas = min(cta_cap, max(1, triton.cdiv(n_rows, min_rows)))
        rows_per_cta = triton.cdiv(n_rows, n_ctas)
        n_ctas = triton.cdiv(n_rows, rows_per_cta)
        dw_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=o_2d.device) if need_w else o_2d
        aligned_h = hidden % 8 == 0
        ptr_align = (
            (
                o_2d.data_ptr()
                | rstd_1d.data_ptr()
                | w_c.data_ptr()
                | dy_2d.data_ptr()
                | do_2d.data_ptr()
                | dw_part.data_ptr()
            )
            & 15
        ) | ((n_rows | hidden | rows_per_cta) >> 31)
        runtime_args = (o_2d, rstd_1d, w_c, dy_2d, do_2d, dw_part, n_rows, hidden, rows_per_cta)
        if use_split:
            even_1 = (hidden - _SPLIT_BLOCK_0) == _SPLIT_BLOCK_1
            cache_key = (
                "g4_post_attn_bwd_split",
                dev_idx,
                o_2d.dtype,
                rstd_1d.dtype,
                w_c.dtype,
                dy_2d.dtype,
                dw_part.dtype,
                need_o,
                need_w,
                aligned_h,
                even_1,
            )
            if not try_direct_launch(
                _post_attn_norm_res_add_bwd_split_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _post_attn_norm_res_add_bwd_split_kernel,
                    (n_ctas,),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {
                        "NEEDS_DO": need_o,
                        "NEEDS_DW": need_w,
                        "ALIGNED_H": aligned_h,
                        "EVEN_1": even_1,
                        "BLOCK_0": _SPLIT_BLOCK_0,
                        "BLOCK_1": _SPLIT_BLOCK_1,
                        "num_warps": _NORM_WARPS,
                    },
                )
        else:
            block_h = max(128, triton.next_power_of_2(hidden))
            cache_key = (
                "g4_post_attn_bwd",
                dev_idx,
                o_2d.dtype,
                rstd_1d.dtype,
                w_c.dtype,
                dy_2d.dtype,
                dw_part.dtype,
                need_o,
                need_w,
                aligned_h,
                block_h,
            )
            if not try_direct_launch(
                _post_attn_norm_res_add_bwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _post_attn_norm_res_add_bwd_kernel,
                    (n_ctas,),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {
                        "NEEDS_DO": need_o,
                        "NEEDS_DW": need_w,
                        "ALIGNED_H": aligned_h,
                        "BLOCK_H": block_h,
                        "num_warps": _NORM_WARPS,
                    },
                )
        d_w = None
        if need_w:
            d_w = torch.empty_like(w_c)
            _reduce_single_partial(dw_part, d_w, n_ctas, hidden, dev_idx)
        return (do_2d.view(ctx.orig_shape) if need_o else None), d_res, d_w, None, None, None


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta", "eps_post", "eps_triple"])
def _post_attn_triple_rms_fwd_kernel(
    o_ptr,
    res_ptr,
    w_post_ptr,
    w_pre1_ptr,
    w_pre2_ptr,
    r_scale_ptr,
    r_root_ptr,
    r_mid_ptr,
    y1_ptr,
    y2_ptr,
    y3_ptr,
    rstd_post_ptr,
    rstd_triple_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    eps_post,
    eps_triple,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fuse Pass-1 ``post_attention_layernorm(o) + residual`` and ``triple_rmsnorm(r_mid)`` into one HBM pass."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    inv_h = 1.0 / hidden.to(tl.float32)
    out_ty = y1_ptr.dtype.element_ty
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_pre1 = tl.load(w_pre1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_pre2 = tl.load(w_pre2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    r_scale = tl.load(r_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    r_root = tl.load(r_root_ptr).to(tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        o_val = tl.load(o_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd_post = 1.0 / tl.sqrt(tl.sum(o_val * o_val, axis=0) * inv_h + eps_post)
        tl.store(rstd_post_ptr + row, rstd_post)
        h_post = (o_val * rstd_post * w_post).to(out_ty)
        res_val = tl.load(res_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        r_mid_q = (res_val + h_post.to(tl.float32)).to(out_ty)
        tl.store(r_mid_ptr + base + cols, r_mid_q, mask=mask, eviction_policy="evict_first")
        x = r_mid_q.to(tl.float32)
        rstd_t = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) * inv_h + eps_triple)
        tl.store(rstd_triple_ptr + row, rstd_t)
        xh = x * rstd_t
        tl.store(y1_ptr + base + cols, (xh * w_pre1).to(out_ty), mask=mask)
        tl.store(y2_ptr + base + cols, (xh * w_pre2).to(out_ty), mask=mask)
        xh_q = xh.to(out_ty)
        step1 = (xh_q.to(tl.float32) * r_scale).to(out_ty)
        tl.store(y3_ptr + base + cols, (step1.to(tl.float32) * r_root).to(out_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta", "eps_post", "eps_triple"])
def _post_attn_triple_rms_split_fwd_kernel(
    o_ptr,
    res_ptr,
    w_post_ptr,
    w_pre1_ptr,
    w_pre2_ptr,
    r_scale_ptr,
    r_root_ptr,
    r_mid_ptr,
    y1_ptr,
    y2_ptr,
    y3_ptr,
    rstd_post_ptr,
    rstd_triple_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    eps_post,
    eps_triple,
    ALIGNED_H: tl.constexpr,
    EVEN_1: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
):
    """Split-tile (``2048 + 1024``) Pass-1 fused ``post_attn_norm_res_add + triple_rmsnorm`` with hoisted weights."""
    pid = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, BLOCK_0)
    cols1 = tl.arange(0, BLOCK_1)
    rem = hidden - BLOCK_0
    if not EVEN_1:
        mask1 = cols1 < rem
    inv_h = 1.0 / hidden.to(tl.float32)
    out_ty = y1_ptr.dtype.element_ty
    r_root = tl.load(r_root_ptr).to(tl.float32)
    w_post_0_raw = tl.load(w_post_ptr + cols0)
    w_post_1_raw = (
        tl.load(w_post_ptr + BLOCK_0 + cols1)
        if EVEN_1
        else tl.load(w_post_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0)
    )

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        o0 = tl.load(o_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        o1 = (
            tl.load(o_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
            if EVEN_1
            else tl.load(o_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        )
        rstd_post = 1.0 / tl.sqrt((tl.sum(o0 * o0, axis=0) + tl.sum(o1 * o1, axis=0)) * inv_h + eps_post)
        tl.store(rstd_post_ptr + row, rstd_post)
        hp0 = (o0 * rstd_post * w_post_0_raw.to(tl.float32)).to(out_ty)
        hp1 = (o1 * rstd_post * w_post_1_raw.to(tl.float32)).to(out_ty)

        res0 = tl.load(res_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        res1 = (
            tl.load(res_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
            if EVEN_1
            else tl.load(res_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        )
        rm0 = (res0 + hp0.to(tl.float32)).to(out_ty)
        rm1 = (res1 + hp1.to(tl.float32)).to(out_ty)
        tl.store(r_mid_ptr + base + cols0, rm0, eviction_policy="evict_first")
        if EVEN_1:
            tl.store(r_mid_ptr + base + BLOCK_0 + cols1, rm1, eviction_policy="evict_first")
        else:
            tl.store(r_mid_ptr + base + BLOCK_0 + cols1, rm1, mask=mask1, eviction_policy="evict_first")

        x0 = rm0.to(tl.float32)
        x1 = rm1.to(tl.float32)
        rstd_t = 1.0 / tl.sqrt((tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) * inv_h + eps_triple)
        tl.store(rstd_triple_ptr + row, rstd_t)
        xh0 = x0 * rstd_t
        xh1 = x1 * rstd_t
        w_pre1_0 = tl.load(w_pre1_ptr + cols0).to(tl.float32)
        tl.store(y1_ptr + base + cols0, (xh0 * w_pre1_0).to(out_ty))
        w_pre2_0 = tl.load(w_pre2_ptr + cols0).to(tl.float32)
        tl.store(y2_ptr + base + cols0, (xh0 * w_pre2_0).to(out_ty))
        rs_0 = tl.load(r_scale_ptr + cols0).to(tl.float32)
        y3_0 = ((xh0.to(out_ty).to(tl.float32) * rs_0).to(out_ty).to(tl.float32) * r_root).to(out_ty)
        tl.store(y3_ptr + base + cols0, y3_0)
        if EVEN_1:
            w_pre1_1 = tl.load(w_pre1_ptr + BLOCK_0 + cols1).to(tl.float32)
            tl.store(y1_ptr + base + BLOCK_0 + cols1, (xh1 * w_pre1_1).to(out_ty))
            w_pre2_1 = tl.load(w_pre2_ptr + BLOCK_0 + cols1).to(tl.float32)
            tl.store(y2_ptr + base + BLOCK_0 + cols1, (xh1 * w_pre2_1).to(out_ty))
            rs_1 = tl.load(r_scale_ptr + BLOCK_0 + cols1).to(tl.float32)
            y3_1 = ((xh1.to(out_ty).to(tl.float32) * rs_1).to(out_ty).to(tl.float32) * r_root).to(out_ty)
            tl.store(y3_ptr + base + BLOCK_0 + cols1, y3_1)
        else:
            w_pre1_1 = tl.load(w_pre1_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
            tl.store(y1_ptr + base + BLOCK_0 + cols1, (xh1 * w_pre1_1).to(out_ty), mask=mask1)
            w_pre2_1 = tl.load(w_pre2_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
            tl.store(y2_ptr + base + BLOCK_0 + cols1, (xh1 * w_pre2_1).to(out_ty), mask=mask1)
            rs_1 = tl.load(r_scale_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
            y3_1 = ((xh1.to(out_ty).to(tl.float32) * rs_1).to(out_ty).to(tl.float32) * r_root).to(out_ty)
            tl.store(y3_ptr + base + BLOCK_0 + cols1, y3_1, mask=mask1)


def fused_post_attn_triple_rmsnorm_with_rstd(
    o: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre1: torch.Tensor,
    w_pre2: torch.Tensor,
    eps_triple: float,
    *,
    router_scale: torch.Tensor,
    router_root_size: torch.Tensor | float | int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pass-1 no-grad fused ``post_attention_layernorm(o) + residual`` + ``triple_rmsnorm(r_mid)`` in one kernel launch,
    returning ``(r_mid, mlp_in, moe_in, router_scaled, rstd_post, rstd_triple)``."""
    orig_shape = o.shape
    hidden = orig_shape[-1]
    n_rows = o.numel() // hidden if hidden > 0 else 0
    if not o.is_cuda or not residual.is_cuda or n_rows == 0 or hidden <= 0 or hidden > _MAX_NORM_BLOCK_H:
        r_mid, rstd_post = post_attn_norm_res_add_with_rstd(o, residual, w_post, eps_post)
        y1, y2, y3, rstd_t = triple_rmsnorm_with_rstd(
            r_mid, w_pre1, w_pre2, eps_triple, router_scale=router_scale, router_root_size=router_root_size
        )
        return r_mid, y1, y2, y3, rstd_post, rstd_t

    o_2d = o.contiguous().view(n_rows, hidden)
    res_2d = residual.contiguous().view(n_rows, hidden)
    w_post_c = w_post.contiguous()
    w_pre1_c = w_pre1.contiguous()
    w_pre2_c = w_pre2.contiguous()
    r_scale_c = router_scale.contiguous()
    r_root_c = _resolve_scalar_tensor(router_root_size, o_2d.dtype, o_2d.device)
    if r_root_c is None:
        r_mid, rstd_post = post_attn_norm_res_add_with_rstd(o, residual, w_post, eps_post)
        y1, y2, y3, rstd_t = triple_rmsnorm_with_rstd(
            r_mid, w_pre1, w_pre2, eps_triple, router_scale=router_scale, router_root_size=router_root_size
        )
        return r_mid, y1, y2, y3, rstd_post, rstd_t

    r_mid_2d = torch.empty_like(o_2d)
    y1_2d = torch.empty_like(o_2d)
    y2_2d = torch.empty_like(o_2d)
    y3_2d = torch.empty_like(o_2d)
    rstd_post = torch.empty((n_rows,), dtype=torch.float32, device=o_2d.device)
    rstd_triple = torch.empty((n_rows,), dtype=torch.float32, device=o_2d.device)

    dev_idx = o_2d.device.index if o_2d.device.index is not None else torch.cuda.current_device()
    rows_per_cta = _FWD_ROWS_PER_CTA if n_rows >= _FWD_MULTI_ROW_MIN_ROWS else 1
    n_ctas = triton.cdiv(n_rows, rows_per_cta)
    aligned_h = (hidden & 7) == 0
    eps_p = float(eps_post)
    eps_t = float(eps_triple)
    ptr_align = (
        (
            o_2d.data_ptr()
            | res_2d.data_ptr()
            | w_post_c.data_ptr()
            | w_pre1_c.data_ptr()
            | w_pre2_c.data_ptr()
            | r_scale_c.data_ptr()
            | r_root_c.data_ptr()
            | r_mid_2d.data_ptr()
            | y1_2d.data_ptr()
            | y2_2d.data_ptr()
            | y3_2d.data_ptr()
            | rstd_post.data_ptr()
            | rstd_triple.data_ptr()
        )
        & 15
    ) | ((n_rows | hidden | rows_per_cta) >> 31)
    runtime_args = (
        o_2d,
        res_2d,
        w_post_c,
        w_pre1_c,
        w_pre2_c,
        r_scale_c,
        r_root_c,
        r_mid_2d,
        y1_2d,
        y2_2d,
        y3_2d,
        rstd_post,
        rstd_triple,
        n_rows,
        hidden,
        rows_per_cta,
        eps_p,
        eps_t,
    )
    if _uses_split_tile(hidden):
        even_1 = (hidden - _SPLIT_BLOCK_0) == _SPLIT_BLOCK_1
        cache_key = (
            "g4_post_attn_triple_fwd_split",
            dev_idx,
            o_2d.dtype,
            res_2d.dtype,
            w_post_c.dtype,
            w_pre1_c.dtype,
            w_pre2_c.dtype,
            r_scale_c.dtype,
            r_root_c.dtype,
            aligned_h,
            even_1,
        )
        if not try_direct_launch(
            _post_attn_triple_rms_split_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _post_attn_triple_rms_split_fwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {
                    "ALIGNED_H": aligned_h,
                    "EVEN_1": even_1,
                    "BLOCK_0": _SPLIT_BLOCK_0,
                    "BLOCK_1": _SPLIT_BLOCK_1,
                    "num_warps": _NORM_WARPS,
                },
            )
    else:
        block_h = max(64, triton.next_power_of_2(hidden))
        cache_key = (
            "g4_post_attn_triple_fwd",
            dev_idx,
            o_2d.dtype,
            res_2d.dtype,
            w_post_c.dtype,
            w_pre1_c.dtype,
            w_pre2_c.dtype,
            r_scale_c.dtype,
            r_root_c.dtype,
            aligned_h,
            block_h,
        )
        if not try_direct_launch(
            _post_attn_triple_rms_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _post_attn_triple_rms_fwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {
                    "ALIGNED_H": aligned_h,
                    "BLOCK_H": block_h,
                    "num_warps": _NORM_WARPS,
                },
            )
    return (
        r_mid_2d.view(orig_shape),
        y1_2d.view(orig_shape),
        y2_2d.view(orig_shape),
        y3_2d.view(orig_shape),
        rstd_post,
        rstd_triple,
    )


def replay_post_attn_norm_res_add(
    o_stub: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    saved_o: torch.Tensor,
    saved_r_mid: torch.Tensor,
    saved_rstd: torch.Tensor,
) -> torch.Tensor:
    """Zero-kernel Pass-2 replay of ``residual + post_attention_layernorm(o)``."""
    return _ReplayPostAttnNormResAdd.apply(o_stub, residual, w_post, saved_o, saved_r_mid, saved_rstd)


def _launch_post_attn_triple_bwd(
    o_2d: torch.Tensor,
    r_mid_2d: torch.Tensor,
    rstd_post: torch.Tensor,
    rstd_triple: torch.Tensor,
    w_post_c: torch.Tensor,
    w1_c: torch.Tensor,
    w2_c: torch.Tensor,
    r_scale_c: torch.Tensor,
    r_root_c: torch.Tensor,
    dy_rmid: torch.Tensor | None,
    dy1: torch.Tensor | None,
    dy2: torch.Tensor | None,
    dy3: torch.Tensor | None,
    *,
    needs_do: bool,
    needs_dres: bool,
    needs_dwp: bool,
    needs_dw1: bool,
    needs_dw2: bool,
    needs_dr: bool,
    orig_shape: torch.Size,
):
    n_rows, hidden = o_2d.shape
    device = o_2d.device
    do_2d = torch.empty_like(o_2d) if needs_do else o_2d
    dres_2d = torch.empty_like(o_2d) if needs_dres else o_2d
    dwp_out = torch.empty_like(w_post_c) if needs_dwp else None
    dw1_out = torch.empty_like(w1_c) if needs_dw1 else None
    dw2_out = torch.empty_like(w2_c) if needs_dw2 else None
    dr_out = torch.empty_like(r_scale_c) if needs_dr else None
    if n_rows == 0:
        if dwp_out is not None:
            dwp_out.zero_()
        if dw1_out is not None:
            dw1_out.zero_()
        if dw2_out is not None:
            dw2_out.zero_()
        if dr_out is not None:
            dr_out.zero_()
        return (
            do_2d.view(orig_shape) if needs_do else None,
            dres_2d.view(orig_shape) if needs_dres else None,
            dwp_out,
            dw1_out,
            dw2_out,
            dr_out,
        )

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    use_split = _uses_split_tile(hidden)
    sm_count = device_sm_count(dev_idx)
    bwd_split_warps = 16 if (use_split and n_rows >= 4096) else 8
    cta_cap = sm_count
    min_rows = 8 if n_rows <= 4096 else 16
    n_ctas = max(1, min(cta_cap, triton.cdiv(n_rows, min_rows)))
    rows_per_cta = triton.cdiv(n_rows, n_ctas)
    n_ctas = triton.cdiv(n_rows, rows_per_cta)

    dwp_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=device) if needs_dwp else o_2d
    dw1_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=device) if needs_dw1 else o_2d
    dw2_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=device) if needs_dw2 else o_2d
    dr_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=device) if needs_dr else o_2d

    has_dy_rmid = dy_rmid is not None
    has_dy1 = dy1 is not None
    has_dy2 = dy2 is not None
    has_dy3 = dy3 is not None
    dy_rmid_2d = dy_rmid.to(o_2d.dtype).contiguous().view(n_rows, hidden) if has_dy_rmid else o_2d
    dy1_2d = dy1.to(o_2d.dtype).contiguous().view(n_rows, hidden) if has_dy1 else o_2d
    dy2_2d = dy2.to(o_2d.dtype).contiguous().view(n_rows, hidden) if has_dy2 else o_2d
    dy3_2d = dy3.to(o_2d.dtype).contiguous().view(n_rows, hidden) if has_dy3 else o_2d

    aligned_h = (hidden & 7) == 0
    ptr_align = (
        (
            o_2d.data_ptr()
            | r_mid_2d.data_ptr()
            | rstd_post.data_ptr()
            | rstd_triple.data_ptr()
            | w_post_c.data_ptr()
            | w1_c.data_ptr()
            | w2_c.data_ptr()
            | r_scale_c.data_ptr()
            | r_root_c.data_ptr()
            | dy_rmid_2d.data_ptr()
            | dy1_2d.data_ptr()
            | dy2_2d.data_ptr()
            | dy3_2d.data_ptr()
            | do_2d.data_ptr()
            | dres_2d.data_ptr()
            | dwp_part.data_ptr()
            | dw1_part.data_ptr()
            | dw2_part.data_ptr()
            | dr_part.data_ptr()
        )
        & 15
    ) | ((n_rows | hidden | rows_per_cta) >> 31)
    runtime_args = (
        o_2d,
        r_mid_2d,
        rstd_post,
        rstd_triple,
        w_post_c,
        w1_c,
        w2_c,
        r_scale_c,
        r_root_c,
        dy_rmid_2d,
        dy1_2d,
        dy2_2d,
        dy3_2d,
        do_2d,
        dres_2d,
        dwp_part,
        dw1_part,
        dw2_part,
        dr_part,
        n_rows,
        hidden,
        rows_per_cta,
    )
    if use_split:
        even_1 = (hidden - _SPLIT_BLOCK_0) == _SPLIT_BLOCK_1
        cache_key = (
            "g4_post_attn_triple_bwd_split",
            dev_idx,
            o_2d.dtype,
            w_post_c.dtype,
            w1_c.dtype,
            w2_c.dtype,
            r_scale_c.dtype,
            r_root_c.dtype,
            has_dy_rmid,
            has_dy1,
            has_dy2,
            has_dy3,
            needs_do,
            needs_dres,
            needs_dwp,
            needs_dw1,
            needs_dw2,
            needs_dr,
            aligned_h,
            even_1,
            bwd_split_warps,
        )
        if not try_direct_launch(
            _post_attn_triple_rmsnorm_bwd_split_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _post_attn_triple_rmsnorm_bwd_split_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {
                    "HAS_DY_RMID": has_dy_rmid,
                    "HAS_DY1": has_dy1,
                    "HAS_DY2": has_dy2,
                    "HAS_DY3": has_dy3,
                    "NEEDS_DO": needs_do,
                    "NEEDS_DRES": needs_dres,
                    "NEEDS_DWP": needs_dwp,
                    "NEEDS_DW1": needs_dw1,
                    "NEEDS_DW2": needs_dw2,
                    "NEEDS_DR": needs_dr,
                    "ALIGNED_H": aligned_h,
                    "EVEN_1": even_1,
                    "BLOCK_0": _SPLIT_BLOCK_0,
                    "BLOCK_1": _SPLIT_BLOCK_1,
                    "num_warps": bwd_split_warps,
                },
            )
    else:
        block_h = max(64, triton.next_power_of_2(hidden))
        bwd_warps = 4 if block_h <= 1024 else 8
        cache_key = (
            "g4_post_attn_triple_bwd",
            dev_idx,
            o_2d.dtype,
            w_post_c.dtype,
            w1_c.dtype,
            w2_c.dtype,
            r_scale_c.dtype,
            r_root_c.dtype,
            has_dy_rmid,
            has_dy1,
            has_dy2,
            has_dy3,
            needs_do,
            needs_dres,
            needs_dwp,
            needs_dw1,
            needs_dw2,
            needs_dr,
            aligned_h,
            block_h,
            bwd_warps,
        )
        if not try_direct_launch(
            _post_attn_triple_rmsnorm_bwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _post_attn_triple_rmsnorm_bwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {
                    "HAS_DY_RMID": has_dy_rmid,
                    "HAS_DY1": has_dy1,
                    "HAS_DY2": has_dy2,
                    "HAS_DY3": has_dy3,
                    "NEEDS_DO": needs_do,
                    "NEEDS_DRES": needs_dres,
                    "NEEDS_DWP": needs_dwp,
                    "NEEDS_DW1": needs_dw1,
                    "NEEDS_DW2": needs_dw2,
                    "NEEDS_DR": needs_dr,
                    "ALIGNED_H": aligned_h,
                    "BLOCK_H": block_h,
                    "num_warps": bwd_warps,
                },
            )

    if needs_dwp or needs_dw1 or needs_dw2 or needs_dr:
        dwp_arg = dwp_out if dwp_out is not None else w_post_c
        dw1_arg = dw1_out if dw1_out is not None else w1_c
        dw2_arg = dw2_out if dw2_out is not None else w2_c
        dr_arg = dr_out if dr_out is not None else r_scale_c
        red_gx = triton.cdiv(hidden, _REDUCE_BLOCK_H)
        red_align = (
            (
                dwp_part.data_ptr()
                | dw1_part.data_ptr()
                | dw2_part.data_ptr()
                | dr_part.data_ptr()
                | dwp_arg.data_ptr()
                | dw1_arg.data_ptr()
                | dw2_arg.data_ptr()
                | dr_arg.data_ptr()
            )
            & 15
        ) | ((n_ctas | hidden) >> 31)
        red_key = (
            "g4_reduce_4_partials",
            dev_idx,
            dwp_arg.dtype,
            dw1_arg.dtype,
            dw2_arg.dtype,
            dr_arg.dtype,
            needs_dwp,
            needs_dw1,
            needs_dw2,
            needs_dr,
        )
        red_args = (dwp_part, dw1_part, dw2_part, dr_part, dwp_arg, dw1_arg, dw2_arg, dr_arg, n_ctas, hidden)
        if not try_direct_launch(_reduce_4_partials_kernel, red_gx, 1, 1, red_key, dev_idx, red_align, red_args):
            launch_triton_kernel(
                _reduce_4_partials_kernel,
                (red_gx,),
                red_key,
                dev_idx,
                red_align,
                red_args,
                {
                    "NEEDS_DW0": needs_dwp,
                    "NEEDS_DW1": needs_dw1,
                    "NEEDS_DW2": needs_dw2,
                    "NEEDS_DW3": needs_dr,
                    "BLOCK_C": _REDUCE_BLOCK_H,
                    "num_warps": _REDUCE_WARPS,
                },
            )
    return (
        do_2d.view(orig_shape) if needs_do else None,
        dres_2d.view(orig_shape) if needs_dres else None,
        dwp_out,
        dw1_out,
        dw2_out,
        dr_out,
    )


class _FusedPostAttnTripleRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        o: torch.Tensor,
        residual: torch.Tensor,
        w_post: torch.Tensor,
        w_pre1: torch.Tensor,
        w_pre2: torch.Tensor,
        r_scale: torch.Tensor,
        r_root: torch.Tensor,
        eps_post: float,
        eps_triple: float,
        rstd_slot: dict[str, torch.Tensor] | None = None,
    ):
        o_c = o.contiguous()
        res_c = residual.contiguous()
        w_post_c = w_post.contiguous()
        w_pre1_c = w_pre1.contiguous()
        w_pre2_c = w_pre2.contiguous()
        r_scale_c = r_scale.contiguous()
        r_mid, y1, y2, y3, rstd_post, rstd_triple = fused_post_attn_triple_rmsnorm_with_rstd(
            o_c,
            res_c,
            w_post_c,
            eps_post,
            w_pre1_c,
            w_pre2_c,
            eps_triple,
            router_scale=r_scale_c,
            router_root_size=r_root,
        )
        if rstd_slot is not None:
            rstd_slot["rstd"] = rstd_triple.detach()
        orig_shape = o_c.shape
        hidden = orig_shape[-1]
        n_rows = o_c.numel() // hidden if hidden > 0 else 0
        ctx.orig_shape = orig_shape
        if any(ctx.needs_input_grad[:6]):
            ctx.save_for_backward(
                o_c.view(n_rows, hidden),
                r_mid.view(n_rows, hidden),
                rstd_post,
                rstd_triple,
                w_post_c,
                w_pre1_c,
                w_pre2_c,
                r_scale_c,
                r_root,
            )
        return r_mid, y1, y2, y3

    @staticmethod
    @once_differentiable
    def backward(ctx, dy_rmid, dy1, dy2, dy3):
        if not any(ctx.needs_input_grad[:6]):
            return (None,) * 10
        o_2d, r_mid_2d, rstd_post, rstd_triple, w_post_c, w1_c, w2_c, r_scale_c, r_root_c = ctx.saved_tensors
        do, dres, dwp, dw1, dw2, dr = _launch_post_attn_triple_bwd(
            o_2d,
            r_mid_2d,
            rstd_post,
            rstd_triple,
            w_post_c,
            w1_c,
            w2_c,
            r_scale_c,
            r_root_c,
            dy_rmid,
            dy1,
            dy2,
            dy3,
            needs_do=ctx.needs_input_grad[0],
            needs_dres=ctx.needs_input_grad[1],
            needs_dwp=ctx.needs_input_grad[2],
            needs_dw1=ctx.needs_input_grad[3],
            needs_dw2=ctx.needs_input_grad[4],
            needs_dr=ctx.needs_input_grad[5],
            orig_shape=ctx.orig_shape,
        )
        return do, dres, dwp, dw1, dw2, dr, None, None, None, None


def fused_post_attn_triple_rmsnorm(
    o: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre1: torch.Tensor,
    w_pre2: torch.Tensor,
    eps_triple: float,
    *,
    router_scale: torch.Tensor,
    router_root_size: torch.Tensor | float | int,
    rstd_slot: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Autograd fused ``r_mid = residual + RMSNorm(o, w_post)`` + ``triple_rmsnorm(r_mid)`` in one forward launch and
    one backward launch (+ 1-warp 4-way partial reduction)."""
    if not torch.is_grad_enabled():
        r_mid, y1, y2, y3, _, rstd_triple = fused_post_attn_triple_rmsnorm_with_rstd(
            o,
            residual,
            w_post,
            eps_post,
            w_pre1,
            w_pre2,
            eps_triple,
            router_scale=router_scale,
            router_root_size=router_root_size,
        )
        if rstd_slot is not None:
            rstd_slot["rstd"] = rstd_triple.detach()
        return r_mid, y1, y2, y3
    r_root_c = _resolve_scalar_tensor(router_root_size, o.dtype, o.device)
    if (
        not o.is_cuda
        or not residual.is_cuda
        or residual.dtype != o.dtype
        or residual.shape != o.shape
        or r_root_c is None
        or o.shape[-1] <= 0
        or o.shape[-1] > _MAX_NORM_BLOCK_H
    ):
        r_mid = residual + torch.nn.functional.rms_norm(o, (o.shape[-1],), w_post, eps_post)
        y1, y2, y3 = triple_rmsnorm(
            r_mid,
            w_pre1,
            w_pre2,
            eps_triple,
            router_scale=router_scale,
            router_root_size=router_root_size,
            rstd_slot=rstd_slot,
        )
        return r_mid, y1, y2, y3
    return _FusedPostAttnTripleRMSNorm.apply(
        o, residual, w_post, w_pre1, w_pre2, router_scale, r_root_c, float(eps_post), float(eps_triple), rstd_slot
    )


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
    g = tl.load(
        gate_ptr + rows[:, None] * gate_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    u = tl.load(
        up_ptr + rows[:, None] * up_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    t = _libdevice_tanh(_GELU_SQRT_2_OVER_PI * (g + _GELU_TANH_COEFF * g * g * g))
    y = 0.5 * g * (1.0 + t) * u
    tl.store(out_ptr + rows[:, None] * out_stride + cols[None, :], y, mask=mask)


@triton.jit(
    do_not_specialize=["n_rows", "width", "gate_stride", "up_stride", "dout_stride", "dgate_stride", "dup_stride"]
)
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
    g = tl.load(
        gate_ptr + rows[:, None] * gate_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    u = tl.load(
        up_ptr + rows[:, None] * up_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    dy = tl.load(
        dout_ptr + rows[:, None] * dout_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    t = _libdevice_tanh(_GELU_SQRT_2_OVER_PI * (g + _GELU_TANH_COEFF * g * g * g))
    act = 0.5 * g * (1.0 + t)
    inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (g * g))
    dact = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * inner_grad
    tl.store(dgate_ptr + rows[:, None] * dgate_stride + cols[None, :], dy * u * dact, mask=mask)
    tl.store(dup_ptr + rows[:, None] * dup_stride + cols[None, :], dy * act, mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "width",
        "gate_stride",
        "up_stride",
        "dout_stride",
        "dgate_stride",
        "dup_stride",
        "act_stride",
    ]
)
def _geglu_bwd_with_act_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    act_ptr,
    n_rows,
    width,
    gate_stride,
    up_stride,
    dout_stride,
    dgate_stride,
    dup_stride,
    act_stride,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    EVEN_W: tl.constexpr,
    WRITE_DGU: tl.constexpr,
    WRITE_ACT: tl.constexpr,
):
    """Bit-exact tanh-GELU GLU backward that optionally emits ``act = gelu(gate) * up`` in the same pass."""
    r0 = tl.program_id(0).to(tl.int64) * ROWS
    c0 = tl.program_id(1) * BLOCK_M
    rows = r0 + tl.arange(0, ROWS)
    cols = c0 + tl.arange(0, BLOCK_M)
    r_mask = rows < n_rows
    mask = r_mask[:, None] if EVEN_W else (r_mask[:, None] & (cols[None, :] < width))
    g = tl.load(
        gate_ptr + rows[:, None] * gate_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    u = tl.load(
        up_ptr + rows[:, None] * up_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    t = _libdevice_tanh(_GELU_SQRT_2_OVER_PI * (g + _GELU_TANH_COEFF * g * g * g))
    act = 0.5 * g * (1.0 + t)
    if WRITE_ACT:
        tl.store(act_ptr + rows[:, None] * act_stride + cols[None, :], act * u, mask=mask)
    if WRITE_DGU:
        dy = tl.load(
            dout_ptr + rows[:, None] * dout_stride + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (g * g))
        dact = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * inner_grad
        tl.store(dgate_ptr + rows[:, None] * dgate_stride + cols[None, :], dy * u * dact, mask=mask)
        tl.store(dup_ptr + rows[:, None] * dup_stride + cols[None, :], dy * act, mask=mask)


def geglu_packed_fwd(gate_up: torch.Tensor) -> torch.Tensor:
    """No-grad tanh-GELU GLU forward over packed ``[N, 2*M]`` (0-ULP identical to ``fused_geglu_packed``)."""
    gu_c = gate_up.contiguous()
    width = gu_c.shape[-1] // 2
    n_rows = gu_c.numel() // (2 * width) if width > 0 else 0
    out = torch.empty((*gu_c.shape[:-1], width), dtype=gu_c.dtype, device=gu_c.device)
    if n_rows > 0 and width > 0:
        gu_2d = gu_c.view(n_rows, 2 * width)
        gate_v = gu_2d[:, :width]
        up_v = gu_2d[:, width:]
        block_m, rows, even_w = _geglu_launch_shape(n_rows, width)
        gx = triton.cdiv(n_rows, rows)
        gy = triton.cdiv(width, block_m)
        dev_idx = gu_c.device.index if gu_c.is_cuda and gu_c.device.index is not None else -1
        cache_key = ("g4_geglu_fwd", dev_idx, gu_c.dtype, gu_c.dtype, block_m, even_w, rows)
        ptr_align = (gate_v.data_ptr() | up_v.data_ptr() | out.data_ptr()) & 15
        runtime_args = (gate_v, up_v, out, n_rows, width, 2 * width, 2 * width, width)
        if not try_direct_launch(_geglu_fwd_kernel, gx, gy, 1, cache_key, dev_idx, ptr_align, runtime_args):
            launch_triton_kernel(
                _geglu_fwd_kernel,
                (gx, gy),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {"BLOCK_M": block_m, "ROWS": rows, "EVEN_W": even_w, "num_warps": _GEGLU_WARPS},
            )
    return out


def geglu_packed_bwd_with_act(
    gate_up_2d: torch.Tensor,
    dout_2d: torch.Tensor | None,
    *,
    write_dgu: bool = True,
    write_act: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute ``(dgate_up, act)`` over packed ``[N, 2*M]`` in a single Triton pass for activation-dropping GeGLU+down."""
    if not (write_dgu or write_act):
        return None, None
    if write_dgu and dout_2d is None:
        raise ValueError("geglu_packed_bwd_with_act requires dout_2d when write_dgu=True")
    gu_c = gate_up_2d.contiguous()
    n_rows = gu_c.shape[0]
    width = gu_c.shape[1] // 2
    dgu = torch.empty_like(gu_c) if write_dgu else None
    act = torch.empty((n_rows, width), dtype=gu_c.dtype, device=gu_c.device) if write_act else None
    if n_rows > 0 and width > 0:
        gate_v = gu_c[:, :width]
        up_v = gu_c[:, width:]
        dout_c = dout_2d.to(gu_c.dtype).contiguous() if (write_dgu and dout_2d is not None) else gate_v
        dgate_v = dgu[:, :width] if dgu is not None else gate_v
        dup_v = dgu[:, width:] if dgu is not None else up_v
        act_v = act if act is not None else gate_v
        block_m, rows, even_w = _geglu_launch_shape(n_rows, width)
        gx = triton.cdiv(n_rows, rows)
        gy = triton.cdiv(width, block_m)
        dev_idx = gu_c.device.index if gu_c.is_cuda and gu_c.device.index is not None else -1
        cache_key = ("g4_geglu_bwd_act", dev_idx, gu_c.dtype, block_m, even_w, rows, write_dgu, write_act)
        ptr_align = (
            gate_v.data_ptr()
            | up_v.data_ptr()
            | dout_c.data_ptr()
            | dgate_v.data_ptr()
            | dup_v.data_ptr()
            | act_v.data_ptr()
        ) & 15
        runtime_args = (
            gate_v,
            up_v,
            dout_c,
            dgate_v,
            dup_v,
            act_v,
            n_rows,
            width,
            2 * width,
            2 * width,
            width,
            2 * width,
            2 * width,
            width,
        )
        if not try_direct_launch(_geglu_bwd_with_act_kernel, gx, gy, 1, cache_key, dev_idx, ptr_align, runtime_args):
            launch_triton_kernel(
                _geglu_bwd_with_act_kernel,
                (gx, gy),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {
                    "BLOCK_M": block_m,
                    "ROWS": rows,
                    "EVEN_W": even_w,
                    "WRITE_DGU": write_dgu,
                    "WRITE_ACT": write_act,
                    "num_warps": _GEGLU_WARPS,
                },
            )
    return dgu, act


def _geglu_launch_shape(n_rows: int, width: int) -> tuple[int, int, bool]:
    """Choose ``(block_m, rows, even_w)``: exact 64x16 mask-free tiles for widths like Gemma 4 ``M=2112`` (33x64)."""
    if width % _GEGLU_BLOCK_M != 0 and width % 64 == 0 and n_rows >= 64:
        return 64, 16, True
    rows = _GEGLU_MULTI_ROWS if n_rows >= _GEGLU_MULTI_MIN_ROWS else _GEGLU_ROWS
    return _GEGLU_BLOCK_M, rows, width % _GEGLU_BLOCK_M == 0


class _FusedGeGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g_c = gate.contiguous()
        u_c = up.contiguous()
        width = g_c.shape[-1]
        n_rows = g_c.numel() // width if width > 0 else 0
        out = torch.empty_like(g_c)
        if n_rows > 0 and width > 0:
            block_m, rows, even_w = _geglu_launch_shape(n_rows, width)
            gx = triton.cdiv(n_rows, rows)
            gy = triton.cdiv(width, block_m)
            dev_idx = g_c.device.index if g_c.is_cuda and g_c.device.index is not None else -1
            cache_key = ("g4_geglu_fwd", dev_idx, g_c.dtype, u_c.dtype, block_m, even_w, rows)
            ptr_align = (g_c.data_ptr() | u_c.data_ptr() | out.data_ptr()) & 15
            runtime_args = (g_c, u_c, out, n_rows, width, width, width, width)
            if not try_direct_launch(_geglu_fwd_kernel, gx, gy, 1, cache_key, dev_idx, ptr_align, runtime_args):
                launch_triton_kernel(
                    _geglu_fwd_kernel,
                    (gx, gy),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {"BLOCK_M": block_m, "ROWS": rows, "EVEN_W": even_w, "num_warps": _GEGLU_WARPS},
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
            block_m, rows, even_w = _geglu_launch_shape(n_rows, width)
            gx = triton.cdiv(n_rows, rows)
            gy = triton.cdiv(width, block_m)
            dev_idx = g_c.device.index if g_c.is_cuda and g_c.device.index is not None else -1
            cache_key = ("g4_geglu_bwd", dev_idx, g_c.dtype, u_c.dtype, block_m, even_w, rows)
            ptr_align = (g_c.data_ptr() | u_c.data_ptr() | dout_c.data_ptr() | dgate.data_ptr() | dup.data_ptr()) & 15
            runtime_args = (g_c, u_c, dout_c, dgate, dup, n_rows, width, width, width, width, width, width)
            if not try_direct_launch(_geglu_bwd_kernel, gx, gy, 1, cache_key, dev_idx, ptr_align, runtime_args):
                launch_triton_kernel(
                    _geglu_bwd_kernel,
                    (gx, gy),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {"BLOCK_M": block_m, "ROWS": rows, "EVEN_W": even_w, "num_warps": _GEGLU_WARPS},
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
            block_m, rows, even_w = _geglu_launch_shape(n_rows, width)
            gx = triton.cdiv(n_rows, rows)
            gy = triton.cdiv(width, block_m)
            dev_idx = gu_c.device.index if gu_c.is_cuda and gu_c.device.index is not None else -1
            cache_key = ("g4_geglu_fwd", dev_idx, gu_c.dtype, gu_c.dtype, block_m, even_w, rows)
            ptr_align = (gate_v.data_ptr() | up_v.data_ptr() | out.data_ptr()) & 15
            runtime_args = (gate_v, up_v, out, n_rows, width, 2 * width, 2 * width, width)
            if not try_direct_launch(_geglu_fwd_kernel, gx, gy, 1, cache_key, dev_idx, ptr_align, runtime_args):
                launch_triton_kernel(
                    _geglu_fwd_kernel,
                    (gx, gy),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {"BLOCK_M": block_m, "ROWS": rows, "EVEN_W": even_w, "num_warps": _GEGLU_WARPS},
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
            gate_v = gu_2d[:, :width]
            up_v = gu_2d[:, width:]
            dgate_v = dgu_2d[:, :width]
            dup_v = dgu_2d[:, width:]
            block_m, rows, even_w = _geglu_launch_shape(n_rows, width)
            gx = triton.cdiv(n_rows, rows)
            gy = triton.cdiv(width, block_m)
            dev_idx = gu_c.device.index if gu_c.is_cuda and gu_c.device.index is not None else -1
            cache_key = ("g4_geglu_bwd", dev_idx, gu_c.dtype, gu_c.dtype, block_m, even_w, rows)
            ptr_align = (
                gate_v.data_ptr() | up_v.data_ptr() | dout_c.data_ptr() | dgate_v.data_ptr() | dup_v.data_ptr()
            ) & 15
            runtime_args = (
                gate_v,
                up_v,
                dout_c,
                dgate_v,
                dup_v,
                n_rows,
                width,
                2 * width,
                2 * width,
                width,
                2 * width,
                2 * width,
            )
            if not try_direct_launch(_geglu_bwd_kernel, gx, gy, 1, cache_key, dev_idx, ptr_align, runtime_args):
                launch_triton_kernel(
                    _geglu_bwd_kernel,
                    (gx, gy),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {"BLOCK_M": block_m, "ROWS": rows, "EVEN_W": even_w, "num_warps": _GEGLU_WARPS},
                )
        return dgu


def fused_geglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Bit-exact ``gelu(gate, approximate='tanh') * up`` using width-matched tiles and direct Triton C-launch."""
    if (
        gate.is_cuda
        and up.is_cuda
        and type(gate) is torch.Tensor
        and type(up) is torch.Tensor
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
        and type(gate_up) is torch.Tensor
        and gate_up.ndim >= 1
        and gate_up.dtype in _SUPPORTED_DTYPES
        and gate_up.shape[-1] % 2 == 0
    ):
        return _FusedGeGLUPacked.apply(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


@triton.jit(do_not_specialize=["n_rows"])
def _router_renorm_scale_fwd_kernel(
    w_ptr,
    idx_ptr,
    scale_ptr,
    out_ptr,
    n_rows,
    ROWS: tl.constexpr,
    K: tl.constexpr,
):
    """Bit-exact ``(w / w.sum(-1, keepdim=True)) * scale[idx]`` in fp32 using ``div_rn``."""
    r0 = tl.program_id(0).to(tl.int64) * ROWS
    rows = r0 + tl.arange(0, ROWS)
    ks = tl.arange(0, K)
    rmask = rows < n_rows
    offs = rows[:, None] * K + ks[None, :]
    w = tl.load(w_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
    idx = tl.load(idx_ptr + offs, mask=rmask[:, None], other=0).to(tl.int64)
    sc = tl.load(scale_ptr + idx, mask=rmask[:, None], other=0.0).to(tl.float32)
    sum_w = tl.sum(w, axis=1)[:, None]
    out = tl.math.div_rn(w, sum_w) * sc
    tl.store(out_ptr + offs, out, mask=rmask[:, None])


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _router_renorm_scale_bwd_kernel(
    w_ptr,
    idx_ptr,
    scale_ptr,
    dout_ptr,
    dw_ptr,
    dscale_fp32_ptr,
    n_rows,
    rows_per_cta,
    NEEDS_DW: tl.constexpr,
    NEEDS_DSCALE: tl.constexpr,
    ROWS: tl.constexpr,
    K: tl.constexpr,
):
    """Fused backward for post-topk router renorm + per-expert scale with fp32 atomic accumulation for ``dscale``."""
    pid = tl.program_id(0).to(tl.int64)
    start = pid * rows_per_cta
    end = tl.minimum(start + rows_per_cta, n_rows)
    ks = tl.arange(0, K)
    r = start
    while r < end:
        rows = r + tl.arange(0, ROWS)
        rmask = rows < end
        offs = rows[:, None] * K + ks[None, :]
        w = tl.load(w_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
        idx = tl.load(idx_ptr + offs, mask=rmask[:, None], other=0).to(tl.int64)
        dy = tl.load(dout_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
        sum_w = tl.sum(w, axis=1)[:, None]
        safe_sum = tl.where(rmask[:, None], sum_w, 1.0)
        normed = tl.math.div_rn(w, safe_sum)
        if NEEDS_DW:
            sc = tl.load(scale_ptr + idx, mask=rmask[:, None], other=0.0).to(tl.float32)
            d_normed = dy * sc
            dot = tl.sum(d_normed * normed, axis=1)[:, None]
            dw = tl.math.div_rn(d_normed - dot, safe_sum)
            tl.store(dw_ptr + offs, dw, mask=rmask[:, None])
        if NEEDS_DSCALE:
            tl.atomic_add(dscale_fp32_ptr + idx, dy * normed, mask=rmask[:, None])
        r += ROWS


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta", "n_experts"])
def _router_post_proj_fwd_kernel(
    scores_ptr,
    scale_ptr,
    raw_w_ptr,
    idx_ptr,
    out_w_ptr,
    n_rows,
    rows_per_cta,
    n_experts,
    SAVE_RAW: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
):
    """Single-launch 1-warp ``softmax -> topk -> renorm * scale[idx]`` without materializing ``[T, E]`` fp32 probs."""
    pid = tl.program_id(0).to(tl.int64)
    start = pid * rows_per_cta
    end = tl.minimum(start + rows_per_cta, n_rows)
    cols = tl.arange(0, E_PAD)
    col_mask = cols < n_experts
    ks = tl.arange(0, K)
    sc_all = tl.load(scale_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    for row in range(start, end):
        x = tl.load(
            scores_ptr + row * n_experts + cols, mask=col_mask, other=-float("inf"), eviction_policy="evict_first"
        ).to(tl.float32)
        max_x = tl.max(x, axis=0)
        ex = tl.where(col_mask, tl.exp(x - max_x), 0.0)
        sum_ex = tl.sum(ex, axis=0)
        probs = tl.math.div_rn(ex, sum_ex)
        # Map NaN probabilities on valid lanes to -1.0 (> -inf padding) so top-k never picks OOB or duplicate lanes.
        work = tl.where(col_mask, tl.where(probs == probs, probs, -1.0), -float("inf"))
        raw_vec = tl.zeros((K,), dtype=tl.float32)
        sc_vec = tl.zeros((K,), dtype=tl.float32)
        idx_vec = tl.zeros((K,), dtype=tl.int64)
        for k in tl.static_range(K):
            idx_k = tl.argmax(work, axis=0, tie_break_left=True)
            max_k = tl.max(work, axis=0)
            val_k = tl.where(max_k >= 0.0, max_k, float("nan"))
            sc_k = tl.sum(tl.where(cols == idx_k, sc_all, 0.0), axis=0)
            raw_vec = tl.where(ks == k, val_k, raw_vec)
            sc_vec = tl.where(ks == k, sc_k, sc_vec)
            idx_vec = tl.where(ks == k, idx_k.to(tl.int64), idx_vec)
            work = tl.where(cols == idx_k, -float("inf"), work)
        sum_w = tl.sum(raw_vec, axis=0)
        out_vec = tl.math.div_rn(raw_vec, sum_w) * sc_vec
        offs_k = row * K + ks
        if SAVE_RAW:
            tl.store(raw_w_ptr + offs_k, raw_vec)
        tl.store(idx_ptr + offs_k, idx_vec)
        tl.store(out_w_ptr + offs_k, out_vec)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta", "n_experts"])
def _router_post_proj_bwd_kernel(
    w_ptr,
    idx_ptr,
    scale_ptr,
    dout_ptr,
    dscores_ptr,
    dscale_part_ptr,
    n_rows,
    rows_per_cta,
    n_experts,
    NEEDS_DSCORES: tl.constexpr,
    NEEDS_DSCALE: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
):
    """Atomic-free, matrix-free 1-warp backward for ``softmax -> topk -> renorm * scale[idx]``."""
    pid = tl.program_id(0).to(tl.int64)
    start = pid * rows_per_cta
    end = tl.minimum(start + rows_per_cta, n_rows)
    ks = tl.arange(0, K)
    cols = tl.arange(0, E_PAD)
    col_mask = cols < n_experts
    out_ty = dscores_ptr.dtype.element_ty
    dscale_acc = tl.zeros((E_PAD,), dtype=tl.float32)
    for row in range(start, end):
        offs_k = row * K + ks
        w = tl.load(w_ptr + offs_k).to(tl.float32)
        idx = tl.load(idx_ptr + offs_k).to(tl.int64)
        dy = tl.load(dout_ptr + offs_k).to(tl.float32)
        sum_w = tl.sum(w, axis=0)
        normed = tl.math.div_rn(w, sum_w)
        if NEEDS_DSCALE:
            ds_k_vec = dy * normed
            for k in tl.static_range(K):
                idx_k = tl.sum(tl.where(ks == k, idx, 0), axis=0)
                ds_k = tl.sum(tl.where(ks == k, ds_k_vec, 0.0), axis=0)
                dscale_acc = tl.where(cols == idx_k, dscale_acc + ds_k, dscale_acc)
        if NEEDS_DSCORES:
            sc = tl.load(scale_ptr + idx).to(tl.float32)
            d_normed = dy * sc
            dot = tl.sum(d_normed * normed, axis=0)
            w_dw = w * tl.math.div_rn(d_normed - dot, sum_w)
            d_row = tl.zeros((E_PAD,), dtype=tl.float32)
            for k in tl.static_range(K):
                idx_k = tl.sum(tl.where(ks == k, idx, 0), axis=0)
                wdw_k = tl.sum(tl.where(ks == k, w_dw, 0.0), axis=0)
                d_row = tl.where(cols == idx_k, d_row + wdw_k, d_row)
            tl.store(
                dscores_ptr + row * n_experts + cols,
                d_row.to(out_ty),
                mask=col_mask,
            )
    if NEEDS_DSCALE:
        tl.store(dscale_part_ptr + pid * n_experts + cols, dscale_acc, mask=col_mask)


def _launch_router_post_proj_fwd(
    expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int, *, save_raw: bool
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    scores_c = expert_scores.contiguous()
    scale_c = per_expert_scale.contiguous()
    n_rows, n_experts = scores_c.shape
    raw_w = torch.empty((n_rows, top_k), dtype=torch.float32, device=scores_c.device) if save_raw else None
    idx = torch.empty((n_rows, top_k), dtype=torch.int64, device=scores_c.device)
    out_w = torch.empty((n_rows, top_k), dtype=torch.float32, device=scores_c.device)
    if n_rows > 0:
        e_pad = triton.next_power_of_2(n_experts)
        num_warps = 1 if e_pad <= 128 else 4
        rows_per_cta = 4 if n_rows >= 256 else 1
        n_ctas = triton.cdiv(n_rows, rows_per_cta)
        dev_idx = scores_c.device.index if scores_c.is_cuda and scores_c.device.index is not None else -1
        raw_arg = raw_w if raw_w is not None else out_w
        cache_key = (
            "g4_router_post_proj_fwd",
            dev_idx,
            scores_c.dtype,
            scale_c.dtype,
            save_raw,
            e_pad,
            top_k,
            num_warps,
        )
        ptr_align = (
            (scores_c.data_ptr() | scale_c.data_ptr() | raw_arg.data_ptr() | idx.data_ptr() | out_w.data_ptr()) & 15
        ) | ((n_rows | rows_per_cta | n_experts) >> 31)
        runtime_args = (scores_c, scale_c, raw_arg, idx, out_w, n_rows, rows_per_cta, n_experts)
        if not try_direct_launch(
            _router_post_proj_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _router_post_proj_fwd_kernel,
                (n_ctas,),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {"SAVE_RAW": save_raw, "E_PAD": e_pad, "K": top_k, "num_warps": num_warps},
            )
    return raw_w, idx, out_w


def _launch_router_renorm_scale_fwd(w_c: torch.Tensor, idx_c: torch.Tensor, scale_c: torch.Tensor) -> torch.Tensor:
    n_rows, k = w_c.shape
    out = torch.empty_like(w_c)
    if n_rows > 0:
        gx = triton.cdiv(n_rows, _ROUTER_ROWS)
        dev_idx = w_c.device.index if w_c.is_cuda and w_c.device.index is not None else -1
        cache_key = ("g4_router_fwd", dev_idx, w_c.dtype, idx_c.dtype, scale_c.dtype, k)
        ptr_align = (w_c.data_ptr() | idx_c.data_ptr() | scale_c.data_ptr() | out.data_ptr()) & 15
        runtime_args = (w_c, idx_c, scale_c, out, n_rows)
        if not try_direct_launch(
            _router_renorm_scale_fwd_kernel, gx, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _router_renorm_scale_fwd_kernel,
                (gx,),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {"ROWS": _ROUTER_ROWS, "K": k, "num_warps": 4},
            )
    return out


def _router_post_proj_bwd_core(ctx, dout: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    needs_dscores = ctx.needs_input_grad[0]
    needs_dscale = ctx.needs_input_grad[1]
    if not (needs_dscores or needs_dscale):
        return None, None
    w_c, idx_c, scale_c = ctx.saved_tensors
    n_rows, k = w_c.shape
    n_experts = ctx.scores_shape[-1]
    if n_rows == 0:
        return (
            torch.zeros(ctx.scores_shape, dtype=ctx.scores_dtype, device=w_c.device) if needs_dscores else None,
            torch.zeros_like(scale_c) if needs_dscale else None,
        )
    dout_c = dout.to(torch.float32).contiguous()
    dscores = torch.empty((n_rows, n_experts), dtype=ctx.scores_dtype, device=w_c.device) if needs_dscores else w_c
    if w_c.is_cuda:
        bwd_dev_idx = w_c.device.index if w_c.device.index is not None else torch.cuda.current_device()
        sm_count = device_sm_count(bwd_dev_idx)
    else:
        bwd_dev_idx = -1
        sm_count = 1
    e_pad = triton.next_power_of_2(n_experts)
    num_warps = 1 if e_pad <= 128 else 4
    n_ctas = min(sm_count, max(1, triton.cdiv(n_rows, 8)))
    rows_per_cta = triton.cdiv(n_rows, n_ctas)
    n_ctas = triton.cdiv(n_rows, rows_per_cta)
    dscale_part = torch.empty((n_ctas, n_experts), dtype=torch.float32, device=scale_c.device) if needs_dscale else w_c
    cache_key = (
        "g4_router_post_proj_bwd",
        bwd_dev_idx,
        w_c.dtype,
        idx_c.dtype,
        scale_c.dtype,
        dscores.dtype,
        dscale_part.dtype,
        needs_dscores,
        needs_dscale,
        e_pad,
        k,
        num_warps,
    )
    ptr_align = (
        (
            w_c.data_ptr()
            | idx_c.data_ptr()
            | scale_c.data_ptr()
            | dout_c.data_ptr()
            | dscores.data_ptr()
            | dscale_part.data_ptr()
        )
        & 15
    ) | ((n_rows | rows_per_cta | n_experts) >> 31)
    runtime_args = (w_c, idx_c, scale_c, dout_c, dscores, dscale_part, n_rows, rows_per_cta, n_experts)
    if not try_direct_launch(
        _router_post_proj_bwd_kernel, n_ctas, 1, 1, cache_key, bwd_dev_idx, ptr_align, runtime_args
    ):
        launch_triton_kernel(
            _router_post_proj_bwd_kernel,
            (n_ctas,),
            cache_key,
            bwd_dev_idx,
            ptr_align,
            runtime_args,
            {
                "NEEDS_DSCORES": needs_dscores,
                "NEEDS_DSCALE": needs_dscale,
                "E_PAD": e_pad,
                "K": k,
                "num_warps": num_warps,
            },
        )
    dscale_out = None
    if needs_dscale:
        dscale_out = torch.empty_like(scale_c)
        _reduce_single_partial(dscale_part, dscale_out, n_ctas, n_experts, bwd_dev_idx)
    return (
        dscores.view(ctx.scores_shape) if needs_dscores else None,
        dscale_out,
    )


class _FusedGemma4RouterPostProj(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need_bwd = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        with torch.no_grad():
            scale_c = per_expert_scale.contiguous()
            w_c, idx_c, out_w = _launch_router_post_proj_fwd(expert_scores, scale_c, top_k, save_raw=need_bwd)
        ctx.mark_non_differentiable(idx_c)
        ctx.scores_shape = expert_scores.shape
        ctx.scores_dtype = expert_scores.dtype
        if need_bwd:
            assert w_c is not None
            ctx.save_for_backward(w_c, idx_c, scale_c)
        return out_w, idx_c

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_w: torch.Tensor, _dout_idx: torch.Tensor | None):
        dscores, dscale = _router_post_proj_bwd_core(ctx, dout_w)
        return dscores, dscale, None


class _ReplayGemma4RouterPostProj(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        expert_scores: torch.Tensor,
        per_expert_scale: torch.Tensor,
        saved_raw_w: torch.Tensor,
        saved_idx: torch.Tensor,
        saved_out_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_d = saved_raw_w.detach()
        idx_d = saved_idx.detach()
        out_d = saved_out_w.detach()
        if w_d.is_cuda:
            stream = torch.cuda.current_stream(w_d.device)
            w_d.record_stream(stream)
            idx_d.record_stream(stream)
            out_d.record_stream(stream)
        w_c = w_d if w_d.is_contiguous() else w_d.contiguous()
        idx_c = idx_d if idx_d.is_contiguous() else idx_d.contiguous()
        idx_ret = idx_c.view_as(idx_c)
        scale_c = per_expert_scale.contiguous()
        ctx.mark_non_differentiable(idx_ret)
        ctx.scores_shape = expert_scores.shape
        ctx.scores_dtype = expert_scores.dtype
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(w_c, idx_c, scale_c)
        return out_d.view_as(out_d), idx_ret

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_w: torch.Tensor, _dout_idx: torch.Tensor | None):
        dscores, dscale = _router_post_proj_bwd_core(ctx, dout_w)
        return dscores, dscale, None, None, None


def supports_fused_router_post_proj(expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int) -> bool:
    """Whether ``softmax -> topk -> renorm * scale[idx]`` can fuse backward without saving ``[T, E]`` fp32 probs."""
    if (
        not expert_scores.is_cuda
        or not per_expert_scale.is_cuda
        or expert_scores.device != per_expert_scale.device
        or expert_scores.ndim != 2
        or per_expert_scale.ndim != 1
        or type(expert_scores) is not torch.Tensor
        or type(per_expert_scale.data) is not torch.Tensor
        or expert_scores.dtype not in _SUPPORTED_DTYPES
        or per_expert_scale.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    n_experts = expert_scores.shape[-1]
    if n_experts <= 0 or n_experts > 256 or per_expert_scale.shape[0] != n_experts:
        return False
    if top_k < 1 or top_k > _ROUTER_MAX_K or (top_k & (top_k - 1)) != 0 or top_k > n_experts:
        return False
    return top_k * triton.next_power_of_2(n_experts) <= 2048


def fused_router_post_proj(
    expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-warp ``softmax -> topk -> renorm * scale[idx]`` with atomic-free 1-kernel backward saving zero ``probs``."""
    if not torch.is_grad_enabled() or not (expert_scores.requires_grad or per_expert_scale.requires_grad):
        _, idx_c, out_w = _launch_router_post_proj_fwd(expert_scores, per_expert_scale, top_k, save_raw=False)
        return out_w, idx_c
    return _FusedGemma4RouterPostProj.apply(expert_scores, per_expert_scale, top_k)


def fused_router_post_proj_with_raw(
    expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pass-1 no-grad helper returning ``(raw_top_k_weights, top_k_index, scaled_top_k_weights)``."""
    with torch.no_grad():
        w_c, idx_c, out_w = _launch_router_post_proj_fwd(expert_scores, per_expert_scale, top_k, save_raw=True)
    assert w_c is not None
    return w_c, idx_c, out_w


def replay_fused_router_post_proj(
    expert_scores: torch.Tensor,
    per_expert_scale: torch.Tensor,
    saved_raw_w: torch.Tensor,
    saved_idx: torch.Tensor,
    saved_out_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass-2 zero-kernel replay for ``fused_router_post_proj`` reusing Pass-1 ``(raw_w, idx, out_w)``."""
    return _ReplayGemma4RouterPostProj.apply(expert_scores, per_expert_scale, saved_raw_w, saved_idx, saved_out_w)


class _FusedRouterRenormScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, top_k_weights: torch.Tensor, top_k_index: torch.Tensor, per_expert_scale: torch.Tensor
    ) -> torch.Tensor:
        w_c = top_k_weights.contiguous()
        idx_c = top_k_index.contiguous()
        scale_c = per_expert_scale.contiguous()
        out = _launch_router_renorm_scale_fwd(w_c, idx_c, scale_c)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
            ctx.save_for_backward(w_c, idx_c, scale_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        needs_dw = ctx.needs_input_grad[0]
        needs_dscale = ctx.needs_input_grad[2]
        if not (needs_dw or needs_dscale):
            return None, None, None
        w_c, idx_c, scale_c = ctx.saved_tensors
        n_rows, k = w_c.shape
        if n_rows == 0:
            return (
                torch.zeros_like(w_c) if needs_dw else None,
                None,
                torch.zeros_like(scale_c) if needs_dscale else None,
            )
        dout_c = dout.to(torch.float32).contiguous()
        dw = torch.empty_like(w_c) if needs_dw else w_c
        dscale_fp32 = torch.zeros(scale_c.shape, dtype=torch.float32, device=scale_c.device) if needs_dscale else w_c
        if w_c.is_cuda:
            bwd_dev_idx = w_c.device.index if w_c.device.index is not None else torch.cuda.current_device()
            sm_count = device_sm_count(bwd_dev_idx)
        else:
            bwd_dev_idx = -1
            sm_count = 1
        n_ctas = min(sm_count, triton.cdiv(n_rows, _ROUTER_ROWS))
        rows_per_cta = triton.cdiv(n_rows, n_ctas)
        cache_key = (
            "g4_router_bwd",
            bwd_dev_idx,
            w_c.dtype,
            idx_c.dtype,
            scale_c.dtype,
            dw.dtype,
            dscale_fp32.dtype,
            needs_dw,
            needs_dscale,
            k,
        )
        ptr_align = (
            w_c.data_ptr()
            | idx_c.data_ptr()
            | scale_c.data_ptr()
            | dout_c.data_ptr()
            | dw.data_ptr()
            | dscale_fp32.data_ptr()
        ) & 15
        runtime_args = (w_c, idx_c, scale_c, dout_c, dw, dscale_fp32, n_rows, rows_per_cta)
        if not try_direct_launch(
            _router_renorm_scale_bwd_kernel, n_ctas, 1, 1, cache_key, bwd_dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _router_renorm_scale_bwd_kernel,
                (n_ctas,),
                cache_key,
                bwd_dev_idx,
                ptr_align,
                runtime_args,
                {"NEEDS_DW": needs_dw, "NEEDS_DSCALE": needs_dscale, "ROWS": _ROUTER_ROWS, "K": k, "num_warps": 4},
            )
        return (
            dw if needs_dw else None,
            None,
            dscale_fp32.to(scale_c.dtype) if needs_dscale else None,
        )


def fused_router_renorm_scale(
    top_k_weights: torch.Tensor, top_k_index: torch.Tensor, per_expert_scale: torch.Tensor
) -> torch.Tensor:
    """Fused post-topk ``(w / w.sum(-1, keepdim=True)) * per_expert_scale[top_k_index]`` without altering routing."""
    if (
        top_k_weights.is_cuda
        and top_k_index.is_cuda
        and per_expert_scale.is_cuda
        and top_k_weights.device == top_k_index.device == per_expert_scale.device
        and top_k_weights.ndim == 2
        and top_k_index.shape == top_k_weights.shape
        and top_k_index.dtype in (torch.int64, torch.int32)
        and per_expert_scale.ndim == 1
        and type(per_expert_scale.data) is torch.Tensor
        and top_k_weights.dtype == torch.float32
        and per_expert_scale.dtype in _SUPPORTED_DTYPES
        and 1 <= top_k_weights.shape[1] <= _ROUTER_MAX_K
        and (top_k_weights.shape[1] & (top_k_weights.shape[1] - 1)) == 0
        and not torch.are_deterministic_algorithms_enabled()
    ):
        return _FusedRouterRenormScale.apply(top_k_weights, top_k_index, per_expert_scale)
    normed = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    return normed * per_expert_scale[top_k_index]


@triton.jit(do_not_specialize=["n_rows", "seq_len", "kv_heads"])
def _v_norm_to_bhsd_fwd_kernel(
    k_ptr,
    rstd_ptr,
    v_out_ptr,
    n_rows,
    seq_len,
    kv_heads,
    D: tl.constexpr,
):
    """Weightless ``v_norm(k)`` reusing ATen's exact ``rstd`` and writing contiguous ``[B, H_kv, S, D]``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    h = row % kv_heads
    bs = row // kv_heads
    s = bs % seq_len
    b = bs // seq_len
    ds = tl.arange(0, D)
    k = tl.load(k_ptr + row * D + ds, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    v_off = ((b * kv_heads + h) * seq_len + s) * D
    tl.store(v_out_ptr + v_off + ds, (k * rstd).to(v_out_ptr.dtype.element_ty), eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "seq_len", "kv_heads", "rows_per_cta"])
def _kv_shared_rmsnorm_bwd_kernel(
    k_ptr,
    rstd_ptr,
    wk_ptr,
    dk_in_ptr,
    dv_bhsd_ptr,
    dk_out_ptr,
    dwk_part_ptr,
    n_rows,
    seq_len,
    kv_heads,
    rows_per_cta,
    HAS_DK_IN: tl.constexpr,
    HAS_DV_IN: tl.constexpr,
    NEEDS_DK: tl.constexpr,
    NEEDS_DWK: tl.constexpr,
    D: tl.constexpr,
):
    """Fused backward for shared ``k_norm`` (weighted BSHD) + ``v_norm`` (weightless BHSD) on ``k_eq_v`` layers."""
    pid = tl.program_id(0).to(tl.int64)
    ds = tl.arange(0, D)
    inv_d = 1.0 / D
    wk = tl.load(wk_ptr + ds).to(tl.float32) if (HAS_DK_IN and NEEDS_DK) else 0.0
    dwk = tl.zeros((D,), dtype=tl.float32)
    r0 = pid * rows_per_cta
    r1 = tl.minimum(r0 + rows_per_cta, n_rows)
    for row in range(r0, r1):
        k = tl.load(k_ptr + row * D + ds, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x_hat = k * rstd
        g_sum = tl.zeros((D,), dtype=tl.float32)
        if HAS_DK_IN:
            dk_in = tl.load(dk_in_ptr + row * D + ds, eviction_policy="evict_first").to(tl.float32)
            if NEEDS_DK:
                g_sum += dk_in * wk
            if NEEDS_DWK:
                dwk += dk_in * x_hat
        if HAS_DV_IN and NEEDS_DK:
            h = row % kv_heads
            bs = row // kv_heads
            s = bs % seq_len
            b = bs // seq_len
            v_off = ((b * kv_heads + h) * seq_len + s) * D
            dv_in = tl.load(dv_bhsd_ptr + v_off + ds, eviction_policy="evict_first").to(tl.float32)
            g_sum += dv_in
        if NEEDS_DK:
            dot = tl.sum(g_sum * x_hat, axis=0) * inv_d
            dk = (g_sum - x_hat * dot) * rstd
            tl.store(dk_out_ptr + row * D + ds, dk.to(dk_out_ptr.dtype.element_ty), eviction_policy="evict_first")
    if NEEDS_DWK:
        tl.store(dwk_part_ptr + pid * D + ds, dwk)


class _FusedKVSharedRMSNormBHSD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k_bshd: torch.Tensor, w_k: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        k_c = k_bshd.contiguous()
        w_c = w_k.contiguous()
        batch, seq_len, kv_heads, dim = k_c.shape
        n_rows = batch * seq_len * kv_heads
        k_2d = k_c.view(n_rows, dim)
        k_norm_2d, rstd = torch.ops.aten._fused_rms_norm(k_2d, (dim,), w_c, eps)
        rstd_1d = rstd.reshape(n_rows)
        v_bhsd = torch.empty((batch, kv_heads, seq_len, dim), dtype=k_c.dtype, device=k_c.device)
        if n_rows > 0:
            dev_idx = k_2d.device.index if k_2d.is_cuda and k_2d.device.index is not None else -1
            cache_key = ("g4_v_norm_bhsd", dev_idx, k_2d.dtype, rstd_1d.dtype, dim)
            ptr_align = (k_2d.data_ptr() | rstd_1d.data_ptr() | v_bhsd.data_ptr()) & 15
            runtime_args = (k_2d, rstd_1d, v_bhsd, n_rows, seq_len, kv_heads)
            if not try_direct_launch(
                _v_norm_to_bhsd_fwd_kernel, n_rows, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _v_norm_to_bhsd_fwd_kernel,
                    (n_rows,),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {"D": dim, "num_warps": 2},
                )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(k_2d, rstd_1d, w_c)
            ctx.shape_bshd = (batch, seq_len, kv_heads, dim)
        return k_norm_2d.view(batch, seq_len, kv_heads, dim), v_bhsd

    @staticmethod
    @once_differentiable
    def backward(ctx, dk_in: torch.Tensor | None, dv_in: torch.Tensor | None):
        needs_dk, needs_dwk = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        k_2d, rstd_1d, w_c = ctx.saved_tensors
        batch, seq_len, kv_heads, dim = ctx.shape_bshd
        n_rows = batch * seq_len * kv_heads
        has_dk_in = dk_in is not None
        has_dv_in = dv_in is not None
        needs_dwk_active = needs_dwk and has_dk_in
        if n_rows == 0 or not (has_dk_in or has_dv_in) or not (needs_dk or needs_dwk_active):
            return (
                torch.zeros(ctx.shape_bshd, dtype=k_2d.dtype, device=k_2d.device) if needs_dk else None,
                torch.zeros_like(w_c) if needs_dwk else None,
                None,
            )
        dk_in_2d = dk_in.to(k_2d.dtype).contiguous().view(n_rows, dim) if has_dk_in else k_2d
        dv_in_c = dv_in.to(k_2d.dtype).contiguous() if has_dv_in else k_2d
        dk_out_2d = torch.empty_like(k_2d) if needs_dk else k_2d
        if k_2d.is_cuda:
            bwd_dev_idx = k_2d.device.index if k_2d.device.index is not None else torch.cuda.current_device()
            sm_count = device_sm_count(bwd_dev_idx)
        else:
            bwd_dev_idx = -1
            sm_count = 1
        n_ctas = min(sm_count, max(1, triton.cdiv(n_rows, 16)))
        rows_per_cta = triton.cdiv(n_rows, n_ctas)
        n_ctas = triton.cdiv(n_rows, rows_per_cta)
        dwk_part = torch.empty((n_ctas, dim), dtype=torch.float32, device=k_2d.device) if needs_dwk_active else k_2d
        cache_key = (
            "g4_kv_shared_bwd",
            bwd_dev_idx,
            k_2d.dtype,
            rstd_1d.dtype,
            w_c.dtype,
            dwk_part.dtype,
            has_dk_in,
            has_dv_in,
            needs_dk,
            needs_dwk_active,
            dim,
        )
        ptr_align = (
            k_2d.data_ptr()
            | rstd_1d.data_ptr()
            | w_c.data_ptr()
            | dk_in_2d.data_ptr()
            | dv_in_c.data_ptr()
            | dk_out_2d.data_ptr()
            | dwk_part.data_ptr()
        ) & 15
        runtime_args = (
            k_2d,
            rstd_1d,
            w_c,
            dk_in_2d,
            dv_in_c,
            dk_out_2d,
            dwk_part,
            n_rows,
            seq_len,
            kv_heads,
            rows_per_cta,
        )
        if not try_direct_launch(
            _kv_shared_rmsnorm_bwd_kernel, n_ctas, 1, 1, cache_key, bwd_dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _kv_shared_rmsnorm_bwd_kernel,
                (n_ctas,),
                cache_key,
                bwd_dev_idx,
                ptr_align,
                runtime_args,
                {
                    "HAS_DK_IN": has_dk_in,
                    "HAS_DV_IN": has_dv_in,
                    "NEEDS_DK": needs_dk,
                    "NEEDS_DWK": needs_dwk_active,
                    "D": dim,
                    "num_warps": 2,
                },
            )
        if needs_dwk_active:
            dwk_out = torch.empty_like(w_c)
            _reduce_single_partial(dwk_part, dwk_out, n_ctas, dim, bwd_dev_idx)
        else:
            dwk_out = torch.zeros_like(w_c) if needs_dwk else None
        return (dk_out_2d.view(batch, seq_len, kv_heads, dim) if needs_dk else None), dwk_out, None


def fused_kv_shared_rmsnorm_bhsd(
    k_bshd: torch.Tensor, w_k: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared-ATen-``rstd`` ``(k_norm(k), v_norm(k).transpose(1, 2).contiguous())`` for ``k_eq_v`` global layers."""
    if (
        k_bshd.is_cuda
        and w_k.is_cuda
        and k_bshd.device == w_k.device
        and k_bshd.ndim == 4
        and k_bshd.dtype == w_k.dtype
        and k_bshd.dtype in _SUPPORTED_DTYPES
        and type(w_k.data) is torch.Tensor
        and w_k.shape == (k_bshd.shape[-1],)
        and 1 <= k_bshd.shape[-1] <= _KV_SHARED_MAX_D
        and (k_bshd.shape[-1] & (k_bshd.shape[-1] - 1)) == 0
    ):
        return _FusedKVSharedRMSNormBHSD.apply(k_bshd, w_k, eps)
    dim = k_bshd.shape[-1]
    if k_bshd.dtype == w_k.dtype:
        k_normed = torch.nn.functional.rms_norm(k_bshd, (dim,), w_k, eps)
    else:
        k_normed = torch.nn.functional.rms_norm(k_bshd.float(), (dim,), w_k.float(), eps).type_as(k_bshd)
    return k_normed, torch.nn.functional.rms_norm(k_bshd, (dim,), None, eps).transpose(1, 2).contiguous()


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _router_scale_inplace_fwd_kernel(
    x_hat_ptr,
    scale_ptr,
    root_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Multi-row in-place exact-bf16-order ``((x_hat * scale).to(dtype) * root_size).to(dtype)`` with hoisted scale."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    out_ty = x_hat_ptr.dtype.element_ty
    scale = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    root = tl.load(root_ptr).to(tl.float32)
    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        x_hat = tl.load(x_hat_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        step1 = (x_hat * scale).to(out_ty)
        out = (step1.to(tl.float32) * root).to(out_ty)
        tl.store(x_hat_ptr + base + cols, out, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _router_scale_inplace_split_fwd_kernel(
    x_hat_ptr,
    scale_ptr,
    root_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    ALIGNED_H: tl.constexpr,
    EVEN_1: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
):
    """Split-tile (``2048 + 1024``) multi-row in-place router scaling with unmasked prefix."""
    pid = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, BLOCK_0)
    cols1 = tl.arange(0, BLOCK_1)
    rem = hidden - BLOCK_0
    if not EVEN_1:
        mask1 = cols1 < rem
    out_ty = x_hat_ptr.dtype.element_ty
    s0 = tl.load(scale_ptr + cols0).to(tl.float32)
    s1 = (
        tl.load(scale_ptr + BLOCK_0 + cols1).to(tl.float32)
        if EVEN_1
        else tl.load(scale_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
    )
    root = tl.load(root_ptr).to(tl.float32)
    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        xh0 = tl.load(x_hat_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        xh1 = (
            tl.load(x_hat_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
            if EVEN_1
            else tl.load(x_hat_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        )
        o0 = ((xh0 * s0).to(out_ty).to(tl.float32) * root).to(out_ty)
        o1 = ((xh1 * s1).to(out_ty).to(tl.float32) * root).to(out_ty)
        tl.store(x_hat_ptr + base + cols0, o0, eviction_policy="evict_first")
        if EVEN_1:
            tl.store(x_hat_ptr + base + BLOCK_0 + cols1, o1, eviction_policy="evict_first")
        else:
            tl.store(x_hat_ptr + base + BLOCK_0 + cols1, o1, mask=mask1, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _router_norm_scale_bwd_kernel(
    x_ptr,
    rstd_ptr,
    scale_ptr,
    root_ptr,
    dy_ptr,
    dx_ptr,
    ds_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    NEEDS_DX: tl.constexpr,
    NEEDS_DS: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused backward for weightless RMSNorm + exact-order router scaling without saving ``x_hat``."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    inv_h = 1.0 / hidden.to(tl.float32)
    dx_ty = dx_ptr.dtype.element_ty
    scale = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32) if NEEDS_DX else 1.0
    root = tl.load(root_ptr).to(tl.float32)
    ds_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x_hat = x * rstd
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dy_scaled = dy * root
        if NEEDS_DS:
            ds_acc += dy_scaled * x_hat.to(dx_ty).to(tl.float32)
        if NEEDS_DX:
            g = dy_scaled * scale
            dot = tl.sum(g * x_hat, axis=0) * inv_h
            dx = ((g - x_hat * dot) * rstd).to(dx_ty)
            tl.store(dx_ptr + base + cols, dx, mask=mask, eviction_policy="evict_first")

    if NEEDS_DS:
        part_base = pid * hidden
        if ALIGNED_H:
            part_base = tl.multiple_of(part_base, 8)
        tl.store(ds_part_ptr + part_base + cols, ds_acc, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _router_norm_scale_bwd_split_kernel(
    x_ptr,
    rstd_ptr,
    scale_ptr,
    root_ptr,
    dy_ptr,
    dx_ptr,
    ds_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    NEEDS_DX: tl.constexpr,
    NEEDS_DS: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    EVEN_1: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
):
    """Split-tile (``2048 + 1024``) fused backward for weightless RMSNorm + router scaling."""
    pid = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, BLOCK_0)
    cols1 = tl.arange(0, BLOCK_1)
    rem = hidden - BLOCK_0
    if not EVEN_1:
        mask1 = cols1 < rem
    inv_h = 1.0 / hidden.to(tl.float32)
    dx_ty = dx_ptr.dtype.element_ty
    s0 = tl.load(scale_ptr + cols0).to(tl.float32) if NEEDS_DX else 1.0
    s1 = (
        (
            tl.load(scale_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(scale_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
        if NEEDS_DX
        else 1.0
    )
    root = tl.load(root_ptr).to(tl.float32)
    ds0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
    ds1 = tl.zeros((BLOCK_1,), dtype=tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        x0 = tl.load(x_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        dy0 = tl.load(dy_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        if EVEN_1:
            x1 = tl.load(x_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
            dy1 = tl.load(dy_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
        else:
            x1 = tl.load(x_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dy1 = tl.load(dy_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        xh0 = x0 * rstd
        xh1 = x1 * rstd
        dys0 = dy0 * root
        dys1 = dy1 * root
        if NEEDS_DS:
            ds0 += dys0 * xh0.to(dx_ty).to(tl.float32)
            ds1 += dys1 * xh1.to(dx_ty).to(tl.float32)
        if NEEDS_DX:
            g0 = dys0 * s0
            g1 = dys1 * s1
            dot = (tl.sum(g0 * xh0, axis=0) + tl.sum(g1 * xh1, axis=0)) * inv_h
            tl.store(dx_ptr + base + cols0, ((g0 - xh0 * dot) * rstd).to(dx_ty), eviction_policy="evict_first")
            if EVEN_1:
                tl.store(
                    dx_ptr + base + BLOCK_0 + cols1,
                    ((g1 - xh1 * dot) * rstd).to(dx_ty),
                    eviction_policy="evict_first",
                )
            else:
                tl.store(
                    dx_ptr + base + BLOCK_0 + cols1,
                    ((g1 - xh1 * dot) * rstd).to(dx_ty),
                    mask=mask1,
                    eviction_policy="evict_first",
                )

    if NEEDS_DS:
        part_base = pid * hidden
        if ALIGNED_H:
            part_base = tl.multiple_of(part_base, 8)
        tl.store(ds_part_ptr + part_base + cols0, ds0)
        if EVEN_1:
            tl.store(ds_part_ptr + part_base + BLOCK_0 + cols1, ds1)
        else:
            tl.store(ds_part_ptr + part_base + BLOCK_0 + cols1, ds1, mask=mask1)


class _FusedRouterNormScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, root_size: torch.Tensor, eps: float) -> torch.Tensor:
        x_c = x.contiguous()
        s_c = scale.contiguous()
        r_c = root_size.contiguous()
        orig_shape = x_c.shape
        hidden = orig_shape[-1]
        n_rows = x_c.numel() // hidden
        x_2d = x_c.view(n_rows, hidden)
        out_2d, rstd = torch.ops.aten._fused_rms_norm(x_2d, (hidden,), None, eps)
        rstd_1d = rstd.reshape(n_rows)
        if n_rows > 0:
            dev_idx = x_2d.device.index if x_2d.is_cuda and x_2d.device.index is not None else -1
            aligned_h = hidden % 8 == 0
            rows_per_cta = _FWD_ROWS_PER_CTA if n_rows >= _FWD_MULTI_ROW_MIN_ROWS else 1
            n_ctas = triton.cdiv(n_rows, rows_per_cta)
            ptr_align = ((out_2d.data_ptr() | s_c.data_ptr() | r_c.data_ptr()) & 15) | (
                (n_rows | hidden | rows_per_cta) >> 31
            )
            runtime_args = (out_2d, s_c, r_c, n_rows, hidden, rows_per_cta)
            if _uses_split_tile(hidden):
                even_1 = (hidden - _SPLIT_BLOCK_0) == _SPLIT_BLOCK_1
                cache_key = (
                    "g4_router_scale_fwd_split",
                    dev_idx,
                    out_2d.dtype,
                    s_c.dtype,
                    r_c.dtype,
                    aligned_h,
                    even_1,
                )
                if not try_direct_launch(
                    _router_scale_inplace_split_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
                ):
                    launch_triton_kernel(
                        _router_scale_inplace_split_fwd_kernel,
                        (n_ctas,),
                        cache_key,
                        dev_idx,
                        ptr_align,
                        runtime_args,
                        {
                            "ALIGNED_H": aligned_h,
                            "EVEN_1": even_1,
                            "BLOCK_0": _SPLIT_BLOCK_0,
                            "BLOCK_1": _SPLIT_BLOCK_1,
                            "num_warps": _NORM_WARPS,
                        },
                    )
            else:
                block_h = max(128, triton.next_power_of_2(hidden))
                cache_key = ("g4_router_scale_fwd", dev_idx, out_2d.dtype, s_c.dtype, r_c.dtype, aligned_h, block_h)
                if not try_direct_launch(
                    _router_scale_inplace_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
                ):
                    launch_triton_kernel(
                        _router_scale_inplace_fwd_kernel,
                        (n_ctas,),
                        cache_key,
                        dev_idx,
                        ptr_align,
                        runtime_args,
                        {"ALIGNED_H": aligned_h, "BLOCK_H": block_h, "num_warps": _NORM_WARPS},
                    )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x_2d, rstd_1d, s_c, r_c)
            ctx.orig_shape = orig_shape
        return out_2d.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor | None):
        x_2d, rstd_1d, s_c, r_c = ctx.saved_tensors
        needs_dx, needs_ds = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        n_rows, hidden = x_2d.shape
        if n_rows == 0 or dy is None or not (needs_dx or needs_ds):
            return (
                torch.zeros(ctx.orig_shape, dtype=x_2d.dtype, device=x_2d.device) if needs_dx else None,
                torch.zeros_like(s_c) if needs_ds else None,
                None,
                None,
            )
        dy_2d = dy.to(x_2d.dtype).contiguous().view(n_rows, hidden)
        dx_2d = torch.empty_like(x_2d) if needs_dx else x_2d
        if x_2d.is_cuda:
            bwd_dev_idx = x_2d.device.index if x_2d.device.index is not None else torch.cuda.current_device()
            sm_count = device_sm_count(bwd_dev_idx)
        else:
            bwd_dev_idx = -1
            sm_count = 1
        use_split = _uses_split_tile(hidden)
        cta_cap = sm_count * 2 if (use_split and n_rows >= 4096) else sm_count
        min_rows = 8 if n_rows <= 4096 else 16
        n_ctas = min(cta_cap, max(1, triton.cdiv(n_rows, min_rows)))
        rows_per_cta = triton.cdiv(n_rows, n_ctas)
        n_ctas = triton.cdiv(n_rows, rows_per_cta)
        ds_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=x_2d.device) if needs_ds else x_2d
        aligned_h = hidden % 8 == 0
        ptr_align = (
            (
                x_2d.data_ptr()
                | rstd_1d.data_ptr()
                | s_c.data_ptr()
                | r_c.data_ptr()
                | dy_2d.data_ptr()
                | dx_2d.data_ptr()
                | ds_part.data_ptr()
            )
            & 15
        ) | ((n_rows | hidden | rows_per_cta) >> 31)
        runtime_args = (x_2d, rstd_1d, s_c, r_c, dy_2d, dx_2d, ds_part, n_rows, hidden, rows_per_cta)
        if use_split:
            even_1 = (hidden - _SPLIT_BLOCK_0) == _SPLIT_BLOCK_1
            cache_key = (
                "g4_router_scale_bwd_split",
                bwd_dev_idx,
                x_2d.dtype,
                rstd_1d.dtype,
                s_c.dtype,
                r_c.dtype,
                ds_part.dtype,
                needs_dx,
                needs_ds,
                aligned_h,
                even_1,
            )
            if not try_direct_launch(
                _router_norm_scale_bwd_split_kernel, n_ctas, 1, 1, cache_key, bwd_dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _router_norm_scale_bwd_split_kernel,
                    (n_ctas,),
                    cache_key,
                    bwd_dev_idx,
                    ptr_align,
                    runtime_args,
                    {
                        "NEEDS_DX": needs_dx,
                        "NEEDS_DS": needs_ds,
                        "ALIGNED_H": aligned_h,
                        "EVEN_1": even_1,
                        "BLOCK_0": _SPLIT_BLOCK_0,
                        "BLOCK_1": _SPLIT_BLOCK_1,
                        "num_warps": _NORM_WARPS,
                    },
                )
        else:
            block_h = max(128, triton.next_power_of_2(hidden))
            cache_key = (
                "g4_router_scale_bwd",
                bwd_dev_idx,
                x_2d.dtype,
                rstd_1d.dtype,
                s_c.dtype,
                r_c.dtype,
                ds_part.dtype,
                needs_dx,
                needs_ds,
                aligned_h,
                block_h,
            )
            if not try_direct_launch(
                _router_norm_scale_bwd_kernel, n_ctas, 1, 1, cache_key, bwd_dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _router_norm_scale_bwd_kernel,
                    (n_ctas,),
                    cache_key,
                    bwd_dev_idx,
                    ptr_align,
                    runtime_args,
                    {
                        "NEEDS_DX": needs_dx,
                        "NEEDS_DS": needs_ds,
                        "ALIGNED_H": aligned_h,
                        "BLOCK_H": block_h,
                        "num_warps": _NORM_WARPS,
                    },
                )
        ds_out: torch.Tensor | None = None
        if needs_ds:
            ds_out = torch.empty_like(s_c)
            _reduce_single_partial(ds_part, ds_out, n_ctas, hidden, bwd_dev_idx)
        return (dx_2d.view(ctx.orig_shape) if needs_dx else None), ds_out, None, None


def fused_router_norm_scale(
    x: torch.Tensor, scale: torch.Tensor, root_size: torch.Tensor | float | int, eps: float
) -> torch.Tensor:
    """0-ULP ``F.rms_norm(x, (H,), None, eps) * scale * root_size`` that avoids saving ``x_hat`` under ``GC=False``."""
    if (
        uses_gemma4_fused_layer()
        and type(x) is torch.Tensor
        and x.is_cuda
        and scale.is_cuda
        and x.device == scale.device
        and x.ndim >= 1
        and 0 < x.shape[-1] <= _MAX_NORM_BLOCK_H
        and x.dtype in _SUPPORTED_DTYPES
        and scale.dtype == x.dtype
        and scale.shape == (x.shape[-1],)
        and type(scale.data) is torch.Tensor
    ):
        resolved_root = _resolve_scalar_tensor(root_size, x.dtype, x.device)
        if resolved_root is not None:
            return _FusedRouterNormScale.apply(x, scale, resolved_root, eps)
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), None, eps) * scale * root_size


@triton.jit(do_not_specialize=["n_rows_kv", "kv_heads"])
def _kv_packed_scale_split_fwd_kernel(
    kv_ptr,
    rstd_ptr,
    wk_ptr,
    k_out_ptr,
    v_out_ptr,
    n_rows_kv,
    kv_heads,
    D: tl.constexpr,
):
    """Split contiguous ``[B*S, 2, H_kv, D]`` packed KV into exact 0-ULP weighted ``k_norm`` and weightless ``v_norm``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows_kv:
        return
    tok = row // kv_heads
    h = row - tok * kv_heads
    k_row = tok * (2 * kv_heads) + h
    v_row = k_row + kv_heads
    ds = tl.arange(0, D)
    out_ty = k_out_ptr.dtype.element_ty

    k = tl.load(kv_ptr + k_row * D + ds, eviction_policy="evict_first").to(tl.float32)
    rstd_k = tl.load(rstd_ptr + k_row).to(tl.float32)
    wk = tl.load(wk_ptr + ds).to(tl.float32)
    tl.store(k_out_ptr + row * D + ds, (k * rstd_k * wk).to(out_ty), eviction_policy="evict_first")

    v = tl.load(kv_ptr + v_row * D + ds, eviction_policy="evict_first").to(tl.float32)
    rstd_v = tl.load(rstd_ptr + v_row).to(tl.float32)
    tl.store(v_out_ptr + row * D + ds, (v * rstd_v).to(out_ty), eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows_kv", "kv_heads", "rows_per_cta"])
def _kv_packed_rmsnorm_bwd_kernel(
    kv_ptr,
    rstd_ptr,
    wk_ptr,
    dk_in_ptr,
    dv_in_ptr,
    dkv_out_ptr,
    dwk_part_ptr,
    n_rows_kv,
    kv_heads,
    rows_per_cta,
    HAS_DK_IN: tl.constexpr,
    HAS_DV_IN: tl.constexpr,
    NEEDS_DKV: tl.constexpr,
    NEEDS_DWK: tl.constexpr,
    D: tl.constexpr,
):
    """Fused backward for packed ``[B, S, 2*H_kv*D]`` KV norms writing one contiguous ``dkv_packed`` buffer."""
    pid = tl.program_id(0).to(tl.int64)
    ds = tl.arange(0, D)
    inv_d = 1.0 / D
    out_ty = dkv_out_ptr.dtype.element_ty
    wk = tl.load(wk_ptr + ds).to(tl.float32) if (HAS_DK_IN and NEEDS_DKV) else 0.0
    dwk = tl.zeros((D,), dtype=tl.float32)
    zero_vec = tl.zeros((D,), dtype=out_ty)

    r0 = pid * rows_per_cta
    r1 = tl.minimum(r0 + rows_per_cta, n_rows_kv)
    for row in range(r0, r1):
        tok = row // kv_heads
        h = row - tok * kv_heads
        k_row = tok * (2 * kv_heads) + h
        v_row = k_row + kv_heads
        if HAS_DK_IN:
            k = tl.load(kv_ptr + k_row * D + ds, eviction_policy="evict_first").to(tl.float32)
            rstd_k = tl.load(rstd_ptr + k_row).to(tl.float32)
            k_hat = k * rstd_k
            dk_in = tl.load(dk_in_ptr + row * D + ds, eviction_policy="evict_first").to(tl.float32)
            if NEEDS_DWK:
                dwk += dk_in * k_hat
            if NEEDS_DKV:
                gk = dk_in * wk
                dot_k = tl.sum(gk * k_hat, axis=0) * inv_d
                dk = ((gk - k_hat * dot_k) * rstd_k).to(out_ty)
                tl.store(dkv_out_ptr + k_row * D + ds, dk, eviction_policy="evict_first")
        elif NEEDS_DKV:
            tl.store(dkv_out_ptr + k_row * D + ds, zero_vec, eviction_policy="evict_first")

        if NEEDS_DKV:
            if HAS_DV_IN:
                v = tl.load(kv_ptr + v_row * D + ds, eviction_policy="evict_first").to(tl.float32)
                rstd_v = tl.load(rstd_ptr + v_row).to(tl.float32)
                v_hat = v * rstd_v
                dv_in = tl.load(dv_in_ptr + row * D + ds, eviction_policy="evict_first").to(tl.float32)
                dot_v = tl.sum(dv_in * v_hat, axis=0) * inv_d
                dv = ((dv_in - v_hat * dot_v) * rstd_v).to(out_ty)
                tl.store(dkv_out_ptr + v_row * D + ds, dv, eviction_policy="evict_first")
            else:
                tl.store(dkv_out_ptr + v_row * D + ds, zero_vec, eviction_policy="evict_first")

    if NEEDS_DWK:
        tl.store(dwk_part_ptr + pid * D + ds, dwk)


class _FusedKVPackedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, kv_packed: torch.Tensor, w_k: torch.Tensor, eps: float, kv_heads: int, head_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kv_c = kv_packed.contiguous()
        w_c = w_k.contiguous()
        batch, seq_len = kv_c.shape[0], kv_c.shape[1]
        n_tokens = batch * seq_len
        n_rows_kv = n_tokens * kv_heads
        kv_2d = kv_c.view(n_tokens * 2 * kv_heads, head_dim)
        # Compute exact ATen rstd for both K and V in one contiguous call, then drop the unused unscaled output.
        _, rstd = torch.ops.aten._fused_rms_norm(kv_2d, (head_dim,), None, eps)
        rstd_1d = rstd.reshape(n_tokens * 2 * kv_heads)
        k_normed = torch.empty((batch, seq_len, kv_heads, head_dim), dtype=kv_c.dtype, device=kv_c.device)
        v_normed = torch.empty((batch, seq_len, kv_heads, head_dim), dtype=kv_c.dtype, device=kv_c.device)
        if n_rows_kv > 0:
            dev_idx = kv_2d.device.index if kv_2d.is_cuda and kv_2d.device.index is not None else -1
            cache_key = ("g4_kv_packed_fwd", dev_idx, kv_2d.dtype, rstd_1d.dtype, w_c.dtype, head_dim)
            ptr_align = (
                kv_2d.data_ptr() | rstd_1d.data_ptr() | w_c.data_ptr() | k_normed.data_ptr() | v_normed.data_ptr()
            ) & 15
            runtime_args = (kv_2d, rstd_1d, w_c, k_normed, v_normed, n_rows_kv, kv_heads)
            if not try_direct_launch(
                _kv_packed_scale_split_fwd_kernel, n_rows_kv, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _kv_packed_scale_split_fwd_kernel,
                    (n_rows_kv,),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {"D": head_dim, "num_warps": 2},
                )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(kv_c, rstd_1d, w_c)
            ctx.meta = (batch, seq_len, kv_heads, head_dim)
        return k_normed, v_normed

    @staticmethod
    @once_differentiable
    def backward(ctx, dk_in: torch.Tensor | None, dv_in: torch.Tensor | None):
        needs_dkv, needs_dwk = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        kv_c, rstd_1d, w_c = ctx.saved_tensors
        batch, seq_len, kv_heads, head_dim = ctx.meta
        n_rows_kv = batch * seq_len * kv_heads
        has_dk_in = dk_in is not None
        has_dv_in = dv_in is not None
        needs_dwk_active = needs_dwk and has_dk_in
        if n_rows_kv == 0 or not (has_dk_in or has_dv_in) or not (needs_dkv or needs_dwk_active):
            return (
                torch.zeros_like(kv_c) if needs_dkv else None,
                torch.zeros_like(w_c) if needs_dwk else None,
                None,
                None,
                None,
            )
        kv_2d = kv_c.view(batch * seq_len * 2 * kv_heads, head_dim)
        dk_in_2d = dk_in.to(kv_c.dtype).contiguous().view(n_rows_kv, head_dim) if has_dk_in else kv_2d
        dv_in_2d = dv_in.to(kv_c.dtype).contiguous().view(n_rows_kv, head_dim) if has_dv_in else kv_2d
        dkv_out = torch.empty_like(kv_c) if needs_dkv else kv_c
        if kv_c.is_cuda:
            bwd_dev_idx = kv_c.device.index if kv_c.device.index is not None else torch.cuda.current_device()
            sm_count = device_sm_count(bwd_dev_idx)
        else:
            bwd_dev_idx = -1
            sm_count = 1
        n_ctas = min(sm_count, n_rows_kv)
        rows_per_cta = triton.cdiv(n_rows_kv, n_ctas)
        dwk_part = (
            torch.empty((n_ctas, head_dim), dtype=torch.float32, device=kv_c.device) if needs_dwk_active else kv_c
        )
        cache_key = (
            "g4_kv_packed_bwd",
            bwd_dev_idx,
            kv_2d.dtype,
            rstd_1d.dtype,
            w_c.dtype,
            dwk_part.dtype,
            has_dk_in,
            has_dv_in,
            needs_dkv,
            needs_dwk_active,
            head_dim,
        )
        ptr_align = (
            kv_2d.data_ptr()
            | rstd_1d.data_ptr()
            | w_c.data_ptr()
            | dk_in_2d.data_ptr()
            | dv_in_2d.data_ptr()
            | dkv_out.data_ptr()
            | dwk_part.data_ptr()
        ) & 15
        runtime_args = (
            kv_2d,
            rstd_1d,
            w_c,
            dk_in_2d,
            dv_in_2d,
            dkv_out,
            dwk_part,
            n_rows_kv,
            kv_heads,
            rows_per_cta,
        )
        if not try_direct_launch(
            _kv_packed_rmsnorm_bwd_kernel, n_ctas, 1, 1, cache_key, bwd_dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _kv_packed_rmsnorm_bwd_kernel,
                (n_ctas,),
                cache_key,
                bwd_dev_idx,
                ptr_align,
                runtime_args,
                {
                    "HAS_DK_IN": has_dk_in,
                    "HAS_DV_IN": has_dv_in,
                    "NEEDS_DKV": needs_dkv,
                    "NEEDS_DWK": needs_dwk_active,
                    "D": head_dim,
                    "num_warps": 2,
                },
            )
        if needs_dwk_active:
            dwk_out = torch.empty_like(w_c)
            _reduce_single_partial(dwk_part, dwk_out, n_ctas, head_dim, bwd_dev_idx)
        else:
            dwk_out = torch.zeros_like(w_c) if needs_dwk else None
        return (dkv_out if needs_dkv else None), dwk_out, None, None, None


def fused_kv_packed_rmsnorm(
    kv_packed: torch.Tensor, w_k: torch.Tensor, eps: float, kv_heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """0-ULP weighted ``k_norm`` + weightless ``v_norm`` over stacked ``[B, S, 2*H_kv*D]`` sliding-layer KV output."""
    if (
        uses_gemma4_fused_layer()
        and type(kv_packed) is torch.Tensor
        and kv_packed.is_cuda
        and w_k.is_cuda
        and kv_packed.device == w_k.device
        and kv_packed.ndim == 3
        and kv_heads > 0
        and kv_packed.shape[-1] == 2 * kv_heads * head_dim
        and kv_packed.dtype == w_k.dtype
        and kv_packed.dtype in _SUPPORTED_DTYPES
        and type(w_k.data) is torch.Tensor
        and w_k.shape == (head_dim,)
        and 1 <= head_dim <= _KV_SHARED_MAX_D
        and (head_dim & (head_dim - 1)) == 0
    ):
        return _FusedKVPackedRMSNorm.apply(kv_packed, w_k, eps, kv_heads, head_dim)
    batch, seq_len = kv_packed.shape[0], kv_packed.shape[1]
    kv_half = kv_heads * head_dim
    k_bshd, v_bshd = kv_packed.split(kv_half, dim=-1)
    k_bshd = k_bshd.reshape(batch, seq_len, kv_heads, head_dim)
    v_bshd = v_bshd.reshape(batch, seq_len, kv_heads, head_dim)
    if k_bshd.dtype == w_k.dtype:
        k_normed = torch.nn.functional.rms_norm(k_bshd, (head_dim,), w_k, eps)
    else:
        k_normed = torch.nn.functional.rms_norm(k_bshd.float(), (head_dim,), w_k.float(), eps).type_as(k_bshd)
    return k_normed, torch.nn.functional.rms_norm(v_bshd, (head_dim,), None, eps)


@triton.jit
def _mul_rn(a, b):
    """Non-contracting IEEE fp32 multiply matching PyTorch's CUDA elementwise kernel without FMA fusion."""
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _add_rn(a, b):
    """Non-contracting IEEE fp32 add matching PyTorch's CUDA elementwise kernel without FMA fusion."""
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "seq_shift",
        "q_heads",
        "kv_heads",
        "group",
        "q_tiles",
        "k_tiles",
        "oq_sb",
        "oq_ss",
        "oq_skv",
        "oq_sg",
        "ok_sb",
        "ok_ss",
        "ok_sh",
        "ov_sb",
        "ov_ss",
        "ov_sh",
        "cs_sb",
        "cs_ss",
        "q_in_st",
        "k_in_st",
        "v_in_st",
        "k_in_off",
        "v_in_off",
    ]
)
def _qkv_norm_rotary_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rstd_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    ov_ptr,
    seq_len,
    seq_shift,
    q_heads,
    kv_heads,
    group,
    q_tiles,
    k_tiles,
    oq_sb,
    oq_ss,
    oq_skv,
    oq_sg,
    ok_sb,
    ok_ss,
    ok_sh,
    ov_sb,
    ov_ss,
    ov_sh,
    cs_sb,
    cs_ss,
    q_in_st,
    k_in_st,
    v_in_st,
    k_in_off,
    v_in_off,
    eps,
    HALF_DIM: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    IS_GH: tl.constexpr,
    IS_SHARED_KV: tl.constexpr,
    COS_B_IS_ONE: tl.constexpr,
    ALIGNED: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
    SINGLE_BATCH: tl.constexpr = False,
    POW2_SEQ: tl.constexpr = False,
):
    """Fused single-pass Q/K/V RMSNorm (in-register ``rstd``) + exact non-contracting RoPE + attention-layout store."""
    tok = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    if SINGLE_BATCH:
        s = tok
        b = tl.full((), 0, dtype=tl.int64)
    elif POW2_SEQ:
        s = tok & (seq_len - 1)
        b = tok >> seq_shift
    else:
        s = tok % seq_len
        b = tok // seq_len
    cols = tl.arange(0, HALF_DIM)
    dim = 2 * HALF_DIM
    inv_d = 1.0 / dim
    total_heads = (q_heads + kv_heads) if IS_SHARED_KV else (q_heads + 2 * kv_heads)
    out_ty = oq_ptr.dtype.element_ty

    if tile < q_tiles:
        cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
        if ALIGNED:
            cs_off = tl.multiple_of(cs_off, 8)
        c1 = tl.load(cos_ptr + cs_off + cols).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off + cols).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
        wq1 = tl.load(wq_ptr + cols).to(tl.float32)
        wq2 = tl.load(wq_ptr + HALF_DIM + cols).to(tl.float32)
        h_start = tile * HEADS_PER_CTA
        h_end = tl.minimum(h_start + HEADS_PER_CTA, q_heads)
        oq_tok = b * oq_sb + s * oq_ss
        q_tok_off = tok * q_in_st
        for h in range(h_start, h_end):
            row_id = tok * total_heads + h
            raw_off = q_tok_off + tl.cast(h, tl.int64) * dim
            if ALIGNED:
                raw_off = tl.multiple_of(raw_off, 8)
            r1 = tl.load(q_ptr + raw_off + cols, eviction_policy="evict_first").to(tl.float32)
            r2 = tl.load(q_ptr + raw_off + HALF_DIM + cols, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.math.rsqrt((tl.sum(r1 * r1, axis=0) + tl.sum(r2 * r2, axis=0)) * inv_d + eps)
            if SAVE_RSTD:
                tl.store(rstd_ptr + row_id, rstd)
            x1 = (r1 * rstd * wq1).to(out_ty).to(tl.float32)
            x2 = (r2 * rstd * wq2).to(out_ty).to(tl.float32)
            p1 = _mul_rn(x1, c1).to(out_ty)
            q1 = _mul_rn(-x2, s1).to(out_ty)
            o1 = _add_rn(p1.to(tl.float32), q1.to(tl.float32)).to(out_ty)
            p2 = _mul_rn(x2, c2).to(out_ty)
            q2 = _mul_rn(x1, s2).to(out_ty)
            o2 = _add_rn(p2.to(tl.float32), q2.to(tl.float32)).to(out_ty)
            if IS_GH:
                kv_h = tl.cast(h // group, tl.int64)
                g = tl.cast(h - (h // group) * group, tl.int64)
                oq_off = oq_tok + kv_h * oq_skv + g * oq_sg
            else:
                oq_off = oq_tok + tl.cast(h, tl.int64) * oq_sg
            if ALIGNED:
                oq_off = tl.multiple_of(oq_off, 8)
            tl.store(oq_ptr + oq_off + cols, o1)
            tl.store(oq_ptr + oq_off + HALF_DIM + cols, o2)
    elif tile < q_tiles + k_tiles:
        cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
        if ALIGNED:
            cs_off = tl.multiple_of(cs_off, 8)
        c1 = tl.load(cos_ptr + cs_off + cols).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_off + cols).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
        wk1 = tl.load(wk_ptr + cols).to(tl.float32)
        wk2 = tl.load(wk_ptr + HALF_DIM + cols).to(tl.float32)
        h_start = (tile - q_tiles) * HEADS_PER_CTA
        h_end = tl.minimum(h_start + HEADS_PER_CTA, kv_heads)
        ok_tok = b * ok_sb + s * ok_ss
        ov_tok = b * ov_sb + s * ov_ss
        k_tok_off = tok * k_in_st + k_in_off
        for h in range(h_start, h_end):
            row_id = tok * total_heads + q_heads + h
            raw_off = k_tok_off + tl.cast(h, tl.int64) * dim
            if ALIGNED:
                raw_off = tl.multiple_of(raw_off, 8)
            r1 = tl.load(k_ptr + raw_off + cols, eviction_policy="evict_first").to(tl.float32)
            r2 = tl.load(k_ptr + raw_off + HALF_DIM + cols, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.math.rsqrt((tl.sum(r1 * r1, axis=0) + tl.sum(r2 * r2, axis=0)) * inv_d + eps)
            if SAVE_RSTD:
                tl.store(rstd_ptr + row_id, rstd)
            kh1 = r1 * rstd
            kh2 = r2 * rstd
            if IS_SHARED_KV:
                ov_off = ov_tok + tl.cast(h, tl.int64) * ov_sh
                if ALIGNED:
                    ov_off = tl.multiple_of(ov_off, 8)
                tl.store(ov_ptr + ov_off + cols, kh1.to(out_ty))
                tl.store(ov_ptr + ov_off + HALF_DIM + cols, kh2.to(out_ty))
            x1 = (kh1 * wk1).to(out_ty).to(tl.float32)
            x2 = (kh2 * wk2).to(out_ty).to(tl.float32)
            p1 = _mul_rn(x1, c1).to(out_ty)
            q1 = _mul_rn(-x2, s1).to(out_ty)
            o1 = _add_rn(p1.to(tl.float32), q1.to(tl.float32)).to(out_ty)
            p2 = _mul_rn(x2, c2).to(out_ty)
            q2 = _mul_rn(x1, s2).to(out_ty)
            o2 = _add_rn(p2.to(tl.float32), q2.to(tl.float32)).to(out_ty)
            ok_off = ok_tok + tl.cast(h, tl.int64) * ok_sh
            if ALIGNED:
                ok_off = tl.multiple_of(ok_off, 8)
            tl.store(ok_ptr + ok_off + cols, o1)
            tl.store(ok_ptr + ok_off + HALF_DIM + cols, o2)
    elif not IS_SHARED_KV:
        h_start = (tile - q_tiles - k_tiles) * HEADS_PER_CTA
        h_end = tl.minimum(h_start + HEADS_PER_CTA, kv_heads)
        ov_tok = b * ov_sb + s * ov_ss
        v_tok_off = tok * v_in_st + v_in_off
        for h in range(h_start, h_end):
            row_id = tok * total_heads + q_heads + kv_heads + h
            raw_off = v_tok_off + tl.cast(h, tl.int64) * dim
            if ALIGNED:
                raw_off = tl.multiple_of(raw_off, 8)
            r1 = tl.load(v_ptr + raw_off + cols, eviction_policy="evict_first").to(tl.float32)
            r2 = tl.load(v_ptr + raw_off + HALF_DIM + cols, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.math.rsqrt((tl.sum(r1 * r1, axis=0) + tl.sum(r2 * r2, axis=0)) * inv_d + eps)
            if SAVE_RSTD:
                tl.store(rstd_ptr + row_id, rstd)
            ov_off = ov_tok + tl.cast(h, tl.int64) * ov_sh
            if ALIGNED:
                ov_off = tl.multiple_of(ov_off, 8)
            tl.store(ov_ptr + ov_off + cols, (r1 * rstd).to(out_ty))
            tl.store(ov_ptr + ov_off + HALF_DIM + cols, (r2 * rstd).to(out_ty))


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "seq_shift",
        "q_heads",
        "kv_heads",
        "group",
        "toks_per_cta",
        "q_heads_per_split",
        "dq_sb",
        "dq_ss",
        "dq_skv",
        "dq_sg",
        "dk_sb",
        "dk_ss",
        "dk_sh",
        "dv_sb",
        "dv_ss",
        "dv_sh",
        "cs_sb",
        "cs_ss",
        "q_in_st",
        "k_in_st",
        "v_in_st",
        "k_in_off",
        "v_in_off",
    ]
)
def _qkv_norm_rotary_bwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rstd_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    dq_in_ptr,
    dk_in_ptr,
    dv_in_ptr,
    dq_out_ptr,
    dk_out_ptr,
    dv_out_ptr,
    dwq_part_ptr,
    dwk_part_ptr,
    n_tokens,
    seq_len,
    seq_shift,
    q_heads,
    kv_heads,
    group,
    toks_per_cta,
    q_heads_per_split,
    dq_sb,
    dq_ss,
    dq_skv,
    dq_sg,
    dk_sb,
    dk_ss,
    dk_sh,
    dv_sb,
    dv_ss,
    dv_sh,
    cs_sb,
    cs_ss,
    q_in_st,
    k_in_st,
    v_in_st,
    k_in_off,
    v_in_off,
    HALF_DIM: tl.constexpr,
    IS_GH: tl.constexpr,
    IS_SHARED_KV: tl.constexpr,
    COS_B_IS_ONE: tl.constexpr,
    HAS_DQ: tl.constexpr,
    HAS_DK: tl.constexpr,
    HAS_DV: tl.constexpr,
    NEEDS_DQ: tl.constexpr,
    NEEDS_DK: tl.constexpr,
    NEEDS_DV: tl.constexpr,
    NEEDS_DWQ: tl.constexpr,
    NEEDS_DWK: tl.constexpr,
    ALIGNED: tl.constexpr,
    Q_SPLITS: tl.constexpr = 1,
    SINGLE_BATCH: tl.constexpr = False,
    POW2_SEQ: tl.constexpr = False,
    V_NORMED_MODE: tl.constexpr = 0,
):
    """Fused inverse-RoPE + Q/K/V RMSNorm backward writing directly into packed or separate ``dq/dk/dv`` + per-CTA
    ``dwq/dwk``. 2-D grid ``(n_ctas, Q_SPLITS + 1/2)`` splits Q heads across ``Q_SPLITS`` tiles, isolates K (or shared
    K+V) on ``pid_y == Q_SPLITS``, and places non-shared V on ``pid_y == Q_SPLITS + 1`` so live fp32 registers stay
    disjoint and work stays balanced across ``D=256/512``."""
    pid = tl.program_id(0).to(tl.int64)
    pid_y = tl.program_id(1)
    cols = tl.arange(0, HALF_DIM)
    dim = 2 * HALF_DIM
    inv_d = 1.0 / dim
    total_heads = (q_heads + kv_heads) if IS_SHARED_KV else (q_heads + 2 * kv_heads)
    out_ty = dq_out_ptr.dtype.element_ty
    zero_half = tl.zeros((HALF_DIM,), dtype=out_ty)

    t0 = pid * toks_per_cta
    t1 = tl.minimum(t0 + toks_per_cta, n_tokens)
    if pid_y < Q_SPLITS:
        wq1 = tl.load(wq_ptr + cols).to(tl.float32) if (HAS_DQ and NEEDS_DQ) else 0.0
        wq2 = tl.load(wq_ptr + HALF_DIM + cols).to(tl.float32) if (HAS_DQ and NEEDS_DQ) else 0.0
        dwq1 = tl.zeros((HALF_DIM,), dtype=tl.float32)
        dwq2 = tl.zeros((HALF_DIM,), dtype=tl.float32)
        h_start = pid_y * q_heads_per_split
        h_end = tl.minimum(h_start + q_heads_per_split, q_heads)
        for tok in range(t0, t1):
            if SINGLE_BATCH:
                s = tok
                b = tl.full((), 0, dtype=tl.int64)
            elif POW2_SEQ:
                s = tok & (seq_len - 1)
                b = tok >> seq_shift
            else:
                s = tok % seq_len
                b = tok // seq_len
            if HAS_DQ:
                cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
                if ALIGNED:
                    cs_off = tl.multiple_of(cs_off, 8)
                c1 = tl.load(cos_ptr + cs_off + cols).to(tl.float32)
                c2 = tl.load(cos_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
                s1 = tl.load(sin_ptr + cs_off + cols).to(tl.float32)
                s2 = tl.load(sin_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
            else:
                c1 = 0.0
                c2 = 0.0
                s1 = 0.0
                s2 = 0.0

            dq_tok = b * dq_sb + s * dq_ss
            q_tok_off = tok * q_in_st
            for h in range(h_start, h_end):
                row_id = tok * total_heads + h
                raw_off = q_tok_off + tl.cast(h, tl.int64) * dim
                if ALIGNED:
                    raw_off = tl.multiple_of(raw_off, 8)
                if HAS_DQ:
                    if IS_GH:
                        kv_h = tl.cast(h // group, tl.int64)
                        g = tl.cast(h - (h // group) * group, tl.int64)
                        dq_off = dq_tok + kv_h * dq_skv + g * dq_sg
                    else:
                        dq_off = dq_tok + tl.cast(h, tl.int64) * dq_sg
                    if ALIGNED:
                        dq_off = tl.multiple_of(dq_off, 8)
                    dy1 = tl.load(dq_in_ptr + dq_off + cols, eviction_policy="evict_first").to(tl.float32)
                    dy2 = tl.load(dq_in_ptr + dq_off + HALF_DIM + cols, eviction_policy="evict_first").to(tl.float32)
                    p1 = _mul_rn(dy1, c1).to(out_ty)
                    q1 = _mul_rn(dy2, s2).to(out_ty)
                    dn1 = _add_rn(p1.to(tl.float32), q1.to(tl.float32)).to(out_ty).to(tl.float32)
                    p2 = _mul_rn(dy2, c2).to(out_ty)
                    q2 = (-_mul_rn(dy1, s1)).to(out_ty)
                    dn2 = _add_rn(p2.to(tl.float32), q2.to(tl.float32)).to(out_ty).to(tl.float32)
                    r1 = tl.load(q_ptr + raw_off + cols, eviction_policy="evict_first").to(tl.float32)
                    r2 = tl.load(q_ptr + raw_off + HALF_DIM + cols, eviction_policy="evict_first").to(tl.float32)
                    rstd = tl.load(rstd_ptr + row_id).to(tl.float32)
                    xh1 = r1 * rstd
                    xh2 = r2 * rstd
                    if NEEDS_DWQ:
                        dwq1 += dn1 * xh1
                        dwq2 += dn2 * xh2
                    if NEEDS_DQ:
                        gq1 = dn1 * wq1
                        gq2 = dn2 * wq2
                        dot = (tl.sum(gq1 * xh1, axis=0) + tl.sum(gq2 * xh2, axis=0)) * inv_d
                        tl.store(
                            dq_out_ptr + raw_off + cols,
                            ((gq1 - xh1 * dot) * rstd).to(out_ty),
                            eviction_policy="evict_first",
                        )
                        tl.store(
                            dq_out_ptr + raw_off + HALF_DIM + cols,
                            ((gq2 - xh2 * dot) * rstd).to(out_ty),
                            eviction_policy="evict_first",
                        )
                elif NEEDS_DQ:
                    tl.store(dq_out_ptr + raw_off + cols, zero_half, eviction_policy="evict_first")
                    tl.store(dq_out_ptr + raw_off + HALF_DIM + cols, zero_half, eviction_policy="evict_first")
        if NEEDS_DWQ:
            dwq_row = (pid * Q_SPLITS + tl.cast(pid_y, tl.int64)) * dim
            tl.store(dwq_part_ptr + dwq_row + cols, dwq1)
            tl.store(dwq_part_ptr + dwq_row + HALF_DIM + cols, dwq2)
    elif pid_y == Q_SPLITS:
        wk1 = tl.load(wk_ptr + cols).to(tl.float32) if (HAS_DK and NEEDS_DK) else 0.0
        wk2 = tl.load(wk_ptr + HALF_DIM + cols).to(tl.float32) if (HAS_DK and NEEDS_DK) else 0.0
        dwk1 = tl.zeros((HALF_DIM,), dtype=tl.float32)
        dwk2 = tl.zeros((HALF_DIM,), dtype=tl.float32)
        for tok in range(t0, t1):
            if SINGLE_BATCH:
                s = tok
                b = tl.full((), 0, dtype=tl.int64)
            elif POW2_SEQ:
                s = tok & (seq_len - 1)
                b = tok >> seq_shift
            else:
                s = tok % seq_len
                b = tok // seq_len
            if HAS_DK:
                cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
                if ALIGNED:
                    cs_off = tl.multiple_of(cs_off, 8)
                c1 = tl.load(cos_ptr + cs_off + cols).to(tl.float32)
                c2 = tl.load(cos_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
                s1 = tl.load(sin_ptr + cs_off + cols).to(tl.float32)
                s2 = tl.load(sin_ptr + cs_off + HALF_DIM + cols).to(tl.float32)
            else:
                c1 = 0.0
                c2 = 0.0
                s1 = 0.0
                s2 = 0.0

            dk_tok = b * dk_sb + s * dk_ss
            dv_tok = b * dv_sb + s * dv_ss
            k_tok_off = tok * k_in_st + k_in_off
            for h in range(0, kv_heads):
                k_row_id = tok * total_heads + q_heads + h
                k_off = k_tok_off + tl.cast(h, tl.int64) * dim
                if ALIGNED:
                    k_off = tl.multiple_of(k_off, 8)
                if IS_SHARED_KV:
                    if HAS_DK or HAS_DV:
                        r1 = tl.load(k_ptr + k_off + cols, eviction_policy="evict_first").to(tl.float32)
                        r2 = tl.load(k_ptr + k_off + HALF_DIM + cols, eviction_policy="evict_first").to(tl.float32)
                        rstd = tl.load(rstd_ptr + k_row_id).to(tl.float32)
                        xh1 = r1 * rstd
                        xh2 = r2 * rstd
                        gk1 = tl.zeros((HALF_DIM,), dtype=tl.float32)
                        gk2 = tl.zeros((HALF_DIM,), dtype=tl.float32)
                        if HAS_DK:
                            dk_in_off = dk_tok + tl.cast(h, tl.int64) * dk_sh
                            if ALIGNED:
                                dk_in_off = tl.multiple_of(dk_in_off, 8)
                            dy1 = tl.load(dk_in_ptr + dk_in_off + cols, eviction_policy="evict_first").to(tl.float32)
                            dy2 = tl.load(dk_in_ptr + dk_in_off + HALF_DIM + cols, eviction_policy="evict_first").to(
                                tl.float32
                            )
                            p1 = _mul_rn(dy1, c1).to(out_ty)
                            q1 = _mul_rn(dy2, s2).to(out_ty)
                            dn1 = _add_rn(p1.to(tl.float32), q1.to(tl.float32)).to(out_ty).to(tl.float32)
                            p2 = _mul_rn(dy2, c2).to(out_ty)
                            q2 = (-_mul_rn(dy1, s1)).to(out_ty)
                            dn2 = _add_rn(p2.to(tl.float32), q2.to(tl.float32)).to(out_ty).to(tl.float32)
                            if NEEDS_DWK:
                                dwk1 += dn1 * xh1
                                dwk2 += dn2 * xh2
                            if NEEDS_DK:
                                gk1 += dn1 * wk1
                                gk2 += dn2 * wk2
                        if HAS_DV and NEEDS_DK:
                            dv_in_off = dv_tok + tl.cast(h, tl.int64) * dv_sh
                            if ALIGNED:
                                dv_in_off = tl.multiple_of(dv_in_off, 8)
                            gk1 += tl.load(dv_in_ptr + dv_in_off + cols, eviction_policy="evict_first").to(tl.float32)
                            gk2 += tl.load(dv_in_ptr + dv_in_off + HALF_DIM + cols, eviction_policy="evict_first").to(
                                tl.float32
                            )
                        if NEEDS_DK:
                            dot = (tl.sum(gk1 * xh1, axis=0) + tl.sum(gk2 * xh2, axis=0)) * inv_d
                            tl.store(
                                dk_out_ptr + k_off + cols,
                                ((gk1 - xh1 * dot) * rstd).to(out_ty),
                                eviction_policy="evict_first",
                            )
                            tl.store(
                                dk_out_ptr + k_off + HALF_DIM + cols,
                                ((gk2 - xh2 * dot) * rstd).to(out_ty),
                                eviction_policy="evict_first",
                            )
                    elif NEEDS_DK:
                        tl.store(dk_out_ptr + k_off + cols, zero_half, eviction_policy="evict_first")
                        tl.store(dk_out_ptr + k_off + HALF_DIM + cols, zero_half, eviction_policy="evict_first")
                else:
                    if HAS_DK:
                        dk_in_off = dk_tok + tl.cast(h, tl.int64) * dk_sh
                        if ALIGNED:
                            dk_in_off = tl.multiple_of(dk_in_off, 8)
                        dy1 = tl.load(dk_in_ptr + dk_in_off + cols, eviction_policy="evict_first").to(tl.float32)
                        dy2 = tl.load(dk_in_ptr + dk_in_off + HALF_DIM + cols, eviction_policy="evict_first").to(
                            tl.float32
                        )
                        p1 = _mul_rn(dy1, c1).to(out_ty)
                        q1 = _mul_rn(dy2, s2).to(out_ty)
                        dn1 = _add_rn(p1.to(tl.float32), q1.to(tl.float32)).to(out_ty).to(tl.float32)
                        p2 = _mul_rn(dy2, c2).to(out_ty)
                        q2 = (-_mul_rn(dy1, s1)).to(out_ty)
                        dn2 = _add_rn(p2.to(tl.float32), q2.to(tl.float32)).to(out_ty).to(tl.float32)
                        r1 = tl.load(k_ptr + k_off + cols, eviction_policy="evict_first").to(tl.float32)
                        r2 = tl.load(k_ptr + k_off + HALF_DIM + cols, eviction_policy="evict_first").to(tl.float32)
                        rstd_k = tl.load(rstd_ptr + k_row_id).to(tl.float32)
                        xh1 = r1 * rstd_k
                        xh2 = r2 * rstd_k
                        if NEEDS_DWK:
                            dwk1 += dn1 * xh1
                            dwk2 += dn2 * xh2
                        if NEEDS_DK:
                            gk1 = dn1 * wk1
                            gk2 = dn2 * wk2
                            dot_k = (tl.sum(gk1 * xh1, axis=0) + tl.sum(gk2 * xh2, axis=0)) * inv_d
                            tl.store(
                                dk_out_ptr + k_off + cols,
                                ((gk1 - xh1 * dot_k) * rstd_k).to(out_ty),
                                eviction_policy="evict_first",
                            )
                            tl.store(
                                dk_out_ptr + k_off + HALF_DIM + cols,
                                ((gk2 - xh2 * dot_k) * rstd_k).to(out_ty),
                                eviction_policy="evict_first",
                            )
                    elif NEEDS_DK:
                        tl.store(dk_out_ptr + k_off + cols, zero_half, eviction_policy="evict_first")
                        tl.store(dk_out_ptr + k_off + HALF_DIM + cols, zero_half, eviction_policy="evict_first")
        if NEEDS_DWK:
            tl.store(dwk_part_ptr + pid * dim + cols, dwk1)
            tl.store(dwk_part_ptr + pid * dim + HALF_DIM + cols, dwk2)
    elif (not IS_SHARED_KV) and NEEDS_DV:
        # Dedicated V slice balances non-shared sliding layers (8 Q / 8 Q / 8 K / 8 V) with zero cos/sin/wk pressure.
        for tok in range(t0, t1):
            if SINGLE_BATCH:
                s = tok
                b = tl.full((), 0, dtype=tl.int64)
            elif POW2_SEQ:
                s = tok & (seq_len - 1)
                b = tok >> seq_shift
            else:
                s = tok % seq_len
                b = tok // seq_len
            dv_tok = b * dv_sb + s * dv_ss
            v_tok_off = tok * v_in_st + v_in_off
            for h in range(0, kv_heads):
                v_row_id = tok * total_heads + q_heads + kv_heads + h
                v_off = v_tok_off + tl.cast(h, tl.int64) * dim
                if ALIGNED:
                    v_off = tl.multiple_of(v_off, 8)
                if HAS_DV:
                    dv_in_off = dv_tok + tl.cast(h, tl.int64) * dv_sh
                    if ALIGNED:
                        dv_in_off = tl.multiple_of(dv_in_off, 8)
                    if V_NORMED_MODE == 2:
                        v_read_off = ((b * kv_heads + tl.cast(h, tl.int64)) * seq_len + s) * dim
                        if ALIGNED:
                            v_read_off = tl.multiple_of(v_read_off, 8)
                    else:
                        v_read_off = v_off
                    v1 = tl.load(v_ptr + v_read_off + cols, eviction_policy="evict_first").to(tl.float32)
                    v2 = tl.load(v_ptr + v_read_off + HALF_DIM + cols, eviction_policy="evict_first").to(tl.float32)
                    rstd_v = tl.load(rstd_ptr + v_row_id).to(tl.float32)
                    if V_NORMED_MODE != 0:
                        vh1 = v1
                        vh2 = v2
                    else:
                        vh1 = v1 * rstd_v
                        vh2 = v2 * rstd_v
                    dv1 = tl.load(dv_in_ptr + dv_in_off + cols, eviction_policy="evict_first").to(tl.float32)
                    dv2 = tl.load(dv_in_ptr + dv_in_off + HALF_DIM + cols, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    dot_v = (tl.sum(dv1 * vh1, axis=0) + tl.sum(dv2 * vh2, axis=0)) * inv_d
                    tl.store(
                        dv_out_ptr + v_off + cols,
                        ((dv1 - vh1 * dot_v) * rstd_v).to(out_ty),
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        dv_out_ptr + v_off + HALF_DIM + cols,
                        ((dv2 - vh2 * dot_v) * rstd_v).to(out_ty),
                        eviction_policy="evict_first",
                    )
                else:
                    tl.store(dv_out_ptr + v_off + cols, zero_half, eviction_policy="evict_first")
                    tl.store(dv_out_ptr + v_off + HALF_DIM + cols, zero_half, eviction_policy="evict_first")


def _qkv_rotary_num_warps(half_dim: int) -> int:
    return 2 if half_dim >= 256 else 1


def _qkv_rotary_bwd_num_warps(half_dim: int) -> int:
    return 2 if half_dim >= 256 else 1


def _launch_qkv_norm_rotary_fwd(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq_c: torch.Tensor,
    wk_c: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    batch: int,
    seq_len: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    layout: str,
    *,
    shared_kv: bool,
    save_rstd: bool,
    q_in_st: int,
    k_in_st: int,
    v_in_st: int,
    k_in_off: int,
    v_in_off: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    n_tokens = batch * seq_len
    total_heads = (q_heads + kv_heads) if shared_kv else (q_heads + 2 * kv_heads)
    rstd_1d = torch.empty((n_tokens * total_heads,), dtype=torch.float32, device=q_in.device) if save_rstd else q_in
    is_gh = layout == "gh_bhsd"
    group = q_heads // kv_heads if is_gh else 1
    if layout == "bshd":
        oq_buf = torch.empty((batch, seq_len, q_heads, head_dim), dtype=q_in.dtype, device=q_in.device)
        ok_buf = torch.empty((batch, seq_len, kv_heads, head_dim), dtype=q_in.dtype, device=q_in.device)
        ov_buf = torch.empty((batch, seq_len, kv_heads, head_dim), dtype=q_in.dtype, device=q_in.device)
        oq_sb, oq_ss, oq_skv, oq_sg = oq_buf.stride(0), oq_buf.stride(1), 0, oq_buf.stride(2)
        ok_sb, ok_ss, ok_sh = ok_buf.stride(0), ok_buf.stride(1), ok_buf.stride(2)
        ov_sb, ov_ss, ov_sh = ov_buf.stride(0), ov_buf.stride(1), ov_buf.stride(2)
        q_out, k_out, v_out = oq_buf.transpose(1, 2), ok_buf.transpose(1, 2), ov_buf.transpose(1, 2)
    elif is_gh:
        oq_buf = torch.empty((batch, kv_heads, seq_len, group, head_dim), dtype=q_in.dtype, device=q_in.device)
        ok_buf = torch.empty((batch, kv_heads, seq_len, head_dim), dtype=q_in.dtype, device=q_in.device)
        ov_buf = torch.empty((batch, kv_heads, seq_len, head_dim), dtype=q_in.dtype, device=q_in.device)
        oq_sb, oq_ss, oq_skv, oq_sg = oq_buf.stride(0), oq_buf.stride(2), oq_buf.stride(1), oq_buf.stride(3)
        ok_sb, ok_ss, ok_sh = ok_buf.stride(0), ok_buf.stride(2), ok_buf.stride(1)
        ov_sb, ov_ss, ov_sh = ov_buf.stride(0), ov_buf.stride(2), ov_buf.stride(1)
        q_out, k_out, v_out = oq_buf, ok_buf, ov_buf
    else:
        oq_buf = torch.empty((batch, q_heads, seq_len, head_dim), dtype=q_in.dtype, device=q_in.device)
        ok_buf = torch.empty((batch, kv_heads, seq_len, head_dim), dtype=q_in.dtype, device=q_in.device)
        ov_buf = torch.empty((batch, kv_heads, seq_len, head_dim), dtype=q_in.dtype, device=q_in.device)
        oq_sb, oq_ss, oq_skv, oq_sg = oq_buf.stride(0), oq_buf.stride(2), 0, oq_buf.stride(1)
        ok_sb, ok_ss, ok_sh = ok_buf.stride(0), ok_buf.stride(2), ok_buf.stride(1)
        ov_sb, ov_ss, ov_sh = ov_buf.stride(0), ov_buf.stride(2), ov_buf.stride(1)
        q_out, k_out, v_out = oq_buf, ok_buf, ov_buf

    if n_tokens > 0:
        half_dim = head_dim // 2
        num_warps = _qkv_rotary_num_warps(half_dim)
        cs_sb, cs_ss = cos.stride(0), cos.stride(1)
        cos_b_is_one = cos.shape[0] == 1
        aligned = (
            half_dim % 8 == 0
            and oq_sb % 8 == 0
            and oq_ss % 8 == 0
            and oq_skv % 8 == 0
            and oq_sg % 8 == 0
            and ok_sb % 8 == 0
            and ok_ss % 8 == 0
            and ok_sh % 8 == 0
            and ov_sb % 8 == 0
            and ov_ss % 8 == 0
            and ov_sh % 8 == 0
            and cs_sb % 8 == 0
            and cs_ss % 8 == 0
            and q_in_st % 8 == 0
            and k_in_st % 8 == 0
            and v_in_st % 8 == 0
            and k_in_off % 8 == 0
            and v_in_off % 8 == 0
        )
        q_tiles = triton.cdiv(q_heads, _QKV_ROTARY_HEADS_PER_CTA)
        k_tiles = triton.cdiv(kv_heads, _QKV_ROTARY_HEADS_PER_CTA)
        total_tiles = (q_tiles + k_tiles) if shared_kv else (q_tiles + 2 * k_tiles)
        single_batch = batch == 1
        pow2_seq = (not single_batch) and seq_len > 0 and (seq_len & (seq_len - 1)) == 0
        seq_shift = (seq_len.bit_length() - 1) if pow2_seq else 0
        dev_idx = q_in.device.index if q_in.is_cuda and q_in.device.index is not None else -1
        cache_key = (
            "g4_qkv_norm_rotary_fwd",
            dev_idx,
            q_in.dtype,
            rstd_1d.dtype,
            wq_c.dtype,
            wk_c.dtype,
            cos.dtype,
            half_dim,
            _QKV_ROTARY_HEADS_PER_CTA,
            is_gh,
            shared_kv,
            cos_b_is_one,
            aligned,
            save_rstd,
            single_batch,
            pow2_seq,
            num_warps,
        )
        max_in_elem = n_tokens * max(q_in_st, k_in_st, v_in_st)
        ptr_align = (
            (
                q_in.data_ptr()
                | k_in.data_ptr()
                | v_in.data_ptr()
                | rstd_1d.data_ptr()
                | wq_c.data_ptr()
                | wk_c.data_ptr()
                | cos.data_ptr()
                | sin.data_ptr()
                | oq_buf.data_ptr()
                | ok_buf.data_ptr()
                | ov_buf.data_ptr()
            )
            & 15
        ) | (max(oq_sb, ok_sb, ov_sb, cs_sb, max_in_elem, n_tokens * total_heads * head_dim) >> 31)
        runtime_args = (
            q_in,
            k_in,
            v_in,
            rstd_1d,
            wq_c,
            wk_c,
            cos,
            sin,
            oq_buf,
            ok_buf,
            ov_buf,
            seq_len,
            seq_shift,
            q_heads,
            kv_heads,
            group,
            q_tiles,
            k_tiles,
            oq_sb,
            oq_ss,
            oq_skv,
            oq_sg,
            ok_sb,
            ok_ss,
            ok_sh,
            ov_sb,
            ov_ss,
            ov_sh,
            cs_sb,
            cs_ss,
            q_in_st,
            k_in_st,
            v_in_st,
            k_in_off,
            v_in_off,
            float(eps),
        )
        if not try_direct_launch(
            _qkv_norm_rotary_fwd_kernel, n_tokens, total_tiles, 1, cache_key, dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _qkv_norm_rotary_fwd_kernel,
                (n_tokens, total_tiles),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {
                    "HALF_DIM": half_dim,
                    "HEADS_PER_CTA": _QKV_ROTARY_HEADS_PER_CTA,
                    "IS_GH": is_gh,
                    "IS_SHARED_KV": shared_kv,
                    "COS_B_IS_ONE": cos_b_is_one,
                    "ALIGNED": aligned,
                    "SAVE_RSTD": save_rstd,
                    "SINGLE_BATCH": single_batch,
                    "POW2_SEQ": pow2_seq,
                    "num_warps": num_warps,
                },
            )
    return q_out, k_out, v_out, rstd_1d, is_gh


def _launch_qkv_norm_rotary_bwd(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    dv_out: torch.Tensor,
    rstd_1d: torch.Tensor,
    wq_c: torch.Tensor,
    wk_c: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dq_in: torch.Tensor | None,
    dk_in: torch.Tensor | None,
    dv_in: torch.Tensor | None,
    *,
    batch: int,
    seq_len: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    is_gh: bool,
    shared_kv: bool,
    needs_dq: bool,
    needs_dk: bool,
    needs_dv: bool,
    needs_dwq: bool,
    needs_dwk: bool,
    q_in_st: int,
    k_in_st: int,
    v_in_st: int,
    k_in_off: int,
    v_in_off: int,
    v_normed_mode: int = 0,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_tokens = batch * seq_len
    has_dq = dq_in is not None
    has_dk = dk_in is not None
    has_dv = dv_in is not None
    needs_dwq_active = needs_dwq and has_dq
    needs_dwk_active = needs_dwk and has_dk
    total_heads = (q_heads + kv_heads) if shared_kv else (q_heads + 2 * kv_heads)
    group = q_heads // kv_heads if is_gh else 1

    if has_dq:
        if dq_in.dtype != q_in.dtype:
            dq_in = dq_in.to(q_in.dtype)
        if dq_in.stride(-1) != 1:
            dq_in = dq_in.contiguous()
        if is_gh:
            dq_sb, dq_ss, dq_skv, dq_sg = dq_in.stride(0), dq_in.stride(2), dq_in.stride(1), dq_in.stride(3)
        else:
            dq_sb, dq_ss, dq_skv, dq_sg = dq_in.stride(0), dq_in.stride(2), 0, dq_in.stride(1)
    else:
        dq_in = q_in
        dq_sb = dq_ss = dq_skv = dq_sg = 0

    if has_dk:
        if dk_in.dtype != q_in.dtype:
            dk_in = dk_in.to(q_in.dtype)
        if dk_in.stride(-1) != 1:
            dk_in = dk_in.contiguous()
        dk_sb, dk_ss, dk_sh = dk_in.stride(0), dk_in.stride(2), dk_in.stride(1)
    else:
        dk_in = k_in
        dk_sb = dk_ss = dk_sh = 0

    if has_dv:
        if dv_in.dtype != q_in.dtype:
            dv_in = dv_in.to(q_in.dtype)
        if dv_in.stride(-1) != 1:
            dv_in = dv_in.contiguous()
        dv_sb, dv_ss, dv_sh = dv_in.stride(0), dv_in.stride(2), dv_in.stride(1)
    else:
        dv_in = v_in
        dv_sb = dv_ss = dv_sh = 0

    if q_in.is_cuda:
        bwd_dev_idx = q_in.device.index if q_in.device.index is not None else torch.cuda.current_device()
        sm_count = device_sm_count(bwd_dev_idx)
    else:
        bwd_dev_idx = -1
        sm_count = 1
    q_splits = 4 if (q_heads >= 16 and kv_heads <= 4) else (2 if q_heads >= 8 else 1)
    q_heads_per_split = triton.cdiv(q_heads, q_splits)
    if n_tokens <= 4096:
        max_ctas = max(1, min(sm_count, triton.cdiv(n_tokens, 8)))
    else:
        max_ctas = max(1, min(sm_count * 4, triton.cdiv(n_tokens, 4)))
    toks_per_cta = triton.cdiv(n_tokens, max_ctas)
    n_ctas = triton.cdiv(n_tokens, toks_per_cta)
    dwq_part = (
        torch.empty((n_ctas * q_splits, head_dim), dtype=torch.float32, device=q_in.device)
        if needs_dwq_active
        else q_in
    )
    dwk_part = torch.empty((n_ctas, head_dim), dtype=torch.float32, device=q_in.device) if needs_dwk_active else q_in
    single_batch = batch == 1
    pow2_seq = (not single_batch) and seq_len > 0 and (seq_len & (seq_len - 1)) == 0
    seq_shift = (seq_len.bit_length() - 1) if pow2_seq else 0
    half_dim = head_dim // 2
    num_warps = _qkv_rotary_bwd_num_warps(half_dim)
    cs_sb, cs_ss = cos.stride(0), cos.stride(1)
    cos_b_is_one = cos.shape[0] == 1
    aligned = (
        half_dim % 8 == 0
        and dq_sb % 8 == 0
        and dq_ss % 8 == 0
        and dq_skv % 8 == 0
        and dq_sg % 8 == 0
        and dk_sb % 8 == 0
        and dk_ss % 8 == 0
        and dk_sh % 8 == 0
        and dv_sb % 8 == 0
        and dv_ss % 8 == 0
        and dv_sh % 8 == 0
        and cs_sb % 8 == 0
        and cs_ss % 8 == 0
        and q_in_st % 8 == 0
        and k_in_st % 8 == 0
        and v_in_st % 8 == 0
        and k_in_off % 8 == 0
        and v_in_off % 8 == 0
    )
    cache_key = (
        "g4_qkv_norm_rotary_bwd",
        bwd_dev_idx,
        q_in.dtype,
        rstd_1d.dtype,
        wq_c.dtype,
        wk_c.dtype,
        cos.dtype,
        dwq_part.dtype,
        dwk_part.dtype,
        half_dim,
        is_gh,
        shared_kv,
        cos_b_is_one,
        has_dq,
        has_dk,
        has_dv,
        needs_dq,
        needs_dk,
        needs_dv,
        needs_dwq_active,
        needs_dwk_active,
        aligned,
        q_splits,
        single_batch,
        pow2_seq,
        num_warps,
        v_normed_mode,
    )
    max_in_elem = n_tokens * max(q_in_st, k_in_st, v_in_st)
    ptr_align = (
        (
            q_in.data_ptr()
            | k_in.data_ptr()
            | v_in.data_ptr()
            | rstd_1d.data_ptr()
            | wq_c.data_ptr()
            | wk_c.data_ptr()
            | cos.data_ptr()
            | sin.data_ptr()
            | dq_in.data_ptr()
            | dk_in.data_ptr()
            | dv_in.data_ptr()
            | dq_out.data_ptr()
            | dk_out.data_ptr()
            | dv_out.data_ptr()
            | dwq_part.data_ptr()
            | dwk_part.data_ptr()
        )
        & 15
    ) | (max(dq_sb, dk_sb, dv_sb, cs_sb, max_in_elem, n_tokens * total_heads * head_dim) >> 31)
    runtime_args = (
        q_in,
        k_in,
        v_in,
        rstd_1d,
        wq_c,
        wk_c,
        cos,
        sin,
        dq_in,
        dk_in,
        dv_in,
        dq_out,
        dk_out,
        dv_out,
        dwq_part,
        dwk_part,
        n_tokens,
        seq_len,
        seq_shift,
        q_heads,
        kv_heads,
        group,
        toks_per_cta,
        q_heads_per_split,
        dq_sb,
        dq_ss,
        dq_skv,
        dq_sg,
        dk_sb,
        dk_ss,
        dk_sh,
        dv_sb,
        dv_ss,
        dv_sh,
        cs_sb,
        cs_ss,
        q_in_st,
        k_in_st,
        v_in_st,
        k_in_off,
        v_in_off,
    )
    grid_y = (q_splits + 2) if ((not shared_kv) and needs_dv) else (q_splits + 1)
    if not try_direct_launch(
        _qkv_norm_rotary_bwd_kernel, n_ctas, grid_y, 1, cache_key, bwd_dev_idx, ptr_align, runtime_args
    ):
        launch_triton_kernel(
            _qkv_norm_rotary_bwd_kernel,
            (n_ctas, grid_y),
            cache_key,
            bwd_dev_idx,
            ptr_align,
            runtime_args,
            {
                "HALF_DIM": half_dim,
                "IS_GH": is_gh,
                "IS_SHARED_KV": shared_kv,
                "COS_B_IS_ONE": cos_b_is_one,
                "HAS_DQ": has_dq,
                "HAS_DK": has_dk,
                "HAS_DV": has_dv,
                "NEEDS_DQ": needs_dq,
                "NEEDS_DK": needs_dk,
                "NEEDS_DV": needs_dv,
                "NEEDS_DWQ": needs_dwq_active,
                "NEEDS_DWK": needs_dwk_active,
                "ALIGNED": aligned,
                "Q_SPLITS": q_splits,
                "SINGLE_BATCH": single_batch,
                "POW2_SEQ": pow2_seq,
                "V_NORMED_MODE": v_normed_mode,
                "num_warps": num_warps,
            },
        )
    dwq_out = torch.empty_like(wq_c) if needs_dwq_active else (torch.zeros_like(wq_c) if needs_dwq else None)
    dwk_out = torch.empty_like(wk_c) if needs_dwk_active else (torch.zeros_like(wk_c) if needs_dwk else None)
    if needs_dwq_active or needs_dwk_active:
        _reduce_qkv_dw(
            dwq_part if needs_dwq_active else dwk_part,
            dwq_out if needs_dwq_active else dwk_out,
            dwk_part if needs_dwk_active else dwq_part,
            dwk_out if needs_dwk_active else dwq_out,
            n_ctas,
            q_splits,
            head_dim,
            bwd_dev_idx,
            needs_dwq=needs_dwq_active,
            needs_dwk=needs_dwk_active,
        )
    return dwq_out, dwk_out


class _FusedQKVNormRotary(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv_packed: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        layout: str,
        shared_kv: bool,
        q_in_off: int = 0,
        k_in_off: int | None = None,
        v_in_off: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_c = qkv_packed.contiguous()
        wq_c = w_q.contiguous()
        wk_c = w_k.contiguous()
        batch, seq_len = qkv_c.shape[0], qkv_c.shape[1]
        total_heads = (q_heads + kv_heads) if shared_kv else (q_heads + 2 * kv_heads)
        row_st = total_heads * head_dim
        q_off = int(q_in_off)
        k_off = (q_heads * head_dim) if k_in_off is None else int(k_in_off)
        v_off = ((q_heads + kv_heads) * head_dim) if v_in_off is None else int(v_in_off)
        q_view = qkv_c[:, :, q_off:] if q_off > 0 else qkv_c
        save_rstd = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
        q_out, k_out, v_out, rstd_1d, is_gh = _launch_qkv_norm_rotary_fwd(
            q_view,
            qkv_c,
            qkv_c,
            wq_c,
            wk_c,
            cos,
            sin,
            eps,
            batch,
            seq_len,
            q_heads,
            kv_heads,
            head_dim,
            layout,
            shared_kv=shared_kv,
            save_rstd=save_rstd,
            q_in_st=row_st,
            k_in_st=row_st,
            v_in_st=row_st,
            k_in_off=k_off,
            v_in_off=v_off,
        )
        if save_rstd:
            ctx.save_for_backward(qkv_c, rstd_1d, wq_c, wk_c, cos, sin)
            ctx.meta = (batch, seq_len, q_heads, kv_heads, head_dim, is_gh, shared_kv, q_off, k_off, v_off)
        return q_out, k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(ctx, dq_in: torch.Tensor | None, dk_in: torch.Tensor | None, dv_in: torch.Tensor | None):
        needs_dqkv, needs_dwq, needs_dwk = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        qkv_c, rstd_1d, wq_c, wk_c, cos, sin = ctx.saved_tensors
        batch, seq_len, q_heads, kv_heads, head_dim, is_gh, shared_kv, q_off, k_off, v_off = ctx.meta
        n_tokens = batch * seq_len
        has_dq, has_dk, has_dv = dq_in is not None, dk_in is not None, dv_in is not None
        if (
            n_tokens == 0
            or not (has_dq or has_dk or has_dv)
            or not (needs_dqkv or (needs_dwq and has_dq) or (needs_dwk and has_dk))
        ):
            return (
                torch.zeros_like(qkv_c) if needs_dqkv else None,
                torch.zeros_like(wq_c) if needs_dwq else None,
                torch.zeros_like(wk_c) if needs_dwk else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        total_heads = (q_heads + kv_heads) if shared_kv else (q_heads + 2 * kv_heads)
        row_st = total_heads * head_dim
        dqkv_out = torch.empty_like(qkv_c) if needs_dqkv else qkv_c
        q_view = qkv_c[:, :, q_off:] if q_off > 0 else qkv_c
        dq_view = dqkv_out[:, :, q_off:] if q_off > 0 else dqkv_out
        dwq_out, dwk_out = _launch_qkv_norm_rotary_bwd(
            q_view,
            qkv_c,
            qkv_c,
            dq_view,
            dqkv_out,
            dqkv_out,
            rstd_1d,
            wq_c,
            wk_c,
            cos,
            sin,
            dq_in,
            dk_in,
            dv_in,
            batch=batch,
            seq_len=seq_len,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            is_gh=is_gh,
            shared_kv=shared_kv,
            needs_dq=needs_dqkv,
            needs_dk=needs_dqkv,
            needs_dv=needs_dqkv and not shared_kv,
            needs_dwq=needs_dwq,
            needs_dwk=needs_dwk,
            q_in_st=row_st,
            k_in_st=row_st,
            v_in_st=row_st,
            k_in_off=k_off,
            v_in_off=v_off,
        )
        return (
            dqkv_out if needs_dqkv else None,
            dwq_out,
            dwk_out,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedQKVNormRotaryQAndKV(torch.autograd.Function):
    """Fused Q/K/V RMSNorm + RoPE over separate ``q_raw`` and stacked ``kv_packed`` (``[K;V]`` or ``[V;K]``),
    sharing the exact same Triton kernel binary as :class:`_FusedQKVNormRotary`."""

    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        kv_packed: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        layout: str,
        v_first: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_c = q_raw.contiguous()
        kv_c = kv_packed.contiguous()
        wq_c = w_q.contiguous()
        wk_c = w_k.contiguous()
        batch, seq_len = q_c.shape[0], q_c.shape[1]
        q_st = q_heads * head_dim
        kv_dim = kv_heads * head_dim
        kv_st = 2 * kv_dim
        k_off = kv_dim if v_first else 0
        v_off = 0 if v_first else kv_dim
        save_rstd = bool(
            ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3]
        )
        q_out, k_out, v_out, rstd_1d, is_gh = _launch_qkv_norm_rotary_fwd(
            q_c,
            kv_c,
            kv_c,
            wq_c,
            wk_c,
            cos,
            sin,
            eps,
            batch,
            seq_len,
            q_heads,
            kv_heads,
            head_dim,
            layout,
            shared_kv=False,
            save_rstd=save_rstd,
            q_in_st=q_st,
            k_in_st=kv_st,
            v_in_st=kv_st,
            k_in_off=k_off,
            v_in_off=v_off,
        )
        if save_rstd:
            ctx.save_for_backward(q_c, kv_c, rstd_1d, wq_c, wk_c, cos, sin)
            ctx.meta = (batch, seq_len, q_heads, kv_heads, head_dim, is_gh, k_off, v_off)
        return q_out, k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(ctx, dq_in: torch.Tensor | None, dk_in: torch.Tensor | None, dv_in: torch.Tensor | None):
        needs_dq, needs_dkv, needs_dwq, needs_dwk = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.needs_input_grad[2],
            ctx.needs_input_grad[3],
        )
        q_c, kv_c, rstd_1d, wq_c, wk_c, cos, sin = ctx.saved_tensors
        batch, seq_len, q_heads, kv_heads, head_dim, is_gh, k_off, v_off = ctx.meta
        n_tokens = batch * seq_len
        has_dq, has_dk, has_dv = dq_in is not None, dk_in is not None, dv_in is not None
        if (
            n_tokens == 0
            or not (has_dq or has_dk or has_dv)
            or not (needs_dq or needs_dkv or (needs_dwq and has_dq) or (needs_dwk and has_dk))
        ):
            return (
                torch.zeros_like(q_c) if needs_dq else None,
                torch.zeros_like(kv_c) if needs_dkv else None,
                torch.zeros_like(wq_c) if needs_dwq else None,
                torch.zeros_like(wk_c) if needs_dwk else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        dq_out = torch.empty_like(q_c) if needs_dq else q_c
        dkv_out = torch.empty_like(kv_c) if needs_dkv else kv_c
        dwq_out, dwk_out = _launch_qkv_norm_rotary_bwd(
            q_c,
            kv_c,
            kv_c,
            dq_out,
            dkv_out,
            dkv_out,
            rstd_1d,
            wq_c,
            wk_c,
            cos,
            sin,
            dq_in,
            dk_in,
            dv_in,
            batch=batch,
            seq_len=seq_len,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            is_gh=is_gh,
            shared_kv=False,
            needs_dq=needs_dq,
            needs_dk=needs_dkv,
            needs_dv=needs_dkv,
            needs_dwq=needs_dwq,
            needs_dwk=needs_dwk,
            q_in_st=q_heads * head_dim,
            k_in_st=2 * kv_heads * head_dim,
            v_in_st=2 * kv_heads * head_dim,
            k_in_off=k_off,
            v_in_off=v_off,
        )
        return (
            dq_out if needs_dq else None,
            dkv_out if needs_dkv else None,
            dwq_out,
            dwk_out,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedQKVNormRotarySep(torch.autograd.Function):
    """Separate-pointer variant of :class:`_FusedQKVNormRotary` accepting distinct ``(q_raw, k_raw[, v_raw])`` tensors
    (e.g. under FSDP2 where unsharded weights live in separate storages) while sharing the exact same Triton binary."""

    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor | None,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        layout: str,
        shared_kv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_c = q_raw.contiguous()
        k_c = k_raw.contiguous()
        v_c = k_c if shared_kv else v_raw.contiguous()
        wq_c = w_q.contiguous()
        wk_c = w_k.contiguous()
        batch, seq_len = q_c.shape[0], q_c.shape[1]
        save_rstd = bool(
            ctx.needs_input_grad[0]
            or ctx.needs_input_grad[1]
            or (not shared_kv and ctx.needs_input_grad[2])
            or ctx.needs_input_grad[3]
            or ctx.needs_input_grad[4]
        )
        q_out, k_out, v_out, rstd_1d, is_gh = _launch_qkv_norm_rotary_fwd(
            q_c,
            k_c,
            v_c,
            wq_c,
            wk_c,
            cos,
            sin,
            eps,
            batch,
            seq_len,
            q_heads,
            kv_heads,
            head_dim,
            layout,
            shared_kv=shared_kv,
            save_rstd=save_rstd,
            q_in_st=q_heads * head_dim,
            k_in_st=kv_heads * head_dim,
            v_in_st=kv_heads * head_dim,
            k_in_off=0,
            v_in_off=0,
        )
        if save_rstd:
            if not shared_kv:
                if layout == "bshd":
                    v_saved = v_out.transpose(1, 2)
                    v_normed_mode = 1
                else:
                    v_saved = v_out
                    v_normed_mode = 2
            else:
                v_saved = v_c
                v_normed_mode = 0
            ctx.save_for_backward(q_c, k_c, v_saved, rstd_1d, wq_c, wk_c, cos, sin)
            ctx.meta = (batch, seq_len, q_heads, kv_heads, head_dim, is_gh, shared_kv, v_normed_mode)
        return q_out, k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(ctx, dq_in: torch.Tensor | None, dk_in: torch.Tensor | None, dv_in: torch.Tensor | None):
        needs_dq, needs_dk, needs_dv_in, needs_dwq, needs_dwk = ctx.needs_input_grad[:5]
        q_c, k_c, v_saved, rstd_1d, wq_c, wk_c, cos, sin = ctx.saved_tensors
        batch, seq_len, q_heads, kv_heads, head_dim, is_gh, shared_kv, v_normed_mode = ctx.meta
        needs_dv = needs_dv_in and not shared_kv
        n_tokens = batch * seq_len
        has_dq, has_dk, has_dv = dq_in is not None, dk_in is not None, dv_in is not None
        if (
            n_tokens == 0
            or not (has_dq or has_dk or has_dv)
            or not (needs_dq or needs_dk or needs_dv or (needs_dwq and has_dq) or (needs_dwk and has_dk))
        ):
            return (
                torch.zeros_like(q_c) if needs_dq else None,
                torch.zeros_like(k_c) if needs_dk else None,
                torch.zeros((batch, seq_len, kv_heads * head_dim), device=v_saved.device, dtype=v_saved.dtype)
                if needs_dv
                else None,
                torch.zeros_like(wq_c) if needs_dwq else None,
                torch.zeros_like(wk_c) if needs_dwk else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        dq_out = torch.empty_like(q_c) if needs_dq else q_c
        dk_out = torch.empty_like(k_c) if needs_dk else k_c
        dv_out = (
            torch.empty((batch, seq_len, kv_heads * head_dim), device=v_saved.device, dtype=v_saved.dtype)
            if needs_dv
            else v_saved
        )
        dwq_out, dwk_out = _launch_qkv_norm_rotary_bwd(
            q_c,
            k_c,
            v_saved,
            dq_out,
            dk_out,
            dv_out,
            rstd_1d,
            wq_c,
            wk_c,
            cos,
            sin,
            dq_in,
            dk_in,
            dv_in,
            batch=batch,
            seq_len=seq_len,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            is_gh=is_gh,
            shared_kv=shared_kv,
            needs_dq=needs_dq,
            needs_dk=needs_dk,
            needs_dv=needs_dv,
            needs_dwq=needs_dwq,
            needs_dwk=needs_dwk,
            q_in_st=q_heads * head_dim,
            k_in_st=kv_heads * head_dim,
            v_in_st=kv_heads * head_dim,
            k_in_off=0,
            v_in_off=0,
            v_normed_mode=v_normed_mode,
        )
        return (
            dq_out if needs_dq else None,
            dk_out if needs_dk else None,
            dv_out if needs_dv else None,
            dwq_out,
            dwk_out,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedQKVNormRotaryQKAndV(torch.autograd.Function):
    """Fused Q/K/V RMSNorm + RoPE over packed ``qk_packed`` (``[Q;K]`` or ``[K;Q]``) and separate ``v_raw``,
    saving ``v_out`` (shared with FlashAttention) instead of ``v_raw`` to drop ``v_raw`` across backward."""

    @staticmethod
    def forward(
        ctx,
        qk_packed: torch.Tensor,
        v_raw: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        layout: str,
        k_first: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qk_c = qk_packed.contiguous()
        v_c = v_raw.contiguous()
        wq_c = w_q.contiguous()
        wk_c = w_k.contiguous()
        batch, seq_len = qk_c.shape[0], qk_c.shape[1]
        q_dim = q_heads * head_dim
        kv_dim = kv_heads * head_dim
        qk_st = q_dim + kv_dim
        q_off = kv_dim if k_first else 0
        k_off = 0 if k_first else q_dim
        q_view = qk_c[:, :, q_off:] if q_off > 0 else qk_c
        save_rstd = bool(
            ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3]
        )
        q_out, k_out, v_out, rstd_1d, is_gh = _launch_qkv_norm_rotary_fwd(
            q_view,
            qk_c,
            v_c,
            wq_c,
            wk_c,
            cos,
            sin,
            eps,
            batch,
            seq_len,
            q_heads,
            kv_heads,
            head_dim,
            layout,
            shared_kv=False,
            save_rstd=save_rstd,
            q_in_st=qk_st,
            k_in_st=qk_st,
            v_in_st=kv_dim,
            k_in_off=k_off,
            v_in_off=0,
        )
        if save_rstd:
            if layout == "bshd":
                v_saved = v_out.transpose(1, 2)
                v_normed_mode = 1
            else:
                v_saved = v_out
                v_normed_mode = 2
            ctx.save_for_backward(qk_c, v_saved, rstd_1d, wq_c, wk_c, cos, sin)
            ctx.meta = (batch, seq_len, q_heads, kv_heads, head_dim, is_gh, q_off, k_off, v_normed_mode)
        return q_out, k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(ctx, dq_in: torch.Tensor | None, dk_in: torch.Tensor | None, dv_in: torch.Tensor | None):
        needs_dqk, needs_dv, needs_dwq, needs_dwk = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.needs_input_grad[2],
            ctx.needs_input_grad[3],
        )
        qk_c, v_saved, rstd_1d, wq_c, wk_c, cos, sin = ctx.saved_tensors
        batch, seq_len, q_heads, kv_heads, head_dim, is_gh, q_off, k_off, v_normed_mode = ctx.meta
        n_tokens = batch * seq_len
        has_dq, has_dk, has_dv = dq_in is not None, dk_in is not None, dv_in is not None
        if (
            n_tokens == 0
            or not (has_dq or has_dk or has_dv)
            or not (needs_dqk or needs_dv or (needs_dwq and has_dq) or (needs_dwk and has_dk))
        ):
            return (
                torch.zeros_like(qk_c) if needs_dqk else None,
                torch.zeros((batch, seq_len, kv_heads * head_dim), device=v_saved.device, dtype=v_saved.dtype)
                if needs_dv
                else None,
                torch.zeros_like(wq_c) if needs_dwq else None,
                torch.zeros_like(wk_c) if needs_dwk else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        qk_st = (q_heads + kv_heads) * head_dim
        dqk_out = torch.empty_like(qk_c) if needs_dqk else qk_c
        dv_out = (
            torch.empty((batch, seq_len, kv_heads * head_dim), device=v_saved.device, dtype=v_saved.dtype)
            if needs_dv
            else v_saved
        )
        q_view = qk_c[:, :, q_off:] if q_off > 0 else qk_c
        dq_view = dqk_out[:, :, q_off:] if q_off > 0 else dqk_out
        dwq_out, dwk_out = _launch_qkv_norm_rotary_bwd(
            q_view,
            qk_c,
            v_saved,
            dq_view,
            dqk_out,
            dv_out,
            rstd_1d,
            wq_c,
            wk_c,
            cos,
            sin,
            dq_in,
            dk_in,
            dv_in,
            batch=batch,
            seq_len=seq_len,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            is_gh=is_gh,
            shared_kv=False,
            needs_dq=needs_dqk,
            needs_dk=needs_dqk,
            needs_dv=needs_dv,
            needs_dwq=needs_dwq,
            needs_dwk=needs_dwk,
            q_in_st=qk_st,
            k_in_st=qk_st,
            v_in_st=kv_heads * head_dim,
            k_in_off=k_off,
            v_in_off=0,
            v_normed_mode=v_normed_mode,
        )
        return (
            dqk_out if needs_dqk else None,
            dv_out if needs_dv else None,
            dwq_out,
            dwk_out,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _ReplayFusedQKVNormRotary(torch.autograd.Function):
    """Zero-kernel Pass-2 replay for :class:`_FusedQKVNormRotary` reusing Pass-1 ``(q, k, v, rstd)``."""

    @staticmethod
    def forward(
        ctx,
        qkv_packed: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        saved_q: torch.Tensor,
        saved_k: torch.Tensor,
        saved_v: torch.Tensor,
        saved_rstd: torch.Tensor,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        layout: str,
        shared_kv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        q_d, k_d, v_d, r_d = saved_q.detach(), saved_k.detach(), saved_v.detach(), saved_rstd.detach()
        if q_d.is_cuda:
            stream = torch.cuda.current_stream(q_d.device)
            q_d.record_stream(stream)
            k_d.record_stream(stream)
            v_d.record_stream(stream)
            r_d.record_stream(stream)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            qkv_c = qkv_packed.contiguous()
            r_c = r_d if (r_d.is_contiguous() and r_d.dtype == torch.float32) else r_d.to(torch.float32).contiguous()
            ctx.save_for_backward(qkv_c, r_c, w_q.contiguous(), w_k.contiguous(), cos, sin)
            ctx.meta = (qkv_c.shape[0], qkv_c.shape[1], q_heads, kv_heads, head_dim, layout == "gh_bhsd", shared_kv)
        return q_d.view_as(q_d), k_d.view_as(k_d), v_d.view_as(v_d)

    @staticmethod
    @once_differentiable
    def backward(ctx, dq_in: torch.Tensor | None, dk_in: torch.Tensor | None, dv_in: torch.Tensor | None):
        dqkv, dwq, dwk, *_ = _FusedQKVNormRotary.backward(ctx, dq_in, dk_in, dv_in)
        return dqkv, dwq, dwk, None, None, None, None, None, None, None, None, None, None, None


class _ReplayFusedQKVNormRotarySep(torch.autograd.Function):
    """Zero-kernel Pass-2 replay for :class:`_FusedQKVNormRotarySep` reusing Pass-1 ``(q, k, v, rstd)``."""

    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor | None,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        saved_q: torch.Tensor,
        saved_k: torch.Tensor,
        saved_v: torch.Tensor,
        saved_rstd: torch.Tensor,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        layout: str,
        shared_kv: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        q_d, k_d, v_d, r_d = saved_q.detach(), saved_k.detach(), saved_v.detach(), saved_rstd.detach()
        if q_d.is_cuda:
            stream = torch.cuda.current_stream(q_d.device)
            q_d.record_stream(stream)
            k_d.record_stream(stream)
            v_d.record_stream(stream)
            r_d.record_stream(stream)
        if any(ctx.needs_input_grad[:5]):
            q_c = q_raw.contiguous()
            k_c = k_raw.contiguous()
            v_c = k_c if shared_kv else v_raw.contiguous()
            r_c = r_d if (r_d.is_contiguous() and r_d.dtype == torch.float32) else r_d.to(torch.float32).contiguous()
            ctx.save_for_backward(q_c, k_c, v_c, r_c, w_q.contiguous(), w_k.contiguous(), cos, sin)
            ctx.meta = (q_c.shape[0], q_c.shape[1], q_heads, kv_heads, head_dim, layout == "gh_bhsd", shared_kv, 0)
        return q_d.view_as(q_d), k_d.view_as(k_d), v_d.view_as(v_d)

    @staticmethod
    @once_differentiable
    def backward(ctx, dq_in: torch.Tensor | None, dk_in: torch.Tensor | None, dv_in: torch.Tensor | None):
        dq, dk, dv, dwq, dwk, *_ = _FusedQKVNormRotarySep.backward(ctx, dq_in, dk_in, dv_in)
        return dq, dk, dv, dwq, dwk, None, None, None, None, None, None, None, None, None, None, None


def _supports_qkv_norm_rotary(
    packed: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    layout: str,
    *,
    shared_kv: bool,
) -> bool:
    total_heads = (q_heads + kv_heads) if shared_kv else (q_heads + 2 * kv_heads)
    return (
        uses_gemma4_fused_layer()
        and type(packed) is torch.Tensor
        and packed.is_cuda
        and w_q.is_cuda
        and w_k.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and packed.device == w_q.device == w_k.device == cos.device == sin.device
        and packed.ndim == 3
        and q_heads > 0
        and kv_heads > 0
        and packed.shape[-1] == total_heads * head_dim
        and packed.dtype in QKV_ROTARY_DTYPES
        and packed.dtype == w_q.dtype == w_k.dtype == cos.dtype == sin.dtype
        and type(w_q.data) is torch.Tensor
        and type(w_k.data) is torch.Tensor
        and w_q.shape == (head_dim,)
        and w_k.shape == (head_dim,)
        and QKV_ROTARY_MIN_HEAD_DIM <= head_dim <= QKV_ROTARY_MAX_HEAD_DIM
        and (head_dim & (head_dim - 1)) == 0
        and cos.ndim == 3
        and sin.ndim == 3
        and cos.shape == sin.shape
        and cos.shape[-1] == head_dim
        and cos.shape[1] == packed.shape[1]
        and cos.shape[0] in (1, packed.shape[0])
        and cos.stride(-1) == 1
        and sin.stride(-1) == 1
        and cos.stride() == sin.stride()
        and not cos.requires_grad
        and not sin.requires_grad
        and layout in ("bhsd", "bshd", "gh_bhsd")
        and (layout != "gh_bhsd" or q_heads % kv_heads == 0)
    )


def _rotary_eager_bshd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos.unsqueeze(2)) + (rot * sin.unsqueeze(2))


def _format_qkv_layout(
    q_bshd: torch.Tensor, k_bshd: torch.Tensor, v_bshd: torch.Tensor, layout: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if layout == "bshd":
        return (
            q_bshd.contiguous().transpose(1, 2),
            k_bshd.contiguous().transpose(1, 2),
            v_bshd.contiguous().transpose(1, 2),
        )
    if layout == "gh_bhsd":
        batch, seq_len, q_heads, head_dim = q_bshd.shape
        kv_heads = k_bshd.shape[2]
        q_gh = q_bshd.view(batch, seq_len, kv_heads, q_heads // kv_heads, head_dim).transpose(1, 2).contiguous()
        return q_gh, k_bshd.transpose(1, 2).contiguous(), v_bshd.transpose(1, 2).contiguous()
    return (
        q_bshd.transpose(1, 2).contiguous(),
        k_bshd.transpose(1, 2).contiguous(),
        v_bshd.transpose(1, 2).contiguous(),
    )


def fused_qkv_rmsnorm_rotary(
    qkv_packed: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    layout: str = "bhsd",
    q_in_off: int = 0,
    k_in_off: int | None = None,
    v_in_off: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused single-pass Q/K/V RMSNorm + exact RoPE + attention-layout store over stacked ``[B, S, (H_q+2*H_kv)*D]``."""
    q_w, kv_w = q_heads * head_dim, kv_heads * head_dim
    k_off = q_w if k_in_off is None else k_in_off
    v_off = (q_w + kv_w) if v_in_off is None else v_in_off
    row_dim = qkv_packed.shape[-1] if qkv_packed.ndim >= 1 else 0
    valid_offs = (
        q_in_off >= 0
        and k_off >= 0
        and v_off >= 0
        and q_in_off + q_w <= row_dim
        and k_off + kv_w <= row_dim
        and v_off + kv_w <= row_dim
    )
    if valid_offs and _supports_qkv_norm_rotary(
        qkv_packed, w_q, w_k, cos, sin, q_heads, kv_heads, head_dim, layout, shared_kv=False
    ):
        return _FusedQKVNormRotary.apply(
            qkv_packed, w_q, w_k, cos, sin, eps, q_heads, kv_heads, head_dim, layout, False, q_in_off, k_off, v_off
        )
    batch, seq_len = qkv_packed.shape[0], qkv_packed.shape[1]
    q_raw = qkv_packed.narrow(-1, q_in_off, q_w)
    k_raw = qkv_packed.narrow(-1, k_off, kv_w)
    v_raw = qkv_packed.narrow(-1, v_off, kv_w)
    q_view = q_raw.reshape(batch, seq_len, q_heads, head_dim)
    k_view = k_raw.reshape(batch, seq_len, kv_heads, head_dim)
    v_view = v_raw.reshape(batch, seq_len, kv_heads, head_dim)
    if q_view.dtype == w_q.dtype:
        q_bshd = torch.nn.functional.rms_norm(q_view, (head_dim,), w_q, eps)
    else:
        q_bshd = torch.nn.functional.rms_norm(q_view.float(), (head_dim,), w_q.float(), eps).type_as(q_view)
    if k_view.dtype == w_k.dtype:
        k_bshd = torch.nn.functional.rms_norm(k_view, (head_dim,), w_k, eps)
    else:
        k_bshd = torch.nn.functional.rms_norm(k_view.float(), (head_dim,), w_k.float(), eps).type_as(k_view)
    v_bshd = torch.nn.functional.rms_norm(v_view, (head_dim,), None, eps)
    return _format_qkv_layout(
        _rotary_eager_bshd(q_bshd, cos, sin), _rotary_eager_bshd(k_bshd, cos, sin), v_bshd, layout
    )


def fused_qkv_rmsnorm_rotary_q_and_kv(
    q_raw: torch.Tensor,
    kv_packed: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    layout: str = "bhsd",
    v_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K/V RMSNorm + RoPE over separate ``q_raw`` and stacked ``kv_packed`` (``[K;V]`` or ``[V;K]``)."""
    kv_w = kv_heads * head_dim
    if (
        type(kv_packed) is torch.Tensor
        and kv_packed.ndim == 3
        and kv_packed.shape[-1] == 2 * kv_w
        and _supports_qkv_norm_rotary_sep(
            q_raw,
            kv_packed.narrow(-1, 0, kv_w),
            kv_packed.narrow(-1, kv_w, kv_w),
            w_q,
            w_k,
            cos,
            sin,
            q_heads,
            kv_heads,
            head_dim,
            layout,
            shared_kv=False,
        )
    ):
        return _FusedQKVNormRotaryQAndKV.apply(
            q_raw, kv_packed, w_q, w_k, cos, sin, eps, q_heads, kv_heads, head_dim, layout, v_first
        )
    batch, seq_len = q_raw.shape[0], q_raw.shape[1]
    k_raw, v_raw = (
        (kv_packed.narrow(-1, kv_w, kv_w), kv_packed.narrow(-1, 0, kv_w))
        if v_first
        else (
            kv_packed.narrow(-1, 0, kv_w),
            kv_packed.narrow(-1, kv_w, kv_w),
        )
    )
    q_view = q_raw.reshape(batch, seq_len, q_heads, head_dim)
    k_view = k_raw.reshape(batch, seq_len, kv_heads, head_dim)
    v_view = v_raw.reshape(batch, seq_len, kv_heads, head_dim)
    if q_view.dtype == w_q.dtype:
        q_bshd = torch.nn.functional.rms_norm(q_view, (head_dim,), w_q, eps)
    else:
        q_bshd = torch.nn.functional.rms_norm(q_view.float(), (head_dim,), w_q.float(), eps).type_as(q_view)
    if k_view.dtype == w_k.dtype:
        k_bshd = torch.nn.functional.rms_norm(k_view, (head_dim,), w_k, eps)
    else:
        k_bshd = torch.nn.functional.rms_norm(k_view.float(), (head_dim,), w_k.float(), eps).type_as(k_view)
    v_bshd = torch.nn.functional.rms_norm(v_view, (head_dim,), None, eps)
    return _format_qkv_layout(
        _rotary_eager_bshd(q_bshd, cos, sin), _rotary_eager_bshd(k_bshd, cos, sin), v_bshd, layout
    )


def fused_qkv_rmsnorm_rotary_qk_and_v(
    qk_packed: torch.Tensor,
    v_raw: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    layout: str = "bhsd",
    k_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused single-pass Q/K/V RMSNorm + RoPE over packed ``qk_packed`` (``[Q;K]`` or ``[K;Q]``) and separate
    ``v_raw``, dropping ``v_raw`` across backward by reusing ``v_out``."""
    q_w, kv_w = q_heads * head_dim, kv_heads * head_dim
    if (
        type(qk_packed) is torch.Tensor
        and qk_packed.ndim == 3
        and qk_packed.shape[-1] == q_w + kv_w
        and _supports_qkv_norm_rotary_sep(
            qk_packed.narrow(-1, kv_w if k_first else 0, q_w),
            qk_packed.narrow(-1, 0 if k_first else q_w, kv_w),
            v_raw,
            w_q,
            w_k,
            cos,
            sin,
            q_heads,
            kv_heads,
            head_dim,
            layout,
            shared_kv=False,
        )
    ):
        return _FusedQKVNormRotaryQKAndV.apply(
            qk_packed, v_raw, w_q, w_k, cos, sin, eps, q_heads, kv_heads, head_dim, layout, k_first
        )
    batch, seq_len = qk_packed.shape[0], qk_packed.shape[1]
    q_raw, k_raw = (
        (qk_packed.narrow(-1, kv_w, q_w), qk_packed.narrow(-1, 0, kv_w))
        if k_first
        else (qk_packed.narrow(-1, 0, q_w), qk_packed.narrow(-1, q_w, kv_w))
    )
    q_view = q_raw.reshape(batch, seq_len, q_heads, head_dim)
    k_view = k_raw.reshape(batch, seq_len, kv_heads, head_dim)
    v_view = v_raw.reshape(batch, seq_len, kv_heads, head_dim)
    q_bshd = (
        torch.nn.functional.rms_norm(q_view, (head_dim,), w_q, eps)
        if q_view.dtype == w_q.dtype
        else torch.nn.functional.rms_norm(q_view.float(), (head_dim,), w_q.float(), eps).type_as(q_view)
    )
    k_bshd = (
        torch.nn.functional.rms_norm(k_view, (head_dim,), w_k, eps)
        if k_view.dtype == w_k.dtype
        else torch.nn.functional.rms_norm(k_view.float(), (head_dim,), w_k.float(), eps).type_as(k_view)
    )
    v_bshd = torch.nn.functional.rms_norm(v_view, (head_dim,), None, eps)
    return _format_qkv_layout(
        _rotary_eager_bshd(q_bshd, cos, sin), _rotary_eager_bshd(k_bshd, cos, sin), v_bshd, layout
    )


def fused_qk_shared_rmsnorm_rotary(
    qk_packed: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    layout: str = "bhsd",
    q_in_off: int = 0,
    k_in_off: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused single-pass Q/K/V-shared RMSNorm + exact RoPE + layout store over stacked ``[B, S, (H_q+H_kv)*D]``."""
    q_w, kv_w = q_heads * head_dim, kv_heads * head_dim
    k_off = q_w if k_in_off is None else k_in_off
    row_dim = qk_packed.shape[-1] if qk_packed.ndim >= 1 else 0
    valid_offs = q_in_off >= 0 and k_off >= 0 and q_in_off + q_w <= row_dim and k_off + kv_w <= row_dim
    if valid_offs and _supports_qkv_norm_rotary(
        qk_packed, w_q, w_k, cos, sin, q_heads, kv_heads, head_dim, layout, shared_kv=True
    ):
        return _FusedQKVNormRotary.apply(
            qk_packed, w_q, w_k, cos, sin, eps, q_heads, kv_heads, head_dim, layout, True, q_in_off, k_off, k_off
        )
    batch, seq_len = qk_packed.shape[0], qk_packed.shape[1]
    q_raw = qk_packed.narrow(-1, q_in_off, q_w)
    k_raw = qk_packed.narrow(-1, k_off, kv_w)
    q_view = q_raw.reshape(batch, seq_len, q_heads, head_dim)
    k_view = k_raw.reshape(batch, seq_len, kv_heads, head_dim)
    if q_view.dtype == w_q.dtype:
        q_bshd = torch.nn.functional.rms_norm(q_view, (head_dim,), w_q, eps)
    else:
        q_bshd = torch.nn.functional.rms_norm(q_view.float(), (head_dim,), w_q.float(), eps).type_as(q_view)
    if k_view.dtype == w_k.dtype:
        k_bshd = torch.nn.functional.rms_norm(k_view, (head_dim,), w_k, eps)
    else:
        k_bshd = torch.nn.functional.rms_norm(k_view.float(), (head_dim,), w_k.float(), eps).type_as(k_view)
    v_bshd = torch.nn.functional.rms_norm(k_view, (head_dim,), None, eps)
    return _format_qkv_layout(
        _rotary_eager_bshd(q_bshd, cos, sin), _rotary_eager_bshd(k_bshd, cos, sin), v_bshd, layout
    )


def _supports_qkv_norm_rotary_sep(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor | None,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    layout: str,
    *,
    shared_kv: bool,
) -> bool:
    if not (
        uses_gemma4_fused_layer()
        and type(q_raw) is torch.Tensor
        and type(k_raw) is torch.Tensor
        and (shared_kv or type(v_raw) is torch.Tensor)
        and q_raw.is_cuda
        and k_raw.is_cuda
        and (shared_kv or v_raw.is_cuda)
        and w_q.is_cuda
        and w_k.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and q_raw.device == k_raw.device == w_q.device == w_k.device == cos.device == sin.device
        and (shared_kv or v_raw.device == q_raw.device)
        and q_raw.ndim == 3
        and k_raw.ndim == 3
        and (shared_kv or v_raw.ndim == 3)
        and q_heads > 0
        and kv_heads > 0
        and q_raw.shape[:2] == k_raw.shape[:2]
        and (shared_kv or v_raw.shape[:2] == q_raw.shape[:2])
        and q_raw.shape[-1] == q_heads * head_dim
        and k_raw.shape[-1] == kv_heads * head_dim
        and (shared_kv or v_raw.shape[-1] == kv_heads * head_dim)
        and q_raw.dtype in QKV_ROTARY_DTYPES
        and q_raw.dtype == k_raw.dtype == w_q.dtype == w_k.dtype == cos.dtype == sin.dtype
        and (shared_kv or v_raw.dtype == q_raw.dtype)
    ):
        return False
    return (
        type(w_q.data) is torch.Tensor
        and type(w_k.data) is torch.Tensor
        and w_q.shape == (head_dim,)
        and w_k.shape == (head_dim,)
        and QKV_ROTARY_MIN_HEAD_DIM <= head_dim <= QKV_ROTARY_MAX_HEAD_DIM
        and (head_dim & (head_dim - 1)) == 0
        and cos.ndim == 3
        and sin.ndim == 3
        and cos.shape == sin.shape
        and cos.shape[-1] == head_dim
        and cos.shape[1] == q_raw.shape[1]
        and cos.shape[0] in (1, q_raw.shape[0])
        and cos.stride(-1) == 1
        and sin.stride(-1) == 1
        and cos.stride() == sin.stride()
        and not cos.requires_grad
        and not sin.requires_grad
        and layout in ("bhsd", "bshd", "gh_bhsd")
        and (layout != "gh_bhsd" or q_heads % kv_heads == 0)
    )


def fused_qkv_rmsnorm_rotary_sep(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    layout: str = "bhsd",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused single-pass Q/K/V RMSNorm + RoPE + layout store over separate ``(q_raw, k_raw, v_raw)`` tensors."""
    if _supports_qkv_norm_rotary_sep(
        q_raw, k_raw, v_raw, w_q, w_k, cos, sin, q_heads, kv_heads, head_dim, layout, shared_kv=False
    ):
        return _FusedQKVNormRotarySep.apply(
            q_raw, k_raw, v_raw, w_q, w_k, cos, sin, eps, q_heads, kv_heads, head_dim, layout, False
        )
    batch, seq_len = q_raw.shape[0], q_raw.shape[1]
    q_view = q_raw.reshape(batch, seq_len, q_heads, head_dim)
    k_view = k_raw.reshape(batch, seq_len, kv_heads, head_dim)
    v_view = v_raw.reshape(batch, seq_len, kv_heads, head_dim)
    q_bshd = (
        torch.nn.functional.rms_norm(q_view, (head_dim,), w_q, eps)
        if q_view.dtype == w_q.dtype
        else torch.nn.functional.rms_norm(q_view.float(), (head_dim,), w_q.float(), eps).type_as(q_view)
    )
    k_bshd = (
        torch.nn.functional.rms_norm(k_view, (head_dim,), w_k, eps)
        if k_view.dtype == w_k.dtype
        else torch.nn.functional.rms_norm(k_view.float(), (head_dim,), w_k.float(), eps).type_as(k_view)
    )
    v_bshd = torch.nn.functional.rms_norm(v_view, (head_dim,), None, eps)
    return _format_qkv_layout(
        _rotary_eager_bshd(q_bshd, cos, sin), _rotary_eager_bshd(k_bshd, cos, sin), v_bshd, layout
    )


def fused_qk_shared_rmsnorm_rotary_sep(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    layout: str = "bhsd",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused single-pass Q/K/V-shared RMSNorm + RoPE + layout store over separate ``(q_raw, k_raw)`` tensors."""
    if _supports_qkv_norm_rotary_sep(
        q_raw, k_raw, None, w_q, w_k, cos, sin, q_heads, kv_heads, head_dim, layout, shared_kv=True
    ):
        return _FusedQKVNormRotarySep.apply(
            q_raw, k_raw, None, w_q, w_k, cos, sin, eps, q_heads, kv_heads, head_dim, layout, True
        )
    batch, seq_len = q_raw.shape[0], q_raw.shape[1]
    q_view = q_raw.reshape(batch, seq_len, q_heads, head_dim)
    k_view = k_raw.reshape(batch, seq_len, kv_heads, head_dim)
    q_bshd = (
        torch.nn.functional.rms_norm(q_view, (head_dim,), w_q, eps)
        if q_view.dtype == w_q.dtype
        else torch.nn.functional.rms_norm(q_view.float(), (head_dim,), w_q.float(), eps).type_as(q_view)
    )
    k_bshd = (
        torch.nn.functional.rms_norm(k_view, (head_dim,), w_k, eps)
        if k_view.dtype == w_k.dtype
        else torch.nn.functional.rms_norm(k_view.float(), (head_dim,), w_k.float(), eps).type_as(k_view)
    )
    v_bshd = torch.nn.functional.rms_norm(k_view, (head_dim,), None, eps)
    return _format_qkv_layout(
        _rotary_eager_bshd(q_bshd, cos, sin), _rotary_eager_bshd(k_bshd, cos, sin), v_bshd, layout
    )


def fused_qkv_rmsnorm_rotary_with_rstd(
    qkv_packed: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    layout: str = "bshd",
    shared_kv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Pass-1 no-grad helper returning ``(q_out, k_out, v_out, rstd_1d)`` for Pass-2 replay."""
    if not _supports_qkv_norm_rotary(
        qkv_packed, w_q, w_k, cos, sin, q_heads, kv_heads, head_dim, layout, shared_kv=shared_kv
    ):
        fn = fused_qk_shared_rmsnorm_rotary if shared_kv else fused_qkv_rmsnorm_rotary
        q_o, k_o, v_o = fn(qkv_packed, w_q, w_k, cos, sin, eps, q_heads, kv_heads, head_dim, layout=layout)
        return q_o, k_o, v_o, None
    qkv_c = qkv_packed.contiguous()
    wq_c = w_q.contiguous()
    wk_c = w_k.contiguous()
    batch, seq_len = qkv_c.shape[0], qkv_c.shape[1]
    total_heads = (q_heads + kv_heads) if shared_kv else (q_heads + 2 * kv_heads)
    row_st = total_heads * head_dim
    q_out, k_out, v_out, rstd_1d, _ = _launch_qkv_norm_rotary_fwd(
        qkv_c,
        qkv_c,
        qkv_c,
        wq_c,
        wk_c,
        cos,
        sin,
        eps,
        batch,
        seq_len,
        q_heads,
        kv_heads,
        head_dim,
        layout,
        shared_kv=shared_kv,
        save_rstd=True,
        q_in_st=row_st,
        k_in_st=row_st,
        v_in_st=row_st,
        k_in_off=q_heads * head_dim,
        v_in_off=(q_heads + kv_heads) * head_dim,
    )
    return q_out, k_out, v_out, rstd_1d


def replay_fused_qkv_rmsnorm_rotary(
    qkv_packed: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    saved_q: torch.Tensor,
    saved_k: torch.Tensor,
    saved_v: torch.Tensor,
    saved_rstd: torch.Tensor,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    layout: str = "bshd",
    shared_kv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-kernel Pass-2 replay for ``fused_qkv_rmsnorm_rotary`` / ``fused_qk_shared_rmsnorm_rotary``."""
    return _ReplayFusedQKVNormRotary.apply(
        qkv_packed,
        w_q,
        w_k,
        cos,
        sin,
        saved_q,
        saved_k,
        saved_v,
        saved_rstd,
        q_heads,
        kv_heads,
        head_dim,
        layout,
        shared_kv,
    )


def fused_qkv_rmsnorm_rotary_sep_with_rstd(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor | None,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    layout: str = "bshd",
    shared_kv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Pass-1 no-grad helper returning ``(q_out, k_out, v_out, rstd_1d)`` for separate Q/K(/V) Pass-2 replay."""
    if not _supports_qkv_norm_rotary_sep(
        q_raw, k_raw, v_raw, w_q, w_k, cos, sin, q_heads, kv_heads, head_dim, layout, shared_kv=shared_kv
    ):
        if shared_kv:
            q_o, k_o, v_o = fused_qk_shared_rmsnorm_rotary_sep(
                q_raw, k_raw, w_q, w_k, cos, sin, eps, q_heads, kv_heads, head_dim, layout=layout
            )
        else:
            assert v_raw is not None
            q_o, k_o, v_o = fused_qkv_rmsnorm_rotary_sep(
                q_raw, k_raw, v_raw, w_q, w_k, cos, sin, eps, q_heads, kv_heads, head_dim, layout=layout
            )
        return q_o, k_o, v_o, None
    q_c = q_raw.contiguous()
    k_c = k_raw.contiguous()
    v_c = k_c if shared_kv else v_raw.contiguous()
    wq_c = w_q.contiguous()
    wk_c = w_k.contiguous()
    batch, seq_len = q_c.shape[0], q_c.shape[1]
    q_out, k_out, v_out, rstd_1d, _ = _launch_qkv_norm_rotary_fwd(
        q_c,
        k_c,
        v_c,
        wq_c,
        wk_c,
        cos,
        sin,
        eps,
        batch,
        seq_len,
        q_heads,
        kv_heads,
        head_dim,
        layout,
        shared_kv=shared_kv,
        save_rstd=True,
        q_in_st=q_heads * head_dim,
        k_in_st=kv_heads * head_dim,
        v_in_st=kv_heads * head_dim,
        k_in_off=0,
        v_in_off=0,
    )
    return q_out, k_out, v_out, rstd_1d


def replay_fused_qkv_rmsnorm_rotary_sep(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    saved_q: torch.Tensor,
    saved_k: torch.Tensor,
    saved_v: torch.Tensor,
    saved_rstd: torch.Tensor,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    layout: str = "bshd",
    shared_kv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-kernel Pass-2 replay for ``fused_qkv_rmsnorm_rotary_sep`` / ``fused_qk_shared_rmsnorm_rotary_sep``."""
    return _ReplayFusedQKVNormRotarySep.apply(
        q_raw,
        k_raw,
        v_raw,
        w_q,
        w_k,
        cos,
        sin,
        saved_q,
        saved_k,
        saved_v,
        saved_rstd,
        q_heads,
        kv_heads,
        head_dim,
        layout,
        shared_kv,
    )


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _post_ffn_norm_res_scale_fwd_kernel(
    m1_ptr,
    m2_ptr,
    res_ptr,
    w1_ptr,
    w2_ptr,
    w3_ptr,
    scale_ptr,
    out_ptr,
    rstd1_ptr,
    rstd2_ptr,
    rstd3_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    eps1,
    eps2,
    eps3,
    SAVE_RSTD: tl.constexpr,
    SKIP_TERMINAL: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Multi-row single-pass ``(res + RMSNorm(RMSNorm(m1, w1) + RMSNorm(m2, w2), w3)) * scale`` with hoisted weights."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    inv_h = 1.0 / hidden.to(tl.float32)
    out_ty = out_ptr.dtype.element_ty
    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if not SKIP_TERMINAL:
        w3 = tl.load(w3_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr).to(tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        m1 = tl.load(m1_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd1 = 1.0 / tl.sqrt(tl.sum(m1 * m1, axis=0) * inv_h + eps1)
        h1 = (m1 * rstd1 * w1).to(out_ty)

        m2 = tl.load(m2_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd2 = 1.0 / tl.sqrt(tl.sum(m2 * m2, axis=0) * inv_h + eps2)
        h2 = (m2 * rstd2 * w2).to(out_ty)

        s12 = (h1.to(tl.float32) + h2.to(tl.float32)).to(out_ty).to(tl.float32)
        rstd3 = 1.0 / tl.sqrt(tl.sum(s12 * s12, axis=0) * inv_h + eps3)
        if not SKIP_TERMINAL:
            y3 = (s12 * rstd3 * w3).to(out_ty)
            res = tl.load(res_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            summed = (res + y3.to(tl.float32)).to(out_ty)
            out = (summed.to(tl.float32) * scale).to(out_ty)
            tl.store(out_ptr + base + cols, out, mask=mask)
        if SAVE_RSTD:
            tl.store(rstd1_ptr + row, rstd1)
            tl.store(rstd2_ptr + row, rstd2)
            tl.store(rstd3_ptr + row, rstd3)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _post_ffn_norm_res_scale_split_fwd_kernel(
    m1_ptr,
    m2_ptr,
    res_ptr,
    w1_ptr,
    w2_ptr,
    w3_ptr,
    scale_ptr,
    out_ptr,
    rstd1_ptr,
    rstd2_ptr,
    rstd3_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    eps1,
    eps2,
    eps3,
    SAVE_RSTD: tl.constexpr,
    SKIP_TERMINAL: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    EVEN_1: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
):
    """Split-tile (``2048 + 1024``) multi-row post-FFN tail forward with unmasked prefix and hoisted weights."""
    pid = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, BLOCK_0)
    cols1 = tl.arange(0, BLOCK_1)
    rem = hidden - BLOCK_0
    if not EVEN_1:
        mask1 = cols1 < rem
    inv_h = 1.0 / hidden.to(tl.float32)
    out_ty = out_ptr.dtype.element_ty
    w1_0 = tl.load(w1_ptr + cols0).to(tl.float32)
    w2_0 = tl.load(w2_ptr + cols0).to(tl.float32)
    if EVEN_1:
        w1_1 = tl.load(w1_ptr + BLOCK_0 + cols1).to(tl.float32)
        w2_1 = tl.load(w2_ptr + BLOCK_0 + cols1).to(tl.float32)
    else:
        w1_1 = tl.load(w1_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        w2_1 = tl.load(w2_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
    if not SKIP_TERMINAL:
        w3_0 = tl.load(w3_ptr + cols0).to(tl.float32)
        w3_1 = (
            tl.load(w3_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(w3_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
        scale = tl.load(scale_ptr).to(tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        m1_0 = tl.load(m1_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        m1_1 = (
            tl.load(m1_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
            if EVEN_1
            else tl.load(m1_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        )
        rstd1 = 1.0 / tl.sqrt((tl.sum(m1_0 * m1_0, axis=0) + tl.sum(m1_1 * m1_1, axis=0)) * inv_h + eps1)
        h1_0 = (m1_0 * rstd1 * w1_0).to(out_ty)
        h1_1 = (m1_1 * rstd1 * w1_1).to(out_ty)

        m2_0 = tl.load(m2_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        m2_1 = (
            tl.load(m2_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
            if EVEN_1
            else tl.load(m2_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        )
        rstd2 = 1.0 / tl.sqrt((tl.sum(m2_0 * m2_0, axis=0) + tl.sum(m2_1 * m2_1, axis=0)) * inv_h + eps2)
        h2_0 = (m2_0 * rstd2 * w2_0).to(out_ty)
        h2_1 = (m2_1 * rstd2 * w2_1).to(out_ty)

        s12_0 = (h1_0.to(tl.float32) + h2_0.to(tl.float32)).to(out_ty).to(tl.float32)
        s12_1 = (h1_1.to(tl.float32) + h2_1.to(tl.float32)).to(out_ty).to(tl.float32)
        rstd3 = 1.0 / tl.sqrt((tl.sum(s12_0 * s12_0, axis=0) + tl.sum(s12_1 * s12_1, axis=0)) * inv_h + eps3)
        if not SKIP_TERMINAL:
            y3_0 = (s12_0 * rstd3 * w3_0).to(out_ty)
            y3_1 = (s12_1 * rstd3 * w3_1).to(out_ty)
            res_0 = tl.load(res_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
            res_1 = (
                tl.load(res_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
                if EVEN_1
                else tl.load(
                    res_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
            )
            o0 = ((res_0 + y3_0.to(tl.float32)).to(out_ty).to(tl.float32) * scale).to(out_ty)
            o1 = ((res_1 + y3_1.to(tl.float32)).to(out_ty).to(tl.float32) * scale).to(out_ty)
            tl.store(out_ptr + base + cols0, o0)
            if EVEN_1:
                tl.store(out_ptr + base + BLOCK_0 + cols1, o1)
            else:
                tl.store(out_ptr + base + BLOCK_0 + cols1, o1, mask=mask1)
        if SAVE_RSTD:
            tl.store(rstd1_ptr + row, rstd1)
            tl.store(rstd2_ptr + row, rstd2)
            tl.store(rstd3_ptr + row, rstd3)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _post_ffn_norm_res_scale_bwd_kernel(
    m1_ptr,
    m2_ptr,
    dout_ptr,
    rstd1_ptr,
    rstd2_ptr,
    rstd3_ptr,
    w1_ptr,
    w2_ptr,
    w3_ptr,
    scale_ptr,
    dm1_ptr,
    dm2_ptr,
    dres_ptr,
    dw1_part_ptr,
    dw2_part_ptr,
    dw3_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    NEEDS_DM1: tl.constexpr,
    NEEDS_DM2: tl.constexpr,
    NEEDS_DRES: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    NEEDS_DW3: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Persistent-CTA backward for the 5-op Gemma 4 post-FFN tail: recomputes ``h1/h2/s12`` in registers and emits
    ``(d_m1, d_m2, d_res)`` plus per-CTA fp32 ``(dw1, dw2, dw3)`` partials."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    inv_h = 1.0 / hidden.to(tl.float32)
    out_ty = dout_ptr.dtype.element_ty

    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w3_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr).to(tl.float32)

    dw1_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw2_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw3_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    row_start = pid * rows_per_cta
    for r_idx in range(0, rows_per_cta):
        row = row_start + r_idx
        if row < n_rows:
            base = row * hidden
            if ALIGNED_H:
                base = tl.multiple_of(base, 8)
            dout = tl.load(dout_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            d_res_q = (dout * scale).to(out_ty)
            if NEEDS_DRES:
                tl.store(dres_ptr + base + cols, d_res_q, mask=mask, eviction_policy="evict_first")
            dy3 = d_res_q.to(tl.float32)

            m1 = tl.load(m1_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd1 = tl.load(rstd1_ptr + row).to(tl.float32)
            m1_hat = m1 * rstd1
            h1 = (m1_hat * w1).to(out_ty)

            m2 = tl.load(m2_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd2 = tl.load(rstd2_ptr + row).to(tl.float32)
            m2_hat = m2 * rstd2
            h2 = (m2_hat * w2).to(out_ty)

            s12 = (h1.to(tl.float32) + h2.to(tl.float32)).to(out_ty).to(tl.float32)
            rstd3 = tl.load(rstd3_ptr + row).to(tl.float32)
            s12_hat = s12 * rstd3
            if NEEDS_DW3:
                dw3_acc += dy3 * s12_hat
            g3 = dy3 * w3
            c3 = tl.sum(g3 * s12_hat, axis=0) * inv_h
            ds12 = ((g3 - s12_hat * c3) * rstd3).to(out_ty).to(tl.float32)

            if NEEDS_DW1:
                dw1_acc += ds12 * m1_hat
            if NEEDS_DM1:
                g1 = ds12 * w1
                c1 = tl.sum(g1 * m1_hat, axis=0) * inv_h
                tl.store(dm1_ptr + base + cols, ((g1 - m1_hat * c1) * rstd1).to(out_ty), mask=mask)

            if NEEDS_DW2:
                dw2_acc += ds12 * m2_hat
            if NEEDS_DM2:
                g2 = ds12 * w2
                c2 = tl.sum(g2 * m2_hat, axis=0) * inv_h
                tl.store(dm2_ptr + base + cols, ((g2 - m2_hat * c2) * rstd2).to(out_ty), mask=mask)

    part_base = pid * hidden
    if NEEDS_DW1:
        tl.store(dw1_part_ptr + part_base + cols, dw1_acc, mask=mask)
    if NEEDS_DW2:
        tl.store(dw2_part_ptr + part_base + cols, dw2_acc, mask=mask)
    if NEEDS_DW3:
        tl.store(dw3_part_ptr + part_base + cols, dw3_acc, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "hidden", "rows_per_cta"])
def _post_ffn_norm_res_scale_bwd_split_kernel(
    m1_ptr,
    m2_ptr,
    dout_ptr,
    rstd1_ptr,
    rstd2_ptr,
    rstd3_ptr,
    w1_ptr,
    w2_ptr,
    w3_ptr,
    scale_ptr,
    dm1_ptr,
    dm2_ptr,
    dres_ptr,
    dw1_part_ptr,
    dw2_part_ptr,
    dw3_part_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    NEEDS_DM1: tl.constexpr,
    NEEDS_DM2: tl.constexpr,
    NEEDS_DRES: tl.constexpr,
    NEEDS_DW1: tl.constexpr,
    NEEDS_DW2: tl.constexpr,
    NEEDS_DW3: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    EVEN_1: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
):
    """Split-tile (``2048 + 1024``) persistent-CTA backward for the 5-op Gemma 4 post-FFN tail."""
    pid = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, BLOCK_0)
    cols1 = tl.arange(0, BLOCK_1)
    rem = hidden - BLOCK_0
    if not EVEN_1:
        mask1 = cols1 < rem
    inv_h = 1.0 / hidden.to(tl.float32)
    out_ty = dout_ptr.dtype.element_ty

    scale = tl.load(scale_ptr).to(tl.float32)

    dw1_0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
    dw1_1 = tl.zeros((BLOCK_1,), dtype=tl.float32)
    dw2_0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
    dw2_1 = tl.zeros((BLOCK_1,), dtype=tl.float32)
    dw3_0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
    dw3_1 = tl.zeros((BLOCK_1,), dtype=tl.float32)

    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    for row in range(row_start, row_end):
        base = row * hidden
        if ALIGNED_H:
            base = tl.multiple_of(base, 8)
        dout_0 = tl.load(dout_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        dout_1 = (
            tl.load(dout_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
            if EVEN_1
            else tl.load(dout_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        )
        d_res0 = (dout_0 * scale).to(out_ty)
        d_res1 = (dout_1 * scale).to(out_ty)
        if NEEDS_DRES:
            tl.store(dres_ptr + base + cols0, d_res0, eviction_policy="evict_first")
            if EVEN_1:
                tl.store(dres_ptr + base + BLOCK_0 + cols1, d_res1, eviction_policy="evict_first")
            else:
                tl.store(dres_ptr + base + BLOCK_0 + cols1, d_res1, mask=mask1, eviction_policy="evict_first")
        dy3_0 = d_res0.to(tl.float32)
        dy3_1 = d_res1.to(tl.float32)

        # Load w1/w2/w3 on-demand from L1 (5.6 KiB each) so 8-warp split bwd avoids 16-warp occupancy drop & spills.
        m1_0 = tl.load(m1_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        m1_1 = (
            tl.load(m1_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
            if EVEN_1
            else tl.load(m1_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        )
        rstd1 = tl.load(rstd1_ptr + row).to(tl.float32)
        m1h_0 = m1_0 * rstd1
        m1h_1 = m1_1 * rstd1
        w1_0 = tl.load(w1_ptr + cols0).to(tl.float32)
        w1_1 = (
            tl.load(w1_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(w1_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
        h1_0 = (m1h_0 * w1_0).to(out_ty)
        h1_1 = (m1h_1 * w1_1).to(out_ty)

        m2_0 = tl.load(m2_ptr + base + cols0, eviction_policy="evict_first").to(tl.float32)
        m2_1 = (
            tl.load(m2_ptr + base + BLOCK_0 + cols1, eviction_policy="evict_first").to(tl.float32)
            if EVEN_1
            else tl.load(m2_ptr + base + BLOCK_0 + cols1, mask=mask1, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        )
        rstd2 = tl.load(rstd2_ptr + row).to(tl.float32)
        m2h_0 = m2_0 * rstd2
        m2h_1 = m2_1 * rstd2
        w2_0 = tl.load(w2_ptr + cols0).to(tl.float32)
        w2_1 = (
            tl.load(w2_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(w2_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
        h2_0 = (m2h_0 * w2_0).to(out_ty)
        h2_1 = (m2h_1 * w2_1).to(out_ty)

        s12_0 = (h1_0.to(tl.float32) + h2_0.to(tl.float32)).to(out_ty).to(tl.float32)
        s12_1 = (h1_1.to(tl.float32) + h2_1.to(tl.float32)).to(out_ty).to(tl.float32)
        rstd3 = tl.load(rstd3_ptr + row).to(tl.float32)
        s12h_0 = s12_0 * rstd3
        s12h_1 = s12_1 * rstd3
        if NEEDS_DW3:
            dw3_0 += dy3_0 * s12h_0
            dw3_1 += dy3_1 * s12h_1
        w3_0 = tl.load(w3_ptr + cols0).to(tl.float32)
        w3_1 = (
            tl.load(w3_ptr + BLOCK_0 + cols1).to(tl.float32)
            if EVEN_1
            else tl.load(w3_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
        )
        g3_0 = dy3_0 * w3_0
        g3_1 = dy3_1 * w3_1
        c3 = (tl.sum(g3_0 * s12h_0, axis=0) + tl.sum(g3_1 * s12h_1, axis=0)) * inv_h
        ds12_0 = ((g3_0 - s12h_0 * c3) * rstd3).to(out_ty).to(tl.float32)
        ds12_1 = ((g3_1 - s12h_1 * c3) * rstd3).to(out_ty).to(tl.float32)

        if NEEDS_DW1:
            dw1_0 += ds12_0 * m1h_0
            dw1_1 += ds12_1 * m1h_1
        if NEEDS_DM1:
            w1_b0 = tl.load(w1_ptr + cols0).to(tl.float32)
            w1_b1 = (
                tl.load(w1_ptr + BLOCK_0 + cols1).to(tl.float32)
                if EVEN_1
                else tl.load(w1_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
            )
            g1_0 = ds12_0 * w1_b0
            g1_1 = ds12_1 * w1_b1
            c1 = (tl.sum(g1_0 * m1h_0, axis=0) + tl.sum(g1_1 * m1h_1, axis=0)) * inv_h
            tl.store(dm1_ptr + base + cols0, ((g1_0 - m1h_0 * c1) * rstd1).to(out_ty))
            if EVEN_1:
                tl.store(dm1_ptr + base + BLOCK_0 + cols1, ((g1_1 - m1h_1 * c1) * rstd1).to(out_ty))
            else:
                tl.store(dm1_ptr + base + BLOCK_0 + cols1, ((g1_1 - m1h_1 * c1) * rstd1).to(out_ty), mask=mask1)

        if NEEDS_DW2:
            dw2_0 += ds12_0 * m2h_0
            dw2_1 += ds12_1 * m2h_1
        if NEEDS_DM2:
            w2_b0 = tl.load(w2_ptr + cols0).to(tl.float32)
            w2_b1 = (
                tl.load(w2_ptr + BLOCK_0 + cols1).to(tl.float32)
                if EVEN_1
                else tl.load(w2_ptr + BLOCK_0 + cols1, mask=mask1, other=0.0).to(tl.float32)
            )
            g2_0 = ds12_0 * w2_b0
            g2_1 = ds12_1 * w2_b1
            c2 = (tl.sum(g2_0 * m2h_0, axis=0) + tl.sum(g2_1 * m2h_1, axis=0)) * inv_h
            tl.store(dm2_ptr + base + cols0, ((g2_0 - m2h_0 * c2) * rstd2).to(out_ty))
            if EVEN_1:
                tl.store(dm2_ptr + base + BLOCK_0 + cols1, ((g2_1 - m2h_1 * c2) * rstd2).to(out_ty))
            else:
                tl.store(dm2_ptr + base + BLOCK_0 + cols1, ((g2_1 - m2h_1 * c2) * rstd2).to(out_ty), mask=mask1)

    part_base = pid * hidden
    if NEEDS_DW1:
        tl.store(dw1_part_ptr + part_base + cols0, dw1_0)
        if EVEN_1:
            tl.store(dw1_part_ptr + part_base + BLOCK_0 + cols1, dw1_1)
        else:
            tl.store(dw1_part_ptr + part_base + BLOCK_0 + cols1, dw1_1, mask=mask1)
    if NEEDS_DW2:
        tl.store(dw2_part_ptr + part_base + cols0, dw2_0)
        if EVEN_1:
            tl.store(dw2_part_ptr + part_base + BLOCK_0 + cols1, dw2_1)
        else:
            tl.store(dw2_part_ptr + part_base + BLOCK_0 + cols1, dw2_1, mask=mask1)
    if NEEDS_DW3:
        tl.store(dw3_part_ptr + part_base + cols0, dw3_0)
        if EVEN_1:
            tl.store(dw3_part_ptr + part_base + BLOCK_0 + cols1, dw3_1)
        else:
            tl.store(dw3_part_ptr + part_base + BLOCK_0 + cols1, dw3_1, mask=mask1)


def _launch_post_ffn_norm_res_scale_fwd(
    m1_2d: torch.Tensor,
    m2_2d: torch.Tensor,
    res_2d: torch.Tensor,
    w1_c: torch.Tensor,
    w2_c: torch.Tensor,
    w3_c: torch.Tensor,
    scale_c: torch.Tensor,
    orig_shape: tuple[int, ...],
    eps1: float,
    eps2: float,
    eps3: float,
    *,
    save_rstd: bool,
    skip_terminal: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_rows, hidden = m1_2d.shape
    if skip_terminal:
        out_ret = torch.empty((1,), dtype=m1_2d.dtype, device=m1_2d.device).expand(orig_shape)
        out_2d = m1_2d
    else:
        out_2d = torch.empty_like(res_2d)
        out_ret = out_2d.view(orig_shape)
    if save_rstd:
        rstd_stride = (n_rows + 3) & ~3
        rstd_all = torch.empty((3, rstd_stride), dtype=torch.float32, device=m1_2d.device)
        rstd1, rstd2, rstd3 = rstd_all[0, :n_rows], rstd_all[1, :n_rows], rstd_all[2, :n_rows]
    else:
        rstd_all = None
        rstd1 = rstd2 = rstd3 = out_2d
    if not skip_terminal or save_rstd:
        aligned_h = (hidden & 7) == 0
        dev_idx = m1_2d.device.index
        rows_per_cta = _FWD_ROWS_PER_CTA if n_rows >= _FWD_MULTI_ROW_MIN_ROWS else 1
        n_ctas = triton.cdiv(n_rows, rows_per_cta)
        align = (
            (
                m1_2d.data_ptr()
                | m2_2d.data_ptr()
                | res_2d.data_ptr()
                | w1_c.data_ptr()
                | w2_c.data_ptr()
                | w3_c.data_ptr()
                | scale_c.data_ptr()
                | out_2d.data_ptr()
                | rstd1.data_ptr()
                | rstd2.data_ptr()
                | rstd3.data_ptr()
            )
            & 15
        ) | ((n_rows | hidden | rows_per_cta) >> 31)
        args = (
            m1_2d,
            m2_2d,
            res_2d,
            w1_c,
            w2_c,
            w3_c,
            scale_c,
            out_2d,
            rstd1,
            rstd2,
            rstd3,
            n_rows,
            hidden,
            rows_per_cta,
            float(eps1),
            float(eps2),
            float(eps3),
        )
        if _uses_split_tile(hidden):
            even_1 = (hidden - _SPLIT_BLOCK_0) == _SPLIT_BLOCK_1
            key = (
                "g4_pffn_norm_res_scale_fwd_split",
                dev_idx,
                m1_2d.dtype,
                save_rstd,
                skip_terminal,
                aligned_h,
                even_1,
            )
            if not try_direct_launch(
                _post_ffn_norm_res_scale_split_fwd_kernel, n_ctas, 1, 1, key, dev_idx, align, args
            ):
                launch_triton_kernel(
                    _post_ffn_norm_res_scale_split_fwd_kernel,
                    (n_ctas,),
                    key,
                    dev_idx,
                    align,
                    args,
                    {
                        "SAVE_RSTD": save_rstd,
                        "SKIP_TERMINAL": skip_terminal,
                        "ALIGNED_H": aligned_h,
                        "EVEN_1": even_1,
                        "BLOCK_0": _SPLIT_BLOCK_0,
                        "BLOCK_1": _SPLIT_BLOCK_1,
                        "num_warps": _NORM_WARPS,
                    },
                )
        else:
            block_h = triton.next_power_of_2(hidden)
            key = ("g4_pffn_norm_res_scale_fwd", dev_idx, m1_2d.dtype, save_rstd, skip_terminal, aligned_h, block_h)
            if not try_direct_launch(_post_ffn_norm_res_scale_fwd_kernel, n_ctas, 1, 1, key, dev_idx, align, args):
                launch_triton_kernel(
                    _post_ffn_norm_res_scale_fwd_kernel,
                    (n_ctas,),
                    key,
                    dev_idx,
                    align,
                    args,
                    {
                        "SAVE_RSTD": save_rstd,
                        "SKIP_TERMINAL": skip_terminal,
                        "ALIGNED_H": aligned_h,
                        "BLOCK_H": block_h,
                        "num_warps": _NORM_WARPS,
                    },
                )
    return out_ret, rstd_all


class _FusedPostFfnNormResScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        m1: torch.Tensor,
        m2: torch.Tensor,
        residual: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w3: torch.Tensor,
        scale: torch.Tensor,
        eps1: float,
        eps2: float,
        eps3: float,
        skip_terminal: bool = False,
    ):
        orig_shape = residual.shape
        hidden = orig_shape[-1]
        n_rows = residual.numel() // hidden
        m1_2d = m1.contiguous().view(n_rows, hidden)
        m2_2d = m2.contiguous().view(n_rows, hidden)
        res_2d = m1_2d if skip_terminal else residual.contiguous().view(n_rows, hidden)
        w1_c = w1.contiguous()
        w2_c = w2.contiguous()
        w3_c = w3.contiguous()
        scale_c = scale.contiguous()
        save_rstd = any(ctx.needs_input_grad[i] for i in (0, 1, 3, 4, 5))
        out_ret, rstd_all = _launch_post_ffn_norm_res_scale_fwd(
            m1_2d,
            m2_2d,
            res_2d,
            w1_c,
            w2_c,
            w3_c,
            scale_c,
            orig_shape,
            eps1,
            eps2,
            eps3,
            save_rstd=save_rstd,
            skip_terminal=skip_terminal,
        )
        if save_rstd:
            assert rstd_all is not None
            ctx.save_for_backward(
                m1_2d,
                m2_2d,
                w1_c,
                w2_c,
                w3_c,
                scale_c,
                rstd_all[0, :n_rows],
                rstd_all[1, :n_rows],
                rstd_all[2, :n_rows],
            )
        else:
            ctx.save_for_backward(scale_c)
        ctx.orig_shape = orig_shape
        ctx.weight_dtype = w1_c.dtype
        return out_ret

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_m1, needs_m2, needs_res, needs_w1, needs_w2, needs_w3 = ctx.needs_input_grad[:6]
        if not (needs_m1 or needs_m2 or needs_w1 or needs_w2 or needs_w3):
            scale_c = ctx.saved_tensors[-1] if len(ctx.saved_tensors) == 1 else ctx.saved_tensors[5]
            d_res = _launch_scale_bwd(grad_out, scale_c) if needs_res else None
            return None, None, d_res, None, None, None, None, None, None, None, None
        m1_2d, m2_2d, w1_c, w2_c, w3_c, scale_c, rstd1, rstd2, rstd3 = ctx.saved_tensors
        n_rows, hidden = m1_2d.shape
        if n_rows == 0:
            dm1 = torch.empty(ctx.orig_shape, dtype=m1_2d.dtype, device=m1_2d.device) if needs_m1 else None
            dm2 = torch.empty(ctx.orig_shape, dtype=m2_2d.dtype, device=m2_2d.device) if needs_m2 else None
            dres = torch.empty(ctx.orig_shape, dtype=m1_2d.dtype, device=m1_2d.device) if needs_res else None
            dw1 = torch.zeros_like(w1_c) if needs_w1 else None
            dw2 = torch.zeros_like(w2_c) if needs_w2 else None
            dw3 = torch.zeros_like(w3_c) if needs_w3 else None
            return dm1, dm2, dres, dw1, dw2, dw3, None, None, None, None, None
        dout_cast = grad_out if grad_out.dtype == m1_2d.dtype else grad_out.to(m1_2d.dtype)
        dout_2d = dout_cast.contiguous().view(n_rows, hidden)
        dm1_2d = torch.empty_like(m1_2d) if needs_m1 else dout_2d
        dm2_2d = torch.empty_like(m2_2d) if needs_m2 else dout_2d
        dres_2d = torch.empty_like(dout_2d) if needs_res else dout_2d
        dev_idx = m1_2d.device.index
        sm_count = device_sm_count(dev_idx)
        use_split_pffn = _uses_split_tile(hidden)
        cta_cap_pffn = sm_count * 2 if (use_split_pffn and n_rows >= 4096) else sm_count
        n_ctas = min(cta_cap_pffn, max(1, triton.cdiv(n_rows, 8)))
        rows_per_cta = triton.cdiv(n_rows, n_ctas)
        n_ctas = triton.cdiv(n_rows, rows_per_cta)
        dw1_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=m1_2d.device) if needs_w1 else rstd1
        dw2_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=m1_2d.device) if needs_w2 else rstd1
        dw3_part = torch.empty((n_ctas, hidden), dtype=torch.float32, device=m1_2d.device) if needs_w3 else rstd1
        aligned_h = (hidden & 7) == 0
        align = (
            (
                m1_2d.data_ptr()
                | m2_2d.data_ptr()
                | dout_2d.data_ptr()
                | rstd1.data_ptr()
                | rstd2.data_ptr()
                | rstd3.data_ptr()
                | w1_c.data_ptr()
                | w2_c.data_ptr()
                | w3_c.data_ptr()
                | scale_c.data_ptr()
                | dm1_2d.data_ptr()
                | dm2_2d.data_ptr()
                | dres_2d.data_ptr()
                | dw1_part.data_ptr()
                | dw2_part.data_ptr()
                | dw3_part.data_ptr()
            )
            & 15
        ) | ((n_rows | hidden | rows_per_cta) >> 31)
        args = (
            m1_2d,
            m2_2d,
            dout_2d,
            rstd1,
            rstd2,
            rstd3,
            w1_c,
            w2_c,
            w3_c,
            scale_c,
            dm1_2d,
            dm2_2d,
            dres_2d,
            dw1_part,
            dw2_part,
            dw3_part,
            n_rows,
            hidden,
            rows_per_cta,
        )
        if _uses_split_tile(hidden):
            even_1 = (hidden - _SPLIT_BLOCK_0) == _SPLIT_BLOCK_1
            key = (
                "g4_pffn_norm_res_scale_bwd_split",
                dev_idx,
                m1_2d.dtype,
                needs_m1,
                needs_m2,
                needs_res,
                needs_w1,
                needs_w2,
                needs_w3,
                aligned_h,
                even_1,
            )
            if not try_direct_launch(
                _post_ffn_norm_res_scale_bwd_split_kernel, n_ctas, 1, 1, key, dev_idx, align, args
            ):
                launch_triton_kernel(
                    _post_ffn_norm_res_scale_bwd_split_kernel,
                    (n_ctas,),
                    key,
                    dev_idx,
                    align,
                    args,
                    {
                        "NEEDS_DM1": needs_m1,
                        "NEEDS_DM2": needs_m2,
                        "NEEDS_DRES": needs_res,
                        "NEEDS_DW1": needs_w1,
                        "NEEDS_DW2": needs_w2,
                        "NEEDS_DW3": needs_w3,
                        "ALIGNED_H": aligned_h,
                        "EVEN_1": even_1,
                        "BLOCK_0": _SPLIT_BLOCK_0,
                        "BLOCK_1": _SPLIT_BLOCK_1,
                        "num_warps": 8,
                    },
                )
        else:
            block_h = triton.next_power_of_2(hidden)
            bwd_warps = 16 if block_h >= 4096 else _NORM_WARPS
            key = (
                "g4_pffn_norm_res_scale_bwd",
                dev_idx,
                m1_2d.dtype,
                needs_m1,
                needs_m2,
                needs_res,
                needs_w1,
                needs_w2,
                needs_w3,
                aligned_h,
                block_h,
            )
            if not try_direct_launch(_post_ffn_norm_res_scale_bwd_kernel, n_ctas, 1, 1, key, dev_idx, align, args):
                launch_triton_kernel(
                    _post_ffn_norm_res_scale_bwd_kernel,
                    (n_ctas,),
                    key,
                    dev_idx,
                    align,
                    args,
                    {
                        "NEEDS_DM1": needs_m1,
                        "NEEDS_DM2": needs_m2,
                        "NEEDS_DRES": needs_res,
                        "NEEDS_DW1": needs_w1,
                        "NEEDS_DW2": needs_w2,
                        "NEEDS_DW3": needs_w3,
                        "ALIGNED_H": aligned_h,
                        "BLOCK_H": block_h,
                        "num_warps": bwd_warps,
                    },
                )
        dw1 = torch.empty((hidden,), dtype=ctx.weight_dtype, device=m1_2d.device) if needs_w1 else None
        dw2 = torch.empty((hidden,), dtype=ctx.weight_dtype, device=m1_2d.device) if needs_w2 else None
        dw3 = torch.empty((hidden,), dtype=ctx.weight_dtype, device=m1_2d.device) if needs_w3 else None
        if needs_w1 or needs_w2 or needs_w3:
            dummy_p = dw1_part if needs_w1 else (dw2_part if needs_w2 else dw3_part)
            dummy_d = dw1 if needs_w1 else (dw2 if needs_w2 else dw3)
            p1, d1 = (dw1_part, dw1) if needs_w1 else (dummy_p, dummy_d)
            p2, d2 = (dw2_part, dw2) if needs_w2 else (dummy_p, dummy_d)
            p3, d3 = (dw3_part, dw3) if needs_w3 else (dummy_p, dummy_d)
            red_gx = triton.cdiv(hidden, _REDUCE_BLOCK_H)
            red_key = (
                "g4_reduce_part",
                dev_idx,
                p1.dtype,
                p2.dtype,
                p3.dtype,
                d1.dtype,
                d2.dtype,
                d3.dtype,
                needs_w1,
                needs_w2,
                needs_w3,
            )
            red_align = (
                p1.data_ptr() | p2.data_ptr() | p3.data_ptr() | d1.data_ptr() | d2.data_ptr() | d3.data_ptr()
            ) & 15
            red_args = (p1, p2, p3, d1, d2, d3, n_ctas, hidden)
            if not try_direct_launch(_reduce_partials_kernel, red_gx, 1, 1, red_key, dev_idx, red_align, red_args):
                launch_triton_kernel(
                    _reduce_partials_kernel,
                    (red_gx,),
                    red_key,
                    dev_idx,
                    red_align,
                    red_args,
                    {
                        "NEEDS_DW1": needs_w1,
                        "NEEDS_DW2": needs_w2,
                        "NEEDS_DR": needs_w3,
                        "BLOCK_C": _REDUCE_BLOCK_H,
                        "num_warps": _REDUCE_WARPS,
                    },
                )
        return (
            dm1_2d.view(ctx.orig_shape) if needs_m1 else None,
            dm2_2d.view(ctx.orig_shape) if needs_m2 else None,
            dres_2d.view(ctx.orig_shape) if needs_res else None,
            dw1,
            dw2,
            dw3,
            None,
            None,
            None,
            None,
            None,
        )


class _ReplayPostFfnNormResScale(torch.autograd.Function):
    """Zero-kernel Pass-2 terminal replay for :class:`_FusedPostFfnNormResScale` reusing Pass-1 ``rstd_all``."""

    @staticmethod
    def forward(
        ctx,
        m1: torch.Tensor,
        m2: torch.Tensor,
        residual: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w3: torch.Tensor,
        scale: torch.Tensor,
        saved_rstd_all: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = residual.shape
        hidden = orig_shape[-1]
        n_rows = residual.numel() // hidden
        m1_2d = m1.contiguous().view(n_rows, hidden)
        m2_2d = m2.contiguous().view(n_rows, hidden)
        w1_c = w1.contiguous()
        w2_c = w2.contiguous()
        w3_c = w3.contiguous()
        scale_c = scale.contiguous()
        save_rstd = any(ctx.needs_input_grad[i] for i in (0, 1, 3, 4, 5))
        if save_rstd:
            rstd_d = saved_rstd_all.detach()
            if rstd_d.is_cuda:
                rstd_d.record_stream(torch.cuda.current_stream(rstd_d.device))
            ctx.save_for_backward(
                m1_2d, m2_2d, w1_c, w2_c, w3_c, scale_c, rstd_d[0, :n_rows], rstd_d[1, :n_rows], rstd_d[2, :n_rows]
            )
        else:
            ctx.save_for_backward(scale_c)
        ctx.orig_shape = orig_shape
        ctx.weight_dtype = w1_c.dtype
        return torch.empty((1,), dtype=m1_2d.dtype, device=m1_2d.device).expand(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return (*_FusedPostFfnNormResScale.backward(ctx, grad_out)[:7], None)


def fused_post_ffn_norm_res_scale_with_rstd(
    m1: torch.Tensor,
    m2: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    scale: torch.Tensor,
    eps1: float,
    eps2: float,
    eps3: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass-1 no-grad helper returning ``(out, rstd_all)`` for zero-kernel Pass-2 terminal replay."""
    orig_shape = residual.shape
    hidden = orig_shape[-1]
    n_rows = residual.numel() // hidden
    m1_2d = m1.contiguous().view(n_rows, hidden)
    m2_2d = m2.contiguous().view(n_rows, hidden)
    res_2d = residual.contiguous().view(n_rows, hidden)
    out_ret, rstd_all = _launch_post_ffn_norm_res_scale_fwd(
        m1_2d,
        m2_2d,
        res_2d,
        w1.contiguous(),
        w2.contiguous(),
        w3.contiguous(),
        scale.contiguous(),
        orig_shape,
        eps1,
        eps2,
        eps3,
        save_rstd=True,
        skip_terminal=False,
    )
    assert rstd_all is not None
    return out_ret, rstd_all


def replay_fused_post_ffn_norm_res_scale(
    m1: torch.Tensor,
    m2: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    scale: torch.Tensor,
    saved_rstd_all: torch.Tensor,
) -> torch.Tensor:
    """Zero-kernel Pass-2 terminal replay for ``fused_post_ffn_norm_res_scale`` reusing Pass-1 ``rstd_all``."""
    return _ReplayPostFfnNormResScale.apply(m1, m2, residual, w1, w2, w3, scale, saved_rstd_all)


def fused_post_ffn_norm_res_scale(
    m1: torch.Tensor,
    m2: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    scale: torch.Tensor,
    eps1: float,
    eps2: float,
    eps3: float,
    *,
    skip_terminal: bool = False,
) -> torch.Tensor:
    """Compute ``(residual + RMSNorm(RMSNorm(m1, w1) + RMSNorm(m2, w2), w3)) * scale`` in one forward launch and one
    backward launch plus one 3-way partial reduction (when ``skip_terminal=True``, omits the discarded Pass-2 output)."""
    if supports_fused_post_ffn_norm_res_scale(m1, m2, residual, w1, w2, w3, scale):
        return _FusedPostFfnNormResScale.apply(
            m1, m2, residual, w1, w2, w3, scale, float(eps1), float(eps2), float(eps3), skip_terminal
        )
    h1 = torch.nn.functional.rms_norm(m1, (m1.shape[-1],), w1, float(eps1))
    h2 = torch.nn.functional.rms_norm(m2, (m2.shape[-1],), w2, float(eps2))
    y3 = torch.nn.functional.rms_norm(h1 + h2, (m1.shape[-1],), w3, float(eps3))
    return fused_residual_add_scale(residual, y3, scale, skip_terminal=skip_terminal)


def warm_gemma4_norm_kernels(
    hidden_size: int,
    *,
    dtype: torch.dtype,
    device: torch.device | None = None,
    mlp_width: int | None = None,
    router_top_k: int | None = None,
    router_num_experts: int | None = None,
    kv_shared_head_dim: int | None = None,
    kv_packed_head_dim: int | None = None,
) -> None:
    """Compile Gemma 4 norm, GeGLU, router, and residual-add-scale kernels at load so no rank compiles mid-step."""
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
    y1b, y2b, y3b, res_b = triple_rmsnorm(
        x2, w1, w2, 1e-6, router_scale=rs, router_root_size=1.0, return_residual=True
    )
    (y1b.sum() + y2b.sum() + y3b.sum() + res_b.sum()).backward()
    rstd_warm = torch.ones((4,), dtype=torch.float32, device=device)
    for em1, em2, em3 in ((True, False, True), (True, False, False)):
        x_sel = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
        oy1, oy2, oy3, ores = replay_triple_rmsnorm(
            x_sel,
            w1,
            w2,
            rstd_warm,
            router_scale=rs,
            router_root_size=1.0,
            need_y1=em1,
            need_y2=em2,
            need_y3=em3,
            return_residual=True,
        )
        (oy1.sum() + oy2.sum() + oy3.sum() + ores.sum()).backward()
    for req_wp in (False, True):
        o_stub_w = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
        res_w = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
        wp_w = torch.ones((hidden_size,), dtype=dtype, device=device, requires_grad=req_wp)
        replay_post_attn_norm_res_add(
            o_stub_w, res_w, wp_w, o_stub_w.detach(), res_w.detach(), rstd_warm
        ).sum().backward()
    with torch.no_grad():
        fused_post_attn_triple_rmsnorm_with_rstd(
            x.detach(),
            x.detach(),
            w1.detach(),
            1e-6,
            w1.detach(),
            w2.detach(),
            1e-6,
            router_scale=rs.detach(),
            router_root_size=1.0,
        )
    x_r = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
    fused_router_norm_scale(x_r, rs, 1.0, 1e-6).sum().backward()
    r = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
    h = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
    if uses_gemma4_fused_layer():
        _FusedResidualAddScale.apply(r, h, rr).sum().backward()
        m1_w = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
        m2_w = torch.zeros((4, hidden_size), dtype=dtype, device=device, requires_grad=True)
        w3_w = torch.ones((hidden_size,), dtype=dtype, device=device, requires_grad=True)
        with torch.no_grad():
            _FusedPostFfnNormResScale.apply(m1_w, m2_w, r, w1, w2, w3_w, rr, 1e-6, 1e-6, 1e-6, False)
        _FusedPostFfnNormResScale.apply(m1_w, m2_w, r, w1, w2, w3_w, rr, 1e-6, 1e-6, 1e-6, False).sum().backward()
        _FusedPostFfnNormResScale.apply(m1_w, m2_w, r, w1, w2, w3_w, rr, 1e-6, 1e-6, 1e-6, True).sum().backward()
        rm_w, y1_w, y2_w, y3_w = fused_post_attn_triple_rmsnorm(
            h, r, w3_w, 1e-6, w1, w2, 1e-6, router_scale=rs, router_root_size=rr
        )
        (rm_w.sum() + y1_w.sum() + y2_w.sum() + y3_w.sum()).backward()
    else:
        fused_residual_add_scale(r, h, rr).sum().backward()
    if mlp_width is not None and mlp_width > 0:
        for warm_rows in (4, _GEGLU_MULTI_MIN_ROWS):
            g = torch.zeros((warm_rows, mlp_width), dtype=dtype, device=device, requires_grad=True)
            u = torch.zeros((warm_rows, mlp_width), dtype=dtype, device=device, requires_grad=True)
            fused_geglu(g, u).sum().backward()
            gu = torch.zeros((warm_rows, 2 * mlp_width), dtype=dtype, device=device, requires_grad=True)
            fused_geglu_packed(gu).sum().backward()
    if router_top_k is not None and router_num_experts is not None and 1 <= router_top_k <= _ROUTER_MAX_K:
        rw = torch.ones((4, router_top_k), dtype=torch.float32, device=device, requires_grad=True)
        ri = torch.zeros((4, router_top_k), dtype=torch.long, device=device)
        rscale = torch.ones((router_num_experts,), dtype=dtype, device=device, requires_grad=True)
        fused_router_renorm_scale(rw, ri, rscale).sum().backward()
        rscores = torch.zeros((4, router_num_experts), dtype=dtype, device=device, requires_grad=True)
        if supports_fused_router_post_proj(rscores, rscale, router_top_k):
            out_rw, _ = fused_router_post_proj(rscores, rscale, router_top_k)
            out_rw.sum().backward()
    if kv_shared_head_dim is not None and 1 <= kv_shared_head_dim <= _KV_SHARED_MAX_D:
        k_s = torch.zeros((1, 4, 2, kv_shared_head_dim), dtype=dtype, device=device, requires_grad=True)
        wk_s = torch.ones((kv_shared_head_dim,), dtype=dtype, device=device, requires_grad=True)
        kn_s, vn_s = fused_kv_shared_rmsnorm_bhsd(k_s, wk_s, 1e-6)
        (kn_s.sum() + vn_s.sum()).backward()
        if (
            dtype in QKV_ROTARY_DTYPES
            and QKV_ROTARY_MIN_HEAD_DIM <= kv_shared_head_dim <= QKV_ROTARY_MAX_HEAD_DIM
            and (kv_shared_head_dim & (kv_shared_head_dim - 1)) == 0
        ):
            wq_s = torch.ones((kv_shared_head_dim,), dtype=dtype, device=device, requires_grad=True)
            for cos_b in (1, 2):
                cos_s = torch.ones((cos_b, 4, kv_shared_head_dim), dtype=dtype, device=device)
                sin_s = torch.zeros((cos_b, 4, kv_shared_head_dim), dtype=dtype, device=device)
                for lay in ("bhsd", "gh_bhsd"):
                    for qh, kvh in ((2, 2), (16, 2)):
                        qk_s = torch.zeros(
                            (cos_b, 4, (qh + kvh) * kv_shared_head_dim),
                            dtype=dtype,
                            device=device,
                            requires_grad=True,
                        )
                        with torch.no_grad():
                            fused_qk_shared_rmsnorm_rotary(
                                qk_s, wq_s, wk_s, cos_s, sin_s, 1e-6, qh, kvh, kv_shared_head_dim, layout=lay
                            )
                        qo, ko, vo = fused_qk_shared_rmsnorm_rotary(
                            qk_s, wq_s, wk_s, cos_s, sin_s, 1e-6, qh, kvh, kv_shared_head_dim, layout=lay
                        )
                        (qo.sum() + ko.sum() + vo.sum()).backward()
    if kv_packed_head_dim is not None and 1 <= kv_packed_head_dim <= _KV_SHARED_MAX_D:
        kv_p = torch.zeros((1, 4, 4 * kv_packed_head_dim), dtype=dtype, device=device, requires_grad=True)
        wk_p = torch.ones((kv_packed_head_dim,), dtype=dtype, device=device, requires_grad=True)
        kn_p, vn_p = fused_kv_packed_rmsnorm(kv_p, wk_p, 1e-6, 2, kv_packed_head_dim)
        (kn_p.sum() + vn_p.sum()).backward()
        if (
            dtype in QKV_ROTARY_DTYPES
            and QKV_ROTARY_MIN_HEAD_DIM <= kv_packed_head_dim <= QKV_ROTARY_MAX_HEAD_DIM
            and (kv_packed_head_dim & (kv_packed_head_dim - 1)) == 0
        ):
            wq_p = torch.ones((kv_packed_head_dim,), dtype=dtype, device=device, requires_grad=True)
            for cos_b in (1, 2):
                cos_p = torch.ones((cos_b, 4, kv_packed_head_dim), dtype=dtype, device=device)
                sin_p = torch.zeros((cos_b, 4, kv_packed_head_dim), dtype=dtype, device=device)
                for lay in ("bshd", "bhsd"):
                    for qh, kvh in ((2, 2), (16, 8)):
                        qkv_p = torch.zeros(
                            (cos_b, 4, (qh + 2 * kvh) * kv_packed_head_dim),
                            dtype=dtype,
                            device=device,
                            requires_grad=True,
                        )
                        with torch.no_grad():
                            fused_qkv_rmsnorm_rotary(
                                qkv_p, wq_p, wk_p, cos_p, sin_p, 1e-6, qh, kvh, kv_packed_head_dim, layout=lay
                            )
                        qo, ko, vo = fused_qkv_rmsnorm_rotary(
                            qkv_p, wq_p, wk_p, cos_p, sin_p, 1e-6, qh, kvh, kv_packed_head_dim, layout=lay
                        )
                        (qo.sum() + ko.sum() + vo.sum()).backward()
                        qk_p = torch.zeros(
                            (cos_b, 4, (qh + kvh) * kv_packed_head_dim),
                            dtype=dtype,
                            device=device,
                            requires_grad=True,
                        )
                        v_p = torch.zeros(
                            (cos_b, 4, kvh * kv_packed_head_dim),
                            dtype=dtype,
                            device=device,
                            requires_grad=True,
                        )
                        qo2, ko2, vo2 = fused_qkv_rmsnorm_rotary_qk_and_v(
                            qk_p, v_p, wq_p, wk_p, cos_p, sin_p, 1e-6, qh, kvh, kv_packed_head_dim, layout=lay
                        )
                        (qo2.sum() + ko2.sum() + vo2.sum()).backward()
