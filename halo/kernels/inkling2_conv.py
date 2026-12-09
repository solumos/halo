"""Fused Triton kernels for Inkling 2's static and dynamic depthwise causal short convolutions.

Both kernels enforce document starts directly from ``position_ids`` on GPU (no host syncs, no out-of-place
``index_add`` clones, and no materialized ``[B, L, H_kv, D, K]`` dynamic-window tensors) and fuse the residual
addition and ``1 / sqrt(...)`` scaling in fp32 registers."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_STATIC_BLOCK_T = 32
_STATIC_BLOCK_C = 128
_STATIC_K4_BLOCK_T = 32
_STATIC_K4_BLOCK_C = 512
_STATIC_K4_NUM_WARPS = 4
_DYNAMIC_BLOCK_T = 16
_DYNAMIC_K4_BLOCK_T = 32
_DYNAMIC_K4_NUM_WARPS = 1
_WGRAD_BLOCK_T = 128
_WGRAD_BLOCK_C = 64
_L2_CLIP_EPS = tl.constexpr(1e-6)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _resolve_dyn_weights_view(
    dynamic_weights: torch.Tensor, batch: int, seq_len: int, num_heads: int, kernel_size: int
) -> tuple[torch.Tensor, int]:
    """Return ``(dw_tensor, dyn_tok_stride)`` without copying strided ``[B, L, H*K]`` slices of a packed GEMM output."""
    width = num_heads * kernel_size
    if (
        dynamic_weights.ndim == 3
        and dynamic_weights.shape == (batch, seq_len, width)
        and dynamic_weights.stride(2) == 1
        and (batch <= 1 or dynamic_weights.stride(0) == seq_len * dynamic_weights.stride(1))
    ):
        return dynamic_weights, dynamic_weights.stride(1)
    if (
        dynamic_weights.ndim == 4
        and dynamic_weights.shape == (batch, seq_len, num_heads, kernel_size)
        and dynamic_weights.stride(3) == 1
        and dynamic_weights.stride(2) == kernel_size
        and (batch <= 1 or dynamic_weights.stride(0) == seq_len * dynamic_weights.stride(1))
    ):
        return dynamic_weights, dynamic_weights.stride(1)
    return dynamic_weights.contiguous().reshape(batch, seq_len, num_heads, kernel_size), width


def supports_fused_short_conv(*tensors: torch.Tensor) -> bool:
    if not tensors:
        return True
    device = tensors[0].device
    return all(
        t.is_cuda
        and t.device == device
        and type(t) in (torch.Tensor, torch.nn.Parameter)
        and t.dtype in _SUPPORTED_DTYPES
        for t in tensors
    )


@triton.jit(do_not_specialize=["batch", "seq_len", "pos_batch_stride"])
def _static_conv_fwd_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    mask_ptr,
    pos_ptr,
    add_res_ptr,
    out_ptr,
    batch,
    seq_len,
    hidden,
    pos_batch_stride,
    inv_scale,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_ADD_RES: tl.constexpr,
    EVEN_C: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Vary channel block fastest so all channels of a token tile hit sequential DRAM rows and share pos/mask in L2.
    c = tl.program_id(0).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    b = tl.program_id(2).to(tl.int64)
    t_in = t < seq_len
    c_in = c < hidden
    tc_in = t_in[:, None] if EVEN_C else (t_in[:, None] & c_in[None, :])

    x_base = b * seq_len * hidden
    res = tl.load(x_ptr + x_base + t[:, None] * hidden + c[None, :], mask=tc_in, other=0.0).to(tl.float32)
    pos = tl.load(pos_ptr + b * pos_batch_stride + t, mask=t_in, other=0).to(tl.int64) if HAS_POS else t
    if HAS_BIAS:
        bias_c = (
            tl.load(bias_ptr + c).to(tl.float32)
            if EVEN_C
            else tl.load(bias_ptr + c, mask=c_in, other=0.0).to(tl.float32)
        )
        acc = res + bias_c[None, :]
    else:
        acc = res

    for lag in tl.static_range(KERNEL_SIZE):
        if lag == 0:
            x_lag = tl.where((t_in & (pos >= 0))[:, None], res, 0.0) if HAS_POS else res
            if HAS_MASK:
                m0 = tl.load(mask_ptr + b * seq_len + t, mask=t_in, other=0).to(tl.float32)
                x_lag = tl.where(m0[:, None] != 0.0, x_lag, 0.0)
        else:
            src_t = t - lag
            valid_t = t_in & (src_t >= 0) & (pos >= lag)
            src_t_safe = tl.maximum(src_t, 0)
            x_lag = tl.load(
                x_ptr + x_base + src_t_safe[:, None] * hidden + c[None, :],
                mask=valid_t[:, None] if EVEN_C else (valid_t[:, None] & c_in[None, :]),
                other=0.0,
            ).to(tl.float32)
            if HAS_MASK:
                m_lag = tl.load(mask_ptr + b * seq_len + src_t_safe, mask=valid_t, other=0).to(tl.float32)
                x_lag = tl.where(m_lag[:, None] != 0.0, x_lag, 0.0)
        w = (
            tl.load(weight_ptr + c * KERNEL_SIZE + (KERNEL_SIZE - 1 - lag)).to(tl.float32)
            if EVEN_C
            else tl.load(weight_ptr + c * KERNEL_SIZE + (KERNEL_SIZE - 1 - lag), mask=c_in, other=0.0).to(tl.float32)
        )
        acc += x_lag * w[None, :]

    conv_out = (acc * inv_scale).to(x_ptr.dtype.element_ty)
    if HAS_ADD_RES:
        add_r = tl.load(
            add_res_ptr + x_base + t[:, None] * hidden + c[None, :],
            mask=tc_in,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        val = add_r + conv_out.to(tl.float32)
    else:
        val = conv_out.to(tl.float32)
    tl.store(
        out_ptr + x_base + t[:, None] * hidden + c[None, :],
        val.to(out_ptr.dtype.element_ty),
        mask=tc_in,
    )


@triton.jit(do_not_specialize=["batch", "seq_len", "pos_batch_stride"])
def _static_conv_dx_bwd_kernel(
    dy_ptr,
    weight_ptr,
    mask_ptr,
    pos_ptr,
    dx_ptr,
    d_add_res_ptr,
    batch,
    seq_len,
    hidden,
    pos_batch_stride,
    inv_scale,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    WRITE_D_ADD_RES: tl.constexpr,
    EVEN_C: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    b = tl.program_id(2).to(tl.int64)
    t_in = t < seq_len
    c_in = c < hidden
    tc_in = t_in[:, None] if EVEN_C else (t_in[:, None] & c_in[None, :])

    x_base = b * seq_len * hidden
    g0 = tl.load(dy_ptr + x_base + t[:, None] * hidden + c[None, :], mask=tc_in, other=0.0).to(tl.float32)
    if WRITE_D_ADD_RES:
        tl.store(
            d_add_res_ptr + x_base + t[:, None] * hidden + c[None, :],
            g0.to(d_add_res_ptr.dtype.element_ty),
            mask=tc_in,
            eviction_policy="evict_first",
        )
    conv_dx = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)

    for lag in tl.static_range(KERNEL_SIZE):
        if lag == 0:
            if HAS_POS:
                p0 = tl.load(pos_ptr + b * pos_batch_stride + t, mask=t_in, other=0).to(tl.int64)
                g_dst = tl.where((t_in & (p0 >= 0))[:, None], g0, 0.0)
            else:
                g_dst = g0
        else:
            dst_t = t + lag
            dst_in = t_in & (dst_t < seq_len)
            dst_t_safe = tl.minimum(dst_t, seq_len - 1)
            if HAS_POS:
                dst_pos = tl.load(pos_ptr + b * pos_batch_stride + dst_t_safe, mask=dst_in, other=0).to(tl.int64)
                valid_dst = dst_in & (dst_pos >= lag)
            else:
                valid_dst = dst_in
            g_dst = tl.load(
                dy_ptr + x_base + dst_t_safe[:, None] * hidden + c[None, :],
                mask=valid_dst[:, None] if EVEN_C else (valid_dst[:, None] & c_in[None, :]),
                other=0.0,
            ).to(tl.float32)
        w = (
            tl.load(weight_ptr + c * KERNEL_SIZE + (KERNEL_SIZE - 1 - lag)).to(tl.float32)
            if EVEN_C
            else tl.load(weight_ptr + c * KERNEL_SIZE + (KERNEL_SIZE - 1 - lag), mask=c_in, other=0.0).to(tl.float32)
        )
        conv_dx += g_dst * w[None, :]

    if HAS_MASK:
        m = tl.load(mask_ptr + b * seq_len + t, mask=t_in, other=0).to(tl.float32)
        conv_dx = tl.where(m[:, None] != 0.0, conv_dx, 0.0)

    tl.store(
        dx_ptr + x_base + t[:, None] * hidden + c[None, :],
        ((g0 + conv_dx) * inv_scale).to(dx_ptr.dtype.element_ty),
        mask=tc_in,
    )


@triton.jit(do_not_specialize=["batch", "seq_len", "pos_batch_stride"])
def _static_conv_fwd_k4_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    mask_ptr,
    pos_ptr,
    add_res_ptr,
    out_ptr,
    batch,
    seq_len,
    hidden,
    pos_batch_stride,
    inv_scale,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_ADD_RES: tl.constexpr,
    EVEN_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """1D shift-register ``K == 4`` static causal short conv: preloads weights/halo once and reads each row once."""
    c = tl.program_id(0).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    t0 = tl.program_id(1).to(tl.int64) * BLOCK_T
    b = tl.program_id(2).to(tl.int64)
    c_in = c < hidden
    t_end = tl.minimum(t0 + BLOCK_T, seq_len)

    x_base = b * seq_len * hidden
    if EVEN_C:
        w0 = tl.load(weight_ptr + c * 4 + 3).to(tl.float32)
        w1 = tl.load(weight_ptr + c * 4 + 2).to(tl.float32)
        w2 = tl.load(weight_ptr + c * 4 + 1).to(tl.float32)
        w3 = tl.load(weight_ptr + c * 4 + 0).to(tl.float32)
        bias_c = tl.load(bias_ptr + c).to(tl.float32) if HAS_BIAS else tl.zeros((BLOCK_C,), dtype=tl.float32)
    else:
        w0 = tl.load(weight_ptr + c * 4 + 3, mask=c_in, other=0.0).to(tl.float32)
        w1 = tl.load(weight_ptr + c * 4 + 2, mask=c_in, other=0.0).to(tl.float32)
        w2 = tl.load(weight_ptr + c * 4 + 1, mask=c_in, other=0.0).to(tl.float32)
        w3 = tl.load(weight_ptr + c * 4 + 0, mask=c_in, other=0.0).to(tl.float32)
        bias_c = (
            tl.load(bias_ptr + c, mask=c_in, other=0.0).to(tl.float32)
            if HAS_BIAS
            else tl.zeros((BLOCK_C,), dtype=tl.float32)
        )

    w0_s = w0 * inv_scale
    w1_s = w1 * inv_scale
    w2_s = w2 * inv_scale
    w3_s = w3 * inv_scale
    w0_res_s = (1.0 + w0) * inv_scale
    if HAS_BIAS:
        bias_s = bias_c * inv_scale

    xm3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    xm2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    xm1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    if t0 >= 3:
        h3 = t0 - 3
        xm3 = (
            tl.load(x_ptr + x_base + h3 * hidden + c).to(tl.float32)
            if EVEN_C
            else tl.load(x_ptr + x_base + h3 * hidden + c, mask=c_in, other=0.0).to(tl.float32)
        )
        if HAS_MASK:
            m_h = tl.load(mask_ptr + b * seq_len + h3).to(tl.float32)
            xm3 = tl.where(m_h != 0.0, xm3, 0.0)
    if t0 >= 2:
        h2 = t0 - 2
        xm2 = (
            tl.load(x_ptr + x_base + h2 * hidden + c).to(tl.float32)
            if EVEN_C
            else tl.load(x_ptr + x_base + h2 * hidden + c, mask=c_in, other=0.0).to(tl.float32)
        )
        if HAS_MASK:
            m_h = tl.load(mask_ptr + b * seq_len + h2).to(tl.float32)
            xm2 = tl.where(m_h != 0.0, xm2, 0.0)
    if t0 >= 1:
        h1 = t0 - 1
        xm1 = (
            tl.load(x_ptr + x_base + h1 * hidden + c).to(tl.float32)
            if EVEN_C
            else tl.load(x_ptr + x_base + h1 * hidden + c, mask=c_in, other=0.0).to(tl.float32)
        )
        if HAS_MASK:
            m_h = tl.load(mask_ptr + b * seq_len + h1).to(tl.float32)
            xm1 = tl.where(m_h != 0.0, xm1, 0.0)

    if HAS_POS:
        t_offs = t0 + tl.arange(0, BLOCK_T)
        pos_tile = tl.load(pos_ptr + b * pos_batch_stride + t_offs, mask=t_offs < seq_len, other=3).to(tl.int64)
        is_interior = (t0 >= 3) & (t0 + BLOCK_T <= seq_len) & (tl.min(pos_tile, axis=0) >= 3)
    else:
        is_interior = (t0 >= 3) & (t0 + BLOCK_T <= seq_len)

    if is_interior:
        # 2-row unrolled interior pipeline (requires even BLOCK_T): issue both rows' x (+ add_res) 128-bit loads
        # back-to-back to double bytes-in-flight per warp before FMA/store and cut shift-register moves in half.
        tl.static_assert(BLOCK_T % 2 == 0)
        for step in range(0, BLOCK_T, 2):
            t_a = t0 + step
            t_b = t_a + 1
            row_a = x_base + t_a * hidden + c
            row_b = row_a + hidden
            if EVEN_C:
                x_a = tl.load(x_ptr + row_a).to(tl.float32)
                x_b = tl.load(x_ptr + row_b).to(tl.float32)
            else:
                x_a = tl.load(x_ptr + row_a, mask=c_in, other=0.0).to(tl.float32)
                x_b = tl.load(x_ptr + row_b, mask=c_in, other=0.0).to(tl.float32)
            if HAS_ADD_RES:
                if EVEN_C:
                    add_a = tl.load(add_res_ptr + row_a, eviction_policy="evict_first").to(tl.float32)
                    add_b = tl.load(add_res_ptr + row_b, eviction_policy="evict_first").to(tl.float32)
                else:
                    add_a = tl.load(add_res_ptr + row_a, mask=c_in, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    add_b = tl.load(add_res_ptr + row_b, mask=c_in, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
            if HAS_MASK:
                m_a = tl.load(mask_ptr + b * seq_len + t_a).to(tl.float32)
                m_b = tl.load(mask_ptr + b * seq_len + t_b).to(tl.float32)
                xm_a = tl.where(m_a != 0.0, x_a, 0.0)
                xm_b = tl.where(m_b != 0.0, x_b, 0.0)
                acc_a = (x_a * inv_scale + bias_s) if HAS_BIAS else (x_a * inv_scale)
                acc_a += xm_a * w0_s + xm1 * w1_s + xm2 * w2_s + xm3 * w3_s
                acc_b = (x_b * inv_scale + bias_s) if HAS_BIAS else (x_b * inv_scale)
                acc_b += xm_b * w0_s + xm_a * w1_s + xm1 * w2_s + xm2 * w3_s
            else:
                xm_a = x_a
                xm_b = x_b
                acc_a = (x_a * w0_res_s + bias_s) if HAS_BIAS else (x_a * w0_res_s)
                acc_a += xm1 * w1_s + xm2 * w2_s + xm3 * w3_s
                acc_b = (x_b * w0_res_s + bias_s) if HAS_BIAS else (x_b * w0_res_s)
                acc_b += xm_a * w1_s + xm1 * w2_s + xm2 * w3_s
            conv_a = acc_a.to(x_ptr.dtype.element_ty)
            conv_b = acc_b.to(x_ptr.dtype.element_ty)
            if HAS_ADD_RES:
                val_a = add_a + conv_a.to(tl.float32)
                val_b = add_b + conv_b.to(tl.float32)
            else:
                val_a = conv_a.to(tl.float32)
                val_b = conv_b.to(tl.float32)
            if EVEN_C:
                tl.store(out_ptr + row_a, val_a.to(out_ptr.dtype.element_ty))
                tl.store(out_ptr + row_b, val_b.to(out_ptr.dtype.element_ty))
            else:
                tl.store(out_ptr + row_a, val_a.to(out_ptr.dtype.element_ty), mask=c_in)
                tl.store(out_ptr + row_b, val_b.to(out_ptr.dtype.element_ty), mask=c_in)
            xm3 = xm1
            xm2 = xm_a
            xm1 = xm_b
    else:
        t_cur = t0
        while t_cur < t_end:
            row_off = x_base + t_cur * hidden + c
            x_cur = (
                tl.load(x_ptr + row_off).to(tl.float32)
                if EVEN_C
                else tl.load(x_ptr + row_off, mask=c_in, other=0.0).to(tl.float32)
            )
            if HAS_MASK:
                m_cur = tl.load(mask_ptr + b * seq_len + t_cur).to(tl.float32)
                xm0 = tl.where(m_cur != 0.0, x_cur, 0.0)
                acc = (x_cur * inv_scale + bias_s) if HAS_BIAS else (x_cur * inv_scale)
                if HAS_POS:
                    pos_cur = tl.load(pos_ptr + b * pos_batch_stride + t_cur).to(tl.int64)
                    if pos_cur >= 0:
                        acc += xm0 * w0_s
                    if (t_cur >= 1) & (pos_cur >= 1):
                        acc += xm1 * w1_s
                    if (t_cur >= 2) & (pos_cur >= 2):
                        acc += xm2 * w2_s
                    if (t_cur >= 3) & (pos_cur >= 3):
                        acc += xm3 * w3_s
                else:
                    acc += xm0 * w0_s
                    if t_cur >= 1:
                        acc += xm1 * w1_s
                    if t_cur >= 2:
                        acc += xm2 * w2_s
                    if t_cur >= 3:
                        acc += xm3 * w3_s
            else:
                xm0 = x_cur
                if HAS_POS:
                    pos_cur = tl.load(pos_ptr + b * pos_batch_stride + t_cur).to(tl.int64)
                    if pos_cur >= 0:
                        acc = (x_cur * w0_res_s + bias_s) if HAS_BIAS else (x_cur * w0_res_s)
                    else:
                        acc = (x_cur * inv_scale + bias_s) if HAS_BIAS else (x_cur * inv_scale)
                    if (t_cur >= 1) & (pos_cur >= 1):
                        acc += xm1 * w1_s
                    if (t_cur >= 2) & (pos_cur >= 2):
                        acc += xm2 * w2_s
                    if (t_cur >= 3) & (pos_cur >= 3):
                        acc += xm3 * w3_s
                else:
                    acc = (x_cur * w0_res_s + bias_s) if HAS_BIAS else (x_cur * w0_res_s)
                    if t_cur >= 1:
                        acc += xm1 * w1_s
                    if t_cur >= 2:
                        acc += xm2 * w2_s
                    if t_cur >= 3:
                        acc += xm3 * w3_s
            conv_out = acc.to(x_ptr.dtype.element_ty)
            if HAS_ADD_RES:
                add_r = (
                    tl.load(add_res_ptr + row_off, eviction_policy="evict_first").to(tl.float32)
                    if EVEN_C
                    else tl.load(add_res_ptr + row_off, mask=c_in, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                )
                val = add_r + conv_out.to(tl.float32)
            else:
                val = conv_out.to(tl.float32)
            if EVEN_C:
                tl.store(out_ptr + row_off, val.to(out_ptr.dtype.element_ty))
            else:
                tl.store(out_ptr + row_off, val.to(out_ptr.dtype.element_ty), mask=c_in)
            xm3 = xm2
            xm2 = xm1
            xm1 = xm0
            t_cur += 1


@triton.jit(do_not_specialize=["batch", "seq_len", "pos_batch_stride"])
def _static_conv_dx_bwd_k4_kernel(
    dy_ptr,
    weight_ptr,
    mask_ptr,
    pos_ptr,
    dx_ptr,
    d_add_res_ptr,
    batch,
    seq_len,
    hidden,
    pos_batch_stride,
    inv_scale,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    WRITE_D_ADD_RES: tl.constexpr,
    EVEN_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Reverse 1D shift-register ``K == 4`` static conv dx backward: reads each ``dy`` row and ``pos`` scalar once."""
    c = tl.program_id(0).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    t0 = tl.program_id(1).to(tl.int64) * BLOCK_T
    b = tl.program_id(2).to(tl.int64)
    c_in = c < hidden
    t_end = tl.minimum(t0 + BLOCK_T, seq_len)

    x_base = b * seq_len * hidden
    if EVEN_C:
        w0 = tl.load(weight_ptr + c * 4 + 3).to(tl.float32)
        w1 = tl.load(weight_ptr + c * 4 + 2).to(tl.float32)
        w2 = tl.load(weight_ptr + c * 4 + 1).to(tl.float32)
        w3 = tl.load(weight_ptr + c * 4 + 0).to(tl.float32)
    else:
        w0 = tl.load(weight_ptr + c * 4 + 3, mask=c_in, other=0.0).to(tl.float32)
        w1 = tl.load(weight_ptr + c * 4 + 2, mask=c_in, other=0.0).to(tl.float32)
        w2 = tl.load(weight_ptr + c * 4 + 1, mask=c_in, other=0.0).to(tl.float32)
        w3 = tl.load(weight_ptr + c * 4 + 0, mask=c_in, other=0.0).to(tl.float32)

    w0_s = w0 * inv_scale
    w1_s = w1 * inv_scale
    w2_s = w2 * inv_scale
    w3_s = w3 * inv_scale
    w0_res_s = (1.0 + w0) * inv_scale

    g_p1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    g_p2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    g_p3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    p_p1 = tl.full([], 0, tl.int64)
    p_p2 = tl.full([], 0, tl.int64)
    p_p3 = tl.full([], 0, tl.int64)
    if t_end < seq_len:
        g_p1 = (
            tl.load(dy_ptr + x_base + t_end * hidden + c).to(tl.float32)
            if EVEN_C
            else tl.load(dy_ptr + x_base + t_end * hidden + c, mask=c_in, other=0.0).to(tl.float32)
        )
        if HAS_POS:
            p_p1 = tl.load(pos_ptr + b * pos_batch_stride + t_end).to(tl.int64)
    if t_end + 1 < seq_len:
        h2 = t_end + 1
        g_p2 = (
            tl.load(dy_ptr + x_base + h2 * hidden + c).to(tl.float32)
            if EVEN_C
            else tl.load(dy_ptr + x_base + h2 * hidden + c, mask=c_in, other=0.0).to(tl.float32)
        )
        if HAS_POS:
            p_p2 = tl.load(pos_ptr + b * pos_batch_stride + h2).to(tl.int64)
    if t_end + 2 < seq_len:
        h3 = t_end + 2
        g_p3 = (
            tl.load(dy_ptr + x_base + h3 * hidden + c).to(tl.float32)
            if EVEN_C
            else tl.load(dy_ptr + x_base + h3 * hidden + c, mask=c_in, other=0.0).to(tl.float32)
        )
        if HAS_POS:
            p_p3 = tl.load(pos_ptr + b * pos_batch_stride + h3).to(tl.int64)

    if HAS_POS:
        t_offs = t0 + tl.arange(0, BLOCK_T)
        pos_tile = tl.load(pos_ptr + b * pos_batch_stride + t_offs, mask=t_offs < seq_len, other=3).to(tl.int64)
        min_pos = tl.minimum(tl.min(pos_tile, axis=0), tl.minimum(p_p1, tl.minimum(p_p2, p_p3)))
        is_interior = (t0 + BLOCK_T + 3 <= seq_len) & (min_pos >= 3)
    else:
        is_interior = t0 + BLOCK_T + 3 <= seq_len

    if is_interior:
        # 2-row reverse unroll (requires even BLOCK_T): issue both rows' dy loads back-to-back for 2x MLP/warp.
        tl.static_assert(BLOCK_T % 2 == 0)
        for rev in range(0, BLOCK_T, 2):
            t_a = t_end - 1 - rev
            t_b = t_a - 1
            row_a = x_base + t_a * hidden + c
            row_b = row_a - hidden
            if EVEN_C:
                g_a = tl.load(dy_ptr + row_a).to(tl.float32)
                g_b = tl.load(dy_ptr + row_b).to(tl.float32)
            else:
                g_a = tl.load(dy_ptr + row_a, mask=c_in, other=0.0).to(tl.float32)
                g_b = tl.load(dy_ptr + row_b, mask=c_in, other=0.0).to(tl.float32)
            if WRITE_D_ADD_RES:
                if EVEN_C:
                    tl.store(
                        d_add_res_ptr + row_a,
                        g_a.to(d_add_res_ptr.dtype.element_ty),
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        d_add_res_ptr + row_b,
                        g_b.to(d_add_res_ptr.dtype.element_ty),
                        eviction_policy="evict_first",
                    )
                else:
                    tl.store(
                        d_add_res_ptr + row_a,
                        g_a.to(d_add_res_ptr.dtype.element_ty),
                        mask=c_in,
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        d_add_res_ptr + row_b,
                        g_b.to(d_add_res_ptr.dtype.element_ty),
                        mask=c_in,
                        eviction_policy="evict_first",
                    )
            if HAS_MASK:
                m_a = tl.load(mask_ptr + b * seq_len + t_a).to(tl.float32)
                m_b = tl.load(mask_ptr + b * seq_len + t_b).to(tl.float32)
                if m_a != 0.0:  # noqa: SIM108
                    acc_a = g_a * w0_res_s + g_p1 * w1_s + g_p2 * w2_s + g_p3 * w3_s
                else:
                    acc_a = g_a * inv_scale
                if m_b != 0.0:  # noqa: SIM108
                    acc_b = g_b * w0_res_s + g_a * w1_s + g_p1 * w2_s + g_p2 * w3_s
                else:
                    acc_b = g_b * inv_scale
            else:
                acc_a = g_a * w0_res_s + g_p1 * w1_s + g_p2 * w2_s + g_p3 * w3_s
                acc_b = g_b * w0_res_s + g_a * w1_s + g_p1 * w2_s + g_p2 * w3_s
            out_a = acc_a.to(dx_ptr.dtype.element_ty)
            out_b = acc_b.to(dx_ptr.dtype.element_ty)
            if EVEN_C:
                tl.store(dx_ptr + row_a, out_a)
                tl.store(dx_ptr + row_b, out_b)
            else:
                tl.store(dx_ptr + row_a, out_a, mask=c_in)
                tl.store(dx_ptr + row_b, out_b, mask=c_in)
            g_p3 = g_p1
            g_p2 = g_a
            g_p1 = g_b
    else:
        t_cur = t_end - 1
        while t_cur >= t0:
            row_off = x_base + t_cur * hidden + c
            g_cur = (
                tl.load(dy_ptr + row_off).to(tl.float32)
                if EVEN_C
                else tl.load(dy_ptr + row_off, mask=c_in, other=0.0).to(tl.float32)
            )
            if WRITE_D_ADD_RES:
                if EVEN_C:
                    tl.store(
                        d_add_res_ptr + row_off,
                        g_cur.to(d_add_res_ptr.dtype.element_ty),
                        eviction_policy="evict_first",
                    )
                else:
                    tl.store(
                        d_add_res_ptr + row_off,
                        g_cur.to(d_add_res_ptr.dtype.element_ty),
                        mask=c_in,
                        eviction_policy="evict_first",
                    )
            p_cur = tl.load(pos_ptr + b * pos_batch_stride + t_cur).to(tl.int64) if HAS_POS else t_cur
            if HAS_MASK:
                conv_dx = tl.zeros((BLOCK_C,), dtype=tl.float32)
                if HAS_POS:
                    if p_cur >= 0:
                        conv_dx += g_cur * w0_s
                    if (t_cur + 1 < seq_len) & (p_p1 >= 1):
                        conv_dx += g_p1 * w1_s
                    if (t_cur + 2 < seq_len) & (p_p2 >= 2):
                        conv_dx += g_p2 * w2_s
                    if (t_cur + 3 < seq_len) & (p_p3 >= 3):
                        conv_dx += g_p3 * w3_s
                else:
                    conv_dx += g_cur * w0_s
                    if t_cur + 1 < seq_len:
                        conv_dx += g_p1 * w1_s
                    if t_cur + 2 < seq_len:
                        conv_dx += g_p2 * w2_s
                    if t_cur + 3 < seq_len:
                        conv_dx += g_p3 * w3_s
                m_cur = tl.load(mask_ptr + b * seq_len + t_cur).to(tl.float32)
                acc = tl.where(m_cur != 0.0, g_cur * inv_scale + conv_dx, g_cur * inv_scale)
            else:
                if HAS_POS:
                    if p_cur >= 0:  # noqa: SIM108
                        acc = g_cur * w0_res_s
                    else:
                        acc = g_cur * inv_scale
                    if (t_cur + 1 < seq_len) & (p_p1 >= 1):
                        acc += g_p1 * w1_s
                    if (t_cur + 2 < seq_len) & (p_p2 >= 2):
                        acc += g_p2 * w2_s
                    if (t_cur + 3 < seq_len) & (p_p3 >= 3):
                        acc += g_p3 * w3_s
                else:
                    acc = g_cur * w0_res_s
                    if t_cur + 1 < seq_len:
                        acc += g_p1 * w1_s
                    if t_cur + 2 < seq_len:
                        acc += g_p2 * w2_s
                    if t_cur + 3 < seq_len:
                        acc += g_p3 * w3_s
            out_val = acc.to(dx_ptr.dtype.element_ty)
            if EVEN_C:
                tl.store(dx_ptr + row_off, out_val)
            else:
                tl.store(dx_ptr + row_off, out_val, mask=c_in)
            g_p3 = g_p2
            p_p3 = p_p2
            g_p2 = g_p1
            p_p2 = p_p1
            g_p1 = g_cur
            p_p1 = p_cur
            t_cur -= 1


@triton.jit(do_not_specialize=["batch", "seq_len", "pos_batch_stride", "num_t_blocks"])
def _static_conv_wgrad_partial_kernel(
    x_ptr,
    dy_ptr,
    mask_ptr,
    pos_ptr,
    dw_part_ptr,
    db_part_ptr,
    batch,
    seq_len,
    hidden,
    pos_batch_stride,
    num_t_blocks,
    inv_scale,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Per ``(b, t_block, c_block)`` partial sum for ``dw`` and ``db`` (reduced across blocks in torch, zero atomics)."""
    b = tl.program_id(0).to(tl.int64)
    tb = tl.program_id(1).to(tl.int64)
    c = tl.program_id(2).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_in = c < hidden
    t = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    t_in = t < seq_len
    tc_in = t_in[:, None] & c_in[None, :]

    x_base = b * seq_len * hidden
    g = tl.load(dy_ptr + x_base + t[:, None] * hidden + c[None, :], mask=tc_in, other=0.0).to(tl.float32) * inv_scale
    pos = tl.load(pos_ptr + b * pos_batch_stride + t, mask=t_in, other=0).to(tl.int64) if HAS_POS else t

    part_row = b * num_t_blocks + tb
    if HAS_BIAS:
        tl.store(db_part_ptr + part_row * hidden + c, tl.sum(g, axis=0), mask=c_in)

    for lag in tl.static_range(KERNEL_SIZE):
        src_t = t - lag
        valid_t = t_in & (src_t >= 0) & (pos >= lag)
        src_t_safe = tl.maximum(src_t, 0)
        x_lag = tl.load(
            x_ptr + x_base + src_t_safe[:, None] * hidden + c[None, :],
            mask=valid_t[:, None] & c_in[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_MASK:
            m_lag = tl.load(mask_ptr + b * seq_len + src_t_safe, mask=valid_t, other=0).to(tl.float32)
            x_lag = tl.where(m_lag[:, None] != 0.0, x_lag, 0.0)
        dw_lag = tl.sum(g * x_lag, axis=0)
        tl.store(
            dw_part_ptr + (part_row * hidden + c) * KERNEL_SIZE + (KERNEL_SIZE - 1 - lag),
            dw_lag,
            mask=c_in,
        )


def _launch_static_short_conv_fwd(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    add_residual: torch.Tensor | None,
    out_dtype: torch.dtype | None,
    *,
    skip_kernel: bool = False,
):
    batch, seq_len, hidden = hidden_states.shape
    kernel_size = weight.shape[-1]
    inv_scale = 1.0 / math.sqrt(kernel_size + 1)
    x_c = hidden_states if skip_kernel else hidden_states.contiguous()
    w_c = weight.contiguous()
    b_c = None if bias is None else (bias if skip_kernel else bias.contiguous())
    m_c = (
        None
        if conv_mask is None
        else (
            conv_mask if conv_mask.dtype == torch.bool and conv_mask.is_contiguous() else conv_mask.bool().contiguous()
        ).reshape(batch, seq_len)
    )
    p_c = None if position_ids is None else position_ids.contiguous()
    res_c = None if add_residual is None else (add_residual if skip_kernel else add_residual.contiguous())
    pos_batch_stride = 0 if (p_c is None or p_c.shape[0] == 1) else seq_len
    target_dtype = x_c.dtype if out_dtype is None else out_dtype

    if skip_kernel:
        out = torch.zeros((), device=x_c.device, dtype=target_dtype).expand(x_c.shape)
    else:
        out = torch.empty(x_c.shape, device=x_c.device, dtype=target_dtype)
    if not skip_kernel and batch > 0 and seq_len > 0 and hidden > 0:
        b_arg = b_c if b_c is not None else w_c
        m_arg = m_c if m_c is not None else x_c
        p_arg = p_c if p_c is not None else x_c
        res_arg = res_c if res_c is not None else x_c
        if kernel_size == 4:
            gx = triton.cdiv(hidden, _STATIC_K4_BLOCK_C)
            gy = triton.cdiv(seq_len, _STATIC_K4_BLOCK_T)
            dev_idx = x_c.device.index if x_c.device.type == "cuda" else -1
            even_c = hidden % _STATIC_K4_BLOCK_C == 0
            align_or = (
                (
                    (
                        x_c.data_ptr()
                        | w_c.data_ptr()
                        | b_arg.data_ptr()
                        | m_arg.data_ptr()
                        | p_arg.data_ptr()
                        | res_arg.data_ptr()
                        | out.data_ptr()
                    )
                    & 15
                )
                | int(hidden == 1)
                | ((batch | seq_len | hidden | pos_batch_stride) >> 31)
            )
            key = (
                _static_conv_fwd_k4_kernel,
                dev_idx,
                x_c.dtype,
                w_c.dtype,
                b_arg.dtype,
                m_arg.dtype,
                p_arg.dtype,
                res_arg.dtype,
                out.dtype,
                (hidden & 15) == 0,
                b_c is not None,
                m_c is not None,
                p_c is not None,
                res_c is not None,
                even_c,
                _STATIC_K4_BLOCK_T,
                _STATIC_K4_BLOCK_C,
                _STATIC_K4_NUM_WARPS,
            )
            args = (x_c, w_c, b_arg, m_arg, p_arg, res_arg, out, batch, seq_len, hidden, pos_batch_stride, inv_scale)
            if not try_direct_launch(_static_conv_fwd_k4_kernel, gx, gy, batch, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _static_conv_fwd_k4_kernel,
                    (gx, gy, batch),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "HAS_BIAS": b_c is not None,
                        "HAS_MASK": m_c is not None,
                        "HAS_POS": p_c is not None,
                        "HAS_ADD_RES": res_c is not None,
                        "EVEN_C": even_c,
                        "BLOCK_T": _STATIC_K4_BLOCK_T,
                        "BLOCK_C": _STATIC_K4_BLOCK_C,
                        "num_warps": _STATIC_K4_NUM_WARPS,
                    },
                )
        else:
            grid = (triton.cdiv(hidden, _STATIC_BLOCK_C), triton.cdiv(seq_len, _STATIC_BLOCK_T), batch)
            _static_conv_fwd_kernel[grid](
                x_c,
                w_c,
                b_arg,
                m_arg,
                p_arg,
                res_arg,
                out,
                batch,
                seq_len,
                hidden,
                pos_batch_stride,
                inv_scale,
                HAS_BIAS=b_c is not None,
                HAS_MASK=m_c is not None,
                HAS_POS=p_c is not None,
                HAS_ADD_RES=res_c is not None,
                EVEN_C=hidden % _STATIC_BLOCK_C == 0,
                KERNEL_SIZE=kernel_size,
                BLOCK_T=_STATIC_BLOCK_T,
                BLOCK_C=_STATIC_BLOCK_C,
                num_warps=8,
            )
    return out, x_c, w_c, b_c, m_c, p_c, res_c, batch, seq_len, hidden, kernel_size, pos_batch_stride, inv_scale


class _FusedStaticShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        add_residual: torch.Tensor | None,
        out_dtype: torch.dtype | None,
        skip_add_res_grad_box: list[torch.Tensor | None] | None,
        skip_fwd_kernel: bool = False,
    ) -> torch.Tensor:
        skip_kernel = bool(skip_fwd_kernel) and not weight.requires_grad and (bias is None or not bias.requires_grad)
        out, x_c, w_c, b_c, m_c, p_c, res_c, batch, seq_len, hidden, kernel_size, pos_batch_stride, inv_scale = (
            _launch_static_short_conv_fwd(
                hidden_states, weight, bias, conv_mask, position_ids, add_residual, out_dtype, skip_kernel=skip_kernel
            )
        )
        # Key on the original inputs: `.contiguous()` runs under no_grad inside Function.forward and clears requires_grad.
        ctx.save_for_backward(
            x_c if weight.requires_grad else None,
            w_c if hidden_states.requires_grad else None,
            m_c,
            p_c,
        )
        ctx.meta = (
            batch,
            seq_len,
            hidden,
            kernel_size,
            pos_batch_stride,
            inv_scale,
            b_c is not None,
            None if b_c is None else b_c.dtype,
            w_c.dtype,
            x_c.dtype,
            None if res_c is None else res_c.dtype,
        )
        ctx.skip_add_res_grad_box = skip_add_res_grad_box
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_c, m_c, p_c = ctx.saved_tensors
        (
            batch,
            seq_len,
            hidden,
            kernel_size,
            pos_batch_stride,
            inv_scale,
            has_bias,
            bias_dtype,
            weight_dtype,
            x_dtype,
            add_res_dtype,
        ) = ctx.meta
        dy_c = grad_out.contiguous()
        need_x = ctx.needs_input_grad[0]
        skip_box = ctx.skip_add_res_grad_box
        defer_cast = (
            skip_box is not None and add_res_dtype is not None and add_res_dtype.itemsize < dy_c.dtype.itemsize
        )
        if skip_box is not None and not defer_cast:
            skip_box[0] = dy_c
            need_add_res = False
        elif defer_cast:
            need_add_res = True
        else:
            need_add_res = add_res_dtype is not None and ctx.needs_input_grad[5]

        grad_x = None
        grad_add_res = None
        if need_x:
            grad_x = torch.empty(dy_c.shape, device=dy_c.device, dtype=x_dtype)
            if need_add_res:
                grad_add_res = torch.empty(dy_c.shape, device=dy_c.device, dtype=add_res_dtype)
            if batch > 0 and seq_len > 0 and hidden > 0:
                if kernel_size == 4:
                    gx = triton.cdiv(hidden, _STATIC_K4_BLOCK_C)
                    gy = triton.cdiv(seq_len, _STATIC_K4_BLOCK_T)
                    m_arg = m_c if m_c is not None else dy_c
                    p_arg = p_c if p_c is not None else dy_c
                    res_arg = grad_add_res if grad_add_res is not None else grad_x
                    dev_idx = dy_c.device.index if dy_c.device.type == "cuda" else -1
                    even_c = hidden % _STATIC_K4_BLOCK_C == 0
                    align_or = (
                        (
                            (
                                dy_c.data_ptr()
                                | w_c.data_ptr()
                                | m_arg.data_ptr()
                                | p_arg.data_ptr()
                                | grad_x.data_ptr()
                                | res_arg.data_ptr()
                            )
                            & 15
                        )
                        | int(hidden == 1)
                        | ((batch | seq_len | hidden | pos_batch_stride) >> 31)
                    )
                    key = (
                        _static_conv_dx_bwd_k4_kernel,
                        dev_idx,
                        dy_c.dtype,
                        w_c.dtype,
                        m_arg.dtype,
                        p_arg.dtype,
                        grad_x.dtype,
                        res_arg.dtype,
                        (hidden & 15) == 0,
                        m_c is not None,
                        p_c is not None,
                        need_add_res,
                        even_c,
                        _STATIC_K4_BLOCK_T,
                        _STATIC_K4_BLOCK_C,
                        _STATIC_K4_NUM_WARPS,
                    )
                    args = (
                        dy_c,
                        w_c,
                        m_arg,
                        p_arg,
                        grad_x,
                        res_arg,
                        batch,
                        seq_len,
                        hidden,
                        pos_batch_stride,
                        inv_scale,
                    )
                    if not try_direct_launch(
                        _static_conv_dx_bwd_k4_kernel, gx, gy, batch, key, dev_idx, align_or, args
                    ):
                        launch_triton_kernel(
                            _static_conv_dx_bwd_k4_kernel,
                            (gx, gy, batch),
                            key,
                            dev_idx,
                            align_or,
                            args,
                            {
                                "HAS_MASK": m_c is not None,
                                "HAS_POS": p_c is not None,
                                "WRITE_D_ADD_RES": need_add_res,
                                "EVEN_C": even_c,
                                "BLOCK_T": _STATIC_K4_BLOCK_T,
                                "BLOCK_C": _STATIC_K4_BLOCK_C,
                                "num_warps": _STATIC_K4_NUM_WARPS,
                            },
                        )
                else:
                    grid = (triton.cdiv(hidden, _STATIC_BLOCK_C), triton.cdiv(seq_len, _STATIC_BLOCK_T), batch)
                    _static_conv_dx_bwd_kernel[grid](
                        dy_c,
                        w_c,
                        m_c if m_c is not None else dy_c,
                        p_c if p_c is not None else dy_c,
                        grad_x,
                        grad_add_res if grad_add_res is not None else grad_x,
                        batch,
                        seq_len,
                        hidden,
                        pos_batch_stride,
                        inv_scale,
                        HAS_MASK=m_c is not None,
                        HAS_POS=p_c is not None,
                        WRITE_D_ADD_RES=need_add_res,
                        EVEN_C=hidden % _STATIC_BLOCK_C == 0,
                        KERNEL_SIZE=kernel_size,
                        BLOCK_T=_STATIC_BLOCK_T,
                        BLOCK_C=_STATIC_BLOCK_C,
                        num_warps=8,
                    )
        elif need_add_res:
            grad_add_res = dy_c.to(add_res_dtype)
        if defer_cast:
            skip_box[0] = grad_add_res
            grad_add_res = None

        grad_w = None
        grad_b = None
        need_w = ctx.needs_input_grad[1]
        need_b = has_bias and ctx.needs_input_grad[2]
        if need_w or need_b:
            if batch == 0 or seq_len == 0 or hidden == 0:
                grad_w = torch.zeros((hidden, kernel_size), device=dy_c.device, dtype=weight_dtype) if need_w else None
                grad_b = torch.zeros((hidden,), device=dy_c.device, dtype=bias_dtype) if need_b else None
            elif need_w:
                num_t_blocks = triton.cdiv(seq_len, _WGRAD_BLOCK_T)
                dw_part = torch.empty(
                    (batch * num_t_blocks, hidden, kernel_size), device=dy_c.device, dtype=torch.float32
                )
                db_part = (
                    torch.empty((batch * num_t_blocks, hidden), device=dy_c.device, dtype=torch.float32)
                    if need_b
                    else dy_c.new_empty((1,), dtype=torch.float32)
                )
                m_arg = m_c if m_c is not None else dy_c
                p_arg = p_c if p_c is not None else dy_c
                gz = triton.cdiv(hidden, _WGRAD_BLOCK_C)
                dev_idx = (dy_c.device.index or 0) if dy_c.is_cuda else -1
                align_or = (
                    (
                        x_c.data_ptr()
                        | dy_c.data_ptr()
                        | m_arg.data_ptr()
                        | p_arg.data_ptr()
                        | dw_part.data_ptr()
                        | db_part.data_ptr()
                    )
                    & 15
                ) | ((batch | seq_len | hidden | pos_batch_stride | num_t_blocks) >> 31)
                key = (
                    _static_conv_wgrad_partial_kernel,
                    dev_idx,
                    x_c.dtype,
                    dy_c.dtype,
                    m_arg.dtype,
                    p_arg.dtype,
                    hidden,
                    need_b,
                    m_c is not None,
                    p_c is not None,
                    kernel_size,
                    _WGRAD_BLOCK_T,
                    _WGRAD_BLOCK_C,
                )
                args = (
                    x_c,
                    dy_c,
                    m_arg,
                    p_arg,
                    dw_part,
                    db_part,
                    batch,
                    seq_len,
                    hidden,
                    pos_batch_stride,
                    num_t_blocks,
                    inv_scale,
                )
                if not try_direct_launch(
                    _static_conv_wgrad_partial_kernel, batch, num_t_blocks, gz, key, dev_idx, align_or, args
                ):
                    launch_triton_kernel(
                        _static_conv_wgrad_partial_kernel,
                        (batch, num_t_blocks, gz),
                        key,
                        dev_idx,
                        align_or,
                        args,
                        {
                            "HAS_BIAS": need_b,
                            "HAS_MASK": m_c is not None,
                            "HAS_POS": p_c is not None,
                            "KERNEL_SIZE": kernel_size,
                            "BLOCK_T": _WGRAD_BLOCK_T,
                            "BLOCK_C": _WGRAD_BLOCK_C,
                        },
                    )
                grad_w = dw_part.sum(dim=0).to(weight_dtype)
                if need_b:
                    grad_b = db_part.sum(dim=0).to(bias_dtype)
            else:
                grad_b = (dy_c.float().sum(dim=(0, 1)) * inv_scale).to(bias_dtype)

        return grad_x, grad_w, grad_b, None, None, grad_add_res, None, None, None


@triton.jit(do_not_specialize=["batch", "seq_len", "num_heads", "pos_batch_stride", "dyn_tok_stride"])
def _dynamic_conv_fwd_kernel(
    x_ptr,
    static_w_ptr,
    dyn_w_ptr,
    mask_ptr,
    pos_ptr,
    out_ptr,
    batch,
    seq_len,
    num_heads,
    head_dim,
    pos_batch_stride,
    dyn_tok_stride,
    inv_scale,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    EVEN_D: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One ``(head, t_block, b)`` tile over ``[BLOCK_T, head_dim]``; varying head fastest shares ``dyn_w``/``x`` in L2."""
    h = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    b = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    t_in = t < seq_len
    d_in = d < head_dim
    td_in = t_in[:, None] if EVEN_D else (t_in[:, None] & d_in[None, :])

    hidden = num_heads * head_dim
    c = h * head_dim + d
    x_base = b * seq_len * hidden
    res = tl.load(x_ptr + x_base + t[:, None] * hidden + c[None, :], mask=td_in, other=0.0).to(tl.float32)
    pos = tl.load(pos_ptr + b * pos_batch_stride + t, mask=t_in, other=0).to(tl.int64) if HAS_POS else t

    bt = b * seq_len + t
    dyn_base = bt * dyn_tok_stride + h * KERNEL_SIZE
    acc = res
    for lag in tl.static_range(KERNEL_SIZE):
        if lag == 0:
            x_lag = tl.where((t_in & (pos >= 0))[:, None], res, 0.0) if HAS_POS else res
            if HAS_MASK:
                m0 = tl.load(mask_ptr + b * seq_len + t, mask=t_in, other=0).to(tl.float32)
                x_lag = tl.where(m0[:, None] != 0.0, x_lag, 0.0)
        else:
            src_t = t - lag
            valid_t = t_in & (src_t >= 0) & (pos >= lag)
            src_t_safe = tl.maximum(src_t, 0)
            x_lag = tl.load(
                x_ptr + x_base + src_t_safe[:, None] * hidden + c[None, :],
                mask=valid_t[:, None] if EVEN_D else (valid_t[:, None] & d_in[None, :]),
                other=0.0,
            ).to(tl.float32)
            if HAS_MASK:
                m_lag = tl.load(mask_ptr + b * seq_len + src_t_safe, mask=valid_t, other=0).to(tl.float32)
                x_lag = tl.where(m_lag[:, None] != 0.0, x_lag, 0.0)
        sw = (
            tl.load(static_w_ptr + lag * hidden + c).to(tl.float32)
            if EVEN_D
            else tl.load(static_w_ptr + lag * hidden + c, mask=d_in, other=0.0).to(tl.float32)
        )
        dw = tl.load(dyn_w_ptr + dyn_base + lag, mask=t_in, other=0.0).to(tl.float32)
        acc += x_lag * (sw[None, :] + dw[:, None])

    tl.store(
        out_ptr + x_base + t[:, None] * hidden + c[None, :],
        (acc * inv_scale).to(out_ptr.dtype.element_ty),
        mask=td_in,
    )


@triton.jit(do_not_specialize=["batch", "seq_len", "num_heads", "pos_batch_stride", "dyn_tok_stride"])
def _dynamic_conv_bwd_kernel(
    x_ptr,
    static_w_ptr,
    dyn_w_ptr,
    dy_ptr,
    mask_ptr,
    pos_ptr,
    dx_ptr,
    ddyn_w_ptr,
    batch,
    seq_len,
    num_heads,
    head_dim,
    pos_batch_stride,
    dyn_tok_stride,
    inv_scale,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DDYN: tl.constexpr,
    EVEN_D: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused ``dx`` and ``d_dyn_w`` backward for one ``(head, t_block, b)`` tile with zero atomics."""
    h = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    b = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    t_in = t < seq_len
    d_in = d < head_dim
    td_in = t_in[:, None] if EVEN_D else (t_in[:, None] & d_in[None, :])

    hidden = num_heads * head_dim
    c = h * head_dim + d
    x_base = b * seq_len * hidden
    g0 = tl.load(dy_ptr + x_base + t[:, None] * hidden + c[None, :], mask=td_in, other=0.0).to(tl.float32) * inv_scale
    pos = tl.load(pos_ptr + b * pos_batch_stride + t, mask=t_in, other=0).to(tl.int64) if HAS_POS else t

    if COMPUTE_DDYN:
        bt = b * seq_len + t
        dyn_out_base = (bt * num_heads + h) * KERNEL_SIZE
        for lag in tl.static_range(KERNEL_SIZE):
            src_t = t - lag
            valid_t = t_in & (src_t >= 0) & (pos >= lag)
            src_t_safe = tl.maximum(src_t, 0)
            x_lag = tl.load(
                x_ptr + x_base + src_t_safe[:, None] * hidden + c[None, :],
                mask=valid_t[:, None] if EVEN_D else (valid_t[:, None] & d_in[None, :]),
                other=0.0,
            ).to(tl.float32)
            if HAS_MASK:
                m_lag = tl.load(mask_ptr + b * seq_len + src_t_safe, mask=valid_t, other=0).to(tl.float32)
                x_lag = tl.where(m_lag[:, None] != 0.0, x_lag, 0.0)
            val = tl.sum(g0 * x_lag, axis=1)
            tl.store(
                ddyn_w_ptr + dyn_out_base + lag,
                val.to(ddyn_w_ptr.dtype.element_ty),
                mask=t_in,
            )

    if COMPUTE_DX:
        conv_dx = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
        for lag in tl.static_range(KERNEL_SIZE):
            if lag == 0:
                if HAS_POS:
                    valid_dst = t_in & (pos >= 0)
                    g_dst = tl.where(valid_dst[:, None], g0, 0.0)
                else:
                    valid_dst = t_in
                    g_dst = g0
                dst_t_safe = tl.minimum(t, seq_len - 1)
            else:
                dst_t = t + lag
                dst_in = t_in & (dst_t < seq_len)
                dst_t_safe = tl.minimum(dst_t, seq_len - 1)
                if HAS_POS:
                    dst_pos = tl.load(pos_ptr + b * pos_batch_stride + dst_t_safe, mask=dst_in, other=0).to(tl.int64)
                    valid_dst = dst_in & (dst_pos >= lag)
                else:
                    valid_dst = dst_in
                g_dst = (
                    tl.load(
                        dy_ptr + x_base + dst_t_safe[:, None] * hidden + c[None, :],
                        mask=valid_dst[:, None] if EVEN_D else (valid_dst[:, None] & d_in[None, :]),
                        other=0.0,
                    ).to(tl.float32)
                    * inv_scale
                )
            sw = (
                tl.load(static_w_ptr + lag * hidden + c).to(tl.float32)
                if EVEN_D
                else tl.load(static_w_ptr + lag * hidden + c, mask=d_in, other=0.0).to(tl.float32)
            )
            dst_bt = b * seq_len + dst_t_safe
            dw = tl.load(dyn_w_ptr + dst_bt * dyn_tok_stride + h * KERNEL_SIZE + lag, mask=valid_dst, other=0.0).to(
                tl.float32
            )
            conv_dx += g_dst * (sw[None, :] + dw[:, None])
        if HAS_MASK:
            m = tl.load(mask_ptr + b * seq_len + t, mask=t_in, other=0).to(tl.float32)
            conv_dx = tl.where(m[:, None] != 0.0, conv_dx, 0.0)
        tl.store(
            dx_ptr + x_base + t[:, None] * hidden + c[None, :],
            (g0 + conv_dx).to(dx_ptr.dtype.element_ty),
            mask=td_in,
        )


@triton.jit
def _l2_clip_bwd_from_out(dy, y_out, norm, scale, threshold, HAS_SCALE: tl.constexpr):
    denom = norm + _L2_CLIP_EPS
    raw_c = threshold / denom
    clipped = raw_c < 1.0
    c = tl.where(clipped, raw_c, 1.0)
    dot = tl.sum(dy * y_out, axis=1)
    safe_norm = tl.maximum(norm, 1e-12)
    proj = tl.where(clipped, dot / (safe_norm * threshold), 0.0)
    du = dy * c[:, None] - y_out * proj[:, None]
    return du * scale[None, :] if HAS_SCALE else du


@triton.jit
def _l2_clip_bwd_from_out_1d(dy, y_out, norm, scale_or_inv, threshold, inv_threshold, HAS_SCALE: tl.constexpr):
    denom = norm + _L2_CLIP_EPS
    raw_c = threshold / denom
    clipped = raw_c < 1.0
    c = tl.where(clipped, raw_c, 1.0)
    dot = tl.sum(dy * y_out, axis=0)
    safe_norm = tl.maximum(norm, 1e-12)
    proj = tl.where(clipped, (dot * inv_threshold) / safe_norm, 0.0)
    if HAS_SCALE:
        return (dy * c - y_out * proj) * scale_or_inv
    return dy * (c * scale_or_inv) - y_out * (proj * scale_or_inv)


@triton.jit(do_not_specialize=["batch", "seq_len", "num_heads", "pos_batch_stride", "dyn_tok_stride"])
def _dynamic_conv_l2_clip_fwd_kernel(
    x_ptr,
    static_w_ptr,
    dyn_w_ptr,
    scale_ptr,
    mask_ptr,
    pos_ptr,
    out_ptr,
    norm_ptr,
    batch,
    seq_len,
    num_heads,
    head_dim,
    pos_batch_stride,
    dyn_tok_stride,
    inv_scale,
    threshold,
    HAS_SCALE: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    SAVE_NORM: tl.constexpr,
    EVEN_D: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused dynamic short conv -> optional scale -> L2Clip -> contiguous ``[B, H, L, D]`` output."""
    h = tl.program_id(0).to(tl.int64)
    t0 = tl.program_id(1).to(tl.int64) * BLOCK_T
    t = t0 + tl.arange(0, BLOCK_T)
    b = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    t_in = t < seq_len
    d_in = d < head_dim
    td_in = t_in[:, None] if EVEN_D else (t_in[:, None] & d_in[None, :])

    hidden = num_heads * head_dim
    c = h * head_dim + d
    x_base = b * seq_len * hidden
    bt = b * seq_len + t
    dyn_base = bt * dyn_tok_stride + h * KERNEL_SIZE

    if not HAS_MASK and EVEN_D:
        if HAS_POS:
            pos = tl.load(pos_ptr + b * pos_batch_stride + t, mask=t_in, other=0).to(tl.int64)
            is_interior = (
                (t0 >= KERNEL_SIZE - 1) & (t0 + BLOCK_T <= seq_len) & (tl.min(pos, axis=0) >= KERNEL_SIZE - 1)
            )
        else:
            pos = t
            is_interior = (t0 >= KERNEL_SIZE - 1) & (t0 + BLOCK_T <= seq_len)
        if is_interior:
            res = tl.load(x_ptr + x_base + t[:, None] * hidden + c[None, :]).to(tl.float32)
            acc = res
            for lag in tl.static_range(KERNEL_SIZE):
                x_lag = (
                    res
                    if lag == 0
                    else tl.load(x_ptr + x_base + (t - lag)[:, None] * hidden + c[None, :]).to(tl.float32)
                )
                sw = tl.load(static_w_ptr + lag * hidden + c).to(tl.float32)
                dw = tl.load(dyn_w_ptr + dyn_base + lag).to(tl.float32)
                acc += x_lag * (sw[None, :] + dw[:, None])
            # Round conv output to the activation dtype in registers to match unfused sconv -> norm parity.
            conv_out = (acc * inv_scale).to(out_ptr.dtype.element_ty).to(tl.float32)
            if HAS_SCALE:
                s = tl.load(scale_ptr + h * head_dim + d).to(tl.float32)
                u = conv_out * s[None, :]
            else:
                u = conv_out
            norm = tl.sqrt(tl.sum(u * u, axis=1))
            if SAVE_NORM:
                n_tokens = batch * seq_len
                tl.store(norm_ptr + h * n_tokens + bt, norm, eviction_policy="evict_first")
            clip = tl.minimum(threshold / (norm + _L2_CLIP_EPS), 1.0)
            y = u * clip[:, None]
            out_base = (b * num_heads + h) * seq_len * head_dim
            tl.store(
                out_ptr + out_base + t[:, None] * head_dim + d[None, :],
                y.to(out_ptr.dtype.element_ty),
            )
            return
    else:
        pos = tl.load(pos_ptr + b * pos_batch_stride + t, mask=t_in, other=0).to(tl.int64) if HAS_POS else t

    res = tl.load(x_ptr + x_base + t[:, None] * hidden + c[None, :], mask=td_in, other=0.0).to(tl.float32)
    acc = res
    for lag in tl.static_range(KERNEL_SIZE):
        if lag == 0:
            x_lag = tl.where((t_in & (pos >= 0))[:, None], res, 0.0) if HAS_POS else res
            if HAS_MASK:
                m0 = tl.load(mask_ptr + b * seq_len + t, mask=t_in, other=0).to(tl.float32)
                x_lag = tl.where(m0[:, None] != 0.0, x_lag, 0.0)
        else:
            src_t = t - lag
            valid_t = t_in & (src_t >= 0) & (pos >= lag)
            src_t_safe = tl.maximum(src_t, 0)
            x_lag = tl.load(
                x_ptr + x_base + src_t_safe[:, None] * hidden + c[None, :],
                mask=valid_t[:, None] if EVEN_D else (valid_t[:, None] & d_in[None, :]),
                other=0.0,
            ).to(tl.float32)
            if HAS_MASK:
                m_lag = tl.load(mask_ptr + b * seq_len + src_t_safe, mask=valid_t, other=0).to(tl.float32)
                x_lag = tl.where(m_lag[:, None] != 0.0, x_lag, 0.0)
        sw = (
            tl.load(static_w_ptr + lag * hidden + c).to(tl.float32)
            if EVEN_D
            else tl.load(static_w_ptr + lag * hidden + c, mask=d_in, other=0.0).to(tl.float32)
        )
        dw = tl.load(dyn_w_ptr + dyn_base + lag, mask=t_in, other=0.0).to(tl.float32)
        acc += x_lag * (sw[None, :] + dw[:, None])

    # Round conv output to the activation dtype in registers to match unfused sconv -> norm parity.
    conv_out = (acc * inv_scale).to(out_ptr.dtype.element_ty).to(tl.float32)
    if HAS_SCALE:
        s = (
            tl.load(scale_ptr + h * head_dim + d).to(tl.float32)
            if EVEN_D
            else tl.load(scale_ptr + h * head_dim + d, mask=d_in, other=0.0).to(tl.float32)
        )
        u = conv_out * s[None, :]
    else:
        u = conv_out
    norm = tl.sqrt(tl.sum(u * u, axis=1))
    if SAVE_NORM:
        n_tokens = batch * seq_len
        tl.store(norm_ptr + h * n_tokens + bt, norm, mask=t_in, eviction_policy="evict_first")
    clip = tl.minimum(threshold / (norm + _L2_CLIP_EPS), 1.0)
    y = u * clip[:, None]
    out_base = (b * num_heads + h) * seq_len * head_dim
    tl.store(
        out_ptr + out_base + t[:, None] * head_dim + d[None, :],
        y.to(out_ptr.dtype.element_ty),
        mask=td_in,
    )


@triton.jit(do_not_specialize=["batch", "seq_len", "num_heads", "pos_batch_stride", "dyn_tok_stride"])
def _dynamic_conv_l2_clip_bwd_kernel(
    x_ptr,
    static_w_ptr,
    dyn_w_ptr,
    out_ptr,
    norm_ptr,
    scale_ptr,
    dy_ptr,
    mask_ptr,
    pos_ptr,
    dx_ptr,
    ddyn_w_ptr,
    batch,
    seq_len,
    num_heads,
    head_dim,
    pos_batch_stride,
    dyn_tok_stride,
    inv_scale,
    threshold,
    HAS_SCALE: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DDYN: tl.constexpr,
    EVEN_D: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused L2Clip-from-out backward + dynamic short conv backward for frozen ``static_weight`` and ``scale``."""
    h = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    b = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    t_in = t < seq_len
    d_in = d < head_dim
    td_in = t_in[:, None] if EVEN_D else (t_in[:, None] & d_in[None, :])

    hidden = num_heads * head_dim
    c = h * head_dim + d
    x_base = b * seq_len * hidden
    y_base = (b * num_heads + h) * seq_len * head_dim
    n_base = h * (batch * seq_len) + b * seq_len

    if HAS_SCALE:
        s = (
            tl.load(scale_ptr + h * head_dim + d).to(tl.float32)
            if EVEN_D
            else tl.load(scale_ptr + h * head_dim + d, mask=d_in, other=0.0).to(tl.float32)
        )
    else:
        s = tl.zeros((BLOCK_D,), dtype=tl.float32)

    dy0 = tl.load(dy_ptr + y_base + t[:, None] * head_dim + d[None, :], mask=td_in, other=0.0).to(tl.float32)
    y0 = tl.load(out_ptr + y_base + t[:, None] * head_dim + d[None, :], mask=td_in, other=0.0).to(tl.float32)
    norm0 = tl.load(norm_ptr + n_base + t, mask=t_in, other=0.0)
    g0 = _l2_clip_bwd_from_out(dy0, y0, norm0, s, threshold, HAS_SCALE) * inv_scale
    pos = tl.load(pos_ptr + b * pos_batch_stride + t, mask=t_in, other=0).to(tl.int64) if HAS_POS else t

    if COMPUTE_DDYN:
        bt = b * seq_len + t
        dyn_out_base = (bt * num_heads + h) * KERNEL_SIZE
        for lag in tl.static_range(KERNEL_SIZE):
            src_t = t - lag
            valid_t = t_in & (src_t >= 0) & (pos >= lag)
            src_t_safe = tl.maximum(src_t, 0)
            x_lag = tl.load(
                x_ptr + x_base + src_t_safe[:, None] * hidden + c[None, :],
                mask=valid_t[:, None] if EVEN_D else (valid_t[:, None] & d_in[None, :]),
                other=0.0,
            ).to(tl.float32)
            if HAS_MASK:
                m_lag = tl.load(mask_ptr + b * seq_len + src_t_safe, mask=valid_t, other=0).to(tl.float32)
                x_lag = tl.where(m_lag[:, None] != 0.0, x_lag, 0.0)
            val = tl.sum(g0 * x_lag, axis=1)
            tl.store(
                ddyn_w_ptr + dyn_out_base + lag,
                val.to(ddyn_w_ptr.dtype.element_ty),
                mask=t_in,
            )

    if COMPUTE_DX:
        conv_dx = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
        for lag in tl.static_range(KERNEL_SIZE):
            if lag == 0:
                if HAS_POS:
                    valid_dst = t_in & (pos >= 0)
                    g_dst = tl.where(valid_dst[:, None], g0, 0.0)
                else:
                    valid_dst = t_in
                    g_dst = g0
                dst_t_safe = tl.minimum(t, seq_len - 1)
            else:
                dst_t = t + lag
                dst_in = t_in & (dst_t < seq_len)
                dst_t_safe = tl.minimum(dst_t, seq_len - 1)
                if HAS_POS:
                    dst_pos = tl.load(pos_ptr + b * pos_batch_stride + dst_t_safe, mask=dst_in, other=0).to(tl.int64)
                    valid_dst = dst_in & (dst_pos >= lag)
                else:
                    valid_dst = dst_in
                dst_mask = valid_dst[:, None] if EVEN_D else (valid_dst[:, None] & d_in[None, :])
                dy_d = tl.load(
                    dy_ptr + y_base + dst_t_safe[:, None] * head_dim + d[None, :], mask=dst_mask, other=0.0
                ).to(tl.float32)
                y_d = tl.load(
                    out_ptr + y_base + dst_t_safe[:, None] * head_dim + d[None, :], mask=dst_mask, other=0.0
                ).to(tl.float32)
                norm_d = tl.load(norm_ptr + n_base + dst_t_safe, mask=valid_dst, other=0.0)
                g_dst = _l2_clip_bwd_from_out(dy_d, y_d, norm_d, s, threshold, HAS_SCALE) * inv_scale
                g_dst = tl.where(valid_dst[:, None], g_dst, 0.0)
            sw = (
                tl.load(static_w_ptr + lag * hidden + c).to(tl.float32)
                if EVEN_D
                else tl.load(static_w_ptr + lag * hidden + c, mask=d_in, other=0.0).to(tl.float32)
            )
            dst_bt = b * seq_len + dst_t_safe
            dw = tl.load(dyn_w_ptr + dst_bt * dyn_tok_stride + h * KERNEL_SIZE + lag, mask=valid_dst, other=0.0).to(
                tl.float32
            )
            conv_dx += g_dst * (sw[None, :] + dw[:, None])
        if HAS_MASK:
            m = tl.load(mask_ptr + b * seq_len + t, mask=t_in, other=0).to(tl.float32)
            conv_dx = tl.where(m[:, None] != 0.0, conv_dx, 0.0)
        tl.store(
            dx_ptr + x_base + t[:, None] * hidden + c[None, :],
            (g0 + conv_dx).to(dx_ptr.dtype.element_ty),
            mask=td_in,
        )


@triton.jit(do_not_specialize=["batch", "seq_len", "num_heads", "pos_batch_stride", "dyn_tok_stride"])
def _dynamic_conv_l2_clip_bwd_k4_kernel(
    x_ptr,
    static_w_ptr,
    dyn_w_ptr,
    out_ptr,
    norm_ptr,
    scale_ptr,
    dy_ptr,
    mask_ptr,
    pos_ptr,
    dx_ptr,
    ddyn_w_ptr,
    batch,
    seq_len,
    num_heads,
    head_dim,
    pos_batch_stride,
    dyn_tok_stride,
    inv_scale,
    threshold,
    HAS_SCALE: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DDYN: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Reverse 1D shift-register ``K == 4`` L2Clip-from-out + dynamic conv backward: computes L2Clip backward once per
    token (instead of 4x) and streams each ``dy/y/norm/x`` row once."""
    h = tl.program_id(0).to(tl.int64)
    t0 = tl.program_id(1).to(tl.int64) * BLOCK_T
    b = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    d_in = d < head_dim
    t_end = tl.minimum(t0 + BLOCK_T, seq_len)

    hidden = num_heads * head_dim
    c = h * head_dim + d
    x_base = b * seq_len * hidden
    y_base = (b * num_heads + h) * seq_len * head_dim
    n_base = h * (batch * seq_len) + b * seq_len

    inv_threshold = 1.0 / threshold
    if HAS_SCALE:
        s = (
            tl.load(scale_ptr + h * head_dim + d).to(tl.float32)
            if EVEN_D
            else tl.load(scale_ptr + h * head_dim + d, mask=d_in, other=0.0).to(tl.float32)
        )
        s_inv = s * inv_scale
    else:
        s_inv = inv_scale

    sw0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    sw0_p1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    sw1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    sw2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    sw3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    g_p1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    g_p2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    g_p3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    p_p1 = tl.full([], 0, tl.int64)
    p_p2 = tl.full([], 0, tl.int64)
    p_p3 = tl.full([], 0, tl.int64)
    dw_p1_1 = tl.full([], 0.0, tl.float32)
    dw_p1_2 = tl.full([], 0.0, tl.float32)
    dw_p1_3 = tl.full([], 0.0, tl.float32)
    dw_p2_2 = tl.full([], 0.0, tl.float32)
    dw_p2_3 = tl.full([], 0.0, tl.float32)
    dw_p3_3 = tl.full([], 0.0, tl.float32)

    if COMPUTE_DX:
        if EVEN_D:
            sw0 = tl.load(static_w_ptr + c).to(tl.float32)
            sw1 = tl.load(static_w_ptr + hidden + c).to(tl.float32)
            sw2 = tl.load(static_w_ptr + 2 * hidden + c).to(tl.float32)
            sw3 = tl.load(static_w_ptr + 3 * hidden + c).to(tl.float32)
        else:
            sw0 = tl.load(static_w_ptr + c, mask=d_in, other=0.0).to(tl.float32)
            sw1 = tl.load(static_w_ptr + hidden + c, mask=d_in, other=0.0).to(tl.float32)
            sw2 = tl.load(static_w_ptr + 2 * hidden + c, mask=d_in, other=0.0).to(tl.float32)
            sw3 = tl.load(static_w_ptr + 3 * hidden + c, mask=d_in, other=0.0).to(tl.float32)
        sw0_p1 = sw0 + 1.0
        if t_end < seq_len:
            dy_h = (
                tl.load(dy_ptr + y_base + t_end * head_dim + d).to(tl.float32)
                if EVEN_D
                else tl.load(dy_ptr + y_base + t_end * head_dim + d, mask=d_in, other=0.0).to(tl.float32)
            )
            y_h = (
                tl.load(out_ptr + y_base + t_end * head_dim + d).to(tl.float32)
                if EVEN_D
                else tl.load(out_ptr + y_base + t_end * head_dim + d, mask=d_in, other=0.0).to(tl.float32)
            )
            n_h = tl.load(norm_ptr + n_base + t_end)
            g_p1 = _l2_clip_bwd_from_out_1d(dy_h, y_h, n_h, s_inv, threshold, inv_threshold, HAS_SCALE)
            if HAS_POS:
                p_p1 = tl.load(pos_ptr + b * pos_batch_stride + t_end).to(tl.int64)
            db1 = (b * seq_len + t_end) * dyn_tok_stride + h * 4
            dw_p1_1 = tl.load(dyn_w_ptr + db1 + 1).to(tl.float32)
            dw_p1_2 = tl.load(dyn_w_ptr + db1 + 2).to(tl.float32)
            dw_p1_3 = tl.load(dyn_w_ptr + db1 + 3).to(tl.float32)
        if t_end + 1 < seq_len:
            h2 = t_end + 1
            dy_h = (
                tl.load(dy_ptr + y_base + h2 * head_dim + d).to(tl.float32)
                if EVEN_D
                else tl.load(dy_ptr + y_base + h2 * head_dim + d, mask=d_in, other=0.0).to(tl.float32)
            )
            y_h = (
                tl.load(out_ptr + y_base + h2 * head_dim + d).to(tl.float32)
                if EVEN_D
                else tl.load(out_ptr + y_base + h2 * head_dim + d, mask=d_in, other=0.0).to(tl.float32)
            )
            n_h = tl.load(norm_ptr + n_base + h2)
            g_p2 = _l2_clip_bwd_from_out_1d(dy_h, y_h, n_h, s_inv, threshold, inv_threshold, HAS_SCALE)
            if HAS_POS:
                p_p2 = tl.load(pos_ptr + b * pos_batch_stride + h2).to(tl.int64)
            db2 = (b * seq_len + h2) * dyn_tok_stride + h * 4
            dw_p2_2 = tl.load(dyn_w_ptr + db2 + 2).to(tl.float32)
            dw_p2_3 = tl.load(dyn_w_ptr + db2 + 3).to(tl.float32)
        if t_end + 2 < seq_len:
            h3 = t_end + 2
            dy_h = (
                tl.load(dy_ptr + y_base + h3 * head_dim + d).to(tl.float32)
                if EVEN_D
                else tl.load(dy_ptr + y_base + h3 * head_dim + d, mask=d_in, other=0.0).to(tl.float32)
            )
            y_h = (
                tl.load(out_ptr + y_base + h3 * head_dim + d).to(tl.float32)
                if EVEN_D
                else tl.load(out_ptr + y_base + h3 * head_dim + d, mask=d_in, other=0.0).to(tl.float32)
            )
            n_h = tl.load(norm_ptr + n_base + h3)
            g_p3 = _l2_clip_bwd_from_out_1d(dy_h, y_h, n_h, s_inv, threshold, inv_threshold, HAS_SCALE)
            if HAS_POS:
                p_p3 = tl.load(pos_ptr + b * pos_batch_stride + h3).to(tl.int64)
            db3 = (b * seq_len + h3) * dyn_tok_stride + h * 4
            dw_p3_3 = tl.load(dyn_w_ptr + db3 + 3).to(tl.float32)

    xm0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    xm1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    xm2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if COMPUTE_DDYN:
        if t_end >= 1:
            r0 = t_end - 1
            xm0 = (
                tl.load(x_ptr + x_base + r0 * hidden + c).to(tl.float32)
                if EVEN_D
                else tl.load(x_ptr + x_base + r0 * hidden + c, mask=d_in, other=0.0).to(tl.float32)
            )
            if HAS_MASK:
                xm0 = tl.where(tl.load(mask_ptr + b * seq_len + r0).to(tl.float32) != 0.0, xm0, 0.0)
        if t_end >= 2:
            r1 = t_end - 2
            xm1 = (
                tl.load(x_ptr + x_base + r1 * hidden + c).to(tl.float32)
                if EVEN_D
                else tl.load(x_ptr + x_base + r1 * hidden + c, mask=d_in, other=0.0).to(tl.float32)
            )
            if HAS_MASK:
                xm1 = tl.where(tl.load(mask_ptr + b * seq_len + r1).to(tl.float32) != 0.0, xm1, 0.0)
        if t_end >= 3:
            r2 = t_end - 3
            xm2 = (
                tl.load(x_ptr + x_base + r2 * hidden + c).to(tl.float32)
                if EVEN_D
                else tl.load(x_ptr + x_base + r2 * hidden + c, mask=d_in, other=0.0).to(tl.float32)
            )
            if HAS_MASK:
                xm2 = tl.where(tl.load(mask_ptr + b * seq_len + r2).to(tl.float32) != 0.0, xm2, 0.0)

    if not HAS_MASK and EVEN_D:
        t_bounds_ok = (t0 + BLOCK_T + 3 <= seq_len) if COMPUTE_DX else (t0 + BLOCK_T <= seq_len)
        if COMPUTE_DDYN:
            t_bounds_ok = t_bounds_ok & (t0 >= 3)
        if HAS_POS:
            t_offs = t0 + tl.arange(0, BLOCK_T)
            pos_tile = tl.load(pos_ptr + b * pos_batch_stride + t_offs, mask=t_offs < seq_len, other=3).to(tl.int64)
            min_pos = tl.min(pos_tile, axis=0)
            if COMPUTE_DX:
                min_pos = tl.minimum(min_pos, tl.minimum(p_p1, tl.minimum(p_p2, p_p3)))
            is_interior = t_bounds_ok & (min_pos >= 3)
        else:
            is_interior = t_bounds_ok
        if is_interior:
            lag_offs = tl.arange(0, 4)
            for rev in range(0, BLOCK_T):
                t_cur = t_end - 1 - rev
                y_off = y_base + t_cur * head_dim + d
                dy_c = tl.load(dy_ptr + y_off, eviction_policy="evict_first").to(tl.float32)
                y_c = tl.load(out_ptr + y_off, eviction_policy="evict_first").to(tl.float32)
                n_c = tl.load(norm_ptr + n_base + t_cur, eviction_policy="evict_first")
                if COMPUTE_DDYN:
                    r3 = t_cur - 3
                    xm3 = tl.load(x_ptr + x_base + r3 * hidden + c).to(tl.float32)
                if COMPUTE_DX:
                    db_cur = (b * seq_len + t_cur) * dyn_tok_stride + h * 4
                    dw_c0 = tl.load(dyn_w_ptr + db_cur + 0).to(tl.float32)
                    dw_c1 = tl.load(dyn_w_ptr + db_cur + 1).to(tl.float32)
                    dw_c2 = tl.load(dyn_w_ptr + db_cur + 2).to(tl.float32)
                    dw_c3 = tl.load(dyn_w_ptr + db_cur + 3).to(tl.float32)
                g_cur = _l2_clip_bwd_from_out_1d(dy_c, y_c, n_c, s_inv, threshold, inv_threshold, HAS_SCALE)

                if COMPUTE_DDYN:
                    bt = b * seq_len + t_cur
                    dyn_out_base = (bt * num_heads + h) * 4
                    dd_mat = tl.join(tl.join(g_cur * xm0, g_cur * xm2), tl.join(g_cur * xm1, g_cur * xm3))
                    dd_vec = tl.reshape(tl.sum(dd_mat, axis=0), (4,))
                    tl.store(
                        ddyn_w_ptr + dyn_out_base + lag_offs,
                        dd_vec.to(ddyn_w_ptr.dtype.element_ty),
                    )
                    xm0 = xm1
                    xm1 = xm2
                    xm2 = xm3

                if COMPUTE_DX:
                    dx_val = (
                        g_cur * (sw0_p1 + dw_c0)
                        + g_p1 * (sw1 + dw_p1_1)
                        + g_p2 * (sw2 + dw_p2_2)
                        + g_p3 * (sw3 + dw_p3_3)
                    ).to(dx_ptr.dtype.element_ty)
                    tl.store(dx_ptr + x_base + t_cur * hidden + c, dx_val)
                    g_p3 = g_p2
                    dw_p3_3 = dw_p2_3
                    g_p2 = g_p1
                    dw_p2_2 = dw_p1_2
                    dw_p2_3 = dw_p1_3
                    g_p1 = g_cur
                    dw_p1_1 = dw_c1
                    dw_p1_2 = dw_c2
                    dw_p1_3 = dw_c3
            return

    t_cur = t_end - 1
    while t_cur >= t0:
        y_off = y_base + t_cur * head_dim + d
        dy_c = (
            tl.load(dy_ptr + y_off, eviction_policy="evict_first").to(tl.float32)
            if EVEN_D
            else tl.load(dy_ptr + y_off, mask=d_in, other=0.0, eviction_policy="evict_first").to(tl.float32)
        )
        y_c = (
            tl.load(out_ptr + y_off, eviction_policy="evict_first").to(tl.float32)
            if EVEN_D
            else tl.load(out_ptr + y_off, mask=d_in, other=0.0, eviction_policy="evict_first").to(tl.float32)
        )
        n_c = tl.load(norm_ptr + n_base + t_cur, eviction_policy="evict_first")
        g_cur = _l2_clip_bwd_from_out_1d(dy_c, y_c, n_c, s_inv, threshold, inv_threshold, HAS_SCALE)
        if not EVEN_D:
            g_cur = tl.where(d_in, g_cur, 0.0)
        p_cur = tl.load(pos_ptr + b * pos_batch_stride + t_cur).to(tl.int64) if HAS_POS else t_cur

        if COMPUTE_DDYN:
            xm3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
            if t_cur >= 3:
                r3 = t_cur - 3
                xm3 = (
                    tl.load(x_ptr + x_base + r3 * hidden + c).to(tl.float32)
                    if EVEN_D
                    else tl.load(x_ptr + x_base + r3 * hidden + c, mask=d_in, other=0.0).to(tl.float32)
                )
                if HAS_MASK:
                    xm3 = tl.where(tl.load(mask_ptr + b * seq_len + r3).to(tl.float32) != 0.0, xm3, 0.0)
            bt = b * seq_len + t_cur
            dyn_out_base = (bt * num_heads + h) * 4
            if HAS_POS:
                dd0 = tl.where(p_cur >= 0, tl.sum(g_cur * xm0, axis=0), 0.0)
                dd1 = tl.where((t_cur >= 1) & (p_cur >= 1), tl.sum(g_cur * xm1, axis=0), 0.0)
                dd2 = tl.where((t_cur >= 2) & (p_cur >= 2), tl.sum(g_cur * xm2, axis=0), 0.0)
                dd3 = tl.where((t_cur >= 3) & (p_cur >= 3), tl.sum(g_cur * xm3, axis=0), 0.0)
            else:
                dd0 = tl.sum(g_cur * xm0, axis=0)
                dd1 = tl.where(t_cur >= 1, tl.sum(g_cur * xm1, axis=0), 0.0)
                dd2 = tl.where(t_cur >= 2, tl.sum(g_cur * xm2, axis=0), 0.0)
                dd3 = tl.where(t_cur >= 3, tl.sum(g_cur * xm3, axis=0), 0.0)
            tl.store(ddyn_w_ptr + dyn_out_base + 0, dd0.to(ddyn_w_ptr.dtype.element_ty))
            tl.store(ddyn_w_ptr + dyn_out_base + 1, dd1.to(ddyn_w_ptr.dtype.element_ty))
            tl.store(ddyn_w_ptr + dyn_out_base + 2, dd2.to(ddyn_w_ptr.dtype.element_ty))
            tl.store(ddyn_w_ptr + dyn_out_base + 3, dd3.to(ddyn_w_ptr.dtype.element_ty))
            xm0 = xm1
            xm1 = xm2
            xm2 = xm3

        if COMPUTE_DX:
            db_cur = (b * seq_len + t_cur) * dyn_tok_stride + h * 4
            dw_c0 = tl.load(dyn_w_ptr + db_cur + 0).to(tl.float32)
            dw_c1 = tl.load(dyn_w_ptr + db_cur + 1).to(tl.float32)
            dw_c2 = tl.load(dyn_w_ptr + db_cur + 2).to(tl.float32)
            dw_c3 = tl.load(dyn_w_ptr + db_cur + 3).to(tl.float32)
            conv_dx = tl.zeros((BLOCK_D,), dtype=tl.float32)
            if HAS_POS:
                if p_cur >= 0:
                    conv_dx += g_cur * (sw0 + dw_c0)
                if (t_cur + 1 < seq_len) & (p_p1 >= 1):
                    conv_dx += g_p1 * (sw1 + dw_p1_1)
                if (t_cur + 2 < seq_len) & (p_p2 >= 2):
                    conv_dx += g_p2 * (sw2 + dw_p2_2)
                if (t_cur + 3 < seq_len) & (p_p3 >= 3):
                    conv_dx += g_p3 * (sw3 + dw_p3_3)
            else:
                conv_dx += g_cur * (sw0 + dw_c0)
                if t_cur + 1 < seq_len:
                    conv_dx += g_p1 * (sw1 + dw_p1_1)
                if t_cur + 2 < seq_len:
                    conv_dx += g_p2 * (sw2 + dw_p2_2)
                if t_cur + 3 < seq_len:
                    conv_dx += g_p3 * (sw3 + dw_p3_3)
            if HAS_MASK:
                conv_dx = tl.where(tl.load(mask_ptr + b * seq_len + t_cur).to(tl.float32) != 0.0, conv_dx, 0.0)
            dx_val = (g_cur + conv_dx).to(dx_ptr.dtype.element_ty)
            if EVEN_D:
                tl.store(dx_ptr + x_base + t_cur * hidden + c, dx_val)
            else:
                tl.store(dx_ptr + x_base + t_cur * hidden + c, dx_val, mask=d_in)
            g_p3 = g_p2
            p_p3 = p_p2
            dw_p3_3 = dw_p2_3
            g_p2 = g_p1
            p_p2 = p_p1
            dw_p2_2 = dw_p1_2
            dw_p2_3 = dw_p1_3
            g_p1 = g_cur
            p_p1 = p_cur
            dw_p1_1 = dw_c1
            dw_p1_2 = dw_c2
            dw_p1_3 = dw_c3

        t_cur -= 1


@triton.jit(do_not_specialize=["batch", "seq_len", "pos_batch_stride", "num_t_blocks"])
def _dynamic_static_wgrad_partial_kernel(
    x_ptr,
    dy_ptr,
    mask_ptr,
    pos_ptr,
    dsw_part_ptr,
    batch,
    seq_len,
    hidden,
    pos_batch_stride,
    num_t_blocks,
    inv_scale,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Partial sum for ``static_weight [K, H]`` gradient (only launched when ``static_weight.requires_grad``)."""
    b = tl.program_id(0).to(tl.int64)
    tb = tl.program_id(1).to(tl.int64)
    c = tl.program_id(2).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_in = c < hidden
    t = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    t_in = t < seq_len
    tc_in = t_in[:, None] & c_in[None, :]

    x_base = b * seq_len * hidden
    g = tl.load(dy_ptr + x_base + t[:, None] * hidden + c[None, :], mask=tc_in, other=0.0).to(tl.float32) * inv_scale
    pos = tl.load(pos_ptr + b * pos_batch_stride + t, mask=t_in, other=0).to(tl.int64) if HAS_POS else t

    part_row = b * num_t_blocks + tb
    for lag in tl.static_range(KERNEL_SIZE):
        src_t = t - lag
        valid_t = t_in & (src_t >= 0) & (pos >= lag)
        src_t_safe = tl.maximum(src_t, 0)
        x_lag = tl.load(
            x_ptr + x_base + src_t_safe[:, None] * hidden + c[None, :],
            mask=valid_t[:, None] & c_in[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_MASK:
            m_lag = tl.load(mask_ptr + b * seq_len + src_t_safe, mask=valid_t, other=0).to(tl.float32)
            x_lag = tl.where(m_lag[:, None] != 0.0, x_lag, 0.0)
        tl.store(dsw_part_ptr + (part_row * KERNEL_SIZE + lag) * hidden + c, tl.sum(g * x_lag, axis=0), mask=c_in)


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        static_weight: torch.Tensor,
        dynamic_weights: torch.Tensor,
        conv_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        num_heads: int,
    ) -> torch.Tensor:
        batch, seq_len, hidden = hidden_states.shape
        head_dim = hidden // num_heads
        kernel_size = static_weight.shape[0]
        inv_scale = 1.0 / math.sqrt(2 * kernel_size + 1)

        x_c = hidden_states.contiguous()
        sw_c = static_weight.contiguous()
        dw_c, dyn_tok_stride = _resolve_dyn_weights_view(dynamic_weights, batch, seq_len, num_heads, kernel_size)
        m_c = (
            None
            if conv_mask is None
            else (
                conv_mask
                if conv_mask.dtype == torch.bool and conv_mask.is_contiguous()
                else conv_mask.bool().contiguous()
            ).reshape(batch, seq_len)
        )
        p_c = None if position_ids is None else position_ids.contiguous()
        pos_batch_stride = 0 if (p_c is None or p_c.shape[0] == 1) else seq_len

        out = torch.empty_like(x_c)
        block_d = triton.next_power_of_2(head_dim)
        if batch > 0 and seq_len > 0 and num_heads > 0 and head_dim > 0:
            grid = (num_heads, triton.cdiv(seq_len, _DYNAMIC_BLOCK_T), batch)
            _dynamic_conv_fwd_kernel[grid](
                x_c,
                sw_c,
                dw_c,
                m_c if m_c is not None else x_c,
                p_c if p_c is not None else x_c,
                out,
                batch,
                seq_len,
                num_heads,
                head_dim,
                pos_batch_stride,
                dyn_tok_stride,
                inv_scale,
                HAS_MASK=m_c is not None,
                HAS_POS=p_c is not None,
                EVEN_D=head_dim == block_d,
                KERNEL_SIZE=kernel_size,
                BLOCK_T=_DYNAMIC_BLOCK_T,
                BLOCK_D=block_d,
            )

        # Key on the original inputs: `.contiguous().reshape(...)` under no_grad clears requires_grad on dw_c/x_c/sw_c.
        ctx.save_for_backward(
            x_c if (static_weight.requires_grad or dynamic_weights.requires_grad) else None,
            sw_c if hidden_states.requires_grad else None,
            dw_c if hidden_states.requires_grad else None,
            m_c,
            p_c,
        )
        ctx.meta = (
            batch,
            seq_len,
            hidden,
            num_heads,
            head_dim,
            kernel_size,
            pos_batch_stride,
            dyn_tok_stride,
            inv_scale,
            dynamic_weights.shape,
            dynamic_weights.dtype,
            sw_c.dtype,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, sw_c, dw_c, m_c, p_c = ctx.saved_tensors
        (
            batch,
            seq_len,
            hidden,
            num_heads,
            head_dim,
            kernel_size,
            pos_batch_stride,
            dyn_tok_stride,
            inv_scale,
            dyn_shape,
            dyn_dtype,
            sw_dtype,
        ) = ctx.meta
        dy_c = grad_out.contiguous()

        need_dx = ctx.needs_input_grad[0]
        need_dsw = ctx.needs_input_grad[1]
        need_ddyn = ctx.needs_input_grad[2]

        grad_x = torch.empty_like(dy_c) if need_dx else None
        grad_dyn = (
            torch.empty((batch, seq_len, num_heads, kernel_size), device=dy_c.device, dtype=dyn_dtype)
            if need_ddyn
            else None
        )

        if (need_dx or need_ddyn) and batch > 0 and seq_len > 0 and num_heads > 0 and head_dim > 0:
            block_d = triton.next_power_of_2(head_dim)
            grid = (num_heads, triton.cdiv(seq_len, _DYNAMIC_BLOCK_T), batch)
            _dynamic_conv_bwd_kernel[grid](
                x_c if x_c is not None else dy_c,
                sw_c if sw_c is not None else dy_c,
                dw_c if dw_c is not None else dy_c,
                dy_c,
                m_c if m_c is not None else dy_c,
                p_c if p_c is not None else dy_c,
                grad_x if grad_x is not None else dy_c,
                grad_dyn if grad_dyn is not None else dy_c,
                batch,
                seq_len,
                num_heads,
                head_dim,
                pos_batch_stride,
                dyn_tok_stride,
                inv_scale,
                HAS_MASK=m_c is not None,
                HAS_POS=p_c is not None,
                COMPUTE_DX=need_dx,
                COMPUTE_DDYN=need_ddyn,
                EVEN_D=head_dim == block_d,
                KERNEL_SIZE=kernel_size,
                BLOCK_T=_DYNAMIC_BLOCK_T,
                BLOCK_D=block_d,
            )

        grad_sw = None
        if need_dsw:
            if batch == 0 or seq_len == 0 or hidden == 0:
                grad_sw = torch.zeros((kernel_size, hidden), device=dy_c.device, dtype=sw_dtype)
            else:
                num_t_blocks = triton.cdiv(seq_len, _WGRAD_BLOCK_T)
                dsw_part = torch.empty(
                    (batch * num_t_blocks, kernel_size, hidden), device=dy_c.device, dtype=torch.float32
                )
                m_arg = m_c if m_c is not None else dy_c
                p_arg = p_c if p_c is not None else dy_c
                gz = triton.cdiv(hidden, _WGRAD_BLOCK_C)
                dev_idx = (dy_c.device.index or 0) if dy_c.is_cuda else -1
                align_or = (
                    (x_c.data_ptr() | dy_c.data_ptr() | m_arg.data_ptr() | p_arg.data_ptr() | dsw_part.data_ptr()) & 15
                ) | ((batch | seq_len | hidden | pos_batch_stride | num_t_blocks) >> 31)
                key = (
                    _dynamic_static_wgrad_partial_kernel,
                    dev_idx,
                    x_c.dtype,
                    dy_c.dtype,
                    m_arg.dtype,
                    p_arg.dtype,
                    hidden,
                    m_c is not None,
                    p_c is not None,
                    kernel_size,
                    _WGRAD_BLOCK_T,
                    _WGRAD_BLOCK_C,
                )
                args = (
                    x_c,
                    dy_c,
                    m_arg,
                    p_arg,
                    dsw_part,
                    batch,
                    seq_len,
                    hidden,
                    pos_batch_stride,
                    num_t_blocks,
                    inv_scale,
                )
                if not try_direct_launch(
                    _dynamic_static_wgrad_partial_kernel, batch, num_t_blocks, gz, key, dev_idx, align_or, args
                ):
                    launch_triton_kernel(
                        _dynamic_static_wgrad_partial_kernel,
                        (batch, num_t_blocks, gz),
                        key,
                        dev_idx,
                        align_or,
                        args,
                        {
                            "HAS_MASK": m_c is not None,
                            "HAS_POS": p_c is not None,
                            "KERNEL_SIZE": kernel_size,
                            "BLOCK_T": _WGRAD_BLOCK_T,
                            "BLOCK_C": _WGRAD_BLOCK_C,
                        },
                    )
                grad_sw = dsw_part.sum(dim=0).to(sw_dtype)

        return grad_x, grad_sw, None if grad_dyn is None else grad_dyn.reshape(dyn_shape), None, None, None


def _launch_dynamic_short_conv_l2_clip_fwd(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
    conv_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    num_heads: int,
    *,
    save_norm: bool,
):
    if threshold <= 0.0:
        raise ValueError(f"fused_dynamic_short_conv_l2_clip requires threshold > 0, got {threshold}")
    batch, seq_len, hidden = hidden_states.shape
    head_dim = hidden // num_heads
    kernel_size = static_weight.shape[0]
    inv_scale = 1.0 / math.sqrt(2 * kernel_size + 1)

    x_c = hidden_states.contiguous()
    sw_c = static_weight.contiguous()
    dw_c, dyn_tok_stride = _resolve_dyn_weights_view(dynamic_weights, batch, seq_len, num_heads, kernel_size)
    s_c = None if scale is None else scale.contiguous()
    m_c = (
        None
        if conv_mask is None
        else (
            conv_mask if conv_mask.dtype == torch.bool and conv_mask.is_contiguous() else conv_mask.bool().contiguous()
        ).reshape(batch, seq_len)
    )
    p_c = None if position_ids is None else position_ids.contiguous()
    pos_batch_stride = 0 if (p_c is None or p_c.shape[0] == 1) else seq_len

    out = torch.empty((batch, num_heads, seq_len, head_dim), device=x_c.device, dtype=x_c.dtype)
    norm_buf = torch.empty((num_heads, batch * seq_len), device=x_c.device, dtype=torch.float32) if save_norm else out
    block_d = triton.next_power_of_2(head_dim)
    if batch > 0 and seq_len > 0 and num_heads > 0 and head_dim > 0:
        # 2D forward beats 1D sequential loop on H200 (parallel row norms with zero loop barriers); K=4 backward
        # switches to the 1D warp-shuffle shift-register kernel (computes L2Clip backward once per token).
        gy = triton.cdiv(seq_len, _DYNAMIC_BLOCK_T)
        s_arg = s_c if s_c is not None else x_c
        m_arg = m_c if m_c is not None else x_c
        p_arg = p_c if p_c is not None else x_c
        dev_idx = x_c.device.index if x_c.device.type == "cuda" else -1
        align_or = (
            (
                (
                    x_c.data_ptr()
                    | sw_c.data_ptr()
                    | dw_c.data_ptr()
                    | s_arg.data_ptr()
                    | m_arg.data_ptr()
                    | p_arg.data_ptr()
                    | out.data_ptr()
                    | norm_buf.data_ptr()
                )
                & 15
            )
            | int(head_dim == 1)
            | ((batch | seq_len | num_heads | head_dim | pos_batch_stride | dyn_tok_stride) >> 31)
        )
        key = (
            _dynamic_conv_l2_clip_fwd_kernel,
            dev_idx,
            x_c.dtype,
            sw_c.dtype,
            dw_c.dtype,
            s_arg.dtype,
            m_arg.dtype,
            p_arg.dtype,
            out.dtype,
            norm_buf.dtype,
            (head_dim & 15) == 0,
            s_c is not None,
            m_c is not None,
            p_c is not None,
            save_norm,
            head_dim == block_d,
            kernel_size,
            _DYNAMIC_BLOCK_T,
            block_d,
        )
        args = (
            x_c,
            sw_c,
            dw_c,
            s_arg,
            m_arg,
            p_arg,
            out,
            norm_buf,
            batch,
            seq_len,
            num_heads,
            head_dim,
            pos_batch_stride,
            dyn_tok_stride,
            inv_scale,
            float(threshold),
        )
        if not try_direct_launch(_dynamic_conv_l2_clip_fwd_kernel, num_heads, gy, batch, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _dynamic_conv_l2_clip_fwd_kernel,
                (num_heads, gy, batch),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "HAS_SCALE": s_c is not None,
                    "HAS_MASK": m_c is not None,
                    "HAS_POS": p_c is not None,
                    "SAVE_NORM": save_norm,
                    "EVEN_D": head_dim == block_d,
                    "KERNEL_SIZE": kernel_size,
                    "BLOCK_T": _DYNAMIC_BLOCK_T,
                    "BLOCK_D": block_d,
                },
            )
    return (
        out,
        x_c,
        sw_c,
        dw_c,
        norm_buf,
        s_c,
        m_c,
        p_c,
        batch,
        seq_len,
        hidden,
        head_dim,
        kernel_size,
        pos_batch_stride,
        dyn_tok_stride,
        inv_scale,
    )


class _FusedDynamicShortConvL2Clip(torch.autograd.Function):
    """Fused dynamic short conv + optional per-head scale + L2Clip + ``[B, H, L, D]`` transpose for frozen
    ``static_weight`` and ``scale``."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        static_weight: torch.Tensor,
        dynamic_weights: torch.Tensor,
        scale: torch.Tensor | None,
        threshold: float,
        conv_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        num_heads: int,
    ) -> torch.Tensor:
        if ctx.needs_input_grad[1] or (scale is not None and ctx.needs_input_grad[3]):
            raise ValueError("fused_dynamic_short_conv_l2_clip requires frozen static_weight and scale")
        need_dx = ctx.needs_input_grad[0]
        need_ddyn = ctx.needs_input_grad[2]
        save_norm = need_dx or need_ddyn
        (
            out,
            x_c,
            sw_c,
            dw_c,
            norm_buf,
            s_c,
            m_c,
            p_c,
            batch,
            seq_len,
            hidden,
            head_dim,
            kernel_size,
            pos_batch_stride,
            dyn_tok_stride,
            inv_scale,
        ) = _launch_dynamic_short_conv_l2_clip_fwd(
            hidden_states,
            static_weight,
            dynamic_weights,
            scale,
            threshold,
            conv_mask,
            position_ids,
            num_heads,
            save_norm=save_norm,
        )
        ctx.save_for_backward(
            x_c if need_ddyn else None,
            sw_c if need_dx else None,
            dw_c if need_dx else None,
            out if save_norm else None,
            norm_buf if save_norm else None,
            s_c if save_norm else None,
            m_c,
            p_c,
        )
        ctx.meta = (
            batch,
            seq_len,
            hidden,
            num_heads,
            head_dim,
            kernel_size,
            pos_batch_stride,
            dyn_tok_stride,
            inv_scale,
            float(threshold),
            dynamic_weights.shape,
            dynamic_weights.dtype,
            x_c.dtype,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, sw_c, dw_c, out_y, norm_buf, s_c, m_c, p_c = ctx.saved_tensors
        (
            batch,
            seq_len,
            hidden,
            num_heads,
            head_dim,
            kernel_size,
            pos_batch_stride,
            dyn_tok_stride,
            inv_scale,
            threshold,
            dyn_shape,
            dyn_dtype,
            x_dtype,
        ) = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_ddyn = ctx.needs_input_grad[2]
        if not (need_dx or need_ddyn):
            return None, None, None, None, None, None, None, None

        dy_c = grad_out.contiguous()
        grad_x = torch.empty((batch, seq_len, hidden), device=dy_c.device, dtype=x_dtype) if need_dx else None
        grad_dyn = (
            torch.empty((batch, seq_len, num_heads, kernel_size), device=dy_c.device, dtype=dyn_dtype)
            if need_ddyn
            else None
        )
        if batch > 0 and seq_len > 0 and num_heads > 0 and head_dim > 0:
            block_d = triton.next_power_of_2(head_dim)
            if kernel_size == 4:
                gy = triton.cdiv(seq_len, _DYNAMIC_K4_BLOCK_T)
                x_arg = x_c if x_c is not None else dy_c
                sw_arg = sw_c if sw_c is not None else dy_c
                dw_arg = dw_c if dw_c is not None else dy_c
                s_arg = s_c if s_c is not None else dy_c
                m_arg = m_c if m_c is not None else dy_c
                p_arg = p_c if p_c is not None else dy_c
                dx_arg = grad_x if grad_x is not None else dy_c
                ddyn_arg = grad_dyn if grad_dyn is not None else dy_c
                dev_idx = dy_c.device.index if dy_c.device.type == "cuda" else -1
                align_or = (
                    (
                        (
                            x_arg.data_ptr()
                            | sw_arg.data_ptr()
                            | dw_arg.data_ptr()
                            | out_y.data_ptr()
                            | norm_buf.data_ptr()
                            | s_arg.data_ptr()
                            | dy_c.data_ptr()
                            | m_arg.data_ptr()
                            | p_arg.data_ptr()
                            | dx_arg.data_ptr()
                            | ddyn_arg.data_ptr()
                        )
                        & 15
                    )
                    | int(head_dim == 1)
                    | ((batch | seq_len | num_heads | head_dim | pos_batch_stride | dyn_tok_stride) >> 31)
                )
                key = (
                    _dynamic_conv_l2_clip_bwd_k4_kernel,
                    dev_idx,
                    x_arg.dtype,
                    sw_arg.dtype,
                    dw_arg.dtype,
                    out_y.dtype,
                    norm_buf.dtype,
                    s_arg.dtype,
                    dy_c.dtype,
                    m_arg.dtype,
                    p_arg.dtype,
                    dx_arg.dtype,
                    ddyn_arg.dtype,
                    (head_dim & 15) == 0,
                    s_c is not None,
                    m_c is not None,
                    p_c is not None,
                    need_dx,
                    need_ddyn,
                    head_dim == block_d,
                    _DYNAMIC_K4_BLOCK_T,
                    block_d,
                    _DYNAMIC_K4_NUM_WARPS,
                )
                args = (
                    x_arg,
                    sw_arg,
                    dw_arg,
                    out_y,
                    norm_buf,
                    s_arg,
                    dy_c,
                    m_arg,
                    p_arg,
                    dx_arg,
                    ddyn_arg,
                    batch,
                    seq_len,
                    num_heads,
                    head_dim,
                    pos_batch_stride,
                    dyn_tok_stride,
                    inv_scale,
                    threshold,
                )
                if not try_direct_launch(
                    _dynamic_conv_l2_clip_bwd_k4_kernel, num_heads, gy, batch, key, dev_idx, align_or, args
                ):
                    launch_triton_kernel(
                        _dynamic_conv_l2_clip_bwd_k4_kernel,
                        (num_heads, gy, batch),
                        key,
                        dev_idx,
                        align_or,
                        args,
                        {
                            "HAS_SCALE": s_c is not None,
                            "HAS_MASK": m_c is not None,
                            "HAS_POS": p_c is not None,
                            "COMPUTE_DX": need_dx,
                            "COMPUTE_DDYN": need_ddyn,
                            "EVEN_D": head_dim == block_d,
                            "BLOCK_T": _DYNAMIC_K4_BLOCK_T,
                            "BLOCK_D": block_d,
                            "num_warps": _DYNAMIC_K4_NUM_WARPS,
                        },
                    )
            else:
                grid = (num_heads, triton.cdiv(seq_len, _DYNAMIC_BLOCK_T), batch)
                _dynamic_conv_l2_clip_bwd_kernel[grid](
                    x_c if x_c is not None else dy_c,
                    sw_c if sw_c is not None else dy_c,
                    dw_c if dw_c is not None else dy_c,
                    out_y,
                    norm_buf,
                    s_c if s_c is not None else dy_c,
                    dy_c,
                    m_c if m_c is not None else dy_c,
                    p_c if p_c is not None else dy_c,
                    grad_x if grad_x is not None else dy_c,
                    grad_dyn if grad_dyn is not None else dy_c,
                    batch,
                    seq_len,
                    num_heads,
                    head_dim,
                    pos_batch_stride,
                    dyn_tok_stride,
                    inv_scale,
                    threshold,
                    HAS_SCALE=s_c is not None,
                    HAS_MASK=m_c is not None,
                    HAS_POS=p_c is not None,
                    COMPUTE_DX=need_dx,
                    COMPUTE_DDYN=need_ddyn,
                    EVEN_D=head_dim == block_d,
                    KERNEL_SIZE=kernel_size,
                    BLOCK_T=_DYNAMIC_BLOCK_T,
                    BLOCK_D=block_d,
                )
        return (
            grad_x,
            None,
            None if grad_dyn is None else grad_dyn.reshape(dyn_shape),
            None,
            None,
            None,
            None,
            None,
        )


class _ReplayDynamicShortConvL2Clip(torch.autograd.Function):
    """Zero-launch Pass-2 replay of :class:`_FusedDynamicShortConvL2Clip` reusing Pass-1 ``saved_out`` and
    ``saved_norm``."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        static_weight: torch.Tensor,
        dynamic_weights: torch.Tensor,
        scale: torch.Tensor | None,
        saved_out: torch.Tensor,
        saved_norm: torch.Tensor,
        conv_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        meta: tuple,
    ) -> torch.Tensor:
        if ctx.needs_input_grad[1] or (scale is not None and ctx.needs_input_grad[3]):
            raise ValueError("replay_dynamic_short_conv_l2_clip requires frozen static_weight and scale")
        need_dx = ctx.needs_input_grad[0]
        need_ddyn = ctx.needs_input_grad[2]
        save_norm = need_dx or need_ddyn
        (
            batch,
            seq_len,
            hidden,
            num_heads,
            head_dim,
            kernel_size,
            _pos_batch_stride,
            dyn_tok_stride,
            inv_scale,
            threshold,
            _dyn_shape,
            _dyn_dtype,
            _x_dtype,
        ) = meta
        x_c = hidden_states.contiguous() if need_ddyn else None
        sw_c = static_weight.contiguous() if need_dx else None
        if need_dx:
            dw_c, dyn_tok_stride = _resolve_dyn_weights_view(dynamic_weights, batch, seq_len, num_heads, kernel_size)
        else:
            dw_c = None
        s_c = None if (scale is None or not save_norm) else scale.contiguous()
        m_c = (
            None
            if conv_mask is None
            else (
                conv_mask
                if conv_mask.dtype == torch.bool and conv_mask.is_contiguous()
                else conv_mask.bool().contiguous()
            ).reshape(batch, seq_len)
        )
        p_c = None if position_ids is None else position_ids.contiguous()
        pos_batch_stride = 0 if (p_c is None or p_c.shape[0] == 1) else seq_len
        ctx.save_for_backward(
            x_c,
            sw_c,
            dw_c,
            saved_out if save_norm else None,
            saved_norm if save_norm else None,
            s_c,
            m_c,
            p_c,
        )
        ctx.meta = (
            batch,
            seq_len,
            hidden,
            num_heads,
            head_dim,
            kernel_size,
            pos_batch_stride,
            dyn_tok_stride,
            inv_scale,
            threshold,
            dynamic_weights.shape,
            dynamic_weights.dtype,
            hidden_states.dtype,
        )
        out_view = saved_out.detach()
        return out_view.view_as(out_view)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        grad_x, _, grad_dyn, *_ = _FusedDynamicShortConvL2Clip.backward(ctx, grad_out)
        return grad_x, None, grad_dyn, None, None, None, None, None, None


def fused_static_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    add_residual: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    *,
    skip_add_res_grad_box: list[torch.Tensor | None] | None = None,
    skip_fwd_kernel: bool = False,
) -> torch.Tensor:
    """``(causal_conv1d(masked(x), weight, bias) + x) / sqrt(K + 1)``, optionally fused with ``+ add_residual`` and
    casting to ``out_dtype`` while respecting document starts in ``position_ids``."""
    if not torch.is_grad_enabled():
        return _launch_static_short_conv_fwd(
            hidden_states, weight, bias, conv_mask, position_ids, add_residual, out_dtype
        )[0]
    return _FusedStaticShortConv.apply(
        hidden_states,
        weight,
        bias,
        conv_mask,
        position_ids,
        add_residual,
        out_dtype,
        skip_add_res_grad_box,
        skip_fwd_kernel,
    )


def fused_dynamic_short_conv(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    conv_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    num_heads: int,
) -> torch.Tensor:
    """Dynamic depthwise causal short convolution respecting document starts in ``position_ids``."""
    return _FusedDynamicShortConv.apply(
        hidden_states, static_weight, dynamic_weights, conv_mask, position_ids, num_heads
    )


def fused_dynamic_short_conv_l2_clip(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
    conv_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    num_heads: int,
    *,
    norm_slot: list[tuple[torch.Tensor, tuple] | None] | None = None,
) -> torch.Tensor:
    """Fused dynamic short conv + optional per-head scale + L2Clip emitting contiguous ``[B, H, L, D]`` (requires
    frozen ``static_weight`` and ``scale``)."""
    if not torch.is_grad_enabled():
        save_norm = (
            norm_slot is not None
            and not static_weight.requires_grad
            and (scale is None or not scale.requires_grad)
            and float(threshold) > 0.0
        )
        (
            out,
            x_c,
            _sw_c,
            _dw_c,
            norm_buf,
            _s_c,
            _m_c,
            _p_c,
            batch,
            seq_len,
            hidden,
            head_dim,
            kernel_size,
            pos_batch_stride,
            dyn_tok_stride,
            inv_scale,
        ) = _launch_dynamic_short_conv_l2_clip_fwd(
            hidden_states,
            static_weight,
            dynamic_weights,
            scale,
            threshold,
            conv_mask,
            position_ids,
            num_heads,
            save_norm=save_norm,
        )
        if save_norm and norm_slot is not None:
            norm_slot[0] = (
                norm_buf.detach(),
                (
                    batch,
                    seq_len,
                    hidden,
                    num_heads,
                    head_dim,
                    kernel_size,
                    pos_batch_stride,
                    dyn_tok_stride,
                    inv_scale,
                    float(threshold),
                    dynamic_weights.shape,
                    dynamic_weights.dtype,
                    x_c.dtype,
                ),
            )
        return out
    return _FusedDynamicShortConvL2Clip.apply(
        hidden_states, static_weight, dynamic_weights, scale, threshold, conv_mask, position_ids, num_heads
    )


def replay_dynamic_short_conv_l2_clip(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    scale: torch.Tensor | None,
    saved_out: torch.Tensor,
    saved_norm: torch.Tensor,
    conv_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    meta: tuple,
) -> torch.Tensor:
    """Zero-launch Pass-2 replay of :func:`fused_dynamic_short_conv_l2_clip` reusing Pass-1 ``saved_out`` and
    ``saved_norm``."""
    if static_weight.requires_grad or (scale is not None and scale.requires_grad):
        raise ValueError("replay_dynamic_short_conv_l2_clip requires frozen static_weight and scale")
    if not torch.is_grad_enabled() or not (hidden_states.requires_grad or dynamic_weights.requires_grad):
        out_view = saved_out.detach()
        return out_view.view_as(out_view)
    return _ReplayDynamicShortConvL2Clip.apply(
        hidden_states, static_weight, dynamic_weights, scale, saved_out, saved_norm, conv_mask, position_ids, meta
    )


def warm_inkling2_conv_kernels(
    device: torch.device,
    dtype: torch.dtype,
    hidden: int,
    kv_heads: int,
    head_dim: int,
    kernel_sizes: tuple[int, ...],
) -> None:
    """Compile static and dynamic short-conv kernels (masked/unmasked, biased/unbiased, with/without dx) at load."""
    if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return
    seq = 8
    pos = torch.arange(seq, device=device).unsqueeze(0)
    mask = torch.ones(1, seq, device=device, dtype=torch.bool)
    with torch.enable_grad():
        for k in sorted(set(kernel_sizes)):
            x = torch.zeros(1, seq, hidden, device=device, dtype=dtype, requires_grad=True)
            for w_dtype in {dtype, torch.float32}:
                w = torch.zeros(hidden, k, device=device, dtype=w_dtype, requires_grad=True)
                b = torch.zeros(hidden, device=device, dtype=w_dtype, requires_grad=True)
                for p in (pos, None):
                    for m in (None, mask):
                        for bias in (b, None):
                            out = fused_static_short_conv(x, w, bias, m, p)
                            inputs = (x, w, bias) if bias is not None else (x, w)
                            torch.autograd.grad(out.sum(), inputs)
                        # Warm fused post-attention / post-mlp conv + residual + output cast variants.
                        res_bf = torch.zeros(1, seq, hidden, device=device, dtype=dtype, requires_grad=True)
                        res_fp = torch.zeros(1, seq, hidden, device=device, dtype=torch.float32, requires_grad=True)
                        out_f32 = fused_static_short_conv(x, w, None, m, p, out_dtype=torch.float32)
                        torch.autograd.grad(out_f32.sum(), (x, w))
                        out_add_f32 = fused_static_short_conv(
                            x, w, None, m, p, add_residual=res_bf, out_dtype=torch.float32
                        )
                        torch.autograd.grad(out_add_f32.sum(), (x, w, res_bf))
                        out_add_bf = fused_static_short_conv(x, w, None, m, p, add_residual=res_fp, out_dtype=dtype)
                        torch.autograd.grad(out_add_bf.sum(), (x, w, res_fp))
            if kv_heads <= 0 or head_dim <= 0:
                continue
            kv_hidden = kv_heads * head_dim
            xk = torch.zeros(1, seq, kv_hidden, device=device, dtype=dtype, requires_grad=True)
            dw = torch.zeros(1, seq, kv_heads * k, device=device, dtype=dtype, requires_grad=True)
            scale_dtypes = sorted({dtype, torch.float32}, key=str)
            for sw_dtype in {dtype, torch.float32}:
                sw = torch.zeros(k, kv_hidden, device=device, dtype=sw_dtype, requires_grad=True)
                scales: list[torch.Tensor | None] = [
                    torch.ones(kv_heads, head_dim, device=device, dtype=s_dt) for s_dt in scale_dtypes
                ]
                scales.append(None)
                for p in (pos, None):
                    for m in (None, mask):
                        out = fused_dynamic_short_conv(xk, sw, dw, m, p, kv_heads)
                        torch.autograd.grad(out.sum(), (xk, sw, dw))
                        # Layer 0 under attention-only LoRA: frozen input to weight_proj (COMPUTE_DX=True, COMPUTE_DDYN=False)
                        # and detached xk (COMPUTE_DX=False, COMPUTE_DDYN=True).
                        out_nodx = fused_dynamic_short_conv(xk.detach(), sw.detach(), dw, m, p, kv_heads)
                        torch.autograd.grad(out_nodx.sum(), (dw,))
                        out_noddyn = fused_dynamic_short_conv(xk, sw.detach(), dw.detach(), m, p, kv_heads)
                        torch.autograd.grad(out_noddyn.sum(), (xk,))
                        for sc in scales:
                            out_clip = fused_dynamic_short_conv_l2_clip(xk, sw.detach(), dw, sc, 10.0, m, p, kv_heads)
                            torch.autograd.grad(out_clip.sum(), (xk, dw))
                            out_clip_nodx = fused_dynamic_short_conv_l2_clip(
                                xk.detach(), sw.detach(), dw, sc, 10.0, m, p, kv_heads
                            )
                            torch.autograd.grad(out_clip_nodx.sum(), (dw,))
                            out_clip_noddyn = fused_dynamic_short_conv_l2_clip(
                                xk, sw.detach(), dw.detach(), sc, 10.0, m, p, kv_heads
                            )
                            torch.autograd.grad(out_clip_noddyn.sum(), (xk,))
                            with torch.no_grad():
                                fused_dynamic_short_conv_l2_clip(
                                    xk.detach(), sw.detach(), dw.detach(), sc, 10.0, m, p, kv_heads
                                )
