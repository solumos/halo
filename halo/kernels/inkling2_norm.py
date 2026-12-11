"""Fused Triton normalization and L2-clipping kernels for Inkling 2: ``Inkling2UnweightedRMSNorm``,
``Inkling2L2Clip``, ``Inkling2ScaledL2Clip``, and ``Inkling2LogScaledL2Clip``. Each runs its fp32 norm/scale/clip/
log-scale chain in registers without intermediate fp32 allocations."""

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_HEAD_DIM = 1024
_MULTIHEAD_BLOCK_R = 32
# A kernel reads a module-level value only as a constexpr.
_L2_CLIP_EPS = tl.constexpr(1e-6)
_LN2 = tl.constexpr(0.6931471805599453)


def _block_rows(block_d: int) -> int:
    if block_d <= 32:
        return 128
    if block_d <= 128:
        return 32
    return 16


def _resolve_l2_clip_multihead_block_h(dim: int, num_heads: int, elem_size: int) -> int:
    """Return ``BLOCK_H > 1`` when packing narrow heads coalesces ``[B, L, H, D]`` rows to >=256B."""
    if dim * elem_size >= 128 or dim not in (16, 32):
        return 1
    block_h = 128 // dim
    return block_h if (num_heads >= block_h and num_heads % block_h == 0) else 1


@triton.jit(do_not_specialize=["n_rows"])
def _unweighted_rms_norm_fwd_kernel(
    x_ptr,
    out_ptr,
    inv_rms_ptr,
    n_rows,
    dim,
    eps,
    SAVE_INV_RMS: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    mask = row_mask[:, None] if EVEN_D else (row_mask[:, None] & (cols < dim)[None, :])
    x = tl.load(x_ptr + rows[:, None] * dim + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    mean_sq = tl.sum(x * x, axis=1) / dim
    inv_rms = tl.rsqrt(mean_sq + eps)
    if SAVE_INV_RMS:
        tl.store(inv_rms_ptr + rows, inv_rms, mask=row_mask, eviction_policy="evict_first")
    out = x * inv_rms[:, None]
    tl.store(
        out_ptr + rows[:, None] * dim + cols[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit(do_not_specialize=["n_rows"])
def _unweighted_rms_norm_bwd_kernel(
    out_ptr,
    inv_rms_ptr,
    dy_ptr,
    dx_ptr,
    n_rows,
    dim,
    EVEN_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Backward reading saved ``(out, inv_rms)`` (zero extra memory when attention already saves ``out``)."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    mask = row_mask[:, None] if EVEN_D else (row_mask[:, None] & (cols < dim)[None, :])
    y = tl.load(out_ptr + rows[:, None] * dim + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    dy = tl.load(dy_ptr + rows[:, None] * dim + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    inv_rms = tl.load(inv_rms_ptr + rows, mask=row_mask, other=0.0, eviction_policy="evict_first")
    dot = tl.sum(dy * y, axis=1)
    dx = (dy - y * (dot / dim)[:, None]) * inv_rms[:, None]
    tl.store(
        dx_ptr + rows[:, None] * dim + cols[None, :],
        dx.to(dx_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit(do_not_specialize=["n_tokens", "seq_len", "num_heads", "pos_batch_stride", "pos_seq_stride"])
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    norm_ptr,
    n_tokens,
    seq_len,
    num_heads,
    dim,
    pos_batch_stride,
    pos_seq_stride,
    threshold,
    alpha,
    n_floor,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    HAS_MULTI_BATCH: tl.constexpr,
    TRANSPOSE_OUT: tl.constexpr,
    SAVE_NORM: tl.constexpr,
    EVEN_D: tl.constexpr,
    EVICT_STREAMING: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_ARANGE_POS: tl.constexpr = False,
):
    """Fused ``(scale *) -> L2Clip -> (log_scale *)`` over ``[B, L, H, D]``, optionally emitting ``[B, H, L, D]``."""
    # Vary head fastest (blockIdx.x) so all heads of the same token tile share hot L2 cache lines on [B, L, H, D].
    head = tl.program_id(0).to(tl.int64)
    tok0 = tl.program_id(1).to(tl.int64) * BLOCK_R
    tok_off = tok0 + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_D)
    full_tile = EVEN_D and (tok0 + BLOCK_R <= n_tokens)
    tok_mask = tok_off < n_tokens
    col_mask = cols < dim
    mask = tok_mask[:, None] if EVEN_D else (tok_mask[:, None] & col_mask[None, :])

    row_idx = tok_off * num_heads + head
    # Sub-128B head rows (e.g. rel_bias D=16 bf16 = 32B) share cache lines across sibling head CTAs; avoid evicting them.
    if full_tile:
        if EVICT_STREAMING:
            x = tl.load(x_ptr + row_idx[:, None] * dim + cols[None, :], eviction_policy="evict_first").to(tl.float32)
        else:
            x = tl.load(x_ptr + row_idx[:, None] * dim + cols[None, :]).to(tl.float32)
    elif EVICT_STREAMING:
        x = tl.load(
            x_ptr + row_idx[:, None] * dim + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
    else:
        x = tl.load(x_ptr + row_idx[:, None] * dim + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        if EVEN_D:
            s = tl.load(scale_ptr + head * dim + cols).to(tl.float32)
        else:
            s = tl.load(scale_ptr + head * dim + cols, mask=col_mask, other=0.0).to(tl.float32)
        u = x * s[None, :]
    else:
        u = x

    norm = tl.sqrt(tl.sum(u * u, axis=1))
    if SAVE_NORM:
        # Layout [num_heads, n_tokens] keeps stores coalesced across tok_off instead of striding by num_heads.
        if full_tile:
            tl.store(norm_ptr + head * n_tokens + tok_off, norm, eviction_policy="evict_first")
        else:
            tl.store(norm_ptr + head * n_tokens + tok_off, norm, mask=tok_mask, eviction_policy="evict_first")
    clip = tl.minimum(threshold / (norm + _L2_CLIP_EPS), 1.0)
    y = u * clip[:, None]
    if HAS_MULTI_BATCH:
        b = tok_off // seq_len
        t = tok_off - b * seq_len
    else:
        b = 0
        t = tok_off
    if HAS_LOG_SCALE:
        # Match upstream's bf16 cast between l2_clip and log_scale in registers.
        y = y.to(out_ptr.dtype.element_ty).to(tl.float32)
        if HAS_ARANGE_POS:
            pos = t.to(tl.float32)
        elif full_tile:
            pos = tl.load(pos_ptr + b * pos_batch_stride + t * pos_seq_stride).to(tl.float32)
        else:
            pos = tl.load(pos_ptr + b * pos_batch_stride + t * pos_seq_stride, mask=tok_mask, other=0).to(tl.float32)
        inv_n_floor = 1.0 / n_floor
        ratio = tl.maximum((pos + 1.0) * inv_n_floor, 1.0)
        tau = 1.0 + (alpha * _LN2) * tl.log2(ratio)
        y = y * tau[:, None]
    if TRANSPOSE_OUT:  # noqa: SIM108
        out_row = (b * num_heads + head) * seq_len + t
    else:
        out_row = row_idx
    if full_tile:
        tl.store(out_ptr + out_row[:, None] * dim + cols[None, :], y.to(out_ptr.dtype.element_ty))
    else:
        tl.store(out_ptr + out_row[:, None] * dim + cols[None, :], y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "seq_len", "num_heads", "pos_batch_stride", "pos_seq_stride"])
def _l2_clip_bwd_kernel(
    x_or_out_ptr,
    norm_ptr,
    scale_ptr,
    pos_ptr,
    dy_ptr,
    dx_ptr,
    ds_part_ptr,
    n_tokens,
    seq_len,
    num_heads,
    dim,
    pos_batch_stride,
    pos_seq_stride,
    threshold,
    alpha,
    n_floor,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    HAS_MULTI_BATCH: tl.constexpr,
    TRANSPOSE_OUT: tl.constexpr,
    FROM_OUT: tl.constexpr,
    WRITE_X: tl.constexpr,
    WRITE_SCALE: tl.constexpr,
    EVEN_D: tl.constexpr,
    EVICT_STREAMING: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_ARANGE_POS: tl.constexpr = False,
):
    head = tl.program_id(0).to(tl.int64)
    tok_block = tl.program_id(1).to(tl.int64)
    tok0 = tok_block * BLOCK_R
    tok_off = tok0 + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_D)
    full_tile = EVEN_D and (tok0 + BLOCK_R <= n_tokens)
    tok_mask = tok_off < n_tokens
    col_mask = cols < dim
    mask = tok_mask[:, None] if EVEN_D else (tok_mask[:, None] & col_mask[None, :])

    row_idx = tok_off * num_heads + head
    if HAS_MULTI_BATCH:
        b = tok_off // seq_len
        t = tok_off - b * seq_len
    else:
        b = 0
        t = tok_off
    if TRANSPOSE_OUT:  # noqa: SIM108
        dy_row = (b * num_heads + head) * seq_len + t
    else:
        dy_row = row_idx
    if full_tile:
        if EVICT_STREAMING:
            dy = tl.load(dy_ptr + dy_row[:, None] * dim + cols[None, :], eviction_policy="evict_first").to(tl.float32)
        else:
            dy = tl.load(dy_ptr + dy_row[:, None] * dim + cols[None, :]).to(tl.float32)
    else:
        if EVICT_STREAMING:
            dy = tl.load(
                dy_ptr + dy_row[:, None] * dim + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        else:
            dy = tl.load(dy_ptr + dy_row[:, None] * dim + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    if HAS_LOG_SCALE:
        if HAS_ARANGE_POS:
            pos = t.to(tl.float32)
        elif full_tile:
            pos = tl.load(pos_ptr + b * pos_batch_stride + t * pos_seq_stride).to(tl.float32)
        else:
            pos = tl.load(pos_ptr + b * pos_batch_stride + t * pos_seq_stride, mask=tok_mask, other=0).to(tl.float32)
        inv_n_floor = 1.0 / n_floor
        ratio = tl.maximum((pos + 1.0) * inv_n_floor, 1.0)
        tau = 1.0 + (alpha * _LN2) * tl.log2(ratio)

    if HAS_SCALE:
        if EVEN_D:
            s = tl.load(scale_ptr + head * dim + cols).to(tl.float32)
        else:
            s = tl.load(scale_ptr + head * dim + cols, mask=col_mask, other=0.0).to(tl.float32)

    if FROM_OUT:
        # When scale is frozen (LoRA), backward reads saved (out, norm) instead of pre-norm x: tau cancels in
        # dot = sum((dy * tau) * (y_out / tau)) = sum(dy * y_out), avoiding 128 vector divisions per row.
        if full_tile:
            norm = tl.load(norm_ptr + head * n_tokens + tok_off, eviction_policy="evict_first")
            if EVICT_STREAMING:
                y_out = tl.load(
                    x_or_out_ptr + dy_row[:, None] * dim + cols[None, :], eviction_policy="evict_first"
                ).to(tl.float32)
            else:
                y_out = tl.load(x_or_out_ptr + dy_row[:, None] * dim + cols[None, :]).to(tl.float32)
        else:
            norm = tl.load(
                norm_ptr + head * n_tokens + tok_off, mask=tok_mask, other=0.0, eviction_policy="evict_first"
            )
            if EVICT_STREAMING:
                y_out = tl.load(
                    x_or_out_ptr + dy_row[:, None] * dim + cols[None, :],
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                y_out = tl.load(x_or_out_ptr + dy_row[:, None] * dim + cols[None, :], mask=mask, other=0.0).to(
                    tl.float32
                )
        denom = norm + _L2_CLIP_EPS
        raw_c = threshold / denom
        clipped = raw_c < 1.0
        c = tl.where(clipped, raw_c, 1.0)
        dot = tl.sum(dy * y_out, axis=1)
        safe_norm = tl.maximum(norm, 1e-12)
        inv_threshold = 1.0 / threshold
        if HAS_LOG_SCALE:
            proj = tl.where(clipped, (dot * inv_threshold) / (safe_norm * tau), 0.0)
            du = dy * (tau * c)[:, None] - y_out * proj[:, None]
        else:
            proj = tl.where(clipped, (dot * inv_threshold) / safe_norm, 0.0)
            du = dy * c[:, None] - y_out * proj[:, None]
    else:
        if full_tile:
            if EVICT_STREAMING:
                x = tl.load(x_or_out_ptr + row_idx[:, None] * dim + cols[None, :], eviction_policy="evict_first").to(
                    tl.float32
                )
            else:
                x = tl.load(x_or_out_ptr + row_idx[:, None] * dim + cols[None, :]).to(tl.float32)
        else:
            if EVICT_STREAMING:
                x = tl.load(
                    x_or_out_ptr + row_idx[:, None] * dim + cols[None, :],
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                x = tl.load(x_or_out_ptr + row_idx[:, None] * dim + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        u = x * s[None, :] if HAS_SCALE else x
        norm = tl.sqrt(tl.sum(u * u, axis=1))
        denom = norm + _L2_CLIP_EPS
        raw_c = threshold / denom
        clipped = raw_c < 1.0
        c = tl.where(clipped, raw_c, 1.0)
        dot = tl.sum(dy * u, axis=1)
        if HAS_LOG_SCALE:
            dot = dot * tau
        safe_norm = tl.maximum(norm, 1e-12)
        proj = tl.where(clipped, (c * dot) / (safe_norm * denom), 0.0)
        du = dy * ((tau * c) if HAS_LOG_SCALE else c)[:, None] - u * proj[:, None]

    if WRITE_X:
        dx = du * s[None, :] if HAS_SCALE else du
        if full_tile:
            tl.store(dx_ptr + row_idx[:, None] * dim + cols[None, :], dx.to(dx_ptr.dtype.element_ty))
        else:
            tl.store(dx_ptr + row_idx[:, None] * dim + cols[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)
    if WRITE_SCALE and not FROM_OUT:
        if full_tile:
            ds = tl.sum(du * x, axis=0)
            tl.store(ds_part_ptr + (tok_block * num_heads + head) * dim + cols, ds)
        else:
            ds = tl.sum(tl.where(mask, du * x, 0.0), axis=0)
            tl.store(ds_part_ptr + (tok_block * num_heads + head) * dim + cols, ds, mask=col_mask)


@triton.jit(do_not_specialize=["seq_len", "num_heads", "pos_batch_stride", "pos_seq_stride"])
def _l2_clip_multihead_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    norm_ptr,
    seq_len,
    num_heads,
    pos_batch_stride,
    pos_seq_stride,
    threshold,
    alpha,
    n_floor,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    HAS_ARANGE_POS: tl.constexpr,
    TRANSPOSE_OUT: tl.constexpr,
    SAVE_NORM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    DIM: tl.constexpr,
):
    """Multi-head coalesced ``(scale *) -> L2Clip -> (log_scale *)`` packing ``BLOCK_H`` narrow heads (256B rows)."""
    BLOCK_HD: tl.constexpr = BLOCK_H * DIM
    BLOCK_RD: tl.constexpr = BLOCK_R * DIM
    h0 = tl.program_id(0).to(tl.int64) * BLOCK_H
    t0 = tl.program_id(1).to(tl.int64) * BLOCK_R
    b = tl.program_id(2).to(tl.int64)

    t = t0 + tl.arange(0, BLOCK_R)
    hd_off = tl.arange(0, BLOCK_HD)
    h_off = h0 + tl.arange(0, BLOCK_H)
    full_tile = t0 + BLOCK_R <= seq_len
    t_mask = t < seq_len
    tok_off = b * seq_len + t
    row_stride = num_heads * tl.full([], DIM, tl.int64)

    if full_tile:
        x = tl.load(
            x_ptr + tok_off[:, None] * row_stride + (h0 * DIM + hd_off[None, :]), eviction_policy="evict_first"
        ).to(tl.float32)
    else:
        x = tl.load(
            x_ptr + tok_off[:, None] * row_stride + (h0 * DIM + hd_off[None, :]),
            mask=t_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

    if HAS_SCALE:
        s = tl.load(scale_ptr + h0 * DIM + hd_off).to(tl.float32)
        u = x * s[None, :]
    else:
        u = x

    u3 = tl.reshape(u, (BLOCK_R, BLOCK_H, DIM))
    norm = tl.sqrt(tl.sum(u3 * u3, axis=2))
    if SAVE_NORM:
        norm_t = tl.trans(norm)
        norm_ptrs = norm_ptr + (b * num_heads + h_off[:, None]) * seq_len + t[None, :]
        if full_tile:
            tl.store(norm_ptrs, norm_t, eviction_policy="evict_first")
        else:
            tl.store(norm_ptrs, norm_t, mask=t_mask[None, :], eviction_policy="evict_first")

    clip = tl.minimum(threshold / (norm + _L2_CLIP_EPS), 1.0)
    y3 = u3 * clip[:, :, None]
    if HAS_LOG_SCALE:
        y3 = y3.to(out_ptr.dtype.element_ty).to(tl.float32)
        if HAS_ARANGE_POS:
            pos = t.to(tl.float32)
        elif full_tile:
            pos = tl.load(pos_ptr + b * pos_batch_stride + t * pos_seq_stride).to(tl.float32)
        else:
            pos = tl.load(pos_ptr + b * pos_batch_stride + t * pos_seq_stride, mask=t_mask, other=0).to(tl.float32)
        inv_n_floor = 1.0 / n_floor
        tau = 1.0 + (alpha * _LN2) * tl.log2(tl.maximum((pos + 1.0) * inv_n_floor, 1.0))
        y3 = y3 * tau[:, None, None]

    y_cast = y3.to(out_ptr.dtype.element_ty)
    if TRANSPOSE_OUT:
        y_flat = tl.reshape(tl.permute(y_cast, (1, 0, 2)), (BLOCK_H, BLOCK_RD))
        rd_off = tl.arange(0, BLOCK_RD)
        out_ptrs = out_ptr + ((b * num_heads + h_off[:, None]) * seq_len + t0) * DIM + rd_off[None, :]
        if full_tile:
            tl.store(out_ptrs, y_flat)
        else:
            rem_elems = (seq_len - t0) * DIM
            tl.store(out_ptrs, y_flat, mask=(rd_off < rem_elems)[None, :])
    else:
        y_flat = tl.reshape(y_cast, (BLOCK_R, BLOCK_HD))
        out_ptrs = out_ptr + tok_off[:, None] * row_stride + (h0 * DIM + hd_off[None, :])
        if full_tile:
            tl.store(out_ptrs, y_flat)
        else:
            tl.store(out_ptrs, y_flat, mask=t_mask[:, None])


@triton.jit(do_not_specialize=["seq_len", "num_heads", "pos_batch_stride", "pos_seq_stride"])
def _l2_clip_multihead_bwd_kernel(
    x_or_out_ptr,
    norm_ptr,
    scale_ptr,
    pos_ptr,
    dy_ptr,
    dx_ptr,
    ds_part_ptr,
    seq_len,
    num_heads,
    pos_batch_stride,
    pos_seq_stride,
    threshold,
    alpha,
    n_floor,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    HAS_ARANGE_POS: tl.constexpr,
    TRANSPOSE_OUT: tl.constexpr,
    FROM_OUT: tl.constexpr,
    WRITE_X: tl.constexpr,
    WRITE_SCALE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    DIM: tl.constexpr,
):
    """Multi-head coalesced backward packing ``BLOCK_H`` narrow heads (256B ``dx`` stores, 1024B ``dy``/``y`` loads)."""
    BLOCK_HD: tl.constexpr = BLOCK_H * DIM
    BLOCK_RD: tl.constexpr = BLOCK_R * DIM
    h0 = tl.program_id(0).to(tl.int64) * BLOCK_H
    t_block = tl.program_id(1).to(tl.int64)
    t0 = t_block * BLOCK_R
    b = tl.program_id(2).to(tl.int64)

    t = t0 + tl.arange(0, BLOCK_R)
    hd_off = tl.arange(0, BLOCK_HD)
    h_off = h0 + tl.arange(0, BLOCK_H)
    full_tile = t0 + BLOCK_R <= seq_len
    t_mask = t < seq_len
    tok_off = b * seq_len + t
    row_stride = num_heads * tl.full([], DIM, tl.int64)

    if HAS_LOG_SCALE:
        if HAS_ARANGE_POS:
            pos = t.to(tl.float32)
        elif full_tile:
            pos = tl.load(pos_ptr + b * pos_batch_stride + t * pos_seq_stride).to(tl.float32)
        else:
            pos = tl.load(pos_ptr + b * pos_batch_stride + t * pos_seq_stride, mask=t_mask, other=0).to(tl.float32)
        inv_n_floor = 1.0 / n_floor
        tau = 1.0 + (alpha * _LN2) * tl.log2(tl.maximum((pos + 1.0) * inv_n_floor, 1.0))

    if HAS_SCALE:
        s = tl.load(scale_ptr + h0 * DIM + hd_off).to(tl.float32)

    if FROM_OUT and TRANSPOSE_OUT:
        # Hot LoRA path: compute entirely in [BLOCK_H, BLOCK_R, DIM], then 1 SMEM transpose for coalesced 256B dx store.
        rd_off = tl.arange(0, BLOCK_RD)
        hr_ptrs = ((b * num_heads + h_off[:, None]) * seq_len + t0) * DIM + rd_off[None, :]
        norm_ptrs = norm_ptr + (b * num_heads + h_off[:, None]) * seq_len + t[None, :]
        if full_tile:
            dy_hr = tl.load(dy_ptr + hr_ptrs, eviction_policy="evict_first").to(tl.float32)
            y_hr = tl.load(x_or_out_ptr + hr_ptrs, eviction_policy="evict_first").to(tl.float32)
            norm = tl.load(norm_ptrs, eviction_policy="evict_first")
        else:
            rd_mask = (rd_off < (seq_len - t0) * DIM)[None, :]
            dy_hr = tl.load(dy_ptr + hr_ptrs, mask=rd_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            y_hr = tl.load(x_or_out_ptr + hr_ptrs, mask=rd_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            norm = tl.load(norm_ptrs, mask=t_mask[None, :], other=0.0, eviction_policy="evict_first")
        dy3 = tl.reshape(dy_hr, (BLOCK_H, BLOCK_R, DIM))
        y3 = tl.reshape(y_hr, (BLOCK_H, BLOCK_R, DIM))
        denom = norm + _L2_CLIP_EPS
        raw_c = threshold / denom
        clipped = raw_c < 1.0
        c = tl.where(clipped, raw_c, 1.0)
        dot = tl.sum(dy3 * y3, axis=2)
        safe_norm = tl.maximum(norm, 1e-12)
        inv_threshold = 1.0 / threshold
        if HAS_LOG_SCALE:
            tau2 = tau[None, :]
            proj = tl.where(clipped, (dot * inv_threshold) / (safe_norm * tau2), 0.0)
            du3 = dy3 * (tau2 * c)[:, :, None] - y3 * proj[:, :, None]
        else:
            proj = tl.where(clipped, (dot * inv_threshold) / safe_norm, 0.0)
            du3 = dy3 * c[:, :, None] - y3 * proj[:, :, None]
        if WRITE_X:
            dx3 = du3 * tl.reshape(s, (BLOCK_H, DIM))[:, None, :] if HAS_SCALE else du3
            dx_flat = tl.reshape(tl.permute(dx3.to(dx_ptr.dtype.element_ty), (1, 0, 2)), (BLOCK_R, BLOCK_HD))
            dx_ptrs = dx_ptr + tok_off[:, None] * row_stride + (h0 * DIM + hd_off[None, :])
            if full_tile:
                tl.store(dx_ptrs, dx_flat)
            else:
                tl.store(dx_ptrs, dx_flat, mask=t_mask[:, None])
    else:
        if TRANSPOSE_OUT:
            rd_off = tl.arange(0, BLOCK_RD)
            hr_ptrs = ((b * num_heads + h_off[:, None]) * seq_len + t0) * DIM + rd_off[None, :]
            if full_tile:
                dy_hr_raw = tl.load(dy_ptr + hr_ptrs, eviction_policy="evict_first")
            else:
                rd_mask = (rd_off < (seq_len - t0) * DIM)[None, :]
                dy_hr_raw = tl.load(dy_ptr + hr_ptrs, mask=rd_mask, other=0.0, eviction_policy="evict_first")
            dy3 = tl.permute(tl.reshape(dy_hr_raw, (BLOCK_H, BLOCK_R, DIM)), (1, 0, 2)).to(tl.float32)
        else:
            row_ptrs = tok_off[:, None] * row_stride + (h0 * DIM + hd_off[None, :])
            if full_tile:
                dy_rh = tl.load(dy_ptr + row_ptrs, eviction_policy="evict_first").to(tl.float32)
            else:
                dy_rh = tl.load(dy_ptr + row_ptrs, mask=t_mask[:, None], other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            dy3 = tl.reshape(dy_rh, (BLOCK_R, BLOCK_H, DIM))

        if FROM_OUT:
            row_ptrs = tok_off[:, None] * row_stride + (h0 * DIM + hd_off[None, :])
            norm_ptrs = norm_ptr + (b * num_heads + h_off[:, None]) * seq_len + t[None, :]
            if full_tile:
                y_rh = tl.load(x_or_out_ptr + row_ptrs, eviction_policy="evict_first").to(tl.float32)
                norm = tl.trans(tl.load(norm_ptrs, eviction_policy="evict_first"))
            else:
                y_rh = tl.load(
                    x_or_out_ptr + row_ptrs, mask=t_mask[:, None], other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                norm = tl.trans(tl.load(norm_ptrs, mask=t_mask[None, :], other=0.0, eviction_policy="evict_first"))
            y3 = tl.reshape(y_rh, (BLOCK_R, BLOCK_H, DIM))
            denom = norm + _L2_CLIP_EPS
            raw_c = threshold / denom
            clipped = raw_c < 1.0
            c = tl.where(clipped, raw_c, 1.0)
            dot = tl.sum(dy3 * y3, axis=2)
            safe_norm = tl.maximum(norm, 1e-12)
            inv_threshold = 1.0 / threshold
            if HAS_LOG_SCALE:
                tau2 = tau[:, None]
                proj = tl.where(clipped, (dot * inv_threshold) / (safe_norm * tau2), 0.0)
                du3 = dy3 * (tau2 * c)[:, :, None] - y3 * proj[:, :, None]
            else:
                proj = tl.where(clipped, (dot * inv_threshold) / safe_norm, 0.0)
                du3 = dy3 * c[:, :, None] - y3 * proj[:, :, None]
        else:
            row_ptrs = tok_off[:, None] * row_stride + (h0 * DIM + hd_off[None, :])
            if full_tile:
                x_rh = tl.load(x_or_out_ptr + row_ptrs, eviction_policy="evict_first").to(tl.float32)
            else:
                x_rh = tl.load(
                    x_or_out_ptr + row_ptrs, mask=t_mask[:, None], other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
            x3 = tl.reshape(x_rh, (BLOCK_R, BLOCK_H, DIM))
            u3 = x3 * tl.reshape(s, (BLOCK_H, DIM))[None, :, :] if HAS_SCALE else x3
            norm = tl.sqrt(tl.sum(u3 * u3, axis=2))
            denom = norm + _L2_CLIP_EPS
            raw_c = threshold / denom
            clipped = raw_c < 1.0
            c = tl.where(clipped, raw_c, 1.0)
            dot = tl.sum(dy3 * u3, axis=2)
            if HAS_LOG_SCALE:
                dot = dot * tau[:, None]
            safe_norm = tl.maximum(norm, 1e-12)
            proj = tl.where(clipped, (c * dot) / (safe_norm * denom), 0.0)
            du3 = dy3 * ((tau[:, None] * c) if HAS_LOG_SCALE else c)[:, :, None] - u3 * proj[:, :, None]

        if WRITE_X:
            dx_flat = tl.reshape(du3, (BLOCK_R, BLOCK_HD))
            if HAS_SCALE:
                dx_flat = dx_flat * s[None, :]
            dx_ptrs = dx_ptr + tok_off[:, None] * row_stride + (h0 * DIM + hd_off[None, :])
            if full_tile:
                tl.store(dx_ptrs, dx_flat.to(dx_ptr.dtype.element_ty))
            else:
                tl.store(dx_ptrs, dx_flat.to(dx_ptr.dtype.element_ty), mask=t_mask[:, None])
        if WRITE_SCALE and not FROM_OUT:
            du_rh = tl.reshape(du3, (BLOCK_R, BLOCK_HD))
            if full_tile:
                ds = tl.sum(du_rh * x_rh, axis=0)
            else:
                ds = tl.sum(tl.where(t_mask[:, None], du_rh * x_rh, 0.0), axis=0)
            num_t_blocks = tl.num_programs(1).to(tl.int64)
            tl.store(ds_part_ptr + ((b * num_t_blocks + t_block) * num_heads + h0) * DIM + hd_off, ds)


def _launch_unweighted_rms_norm_fwd(
    hidden_states: torch.Tensor, eps: float, *, save_inv_rms: bool
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    orig_shape = hidden_states.shape
    dim = orig_shape[-1]
    x = hidden_states.contiguous().view(-1, dim)
    n_rows = x.shape[0]
    out = torch.empty_like(x)
    inv_rms = torch.empty((n_rows,), device=x.device, dtype=torch.float32) if save_inv_rms else out
    block_d = triton.next_power_of_2(max(dim, 16))
    block_r = _block_rows(block_d)
    if n_rows > 0 and dim > 0:
        gx = triton.cdiv(n_rows, block_r)
        dev_idx = (x.device.index or 0) if x.is_cuda else -1
        align_or = ((x.data_ptr() | out.data_ptr() | inv_rms.data_ptr()) & 15) | ((n_rows | dim) >> 31)
        even_d = dim == block_d
        key = (
            _unweighted_rms_norm_fwd_kernel,
            dev_idx,
            x.dtype,
            inv_rms.dtype,
            dim,
            save_inv_rms,
            even_d,
            block_r,
            block_d,
        )
        args = (x, out, inv_rms, n_rows, dim, eps)
        if not try_direct_launch(_unweighted_rms_norm_fwd_kernel, gx, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _unweighted_rms_norm_fwd_kernel,
                (gx,),
                key,
                dev_idx,
                align_or,
                args,
                {"SAVE_INV_RMS": save_inv_rms, "EVEN_D": even_d, "BLOCK_R": block_r, "BLOCK_D": block_d},
            )
    return out, inv_rms, block_d, block_r


class _FusedUnweightedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = hidden_states.shape
        save_inv_rms = ctx.needs_input_grad[0]
        out, inv_rms, block_d, block_r = _launch_unweighted_rms_norm_fwd(hidden_states, eps, save_inv_rms=save_inv_rms)
        if save_inv_rms:
            ctx.save_for_backward(out, inv_rms)
        ctx.orig_shape = orig_shape
        ctx.block_d = block_d
        ctx.block_r = block_r
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        out, inv_rms = ctx.saved_tensors
        n_rows, dim = out.shape
        dy = grad_output.contiguous().view(n_rows, dim)
        dx = torch.empty_like(out)
        if n_rows > 0 and dim > 0:
            gx = triton.cdiv(n_rows, ctx.block_r)
            dev_idx = (out.device.index or 0) if out.is_cuda else -1
            align_or = ((out.data_ptr() | inv_rms.data_ptr() | dy.data_ptr() | dx.data_ptr()) & 15) | (
                (n_rows | dim) >> 31
            )
            even_d = dim == ctx.block_d
            key = (
                _unweighted_rms_norm_bwd_kernel,
                dev_idx,
                out.dtype,
                dy.dtype,
                dim,
                even_d,
                ctx.block_r,
                ctx.block_d,
            )
            args = (out, inv_rms, dy, dx, n_rows, dim)
            if not try_direct_launch(_unweighted_rms_norm_bwd_kernel, gx, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _unweighted_rms_norm_bwd_kernel,
                    (gx,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {"EVEN_D": even_d, "BLOCK_R": ctx.block_r, "BLOCK_D": ctx.block_d},
                )
        return dx.view(ctx.orig_shape), None


def _launch_l2_clip_fwd(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    threshold: float,
    alpha: float,
    n_floor: float,
    transpose_out: bool,
    *,
    save_norm: bool,
    position_is_arange: bool = False,
):
    orig_shape = hidden_states.shape
    dim = orig_shape[-1]
    has_scale = scale is not None
    has_log_scale = position_ids is not None
    has_arange_pos = has_log_scale and position_is_arange
    if has_log_scale or transpose_out:
        batch, seq_len, num_heads, _ = orig_shape
        n_tokens = batch * seq_len
        x = hidden_states.contiguous().view(n_tokens, num_heads, dim)
        if has_log_scale and not has_arange_pos:
            pos = position_ids.contiguous()
            pos_b_stride = pos.stride(0) if pos.shape[0] > 1 else 0
            pos_s_stride = pos.stride(1)
        else:
            pos = None
            pos_b_stride = 0
            pos_s_stride = 0
    elif has_scale:
        batch = 1
        num_heads = scale.shape[0]
        n_tokens = math.prod(orig_shape[:-2])
        x = hidden_states.contiguous().view(n_tokens, num_heads, dim)
        seq_len = n_tokens
        pos = None
        pos_b_stride = 0
        pos_s_stride = 0
    else:
        batch = 1
        num_heads = 1
        n_tokens = math.prod(orig_shape[:-1])
        x = hidden_states.contiguous().view(n_tokens, 1, dim)
        seq_len = n_tokens
        pos = None
        pos_b_stride = 0
        pos_s_stride = 0

    has_multi_batch = batch > 1 and (has_log_scale or transpose_out)
    scale_c = scale.contiguous() if has_scale else None
    block_h = _resolve_l2_clip_multihead_block_h(dim, num_heads, x.element_size())
    out = (
        torch.empty((batch, num_heads, seq_len, dim), device=x.device, dtype=x.dtype)
        if transpose_out
        else torch.empty_like(x)
    )
    if save_norm:
        norm_shape = (batch, num_heads, seq_len) if block_h > 1 else (num_heads, n_tokens)
        norm_buf = torch.empty(norm_shape, device=x.device, dtype=torch.float32)
    else:
        norm_buf = out
    block_d = triton.next_power_of_2(max(dim, 16))
    block_r = _MULTIHEAD_BLOCK_R if block_h > 1 else _block_rows(block_d)
    if n_tokens > 0 and num_heads > 0 and dim > 0:
        scale_arg = scale_c if has_scale else x
        pos_arg = pos if (has_log_scale and not has_arange_pos) else x
        dev_idx = x.device.index if x.device.type == "cuda" else -1
        if block_h > 1:
            gx = num_heads // block_h
            gy = triton.cdiv(seq_len, block_r)
            align_or = (
                (x.data_ptr() | scale_arg.data_ptr() | pos_arg.data_ptr() | out.data_ptr() | norm_buf.data_ptr()) & 15
            ) | ((batch | seq_len | num_heads | pos_b_stride | pos_s_stride) >> 31)
            key = (
                _l2_clip_multihead_fwd_kernel,
                dev_idx,
                x.dtype,
                scale_arg.dtype,
                pos_arg.dtype,
                out.dtype,
                norm_buf.dtype,
                has_scale,
                has_log_scale,
                has_arange_pos,
                transpose_out,
                save_norm,
                block_r,
                block_h,
                dim,
            )
            args = (
                x,
                scale_arg,
                pos_arg,
                out,
                norm_buf,
                seq_len,
                num_heads,
                pos_b_stride,
                pos_s_stride,
                threshold,
                alpha,
                n_floor,
            )
            if not try_direct_launch(_l2_clip_multihead_fwd_kernel, gx, gy, batch, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _l2_clip_multihead_fwd_kernel,
                    (gx, gy, batch),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "HAS_SCALE": has_scale,
                        "HAS_LOG_SCALE": has_log_scale,
                        "HAS_ARANGE_POS": has_arange_pos,
                        "TRANSPOSE_OUT": transpose_out,
                        "SAVE_NORM": save_norm,
                        "BLOCK_R": block_r,
                        "BLOCK_H": block_h,
                        "DIM": dim,
                    },
                )
        else:
            gy = triton.cdiv(n_tokens, block_r)
            evict_streaming = dim * x.element_size() >= 128
            align_or = (
                (
                    (x.data_ptr() | scale_arg.data_ptr() | pos_arg.data_ptr() | out.data_ptr() | norm_buf.data_ptr())
                    & 15
                )
                | int(dim == 1)
                | ((n_tokens | seq_len | num_heads | dim | pos_b_stride | pos_s_stride) >> 31)
            )
            key = (
                _l2_clip_fwd_kernel,
                dev_idx,
                x.dtype,
                scale_arg.dtype,
                pos_arg.dtype,
                out.dtype,
                norm_buf.dtype,
                (dim & 15) == 0,
                has_scale,
                has_log_scale,
                has_arange_pos,
                has_multi_batch,
                transpose_out,
                save_norm,
                dim == block_d,
                evict_streaming,
                block_r,
                block_d,
            )
            args = (
                x,
                scale_arg,
                pos_arg,
                out,
                norm_buf,
                n_tokens,
                seq_len,
                num_heads,
                dim,
                pos_b_stride,
                pos_s_stride,
                threshold,
                alpha,
                n_floor,
            )
            if not try_direct_launch(_l2_clip_fwd_kernel, num_heads, gy, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _l2_clip_fwd_kernel,
                    (num_heads, gy),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "HAS_SCALE": has_scale,
                        "HAS_LOG_SCALE": has_log_scale,
                        "HAS_MULTI_BATCH": has_multi_batch,
                        "TRANSPOSE_OUT": transpose_out,
                        "SAVE_NORM": save_norm,
                        "EVEN_D": dim == block_d,
                        "EVICT_STREAMING": evict_streaming,
                        "BLOCK_R": block_r,
                        "BLOCK_D": block_d,
                        "HAS_ARANGE_POS": has_arange_pos,
                    },
                )
    return (
        out,
        x,
        norm_buf,
        scale_c,
        pos,
        batch,
        seq_len,
        pos_b_stride,
        pos_s_stride,
        has_log_scale,
        has_arange_pos,
        has_multi_batch,
        block_d,
        block_r,
        block_h,
    )


class _FusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        threshold: float,
        alpha: float,
        n_floor: float,
        transpose_out: bool,
        position_is_arange: bool,
    ) -> torch.Tensor:
        has_scale = scale is not None
        has_log_scale = position_ids is not None
        from_out = (
            (not has_scale or not ctx.needs_input_grad[1]) and (not has_log_scale or alpha >= 0.0) and threshold > 0
        )
        save_norm = from_out and ctx.needs_input_grad[0]
        (
            out,
            x,
            norm_buf,
            scale_c,
            pos,
            batch,
            seq_len,
            pos_b_stride,
            pos_s_stride,
            has_log_scale,
            has_arange_pos,
            has_multi_batch,
            block_d,
            block_r,
            block_h,
        ) = _launch_l2_clip_fwd(
            hidden_states,
            scale,
            position_ids,
            threshold,
            alpha,
            n_floor,
            transpose_out,
            save_norm=save_norm,
            position_is_arange=position_is_arange,
        )
        if save_norm:
            ctx.save_for_backward(out, norm_buf, scale_c, pos)
        else:
            ctx.save_for_backward(x, None, scale_c, pos)
        ctx.from_out = save_norm
        ctx.x_shape = x.shape
        ctx.orig_shape = hidden_states.shape
        ctx.batch = batch
        ctx.seq_len = seq_len
        ctx.pos_b_stride = pos_b_stride
        ctx.pos_s_stride = pos_s_stride
        ctx.threshold = threshold
        ctx.alpha = alpha
        ctx.n_floor = n_floor
        ctx.has_log_scale = has_log_scale
        ctx.has_arange_pos = has_arange_pos
        ctx.has_multi_batch = has_multi_batch
        ctx.transpose_out = transpose_out
        ctx.block_d = block_d
        ctx.block_r = block_r
        ctx.block_h = block_h
        return out if transpose_out else out.view(hidden_states.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x_or_out, norm_buf, scale_c, pos = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_s = scale_c is not None and ctx.needs_input_grad[1]
        if not (need_x or need_s):
            return None, None, None, None, None, None, None, None
        n_tokens, num_heads, dim = ctx.x_shape
        has_scale = scale_c is not None
        has_log_scale = ctx.has_log_scale
        has_arange_pos = ctx.has_arange_pos
        transpose_out = ctx.transpose_out
        from_out = ctx.from_out
        block_h = ctx.block_h
        dy = grad_output.contiguous() if transpose_out else grad_output.contiguous().view(n_tokens, num_heads, dim)
        dx = torch.empty((n_tokens, num_heads, dim), device=x_or_out.device, dtype=x_or_out.dtype) if need_x else None
        if block_h > 1:
            num_t_blocks = triton.cdiv(ctx.seq_len, ctx.block_r) if ctx.seq_len > 0 else 0
            ds_part = (
                torch.empty((ctx.batch * num_t_blocks, num_heads, dim), dtype=torch.float32, device=x_or_out.device)
                if need_s and not from_out and ctx.batch > 0 and num_t_blocks > 0 and num_heads > 0
                else None
            )
        else:
            num_blocks = triton.cdiv(n_tokens, ctx.block_r) if n_tokens > 0 else 0
            ds_part = (
                torch.empty((num_blocks, num_heads, dim), dtype=torch.float32, device=x_or_out.device)
                if need_s and not from_out and num_blocks > 0 and num_heads > 0
                else None
            )
        if n_tokens > 0 and num_heads > 0 and dim > 0:
            norm_arg = norm_buf if from_out else x_or_out
            scale_arg = scale_c if has_scale else x_or_out
            pos_arg = pos if (has_log_scale and not has_arange_pos) else x_or_out
            dx_arg = dx if dx is not None else dy
            ds_arg = ds_part if ds_part is not None else dy
            dev_idx = x_or_out.device.index if x_or_out.device.type == "cuda" else -1
            if block_h > 1:
                gx = num_heads // block_h
                align_or = (
                    (
                        x_or_out.data_ptr()
                        | norm_arg.data_ptr()
                        | scale_arg.data_ptr()
                        | pos_arg.data_ptr()
                        | dy.data_ptr()
                        | dx_arg.data_ptr()
                        | ds_arg.data_ptr()
                    )
                    & 15
                ) | ((ctx.batch | ctx.seq_len | num_heads | ctx.pos_b_stride | ctx.pos_s_stride) >> 31)
                key = (
                    _l2_clip_multihead_bwd_kernel,
                    dev_idx,
                    x_or_out.dtype,
                    norm_arg.dtype,
                    scale_arg.dtype,
                    pos_arg.dtype,
                    dy.dtype,
                    dx_arg.dtype,
                    ds_arg.dtype,
                    has_scale,
                    has_log_scale,
                    has_arange_pos,
                    transpose_out,
                    from_out,
                    need_x,
                    need_s and not from_out,
                    ctx.block_r,
                    block_h,
                    dim,
                )
                args = (
                    x_or_out,
                    norm_arg,
                    scale_arg,
                    pos_arg,
                    dy,
                    dx_arg,
                    ds_arg,
                    ctx.seq_len,
                    num_heads,
                    ctx.pos_b_stride,
                    ctx.pos_s_stride,
                    ctx.threshold,
                    ctx.alpha,
                    ctx.n_floor,
                )
                if not try_direct_launch(
                    _l2_clip_multihead_bwd_kernel, gx, num_t_blocks, ctx.batch, key, dev_idx, align_or, args
                ):
                    launch_triton_kernel(
                        _l2_clip_multihead_bwd_kernel,
                        (gx, num_t_blocks, ctx.batch),
                        key,
                        dev_idx,
                        align_or,
                        args,
                        {
                            "HAS_SCALE": has_scale,
                            "HAS_LOG_SCALE": has_log_scale,
                            "HAS_ARANGE_POS": has_arange_pos,
                            "TRANSPOSE_OUT": transpose_out,
                            "FROM_OUT": from_out,
                            "WRITE_X": need_x,
                            "WRITE_SCALE": need_s and not from_out,
                            "BLOCK_R": ctx.block_r,
                            "BLOCK_H": block_h,
                            "DIM": dim,
                        },
                    )
            else:
                bwd_warps = 8 if ctx.block_d >= 128 else 4
                evict_streaming = dim * x_or_out.element_size() >= 128
                align_or = (
                    (
                        (
                            x_or_out.data_ptr()
                            | norm_arg.data_ptr()
                            | scale_arg.data_ptr()
                            | pos_arg.data_ptr()
                            | dy.data_ptr()
                            | dx_arg.data_ptr()
                            | ds_arg.data_ptr()
                        )
                        & 15
                    )
                    | int(dim == 1)
                    | ((n_tokens | ctx.seq_len | num_heads | dim | ctx.pos_b_stride | ctx.pos_s_stride) >> 31)
                )
                key = (
                    _l2_clip_bwd_kernel,
                    dev_idx,
                    x_or_out.dtype,
                    norm_arg.dtype,
                    scale_arg.dtype,
                    pos_arg.dtype,
                    dy.dtype,
                    dx_arg.dtype,
                    ds_arg.dtype,
                    (dim & 15) == 0,
                    has_scale,
                    has_log_scale,
                    has_arange_pos,
                    ctx.has_multi_batch,
                    transpose_out,
                    from_out,
                    need_x,
                    need_s and not from_out,
                    dim == ctx.block_d,
                    evict_streaming,
                    ctx.block_r,
                    ctx.block_d,
                    bwd_warps,
                )
                args = (
                    x_or_out,
                    norm_arg,
                    scale_arg,
                    pos_arg,
                    dy,
                    dx_arg,
                    ds_arg,
                    n_tokens,
                    ctx.seq_len,
                    num_heads,
                    dim,
                    ctx.pos_b_stride,
                    ctx.pos_s_stride,
                    ctx.threshold,
                    ctx.alpha,
                    ctx.n_floor,
                )
                if not try_direct_launch(_l2_clip_bwd_kernel, num_heads, num_blocks, 1, key, dev_idx, align_or, args):
                    launch_triton_kernel(
                        _l2_clip_bwd_kernel,
                        (num_heads, num_blocks),
                        key,
                        dev_idx,
                        align_or,
                        args,
                        {
                            "HAS_SCALE": has_scale,
                            "HAS_LOG_SCALE": has_log_scale,
                            "HAS_MULTI_BATCH": ctx.has_multi_batch,
                            "TRANSPOSE_OUT": transpose_out,
                            "FROM_OUT": from_out,
                            "WRITE_X": need_x,
                            "WRITE_SCALE": need_s and not from_out,
                            "EVEN_D": dim == ctx.block_d,
                            "EVICT_STREAMING": evict_streaming,
                            "BLOCK_R": ctx.block_r,
                            "BLOCK_D": ctx.block_d,
                            "HAS_ARANGE_POS": has_arange_pos,
                            "num_warps": bwd_warps,
                        },
                    )
        ds = None
        if need_s:
            ds = torch.zeros_like(scale_c) if ds_part is None else ds_part.sum(dim=0).to(scale_c.dtype)
        return None if dx is None else dx.view(ctx.orig_shape), ds, None, None, None, None, None, None


class _ReplayFusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        saved_out: torch.Tensor,
        saved_norm: torch.Tensor,
        meta: tuple,
    ) -> torch.Tensor:
        (
            x_shape,
            orig_shape,
            batch,
            seq_len,
            _pos_b_stride,
            _pos_s_stride,
            threshold,
            alpha,
            n_floor,
            has_log_scale,
            has_arange_pos,
            has_multi_batch,
            transpose_out,
            block_d,
            block_r,
            block_h,
        ) = meta
        if scale is not None and ctx.needs_input_grad[1]:
            raise ValueError("replay_fused_l2_clip requires frozen scale")
        if has_log_scale and not has_arange_pos and position_ids is None:
            raise ValueError("replay_fused_l2_clip requires position_ids when has_log_scale is True")
        scale_c = scale.contiguous() if scale is not None else None
        if has_log_scale and not has_arange_pos and position_ids is not None:
            pos = position_ids.contiguous()
            pos_b_stride = pos.stride(0) if pos.shape[0] > 1 else 0
            pos_s_stride = pos.stride(1)
        else:
            pos = None
            pos_b_stride = 0
            pos_s_stride = 0
        out_for_bwd = saved_out if transpose_out else saved_out.view(x_shape)
        ctx.save_for_backward(out_for_bwd, saved_norm, scale_c, pos)
        ctx.from_out = True
        ctx.x_shape = x_shape
        ctx.orig_shape = orig_shape
        ctx.batch = batch
        ctx.seq_len = seq_len
        ctx.pos_b_stride = pos_b_stride
        ctx.pos_s_stride = pos_s_stride
        ctx.threshold = threshold
        ctx.alpha = alpha
        ctx.n_floor = n_floor
        ctx.has_log_scale = has_log_scale
        ctx.has_arange_pos = has_arange_pos
        ctx.has_multi_batch = has_multi_batch
        ctx.transpose_out = transpose_out
        ctx.block_d = block_d
        ctx.block_r = block_r
        ctx.block_h = block_h
        out_view = saved_out.detach()
        return out_view.view_as(out_view) if transpose_out else out_view.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        dx, ds, *_ = _FusedL2Clip.backward(ctx, grad_output)
        return dx, ds, None, None, None, None


def supports_fused_inkling2_norm(hidden_states: torch.Tensor, *extra: torch.Tensor | None) -> bool:
    """Whether Inkling 2's fused norm/L2-clip kernels take ``hidden_states`` and optional ``scale``/``position_ids``."""
    if (
        hidden_states.device.type != "cuda"
        or hidden_states.dtype not in _SUPPORTED_DTYPES
        or hidden_states.ndim < 2
        or hidden_states.shape[-1] == 0
        or hidden_states.shape[-1] > _MAX_HEAD_DIM
    ):
        return False
    for tensor in extra:
        if tensor is None:
            continue
        if tensor.device != hidden_states.device:
            return False
        if tensor.is_floating_point() and tensor.dtype not in _SUPPORTED_DTYPES:
            return False
    return True


def fused_unweighted_rms_norm(hidden_states: torch.Tensor, eps: float) -> torch.Tensor:
    """``(x.float() * rsqrt(x.float().square().mean(-1, keepdim=True) + eps)).to(x.dtype)`` in one fused pass."""
    if not torch.is_grad_enabled() or not hidden_states.requires_grad:
        return _launch_unweighted_rms_norm_fwd(hidden_states, float(eps), save_inv_rms=False)[0].view(
            hidden_states.shape
        )
    return _FusedUnweightedRMSNorm.apply(hidden_states, float(eps))


def fused_l2_clip(
    hidden_states: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
    *,
    transpose_out: bool = False,
    position_is_arange: bool = False,
    norm_slot: list[tuple[torch.Tensor, tuple] | None] | None = None,
) -> torch.Tensor:
    """Fused ``L2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip`` in fp32, returned in ``hidden_states.dtype`` (in
    ``[B, H, L, D]`` layout when ``transpose_out=True``)."""
    th, al, nf = float(threshold), float(log_scaling_alpha), float(log_scaling_n_floor)
    if not torch.is_grad_enabled() or not (hidden_states.requires_grad or (scale is not None and scale.requires_grad)):
        save_norm = (
            norm_slot is not None
            and not torch.is_grad_enabled()
            and (scale is None or not scale.requires_grad)
            and (position_ids is None or al >= 0.0)
            and th > 0.0
        )
        (
            out,
            x,
            norm_buf,
            _scale_c,
            _pos,
            batch,
            seq_len,
            pos_b_stride,
            pos_s_stride,
            has_log_scale,
            has_arange_pos,
            has_multi_batch,
            block_d,
            block_r,
            block_h,
        ) = _launch_l2_clip_fwd(
            hidden_states,
            scale,
            position_ids,
            th,
            al,
            nf,
            transpose_out,
            save_norm=save_norm,
            position_is_arange=position_is_arange,
        )
        if save_norm and norm_slot is not None:
            norm_slot[0] = (
                norm_buf.detach(),
                (
                    x.shape,
                    hidden_states.shape,
                    batch,
                    seq_len,
                    pos_b_stride,
                    pos_s_stride,
                    th,
                    al,
                    nf,
                    has_log_scale,
                    has_arange_pos,
                    has_multi_batch,
                    transpose_out,
                    block_d,
                    block_r,
                    block_h,
                ),
            )
        return out if transpose_out else out.view(hidden_states.shape)
    return _FusedL2Clip.apply(hidden_states, scale, position_ids, th, al, nf, transpose_out, position_is_arange)


def replay_fused_l2_clip(
    hidden_states: torch.Tensor,
    saved_out: torch.Tensor,
    saved_norm: torch.Tensor,
    meta: tuple,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-launch Pass-2 replay of :func:`fused_l2_clip` reusing Pass-1 ``saved_out`` and ``saved_norm``."""
    if scale is not None and scale.requires_grad:
        raise ValueError("replay_fused_l2_clip requires frozen scale")
    if meta[9] and not meta[10] and position_ids is None:
        raise ValueError("replay_fused_l2_clip requires position_ids when has_log_scale is True")
    transpose_out = bool(meta[12])
    if not torch.is_grad_enabled() or not hidden_states.requires_grad:
        out_view = saved_out.detach()
        return out_view.view_as(out_view) if transpose_out else out_view.view(hidden_states.shape)
    return _ReplayFusedL2Clip.apply(hidden_states, scale, position_ids, saved_out, saved_norm, meta)


def warm_inkling2_norm_kernels(
    device: torch.device,
    dtype: torch.dtype,
    head_dims: set[int],
    scale_dtypes: set[torch.dtype],
) -> None:
    """Precompile Inkling 2's unweighted RMSNorm and L2-clip kernels for the model's ``head_dims`` at load."""
    if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return
    warmed_keys: set[tuple[int, bool, bool, bool, bool]] = set()
    with torch.enable_grad():
        for dim in sorted(head_dims):
            if dim <= 0 or dim > _MAX_HEAD_DIM:
                continue
            block_d = triton.next_power_of_2(max(dim, 16))
            key = (block_d, dim == block_d, dim % 16 == 0, dim == 1, dim * dtype.itemsize >= 128)
            if key in warmed_keys:
                continue
            warmed_keys.add(key)
            for batch_sz in (1, 2):
                x = torch.zeros((batch_sz, 2, 1, dim), device=device, dtype=dtype, requires_grad=True)
                pos = torch.arange(2, device=device).unsqueeze(0).expand(batch_sz, -1).contiguous()
                if batch_sz == 1:
                    torch.autograd.grad(fused_unweighted_rms_norm(x, 1e-6).sum(), x)
                    torch.autograd.grad(fused_l2_clip(x, 10.0).sum(), x)
                    with torch.no_grad():
                        fused_unweighted_rms_norm(x, 1e-6)
                        fused_l2_clip(x, 10.0)
                torch.autograd.grad(fused_l2_clip(x, 10.0, transpose_out=True).sum(), x)
                with torch.no_grad():
                    fused_l2_clip(x, 10.0, transpose_out=True)
                for s_dtype in sorted(scale_dtypes, key=str):
                    if s_dtype not in _SUPPORTED_DTYPES:
                        continue
                    for req_s in (False, True):
                        s = torch.ones((1, dim), device=device, dtype=s_dtype, requires_grad=req_s)
                        targets = (x, s) if req_s else (x,)
                        if batch_sz == 1:
                            torch.autograd.grad(fused_l2_clip(x, 10.0, s).sum(), targets)
                        torch.autograd.grad(fused_l2_clip(x, 10.0, s, transpose_out=True).sum(), targets)
                        for pos_arange in (False, True):
                            torch.autograd.grad(
                                fused_l2_clip(x, 10.0, s, pos, 0.1, 128.0, position_is_arange=pos_arange).sum(),
                                targets,
                            )
                            torch.autograd.grad(
                                fused_l2_clip(
                                    x, 10.0, s, pos, 0.1, 128.0, transpose_out=True, position_is_arange=pos_arange
                                ).sum(),
                                targets,
                            )
                    s0 = torch.ones((1, dim), device=device, dtype=s_dtype)
                    with torch.no_grad():
                        if batch_sz == 1:
                            fused_l2_clip(x, 10.0, s0)
                        fused_l2_clip(x, 10.0, s0, transpose_out=True)
                        for pos_arange in (False, True):
                            fused_l2_clip(x, 10.0, s0, pos, 0.1, 128.0, position_is_arange=pos_arange)
                            fused_l2_clip(
                                x, 10.0, s0, pos, 0.1, 128.0, transpose_out=True, position_is_arange=pos_arange
                            )
            # Warm the multi-head coalesced kernel once per narrow dim (3D grid handles all batch sizes).
            mh_h = _resolve_l2_clip_multihead_block_h(dim, 128 // dim if dim in (16, 32) else 1, dtype.itemsize)
            if mh_h > 1:
                x_mh = torch.zeros((1, 2, mh_h, dim), device=device, dtype=dtype, requires_grad=True)
                pos_mh = torch.arange(2, device=device).unsqueeze(0).contiguous()
                torch.autograd.grad(fused_l2_clip(x_mh, 10.0, transpose_out=True).sum(), x_mh)
                with torch.no_grad():
                    fused_l2_clip(x_mh, 10.0, transpose_out=True)
                for s_dtype in sorted(scale_dtypes, key=str):
                    if s_dtype not in _SUPPORTED_DTYPES:
                        continue
                    for req_s in (False, True):
                        s_mh = torch.ones((mh_h, dim), device=device, dtype=s_dtype, requires_grad=req_s)
                        targets_mh = (x_mh, s_mh) if req_s else (x_mh,)
                        for transpose_out in (False, True):
                            torch.autograd.grad(
                                fused_l2_clip(x_mh, 10.0, s_mh, transpose_out=transpose_out).sum(), targets_mh
                            )
                            for pos_arange in (False, True):
                                torch.autograd.grad(
                                    fused_l2_clip(
                                        x_mh,
                                        10.0,
                                        s_mh,
                                        pos_mh,
                                        0.1,
                                        128.0,
                                        transpose_out=transpose_out,
                                        position_is_arange=pos_arange,
                                    ).sum(),
                                    targets_mh,
                                )
                    s0_mh = torch.ones((mh_h, dim), device=device, dtype=s_dtype)
                    with torch.no_grad():
                        for transpose_out in (False, True):
                            fused_l2_clip(x_mh, 10.0, s0_mh, transpose_out=transpose_out)
                            for pos_arange in (False, True):
                                fused_l2_clip(
                                    x_mh,
                                    10.0,
                                    s0_mh,
                                    pos_mh,
                                    0.1,
                                    128.0,
                                    transpose_out=transpose_out,
                                    position_is_arange=pos_arange,
                                )
