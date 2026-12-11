"""Triton kernels for Muse Glimmer: fused ``(1 + w)`` centered sandwich RMSNorm + residual-add blocks (single-pass
register-resident up to H=8192, covering Muse Glimmer's H=6656) and fused logit scale + softcap for full-logits
GRPO/eval forwards. Every kernel is deterministic (atomic-free) with dynamic row counts unspecialized."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.rms_norm import reduce_dw_part
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

MAX_SINGLE_PASS_NORM = 8192
MAX_SWIGLU_LORA_RANK = 128
SWIGLU_LORA_K_ALIGN = 64
_MAX_WEIGHT_GRAD_BLOCKS = 256
_NORM_ROWS_PER_CTA = 4
_SPLIT3_BLOCK_0 = 4096
_SPLIT3_BLOCK_1 = 2048
_SPLIT3_BLOCK_2 = 512
_SPLIT3_HIDDEN = _SPLIT3_BLOCK_0 + _SPLIT3_BLOCK_1 + _SPLIT3_BLOCK_2
_SPLIT3_NUM_WARPS = 16
_SOFTCAP_BLOCK = 4096
_SCATTER_ROWS_BLOCK = 4096
# Verified against upstream MuseGlimmerTextCenteredRMSNorm: `output * (1.0 + self.weight.float())`.
_CENTERED_ADD_IN_WEIGHT_DTYPE = False


def _is_glimmer_split3(hidden: int) -> bool:
    return hidden == _SPLIT3_HIDDEN


def _norm_launch(hidden: int) -> tuple[int, bool, int]:
    """``(block, even_h, num_warps)`` for single-pass register-resident row norms (``hidden <= 8192``)."""
    block = triton.next_power_of_2(hidden)
    num_warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
    return block, hidden == block, num_warps


def _rotated_for_local_rank(items: list) -> list:
    """Rotate warm-up units by ``LOCAL_RANK`` so ranks sharing ``TRITON_CACHE_DIR`` compile distinct kernels in
    parallel."""
    if len(items) <= 1:
        return items
    try:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    except ValueError:
        local_rank = 0
    try:
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
    except ValueError:
        local_world = 0
    if local_world <= 1:
        return items
    shift = ((local_rank % local_world) * len(items)) // local_world
    return items[shift:] + items[:shift]


@triton.jit
def _load_centered_scale(
    weight_ptr,
    cols,
    mask,
    EVEN_H: tl.constexpr,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr,
):
    w = tl.load(weight_ptr + cols) if EVEN_H else tl.load(weight_ptr + cols, mask=mask, other=0.0)
    if ADD_IN_WEIGHT_DTYPE:
        one = tl.full([], 1.0, weight_ptr.dtype.element_ty)
        return (one + w).to(tl.float32)
    return 1.0 + w.to(tl.float32)


@triton.jit
def _fast_tanh(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [x.to(tl.float32)], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _centered_norm_res_add_fwd_kernel(
    res_ptr,
    x_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    inv_hidden,
    eps,
    rows_per_cta,
    WRITE_RSTD: tl.constexpr,
    EVEN_H: tl.constexpr,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_cta
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    s = _load_centered_scale(w_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
    out_dtype = out_ptr.dtype.element_ty
    for row in range(row_start, row_end):
        row_base = row * hidden
        if EVEN_H:
            res = tl.load(res_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
            x = tl.load(x_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            res = tl.load(res_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_hidden + eps)
        if WRITE_RSTD:
            tl.store(rstd_ptr + row, rstd, eviction_policy="evict_first")
        normed = (x * rstd * s).to(out_dtype).to(tl.float32)
        out = (res + normed).to(out_dtype)
        if EVEN_H:
            tl.store(out_ptr + row_base + cols, out, eviction_policy="evict_first")
        else:
            tl.store(out_ptr + row_base + cols, out, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "rows_per_block"])
def _centered_norm_res_add_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_part_ptr,
    n_rows,
    hidden,
    inv_hidden,
    rows_per_block,
    WRITE_X: tl.constexpr,
    WRITE_W: tl.constexpr,
    EVEN_H: tl.constexpr,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    s = _load_centered_scale(w_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
    if WRITE_W:
        row_start = pid * rows_per_block
        row_end = tl.minimum(row_start + rows_per_block, n_rows)
        dw_acc = tl.zeros([BLOCK], dtype=tl.float32)
        dx_dtype = dx_ptr.dtype.element_ty
        for row in range(row_start, row_end):
            row_base = row * hidden
            if EVEN_H:
                dy = tl.load(dy_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
                x = tl.load(x_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
            else:
                dy = tl.load(dy_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
            dw_acc += dy * (x * rstd)
            if WRITE_X:
                dys = dy * s
                c = tl.sum(dys * x, axis=0) * inv_hidden * rstd * rstd
                dx = ((dys - x * c) * rstd).to(dx_dtype)
                if EVEN_H:
                    tl.store(dx_ptr + row_base + cols, dx, eviction_policy="evict_first")
                else:
                    tl.store(dx_ptr + row_base + cols, dx, mask=mask, eviction_policy="evict_first")
        if EVEN_H:
            tl.store(dw_part_ptr + pid * hidden + cols, dw_acc, eviction_policy="evict_first")
        else:
            tl.store(dw_part_ptr + pid * hidden + cols, dw_acc, mask=mask, eviction_policy="evict_first")
        return

    if not WRITE_X:
        return
    row_start = pid * rows_per_block
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_block, n_rows)
    dx_dtype = dx_ptr.dtype.element_ty
    for row in range(row_start, row_end):
        row_base = row * hidden
        if EVEN_H:
            dy = tl.load(dy_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
            x = tl.load(x_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            dy = tl.load(dy_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
        dys = dy * s
        c = tl.sum(dys * x, axis=0) * inv_hidden * rstd * rstd
        dx = ((dys - x * c) * rstd).to(dx_dtype)
        if EVEN_H:
            tl.store(dx_ptr + row_base + cols, dx, eviction_policy="evict_first")
        else:
            tl.store(dx_ptr + row_base + cols, dx, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _centered_norm_res_add_centered_norm_fwd_kernel(
    res_ptr,
    x_ptr,
    w1_ptr,
    w2_ptr,
    res_out_ptr,
    norm_out_ptr,
    rstd1_ptr,
    rstd2_ptr,
    n_rows,
    hidden,
    inv_hidden,
    eps1,
    eps2,
    rows_per_cta,
    WRITE_RSTD: tl.constexpr,
    EVEN_H: tl.constexpr,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_cta
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    s1 = _load_centered_scale(w1_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
    s2 = _load_centered_scale(w2_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
    out_dtype = res_out_ptr.dtype.element_ty
    for row in range(row_start, row_end):
        row_base = row * hidden
        if EVEN_H:
            res = tl.load(res_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
            x = tl.load(x_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            res = tl.load(res_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd1 = tl.rsqrt(tl.sum(x * x, axis=0) * inv_hidden + eps1)
        norm1 = (x * rstd1 * s1).to(out_dtype).to(tl.float32)
        res_out = (res + norm1).to(out_dtype)
        res_f = res_out.to(tl.float32)
        rstd2 = tl.rsqrt(tl.sum(res_f * res_f, axis=0) * inv_hidden + eps2)
        norm2 = (res_f * rstd2 * s2).to(out_dtype)
        if WRITE_RSTD:
            tl.store(rstd1_ptr + row, rstd1, eviction_policy="evict_first")
            tl.store(rstd2_ptr + row, rstd2, eviction_policy="evict_first")
        if EVEN_H:
            tl.store(res_out_ptr + row_base + cols, res_out, eviction_policy="evict_first")
            tl.store(norm_out_ptr + row_base + cols, norm2, eviction_policy="evict_first")
        else:
            tl.store(res_out_ptr + row_base + cols, res_out, mask=mask, eviction_policy="evict_first")
            tl.store(norm_out_ptr + row_base + cols, norm2, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "rows_per_block"])
def _centered_norm_res_add_centered_norm_bwd_kernel(
    dres_out_ptr,
    dnorm_out_ptr,
    x_ptr,
    res_out_ptr,
    w1_ptr,
    w2_ptr,
    rstd1_ptr,
    rstd2_ptr,
    dres_ptr,
    dx_ptr,
    dw1_part_ptr,
    dw2_part_ptr,
    n_rows,
    hidden,
    inv_hidden,
    rows_per_block,
    HAS_DRES_OUT: tl.constexpr,
    HAS_DNORM_OUT: tl.constexpr,
    WRITE_RES: tl.constexpr,
    WRITE_X: tl.constexpr,
    WRITE_W1: tl.constexpr,
    WRITE_W2: tl.constexpr,
    EVEN_H: tl.constexpr,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    s1 = _load_centered_scale(w1_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
    s2 = _load_centered_scale(w2_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
    dres_dtype = dres_ptr.dtype.element_ty
    dx_dtype = dx_ptr.dtype.element_ty

    if WRITE_W1 or WRITE_W2:
        row_start = pid * rows_per_block
        row_end = tl.minimum(row_start + rows_per_block, n_rows)
        dw1_acc = tl.zeros([BLOCK], dtype=tl.float32)
        dw2_acc = tl.zeros([BLOCK], dtype=tl.float32)
        for row in range(row_start, row_end):
            row_base = row * hidden
            if EVEN_H:
                x = tl.load(x_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
                res_f = tl.load(res_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
                dres_o = (
                    tl.load(dres_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
                    if HAS_DRES_OUT
                    else tl.zeros([BLOCK], dtype=tl.float32)
                )
                dnorm_o = (
                    tl.load(dnorm_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
                    if HAS_DNORM_OUT
                    else tl.zeros([BLOCK], dtype=tl.float32)
                )
            else:
                x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                res_f = tl.load(res_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                dres_o = (
                    tl.load(dres_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    if HAS_DRES_OUT
                    else tl.zeros([BLOCK], dtype=tl.float32)
                )
                dnorm_o = (
                    tl.load(dnorm_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    if HAS_DNORM_OUT
                    else tl.zeros([BLOCK], dtype=tl.float32)
                )
            rstd1 = tl.load(rstd1_ptr + row, eviction_policy="evict_first")
            rstd2 = tl.load(rstd2_ptr + row, eviction_policy="evict_first")
            if HAS_DNORM_OUT:
                if WRITE_W2:
                    dw2_acc += dnorm_o * (res_f * rstd2)
                g2s2 = dnorm_o * s2
                c2 = tl.sum(g2s2 * res_f, axis=0) * inv_hidden * rstd2 * rstd2
                d_res_total = dres_o + (g2s2 - res_f * c2) * rstd2
            else:
                d_res_total = dres_o
            if WRITE_RES:
                if EVEN_H:
                    tl.store(dres_ptr + row_base + cols, d_res_total.to(dres_dtype), eviction_policy="evict_first")
                else:
                    tl.store(
                        dres_ptr + row_base + cols,
                        d_res_total.to(dres_dtype),
                        mask=mask,
                        eviction_policy="evict_first",
                    )
            if WRITE_W1:
                dw1_acc += d_res_total * (x * rstd1)
            if WRITE_X:
                g1s1 = d_res_total * s1
                c1 = tl.sum(g1s1 * x, axis=0) * inv_hidden * rstd1 * rstd1
                dx = ((g1s1 - x * c1) * rstd1).to(dx_dtype)
                if EVEN_H:
                    tl.store(dx_ptr + row_base + cols, dx, eviction_policy="evict_first")
                else:
                    tl.store(dx_ptr + row_base + cols, dx, mask=mask, eviction_policy="evict_first")
        if WRITE_W1:
            if EVEN_H:
                tl.store(dw1_part_ptr + pid * hidden + cols, dw1_acc, eviction_policy="evict_first")
            else:
                tl.store(dw1_part_ptr + pid * hidden + cols, dw1_acc, mask=mask, eviction_policy="evict_first")
        if WRITE_W2:
            if EVEN_H:
                tl.store(dw2_part_ptr + pid * hidden + cols, dw2_acc, eviction_policy="evict_first")
            else:
                tl.store(dw2_part_ptr + pid * hidden + cols, dw2_acc, mask=mask, eviction_policy="evict_first")
        return

    row_start = pid * rows_per_block
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_block, n_rows)
    for row in range(row_start, row_end):
        row_base = row * hidden
        if EVEN_H:
            x = tl.load(x_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
            res_f = tl.load(res_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
            dres_o = (
                tl.load(dres_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
                if HAS_DRES_OUT
                else tl.zeros([BLOCK], dtype=tl.float32)
            )
            dnorm_o = (
                tl.load(dnorm_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
                if HAS_DNORM_OUT
                else tl.zeros([BLOCK], dtype=tl.float32)
            )
        else:
            x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            res_f = tl.load(res_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dres_o = (
                tl.load(dres_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                if HAS_DRES_OUT
                else tl.zeros([BLOCK], dtype=tl.float32)
            )
            dnorm_o = (
                tl.load(dnorm_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                if HAS_DNORM_OUT
                else tl.zeros([BLOCK], dtype=tl.float32)
            )
        rstd1 = tl.load(rstd1_ptr + row, eviction_policy="evict_first")
        rstd2 = tl.load(rstd2_ptr + row, eviction_policy="evict_first")
        if HAS_DNORM_OUT:
            g2s2 = dnorm_o * s2
            c2 = tl.sum(g2s2 * res_f, axis=0) * inv_hidden * rstd2 * rstd2
            d_res_total = dres_o + (g2s2 - res_f * c2) * rstd2
        else:
            d_res_total = dres_o
        if WRITE_RES:
            if EVEN_H:
                tl.store(dres_ptr + row_base + cols, d_res_total.to(dres_dtype), eviction_policy="evict_first")
            else:
                tl.store(
                    dres_ptr + row_base + cols, d_res_total.to(dres_dtype), mask=mask, eviction_policy="evict_first"
                )
        if WRITE_X:
            g1s1 = d_res_total * s1
            c1 = tl.sum(g1s1 * x, axis=0) * inv_hidden * rstd1 * rstd1
            dx = ((g1s1 - x * c1) * rstd1).to(dx_dtype)
            if EVEN_H:
                tl.store(dx_ptr + row_base + cols, dx, eviction_policy="evict_first")
            else:
                tl.store(dx_ptr + row_base + cols, dx, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _centered_norm_res_add_split3_fwd_kernel(
    res_ptr,
    x_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    inv_hidden,
    eps,
    rows_per_cta,
    WRITE_RSTD: tl.constexpr,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
    BLOCK_2: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_cta
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    c0 = tl.arange(0, BLOCK_0)
    c1 = BLOCK_0 + tl.arange(0, BLOCK_1)
    c2 = BLOCK_0 + BLOCK_1 + tl.arange(0, BLOCK_2)
    s0 = _load_centered_scale(w_ptr, c0, None, True, ADD_IN_WEIGHT_DTYPE)
    s1 = _load_centered_scale(w_ptr, c1, None, True, ADD_IN_WEIGHT_DTYPE)
    s2 = _load_centered_scale(w_ptr, c2, None, True, ADD_IN_WEIGHT_DTYPE)
    out_dtype = out_ptr.dtype.element_ty
    for row in range(row_start, row_end):
        row_base = row * hidden
        r0 = tl.load(res_ptr + row_base + c0, eviction_policy="evict_first").to(tl.float32)
        r1 = tl.load(res_ptr + row_base + c1, eviction_policy="evict_first").to(tl.float32)
        r2 = tl.load(res_ptr + row_base + c2, eviction_policy="evict_first").to(tl.float32)
        x0 = tl.load(x_ptr + row_base + c0, eviction_policy="evict_first").to(tl.float32)
        x1 = tl.load(x_ptr + row_base + c1, eviction_policy="evict_first").to(tl.float32)
        x2 = tl.load(x_ptr + row_base + c2, eviction_policy="evict_first").to(tl.float32)
        sum_sq = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
        rstd = tl.rsqrt(sum_sq * inv_hidden + eps)
        if WRITE_RSTD:
            tl.store(rstd_ptr + row, rstd, eviction_policy="evict_first")
        tl.store(
            out_ptr + row_base + c0,
            (r0 + (x0 * rstd * s0).to(out_dtype).to(tl.float32)).to(out_dtype),
            eviction_policy="evict_first",
        )
        tl.store(
            out_ptr + row_base + c1,
            (r1 + (x1 * rstd * s1).to(out_dtype).to(tl.float32)).to(out_dtype),
            eviction_policy="evict_first",
        )
        tl.store(
            out_ptr + row_base + c2,
            (r2 + (x2 * rstd * s2).to(out_dtype).to(tl.float32)).to(out_dtype),
            eviction_policy="evict_first",
        )


@triton.jit(do_not_specialize=["n_rows", "rows_per_block"])
def _centered_norm_res_add_split3_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_part_ptr,
    n_rows,
    hidden,
    inv_hidden,
    rows_per_block,
    WRITE_X: tl.constexpr,
    WRITE_W: tl.constexpr,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
    BLOCK_2: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, BLOCK_0)
    c1 = BLOCK_0 + tl.arange(0, BLOCK_1)
    c2 = BLOCK_0 + BLOCK_1 + tl.arange(0, BLOCK_2)
    s0 = _load_centered_scale(w_ptr, c0, None, True, ADD_IN_WEIGHT_DTYPE)
    s1 = _load_centered_scale(w_ptr, c1, None, True, ADD_IN_WEIGHT_DTYPE)
    s2 = _load_centered_scale(w_ptr, c2, None, True, ADD_IN_WEIGHT_DTYPE)
    dx_dtype = dx_ptr.dtype.element_ty
    if WRITE_W:
        row_start = pid * rows_per_block
        row_end = tl.minimum(row_start + rows_per_block, n_rows)
        dw0 = tl.zeros([BLOCK_0], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_1], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_2], dtype=tl.float32)
        for row in range(row_start, row_end):
            row_base = row * hidden
            dy0 = tl.load(dy_ptr + row_base + c0, eviction_policy="evict_first").to(tl.float32)
            dy1 = tl.load(dy_ptr + row_base + c1, eviction_policy="evict_first").to(tl.float32)
            dy2 = tl.load(dy_ptr + row_base + c2, eviction_policy="evict_first").to(tl.float32)
            x0 = tl.load(x_ptr + row_base + c0, eviction_policy="evict_first").to(tl.float32)
            x1 = tl.load(x_ptr + row_base + c1, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(x_ptr + row_base + c2, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
            dw0 += dy0 * (x0 * rstd)
            dw1 += dy1 * (x1 * rstd)
            dw2 += dy2 * (x2 * rstd)
            if WRITE_X:
                dys0 = dy0 * s0
                dys1 = dy1 * s1
                dys2 = dy2 * s2
                dot = tl.sum(dys0 * x0, axis=0) + tl.sum(dys1 * x1, axis=0) + tl.sum(dys2 * x2, axis=0)
                c = dot * inv_hidden * rstd * rstd
                tl.store(dx_ptr + row_base + c0, ((dys0 - x0 * c) * rstd).to(dx_dtype), eviction_policy="evict_first")
                tl.store(dx_ptr + row_base + c1, ((dys1 - x1 * c) * rstd).to(dx_dtype), eviction_policy="evict_first")
                tl.store(dx_ptr + row_base + c2, ((dys2 - x2 * c) * rstd).to(dx_dtype), eviction_policy="evict_first")
        dw_base = pid * hidden
        tl.store(dw_part_ptr + dw_base + c0, dw0, eviction_policy="evict_first")
        tl.store(dw_part_ptr + dw_base + c1, dw1, eviction_policy="evict_first")
        tl.store(dw_part_ptr + dw_base + c2, dw2, eviction_policy="evict_first")
        return

    if not WRITE_X:
        return
    row_start = pid * rows_per_block
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_block, n_rows)
    for row in range(row_start, row_end):
        row_base = row * hidden
        dy0 = tl.load(dy_ptr + row_base + c0, eviction_policy="evict_first").to(tl.float32)
        dy1 = tl.load(dy_ptr + row_base + c1, eviction_policy="evict_first").to(tl.float32)
        dy2 = tl.load(dy_ptr + row_base + c2, eviction_policy="evict_first").to(tl.float32)
        x0 = tl.load(x_ptr + row_base + c0, eviction_policy="evict_first").to(tl.float32)
        x1 = tl.load(x_ptr + row_base + c1, eviction_policy="evict_first").to(tl.float32)
        x2 = tl.load(x_ptr + row_base + c2, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
        dys0 = dy0 * s0
        dys1 = dy1 * s1
        dys2 = dy2 * s2
        dot = tl.sum(dys0 * x0, axis=0) + tl.sum(dys1 * x1, axis=0) + tl.sum(dys2 * x2, axis=0)
        c = dot * inv_hidden * rstd * rstd
        tl.store(dx_ptr + row_base + c0, ((dys0 - x0 * c) * rstd).to(dx_dtype), eviction_policy="evict_first")
        tl.store(dx_ptr + row_base + c1, ((dys1 - x1 * c) * rstd).to(dx_dtype), eviction_policy="evict_first")
        tl.store(dx_ptr + row_base + c2, ((dys2 - x2 * c) * rstd).to(dx_dtype), eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _centered_norm_res_add_centered_norm_split3_fwd_kernel(
    res_ptr,
    x_ptr,
    w1_ptr,
    w2_ptr,
    res_out_ptr,
    norm_out_ptr,
    rstd1_ptr,
    rstd2_ptr,
    n_rows,
    hidden,
    inv_hidden,
    eps1,
    eps2,
    rows_per_cta,
    WRITE_RSTD: tl.constexpr,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
    BLOCK_2: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_cta
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    c0 = tl.arange(0, BLOCK_0)
    c1 = BLOCK_0 + tl.arange(0, BLOCK_1)
    c2 = BLOCK_0 + BLOCK_1 + tl.arange(0, BLOCK_2)
    s1_0 = _load_centered_scale(w1_ptr, c0, None, True, ADD_IN_WEIGHT_DTYPE)
    s1_1 = _load_centered_scale(w1_ptr, c1, None, True, ADD_IN_WEIGHT_DTYPE)
    s1_2 = _load_centered_scale(w1_ptr, c2, None, True, ADD_IN_WEIGHT_DTYPE)
    s2_0 = _load_centered_scale(w2_ptr, c0, None, True, ADD_IN_WEIGHT_DTYPE)
    s2_1 = _load_centered_scale(w2_ptr, c1, None, True, ADD_IN_WEIGHT_DTYPE)
    s2_2 = _load_centered_scale(w2_ptr, c2, None, True, ADD_IN_WEIGHT_DTYPE)
    out_dtype = res_out_ptr.dtype.element_ty
    for row in range(row_start, row_end):
        row_base = row * hidden
        r0 = tl.load(res_ptr + row_base + c0, eviction_policy="evict_first").to(tl.float32)
        r1 = tl.load(res_ptr + row_base + c1, eviction_policy="evict_first").to(tl.float32)
        r2 = tl.load(res_ptr + row_base + c2, eviction_policy="evict_first").to(tl.float32)
        x0 = tl.load(x_ptr + row_base + c0, eviction_policy="evict_first").to(tl.float32)
        x1 = tl.load(x_ptr + row_base + c1, eviction_policy="evict_first").to(tl.float32)
        x2 = tl.load(x_ptr + row_base + c2, eviction_policy="evict_first").to(tl.float32)
        sum1 = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
        rstd1 = tl.rsqrt(sum1 * inv_hidden + eps1)
        ro0 = (r0 + (x0 * rstd1 * s1_0).to(out_dtype).to(tl.float32)).to(out_dtype)
        ro1 = (r1 + (x1 * rstd1 * s1_1).to(out_dtype).to(tl.float32)).to(out_dtype)
        ro2 = (r2 + (x2 * rstd1 * s1_2).to(out_dtype).to(tl.float32)).to(out_dtype)
        rf0 = ro0.to(tl.float32)
        rf1 = ro1.to(tl.float32)
        rf2 = ro2.to(tl.float32)
        sum2 = tl.sum(rf0 * rf0, axis=0) + tl.sum(rf1 * rf1, axis=0) + tl.sum(rf2 * rf2, axis=0)
        rstd2 = tl.rsqrt(sum2 * inv_hidden + eps2)
        if WRITE_RSTD:
            tl.store(rstd1_ptr + row, rstd1, eviction_policy="evict_first")
            tl.store(rstd2_ptr + row, rstd2, eviction_policy="evict_first")
        tl.store(res_out_ptr + row_base + c0, ro0, eviction_policy="evict_first")
        tl.store(res_out_ptr + row_base + c1, ro1, eviction_policy="evict_first")
        tl.store(res_out_ptr + row_base + c2, ro2, eviction_policy="evict_first")
        tl.store(norm_out_ptr + row_base + c0, (rf0 * rstd2 * s2_0).to(out_dtype), eviction_policy="evict_first")
        tl.store(norm_out_ptr + row_base + c1, (rf1 * rstd2 * s2_1).to(out_dtype), eviction_policy="evict_first")
        tl.store(norm_out_ptr + row_base + c2, (rf2 * rstd2 * s2_2).to(out_dtype), eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "rows_per_block"])
def _centered_norm_res_add_centered_norm_split3_bwd_kernel(
    dres_out_ptr,
    dnorm_out_ptr,
    x_ptr,
    res_out_ptr,
    w1_ptr,
    w2_ptr,
    rstd1_ptr,
    rstd2_ptr,
    dres_ptr,
    dx_ptr,
    dw1_part_ptr,
    dw2_part_ptr,
    n_rows,
    hidden,
    inv_hidden,
    rows_per_block,
    HAS_DRES_OUT: tl.constexpr,
    HAS_DNORM_OUT: tl.constexpr,
    WRITE_RES: tl.constexpr,
    WRITE_X: tl.constexpr,
    WRITE_W1: tl.constexpr,
    WRITE_W2: tl.constexpr,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
    BLOCK_2: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_block
    if not (WRITE_W1 or WRITE_W2) and row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_block, n_rows)
    c0 = tl.arange(0, BLOCK_0)
    c1 = BLOCK_0 + tl.arange(0, BLOCK_1)
    c2 = BLOCK_0 + BLOCK_1 + tl.arange(0, BLOCK_2)
    if WRITE_X:
        s1_0 = _load_centered_scale(w1_ptr, c0, None, True, ADD_IN_WEIGHT_DTYPE)
        s1_1 = _load_centered_scale(w1_ptr, c1, None, True, ADD_IN_WEIGHT_DTYPE)
        s1_2 = _load_centered_scale(w1_ptr, c2, None, True, ADD_IN_WEIGHT_DTYPE)
    if HAS_DNORM_OUT:
        s2_0 = _load_centered_scale(w2_ptr, c0, None, True, ADD_IN_WEIGHT_DTYPE)
        s2_1 = _load_centered_scale(w2_ptr, c1, None, True, ADD_IN_WEIGHT_DTYPE)
        s2_2 = _load_centered_scale(w2_ptr, c2, None, True, ADD_IN_WEIGHT_DTYPE)
    dres_dtype = dres_ptr.dtype.element_ty
    dx_dtype = dx_ptr.dtype.element_ty
    if WRITE_W1:
        dw1_0 = tl.zeros([BLOCK_0], dtype=tl.float32)
        dw1_1 = tl.zeros([BLOCK_1], dtype=tl.float32)
        dw1_2 = tl.zeros([BLOCK_2], dtype=tl.float32)
    if WRITE_W2:
        dw2_0 = tl.zeros([BLOCK_0], dtype=tl.float32)
        dw2_1 = tl.zeros([BLOCK_1], dtype=tl.float32)
        dw2_2 = tl.zeros([BLOCK_2], dtype=tl.float32)
    for row in range(row_start, row_end):
        row_base = row * hidden
        if HAS_DRES_OUT:
            dr0 = tl.load(dres_out_ptr + row_base + c0, eviction_policy="evict_first").to(tl.float32)
            dr1 = tl.load(dres_out_ptr + row_base + c1, eviction_policy="evict_first").to(tl.float32)
            dr2 = tl.load(dres_out_ptr + row_base + c2, eviction_policy="evict_first").to(tl.float32)
        else:
            dr0 = tl.zeros([BLOCK_0], dtype=tl.float32)
            dr1 = tl.zeros([BLOCK_1], dtype=tl.float32)
            dr2 = tl.zeros([BLOCK_2], dtype=tl.float32)
        if HAS_DNORM_OUT:
            rstd2 = tl.load(rstd2_ptr + row, eviction_policy="evict_first")
            rf0 = tl.load(res_out_ptr + row_base + c0, eviction_policy="evict_first").to(tl.float32)
            rf1 = tl.load(res_out_ptr + row_base + c1, eviction_policy="evict_first").to(tl.float32)
            rf2 = tl.load(res_out_ptr + row_base + c2, eviction_policy="evict_first").to(tl.float32)
            dn0 = tl.load(dnorm_out_ptr + row_base + c0, eviction_policy="evict_first").to(tl.float32)
            dn1 = tl.load(dnorm_out_ptr + row_base + c1, eviction_policy="evict_first").to(tl.float32)
            dn2 = tl.load(dnorm_out_ptr + row_base + c2, eviction_policy="evict_first").to(tl.float32)
            if WRITE_W2:
                dw2_0 += dn0 * (rf0 * rstd2)
                dw2_1 += dn1 * (rf1 * rstd2)
                dw2_2 += dn2 * (rf2 * rstd2)
            g20 = dn0 * s2_0
            g21 = dn1 * s2_1
            g22 = dn2 * s2_2
            dot2 = tl.sum(g20 * rf0, axis=0) + tl.sum(g21 * rf1, axis=0) + tl.sum(g22 * rf2, axis=0)
            c2_val = dot2 * inv_hidden * rstd2 * rstd2
            drt0 = dr0 + (g20 - rf0 * c2_val) * rstd2
            drt1 = dr1 + (g21 - rf1 * c2_val) * rstd2
            drt2 = dr2 + (g22 - rf2 * c2_val) * rstd2
        else:
            drt0, drt1, drt2 = dr0, dr1, dr2
        if WRITE_RES:
            tl.store(dres_ptr + row_base + c0, drt0.to(dres_dtype), eviction_policy="evict_first")
            tl.store(dres_ptr + row_base + c1, drt1.to(dres_dtype), eviction_policy="evict_first")
            tl.store(dres_ptr + row_base + c2, drt2.to(dres_dtype), eviction_policy="evict_first")
        if WRITE_X or WRITE_W1:
            rstd1 = tl.load(rstd1_ptr + row, eviction_policy="evict_first")
            x0 = tl.load(x_ptr + row_base + c0, eviction_policy="evict_first").to(tl.float32)
            x1 = tl.load(x_ptr + row_base + c1, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(x_ptr + row_base + c2, eviction_policy="evict_first").to(tl.float32)
            if WRITE_W1:
                dw1_0 += drt0 * (x0 * rstd1)
                dw1_1 += drt1 * (x1 * rstd1)
                dw1_2 += drt2 * (x2 * rstd1)
            if WRITE_X:
                g10 = drt0 * s1_0
                g11 = drt1 * s1_1
                g12 = drt2 * s1_2
                dot1 = tl.sum(g10 * x0, axis=0) + tl.sum(g11 * x1, axis=0) + tl.sum(g12 * x2, axis=0)
                c1_val = dot1 * inv_hidden * rstd1 * rstd1
                tl.store(
                    dx_ptr + row_base + c0, ((g10 - x0 * c1_val) * rstd1).to(dx_dtype), eviction_policy="evict_first"
                )
                tl.store(
                    dx_ptr + row_base + c1, ((g11 - x1 * c1_val) * rstd1).to(dx_dtype), eviction_policy="evict_first"
                )
                tl.store(
                    dx_ptr + row_base + c2, ((g12 - x2 * c1_val) * rstd1).to(dx_dtype), eviction_policy="evict_first"
                )
    if WRITE_W1:
        dw_base = pid * hidden
        tl.store(dw1_part_ptr + dw_base + c0, dw1_0, eviction_policy="evict_first")
        tl.store(dw1_part_ptr + dw_base + c1, dw1_1, eviction_policy="evict_first")
        tl.store(dw1_part_ptr + dw_base + c2, dw1_2, eviction_policy="evict_first")
    if WRITE_W2:
        dw_base = pid * hidden
        tl.store(dw2_part_ptr + dw_base + c0, dw2_0, eviction_policy="evict_first")
        tl.store(dw2_part_ptr + dw_base + c1, dw2_1, eviction_policy="evict_first")
        tl.store(dw2_part_ptr + dw_base + c2, dw2_2, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elem"])
def _scale_softcap_fwd_kernel(x_ptr, y_ptr, n_elem, inv_scale_cap, softcap, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    y = softcap * _fast_tanh(x * inv_scale_cap)
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elem"])
def _scale_softcap_bwd_kernel(dy_ptr, y_ptr, dx_ptr, n_elem, inv_softcap, logit_scale, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    t = y * inv_softcap
    dx = dy * (1.0 - t * t) * logit_scale
    tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "k_tiles_per_split"])
def _silu_mul_lora_a_fwd_kernel(
    g_ptr,
    u_ptr,
    a_ptr,
    act_ptr,
    h_out_ptr,
    n_rows,
    cols,
    rank,
    k_tiles_per_split,
    n_k_tiles,
    SPLIT_K: tl.constexpr,
    EVEN_R: tl.constexpr,
    WRITE_ACT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < n_rows
    r_offs = tl.arange(0, BLOCK_R).to(tl.int64)
    r_mask = r_offs < rank
    k_start = pid_k * k_tiles_per_split
    k_end = tl.minimum(k_start + k_tiles_per_split, n_k_tiles)
    act_dtype = g_ptr.dtype.element_ty
    h_acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    row_base = m_offs[:, None] * cols
    for k_tile in range(k_start, k_end):
        k_offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
        ptrs = row_base + k_offs[None, :]
        g = tl.load(g_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(u_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        act_low = ((g * tl.sigmoid(g)) * u).to(act_dtype)
        if WRITE_ACT:
            tl.store(act_ptr + ptrs, act_low, mask=m_mask[:, None], eviction_policy="evict_first")
        a_ptrs = r_offs[:, None] * cols + k_offs[None, :]
        a_tile = (tl.load(a_ptr + a_ptrs) if EVEN_R else tl.load(a_ptr + a_ptrs, mask=r_mask[:, None], other=0.0)).to(
            act_dtype
        )
        h_acc = tl.dot(act_low, tl.trans(a_tile), acc=h_acc)
    out_ptrs = (pid_k * n_rows + m_offs)[:, None] * rank + r_offs[None, :]
    out_mask = m_mask[:, None] if EVEN_R else (m_mask[:, None] & r_mask[None, :])
    if SPLIT_K == 1:
        tl.store(h_out_ptr + out_ptrs, h_acc.to(h_out_ptr.dtype.element_ty), mask=out_mask)
    else:
        tl.store(h_out_ptr + out_ptrs, h_acc, mask=out_mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_split"])
def _silu_mul_bwd_lora_kernel(
    g_ptr,
    u_ptr,
    dact_ptr,
    dh_ptr,
    dg_ptr,
    du_ptr,
    da_out_ptr,
    n_rows,
    cols,
    rank,
    rows_per_split,
    HAS_DACT: tl.constexpr,
    WRITE_GATE: tl.constexpr,
    WRITE_UP: tl.constexpr,
    WRITE_A: tl.constexpr,
    SPLIT_T: tl.constexpr,
    EVEN_R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_k = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    r_offs = tl.arange(0, BLOCK_R).to(tl.int64)
    r_mask = r_offs < rank
    act_dtype = g_ptr.dtype.element_ty
    t_start = pid_t * rows_per_split
    t_end = tl.minimum(t_start + rows_per_split, n_rows)
    if WRITE_A:
        da_acc = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
    for row_base in range(t_start, t_end, BLOCK_M):
        m_offs = row_base + tl.arange(0, BLOCK_M)
        m_mask = m_offs < t_end
        ptrs = m_offs[:, None] * cols + k_offs[None, :]
        g = tl.load(g_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(u_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        if WRITE_A:
            dh_mask = m_mask[:, None] if EVEN_R else (m_mask[:, None] & r_mask[None, :])
            dh_tile = tl.load(dh_ptr + m_offs[:, None] * rank + r_offs[None, :], mask=dh_mask, other=0.0).to(act_dtype)
            act_low = (silu_g * u).to(act_dtype)
            da_acc = tl.dot(tl.trans(dh_tile), act_low, acc=da_acc)
        if HAS_DACT and (WRITE_GATE or WRITE_UP):
            dout = tl.load(dact_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            if WRITE_GATE:
                dgate = dout * u * sig * (1.0 + g * (1.0 - sig))
                tl.store(
                    dg_ptr + ptrs,
                    dgate.to(dg_ptr.dtype.element_ty),
                    mask=m_mask[:, None],
                    eviction_policy="evict_first",
                )
            if WRITE_UP:
                dup = dout * silu_g
                tl.store(
                    du_ptr + ptrs, dup.to(du_ptr.dtype.element_ty), mask=m_mask[:, None], eviction_policy="evict_first"
                )
    if WRITE_A:
        da_ptrs = (pid_t * rank + r_offs)[:, None] * cols + k_offs[None, :]
        if SPLIT_T == 1:
            if EVEN_R:
                tl.store(da_out_ptr + da_ptrs, da_acc.to(da_out_ptr.dtype.element_ty))
            else:
                tl.store(da_out_ptr + da_ptrs, da_acc.to(da_out_ptr.dtype.element_ty), mask=r_mask[:, None])
        else:
            if EVEN_R:
                tl.store(da_out_ptr + da_ptrs, da_acc)
            else:
                tl.store(da_out_ptr + da_ptrs, da_acc, mask=r_mask[:, None])


@triton.jit(do_not_specialize=["n_rows", "k_tiles_per_split"])
def _sigmoid_gate_mul_lora_a_fwd_kernel(
    x_ptr,
    g_ptr,
    a_ptr,
    gated_ptr,
    h_out_ptr,
    n_rows,
    cols,
    rank,
    k_tiles_per_split,
    n_k_tiles,
    SPLIT_K: tl.constexpr,
    EVEN_R: tl.constexpr,
    WRITE_GATED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < n_rows
    r_offs = tl.arange(0, BLOCK_R).to(tl.int64)
    r_mask = r_offs < rank
    k_start = pid_k * k_tiles_per_split
    k_end = tl.minimum(k_start + k_tiles_per_split, n_k_tiles)
    act_dtype = x_ptr.dtype.element_ty
    h_acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    row_base = m_offs[:, None] * cols
    for k_tile in range(k_start, k_end):
        k_offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
        ptrs = row_base + k_offs[None, :]
        x = tl.load(x_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        g = tl.load(g_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        gated_low = (x * tl.sigmoid(g)).to(act_dtype)
        if WRITE_GATED:
            tl.store(gated_ptr + ptrs, gated_low, mask=m_mask[:, None], eviction_policy="evict_first")
        a_ptrs = r_offs[:, None] * cols + k_offs[None, :]
        a_tile = (tl.load(a_ptr + a_ptrs) if EVEN_R else tl.load(a_ptr + a_ptrs, mask=r_mask[:, None], other=0.0)).to(
            act_dtype
        )
        h_acc = tl.dot(gated_low, tl.trans(a_tile), acc=h_acc)
    out_ptrs = (pid_k * n_rows + m_offs)[:, None] * rank + r_offs[None, :]
    out_mask = m_mask[:, None] if EVEN_R else (m_mask[:, None] & r_mask[None, :])
    if SPLIT_K == 1:
        tl.store(h_out_ptr + out_ptrs, h_acc.to(h_out_ptr.dtype.element_ty), mask=out_mask)
    else:
        tl.store(h_out_ptr + out_ptrs, h_acc, mask=out_mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_split"])
def _sigmoid_gate_mul_bwd_lora_kernel(
    x_ptr,
    g_ptr,
    dgated_ptr,
    dh_ptr,
    dx_ptr,
    dg_ptr,
    da_out_ptr,
    n_rows,
    cols,
    rank,
    rows_per_split,
    HAS_DGATED: tl.constexpr,
    WRITE_X: tl.constexpr,
    WRITE_GATE: tl.constexpr,
    WRITE_A: tl.constexpr,
    SPLIT_T: tl.constexpr,
    EVEN_R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_k = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    r_offs = tl.arange(0, BLOCK_R).to(tl.int64)
    r_mask = r_offs < rank
    act_dtype = x_ptr.dtype.element_ty
    t_start = pid_t * rows_per_split
    t_end = tl.minimum(t_start + rows_per_split, n_rows)
    if WRITE_A:
        da_acc = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
    for row_base in range(t_start, t_end, BLOCK_M):
        m_offs = row_base + tl.arange(0, BLOCK_M)
        m_mask = m_offs < t_end
        ptrs = m_offs[:, None] * cols + k_offs[None, :]
        x = tl.load(x_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        g = tl.load(g_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        sig = tl.sigmoid(g)
        if WRITE_A:
            dh_mask = m_mask[:, None] if EVEN_R else (m_mask[:, None] & r_mask[None, :])
            dh_tile = tl.load(dh_ptr + m_offs[:, None] * rank + r_offs[None, :], mask=dh_mask, other=0.0).to(act_dtype)
            gated_low = (x * sig).to(act_dtype)
            da_acc = tl.dot(tl.trans(dh_tile), gated_low, acc=da_acc)
        if HAS_DGATED and (WRITE_X or WRITE_GATE):
            dout = tl.load(dgated_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            if WRITE_X:
                dx = dout * sig
                tl.store(
                    dx_ptr + ptrs, dx.to(dx_ptr.dtype.element_ty), mask=m_mask[:, None], eviction_policy="evict_first"
                )
            if WRITE_GATE:
                dgate = dout * x * sig * (1.0 - sig)
                tl.store(
                    dg_ptr + ptrs,
                    dgate.to(dg_ptr.dtype.element_ty),
                    mask=m_mask[:, None],
                    eviction_policy="evict_first",
                )
    if WRITE_A:
        da_ptrs = (pid_t * rank + r_offs)[:, None] * cols + k_offs[None, :]
        if SPLIT_T == 1:
            if EVEN_R:
                tl.store(da_out_ptr + da_ptrs, da_acc.to(da_out_ptr.dtype.element_ty))
            else:
                tl.store(da_out_ptr + da_ptrs, da_acc.to(da_out_ptr.dtype.element_ty), mask=r_mask[:, None])
        else:
            if EVEN_R:
                tl.store(da_out_ptr + da_ptrs, da_acc)
            else:
                tl.store(da_out_ptr + da_ptrs, da_acc, mask=r_mask[:, None])


@triton.jit(do_not_specialize=["cols"])
def _silu_mul_packed_bwd_with_act_kernel(
    packed_ptr,
    dact_ptr,
    dpacked_ptr,
    act_ptr,
    cols,
    WRITE_DPACKED: tl.constexpr,
    WRITE_ACT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-pass packed SwiGLU backward + forward ``act = silu(g) * u`` emission for Full-SFT ``dW_down``."""
    row = tl.program_id(0).to(tl.int64)
    pid_col = tl.program_id(1).to(tl.int64)
    cols_i64 = cols.to(tl.int64)
    c_offs = pid_col * BLOCK + tl.arange(0, BLOCK)
    mask = c_offs < cols_i64
    two_cols = cols_i64 * 2
    g_ptrs = row * two_cols + c_offs
    u_ptrs = g_ptrs + cols_i64
    a_ptrs = row * cols_i64 + c_offs
    g = tl.load(packed_ptr + g_ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    u = tl.load(packed_ptr + u_ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    sig = tl.sigmoid(g)
    silu_g = g * sig
    if WRITE_ACT:
        act = (silu_g * u).to(act_ptr.dtype.element_ty)
        tl.store(act_ptr + a_ptrs, act, mask=mask)
    if WRITE_DPACKED:
        dout = tl.load(dact_ptr + a_ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dg = (dout * u * (sig * (1.0 + g * (1.0 - sig)))).to(dpacked_ptr.dtype.element_ty)
        du = (dout * silu_g).to(dpacked_ptr.dtype.element_ty)
        tl.store(dpacked_ptr + g_ptrs, dg, mask=mask, eviction_policy="evict_first")
        tl.store(dpacked_ptr + u_ptrs, du, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elems"])
def _sigmoid_gate_mul_bwd_with_gated_kernel(
    x_ptr,
    g_ptr,
    dgated_ptr,
    dx_ptr,
    dg_ptr,
    gated_ptr,
    n_elems,
    WRITE_X: tl.constexpr,
    WRITE_GATE: tl.constexpr,
    WRITE_GATED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-pass sigmoid-gate backward + forward ``gated = x * sigmoid(g)`` emission for Full-SFT ``dW_o``."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    sig = tl.sigmoid(g)
    if WRITE_GATED:
        gated = (x * sig).to(gated_ptr.dtype.element_ty)
        tl.store(gated_ptr + offs, gated, mask=mask)
    if WRITE_X or WRITE_GATE:
        dout = tl.load(dgated_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if WRITE_X:
            dx = (dout * sig).to(dx_ptr.dtype.element_ty)
            tl.store(dx_ptr + offs, dx, mask=mask, eviction_policy="evict_first")
        if WRITE_GATE:
            dgate = (dout * x * sig * (1.0 - sig)).to(dg_ptr.dtype.element_ty)
            tl.store(dg_ptr + offs, dgate, mask=mask, eviction_policy="evict_first")


def _centered_norm_res_add_fwd_impl(
    residual: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    write_rstd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    x_shape = x.shape
    hidden = x_shape[-1]
    res_2d = residual.contiguous().view(-1, hidden)
    x_2d = x.contiguous().view(-1, hidden)
    w_1d = weight.contiguous().view(hidden)
    n_rows = x_2d.shape[0]
    out = torch.empty_like(x_2d)
    rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32) if write_rstd else None
    if n_rows > 0:
        dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
        rstd_arg = rstd if rstd is not None else x_2d
        rows_per_cta = _NORM_ROWS_PER_CTA
        grid_x = triton.cdiv(n_rows, rows_per_cta)
        align_or = (
            (res_2d.data_ptr() | x_2d.data_ptr() | w_1d.data_ptr() | out.data_ptr() | rstd_arg.data_ptr()) & 15
        ) | ((n_rows | hidden | rows_per_cta) >> 31)
        if _is_glimmer_split3(hidden):
            key = (
                _centered_norm_res_add_split3_fwd_kernel,
                dev_idx,
                res_2d.dtype,
                x_2d.dtype,
                w_1d.dtype,
                rstd_arg.dtype,
                hidden,
                write_rstd,
                _CENTERED_ADD_IN_WEIGHT_DTYPE,
                _SPLIT3_BLOCK_0,
                _SPLIT3_BLOCK_1,
                _SPLIT3_BLOCK_2,
                _SPLIT3_NUM_WARPS,
            )
            args = (res_2d, x_2d, w_1d, out, rstd_arg, n_rows, hidden, 1.0 / hidden, eps, rows_per_cta)
            if not try_direct_launch(
                _centered_norm_res_add_split3_fwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args
            ):
                launch_triton_kernel(
                    _centered_norm_res_add_split3_fwd_kernel,
                    (grid_x,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "WRITE_RSTD": write_rstd,
                        "ADD_IN_WEIGHT_DTYPE": _CENTERED_ADD_IN_WEIGHT_DTYPE,
                        "BLOCK_0": _SPLIT3_BLOCK_0,
                        "BLOCK_1": _SPLIT3_BLOCK_1,
                        "BLOCK_2": _SPLIT3_BLOCK_2,
                        "num_warps": _SPLIT3_NUM_WARPS,
                    },
                )
        else:
            block, even_h, num_warps = _norm_launch(hidden)
            key = (
                _centered_norm_res_add_fwd_kernel,
                dev_idx,
                res_2d.dtype,
                x_2d.dtype,
                w_1d.dtype,
                rstd_arg.dtype,
                hidden,
                write_rstd,
                even_h,
                _CENTERED_ADD_IN_WEIGHT_DTYPE,
                block,
                num_warps,
            )
            args = (res_2d, x_2d, w_1d, out, rstd_arg, n_rows, hidden, 1.0 / hidden, eps, rows_per_cta)
            if not try_direct_launch(_centered_norm_res_add_fwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _centered_norm_res_add_fwd_kernel,
                    (grid_x,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "WRITE_RSTD": write_rstd,
                        "EVEN_H": even_h,
                        "ADD_IN_WEIGHT_DTYPE": _CENTERED_ADD_IN_WEIGHT_DTYPE,
                        "BLOCK": block,
                        "num_warps": num_warps,
                    },
                )
    return x_2d, w_1d, out.view(x_shape), rstd


def _launch_centered_norm_res_add_bwd(
    dy_2d: torch.Tensor,
    x_2d: torch.Tensor,
    w_1d: torch.Tensor,
    rstd: torch.Tensor,
    dx: torch.Tensor,
    *,
    need_x: bool,
    need_w: bool,
) -> torch.Tensor | None:
    n_rows, hidden = x_2d.shape
    dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
    if need_w:
        n_blocks = max(1, min(triton.cdiv(n_rows, 16), _MAX_WEIGHT_GRAD_BLOCKS, n_rows))
        rows_per_block = triton.cdiv(n_rows, n_blocks)
        n_blocks = triton.cdiv(n_rows, rows_per_block)
        dw_part = torch.empty((n_blocks, hidden), device=x_2d.device, dtype=torch.float32)
        grid_x = n_blocks
    else:
        rows_per_block = _NORM_ROWS_PER_CTA
        dw_part = x_2d
        grid_x = triton.cdiv(n_rows, rows_per_block)
    align_or = (
        (dy_2d.data_ptr() | x_2d.data_ptr() | w_1d.data_ptr() | rstd.data_ptr() | dx.data_ptr() | dw_part.data_ptr())
        & 15
    ) | ((n_rows | hidden | rows_per_block) >> 31)
    args = (dy_2d, x_2d, w_1d, rstd, dx, dw_part, n_rows, hidden, 1.0 / hidden, rows_per_block)
    if _is_glimmer_split3(hidden):
        key = (
            _centered_norm_res_add_split3_bwd_kernel,
            dev_idx,
            dy_2d.dtype,
            x_2d.dtype,
            w_1d.dtype,
            dw_part.dtype,
            hidden,
            need_x,
            need_w,
            _CENTERED_ADD_IN_WEIGHT_DTYPE,
            _SPLIT3_BLOCK_0,
            _SPLIT3_BLOCK_1,
            _SPLIT3_BLOCK_2,
            _SPLIT3_NUM_WARPS,
        )
        if not try_direct_launch(_centered_norm_res_add_split3_bwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _centered_norm_res_add_split3_bwd_kernel,
                (grid_x,),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "WRITE_X": need_x,
                    "WRITE_W": need_w,
                    "ADD_IN_WEIGHT_DTYPE": _CENTERED_ADD_IN_WEIGHT_DTYPE,
                    "BLOCK_0": _SPLIT3_BLOCK_0,
                    "BLOCK_1": _SPLIT3_BLOCK_1,
                    "BLOCK_2": _SPLIT3_BLOCK_2,
                    "num_warps": _SPLIT3_NUM_WARPS,
                },
            )
    else:
        block, even_h, num_warps = _norm_launch(hidden)
        key = (
            _centered_norm_res_add_bwd_kernel,
            dev_idx,
            dy_2d.dtype,
            x_2d.dtype,
            w_1d.dtype,
            dw_part.dtype,
            hidden,
            need_x,
            need_w,
            even_h,
            _CENTERED_ADD_IN_WEIGHT_DTYPE,
            block,
            num_warps,
        )
        if not try_direct_launch(_centered_norm_res_add_bwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _centered_norm_res_add_bwd_kernel,
                (grid_x,),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "WRITE_X": need_x,
                    "WRITE_W": need_w,
                    "EVEN_H": even_h,
                    "ADD_IN_WEIGHT_DTYPE": _CENTERED_ADD_IN_WEIGHT_DTYPE,
                    "BLOCK": block,
                    "num_warps": num_warps,
                },
            )
    return dw_part if need_w else None


class _CenteredRMSNormResidualAdd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        rstd_slot: dict | None = None,
    ) -> torch.Tensor:
        x_2d, w_1d, out, rstd = _centered_norm_res_add_fwd_impl(residual, x, weight, eps, write_rstd=True)
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd.detach()
        ctx.save_for_backward(x_2d, w_1d, rstd)
        ctx.x_shape = x.shape
        ctx.res_dtype = residual.dtype
        ctx.w_dtype = weight.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_1d, rstd = ctx.saved_tensors
        hidden = x_2d.shape[-1]
        n_rows = x_2d.shape[0]
        need_res, need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        dres = (grad_out if grad_out.dtype == ctx.res_dtype else grad_out.to(ctx.res_dtype)) if need_res else None
        if not (need_x or need_w):
            return dres, None, None, None, None
        dy_2d = grad_out.contiguous().view(n_rows, hidden)
        dx = torch.empty_like(x_2d) if need_x else x_2d
        dw: torch.Tensor | None = None
        if n_rows > 0:
            dw_part = _launch_centered_norm_res_add_bwd(dy_2d, x_2d, w_1d, rstd, dx, need_x=need_x, need_w=need_w)
            if dw_part is not None:
                dw = reduce_dw_part(dw_part, ctx.w_dtype)
        elif need_w:
            dw = torch.zeros_like(w_1d, dtype=ctx.w_dtype)
        return dres, dx.view(ctx.x_shape) if need_x else None, dw, None, None


class _ReplayCenteredRMSNormResidualAdd(torch.autograd.Function):
    """Zero-launch same-arity Pass-2 replay for :class:`_CenteredRMSNormResidualAdd` at a checkpointed layer
    boundary whose returned tensor is discarded by autograd."""

    @staticmethod
    def forward(
        ctx, residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor
    ) -> torch.Tensor:
        hidden = x.shape[-1]
        x_2d = x.contiguous().view(-1, hidden)
        w_1d = weight.contiguous().view(hidden)
        ctx.save_for_backward(x_2d, w_1d, rstd)
        ctx.x_shape = x.shape
        ctx.res_dtype = residual.dtype
        ctx.w_dtype = weight.dtype
        return torch.empty((1,), device=x.device, dtype=x.dtype).expand(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dres, dx, dw, _, _ = _CenteredRMSNormResidualAdd.backward(ctx, grad_out)
        return dres, dx, dw, None


def _centered_norm_res_add_centered_norm_fwd_impl(
    residual: torch.Tensor,
    x: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    norm1_eps: float,
    norm2_eps: float,
    *,
    write_rstd: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    x_shape = x.shape
    hidden = x_shape[-1]
    res_2d = residual.contiguous().view(-1, hidden)
    x_2d = x.contiguous().view(-1, hidden)
    w1_1d = post_weight.contiguous().view(hidden)
    w2_1d = pre_weight.contiguous().view(hidden)
    n_rows = x_2d.shape[0]
    res_out = torch.empty_like(x_2d)
    norm_out = torch.empty_like(x_2d)
    rstd1 = torch.empty(n_rows, device=x.device, dtype=torch.float32) if write_rstd else None
    rstd2 = torch.empty(n_rows, device=x.device, dtype=torch.float32) if write_rstd else None
    if n_rows > 0:
        dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
        r1_arg = rstd1 if rstd1 is not None else x_2d
        r2_arg = rstd2 if rstd2 is not None else x_2d
        rows_per_cta = _NORM_ROWS_PER_CTA
        grid_x = triton.cdiv(n_rows, rows_per_cta)
        align_or = (
            (
                res_2d.data_ptr()
                | x_2d.data_ptr()
                | w1_1d.data_ptr()
                | w2_1d.data_ptr()
                | res_out.data_ptr()
                | norm_out.data_ptr()
                | r1_arg.data_ptr()
                | r2_arg.data_ptr()
            )
            & 15
        ) | ((n_rows | hidden | rows_per_cta) >> 31)
        args = (
            res_2d,
            x_2d,
            w1_1d,
            w2_1d,
            res_out,
            norm_out,
            r1_arg,
            r2_arg,
            n_rows,
            hidden,
            1.0 / hidden,
            norm1_eps,
            norm2_eps,
            rows_per_cta,
        )
        if _is_glimmer_split3(hidden):
            key = (
                _centered_norm_res_add_centered_norm_split3_fwd_kernel,
                dev_idx,
                res_2d.dtype,
                x_2d.dtype,
                w1_1d.dtype,
                w2_1d.dtype,
                r1_arg.dtype,
                hidden,
                write_rstd,
                _CENTERED_ADD_IN_WEIGHT_DTYPE,
                _SPLIT3_BLOCK_0,
                _SPLIT3_BLOCK_1,
                _SPLIT3_BLOCK_2,
                _SPLIT3_NUM_WARPS,
            )
            if not try_direct_launch(
                _centered_norm_res_add_centered_norm_split3_fwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args
            ):
                launch_triton_kernel(
                    _centered_norm_res_add_centered_norm_split3_fwd_kernel,
                    (grid_x,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "WRITE_RSTD": write_rstd,
                        "ADD_IN_WEIGHT_DTYPE": _CENTERED_ADD_IN_WEIGHT_DTYPE,
                        "BLOCK_0": _SPLIT3_BLOCK_0,
                        "BLOCK_1": _SPLIT3_BLOCK_1,
                        "BLOCK_2": _SPLIT3_BLOCK_2,
                        "num_warps": _SPLIT3_NUM_WARPS,
                    },
                )
        else:
            block, even_h, num_warps = _norm_launch(hidden)
            key = (
                _centered_norm_res_add_centered_norm_fwd_kernel,
                dev_idx,
                res_2d.dtype,
                x_2d.dtype,
                w1_1d.dtype,
                w2_1d.dtype,
                r1_arg.dtype,
                hidden,
                write_rstd,
                even_h,
                _CENTERED_ADD_IN_WEIGHT_DTYPE,
                block,
                num_warps,
            )
            if not try_direct_launch(
                _centered_norm_res_add_centered_norm_fwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args
            ):
                launch_triton_kernel(
                    _centered_norm_res_add_centered_norm_fwd_kernel,
                    (grid_x,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "WRITE_RSTD": write_rstd,
                        "EVEN_H": even_h,
                        "ADD_IN_WEIGHT_DTYPE": _CENTERED_ADD_IN_WEIGHT_DTYPE,
                        "BLOCK": block,
                        "num_warps": num_warps,
                    },
                )
    return x_2d, w1_1d, w2_1d, res_out, res_out.view(x_shape), norm_out.view(x_shape), rstd1, rstd2


def _launch_centered_norm_res_add_centered_norm_bwd(
    dres_o_2d: torch.Tensor,
    dnorm_o_2d: torch.Tensor,
    x_2d: torch.Tensor,
    res_out_2d: torch.Tensor,
    w1_1d: torch.Tensor,
    w2_1d: torch.Tensor,
    rstd1: torch.Tensor,
    rstd2: torch.Tensor,
    dres: torch.Tensor,
    dx: torch.Tensor,
    *,
    has_dres: bool,
    has_dnorm: bool,
    need_res: bool,
    need_x: bool,
    need_w1: bool,
    need_w2: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows, hidden = x_2d.shape
    dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
    if _is_glimmer_split3(hidden):
        if need_w1 or need_w2:
            n_blocks = max(1, min(triton.cdiv(n_rows, 16), _MAX_WEIGHT_GRAD_BLOCKS, n_rows))
            rows_per_block = triton.cdiv(n_rows, n_blocks)
            n_blocks = triton.cdiv(n_rows, rows_per_block)
            dw1_part = torch.empty((n_blocks, hidden), device=x_2d.device, dtype=torch.float32) if need_w1 else x_2d
            dw2_part = torch.empty((n_blocks, hidden), device=x_2d.device, dtype=torch.float32) if need_w2 else x_2d
            grid_x = n_blocks
        else:
            rows_per_block = _NORM_ROWS_PER_CTA
            dw1_part = x_2d
            dw2_part = x_2d
            grid_x = triton.cdiv(n_rows, rows_per_block)
        align_or = (
            (
                dres_o_2d.data_ptr()
                | dnorm_o_2d.data_ptr()
                | x_2d.data_ptr()
                | res_out_2d.data_ptr()
                | w1_1d.data_ptr()
                | w2_1d.data_ptr()
                | rstd1.data_ptr()
                | rstd2.data_ptr()
                | dres.data_ptr()
                | dx.data_ptr()
                | dw1_part.data_ptr()
                | dw2_part.data_ptr()
            )
            & 15
        ) | ((n_rows | hidden | rows_per_block) >> 31)
        key = (
            _centered_norm_res_add_centered_norm_split3_bwd_kernel,
            dev_idx,
            dres_o_2d.dtype,
            dnorm_o_2d.dtype,
            x_2d.dtype,
            w1_1d.dtype,
            w2_1d.dtype,
            dres.dtype,
            dw1_part.dtype,
            dw2_part.dtype,
            hidden,
            has_dres,
            has_dnorm,
            need_res,
            need_x,
            need_w1,
            need_w2,
            _CENTERED_ADD_IN_WEIGHT_DTYPE,
            _SPLIT3_BLOCK_0,
            _SPLIT3_BLOCK_1,
            _SPLIT3_BLOCK_2,
            _SPLIT3_NUM_WARPS,
        )
        args = (
            dres_o_2d,
            dnorm_o_2d,
            x_2d,
            res_out_2d,
            w1_1d,
            w2_1d,
            rstd1,
            rstd2,
            dres,
            dx,
            dw1_part,
            dw2_part,
            n_rows,
            hidden,
            1.0 / hidden,
            rows_per_block,
        )
        if not try_direct_launch(
            _centered_norm_res_add_centered_norm_split3_bwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args
        ):
            launch_triton_kernel(
                _centered_norm_res_add_centered_norm_split3_bwd_kernel,
                (grid_x,),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "HAS_DRES_OUT": has_dres,
                    "HAS_DNORM_OUT": has_dnorm,
                    "WRITE_RES": need_res,
                    "WRITE_X": need_x,
                    "WRITE_W1": need_w1,
                    "WRITE_W2": need_w2,
                    "ADD_IN_WEIGHT_DTYPE": _CENTERED_ADD_IN_WEIGHT_DTYPE,
                    "BLOCK_0": _SPLIT3_BLOCK_0,
                    "BLOCK_1": _SPLIT3_BLOCK_1,
                    "BLOCK_2": _SPLIT3_BLOCK_2,
                    "num_warps": _SPLIT3_NUM_WARPS,
                },
            )
        return (dw1_part if need_w1 else None), (dw2_part if need_w2 else None)
    block, even_h, num_warps = _norm_launch(hidden)
    if need_w1 or need_w2:
        n_blocks = max(1, min(triton.cdiv(n_rows, 16), _MAX_WEIGHT_GRAD_BLOCKS, n_rows))
        rows_per_block = triton.cdiv(n_rows, n_blocks)
        n_blocks = triton.cdiv(n_rows, rows_per_block)
        dw1_part = torch.empty((n_blocks, hidden), device=x_2d.device, dtype=torch.float32) if need_w1 else x_2d
        dw2_part = torch.empty((n_blocks, hidden), device=x_2d.device, dtype=torch.float32) if need_w2 else x_2d
        grid_x = n_blocks
    else:
        rows_per_block = _NORM_ROWS_PER_CTA
        dw1_part = x_2d
        dw2_part = x_2d
        grid_x = triton.cdiv(n_rows, rows_per_block)
    align_or = (
        (
            dres_o_2d.data_ptr()
            | dnorm_o_2d.data_ptr()
            | x_2d.data_ptr()
            | res_out_2d.data_ptr()
            | w1_1d.data_ptr()
            | w2_1d.data_ptr()
            | rstd1.data_ptr()
            | rstd2.data_ptr()
            | dres.data_ptr()
            | dx.data_ptr()
            | dw1_part.data_ptr()
            | dw2_part.data_ptr()
        )
        & 15
    ) | ((n_rows | hidden | rows_per_block) >> 31)
    key = (
        _centered_norm_res_add_centered_norm_bwd_kernel,
        dev_idx,
        dres_o_2d.dtype,
        dnorm_o_2d.dtype,
        x_2d.dtype,
        w1_1d.dtype,
        w2_1d.dtype,
        dres.dtype,
        dw1_part.dtype,
        dw2_part.dtype,
        hidden,
        has_dres,
        has_dnorm,
        need_res,
        need_x,
        need_w1,
        need_w2,
        even_h,
        _CENTERED_ADD_IN_WEIGHT_DTYPE,
        block,
        num_warps,
    )
    args = (
        dres_o_2d,
        dnorm_o_2d,
        x_2d,
        res_out_2d,
        w1_1d,
        w2_1d,
        rstd1,
        rstd2,
        dres,
        dx,
        dw1_part,
        dw2_part,
        n_rows,
        hidden,
        1.0 / hidden,
        rows_per_block,
    )
    if not try_direct_launch(
        _centered_norm_res_add_centered_norm_bwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args
    ):
        launch_triton_kernel(
            _centered_norm_res_add_centered_norm_bwd_kernel,
            (grid_x,),
            key,
            dev_idx,
            align_or,
            args,
            {
                "HAS_DRES_OUT": has_dres,
                "HAS_DNORM_OUT": has_dnorm,
                "WRITE_RES": need_res,
                "WRITE_X": need_x,
                "WRITE_W1": need_w1,
                "WRITE_W2": need_w2,
                "EVEN_H": even_h,
                "ADD_IN_WEIGHT_DTYPE": _CENTERED_ADD_IN_WEIGHT_DTYPE,
                "BLOCK": block,
                "num_warps": num_warps,
            },
        )
    return (dw1_part if need_w1 else None), (dw2_part if need_w2 else None)


class _CenteredRMSNormResidualAddCenteredNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        post_weight: torch.Tensor,
        pre_weight: torch.Tensor,
        norm1_eps: float,
        norm2_eps: float,
        stats_slot: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        x_recomp_spec: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_2d, w1_1d, w2_1d, res_out_2d, res_out, norm_out, rstd1, rstd2 = (
            _centered_norm_res_add_centered_norm_fwd_impl(
                residual, x, post_weight, pre_weight, norm1_eps, norm2_eps, write_rstd=True
            )
        )
        if stats_slot is not None and rstd1 is not None and rstd2 is not None:
            stats_slot[0] = (rstd1.detach(), rstd2.detach())
        if x_recomp_spec is not None:
            kind = x_recomp_spec["kind"]
            ctx.x_recomp_kind = kind
            if kind == "sigmoid_gate_lora":
                ctx.x_recomp_scale = float(x_recomp_spec["scale"])
                ctx.recomp_gated_box = None
                ctx.need_o_proj_w = False
                ctx.save_for_backward(
                    res_out_2d,
                    w1_1d,
                    w2_1d,
                    rstd1,
                    rstd2,
                    x_recomp_spec["attn_x_2d"],
                    x_recomp_spec["attn_g_2d"],
                    x_recomp_spec["w_base"],
                    x_recomp_spec["h"],
                    x_recomp_spec["b_c"],
                )
            elif kind == "sigmoid_gate_full":
                ctx.x_recomp_scale = 1.0
                ctx.recomp_gated_box = x_recomp_spec["gated_box"]
                ctx.need_o_proj_w = bool(x_recomp_spec["need_o_proj_w"])
                ctx.save_for_backward(
                    res_out_2d,
                    w1_1d,
                    w2_1d,
                    rstd1,
                    rstd2,
                    x_recomp_spec["attn_x_2d"],
                    x_recomp_spec["attn_g_2d"],
                    x_recomp_spec["w_local"],
                )
            else:
                raise ValueError(f"Unsupported x_recomp_spec kind {kind!r} in _CenteredRMSNormResidualAddCenteredNorm")
        else:
            ctx.x_recomp_kind = None
            ctx.save_for_backward(x_2d, res_out_2d, w1_1d, w2_1d, rstd1, rstd2)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.res_dtype = residual.dtype
        ctx.w1_dtype = post_weight.dtype
        ctx.w2_dtype = pre_weight.dtype
        return res_out, norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res_out: torch.Tensor | None, grad_norm_out: torch.Tensor | None):
        recomp_kind = getattr(ctx, "x_recomp_kind", None)
        if recomp_kind is None:
            x_2d, res_out_2d, w1_1d, w2_1d, rstd1, rstd2 = ctx.saved_tensors
            recomp_tensors: tuple[torch.Tensor, ...] = ()
        else:
            res_out_2d, w1_1d, w2_1d, rstd1, rstd2, *recomp_list = ctx.saved_tensors
            recomp_tensors = tuple(recomp_list)
            x_2d = None
        hidden = res_out_2d.shape[-1]
        n_rows = res_out_2d.shape[0]
        need_res, need_x, need_w1, need_w2 = ctx.needs_input_grad[:4]
        has_dres = grad_res_out is not None
        has_dnorm = grad_norm_out is not None
        if not (need_res or need_x or need_w1 or need_w2) or not (has_dres or has_dnorm):
            return None, None, None, None, None, None, None, None
        x_dtype = getattr(ctx, "x_dtype", x_2d.dtype if x_2d is not None else res_out_2d.dtype)
        recomputed_x = False
        if recomp_kind is not None:
            if n_rows > 0 and (need_x or need_w1):
                if recomp_kind == "sigmoid_gate_lora":
                    attn_x_2d, attn_g_2d, w_base, h, b_c = recomp_tensors
                    scale = ctx.x_recomp_scale
                    _, _, gated = sigmoid_gate_mul_bwd_with_gated(
                        attn_x_2d, attn_g_2d, None, write_x=False, write_gate=False, write_gated=True
                    )
                    assert gated is not None
                    with torch.amp.autocast(attn_x_2d.device.type, enabled=False):
                        if gated.shape[0] >= 4096 and b_c.dtype == gated.dtype == w_base.dtype:
                            x_2d = torch.mm(h, b_c.t())
                            if scale != 1.0:
                                x_2d.mul_(scale)
                            x_2d.addmm_(gated, w_base.t())
                        else:
                            w_base_c = w_base if w_base.dtype == gated.dtype else w_base.to(gated.dtype)
                            x_2d = torch.nn.functional.linear(gated, w_base_c)
                            if b_c.dtype == x_2d.dtype:
                                x_2d.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
                            else:
                                x_2d = x_2d + (torch.nn.functional.linear(h, b_c) * scale).to(x_2d.dtype)
                        if x_2d.dtype != x_dtype:
                            x_2d = x_2d.to(x_dtype)
                    del gated
                    recomputed_x = True
                else:
                    attn_x_2d, attn_g_2d, w_local = recomp_tensors
                    _, _, gated = sigmoid_gate_mul_bwd_with_gated(
                        attn_x_2d, attn_g_2d, None, write_x=False, write_gate=False, write_gated=True
                    )
                    assert gated is not None
                    with torch.amp.autocast(attn_x_2d.device.type, enabled=False):
                        w_c = w_local if w_local.dtype == gated.dtype else w_local.to(gated.dtype)
                        x_2d = torch.mm(gated, w_c.t())
                        if x_2d.dtype != x_dtype:
                            x_2d = x_2d.to(x_dtype)
                    if ctx.recomp_gated_box is not None and ctx.need_o_proj_w and need_x:
                        ctx.recomp_gated_box[0] = gated
                    else:
                        del gated
                    recomputed_x = True
            else:
                x_2d = res_out_2d
        assert x_2d is not None
        dres_o_2d = grad_res_out.contiguous().view(n_rows, hidden) if has_dres else res_out_2d
        dnorm_o_2d = grad_norm_out.contiguous().view(n_rows, hidden) if has_dnorm else res_out_2d
        dres = torch.empty((n_rows, hidden), device=res_out_2d.device, dtype=ctx.res_dtype) if need_res else res_out_2d
        dx = torch.empty((n_rows, hidden), device=res_out_2d.device, dtype=x_dtype) if need_x else res_out_2d
        dw1: torch.Tensor | None = None
        dw2: torch.Tensor | None = None
        if n_rows > 0:
            dw1_part, dw2_part = _launch_centered_norm_res_add_centered_norm_bwd(
                dres_o_2d,
                dnorm_o_2d,
                x_2d,
                res_out_2d,
                w1_1d,
                w2_1d,
                rstd1,
                rstd2,
                dres,
                dx,
                has_dres=has_dres,
                has_dnorm=has_dnorm,
                need_res=need_res,
                need_x=need_x,
                need_w1=need_w1,
                need_w2=need_w2,
            )
            if recomputed_x:
                del x_2d
            if dw1_part is not None:
                dw1 = reduce_dw_part(dw1_part, ctx.w1_dtype)
            if dw2_part is not None:
                dw2 = reduce_dw_part(dw2_part, ctx.w2_dtype)
        else:
            if need_w1:
                dw1 = torch.zeros_like(w1_1d, dtype=ctx.w1_dtype)
            if need_w2:
                dw2 = torch.zeros_like(w2_1d, dtype=ctx.w2_dtype)
        return (
            dres.view(ctx.x_shape) if need_res else None,
            dx.view(ctx.x_shape) if need_x else None,
            dw1,
            dw2,
            None,
            None,
            None,
            None,
        )


class _ReplayCenteredRMSNormResidualAddCenteredNorm(torch.autograd.Function):
    """Zero-launch Pass-2 replay for :class:`_CenteredRMSNormResidualAddCenteredNorm` reusing Pass-1 outputs and
    reduction stats (same 6-tensor ``save_for_backward`` arity for both reentrant and non-reentrant GC)."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        post_weight: torch.Tensor,
        pre_weight: torch.Tensor,
        saved_res_out: torch.Tensor,
        saved_norm_out: torch.Tensor,
        rstd1: torch.Tensor,
        rstd2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = x.shape[-1]
        x_2d = x.contiguous().view(-1, hidden)
        w1_1d = post_weight.contiguous().view(hidden)
        w2_1d = pre_weight.contiguous().view(hidden)
        r_view = saved_res_out.detach()
        n_view = saved_norm_out.detach()
        if x_2d.is_cuda:
            cur_stream = torch.cuda.current_stream(x_2d.device)
            r_view.record_stream(cur_stream)
            n_view.record_stream(cur_stream)
            rstd1.record_stream(cur_stream)
            rstd2.record_stream(cur_stream)
        res_out_2d = r_view.contiguous().view(-1, hidden)
        ctx.save_for_backward(x_2d, res_out_2d, w1_1d, w2_1d, rstd1, rstd2)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.res_dtype = residual.dtype
        ctx.w1_dtype = post_weight.dtype
        ctx.w2_dtype = pre_weight.dtype
        return r_view.view_as(r_view), n_view.view_as(n_view)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res_out: torch.Tensor | None, grad_norm_out: torch.Tensor | None):
        dres, dx, dw1, dw2, *_ = _CenteredRMSNormResidualAddCenteredNorm.backward(ctx, grad_res_out, grad_norm_out)
        return dres, dx, dw1, dw2, None, None, None, None


def _scale_softcap_fwd_impl(
    logits: torch.Tensor, logit_scale: float, softcap: float, *, inplace: bool = False
) -> torch.Tensor:
    x = logits if (inplace and logits.is_contiguous()) else logits.contiguous()
    y = x if (inplace and x is logits) else torch.empty_like(x)
    n_elem = x.numel()
    if n_elem > 0:
        grid_x = triton.cdiv(n_elem, _SOFTCAP_BLOCK)
        dev_idx = (x.device.index or 0) if x.is_cuda else -1
        align_or = ((x.data_ptr() | y.data_ptr()) & 15) | (n_elem >> 31)
        key = (_scale_softcap_fwd_kernel, dev_idx, x.dtype, _SOFTCAP_BLOCK)
        args = (x, y, n_elem, logit_scale / softcap, softcap)
        if not try_direct_launch(_scale_softcap_fwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _scale_softcap_fwd_kernel,
                (grid_x,),
                key,
                dev_idx,
                align_or,
                args,
                {"BLOCK": _SOFTCAP_BLOCK, "num_warps": 8},
            )
    return y


class _FusedScaleSoftcap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, logit_scale: float, softcap: float, inplace: bool = False) -> torch.Tensor:
        y = _scale_softcap_fwd_impl(logits, logit_scale, softcap, inplace=inplace)
        if inplace and y is logits:
            ctx.mark_dirty(logits)
        ctx.save_for_backward(y)
        ctx.logit_scale = logit_scale
        ctx.softcap = softcap
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        (y,) = ctx.saved_tensors
        dy = grad_out.contiguous()
        dx = torch.empty_like(y)
        n_elem = y.numel()
        if n_elem > 0:
            grid_x = triton.cdiv(n_elem, _SOFTCAP_BLOCK)
            dev_idx = (y.device.index or 0) if y.is_cuda else -1
            align_or = ((dy.data_ptr() | y.data_ptr() | dx.data_ptr()) & 15) | (n_elem >> 31)
            key = (_scale_softcap_bwd_kernel, dev_idx, dy.dtype, y.dtype, _SOFTCAP_BLOCK)
            args = (dy, y, dx, n_elem, 1.0 / ctx.softcap, ctx.logit_scale)
            if not try_direct_launch(_scale_softcap_bwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _scale_softcap_bwd_kernel,
                    (grid_x,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {"BLOCK": _SOFTCAP_BLOCK, "num_warps": 8},
                )
        return dx, None, None, None


@torch.compiler.disable
def centered_rms_norm_residual_add(
    residual: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    rstd_slot: dict | None = None,
) -> torch.Tensor:
    """Fused ``residual + centered_rms_norm(x, weight, eps)`` in a single HBM pass for ``hidden <= 8192``."""
    if not torch.is_grad_enabled():
        _, _, out, rstd = _centered_norm_res_add_fwd_impl(residual, x, weight, eps, write_rstd=rstd_slot is not None)
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd.detach()
        return out
    return _CenteredRMSNormResidualAdd.apply(residual, x, weight, eps, rstd_slot)


@torch.compiler.disable
def replay_centered_rms_norm_residual_add(
    residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor
) -> torch.Tensor:
    """Zero-launch same-arity Pass-2 replay for :func:`centered_rms_norm_residual_add` at a checkpointed boundary."""
    return _ReplayCenteredRMSNormResidualAdd.apply(residual, x, weight, rstd)


@torch.compiler.disable
def centered_rms_norm_residual_add_centered_rms_norm(
    residual: torch.Tensor,
    x: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    norm1_eps: float,
    norm2_eps: float,
    *,
    stats_slot: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    x_recomp_spec: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``post_attention_layernorm`` + residual add + ``pre_feedforward_layernorm`` returning
    ``(residual_out, normed_out)`` in a single HBM pass for ``hidden <= 8192``."""
    if not torch.is_grad_enabled():
        _, _, _, _, res_out, norm_out, rstd1, rstd2 = _centered_norm_res_add_centered_norm_fwd_impl(
            residual, x, post_weight, pre_weight, norm1_eps, norm2_eps, write_rstd=stats_slot is not None
        )
        if stats_slot is not None and rstd1 is not None and rstd2 is not None:
            stats_slot[0] = (rstd1.detach(), rstd2.detach())
        return res_out, norm_out
    return _CenteredRMSNormResidualAddCenteredNorm.apply(
        residual, x, post_weight, pre_weight, norm1_eps, norm2_eps, stats_slot, x_recomp_spec
    )


@torch.compiler.disable
def replay_centered_rms_norm_residual_add_centered_rms_norm(
    residual: torch.Tensor,
    x: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    saved_res_out: torch.Tensor,
    saved_norm_out: torch.Tensor,
    rstd1: torch.Tensor,
    rstd2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-launch Pass-2 replay for :func:`centered_rms_norm_residual_add_centered_rms_norm`."""
    return _ReplayCenteredRMSNormResidualAddCenteredNorm.apply(
        residual, x, post_weight, pre_weight, saved_res_out, saved_norm_out, rstd1, rstd2
    )


@triton.jit(do_not_specialize=["n_rows", "n_cols"])
def _scatter_active_rows_kernel(
    src_ptr,
    inv_idx_ptr,
    out_ptr,
    n_rows,
    n_cols,
    BLOCK: tl.constexpr,
):
    """Single-write row scatter: copies ``src[inv_idx[r]]`` when ``inv_idx[r] >= 0``, else writes exact zeros."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    src_row = tl.load(inv_idx_ptr + row).to(tl.int64)
    dst_base = out_ptr + row * n_cols
    offs = tl.arange(0, BLOCK)
    out_dtype = out_ptr.dtype.element_ty
    if src_row >= 0:
        src_base = src_ptr + src_row * n_cols
        for start in range(0, n_cols, BLOCK):
            col = start + offs
            m = col < n_cols
            v = tl.load(src_base + col, mask=m, eviction_policy="evict_first")
            tl.store(dst_base + col, v, mask=m, eviction_policy="evict_first")
    else:
        zeros = tl.zeros((BLOCK,), dtype=out_dtype)
        for start in range(0, n_cols, BLOCK):
            col = start + offs
            tl.store(dst_base + col, zeros, mask=col < n_cols, eviction_policy="evict_first")


def _scatter_active_rows_fwd_impl(src_2d: torch.Tensor, inv_idx: torch.Tensor, total_rows: int) -> torch.Tensor:
    src_c = src_2d.contiguous()
    inv_c = inv_idx.contiguous()
    n_cols = src_c.shape[-1]
    if not src_c.is_cuda:
        out = torch.zeros((total_rows, n_cols), device=src_c.device, dtype=src_c.dtype)
        active = inv_c >= 0
        if active.any():
            out[active] = src_c[inv_c[active].long()]
        return out
    out = torch.empty((total_rows, n_cols), device=src_c.device, dtype=src_c.dtype)
    if total_rows > 0 and n_cols > 0:
        dev_idx = (src_c.device.index or 0) if src_c.is_cuda else -1
        align_or = ((src_c.data_ptr() | inv_c.data_ptr() | out.data_ptr()) & 15) | ((total_rows | n_cols) >> 31)
        key = (_scatter_active_rows_kernel, dev_idx, src_c.dtype, inv_c.dtype, _SCATTER_ROWS_BLOCK)
        args = (src_c, inv_c, out, total_rows, n_cols)
        if not try_direct_launch(_scatter_active_rows_kernel, total_rows, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _scatter_active_rows_kernel,
                (total_rows,),
                key,
                dev_idx,
                align_or,
                args,
                {"BLOCK": _SCATTER_ROWS_BLOCK, "num_warps": 8},
            )
    return out


class _ScatterActiveRows(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, src_2d: torch.Tensor, active_idx: torch.Tensor, inv_idx: torch.Tensor, total_rows: int
    ) -> torch.Tensor:
        ctx.save_for_backward(active_idx)
        return _scatter_active_rows_fwd_impl(src_2d, inv_idx, total_rows)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        (active_idx,) = ctx.saved_tensors
        grad_src = grad_out.reshape(-1, grad_out.shape[-1]).index_select(0, active_idx)
        return grad_src, None, None, None


@torch.compiler.disable
def scatter_active_rows(
    src_2d: torch.Tensor, active_idx: torch.Tensor, inv_idx: torch.Tensor, total_rows: int
) -> torch.Tensor:
    """Scatter compacted 2-D active rows ``[N_act, V]`` into ``[total_rows, V]`` with single-write zero-fill in
    forward and direct ``index_select`` gather in backward."""
    if not torch.is_grad_enabled():
        return _scatter_active_rows_fwd_impl(src_2d, inv_idx, total_rows)
    return _ScatterActiveRows.apply(src_2d, active_idx, inv_idx, total_rows)


@torch.compiler.disable
def fused_scale_softcap(
    logits: torch.Tensor, logit_scale: float, softcap: float, *, inplace: bool = False
) -> torch.Tensor:
    """Fused ``softcap * tanh((logits * logit_scale) / softcap)`` in one pass (saves ``y`` only for backward).
    ``inplace=True`` overwrites a freshly allocated contiguous tensor without allocating a second logits plane."""
    if not torch.is_grad_enabled():
        return _scale_softcap_fwd_impl(logits, logit_scale, softcap, inplace=inplace)
    return _FusedScaleSoftcap.apply(logits, logit_scale, softcap, inplace)


def silu_mul_lora_a_fwd(
    gate_2d: torch.Tensor, up_2d: torch.Tensor, a_w: torch.Tensor, *, write_act: bool = True
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Fused ``act = silu(gate) * up`` and ``h = act @ a_w.T`` in one HBM pass over ``[T, M]`` (``M % 64 == 0``)."""
    gate_2d = gate_2d.contiguous()
    up_2d = up_2d.contiguous()
    a_w = a_w.contiguous()
    n_rows, cols = gate_2d.shape
    rank = a_w.shape[0]
    if cols <= 0 or cols % SWIGLU_LORA_K_ALIGN != 0 or rank < 1 or rank > MAX_SWIGLU_LORA_RANK:
        raise ValueError(
            f"silu_mul_lora_a_fwd requires cols > 0 divisible by {SWIGLU_LORA_K_ALIGN} and "
            f"1 <= rank <= {MAX_SWIGLU_LORA_RANK}, got cols={cols}, rank={rank}"
        )
    act = torch.empty_like(gate_2d) if write_act else None
    if n_rows == 0:
        return act, torch.empty((0, rank), device=gate_2d.device, dtype=gate_2d.dtype)
    block_m = 32 if n_rows <= 2048 else 64
    num_warps = 4 if block_m == 32 else 8
    block_k = SWIGLU_LORA_K_ALIGN
    block_r = max(16, triton.next_power_of_2(rank))
    even_r = rank == block_r
    n_k_tiles = cols // block_k
    m_blocks = triton.cdiv(n_rows, block_m)
    split_k = max(1, min(8, n_k_tiles, triton.cdiv(384, max(1, m_blocks))))
    k_tiles_per_split = triton.cdiv(n_k_tiles, split_k)
    split_k = triton.cdiv(n_k_tiles, k_tiles_per_split)
    h_buf = (
        torch.empty((n_rows, rank), device=gate_2d.device, dtype=gate_2d.dtype)
        if split_k == 1
        else torch.empty((split_k, n_rows, rank), device=gate_2d.device, dtype=torch.float32)
    )
    act_arg = act if act is not None else gate_2d
    dev_idx = (gate_2d.device.index or 0) if gate_2d.is_cuda else -1
    align_or = (
        (gate_2d.data_ptr() | up_2d.data_ptr() | a_w.data_ptr() | act_arg.data_ptr() | h_buf.data_ptr()) & 15
    ) | ((n_rows | cols | rank | k_tiles_per_split | n_k_tiles) >> 31)
    key = (
        _silu_mul_lora_a_fwd_kernel,
        dev_idx,
        gate_2d.dtype,
        up_2d.dtype,
        a_w.dtype,
        h_buf.dtype,
        cols,
        rank,
        split_k,
        even_r,
        write_act,
        block_m,
        block_k,
        block_r,
        num_warps,
    )
    args = (gate_2d, up_2d, a_w, act_arg, h_buf, n_rows, cols, rank, k_tiles_per_split, n_k_tiles)
    if not try_direct_launch(_silu_mul_lora_a_fwd_kernel, m_blocks, split_k, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _silu_mul_lora_a_fwd_kernel,
            (m_blocks, split_k),
            key,
            dev_idx,
            align_or,
            args,
            {
                "SPLIT_K": split_k,
                "EVEN_R": even_r,
                "WRITE_ACT": write_act,
                "BLOCK_M": block_m,
                "BLOCK_K": block_k,
                "BLOCK_R": block_r,
                "num_warps": num_warps,
            },
        )
    h = h_buf if split_k == 1 else h_buf.sum(dim=0).to(gate_2d.dtype)
    return act, h


def silu_mul_bwd_lora(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    dact_2d: torch.Tensor | None,
    dh_2d: torch.Tensor | None,
    *,
    write_gate: bool,
    write_up: bool,
    write_a: bool,
    a_param_dtype: torch.dtype,
    rank: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Single-pass fused SwiGLU backward (from cuBLAS-computed ``dact_2d``) + ``d_a = dh.T @ silu_mul(gate, up)``."""
    gate_2d = gate_2d.contiguous()
    up_2d = up_2d.contiguous()
    if dact_2d is not None:
        dact_2d = dact_2d.contiguous()
    if dh_2d is not None:
        dh_2d = dh_2d.contiguous()
    n_rows, cols = gate_2d.shape
    if cols <= 0 or cols % SWIGLU_LORA_K_ALIGN != 0 or rank < 1 or rank > MAX_SWIGLU_LORA_RANK:
        raise ValueError(
            f"silu_mul_bwd_lora requires cols > 0 divisible by {SWIGLU_LORA_K_ALIGN} and "
            f"1 <= rank <= {MAX_SWIGLU_LORA_RANK}, got cols={cols}, rank={rank}"
        )
    if (write_gate or write_up) and dact_2d is None:
        raise ValueError("silu_mul_bwd_lora requires dact_2d when write_gate or write_up is True")
    if write_a and dh_2d is None:
        raise ValueError("silu_mul_bwd_lora requires dh_2d when write_a is True")
    dg = torch.empty_like(gate_2d) if write_gate else None
    du = torch.empty_like(up_2d) if write_up else None
    da: torch.Tensor | None = None
    if n_rows == 0:
        if write_a:
            da = torch.zeros((rank, cols), device=gate_2d.device, dtype=a_param_dtype)
        return dg, du, da
    if not (write_gate or write_up or write_a):
        return None, None, None
    block_m = 32 if n_rows < 2048 else 64
    num_warps = 4 if block_m == 32 else 8
    block_k = SWIGLU_LORA_K_ALIGN
    block_r = max(16, triton.next_power_of_2(rank))
    even_r = rank == block_r
    k_blocks = cols // block_k
    split_t = 1 if n_rows <= 1024 else (2 if n_rows <= 4096 else 4)
    rows_per_split = triton.cdiv(n_rows, split_t)
    split_t = triton.cdiv(n_rows, rows_per_split)
    has_dact = dact_2d is not None
    dact_arg = dact_2d if has_dact else gate_2d
    dh_arg = dh_2d if (write_a and dh_2d is not None) else gate_2d
    dg_arg = dg if dg is not None else gate_2d
    du_arg = du if du is not None else up_2d
    if write_a:
        da_buf = (
            torch.empty((rank, cols), device=gate_2d.device, dtype=a_param_dtype)
            if split_t == 1
            else torch.empty((split_t, rank, cols), device=gate_2d.device, dtype=torch.float32)
        )
    else:
        da_buf = gate_2d
    dev_idx = (gate_2d.device.index or 0) if gate_2d.is_cuda else -1
    align_or = (
        (
            gate_2d.data_ptr()
            | up_2d.data_ptr()
            | dact_arg.data_ptr()
            | dh_arg.data_ptr()
            | dg_arg.data_ptr()
            | du_arg.data_ptr()
            | da_buf.data_ptr()
        )
        & 15
    ) | ((n_rows | cols | rank | rows_per_split) >> 31)
    key = (
        _silu_mul_bwd_lora_kernel,
        dev_idx,
        gate_2d.dtype,
        up_2d.dtype,
        dact_arg.dtype,
        dh_arg.dtype,
        da_buf.dtype,
        cols,
        rank,
        has_dact,
        write_gate,
        write_up,
        write_a,
        split_t,
        even_r,
        block_m,
        block_k,
        block_r,
        num_warps,
    )
    args = (gate_2d, up_2d, dact_arg, dh_arg, dg_arg, du_arg, da_buf, n_rows, cols, rank, rows_per_split)
    if not try_direct_launch(_silu_mul_bwd_lora_kernel, k_blocks, split_t, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _silu_mul_bwd_lora_kernel,
            (k_blocks, split_t),
            key,
            dev_idx,
            align_or,
            args,
            {
                "HAS_DACT": has_dact,
                "WRITE_GATE": write_gate,
                "WRITE_UP": write_up,
                "WRITE_A": write_a,
                "SPLIT_T": split_t,
                "EVEN_R": even_r,
                "BLOCK_M": block_m,
                "BLOCK_K": block_k,
                "BLOCK_R": block_r,
                "num_warps": num_warps,
            },
        )
    if write_a:
        da = da_buf if split_t == 1 else da_buf.sum(dim=0).to(a_param_dtype)
    return dg, du, da


def sigmoid_gate_mul_lora_a_fwd(
    x_2d: torch.Tensor, gate_2d: torch.Tensor, a_w: torch.Tensor, *, write_gated: bool = True
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Fused ``gated = x * sigmoid(gate)`` and ``h = gated @ a_w.T`` in one HBM pass over ``[T, H]``."""
    x_2d = x_2d.contiguous()
    gate_2d = gate_2d.contiguous()
    a_w = a_w.contiguous()
    n_rows, cols = x_2d.shape
    rank = a_w.shape[0]
    if cols <= 0 or cols % SWIGLU_LORA_K_ALIGN != 0 or rank < 1 or rank > MAX_SWIGLU_LORA_RANK:
        raise ValueError(
            f"sigmoid_gate_mul_lora_a_fwd requires cols > 0 divisible by {SWIGLU_LORA_K_ALIGN} and "
            f"1 <= rank <= {MAX_SWIGLU_LORA_RANK}, got cols={cols}, rank={rank}"
        )
    gated = torch.empty_like(x_2d) if write_gated else None
    if n_rows == 0:
        return gated, torch.empty((0, rank), device=x_2d.device, dtype=x_2d.dtype)
    block_m = 32 if n_rows <= 2048 else 64
    num_warps = 4 if block_m == 32 else 8
    block_k = SWIGLU_LORA_K_ALIGN
    block_r = max(16, triton.next_power_of_2(rank))
    even_r = rank == block_r
    n_k_tiles = cols // block_k
    m_blocks = triton.cdiv(n_rows, block_m)
    split_k = max(1, min(8, n_k_tiles, triton.cdiv(384, max(1, m_blocks))))
    k_tiles_per_split = triton.cdiv(n_k_tiles, split_k)
    split_k = triton.cdiv(n_k_tiles, k_tiles_per_split)
    h_buf = (
        torch.empty((n_rows, rank), device=x_2d.device, dtype=x_2d.dtype)
        if split_k == 1
        else torch.empty((split_k, n_rows, rank), device=x_2d.device, dtype=torch.float32)
    )
    gated_arg = gated if gated is not None else x_2d
    dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
    align_or = (
        (x_2d.data_ptr() | gate_2d.data_ptr() | a_w.data_ptr() | gated_arg.data_ptr() | h_buf.data_ptr()) & 15
    ) | ((n_rows | cols | rank | k_tiles_per_split | n_k_tiles) >> 31)
    key = (
        _sigmoid_gate_mul_lora_a_fwd_kernel,
        dev_idx,
        x_2d.dtype,
        gate_2d.dtype,
        a_w.dtype,
        h_buf.dtype,
        cols,
        rank,
        split_k,
        even_r,
        write_gated,
        block_m,
        block_k,
        block_r,
        num_warps,
    )
    args = (x_2d, gate_2d, a_w, gated_arg, h_buf, n_rows, cols, rank, k_tiles_per_split, n_k_tiles)
    if not try_direct_launch(_sigmoid_gate_mul_lora_a_fwd_kernel, m_blocks, split_k, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _sigmoid_gate_mul_lora_a_fwd_kernel,
            (m_blocks, split_k),
            key,
            dev_idx,
            align_or,
            args,
            {
                "SPLIT_K": split_k,
                "EVEN_R": even_r,
                "WRITE_GATED": write_gated,
                "BLOCK_M": block_m,
                "BLOCK_K": block_k,
                "BLOCK_R": block_r,
                "num_warps": num_warps,
            },
        )
    h = h_buf if split_k == 1 else h_buf.sum(dim=0).to(x_2d.dtype)
    return gated, h


def sigmoid_gate_mul_bwd_lora(
    x_2d: torch.Tensor,
    gate_2d: torch.Tensor,
    dgated_2d: torch.Tensor | None,
    dh_2d: torch.Tensor | None,
    *,
    write_x: bool,
    write_gate: bool,
    write_a: bool,
    a_param_dtype: torch.dtype,
    rank: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Single-pass fused ``x * sigmoid(gate)`` backward (from cuBLAS ``dgated_2d``) + ``d_a = dh.T @ gated``."""
    x_2d = x_2d.contiguous()
    gate_2d = gate_2d.contiguous()
    if dgated_2d is not None:
        dgated_2d = dgated_2d.contiguous()
    if dh_2d is not None:
        dh_2d = dh_2d.contiguous()
    n_rows, cols = x_2d.shape
    if cols <= 0 or cols % SWIGLU_LORA_K_ALIGN != 0 or rank < 1 or rank > MAX_SWIGLU_LORA_RANK:
        raise ValueError(
            f"sigmoid_gate_mul_bwd_lora requires cols > 0 divisible by {SWIGLU_LORA_K_ALIGN} and "
            f"1 <= rank <= {MAX_SWIGLU_LORA_RANK}, got cols={cols}, rank={rank}"
        )
    if (write_x or write_gate) and dgated_2d is None:
        raise ValueError("sigmoid_gate_mul_bwd_lora requires dgated_2d when write_x or write_gate is True")
    if write_a and dh_2d is None:
        raise ValueError("sigmoid_gate_mul_bwd_lora requires dh_2d when write_a is True")
    dx = torch.empty_like(x_2d) if write_x else None
    dg = torch.empty_like(gate_2d) if write_gate else None
    da: torch.Tensor | None = None
    if n_rows == 0:
        if write_a:
            da = torch.zeros((rank, cols), device=x_2d.device, dtype=a_param_dtype)
        return dx, dg, da
    if not (write_x or write_gate or write_a):
        return None, None, None
    block_m = 32 if n_rows < 2048 else 64
    num_warps = 4 if block_m == 32 else 8
    block_k = SWIGLU_LORA_K_ALIGN
    block_r = max(16, triton.next_power_of_2(rank))
    even_r = rank == block_r
    k_blocks = cols // block_k
    split_t = 1 if n_rows <= 1024 else (2 if n_rows <= 4096 else 4)
    rows_per_split = triton.cdiv(n_rows, split_t)
    split_t = triton.cdiv(n_rows, rows_per_split)
    has_dgated = dgated_2d is not None
    dgated_arg = dgated_2d if has_dgated else x_2d
    dh_arg = dh_2d if (write_a and dh_2d is not None) else x_2d
    dx_arg = dx if dx is not None else x_2d
    dg_arg = dg if dg is not None else gate_2d
    if write_a:
        da_buf = (
            torch.empty((rank, cols), device=x_2d.device, dtype=a_param_dtype)
            if split_t == 1
            else torch.empty((split_t, rank, cols), device=x_2d.device, dtype=torch.float32)
        )
    else:
        da_buf = x_2d
    dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
    align_or = (
        (
            x_2d.data_ptr()
            | gate_2d.data_ptr()
            | dgated_arg.data_ptr()
            | dh_arg.data_ptr()
            | dx_arg.data_ptr()
            | dg_arg.data_ptr()
            | da_buf.data_ptr()
        )
        & 15
    ) | ((n_rows | cols | rank | rows_per_split) >> 31)
    key = (
        _sigmoid_gate_mul_bwd_lora_kernel,
        dev_idx,
        x_2d.dtype,
        gate_2d.dtype,
        dgated_arg.dtype,
        dh_arg.dtype,
        da_buf.dtype,
        cols,
        rank,
        has_dgated,
        write_x,
        write_gate,
        write_a,
        split_t,
        even_r,
        block_m,
        block_k,
        block_r,
        num_warps,
    )
    args = (x_2d, gate_2d, dgated_arg, dh_arg, dx_arg, dg_arg, da_buf, n_rows, cols, rank, rows_per_split)
    if not try_direct_launch(_sigmoid_gate_mul_bwd_lora_kernel, k_blocks, split_t, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _sigmoid_gate_mul_bwd_lora_kernel,
            (k_blocks, split_t),
            key,
            dev_idx,
            align_or,
            args,
            {
                "HAS_DGATED": has_dgated,
                "WRITE_X": write_x,
                "WRITE_GATE": write_gate,
                "WRITE_A": write_a,
                "SPLIT_T": split_t,
                "EVEN_R": even_r,
                "BLOCK_M": block_m,
                "BLOCK_K": block_k,
                "BLOCK_R": block_r,
                "num_warps": num_warps,
            },
        )
    if write_a:
        da = da_buf if split_t == 1 else da_buf.sum(dim=0).to(a_param_dtype)
    return dx, dg, da


def silu_mul_packed_bwd_with_act(
    packed_2d: torch.Tensor,
    dact_2d: torch.Tensor | None,
    *,
    write_dpacked: bool,
    write_act: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Single-pass packed SwiGLU backward (from ``packed_2d [T, 2*M]`` and ``dact_2d [T, M]``) optionally emitting
    forward ``act [T, M]`` in the same read pass for Full-SFT ``dW_down``."""
    packed_2d = packed_2d.contiguous()
    if dact_2d is not None:
        dact_2d = dact_2d.contiguous()
    n_rows, two_cols = packed_2d.shape
    if two_cols <= 0 or two_cols % 2 != 0:
        raise ValueError(f"silu_mul_packed_bwd_with_act requires even positive last dim, got {two_cols}")
    cols = two_cols // 2
    if write_dpacked and dact_2d is None:
        raise ValueError("silu_mul_packed_bwd_with_act requires dact_2d when write_dpacked is True")
    dpacked = torch.empty_like(packed_2d) if write_dpacked else None
    act_out = torch.empty((n_rows, cols), device=packed_2d.device, dtype=packed_2d.dtype) if write_act else None
    if n_rows == 0 or not (write_dpacked or write_act):
        return dpacked, act_out
    block = 1024
    num_warps = 8
    col_blocks = triton.cdiv(cols, block)
    dact_arg = dact_2d if dact_2d is not None else packed_2d
    dpacked_arg = dpacked if dpacked is not None else packed_2d
    act_arg = act_out if act_out is not None else packed_2d
    dev_idx = (packed_2d.device.index or 0) if packed_2d.is_cuda else -1
    align_or = ((packed_2d.data_ptr() | dact_arg.data_ptr() | dpacked_arg.data_ptr() | act_arg.data_ptr()) & 15) | (
        cols >> 31
    )
    key = (
        _silu_mul_packed_bwd_with_act_kernel,
        dev_idx,
        packed_2d.dtype,
        dact_arg.dtype,
        dpacked_arg.dtype,
        act_arg.dtype,
        write_dpacked,
        write_act,
        block,
        num_warps,
    )
    args = (packed_2d, dact_arg, dpacked_arg, act_arg, cols)
    if not try_direct_launch(
        _silu_mul_packed_bwd_with_act_kernel, n_rows, col_blocks, 1, key, dev_idx, align_or, args
    ):
        launch_triton_kernel(
            _silu_mul_packed_bwd_with_act_kernel,
            (n_rows, col_blocks),
            key,
            dev_idx,
            align_or,
            args,
            {"WRITE_DPACKED": write_dpacked, "WRITE_ACT": write_act, "BLOCK": block, "num_warps": num_warps},
        )
    return dpacked, act_out


def sigmoid_gate_mul_bwd_with_gated(
    x_2d: torch.Tensor,
    gate_2d: torch.Tensor,
    dgated_2d: torch.Tensor | None,
    *,
    write_x: bool,
    write_gate: bool,
    write_gated: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Single-pass sigmoid-gate backward optionally emitting forward ``gated = x * sigmoid(gate)`` in the same pass."""
    x_2d = x_2d.contiguous()
    gate_2d = gate_2d.contiguous()
    if dgated_2d is not None:
        dgated_2d = dgated_2d.contiguous()
    n_elems = x_2d.numel()
    if (write_x or write_gate) and dgated_2d is None:
        raise ValueError("sigmoid_gate_mul_bwd_with_gated requires dgated_2d when write_x or write_gate is True")
    dx = torch.empty_like(x_2d) if write_x else None
    dgate = torch.empty_like(gate_2d) if write_gate else None
    gated_out = torch.empty_like(x_2d) if write_gated else None
    if n_elems == 0 or not (write_x or write_gate or write_gated):
        return dx, dgate, gated_out
    block = 1024
    num_warps = 8
    grid_x = triton.cdiv(n_elems, block)
    dgated_arg = dgated_2d if dgated_2d is not None else x_2d
    dx_arg = dx if dx is not None else x_2d
    dgate_arg = dgate if dgate is not None else gate_2d
    gated_arg = gated_out if gated_out is not None else x_2d
    dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
    align_or = (
        (
            x_2d.data_ptr()
            | gate_2d.data_ptr()
            | dgated_arg.data_ptr()
            | dx_arg.data_ptr()
            | dgate_arg.data_ptr()
            | gated_arg.data_ptr()
        )
        & 15
    ) | (n_elems >> 31)
    key = (
        _sigmoid_gate_mul_bwd_with_gated_kernel,
        dev_idx,
        x_2d.dtype,
        gate_2d.dtype,
        dgated_arg.dtype,
        dx_arg.dtype,
        dgate_arg.dtype,
        gated_arg.dtype,
        write_x,
        write_gate,
        write_gated,
        block,
        num_warps,
    )
    args = (x_2d, gate_2d, dgated_arg, dx_arg, dgate_arg, gated_arg, n_elems)
    if not try_direct_launch(_sigmoid_gate_mul_bwd_with_gated_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _sigmoid_gate_mul_bwd_with_gated_kernel,
            (grid_x,),
            key,
            dev_idx,
            align_or,
            args,
            {
                "WRITE_X": write_x,
                "WRITE_GATE": write_gate,
                "WRITE_GATED": write_gated,
                "BLOCK": block,
                "num_warps": num_warps,
            },
        )
    return dx, dgate, gated_out


def build_muse_glimmer_warmup_units(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    sandwich_layouts: set[tuple[int, float, float]],
    post_res_layouts: set[tuple[int, float]],
    *,
    warm_trainable: bool = True,
    warm_frozen: bool = True,
    warm_frozen_l0: bool = True,
    warm_softcap: bool = True,
    warm_no_grad: bool = True,
    swiglu_lora_layouts: set[tuple[int, int, torch.dtype]] | None = None,
    sigmoid_gate_lora_layouts: set[tuple[int, int, torch.dtype]] | None = None,
) -> list:
    """Return rank-local warm-up callables for Muse Glimmer's Triton kernels (caller may combine & rotate)."""
    units = []
    for hidden, eps1, eps2 in sorted(sandwich_layouts):
        if hidden > MAX_SINGLE_PASS_NORM:
            continue
        if warm_trainable or warm_frozen:

            def _warm_sandwich_fwd(h=hidden, e1=eps1, e2=eps2):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w1 = torch.zeros(h, device=device, dtype=weight_dtype)
                w2 = torch.zeros(h, device=device, dtype=weight_dtype)
                _centered_norm_res_add_centered_norm_fwd_impl(res, x, w1, w2, e1, e2, write_rstd=True)

            _warm_sandwich_fwd._halo_warmup_weight = 7
            units.append(_warm_sandwich_fwd)
        if warm_trainable:

            def _warm_sandwich_bwd_train(h=hidden):
                z = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                rstd = torch.ones(1, device=device, dtype=torch.float32)
                _launch_centered_norm_res_add_centered_norm_bwd(
                    z,
                    z,
                    z,
                    z,
                    w,
                    w,
                    rstd,
                    rstd,
                    torch.empty_like(z),
                    torch.empty_like(z),
                    has_dres=True,
                    has_dnorm=True,
                    need_res=True,
                    need_x=True,
                    need_w1=True,
                    need_w2=True,
                )

            _warm_sandwich_bwd_train._halo_warmup_weight = 8
            units.append(_warm_sandwich_bwd_train)
        if warm_frozen:

            def _warm_sandwich_bwd_frozen(h=hidden):
                z = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                rstd = torch.ones(1, device=device, dtype=torch.float32)
                _launch_centered_norm_res_add_centered_norm_bwd(
                    z,
                    z,
                    z,
                    z,
                    w,
                    w,
                    rstd,
                    rstd,
                    torch.empty_like(z),
                    torch.empty_like(z),
                    has_dres=True,
                    has_dnorm=True,
                    need_res=True,
                    need_x=True,
                    need_w1=False,
                    need_w2=False,
                )

            _warm_sandwich_bwd_frozen._halo_warmup_weight = 8
            units.append(_warm_sandwich_bwd_frozen)
            if warm_frozen_l0:

                def _warm_sandwich_bwd_frozen_l0(h=hidden):
                    z = torch.zeros(1, h, device=device, dtype=dtype)
                    w = torch.zeros(h, device=device, dtype=weight_dtype)
                    rstd = torch.ones(1, device=device, dtype=torch.float32)
                    _launch_centered_norm_res_add_centered_norm_bwd(
                        z,
                        z,
                        z,
                        z,
                        w,
                        w,
                        rstd,
                        rstd,
                        z,
                        torch.empty_like(z),
                        has_dres=True,
                        has_dnorm=True,
                        need_res=False,
                        need_x=True,
                        need_w1=False,
                        need_w2=False,
                    )

                _warm_sandwich_bwd_frozen_l0._halo_warmup_weight = 8
                units.append(_warm_sandwich_bwd_frozen_l0)
        if warm_no_grad:

            def _warm_sandwich_ng(h=hidden, e1=eps1, e2=eps2):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w1 = torch.zeros(h, device=device, dtype=weight_dtype)
                w2 = torch.zeros(h, device=device, dtype=weight_dtype)
                with torch.no_grad():
                    centered_rms_norm_residual_add_centered_rms_norm(res, x, w1, w2, e1, e2)

            _warm_sandwich_ng._halo_warmup_weight = 5
            units.append(_warm_sandwich_ng)

    for hidden, eps in sorted(post_res_layouts):
        if hidden > MAX_SINGLE_PASS_NORM:
            continue
        if warm_trainable or warm_frozen:

            def _warm_post_res_fwd(h=hidden, e=eps):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                _centered_norm_res_add_fwd_impl(res, x, w, e, write_rstd=True)

            _warm_post_res_fwd._halo_warmup_weight = 6
            units.append(_warm_post_res_fwd)
        if warm_trainable:

            def _warm_post_res_bwd_train(h=hidden):
                z = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                rstd = torch.ones(1, device=device, dtype=torch.float32)
                _launch_centered_norm_res_add_bwd(z, z, w, rstd, torch.empty_like(z), need_x=True, need_w=True)

            _warm_post_res_bwd_train._halo_warmup_weight = 7
            units.append(_warm_post_res_bwd_train)
        if warm_frozen:

            def _warm_post_res_bwd_frozen(h=hidden):
                z = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                rstd = torch.ones(1, device=device, dtype=torch.float32)
                _launch_centered_norm_res_add_bwd(z, z, w, rstd, torch.empty_like(z), need_x=True, need_w=False)

            _warm_post_res_bwd_frozen._halo_warmup_weight = 7
            units.append(_warm_post_res_bwd_frozen)
        if warm_no_grad:

            def _warm_post_res_ng(h=hidden, e=eps):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                with torch.no_grad():
                    centered_rms_norm_residual_add(res, x, w, e)

            _warm_post_res_ng._halo_warmup_weight = 4
            units.append(_warm_post_res_ng)

    if warm_softcap:

        def _warm_sc(wng=warm_no_grad):
            x = torch.zeros(1, 64, device=device, dtype=dtype, requires_grad=True)
            y = fused_scale_softcap(x, 0.2, 20.0)
            torch.autograd.grad(y, (x,), torch.ones_like(y))
            if wng:
                with torch.no_grad():
                    fused_scale_softcap(x, 0.2, 20.0)
            a_idx = torch.zeros(1, device=device, dtype=torch.int64)
            inv = torch.tensor([0, -1], device=device, dtype=torch.int32)
            with torch.no_grad():
                scatter_active_rows(x, a_idx, inv, 2)

        _warm_sc._halo_warmup_weight = 4
        units.append(_warm_sc)

    if swiglu_lora_layouts:
        for cols, rank, a_dtype in sorted(swiglu_lora_layouts, key=lambda x: (x[0], x[1], str(x[2]))):
            if cols <= 0 or cols % SWIGLU_LORA_K_ALIGN != 0 or rank < 1 or rank > MAX_SWIGLU_LORA_RANK:
                continue

            def _warm_swiglu_lora(c=cols, r=rank, ad=a_dtype):
                g = torch.zeros(32, c, device=device, dtype=dtype)
                u = torch.zeros(32, c, device=device, dtype=dtype)
                a = torch.zeros(r, c, device=device, dtype=dtype)
                dh = torch.zeros(32, r, device=device, dtype=dtype)
                silu_mul_lora_a_fwd(g, u, a, write_act=True)
                silu_mul_lora_a_fwd(g, u, a, write_act=False)
                silu_mul_bwd_lora(g, u, g, dh, write_gate=True, write_up=True, write_a=True, a_param_dtype=ad, rank=r)

            _warm_swiglu_lora._halo_warmup_weight = 7
            units.append(_warm_swiglu_lora)

    if sigmoid_gate_lora_layouts:
        for cols, rank, a_dtype in sorted(sigmoid_gate_lora_layouts, key=lambda x: (x[0], x[1], str(x[2]))):
            if cols <= 0 or cols % SWIGLU_LORA_K_ALIGN != 0 or rank < 1 or rank > MAX_SWIGLU_LORA_RANK:
                continue

            def _warm_sigmoid_gate_lora(c=cols, r=rank, ad=a_dtype):
                x = torch.zeros(32, c, device=device, dtype=dtype)
                g = torch.zeros(32, c, device=device, dtype=dtype)
                a = torch.zeros(r, c, device=device, dtype=dtype)
                dh = torch.zeros(32, r, device=device, dtype=dtype)
                sigmoid_gate_mul_lora_a_fwd(x, g, a, write_gated=True)
                sigmoid_gate_mul_bwd_lora(
                    x, g, x, dh, write_x=True, write_gate=True, write_a=True, a_param_dtype=ad, rank=r
                )
                sigmoid_gate_mul_bwd_with_gated(x, g, None, write_x=False, write_gate=False, write_gated=True)

            _warm_sigmoid_gate_lora._halo_warmup_weight = 6
            units.append(_warm_sigmoid_gate_lora)

    if warm_trainable:

        def _warm_sigmoid_gate_full():
            x = torch.zeros(32, 64, device=device, dtype=dtype)
            g = torch.zeros(32, 64, device=device, dtype=dtype)
            sigmoid_gate_mul_bwd_with_gated(x, g, None, write_x=False, write_gate=False, write_gated=True)
            sigmoid_gate_mul_bwd_with_gated(x, g, x, write_x=True, write_gate=True, write_gated=False)

        _warm_sigmoid_gate_full._halo_warmup_weight = 4
        units.append(_warm_sigmoid_gate_full)

    return units


def warm_muse_glimmer_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    sandwich_layouts: set[tuple[int, float, float]],
    post_res_layouts: set[tuple[int, float]],
    *,
    warm_trainable: bool = True,
    warm_frozen: bool = True,
    warm_softcap: bool = True,
    warm_no_grad: bool = True,
) -> None:
    """Compile reachable Muse Glimmer Triton kernels on one synthetic row. Rank-local; rotates by ``LOCAL_RANK``."""
    units = build_muse_glimmer_warmup_units(
        device,
        dtype,
        weight_dtype,
        sandwich_layouts,
        post_res_layouts,
        warm_trainable=warm_trainable,
        warm_frozen=warm_frozen,
        warm_softcap=warm_softcap,
        warm_no_grad=warm_no_grad,
    )
    for unit in _rotated_for_local_rank(units):
        unit()
