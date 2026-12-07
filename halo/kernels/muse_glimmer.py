"""Triton kernels for Muse Glimmer: fused ``(1 + w)`` centered sandwich RMSNorm + residual-add blocks (single-pass
register-resident up to H=8192, covering Muse Glimmer's H=6656) and fused logit scale + softcap for full-logits
GRPO/eval forwards. Every kernel is deterministic (atomic-free) with dynamic row counts unspecialized."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

MAX_SINGLE_PASS_NORM = 8192
MAX_SWIGLU_LORA_RANK = 128
SWIGLU_LORA_K_ALIGN = 64
_MAX_WEIGHT_GRAD_BLOCKS = 256
_SOFTCAP_BLOCK = 4096
_SCATTER_ROWS_BLOCK = 4096
# Verified against upstream MuseGlimmerTextCenteredRMSNorm: `output * (1.0 + self.weight.float())`.
_CENTERED_ADD_IN_WEIGHT_DTYPE = False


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


@triton.jit(do_not_specialize=["n_rows"])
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
    WRITE_RSTD: tl.constexpr,
    EVEN_H: tl.constexpr,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    row_base = row * hidden
    if EVEN_H:
        x = tl.load(x_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
    else:
        x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_hidden + eps)
    if WRITE_RSTD:
        tl.store(rstd_ptr + row, rstd, eviction_policy="evict_first")
    s = _load_centered_scale(w_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
    out_dtype = out_ptr.dtype.element_ty
    normed = (x * rstd * s).to(out_dtype).to(tl.float32)
    if EVEN_H:
        res = tl.load(res_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
    else:
        res = tl.load(res_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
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

    if pid >= n_rows or not WRITE_X:
        return
    row_base = pid * hidden
    if EVEN_H:
        dy = tl.load(dy_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
        x = tl.load(x_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
    else:
        dy = tl.load(dy_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.load(rstd_ptr + pid, eviction_policy="evict_first")
    dys = dy * s
    c = tl.sum(dys * x, axis=0) * inv_hidden * rstd * rstd
    dx = ((dys - x * c) * rstd).to(dx_ptr.dtype.element_ty)
    if EVEN_H:
        tl.store(dx_ptr + row_base + cols, dx, eviction_policy="evict_first")
    else:
        tl.store(dx_ptr + row_base + cols, dx, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows"])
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
    WRITE_RSTD: tl.constexpr,
    EVEN_H: tl.constexpr,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    row_base = row * hidden
    out_dtype = res_out_ptr.dtype.element_ty
    if EVEN_H:
        x = tl.load(x_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
    else:
        x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd1 = tl.rsqrt(tl.sum(x * x, axis=0) * inv_hidden + eps1)
    s1 = _load_centered_scale(w1_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
    norm1 = (x * rstd1 * s1).to(out_dtype).to(tl.float32)
    if EVEN_H:
        res = tl.load(res_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
    else:
        res = tl.load(res_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    res_out = (res + norm1).to(out_dtype)
    if EVEN_H:
        tl.store(res_out_ptr + row_base + cols, res_out, eviction_policy="evict_first")
    else:
        tl.store(res_out_ptr + row_base + cols, res_out, mask=mask, eviction_policy="evict_first")
    res_f = res_out.to(tl.float32)
    rstd2 = tl.rsqrt(tl.sum(res_f * res_f, axis=0) * inv_hidden + eps2)
    s2 = _load_centered_scale(w2_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
    norm2 = (res_f * rstd2 * s2).to(out_dtype)

    if WRITE_RSTD:
        tl.store(rstd1_ptr + row, rstd1, eviction_policy="evict_first")
        tl.store(rstd2_ptr + row, rstd2, eviction_policy="evict_first")
    if EVEN_H:
        tl.store(norm_out_ptr + row_base + cols, norm2, eviction_policy="evict_first")
    else:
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
    dres_dtype = dres_ptr.dtype.element_ty
    dx_dtype = dx_ptr.dtype.element_ty

    # Keep Stage 1 (norm2/res_f/s2/dnorm_o/dres_o) and Stage 2 (norm1/x/s1) live ranges disjoint so H=6656
    # (BLOCK=8192, 16 warps) holds <=5 live fp32 vectors/thread and avoids local-memory register spills.
    if WRITE_W1 or WRITE_W2:
        row_start = pid * rows_per_block
        row_end = tl.minimum(row_start + rows_per_block, n_rows)
        dw1_acc = tl.zeros([BLOCK], dtype=tl.float32)
        dw2_acc = tl.zeros([BLOCK], dtype=tl.float32)
        for row in range(row_start, row_end):
            row_base = row * hidden
            if HAS_DNORM_OUT:
                if EVEN_H:
                    res_f = tl.load(res_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
                    dnorm_o = tl.load(dnorm_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
                else:
                    res_f = tl.load(
                        res_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    dnorm_o = tl.load(
                        dnorm_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                rstd2 = tl.load(rstd2_ptr + row, eviction_policy="evict_first")
                if WRITE_W2:
                    dw2_acc += dnorm_o * (res_f * rstd2)
                s2 = _load_centered_scale(w2_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
                g2s2 = dnorm_o * s2
                c2 = tl.sum(g2s2 * res_f, axis=0) * inv_hidden * rstd2 * rstd2
                d_res_total = (g2s2 - res_f * c2) * rstd2
                if HAS_DRES_OUT:
                    if EVEN_H:
                        d_res_total += tl.load(dres_out_ptr + row_base + cols, eviction_policy="evict_first").to(
                            tl.float32
                        )
                    else:
                        d_res_total += tl.load(
                            dres_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
            elif HAS_DRES_OUT:
                if EVEN_H:
                    d_res_total = tl.load(dres_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
                else:
                    d_res_total = tl.load(
                        dres_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
            else:
                d_res_total = tl.zeros([BLOCK], dtype=tl.float32)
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
            if WRITE_W1 or WRITE_X:
                if EVEN_H:
                    x = tl.load(x_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
                else:
                    x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                rstd1 = tl.load(rstd1_ptr + row, eviction_policy="evict_first")
                if WRITE_W1:
                    dw1_acc += d_res_total * (x * rstd1)
                if WRITE_X:
                    s1 = _load_centered_scale(w1_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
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

    if pid >= n_rows:
        return
    row_base = pid * hidden
    if HAS_DNORM_OUT:
        if EVEN_H:
            res_f = tl.load(res_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
            dnorm_o = tl.load(dnorm_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            res_f = tl.load(res_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dnorm_o = tl.load(dnorm_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        rstd2 = tl.load(rstd2_ptr + pid, eviction_policy="evict_first")
        s2 = _load_centered_scale(w2_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
        g2s2 = dnorm_o * s2
        c2 = tl.sum(g2s2 * res_f, axis=0) * inv_hidden * rstd2 * rstd2
        d_res_total = (g2s2 - res_f * c2) * rstd2
        if HAS_DRES_OUT:
            if EVEN_H:
                d_res_total += tl.load(dres_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
            else:
                d_res_total += tl.load(
                    dres_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
    elif HAS_DRES_OUT:
        if EVEN_H:
            d_res_total = tl.load(dres_out_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            d_res_total = tl.load(
                dres_out_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
    else:
        d_res_total = tl.zeros([BLOCK], dtype=tl.float32)
    if WRITE_RES:
        if EVEN_H:
            tl.store(dres_ptr + row_base + cols, d_res_total.to(dres_dtype), eviction_policy="evict_first")
        else:
            tl.store(dres_ptr + row_base + cols, d_res_total.to(dres_dtype), mask=mask, eviction_policy="evict_first")
    if WRITE_X:
        if EVEN_H:
            x = tl.load(x_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            x = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd1 = tl.load(rstd1_ptr + pid, eviction_policy="evict_first")
        s1 = _load_centered_scale(w1_ptr, cols, mask, EVEN_H, ADD_IN_WEIGHT_DTYPE)
        g1s1 = d_res_total * s1
        c1 = tl.sum(g1s1 * x, axis=0) * inv_hidden * rstd1 * rstd1
        dx = ((g1s1 - x * c1) * rstd1).to(dx_dtype)
        if EVEN_H:
            tl.store(dx_ptr + row_base + cols, dx, eviction_policy="evict_first")
        else:
            tl.store(dx_ptr + row_base + cols, dx, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_blocks", "hidden"])
def _reduce_dw_part_kernel(
    dw1_part_ptr,
    dw1_out_ptr,
    dw2_part_ptr,
    dw2_out_ptr,
    n_blocks,
    hidden,
    TWO_WEIGHTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    col_start = tl.program_id(0).to(tl.int64) * BLOCK
    cols = col_start + tl.arange(0, BLOCK)
    mask = cols < hidden
    acc1 = tl.zeros([BLOCK], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK], dtype=tl.float32)
    for b in range(0, n_blocks):
        off = b * hidden + cols
        acc1 += tl.load(dw1_part_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first")
        if TWO_WEIGHTS:
            acc2 += tl.load(dw2_part_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first")
    tl.store(dw1_out_ptr + cols, acc1.to(dw1_out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
    if TWO_WEIGHTS:
        tl.store(dw2_out_ptr + cols, acc2.to(dw2_out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")


def _reduce_dw_parts(
    dw1_part: torch.Tensor,
    w1_dtype: torch.dtype,
    dw2_part: torch.Tensor | None = None,
    w2_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sum ``[n_blocks, hidden]`` partial fp32 weight grads and cast to ``w_dtype`` in one direct Triton launch."""
    n_blocks, hidden = dw1_part.shape
    dw1_out = torch.empty((hidden,), device=dw1_part.device, dtype=w1_dtype)
    two_weights = dw2_part is not None and w2_dtype is not None
    dw2_out = torch.empty((hidden,), device=dw1_part.device, dtype=w2_dtype) if two_weights else dw1_out
    dw2_in = dw2_part if two_weights else dw1_part
    block = 256
    grid_x = triton.cdiv(hidden, block)
    dev_idx = (dw1_part.device.index or 0) if dw1_part.is_cuda else -1
    align_or = ((dw1_part.data_ptr() | dw1_out.data_ptr() | dw2_in.data_ptr() | dw2_out.data_ptr()) & 15) | (
        (n_blocks | hidden) >> 31
    )
    key = (_reduce_dw_part_kernel, dev_idx, dw1_out.dtype, dw2_out.dtype, two_weights, block)
    args = (dw1_part, dw1_out, dw2_in, dw2_out, n_blocks, hidden)
    if not try_direct_launch(_reduce_dw_part_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _reduce_dw_part_kernel,
            (grid_x,),
            key,
            dev_idx,
            align_or,
            args,
            {"TWO_WEIGHTS": two_weights, "BLOCK": block, "num_warps": 4},
        )
    return dw1_out, (dw2_out if two_weights else None)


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
    act_dtype = act_ptr.dtype.element_ty
    h_acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    row_base = m_offs[:, None] * cols
    for k_tile in range(k_start, k_end):
        k_offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
        ptrs = row_base + k_offs[None, :]
        g = tl.load(g_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(u_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        act_low = ((g * tl.sigmoid(g)) * u).to(act_dtype)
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
    dact_base_ptr,
    dh_ptr,
    a_ptr,
    dg_ptr,
    du_ptr,
    da_out_ptr,
    n_rows,
    cols,
    rank,
    rows_per_split,
    HAS_DACT_BASE: tl.constexpr,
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
    a_ptrs = r_offs[:, None] * cols + k_offs[None, :]
    a_tile = (tl.load(a_ptr + a_ptrs) if EVEN_R else tl.load(a_ptr + a_ptrs, mask=r_mask[:, None], other=0.0)).to(
        act_dtype
    )
    t_start = pid_t * rows_per_split
    t_end = tl.minimum(t_start + rows_per_split, n_rows)
    da_acc = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
    for row_base in range(t_start, t_end, BLOCK_M):
        m_offs = row_base + tl.arange(0, BLOCK_M)
        m_mask = m_offs < t_end
        dh_mask = m_mask[:, None] if EVEN_R else (m_mask[:, None] & r_mask[None, :])
        dh_tile = tl.load(dh_ptr + m_offs[:, None] * rank + r_offs[None, :], mask=dh_mask, other=0.0).to(act_dtype)
        ptrs = m_offs[:, None] * cols + k_offs[None, :]
        g = tl.load(g_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(u_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        if WRITE_A:
            act_low = (silu_g * u).to(act_dtype)
            da_acc = tl.dot(tl.trans(dh_tile), act_low, acc=da_acc)
        if WRITE_GATE or WRITE_UP:
            dout = tl.dot(dh_tile, a_tile)
            if HAS_DACT_BASE:
                dout += tl.load(
                    dact_base_ptr + ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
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
        block, even_h, num_warps = _norm_launch(hidden)
        dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
        rstd_arg = rstd if rstd is not None else x_2d
        align_or = (
            (res_2d.data_ptr() | x_2d.data_ptr() | w_1d.data_ptr() | out.data_ptr() | rstd_arg.data_ptr()) & 15
        ) | ((n_rows | hidden) >> 31)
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
        args = (res_2d, x_2d, w_1d, out, rstd_arg, n_rows, hidden, 1.0 / hidden, eps)
        if not try_direct_launch(_centered_norm_res_add_fwd_kernel, n_rows, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _centered_norm_res_add_fwd_kernel,
                (n_rows,),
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


class _CenteredRMSNormResidualAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        x_2d, w_1d, out, rstd = _centered_norm_res_add_fwd_impl(residual, x, weight, eps, write_rstd=True)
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
            return dres, None, None, None
        dy_2d = grad_out.contiguous().view(n_rows, hidden)
        dx = torch.empty_like(x_2d) if need_x else x_2d
        dw: torch.Tensor | None = None
        if n_rows > 0:
            block, even_h, num_warps = _norm_launch(hidden)
            dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
            if need_w:
                n_blocks = max(1, min(triton.cdiv(n_rows, 8), _MAX_WEIGHT_GRAD_BLOCKS, n_rows))
                rows_per_block = triton.cdiv(n_rows, n_blocks)
                n_blocks = triton.cdiv(n_rows, rows_per_block)
                dw_part = torch.empty((n_blocks, hidden), device=x_2d.device, dtype=torch.float32)
                grid_x = n_blocks
            else:
                rows_per_block = 1
                dw_part = x_2d
                grid_x = n_rows
            align_or = (
                (
                    dy_2d.data_ptr()
                    | x_2d.data_ptr()
                    | w_1d.data_ptr()
                    | rstd.data_ptr()
                    | dx.data_ptr()
                    | dw_part.data_ptr()
                )
                & 15
            ) | ((n_rows | hidden | rows_per_block) >> 31)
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
            args = (dy_2d, x_2d, w_1d, rstd, dx, dw_part, n_rows, hidden, 1.0 / hidden, rows_per_block)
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
            if need_w:
                dw, _ = _reduce_dw_parts(dw_part, ctx.w_dtype)
        elif need_w:
            dw = torch.zeros_like(w_1d, dtype=ctx.w_dtype)
        return dres, dx.view(ctx.x_shape) if need_x else None, dw, None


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
        block, even_h, num_warps = _norm_launch(hidden)
        dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
        r1_arg = rstd1 if rstd1 is not None else x_2d
        r2_arg = rstd2 if rstd2 is not None else x_2d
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
        ) | ((n_rows | hidden) >> 31)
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
        )
        if not try_direct_launch(
            _centered_norm_res_add_centered_norm_fwd_kernel, n_rows, 1, 1, key, dev_idx, align_or, args
        ):
            launch_triton_kernel(
                _centered_norm_res_add_centered_norm_fwd_kernel,
                (n_rows,),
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_2d, w1_1d, w2_1d, res_out_2d, res_out, norm_out, rstd1, rstd2 = (
            _centered_norm_res_add_centered_norm_fwd_impl(
                residual, x, post_weight, pre_weight, norm1_eps, norm2_eps, write_rstd=True
            )
        )
        ctx.save_for_backward(x_2d, res_out_2d, w1_1d, w2_1d, rstd1, rstd2)
        ctx.x_shape = x.shape
        ctx.res_dtype = residual.dtype
        ctx.w1_dtype = post_weight.dtype
        ctx.w2_dtype = pre_weight.dtype
        return res_out, norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res_out: torch.Tensor | None, grad_norm_out: torch.Tensor | None):
        x_2d, res_out_2d, w1_1d, w2_1d, rstd1, rstd2 = ctx.saved_tensors
        hidden = x_2d.shape[-1]
        n_rows = x_2d.shape[0]
        need_res, need_x, need_w1, need_w2 = ctx.needs_input_grad[:4]
        has_dres = grad_res_out is not None
        has_dnorm = grad_norm_out is not None
        if not (need_res or need_x or need_w1 or need_w2) or not (has_dres or has_dnorm):
            return None, None, None, None, None, None
        dres_o_2d = grad_res_out.contiguous().view(n_rows, hidden) if has_dres else x_2d
        dnorm_o_2d = grad_norm_out.contiguous().view(n_rows, hidden) if has_dnorm else x_2d
        dres = torch.empty((n_rows, hidden), device=x_2d.device, dtype=ctx.res_dtype) if need_res else x_2d
        dx = torch.empty_like(x_2d) if need_x else x_2d
        dw1: torch.Tensor | None = None
        dw2: torch.Tensor | None = None
        if n_rows > 0:
            block, even_h, num_warps = _norm_launch(hidden)
            dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
            if need_w1 or need_w2:
                n_blocks = max(1, min(triton.cdiv(n_rows, 8), _MAX_WEIGHT_GRAD_BLOCKS, n_rows))
                rows_per_block = triton.cdiv(n_rows, n_blocks)
                n_blocks = triton.cdiv(n_rows, rows_per_block)
                dw1_part = (
                    torch.empty((n_blocks, hidden), device=x_2d.device, dtype=torch.float32) if need_w1 else x_2d
                )
                dw2_part = (
                    torch.empty((n_blocks, hidden), device=x_2d.device, dtype=torch.float32) if need_w2 else x_2d
                )
                grid_x = n_blocks
            else:
                rows_per_block = 1
                dw1_part = x_2d
                dw2_part = x_2d
                grid_x = n_rows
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
            if need_w1 and need_w2:
                dw1, dw2 = _reduce_dw_parts(dw1_part, ctx.w1_dtype, dw2_part, ctx.w2_dtype)
            elif need_w1:
                dw1, _ = _reduce_dw_parts(dw1_part, ctx.w1_dtype)
            elif need_w2:
                dw2, _ = _reduce_dw_parts(dw2_part, ctx.w2_dtype)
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
        )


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
    residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Fused ``residual + centered_rms_norm(x, weight, eps)`` in a single HBM pass for ``hidden <= 8192``."""
    if not torch.is_grad_enabled():
        return _centered_norm_res_add_fwd_impl(residual, x, weight, eps, write_rstd=False)[2]
    return _CenteredRMSNormResidualAdd.apply(residual, x, weight, eps)


@torch.compiler.disable
def centered_rms_norm_residual_add_centered_rms_norm(
    residual: torch.Tensor,
    x: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    norm1_eps: float,
    norm2_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``post_attention_layernorm`` + residual add + ``pre_feedforward_layernorm`` returning
    ``(residual_out, normed_out)`` in a single HBM pass for ``hidden <= 8192``."""
    if not torch.is_grad_enabled():
        return _centered_norm_res_add_centered_norm_fwd_impl(
            residual, x, post_weight, pre_weight, norm1_eps, norm2_eps, write_rstd=False
        )[4:6]
    return _CenteredRMSNormResidualAddCenteredNorm.apply(residual, x, post_weight, pre_weight, norm1_eps, norm2_eps)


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
    gate_2d: torch.Tensor, up_2d: torch.Tensor, a_w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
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
    act = torch.empty_like(gate_2d)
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
    dev_idx = (gate_2d.device.index or 0) if gate_2d.is_cuda else -1
    align_or = ((gate_2d.data_ptr() | up_2d.data_ptr() | a_w.data_ptr() | act.data_ptr() | h_buf.data_ptr()) & 15) | (
        (n_rows | cols | rank | k_tiles_per_split | n_k_tiles) >> 31
    )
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
        block_m,
        block_k,
        block_r,
        num_warps,
    )
    args = (gate_2d, up_2d, a_w, act, h_buf, n_rows, cols, rank, k_tiles_per_split, n_k_tiles)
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
    dact_base_2d: torch.Tensor | None,
    dh_2d: torch.Tensor,
    a_w: torch.Tensor,
    *,
    write_gate: bool,
    write_up: bool,
    write_a: bool,
    a_param_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Single-pass fused SwiGLU backward + ``d_act_lora = dh @ a_w`` + ``d_a = dh.T @ silu_mul(gate, up)``."""
    gate_2d = gate_2d.contiguous()
    up_2d = up_2d.contiguous()
    dh_2d = dh_2d.contiguous()
    a_w = a_w.contiguous()
    if dact_base_2d is not None:
        dact_base_2d = dact_base_2d.contiguous()
    n_rows, cols = gate_2d.shape
    rank = a_w.shape[0]
    if cols <= 0 or cols % SWIGLU_LORA_K_ALIGN != 0 or rank < 1 or rank > MAX_SWIGLU_LORA_RANK:
        raise ValueError(
            f"silu_mul_bwd_lora requires cols > 0 divisible by {SWIGLU_LORA_K_ALIGN} and "
            f"1 <= rank <= {MAX_SWIGLU_LORA_RANK}, got cols={cols}, rank={rank}"
        )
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
    has_base = dact_base_2d is not None
    base_arg = dact_base_2d if has_base else gate_2d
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
            | base_arg.data_ptr()
            | dh_2d.data_ptr()
            | a_w.data_ptr()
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
        base_arg.dtype,
        dh_2d.dtype,
        a_w.dtype,
        da_buf.dtype,
        cols,
        rank,
        has_base,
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
    args = (gate_2d, up_2d, base_arg, dh_2d, a_w, dg_arg, du_arg, da_buf, n_rows, cols, rank, rows_per_split)
    if not try_direct_launch(_silu_mul_bwd_lora_kernel, k_blocks, split_t, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _silu_mul_bwd_lora_kernel,
            (k_blocks, split_t),
            key,
            dev_idx,
            align_or,
            args,
            {
                "HAS_DACT_BASE": has_base,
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


def build_muse_glimmer_warmup_units(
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
) -> list:
    """Return rank-local warm-up callables for Muse Glimmer's Triton kernels (caller may combine & rotate)."""
    units = []
    for hidden, eps1, eps2 in sorted(sandwich_layouts):
        if hidden > MAX_SINGLE_PASS_NORM:
            continue
        if warm_trainable:

            def _warm_sandwich_train(h=hidden, e1=eps1, e2=eps2):
                res = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                x = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                w1 = torch.zeros(h, device=device, dtype=weight_dtype, requires_grad=True)
                w2 = torch.zeros(h, device=device, dtype=weight_dtype, requires_grad=True)
                r_o, n_o = centered_rms_norm_residual_add_centered_rms_norm(res, x, w1, w2, e1, e2)
                torch.autograd.grad((r_o, n_o), (res, x, w1, w2), (torch.ones_like(r_o), torch.ones_like(n_o)))

            units.append(_warm_sandwich_train)
        if warm_frozen:

            def _warm_sandwich_frozen(h=hidden, e1=eps1, e2=eps2):
                res = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                x = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                w1 = torch.zeros(h, device=device, dtype=weight_dtype)
                w2 = torch.zeros(h, device=device, dtype=weight_dtype)
                r_f, n_f = centered_rms_norm_residual_add_centered_rms_norm(res, x, w1, w2, e1, e2)
                torch.autograd.grad((r_f, n_f), (res, x), (torch.ones_like(r_f), torch.ones_like(n_f)))

            def _warm_sandwich_frozen_l0(h=hidden, e1=eps1, e2=eps2):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                w1 = torch.zeros(h, device=device, dtype=weight_dtype)
                w2 = torch.zeros(h, device=device, dtype=weight_dtype)
                r_l0, n_l0 = centered_rms_norm_residual_add_centered_rms_norm(res, x, w1, w2, e1, e2)
                torch.autograd.grad((r_l0, n_l0), (x,), (torch.ones_like(r_l0), torch.ones_like(n_l0)))

            units.extend((_warm_sandwich_frozen, _warm_sandwich_frozen_l0))
        if warm_no_grad:

            def _warm_sandwich_ng(h=hidden, e1=eps1, e2=eps2):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w1 = torch.zeros(h, device=device, dtype=weight_dtype)
                w2 = torch.zeros(h, device=device, dtype=weight_dtype)
                with torch.no_grad():
                    centered_rms_norm_residual_add_centered_rms_norm(res, x, w1, w2, e1, e2)

            units.append(_warm_sandwich_ng)

    for hidden, eps in sorted(post_res_layouts):
        if hidden > MAX_SINGLE_PASS_NORM:
            continue
        if warm_trainable:

            def _warm_post_res_train(h=hidden, e=eps):
                res = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                x = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                w = torch.zeros(h, device=device, dtype=weight_dtype, requires_grad=True)
                o = centered_rms_norm_residual_add(res, x, w, e)
                torch.autograd.grad(o, (res, x, w), torch.ones_like(o))

            units.append(_warm_post_res_train)
        if warm_frozen:

            def _warm_post_res_frozen(h=hidden, e=eps):
                res = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                x = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                o_f = centered_rms_norm_residual_add(res, x, w, e)
                torch.autograd.grad(o_f, (res, x), torch.ones_like(o_f))

            units.append(_warm_post_res_frozen)
        if warm_no_grad:

            def _warm_post_res_ng(h=hidden, e=eps):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                with torch.no_grad():
                    centered_rms_norm_residual_add(res, x, w, e)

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

        units.append(_warm_sc)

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
