"""Triton kernels for Muse Spark's centered and input-scaled RMSNorms, fp32-mixed residual gates, fused post-norm +
residual-gate blocks, and fused attention QK-norm/RoPE (contiguous BTHD) and O-norm/sigmoid-gate ops. Every program is
atomic-free (deterministic) with dynamic row/sequence counts unspecialized so variable shapes never recompile mid-run."""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.hyper_connection import require_shape
from halo.kernels.rms_norm import reduce_dw_part
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

# Single-pass register-resident ceiling for 1-D row norms (covers Muse Spark H=8192 and H_moe=4096 in one HBM pass).
MAX_SINGLE_PASS_NORM = 8192
_MULTI_PASS_NORM_BLOCK = 1024
_RESIDUAL_BLOCK = 1024
_SPLIT3_BLOCK_0 = 4096
_SPLIT3_BLOCK_1 = 2048
_SPLIT3_BLOCK_2 = 512
_SPLIT3_HIDDEN = _SPLIT3_BLOCK_0 + _SPLIT3_BLOCK_1 + _SPLIT3_BLOCK_2
_SPLIT3_NUM_WARPS = 16
# Single-pass register-resident ceiling for fused post_expert_norm + MoEWeightedUnpermute (Muse Spark H_moe=4096).
MAX_FUSED_POST_EXPERT_HIDDEN = 4096
# Rows whose fp32 products a weight/gate gradient accumulates at once.
_WEIGHT_GRAD_ROWS = 4096
# Cap partial-sum CTAs for single-pass Triton weight-grad reductions (256 * 8192 * 4B = 8 MiB, L2-resident).
_MAX_WEIGHT_GRAD_BLOCKS = 256
# Rows processed per CTA in single-pass norm/gate kernels to hoist per-channel scale/alpha/beta across 4 rows.
_NORM_ROWS_PER_CTA = 4
_LOG2E = tl.constexpr(1.4426950408889634)


def _is_split3_hidden(hidden: int) -> bool:
    return hidden == _SPLIT3_HIDDEN


_warmed_split3_router: set[tuple[int, int, str, int | None, int]] = set()
_warmed_post_expert_unpermute: set[tuple[int, int, str, int | None, torch.dtype, torch.dtype]] = set()


def _rotated_for_local_rank(items: list) -> list:
    """Rotate warm-up units by ``LOCAL_RANK`` so ranks sharing ``TRITON_CACHE_DIR`` compile distinct kernels in parallel."""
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


def _norm_launch(hidden: int) -> tuple[int, bool, int]:
    """``(block, single_pass, num_warps)`` for row-wise norms: single register-resident pass up to 8192."""
    if hidden <= MAX_SINGLE_PASS_NORM:
        block = triton.next_power_of_2(hidden)
        num_warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
        return block, True, num_warps
    return _MULTI_PASS_NORM_BLOCK, False, 4


def _weight_grad_grid(n_rows: int) -> tuple[int, int]:
    """``(n_blocks, rows_per_block)`` for atomic-free striped FP32 weight/gate grad reductions."""
    n_blocks = max(min(128, n_rows), min(triton.cdiv(n_rows, 16), _MAX_WEIGHT_GRAD_BLOCKS, n_rows))
    rows_per_block = triton.cdiv(n_rows, n_blocks)
    return triton.cdiv(n_rows, rows_per_block), rows_per_block


def _head_tile(head_dim: int, max_heads: int = 0) -> int:
    """Heads packed per CTA for small-head attention norms/RoPE (32 heads at D=64, 16 heads at D=128)."""
    if head_dim <= 64:
        return 32 if max_heads >= 32 else 16
    if head_dim <= 128:
        return 16 if max_heads >= 16 else 8
    if head_dim <= 256:
        return 4
    return 1


def _prepare_bthd_input(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(tensor, stride_t)`` zero-copy when inner ``(H, D)`` is contiguous and tokens step evenly."""
    b, s, h, d = t.shape
    if t.is_contiguous():
        return t, h * d
    if t.stride(3) == 1 and (h == 1 or t.stride(2) == d):
        if b == 1:
            return t, t.stride(1)
        if s == 1:
            return t, t.stride(0)
        if t.stride(0) == s * t.stride(1):
            return t, t.stride(1)
    tc = t.contiguous()
    return tc, h * d


def _select_o_lora_split_h(n_tokens: int, n_heads: int, block_m: int = 16) -> int:
    """Split heads across CTAs to reach ~1024 CTAs (6-8 CTAs/SM on H200/B300): SPLIT_H=4 at T<=4096, 2 at T>4096."""
    m_ctas = triton.cdiv(n_tokens, block_m)
    if n_heads < 32:
        return 1
    want = 4 if m_ctas <= 256 else 2
    while want > 1 and (n_heads % want != 0 or n_heads // want < 16):
        want //= 2
    return want


@triton.jit
def _load_rope_1d(cos_ptr, sin_ptr, cos_base, cols, half_dim, EVEN_HALF: tl.constexpr, HALF_BLOCK: tl.constexpr):
    if EVEN_HALF:
        full_cols = tl.arange(0, 2 * HALF_BLOCK)
        c_full = tl.load(cos_ptr + cos_base + full_cols, eviction_policy="evict_last").to(tl.float32)
        s_full = tl.load(sin_ptr + cos_base + full_cols, eviction_policy="evict_last").to(tl.float32)
        c1, c2 = tl.split(tl.permute(tl.reshape(c_full, (2, HALF_BLOCK)), (1, 0)))
        s1, s2 = tl.split(tl.permute(tl.reshape(s_full, (2, HALF_BLOCK)), (1, 0)))
        return c1[None, :], c2[None, :], s1[None, :], s2[None, :]
    in_col = cols < half_dim
    c1 = tl.load(cos_ptr + cos_base + cols, mask=in_col, other=0.0, eviction_policy="evict_last").to(tl.float32)[
        None, :
    ]
    c2 = tl.load(cos_ptr + cos_base + half_dim + cols, mask=in_col, other=0.0, eviction_policy="evict_last").to(
        tl.float32
    )[None, :]
    s1 = tl.load(sin_ptr + cos_base + cols, mask=in_col, other=0.0, eviction_policy="evict_last").to(tl.float32)[
        None, :
    ]
    s2 = tl.load(sin_ptr + cos_base + half_dim + cols, mask=in_col, other=0.0, eviction_policy="evict_last").to(
        tl.float32
    )[None, :]
    return c1, c2, s1, s2


@triton.jit
def _load_rope_2d(cos_ptr, sin_ptr, cos_base, cols, half_dim, mask):
    ptrs1 = cos_base[:, None] + cols[None, :]
    ptrs2 = ptrs1 + half_dim
    c1 = tl.load(cos_ptr + ptrs1, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    c2 = tl.load(cos_ptr + ptrs2, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    s1 = tl.load(sin_ptr + ptrs1, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    s2 = tl.load(sin_ptr + ptrs2, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
    return c1, c2, s1, s2


@triton.jit
def _load_centered_scale(
    weight_ptr,
    cols,
    mask,
    EVEN_H: tl.constexpr = False,
    CENTERED: tl.constexpr = True,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr = True,
):
    # Centered matches upstream `(1.0 + self.weight).float()` rounding in weight.dtype before upcasting when
    # ADD_IN_WEIGHT_DTYPE=True, or `1.0 + self.weight.float()` when False (Glimmer sandwich);
    # non-centered matches `F.rms_norm`'s direct `weight.float()` scale.
    w_dtype = weight_ptr.dtype.element_ty
    w = (
        tl.load(weight_ptr + cols, eviction_policy="evict_last")
        if EVEN_H
        else tl.load(weight_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last")
    )
    if CENTERED:
        if ADD_IN_WEIGHT_DTYPE:
            return (w.to(tl.float32) + 1.0).to(w_dtype).to(tl.float32)
        return 1.0 + w.to(tl.float32)
    return w.to(tl.float32)


@triton.jit
def _load_residual_coeffs(gate_ptr, cols, mask, temperature, gate_eps, EVEN_H: tl.constexpr = False):
    inv_temp = 1.0 / temperature
    w = (
        tl.load(gate_ptr + cols, eviction_policy="evict_last")
        if EVEN_H
        else tl.load(gate_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last")
    ).to(tl.float32) * inv_temp
    # Compute sigmoid(w) and sigmoid(-w) from a single overflow-free exp2(-|w| * log2(e)) and one reciprocal.
    e = tl.math.exp2(-tl.abs(w) * _LOG2E)
    hi = 1.0 / (1.0 + e)
    lo = e * hi
    non_neg = w >= 0.0
    beta = tl.where(non_neg, hi, lo)
    sig_neg = tl.where(non_neg, lo, hi)
    alpha = tl.sqrt(tl.maximum(sig_neg * (1.0 + beta), gate_eps))
    return alpha, beta


def _residual_gate_coeffs(gate: torch.Tensor, temperature: float, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    w = gate.float() / temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=eps))
    return alpha.contiguous(), beta.contiguous()


def _residual_gate_param_grad(
    gate: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    d_alpha: torch.Tensor,
    d_beta: torch.Tensor,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    w = gate.float() / temperature
    sig_neg = torch.sigmoid(-w)
    inner = sig_neg * (1.0 + beta)
    d_alpha_dw = torch.where(inner > eps, -(beta * beta * sig_neg) / alpha, torch.zeros_like(alpha))
    d_beta_dw = beta * sig_neg
    return ((d_alpha * d_alpha_dw + d_beta * d_beta_dw) / temperature).reshape(gate.shape).to(gate.dtype)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _centered_rms_norm_fwd_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    inv_hidden,
    eps,
    rows_per_cta,
    WRITE_RSTD: tl.constexpr,
    EVEN_H: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
    CENTERED: tl.constexpr = True,
):
    pid = tl.program_id(0).to(tl.int64)
    out_dtype = out_ptr.dtype.element_ty
    if SINGLE_PASS:
        row_start = pid * rows_per_cta
        if row_start >= n_rows:
            return
        row_end = tl.minimum(row_start + rows_per_cta, n_rows)
        cols = tl.arange(0, BLOCK)
        if EVEN_H:
            scale = _load_centered_scale(weight_ptr, cols, None, True, CENTERED)
            for row in range(row_start, row_end):
                base = row * hidden
                x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_hidden + eps)
                if WRITE_RSTD:
                    tl.store(rstd_ptr + row, rstd)
                tl.store(out_ptr + base + cols, ((x * rstd) * scale).to(out_dtype), eviction_policy="evict_first")
        else:
            in_col = cols < hidden
            scale = _load_centered_scale(weight_ptr, cols, in_col, False, CENTERED)
            for row in range(row_start, row_end):
                base = row * hidden
                x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
                rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_hidden + eps)
                if WRITE_RSTD:
                    tl.store(rstd_ptr + row, rstd)
                tl.store(
                    out_ptr + base + cols,
                    ((x * rstd) * scale).to(out_dtype),
                    mask=in_col,
                    eviction_policy="evict_first",
                )
    else:
        row = pid
        if row >= n_rows:
            return
        base = row * hidden
        squares = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
            squares += x * x
        rstd = tl.rsqrt(tl.sum(squares, axis=0) * inv_hidden + eps)
        if WRITE_RSTD:
            tl.store(rstd_ptr + row, rstd)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            scale = _load_centered_scale(weight_ptr, cols, in_col, False, CENTERED)
            tl.store(
                out_ptr + base + cols,
                ((x * rstd) * scale).to(out_dtype),
                mask=in_col,
                eviction_policy="evict_first",
            )


@triton.jit(do_not_specialize=["n_rows", "rows_per_block"])
def _centered_rms_norm_bwd_kernel(
    grad_ptr,
    dres_ptr,
    x_ptr,
    weight_ptr,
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
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
    CENTERED: tl.constexpr = True,
    HAS_D_RES: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    dx_dtype = dx_ptr.dtype.element_ty
    if SINGLE_PASS and WRITE_W:
        cols = tl.arange(0, BLOCK)
        in_col = cols < hidden
        scale = _load_centered_scale(weight_ptr, cols, None if EVEN_H else in_col, EVEN_H, CENTERED)
        row_start = pid * rows_per_block
        row_end = tl.minimum(row_start + rows_per_block, n_rows)
        dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for row in range(row_start, row_end):
            base = row * hidden
            rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
            if EVEN_H:
                grad = tl.load(grad_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
            else:
                grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dw_acc += grad * (x * rstd)
            if WRITE_X:
                gs = grad * scale
                coeff = rstd * rstd * rstd * (tl.sum(gs * x, axis=0) * inv_hidden)
                dx = (gs * rstd - x * coeff).to(dx_dtype)
                if HAS_D_RES:
                    dres = (
                        tl.load(dres_ptr + base + cols, eviction_policy="evict_first")
                        if EVEN_H
                        else tl.load(dres_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first")
                    ).to(tl.float32)
                    dx = (dx.to(tl.float32) + dres).to(dx_dtype)
                if EVEN_H:
                    tl.store(dx_ptr + base + cols, dx, eviction_policy="evict_first")
                else:
                    tl.store(dx_ptr + base + cols, dx, mask=in_col, eviction_policy="evict_first")
        if EVEN_H:
            tl.store(dw_part_ptr + pid * hidden + cols, dw_acc, eviction_policy="evict_first")
        else:
            tl.store(dw_part_ptr + pid * hidden + cols, dw_acc, mask=in_col, eviction_policy="evict_first")
        return

    if not WRITE_X:
        return
    if SINGLE_PASS:
        row_start = pid * rows_per_block
        if row_start >= n_rows:
            return
        row_end = tl.minimum(row_start + rows_per_block, n_rows)
        cols = tl.arange(0, BLOCK)
        if EVEN_H:
            scale = _load_centered_scale(weight_ptr, cols, None, True, CENTERED)
            for row in range(row_start, row_end):
                base = row * hidden
                rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
                grad = tl.load(grad_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                gs = grad * scale
                coeff = rstd * rstd * rstd * (tl.sum(gs * x, axis=0) * inv_hidden)
                dx = (gs * rstd - x * coeff).to(dx_dtype)
                if HAS_D_RES:
                    dres = tl.load(dres_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                    dx = (dx.to(tl.float32) + dres).to(dx_dtype)
                tl.store(dx_ptr + base + cols, dx, eviction_policy="evict_first")
        else:
            in_col = cols < hidden
            scale = _load_centered_scale(weight_ptr, cols, in_col, False, CENTERED)
            for row in range(row_start, row_end):
                base = row * hidden
                rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
                grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
                gs = grad * scale
                coeff = rstd * rstd * rstd * (tl.sum(gs * x, axis=0) * inv_hidden)
                dx = (gs * rstd - x * coeff).to(dx_dtype)
                if HAS_D_RES:
                    dres = tl.load(dres_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    dx = (dx.to(tl.float32) + dres).to(dx_dtype)
                tl.store(dx_ptr + base + cols, dx, mask=in_col, eviction_policy="evict_first")
    else:
        row = pid
        if row >= n_rows:
            return
        base = row * hidden
        rstd = tl.load(rstd_ptr + row)
        dot = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            scale = _load_centered_scale(weight_ptr, cols, in_col, False, CENTERED)
            dot += grad * scale * x
        coeff = rstd * rstd * rstd * (tl.sum(dot, axis=0) * inv_hidden)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            scale = _load_centered_scale(weight_ptr, cols, in_col, False, CENTERED)
            dx = (grad * scale * rstd - x * coeff).to(dx_dtype)
            if HAS_D_RES:
                dres = tl.load(dres_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                dx = (dx.to(tl.float32) + dres).to(dx_dtype)
            tl.store(dx_ptr + base + cols, dx, mask=in_col, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _centered_rms_norm_split3_fwd_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    inv_hidden,
    eps,
    rows_per_cta,
    WRITE_RSTD: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
    BLOCK_2: tl.constexpr,
    CENTERED: tl.constexpr = True,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_cta
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    c0 = tl.arange(0, BLOCK_0)
    c1 = BLOCK_0 + tl.arange(0, BLOCK_1)
    c2 = BLOCK_0 + BLOCK_1 + tl.arange(0, BLOCK_2)
    s0 = _load_centered_scale(weight_ptr, c0, None, True, CENTERED)
    s1 = _load_centered_scale(weight_ptr, c1, None, True, CENTERED)
    s2 = _load_centered_scale(weight_ptr, c2, None, True, CENTERED)
    out_dtype = out_ptr.dtype.element_ty
    for row in range(row_start, row_end):
        base = row * hidden
        x0 = tl.load(x_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        x1 = tl.load(x_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        x2 = tl.load(x_ptr + base + c2, eviction_policy="evict_first").to(tl.float32)
        sum_sq = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
        rstd = tl.rsqrt(sum_sq * inv_hidden + eps)
        if WRITE_RSTD:
            tl.store(rstd_ptr + row, rstd)
        tl.store(out_ptr + base + c0, ((x0 * rstd) * s0).to(out_dtype), eviction_policy="evict_first")
        tl.store(out_ptr + base + c1, ((x1 * rstd) * s1).to(out_dtype), eviction_policy="evict_first")
        tl.store(out_ptr + base + c2, ((x2 * rstd) * s2).to(out_dtype), eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "rows_per_block"])
def _centered_rms_norm_split3_bwd_kernel(
    grad_ptr,
    dres_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    dw_part_ptr,
    n_rows,
    hidden,
    inv_hidden,
    rows_per_block,
    WRITE_X: tl.constexpr,
    WRITE_W: tl.constexpr,
    BLOCK_0: tl.constexpr,
    BLOCK_1: tl.constexpr,
    BLOCK_2: tl.constexpr,
    CENTERED: tl.constexpr = True,
    HAS_D_RES: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, BLOCK_0)
    c1 = BLOCK_0 + tl.arange(0, BLOCK_1)
    c2 = BLOCK_0 + BLOCK_1 + tl.arange(0, BLOCK_2)
    s0 = _load_centered_scale(weight_ptr, c0, None, True, CENTERED)
    s1 = _load_centered_scale(weight_ptr, c1, None, True, CENTERED)
    s2 = _load_centered_scale(weight_ptr, c2, None, True, CENTERED)
    dx_dtype = dx_ptr.dtype.element_ty
    if WRITE_W:
        row_start = pid * rows_per_block
        row_end = tl.minimum(row_start + rows_per_block, n_rows)
        dw0 = tl.zeros((BLOCK_0,), dtype=tl.float32)
        dw1 = tl.zeros((BLOCK_1,), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_2,), dtype=tl.float32)
        for row in range(row_start, row_end):
            base = row * hidden
            rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
            g0 = tl.load(grad_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
            g1 = tl.load(grad_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
            g2 = tl.load(grad_ptr + base + c2, eviction_policy="evict_first").to(tl.float32)
            x0 = tl.load(x_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
            x1 = tl.load(x_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(x_ptr + base + c2, eviction_policy="evict_first").to(tl.float32)
            dw0 += g0 * (x0 * rstd)
            dw1 += g1 * (x1 * rstd)
            dw2 += g2 * (x2 * rstd)
            if WRITE_X:
                gs0, gs1, gs2 = g0 * s0, g1 * s1, g2 * s2
                dot = tl.sum(gs0 * x0, axis=0) + tl.sum(gs1 * x1, axis=0) + tl.sum(gs2 * x2, axis=0)
                coeff = rstd * rstd * rstd * (dot * inv_hidden)
                dx0 = (gs0 * rstd - x0 * coeff).to(dx_dtype)
                dx1 = (gs1 * rstd - x1 * coeff).to(dx_dtype)
                dx2 = (gs2 * rstd - x2 * coeff).to(dx_dtype)
                if HAS_D_RES:
                    dx0 = (
                        dx0.to(tl.float32)
                        + tl.load(dres_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
                    ).to(dx_dtype)
                    dx1 = (
                        dx1.to(tl.float32)
                        + tl.load(dres_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
                    ).to(dx_dtype)
                    dx2 = (
                        dx2.to(tl.float32)
                        + tl.load(dres_ptr + base + c2, eviction_policy="evict_first").to(tl.float32)
                    ).to(dx_dtype)
                tl.store(dx_ptr + base + c0, dx0, eviction_policy="evict_first")
                tl.store(dx_ptr + base + c1, dx1, eviction_policy="evict_first")
                tl.store(dx_ptr + base + c2, dx2, eviction_policy="evict_first")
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
        base = row * hidden
        rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
        g0 = tl.load(grad_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        g1 = tl.load(grad_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        g2 = tl.load(grad_ptr + base + c2, eviction_policy="evict_first").to(tl.float32)
        x0 = tl.load(x_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        x1 = tl.load(x_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        x2 = tl.load(x_ptr + base + c2, eviction_policy="evict_first").to(tl.float32)
        gs0, gs1, gs2 = g0 * s0, g1 * s1, g2 * s2
        dot = tl.sum(gs0 * x0, axis=0) + tl.sum(gs1 * x1, axis=0) + tl.sum(gs2 * x2, axis=0)
        coeff = rstd * rstd * rstd * (dot * inv_hidden)
        dx0 = (gs0 * rstd - x0 * coeff).to(dx_dtype)
        dx1 = (gs1 * rstd - x1 * coeff).to(dx_dtype)
        dx2 = (gs2 * rstd - x2 * coeff).to(dx_dtype)
        if HAS_D_RES:
            dx0 = (
                dx0.to(tl.float32) + tl.load(dres_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
            ).to(dx_dtype)
            dx1 = (
                dx1.to(tl.float32) + tl.load(dres_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
            ).to(dx_dtype)
            dx2 = (
                dx2.to(tl.float32) + tl.load(dres_ptr + base + c2, eviction_policy="evict_first").to(tl.float32)
            ).to(dx_dtype)
        tl.store(dx_ptr + base + c0, dx0, eviction_policy="evict_first")
        tl.store(dx_ptr + base + c1, dx1, eviction_policy="evict_first")
        tl.store(dx_ptr + base + c2, dx2, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_blocks"])
def _reduce_norm_gate_partials_kernel(
    dw_part_ptr,
    dalpha_part_ptr,
    dbeta_part_ptr,
    gate_ptr,
    out_dw_ptr,
    out_dgate_ptr,
    n_blocks,
    width,
    temperature,
    gate_eps,
    HAS_W: tl.constexpr,
    HAS_GATE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
    EVEN_W: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = pid * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < width
    acc_w = tl.zeros((BLOCK_W,), dtype=tl.float32)
    acc_da = tl.zeros((BLOCK_W,), dtype=tl.float32)
    acc_db = tl.zeros((BLOCK_W,), dtype=tl.float32)
    r_offs = tl.arange(0, BLOCK_R)
    for r0 in range(0, n_blocks, BLOCK_R):
        rows = (r0 + r_offs).to(tl.int64)
        rm = rows < n_blocks
        m = rm[:, None] if EVEN_W else (rm[:, None] & col_mask[None, :])
        ptrs = rows[:, None] * width + cols[None, :]
        if HAS_W:
            acc_w += tl.sum(tl.load(dw_part_ptr + ptrs, mask=m, other=0.0, eviction_policy="evict_first"), axis=0)
        if HAS_GATE:
            acc_da += tl.sum(tl.load(dalpha_part_ptr + ptrs, mask=m, other=0.0, eviction_policy="evict_first"), axis=0)
            acc_db += tl.sum(tl.load(dbeta_part_ptr + ptrs, mask=m, other=0.0, eviction_policy="evict_first"), axis=0)
    if HAS_W:
        out_w = acc_w.to(out_dw_ptr.dtype.element_ty)
        if EVEN_W:
            tl.store(out_dw_ptr + cols, out_w)
        else:
            tl.store(out_dw_ptr + cols, out_w, mask=col_mask)
    if HAS_GATE:
        inv_temp = 1.0 / temperature
        g_val = (tl.load(gate_ptr + cols) if EVEN_W else tl.load(gate_ptr + cols, mask=col_mask, other=0.0)).to(
            tl.float32
        )
        w = g_val * inv_temp
        e = tl.math.exp2(-tl.abs(w) * _LOG2E)
        hi = 1.0 / (1.0 + e)
        lo = e * hi
        non_neg = w >= 0.0
        beta = tl.where(non_neg, hi, lo)
        sig_neg = tl.where(non_neg, lo, hi)
        inner = sig_neg * (1.0 + beta)
        alpha = tl.sqrt(tl.maximum(inner, gate_eps))
        d_alpha_dw = tl.where(inner > gate_eps, -(beta * beta * sig_neg) / alpha, 0.0)
        d_beta_dw = beta * sig_neg
        d_gate = ((acc_da * d_alpha_dw + acc_db * d_beta_dw) * inv_temp).to(out_dgate_ptr.dtype.element_ty)
        if EVEN_W:
            tl.store(out_dgate_ptr + cols, d_gate)
        else:
            tl.store(out_dgate_ptr + cols, d_gate, mask=col_mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _centered_rms_norm_scale_with_rstd_fwd_kernel(
    x_ptr,
    weight_ptr,
    rstd_ptr,
    out_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    EVEN_H: tl.constexpr,
    BLOCK: tl.constexpr,
    CENTERED: tl.constexpr = True,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr = True,
):
    pid_r = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    row_start = pid_r * rows_per_cta
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    cols = pid_c * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    scale = _load_centered_scale(weight_ptr, cols, None if EVEN_H else in_col, EVEN_H, CENTERED, ADD_IN_WEIGHT_DTYPE)
    out_dtype = out_ptr.dtype.element_ty
    for row in range(row_start, row_end):
        base = row * hidden
        rstd = tl.load(rstd_ptr + row)
        if EVEN_H:
            x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
            tl.store(out_ptr + base + cols, ((x * rstd) * scale).to(out_dtype), eviction_policy="evict_first")
        else:
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(
                out_ptr + base + cols,
                ((x * rstd) * scale).to(out_dtype),
                mask=in_col,
                eviction_policy="evict_first",
            )


@triton.jit(do_not_specialize=["n_rows", "rows_per_split"])
def _centered_rms_norm_lora_da_bwd_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dh_ptr,
    da_out_ptr,
    n_rows,
    cols,
    rank,
    rows_per_split,
    SPLIT_T: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_R: tl.constexpr,
    ADD_IN_WEIGHT_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused centered-RMSNorm scaling + LoRA ``dA = dH^T @ norm_out`` without materializing ``norm_out``."""
    pid_r = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    pid_t = tl.program_id(2).to(tl.int64)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < cols
    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    r_mask = r_offs < rank
    act_dtype = x_ptr.dtype.element_ty
    scale = _load_centered_scale(w_ptr, k_offs, None if EVEN_K else k_mask, EVEN_K, True, ADD_IN_WEIGHT_DTYPE)
    t_start = pid_t * rows_per_split
    t_end = tl.minimum(t_start + rows_per_split, n_rows)
    da_acc = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
    for row_base in range(t_start, t_end, BLOCK_M):
        m_offs = row_base + tl.arange(0, BLOCK_M)
        m_mask = m_offs < t_end
        rstd = tl.load(rstd_ptr + m_offs, mask=m_mask, other=0.0)
        x_ptrs = m_offs[:, None] * cols + k_offs[None, :]
        if EVEN_K:
            x_val = tl.load(x_ptr + x_ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        else:
            x_val = tl.load(
                x_ptr + x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        norm_tile = ((x_val * rstd[:, None]) * scale[None, :]).to(act_dtype)
        dh_ptrs = m_offs[:, None] * rank + r_offs[None, :]
        if EVEN_R:
            dh_tile = tl.load(dh_ptr + dh_ptrs, mask=m_mask[:, None], other=0.0).to(act_dtype)
        else:
            dh_tile = tl.load(dh_ptr + dh_ptrs, mask=m_mask[:, None] & r_mask[None, :], other=0.0).to(act_dtype)
        da_acc = tl.dot(tl.trans(dh_tile), norm_tile, acc=da_acc)
    da_ptrs = (pid_t * rank + r_offs)[:, None] * cols + k_offs[None, :]
    out_val = da_acc.to(da_out_ptr.dtype.element_ty) if SPLIT_T == 1 else da_acc
    if EVEN_R and EVEN_K:
        tl.store(da_out_ptr + da_ptrs, out_val)
    elif EVEN_K:
        tl.store(da_out_ptr + da_ptrs, out_val, mask=r_mask[:, None])
    elif EVEN_R:
        tl.store(da_out_ptr + da_ptrs, out_val, mask=k_mask[None, :])
    else:
        tl.store(da_out_ptr + da_ptrs, out_val, mask=r_mask[:, None] & k_mask[None, :])


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _rms_norm_residual_gate_centered_norm_scale_with_rstd_fwd_kernel(
    res_ptr,
    x_ptr,
    gate_ptr,
    pw_ptr,
    rstd1_ptr,
    rstd2_ptr,
    res_out_ptr,
    norm_out_ptr,
    n_rows,
    hidden,
    rows_per_cta,
    temperature,
    gate_eps,
    EVEN_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_r = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    row_start = pid_r * rows_per_cta
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    cols = pid_c * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    alpha, beta = _load_residual_coeffs(gate_ptr, cols, None if EVEN_H else in_col, temperature, gate_eps, EVEN_H)
    pw_scale = _load_centered_scale(pw_ptr, cols, None if EVEN_H else in_col, EVEN_H, True)
    res_dtype = res_out_ptr.dtype.element_ty
    x_dtype = x_ptr.dtype.element_ty
    norm_dtype = norm_out_ptr.dtype.element_ty
    for row in range(row_start, row_end):
        base = row * hidden
        rstd1 = tl.load(rstd1_ptr + row)
        rstd2 = tl.load(rstd2_ptr + row)
        if EVEN_H:
            res = tl.load(res_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
            x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
            normed1 = (x * rstd1).to(x_dtype).to(tl.float32)
            res_out = (alpha * res + beta * normed1).to(res_dtype)
            norm_out = (res_out.to(tl.float32) * rstd2 * pw_scale).to(norm_dtype)
            tl.store(res_out_ptr + base + cols, res_out, eviction_policy="evict_first")
            tl.store(norm_out_ptr + base + cols, norm_out, eviction_policy="evict_first")
        else:
            res = tl.load(res_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            normed1 = (x * rstd1).to(x_dtype).to(tl.float32)
            res_out = (alpha * res + beta * normed1).to(res_dtype)
            norm_out = (res_out.to(tl.float32) * rstd2 * pw_scale).to(norm_dtype)
            tl.store(res_out_ptr + base + cols, res_out, mask=in_col, eviction_policy="evict_first")
            tl.store(norm_out_ptr + base + cols, norm_out, mask=in_col, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows"])
def _input_scaled_rms_norm_fwd_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    inv_hidden,
    eps,
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Matches upstream: z = (x.float() * (1 + w).float()).to(x.dtype).float(); y = (z * rsqrt(mean(z^2) + eps)).to(x.dtype).
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * hidden
    out_dtype = out_ptr.dtype.element_ty
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        scale = _load_centered_scale(weight_ptr, cols, in_col)
        z = (x * scale).to(out_dtype).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(z * z, axis=0) * inv_hidden + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(out_ptr + base + cols, (z * rstd).to(out_dtype), mask=in_col)
    else:
        squares = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            scale = _load_centered_scale(weight_ptr, cols, in_col)
            z = (x * scale).to(out_dtype).to(tl.float32)
            squares += z * z
        rstd = tl.rsqrt(tl.sum(squares, axis=0) * inv_hidden + eps)
        tl.store(rstd_ptr + row, rstd)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            scale = _load_centered_scale(weight_ptr, cols, in_col)
            z = (x * scale).to(out_dtype).to(tl.float32)
            tl.store(out_ptr + base + cols, (z * rstd).to(out_dtype), mask=in_col)


@triton.jit(do_not_specialize=["n_rows"])
def _input_scaled_rms_norm_bwd_kernel(
    grad_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    hidden,
    inv_hidden,
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * hidden
    dx_dtype = dx_ptr.dtype.element_ty
    rstd = tl.load(rstd_ptr + row)
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        scale = _load_centered_scale(weight_ptr, cols, in_col)
        z = (x * scale).to(dx_dtype).to(tl.float32)
        coeff = rstd * rstd * rstd * (tl.sum(grad * z, axis=0) * inv_hidden)
        dz = grad * rstd - z * coeff
        tl.store(dx_ptr + base + cols, (dz * scale).to(dx_dtype), mask=in_col)
    else:
        dot = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            scale = _load_centered_scale(weight_ptr, cols, in_col)
            z = (x * scale).to(dx_dtype).to(tl.float32)
            dot += grad * z
        coeff = rstd * rstd * rstd * (tl.sum(dot, axis=0) * inv_hidden)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            scale = _load_centered_scale(weight_ptr, cols, in_col)
            z = (x * scale).to(dx_dtype).to(tl.float32)
            dz = grad * rstd - z * coeff
            tl.store(dx_ptr + base + cols, (dz * scale).to(dx_dtype), mask=in_col)


@triton.jit(do_not_specialize=["n_rows"])
def _residual_gate_fwd_kernel(
    res_ptr,
    hid_ptr,
    gate_ptr,
    out_ptr,
    n_rows,
    hidden,
    temperature,
    gate_eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    off = row * hidden + cols
    res = tl.load(res_ptr + off, mask=in_col, other=0.0).to(tl.float32)
    hid = tl.load(hid_ptr + off, mask=in_col, other=0.0).to(tl.float32)
    alpha, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps)
    tl.store(out_ptr + off, (alpha * res + beta * hid).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit(do_not_specialize=["n_rows"])
def _residual_gate_bwd_kernel(
    grad_ptr,
    gate_ptr,
    dres_ptr,
    dhid_ptr,
    n_rows,
    hidden,
    temperature,
    gate_eps,
    WRITE_RES: tl.constexpr,
    WRITE_HID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    off = row * hidden + cols
    grad = tl.load(grad_ptr + off, mask=in_col, other=0.0).to(tl.float32)
    alpha, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps)
    if WRITE_RES:
        tl.store(dres_ptr + off, (grad * alpha).to(dres_ptr.dtype.element_ty), mask=in_col)
    if WRITE_HID:
        tl.store(dhid_ptr + off, (grad * beta).to(dhid_ptr.dtype.element_ty), mask=in_col)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_residual_gate_fwd_kernel(
    res_ptr,
    x_ptr,
    gate_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    inv_hidden,
    temperature,
    gate_eps,
    norm_eps,
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * hidden
    x_dtype = x_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_hidden + norm_eps)
        tl.store(rstd_ptr + row, rstd)
        normed = (x * rstd).to(x_dtype).to(tl.float32)
        res = tl.load(res_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        alpha, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps)
        tl.store(out_ptr + base + cols, (alpha * res + beta * normed).to(out_dtype), mask=in_col)
    else:
        squares = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
            squares += x * x
        rstd = tl.rsqrt(tl.sum(squares, axis=0) * inv_hidden + norm_eps)
        tl.store(rstd_ptr + row, rstd)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            normed = (x * rstd).to(x_dtype).to(tl.float32)
            res = tl.load(res_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            alpha, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps)
            tl.store(out_ptr + base + cols, (alpha * res + beta * normed).to(out_dtype), mask=in_col)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_residual_gate_bwd_kernel(
    grad_ptr,
    x_ptr,
    rstd_ptr,
    gate_ptr,
    dres_ptr,
    dx_ptr,
    n_rows,
    hidden,
    inv_hidden,
    temperature,
    gate_eps,
    WRITE_RES: tl.constexpr,
    WRITE_X: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * hidden
    rstd = tl.load(rstd_ptr + row)
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        alpha, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps)
        if WRITE_RES:
            tl.store(dres_ptr + base + cols, (grad * alpha).to(dres_ptr.dtype.element_ty), mask=in_col)
        if WRITE_X:
            gb = grad * beta
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            coeff = rstd * rstd * rstd * (tl.sum(gb * x, axis=0) * inv_hidden)
            dx = gb * rstd - x * coeff
            tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=in_col)
    else:
        coeff = 0.0
        if WRITE_X:
            dot = tl.zeros((BLOCK,), dtype=tl.float32)
            for start in range(0, hidden, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                in_col = cols < hidden
                grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                _, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps)
                x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                dot += (grad * beta) * x
            coeff = rstd * rstd * rstd * (tl.sum(dot, axis=0) * inv_hidden)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            alpha, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps)
            if WRITE_RES:
                tl.store(dres_ptr + base + cols, (grad * alpha).to(dres_ptr.dtype.element_ty), mask=in_col)
            if WRITE_X:
                x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                dx = (grad * beta) * rstd - x * coeff
                tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=in_col)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _rms_norm_residual_gate_centered_norm_fwd_kernel(
    res_ptr,
    x_ptr,
    gate_ptr,
    pre_w_ptr,
    res_out_ptr,
    norm_out_ptr,
    rstd1_ptr,
    rstd2_ptr,
    n_rows,
    hidden,
    inv_hidden,
    temperature,
    gate_eps,
    norm1_eps,
    norm2_eps,
    rows_per_cta,
    WRITE_RSTD: tl.constexpr,
    EVEN_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Fuses post_attention_layernorm + post_attention_residual_gate + pre_feedforward_layernorm in one HBM pass,
    # hoisting per-channel alpha/beta/pre_scale across rows_per_cta rows.
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_cta
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    cols = tl.arange(0, BLOCK)
    x_dtype = x_ptr.dtype.element_ty
    out_dtype = res_out_ptr.dtype.element_ty
    if EVEN_H:
        alpha, beta = _load_residual_coeffs(gate_ptr, cols, None, temperature, gate_eps, True)
        pre_scale = _load_centered_scale(pre_w_ptr, cols, None, True)
        for row in range(row_start, row_end):
            base = row * hidden
            x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
            rstd1 = tl.rsqrt(tl.sum(x * x, axis=0) * inv_hidden + norm1_eps)
            if WRITE_RSTD:
                tl.store(rstd1_ptr + row, rstd1)
            normed1 = (x * rstd1).to(x_dtype).to(tl.float32)
            res = tl.load(res_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
            mixed = (alpha * res + beta * normed1).to(out_dtype)
            tl.store(res_out_ptr + base + cols, mixed, eviction_policy="evict_first")
            m = mixed.to(tl.float32)
            rstd2 = tl.rsqrt(tl.sum(m * m, axis=0) * inv_hidden + norm2_eps)
            if WRITE_RSTD:
                tl.store(rstd2_ptr + row, rstd2)
            tl.store(
                norm_out_ptr + base + cols, ((m * rstd2) * pre_scale).to(out_dtype), eviction_policy="evict_first"
            )
    else:
        in_col = cols < hidden
        alpha, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps, False)
        pre_scale = _load_centered_scale(pre_w_ptr, cols, in_col, False)
        for row in range(row_start, row_end):
            base = row * hidden
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd1 = tl.rsqrt(tl.sum(x * x, axis=0) * inv_hidden + norm1_eps)
            if WRITE_RSTD:
                tl.store(rstd1_ptr + row, rstd1)
            normed1 = (x * rstd1).to(x_dtype).to(tl.float32)
            res = tl.load(res_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            mixed = (alpha * res + beta * normed1).to(out_dtype)
            tl.store(res_out_ptr + base + cols, mixed, mask=in_col, eviction_policy="evict_first")
            m = mixed.to(tl.float32)
            rstd2 = tl.rsqrt(tl.sum(m * m, axis=0) * inv_hidden + norm2_eps)
            if WRITE_RSTD:
                tl.store(rstd2_ptr + row, rstd2)
            tl.store(
                norm_out_ptr + base + cols,
                ((m * rstd2) * pre_scale).to(out_dtype),
                mask=in_col,
                eviction_policy="evict_first",
            )


@triton.jit(do_not_specialize=["n_rows", "rows_per_block"])
def _rms_norm_residual_gate_centered_norm_bwd_kernel(
    grad_res_out_ptr,
    grad_norm_out_ptr,
    res_out_ptr,
    x_ptr,
    res_ptr,
    rstd1_ptr,
    rstd2_ptr,
    gate_ptr,
    pre_w_ptr,
    dres_ptr,
    dx_ptr,
    dpw_part_ptr,
    dalpha_part_ptr,
    dbeta_part_ptr,
    n_rows,
    hidden,
    inv_hidden,
    rows_per_block,
    temperature,
    gate_eps,
    WRITE_RES: tl.constexpr,
    WRITE_X: tl.constexpr,
    WRITE_PW: tl.constexpr,
    WRITE_GATE: tl.constexpr,
    EVEN_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    if WRITE_PW or WRITE_GATE:
        x_dtype = x_ptr.dtype.element_ty
        in_col = cols < hidden
        mask = None if EVEN_H else in_col
        pre_scale = _load_centered_scale(pre_w_ptr, cols, mask, EVEN_H)
        alpha, beta = _load_residual_coeffs(gate_ptr, cols, mask, temperature, gate_eps, EVEN_H)
        if WRITE_PW:
            dpw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        if WRITE_GATE:
            dalpha_acc = tl.zeros((BLOCK,), dtype=tl.float32)
            dbeta_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        row_start = pid * rows_per_block
        row_end = tl.minimum(row_start + rows_per_block, n_rows)
        for row in range(row_start, row_end):
            base = row * hidden
            rstd2 = tl.load(rstd2_ptr + row, eviction_policy="evict_first")
            if EVEN_H:
                gn = tl.load(grad_norm_out_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                m = tl.load(res_out_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
            else:
                gn = tl.load(
                    grad_norm_out_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                m = tl.load(res_out_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            if WRITE_PW:
                dpw_acc += gn * (m * rstd2)
            if WRITE_RES or WRITE_X or WRITE_GATE:
                gs = gn * pre_scale
                coeff2 = rstd2 * rstd2 * rstd2 * (tl.sum(gs * m, axis=0) * inv_hidden)
                if EVEN_H:
                    gr = tl.load(grad_res_out_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                else:
                    gr = tl.load(
                        grad_res_out_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                dm = gr + (gs * rstd2 - m * coeff2)
                if WRITE_RES:
                    if EVEN_H:
                        tl.store(
                            dres_ptr + base + cols,
                            (dm * alpha).to(dres_ptr.dtype.element_ty),
                            eviction_policy="evict_first",
                        )
                    else:
                        tl.store(
                            dres_ptr + base + cols,
                            (dm * alpha).to(dres_ptr.dtype.element_ty),
                            mask=in_col,
                            eviction_policy="evict_first",
                        )
                if WRITE_X or WRITE_GATE:
                    rstd1 = tl.load(rstd1_ptr + row, eviction_policy="evict_first")
                    if EVEN_H:
                        x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                    else:
                        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                            tl.float32
                        )
                    if WRITE_X:
                        gb = dm * beta
                        coeff1 = rstd1 * rstd1 * rstd1 * (tl.sum(gb * x, axis=0) * inv_hidden)
                        dx = gb * rstd1 - x * coeff1
                        if EVEN_H:
                            tl.store(
                                dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), eviction_policy="evict_first"
                            )
                        else:
                            tl.store(
                                dx_ptr + base + cols,
                                dx.to(dx_ptr.dtype.element_ty),
                                mask=in_col,
                                eviction_policy="evict_first",
                            )
                    if WRITE_GATE:
                        if EVEN_H:
                            res_val = tl.load(res_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                        else:
                            res_val = tl.load(
                                res_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                            ).to(tl.float32)
                        normed1 = (x * rstd1).to(x_dtype).to(tl.float32)
                        dalpha_acc += dm * res_val
                        dbeta_acc += dm * normed1
        part_base = pid * hidden + cols
        if WRITE_PW:
            if EVEN_H:
                tl.store(dpw_part_ptr + part_base, dpw_acc, eviction_policy="evict_first")
            else:
                tl.store(dpw_part_ptr + part_base, dpw_acc, mask=in_col, eviction_policy="evict_first")
        if WRITE_GATE:
            if EVEN_H:
                tl.store(dalpha_part_ptr + part_base, dalpha_acc, eviction_policy="evict_first")
                tl.store(dbeta_part_ptr + part_base, dbeta_acc, eviction_policy="evict_first")
            else:
                tl.store(dalpha_part_ptr + part_base, dalpha_acc, mask=in_col, eviction_policy="evict_first")
                tl.store(dbeta_part_ptr + part_base, dbeta_acc, mask=in_col, eviction_policy="evict_first")
        return

    row_start = pid * rows_per_block
    if row_start >= n_rows:
        return
    row_end = tl.minimum(row_start + rows_per_block, n_rows)
    if EVEN_H:
        pre_scale = _load_centered_scale(pre_w_ptr, cols, None, True)
        alpha, beta = _load_residual_coeffs(gate_ptr, cols, None, temperature, gate_eps, True)
        for row in range(row_start, row_end):
            base = row * hidden
            rstd2 = tl.load(rstd2_ptr + row, eviction_policy="evict_first")
            gn = tl.load(grad_norm_out_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
            m = tl.load(res_out_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
            gs = gn * pre_scale
            coeff2 = rstd2 * rstd2 * rstd2 * (tl.sum(gs * m, axis=0) * inv_hidden)
            gr = tl.load(grad_res_out_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
            dm = gr + (gs * rstd2 - m * coeff2)
            if WRITE_RES:
                tl.store(
                    dres_ptr + base + cols, (dm * alpha).to(dres_ptr.dtype.element_ty), eviction_policy="evict_first"
                )
            if WRITE_X:
                rstd1 = tl.load(rstd1_ptr + row, eviction_policy="evict_first")
                gb = dm * beta
                x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                coeff1 = rstd1 * rstd1 * rstd1 * (tl.sum(gb * x, axis=0) * inv_hidden)
                dx = gb * rstd1 - x * coeff1
                tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), eviction_policy="evict_first")
    else:
        in_col = cols < hidden
        pre_scale = _load_centered_scale(pre_w_ptr, cols, in_col, False)
        alpha, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps, False)
        for row in range(row_start, row_end):
            base = row * hidden
            rstd2 = tl.load(rstd2_ptr + row, eviction_policy="evict_first")
            gn = tl.load(grad_norm_out_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            m = tl.load(res_out_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            gs = gn * pre_scale
            coeff2 = rstd2 * rstd2 * rstd2 * (tl.sum(gs * m, axis=0) * inv_hidden)
            gr = tl.load(grad_res_out_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dm = gr + (gs * rstd2 - m * coeff2)
            if WRITE_RES:
                tl.store(
                    dres_ptr + base + cols,
                    (dm * alpha).to(dres_ptr.dtype.element_ty),
                    mask=in_col,
                    eviction_policy="evict_first",
                )
            if WRITE_X:
                rstd1 = tl.load(rstd1_ptr + row, eviction_policy="evict_first")
                gb = dm * beta
                x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
                coeff1 = rstd1 * rstd1 * rstd1 * (tl.sum(gb * x, axis=0) * inv_hidden)
                dx = gb * rstd1 - x * coeff1
                tl.store(
                    dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=in_col, eviction_policy="evict_first"
                )


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _input_scaled_rms_norm_residual_gate_fwd_kernel(
    res_ptr,
    x_ptr,
    weight_ptr,
    gate_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    inv_hidden,
    temperature,
    gate_eps,
    norm_eps,
    rows_per_cta,
    WRITE_RSTD: tl.constexpr,
    EVEN_H: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    x_dtype = x_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty
    if SINGLE_PASS:
        row_start = pid * rows_per_cta
        if row_start >= n_rows:
            return
        row_end = tl.minimum(row_start + rows_per_cta, n_rows)
        cols = tl.arange(0, BLOCK)
        if EVEN_H:
            scale = _load_centered_scale(weight_ptr, cols, None, True)
            alpha, beta = _load_residual_coeffs(gate_ptr, cols, None, temperature, gate_eps, True)
            for row in range(row_start, row_end):
                base = row * hidden
                x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                z = (x * scale).to(x_dtype).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(z * z, axis=0) * inv_hidden + norm_eps)
                if WRITE_RSTD:
                    tl.store(rstd_ptr + row, rstd)
                normed = (z * rstd).to(x_dtype).to(tl.float32)
                res = tl.load(res_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                tl.store(
                    out_ptr + base + cols, (alpha * res + beta * normed).to(out_dtype), eviction_policy="evict_first"
                )
        else:
            in_col = cols < hidden
            scale = _load_centered_scale(weight_ptr, cols, in_col, False)
            alpha, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps, False)
            for row in range(row_start, row_end):
                base = row * hidden
                x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
                z = (x * scale).to(x_dtype).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(z * z, axis=0) * inv_hidden + norm_eps)
                if WRITE_RSTD:
                    tl.store(rstd_ptr + row, rstd)
                normed = (z * rstd).to(x_dtype).to(tl.float32)
                res = tl.load(res_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                tl.store(
                    out_ptr + base + cols,
                    (alpha * res + beta * normed).to(out_dtype),
                    mask=in_col,
                    eviction_policy="evict_first",
                )
    else:
        row = pid
        if row >= n_rows:
            return
        base = row * hidden
        squares = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            scale = _load_centered_scale(weight_ptr, cols, in_col, False)
            z = (x * scale).to(x_dtype).to(tl.float32)
            squares += z * z
        rstd = tl.rsqrt(tl.sum(squares, axis=0) * inv_hidden + norm_eps)
        if WRITE_RSTD:
            tl.store(rstd_ptr + row, rstd)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            scale = _load_centered_scale(weight_ptr, cols, in_col, False)
            z = (x * scale).to(x_dtype).to(tl.float32)
            normed = (z * rstd).to(x_dtype).to(tl.float32)
            res = tl.load(res_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
            alpha, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps, False)
            tl.store(
                out_ptr + base + cols,
                (alpha * res + beta * normed).to(out_dtype),
                mask=in_col,
                eviction_policy="evict_first",
            )


@triton.jit(do_not_specialize=["n_rows", "rows_per_block"])
def _input_scaled_rms_norm_residual_gate_bwd_kernel(
    grad_ptr,
    x_ptr,
    res_ptr,
    weight_ptr,
    rstd_ptr,
    gate_ptr,
    dres_ptr,
    dx_ptr,
    dw_part_ptr,
    dalpha_part_ptr,
    dbeta_part_ptr,
    n_rows,
    hidden,
    inv_hidden,
    rows_per_block,
    temperature,
    gate_eps,
    WRITE_RES: tl.constexpr,
    WRITE_X: tl.constexpr,
    WRITE_W: tl.constexpr,
    WRITE_GATE: tl.constexpr,
    EVEN_H: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    x_dtype = x_ptr.dtype.element_ty
    if SINGLE_PASS and (WRITE_W or WRITE_GATE):
        cols = tl.arange(0, BLOCK)
        in_col = cols < hidden
        mask = None if EVEN_H else in_col
        alpha, beta = _load_residual_coeffs(gate_ptr, cols, mask, temperature, gate_eps, EVEN_H)
        scale = _load_centered_scale(weight_ptr, cols, mask, EVEN_H)
        if WRITE_W:
            dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        if WRITE_GATE:
            dalpha_acc = tl.zeros((BLOCK,), dtype=tl.float32)
            dbeta_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        row_start = pid * rows_per_block
        row_end = tl.minimum(row_start + rows_per_block, n_rows)
        for row in range(row_start, row_end):
            base = row * hidden
            rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
            if EVEN_H:
                grad = tl.load(grad_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
            else:
                grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            if WRITE_RES:
                if EVEN_H:
                    tl.store(
                        dres_ptr + base + cols,
                        (grad * alpha).to(dres_ptr.dtype.element_ty),
                        eviction_policy="evict_first",
                    )
                else:
                    tl.store(
                        dres_ptr + base + cols,
                        (grad * alpha).to(dres_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
            if WRITE_X or WRITE_W or WRITE_GATE:
                if EVEN_H:
                    x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                else:
                    x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                z = (x * scale).to(x_dtype).to(tl.float32)
                if WRITE_X or WRITE_W:
                    gb = grad * beta
                    coeff = rstd * rstd * rstd * (tl.sum(gb * z, axis=0) * inv_hidden)
                    dz = gb * rstd - z * coeff
                    if WRITE_X:
                        if EVEN_H:
                            tl.store(
                                dx_ptr + base + cols,
                                (dz * scale).to(dx_ptr.dtype.element_ty),
                                eviction_policy="evict_first",
                            )
                        else:
                            tl.store(
                                dx_ptr + base + cols,
                                (dz * scale).to(dx_ptr.dtype.element_ty),
                                mask=in_col,
                                eviction_policy="evict_first",
                            )
                    if WRITE_W:
                        dw_acc += dz * x
                if WRITE_GATE:
                    if EVEN_H:
                        res_val = tl.load(res_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                    else:
                        res_val = tl.load(
                            res_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    normed = (z * rstd).to(x_dtype).to(tl.float32)
                    dalpha_acc += grad * res_val
                    dbeta_acc += grad * normed
        part_base = pid * hidden + cols
        if WRITE_W:
            if EVEN_H:
                tl.store(dw_part_ptr + part_base, dw_acc, eviction_policy="evict_first")
            else:
                tl.store(dw_part_ptr + part_base, dw_acc, mask=in_col, eviction_policy="evict_first")
        if WRITE_GATE:
            if EVEN_H:
                tl.store(dalpha_part_ptr + part_base, dalpha_acc, eviction_policy="evict_first")
                tl.store(dbeta_part_ptr + part_base, dbeta_acc, eviction_policy="evict_first")
            else:
                tl.store(dalpha_part_ptr + part_base, dalpha_acc, mask=in_col, eviction_policy="evict_first")
                tl.store(dbeta_part_ptr + part_base, dbeta_acc, mask=in_col, eviction_policy="evict_first")
        return

    if SINGLE_PASS:
        row_start = pid * rows_per_block
        if row_start >= n_rows:
            return
        row_end = tl.minimum(row_start + rows_per_block, n_rows)
        cols = tl.arange(0, BLOCK)
        if EVEN_H:
            alpha, beta = _load_residual_coeffs(gate_ptr, cols, None, temperature, gate_eps, True)
            if WRITE_X:
                scale = _load_centered_scale(weight_ptr, cols, None, True)
            for row in range(row_start, row_end):
                base = row * hidden
                rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
                grad = tl.load(grad_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                if WRITE_RES:
                    tl.store(
                        dres_ptr + base + cols,
                        (grad * alpha).to(dres_ptr.dtype.element_ty),
                        eviction_policy="evict_first",
                    )
                if WRITE_X:
                    gb = grad * beta
                    x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                    z = (x * scale).to(x_dtype).to(tl.float32)
                    coeff = rstd * rstd * rstd * (tl.sum(gb * z, axis=0) * inv_hidden)
                    dz = gb * rstd - z * coeff
                    tl.store(
                        dx_ptr + base + cols, (dz * scale).to(dx_ptr.dtype.element_ty), eviction_policy="evict_first"
                    )
        else:
            in_col = cols < hidden
            alpha, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps, False)
            if WRITE_X:
                scale = _load_centered_scale(weight_ptr, cols, in_col, False)
            for row in range(row_start, row_end):
                base = row * hidden
                rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
                grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                if WRITE_RES:
                    tl.store(
                        dres_ptr + base + cols,
                        (grad * alpha).to(dres_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if WRITE_X:
                    gb = grad * beta
                    x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    z = (x * scale).to(x_dtype).to(tl.float32)
                    coeff = rstd * rstd * rstd * (tl.sum(gb * z, axis=0) * inv_hidden)
                    dz = gb * rstd - z * coeff
                    tl.store(
                        dx_ptr + base + cols,
                        (dz * scale).to(dx_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
    else:
        row = pid
        if row >= n_rows:
            return
        base = row * hidden
        rstd = tl.load(rstd_ptr + row)
        coeff = 0.0
        if WRITE_X:
            dot = tl.zeros((BLOCK,), dtype=tl.float32)
            for start in range(0, hidden, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                in_col = cols < hidden
                grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                _, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps, False)
                x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                scale = _load_centered_scale(weight_ptr, cols, in_col, False)
                z = (x * scale).to(x_dtype).to(tl.float32)
                dot += (grad * beta) * z
            coeff = rstd * rstd * rstd * (tl.sum(dot, axis=0) * inv_hidden)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            alpha, beta = _load_residual_coeffs(gate_ptr, cols, in_col, temperature, gate_eps, False)
            if WRITE_RES:
                tl.store(
                    dres_ptr + base + cols,
                    (grad * alpha).to(dres_ptr.dtype.element_ty),
                    mask=in_col,
                    eviction_policy="evict_first",
                )
            if WRITE_X:
                x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
                scale = _load_centered_scale(weight_ptr, cols, in_col, False)
                z = (x * scale).to(x_dtype).to(tl.float32)
                dz = (grad * beta) * rstd - z * coeff
                tl.store(
                    dx_ptr + base + cols,
                    (dz * scale).to(dx_ptr.dtype.element_ty),
                    mask=in_col,
                    eviction_policy="evict_first",
                )


@triton.jit(do_not_specialize=["n_tokens"])
def _rms_norm_sigmoid_gate_lora_a_fwd_kernel(
    x_ptr,
    gate_ptr,
    a_ptr,
    out_ptr,
    h_ptr,
    rstd_ptr,
    n_tokens,
    n_heads,
    hidden,
    rank,
    inv_head_dim,
    eps,
    WRITE_RSTD: tl.constexpr,
    EVEN_R: tl.constexpr,
    SPLIT_H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    RSTD_HEAD_MAJOR: tl.constexpr = False,
):
    # Fuses per-head weightless RMSNorm + sigmoid gate with o_proj's low-rank lora_A GEMM (h = out @ A^T) on Tensor
    # Cores in one pass over [T, H], splitting heads across SPLIT_H CTAs at short T for full SM saturation.
    m_offs = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    in_m = m_offs < n_tokens
    d_offs = tl.arange(0, BLOCK_D)
    r_offs = tl.arange(0, BLOCK_R)
    in_r = r_offs < rank
    out_dtype = out_ptr.dtype.element_ty
    h_acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    m_mask = in_m[:, None]
    heads_per_split = n_heads // SPLIT_H
    head_start = tl.program_id(1) * heads_per_split
    head_end = head_start + heads_per_split
    for head in range(head_start, head_end):
        col_base = head * BLOCK_D
        ptrs = m_offs[:, None] * hidden + (col_base + d_offs[None, :])
        x = tl.load(x_ptr + ptrs, mask=m_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) * inv_head_dim + eps)
        if WRITE_RSTD:
            rstd_offs = (head * n_tokens + m_offs) if RSTD_HEAD_MAJOR else (m_offs * n_heads + head)
            tl.store(rstd_ptr + rstd_offs, rstd, mask=in_m)
        normed = (x * rstd[:, None]).to(out_dtype).to(tl.float32)
        g = tl.load(gate_ptr + ptrs, mask=m_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        sig = tl.sigmoid(g).to(out_dtype).to(tl.float32)
        out_tile = (normed * sig).to(out_dtype)
        tl.store(out_ptr + ptrs, out_tile, mask=m_mask, eviction_policy="evict_first")
        if EVEN_R:
            a_tile = tl.load(
                a_ptr + r_offs[None, :] * hidden + (col_base + d_offs[:, None]),
                eviction_policy="evict_last",
            ).to(out_dtype)
        else:
            a_tile = tl.load(
                a_ptr + r_offs[None, :] * hidden + (col_base + d_offs[:, None]),
                mask=in_r[None, :],
                other=0.0,
                eviction_policy="evict_last",
            ).to(out_dtype)
        h_acc = tl.dot(out_tile, a_tile, acc=h_acc)
    h_mask = in_m[:, None] if EVEN_R else (in_m[:, None] & in_r[None, :])
    if SPLIT_H == 1:
        tl.store(
            h_ptr + m_offs[:, None] * rank + r_offs[None, :],
            h_acc.to(out_dtype),
            mask=h_mask,
            eviction_policy="evict_first",
        )
    else:
        h_base = tl.program_id(1).to(tl.int64) * n_tokens * rank
        tl.store(
            h_ptr + h_base + m_offs[:, None] * rank + r_offs[None, :],
            h_acc,
            mask=h_mask,
            eviction_policy="evict_first",
        )


@triton.jit
def _bwd_o_norm_gate_head_step(
    grad_ptr,
    x_ptr,
    gate_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    dh_tile,
    da_acc,
    m_offs,
    in_m,
    m_mask,
    d_offs,
    head,
    n_tokens,
    n_heads,
    hidden,
    inv_head_dim,
    x_dtype: tl.constexpr,
    WRITE_X: tl.constexpr,
    WRITE_GATE: tl.constexpr,
    WRITE_DA: tl.constexpr,
    RSTD_HEAD_MAJOR: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    col_base = head * BLOCK_D
    ptrs = m_offs[:, None] * hidden + (col_base + d_offs[None, :])
    x = tl.load(x_ptr + ptrs, mask=m_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    g = tl.load(gate_ptr + ptrs, mask=m_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd_offs = (head * n_tokens + m_offs) if RSTD_HEAD_MAJOR else (m_offs * n_heads + head)
    rstd = tl.load(rstd_ptr + rstd_offs, mask=in_m, other=0.0, eviction_policy="evict_first")
    sig = tl.sigmoid(g).to(x_dtype).to(tl.float32)
    normed = (x * rstd[:, None]).to(x_dtype).to(tl.float32)
    if WRITE_X or WRITE_GATE:
        grad = tl.load(grad_ptr + ptrs, mask=m_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        gs = grad * sig
        if WRITE_X:
            coeff = rstd * rstd * rstd * (tl.sum(gs * x, axis=1) * inv_head_dim)
            dx = gs * rstd[:, None] - x * coeff[:, None]
            tl.store(dx_ptr + ptrs, dx.to(dx_ptr.dtype.element_ty), mask=m_mask, eviction_policy="evict_first")
        if WRITE_GATE:
            dgate = gs * normed * (1.0 - sig)
            tl.store(
                dgate_ptr + ptrs, dgate.to(dgate_ptr.dtype.element_ty), mask=m_mask, eviction_policy="evict_first"
            )
    if WRITE_DA:
        gated_tile = (normed * sig).to(x_dtype)
        da_acc = tl.dot(tl.trans(dh_tile), gated_tile, acc=da_acc)
    return da_acc


@triton.jit(do_not_specialize=["n_tokens", "toks_per_cta"])
def _rms_norm_sigmoid_gate_bwd_lora_da_kernel(
    grad_ptr,
    x_ptr,
    gate_ptr,
    rstd_ptr,
    dh_ptr,
    dx_ptr,
    dgate_ptr,
    da_part_ptr,
    n_tokens,
    n_heads,
    hidden,
    rank,
    inv_head_dim,
    toks_per_cta,
    WRITE_X: tl.constexpr,
    WRITE_GATE: tl.constexpr,
    WRITE_DA: tl.constexpr,
    EVEN_R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    RSTD_HEAD_MAJOR: tl.constexpr = False,
    H_PACK: tl.constexpr = 1,
):
    """Fused backward for ``rms_norm_sigmoid_gate`` + LoRA ``o_proj`` ``dA = dh.T @ gated`` without saving ``gated``."""
    split_id = tl.program_id(0).to(tl.int64)
    head0 = tl.program_id(1).to(tl.int64) * H_PACK
    t_start = split_id * toks_per_cta
    t_end = tl.minimum(t_start + toks_per_cta, n_tokens)
    d_offs = tl.arange(0, BLOCK_D)
    r_offs = tl.arange(0, BLOCK_R)
    in_r = r_offs < rank
    x_dtype: tl.constexpr = x_ptr.dtype.element_ty
    if WRITE_DA:
        da0 = tl.zeros((BLOCK_R, BLOCK_D), dtype=tl.float32)
        if H_PACK >= 2:
            da1 = tl.zeros((BLOCK_R, BLOCK_D), dtype=tl.float32)
        if H_PACK >= 4:
            da2 = tl.zeros((BLOCK_R, BLOCK_D), dtype=tl.float32)
            da3 = tl.zeros((BLOCK_R, BLOCK_D), dtype=tl.float32)

    t = t_start
    while t < t_end:
        m_offs = t + tl.arange(0, BLOCK_M)
        in_m = m_offs < t_end
        m_mask = in_m[:, None]
        if WRITE_DA:
            dh_mask = m_mask if EVEN_R else (m_mask & in_r[None, :])
            dh_tile = tl.load(
                dh_ptr + m_offs[:, None] * rank + r_offs[None, :],
                mask=dh_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(x_dtype)
            da0 = _bwd_o_norm_gate_head_step(
                grad_ptr,
                x_ptr,
                gate_ptr,
                rstd_ptr,
                dx_ptr,
                dgate_ptr,
                dh_tile,
                da0,
                m_offs,
                in_m,
                m_mask,
                d_offs,
                head0,
                n_tokens,
                n_heads,
                hidden,
                inv_head_dim,
                x_dtype,
                WRITE_X,
                WRITE_GATE,
                True,
                RSTD_HEAD_MAJOR,
                BLOCK_D,
            )
            if H_PACK >= 2:
                da1 = _bwd_o_norm_gate_head_step(
                    grad_ptr,
                    x_ptr,
                    gate_ptr,
                    rstd_ptr,
                    dx_ptr,
                    dgate_ptr,
                    dh_tile,
                    da1,
                    m_offs,
                    in_m,
                    m_mask,
                    d_offs,
                    head0 + 1,
                    n_tokens,
                    n_heads,
                    hidden,
                    inv_head_dim,
                    x_dtype,
                    WRITE_X,
                    WRITE_GATE,
                    True,
                    RSTD_HEAD_MAJOR,
                    BLOCK_D,
                )
            if H_PACK >= 4:
                da2 = _bwd_o_norm_gate_head_step(
                    grad_ptr,
                    x_ptr,
                    gate_ptr,
                    rstd_ptr,
                    dx_ptr,
                    dgate_ptr,
                    dh_tile,
                    da2,
                    m_offs,
                    in_m,
                    m_mask,
                    d_offs,
                    head0 + 2,
                    n_tokens,
                    n_heads,
                    hidden,
                    inv_head_dim,
                    x_dtype,
                    WRITE_X,
                    WRITE_GATE,
                    True,
                    RSTD_HEAD_MAJOR,
                    BLOCK_D,
                )
                da3 = _bwd_o_norm_gate_head_step(
                    grad_ptr,
                    x_ptr,
                    gate_ptr,
                    rstd_ptr,
                    dx_ptr,
                    dgate_ptr,
                    dh_tile,
                    da3,
                    m_offs,
                    in_m,
                    m_mask,
                    d_offs,
                    head0 + 3,
                    n_tokens,
                    n_heads,
                    hidden,
                    inv_head_dim,
                    x_dtype,
                    WRITE_X,
                    WRITE_GATE,
                    True,
                    RSTD_HEAD_MAJOR,
                    BLOCK_D,
                )
        else:
            _bwd_o_norm_gate_head_step(
                grad_ptr,
                x_ptr,
                gate_ptr,
                rstd_ptr,
                dx_ptr,
                dgate_ptr,
                0.0,
                0.0,
                m_offs,
                in_m,
                m_mask,
                d_offs,
                head0,
                n_tokens,
                n_heads,
                hidden,
                inv_head_dim,
                x_dtype,
                WRITE_X,
                WRITE_GATE,
                False,
                RSTD_HEAD_MAJOR,
                BLOCK_D,
            )
            if H_PACK >= 2:
                _bwd_o_norm_gate_head_step(
                    grad_ptr,
                    x_ptr,
                    gate_ptr,
                    rstd_ptr,
                    dx_ptr,
                    dgate_ptr,
                    0.0,
                    0.0,
                    m_offs,
                    in_m,
                    m_mask,
                    d_offs,
                    head0 + 1,
                    n_tokens,
                    n_heads,
                    hidden,
                    inv_head_dim,
                    x_dtype,
                    WRITE_X,
                    WRITE_GATE,
                    False,
                    RSTD_HEAD_MAJOR,
                    BLOCK_D,
                )
            if H_PACK >= 4:
                _bwd_o_norm_gate_head_step(
                    grad_ptr,
                    x_ptr,
                    gate_ptr,
                    rstd_ptr,
                    dx_ptr,
                    dgate_ptr,
                    0.0,
                    0.0,
                    m_offs,
                    in_m,
                    m_mask,
                    d_offs,
                    head0 + 2,
                    n_tokens,
                    n_heads,
                    hidden,
                    inv_head_dim,
                    x_dtype,
                    WRITE_X,
                    WRITE_GATE,
                    False,
                    RSTD_HEAD_MAJOR,
                    BLOCK_D,
                )
                _bwd_o_norm_gate_head_step(
                    grad_ptr,
                    x_ptr,
                    gate_ptr,
                    rstd_ptr,
                    dx_ptr,
                    dgate_ptr,
                    0.0,
                    0.0,
                    m_offs,
                    in_m,
                    m_mask,
                    d_offs,
                    head0 + 3,
                    n_tokens,
                    n_heads,
                    hidden,
                    inv_head_dim,
                    x_dtype,
                    WRITE_X,
                    WRITE_GATE,
                    False,
                    RSTD_HEAD_MAJOR,
                    BLOCK_D,
                )
        t += BLOCK_M

    if WRITE_DA:
        da_base = split_id * rank * hidden
        da_r_offs = da_base + r_offs[:, None] * hidden
        if EVEN_R:
            tl.store(da_part_ptr + da_r_offs + (head0 * BLOCK_D + d_offs[None, :]), da0, eviction_policy="evict_first")
            if H_PACK >= 2:
                tl.store(
                    da_part_ptr + da_r_offs + ((head0 + 1) * BLOCK_D + d_offs[None, :]),
                    da1,
                    eviction_policy="evict_first",
                )
            if H_PACK >= 4:
                tl.store(
                    da_part_ptr + da_r_offs + ((head0 + 2) * BLOCK_D + d_offs[None, :]),
                    da2,
                    eviction_policy="evict_first",
                )
                tl.store(
                    da_part_ptr + da_r_offs + ((head0 + 3) * BLOCK_D + d_offs[None, :]),
                    da3,
                    eviction_policy="evict_first",
                )
        else:
            tl.store(
                da_part_ptr + da_r_offs + (head0 * BLOCK_D + d_offs[None, :]),
                da0,
                mask=in_r[:, None],
                eviction_policy="evict_first",
            )
            if H_PACK >= 2:
                tl.store(
                    da_part_ptr + da_r_offs + ((head0 + 1) * BLOCK_D + d_offs[None, :]),
                    da1,
                    mask=in_r[:, None],
                    eviction_policy="evict_first",
                )
            if H_PACK >= 4:
                tl.store(
                    da_part_ptr + da_r_offs + ((head0 + 2) * BLOCK_D + d_offs[None, :]),
                    da2,
                    mask=in_r[:, None],
                    eviction_policy="evict_first",
                )
                tl.store(
                    da_part_ptr + da_r_offs + ((head0 + 3) * BLOCK_D + d_offs[None, :]),
                    da3,
                    mask=in_r[:, None],
                    eviction_policy="evict_first",
                )


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_sigmoid_gate_fwd_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    head_dim,
    inv_head_dim,
    eps,
    EVEN_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    out_dtype = out_ptr.dtype.element_ty
    if SINGLE_PASS:
        row_base = tl.program_id(0).to(tl.int64) * ROWS_PER_CTA
        row_offs = row_base + tl.arange(0, ROWS_PER_CTA)
        cols = tl.arange(0, BLOCK)
        ptrs = row_offs[:, None] * head_dim + cols[None, :]
        if EVEN_D and row_base + ROWS_PER_CTA <= n_rows:
            x = tl.load(x_ptr + ptrs, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=1) * inv_head_dim + eps)
            tl.store(rstd_ptr + row_offs, rstd, eviction_policy="evict_first")
            normed = (x * rstd[:, None]).to(out_dtype).to(tl.float32)
            g = tl.load(gate_ptr + ptrs, eviction_policy="evict_first").to(tl.float32)
            sig = tl.sigmoid(g).to(out_dtype).to(tl.float32)
            tl.store(out_ptr + ptrs, (normed * sig).to(out_dtype), eviction_policy="evict_first")
        else:
            in_row = row_offs < n_rows
            mask = in_row[:, None] if EVEN_D else (in_row[:, None] & (cols[None, :] < head_dim))
            x = tl.load(x_ptr + ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=1) * inv_head_dim + eps)
            tl.store(rstd_ptr + row_offs, rstd, mask=in_row, eviction_policy="evict_first")
            normed = (x * rstd[:, None]).to(out_dtype).to(tl.float32)
            g = tl.load(gate_ptr + ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            sig = tl.sigmoid(g).to(out_dtype).to(tl.float32)
            tl.store(out_ptr + ptrs, (normed * sig).to(out_dtype), mask=mask, eviction_policy="evict_first")
    else:
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        base = row * head_dim
        squares = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, head_dim, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + base + cols, mask=cols < head_dim, other=0.0).to(tl.float32)
            squares += x * x
        rstd = tl.rsqrt(tl.sum(squares, axis=0) * inv_head_dim + eps)
        tl.store(rstd_ptr + row, rstd)
        for start in range(0, head_dim, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < head_dim
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            normed = (x * rstd).to(out_dtype).to(tl.float32)
            g = tl.load(gate_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g).to(out_dtype).to(tl.float32)
            tl.store(out_ptr + base + cols, (normed * sig).to(out_dtype), mask=in_col)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_sigmoid_gate_bwd_kernel(
    grad_ptr,
    x_ptr,
    gate_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    n_rows,
    head_dim,
    inv_head_dim,
    WRITE_X: tl.constexpr,
    WRITE_GATE: tl.constexpr,
    EVEN_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x_dtype = x_ptr.dtype.element_ty
    if SINGLE_PASS:
        row_base = tl.program_id(0).to(tl.int64) * ROWS_PER_CTA
        row_offs = row_base + tl.arange(0, ROWS_PER_CTA)
        cols = tl.arange(0, BLOCK)
        ptrs = row_offs[:, None] * head_dim + cols[None, :]
        if EVEN_D and row_base + ROWS_PER_CTA <= n_rows:
            rstd = tl.load(rstd_ptr + row_offs, eviction_policy="evict_first")
            grad = tl.load(grad_ptr + ptrs, eviction_policy="evict_first").to(tl.float32)
            x = tl.load(x_ptr + ptrs, eviction_policy="evict_first").to(tl.float32)
            g = tl.load(gate_ptr + ptrs, eviction_policy="evict_first").to(tl.float32)
            sig = tl.sigmoid(g).to(x_dtype).to(tl.float32)
            gs = grad * sig
            if WRITE_X:
                coeff = rstd * rstd * rstd * (tl.sum(gs * x, axis=1) * inv_head_dim)
                dx = gs * rstd[:, None] - x * coeff[:, None]
                tl.store(dx_ptr + ptrs, dx.to(dx_ptr.dtype.element_ty), eviction_policy="evict_first")
            if WRITE_GATE:
                normed = (x * rstd[:, None]).to(x_dtype).to(tl.float32)
                dgate = gs * normed * (1.0 - sig)
                tl.store(dgate_ptr + ptrs, dgate.to(dgate_ptr.dtype.element_ty), eviction_policy="evict_first")
            return
        in_row = row_offs < n_rows
        mask = in_row[:, None] if EVEN_D else (in_row[:, None] & (cols[None, :] < head_dim))
        rstd = tl.load(rstd_ptr + row_offs, mask=in_row, other=0.0, eviction_policy="evict_first")
        grad = tl.load(grad_ptr + ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x = tl.load(x_ptr + ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        g = tl.load(gate_ptr + ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        sig = tl.sigmoid(g).to(x_dtype).to(tl.float32)
        gs = grad * sig
        if WRITE_X:
            coeff = rstd * rstd * rstd * (tl.sum(gs * x, axis=1) * inv_head_dim)
            dx = gs * rstd[:, None] - x * coeff[:, None]
            tl.store(dx_ptr + ptrs, dx.to(dx_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
        if WRITE_GATE:
            normed = (x * rstd[:, None]).to(x_dtype).to(tl.float32)
            dgate = gs * normed * (1.0 - sig)
            tl.store(dgate_ptr + ptrs, dgate.to(dgate_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
    else:
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        base = row * head_dim
        rstd = tl.load(rstd_ptr + row)
        coeff = 0.0
        if WRITE_X:
            dot = tl.zeros((BLOCK,), dtype=tl.float32)
            for start in range(0, head_dim, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                in_col = cols < head_dim
                grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                g = tl.load(gate_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                sig = tl.sigmoid(g).to(x_dtype).to(tl.float32)
                dot += (grad * sig) * x
            coeff = rstd * rstd * rstd * (tl.sum(dot, axis=0) * inv_head_dim)
        for start in range(0, head_dim, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < head_dim
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            g = tl.load(gate_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g).to(x_dtype).to(tl.float32)
            gs = grad * sig
            if WRITE_X:
                dx = gs * rstd - x * coeff
                tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=in_col)
            if WRITE_GATE:
                normed = (x * rstd).to(x_dtype).to(tl.float32)
                dgate = gs * normed * (1.0 - sig)
                tl.store(dgate_ptr + base + cols, dgate.to(dgate_ptr.dtype.element_ty), mask=in_col)


@triton.jit(do_not_specialize=["n_q_rows", "n_k_rows", "q_grid", "n_ctas", "q_stride_t", "k_stride_t"])
def _qk_rms_norm_nope_bthd_fwd_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    rstd_ptr,
    n_q_rows,
    n_k_rows,
    q_grid,
    n_ctas,
    n_q_heads,
    n_k_heads,
    q_stride_t,
    k_stride_t,
    head_dim,
    inv_head_dim,
    eps,
    q_scale,
    WRITE_RSTD: tl.constexpr,
    EVEN_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= n_ctas:
        return
    is_q = pid < q_grid
    cols = tl.arange(0, BLOCK)
    out_dtype = q_out_ptr.dtype.element_ty
    if is_q:
        row_base = pid * ROWS_PER_CTA
        row_offs = row_base + tl.arange(0, ROWS_PER_CTA)
        in_ptrs = (
            (row_offs // n_q_heads)[:, None] * q_stride_t + (row_offs % n_q_heads)[:, None] * head_dim + cols[None, :]
        )
        out_ptrs = row_offs[:, None] * head_dim + cols[None, :]
        if EVEN_D and row_base + ROWS_PER_CTA <= n_q_rows:
            x = tl.load(q_ptr + in_ptrs, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=1) * inv_head_dim + eps)
            if WRITE_RSTD:
                tl.store(rstd_ptr + row_offs, rstd, eviction_policy="evict_first")
            y = ((x * rstd[:, None]).to(out_dtype).to(tl.float32) * q_scale).to(out_dtype)
            tl.store(q_out_ptr + out_ptrs, y, eviction_policy="evict_first")
            return
        in_row = row_offs < n_q_rows
        mask = in_row[:, None] if EVEN_D else (in_row[:, None] & (cols[None, :] < head_dim))
        x = tl.load(q_ptr + in_ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) * inv_head_dim + eps)
        if WRITE_RSTD:
            tl.store(rstd_ptr + row_offs, rstd, mask=in_row, eviction_policy="evict_first")
        y = ((x * rstd[:, None]).to(out_dtype).to(tl.float32) * q_scale).to(out_dtype)
        tl.store(q_out_ptr + out_ptrs, y, mask=mask, eviction_policy="evict_first")
        return
    row_base = (pid - q_grid) * ROWS_PER_CTA
    row_offs = row_base + tl.arange(0, ROWS_PER_CTA)
    in_ptrs = (
        (row_offs // n_k_heads)[:, None] * k_stride_t + (row_offs % n_k_heads)[:, None] * head_dim + cols[None, :]
    )
    out_ptrs = row_offs[:, None] * head_dim + cols[None, :]
    if EVEN_D and row_base + ROWS_PER_CTA <= n_k_rows:
        x = tl.load(k_ptr + in_ptrs, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) * inv_head_dim + eps)
        if WRITE_RSTD:
            tl.store(rstd_ptr + n_q_rows + row_offs, rstd, eviction_policy="evict_first")
        tl.store(k_out_ptr + out_ptrs, (x * rstd[:, None]).to(out_dtype), eviction_policy="evict_first")
        return
    in_row = row_offs < n_k_rows
    mask = in_row[:, None] if EVEN_D else (in_row[:, None] & (cols[None, :] < head_dim))
    x = tl.load(k_ptr + in_ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) * inv_head_dim + eps)
    if WRITE_RSTD:
        tl.store(rstd_ptr + n_q_rows + row_offs, rstd, mask=in_row, eviction_policy="evict_first")
    tl.store(k_out_ptr + out_ptrs, (x * rstd[:, None]).to(out_dtype), mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_q_rows", "n_k_rows", "q_grid", "n_ctas"])
def _qk_rms_norm_nope_bthd_bwd_kernel(
    grad_q_ptr,
    grad_k_ptr,
    q_ref_ptr,
    k_ref_ptr,
    rstd_ptr,
    dq_ptr,
    dk_ptr,
    n_q_rows,
    n_k_rows,
    q_grid,
    n_ctas,
    head_dim,
    inv_head_dim,
    q_scale,
    inv_q_scale,
    USE_OUT: tl.constexpr,
    WRITE_Q: tl.constexpr,
    WRITE_K: tl.constexpr,
    EVEN_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= n_ctas:
        return
    is_q = pid < q_grid
    if is_q and not WRITE_Q:
        return
    if not is_q and not WRITE_K:
        return
    cols = tl.arange(0, BLOCK)
    dx_dtype = dq_ptr.dtype.element_ty
    if is_q:
        row_base = pid * ROWS_PER_CTA
        row_offs = row_base + tl.arange(0, ROWS_PER_CTA)
        ptrs = row_offs[:, None] * head_dim + cols[None, :]
        full_cta = EVEN_D and row_base + ROWS_PER_CTA <= n_q_rows
        if full_cta:
            g = tl.load(grad_q_ptr + ptrs, eviction_policy="evict_first").to(tl.float32)
            ref = tl.load(q_ref_ptr + ptrs, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.load(rstd_ptr + row_offs, eviction_policy="evict_first")
        else:
            in_row = row_offs < n_q_rows
            mask = in_row[:, None] if EVEN_D else (in_row[:, None] & (cols[None, :] < head_dim))
            g = tl.load(grad_q_ptr + ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            ref = tl.load(q_ref_ptr + ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.load(rstd_ptr + row_offs, mask=in_row, other=0.0, eviction_policy="evict_first")
        if USE_OUT:
            mean_gu = tl.sum(g * ref, axis=1) * inv_head_dim
            dx = (rstd[:, None] * (g * q_scale - ref * (mean_gu * inv_q_scale)[:, None])).to(dx_dtype)
        else:
            dy = g * q_scale
            coeff = rstd * rstd * rstd * (tl.sum(dy * ref, axis=1) * inv_head_dim)
            dx = (dy * rstd[:, None] - ref * coeff[:, None]).to(dx_dtype)
        if full_cta:
            tl.store(dq_ptr + ptrs, dx, eviction_policy="evict_first")
        else:
            in_row = row_offs < n_q_rows
            mask = in_row[:, None] if EVEN_D else (in_row[:, None] & (cols[None, :] < head_dim))
            tl.store(dq_ptr + ptrs, dx, mask=mask, eviction_policy="evict_first")
        return
    row_base = (pid - q_grid) * ROWS_PER_CTA
    row_offs = row_base + tl.arange(0, ROWS_PER_CTA)
    ptrs = row_offs[:, None] * head_dim + cols[None, :]
    full_cta = EVEN_D and row_base + ROWS_PER_CTA <= n_k_rows
    if full_cta:
        g = tl.load(grad_k_ptr + ptrs, eviction_policy="evict_first").to(tl.float32)
        ref = tl.load(k_ref_ptr + ptrs, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + n_q_rows + row_offs, eviction_policy="evict_first")
    else:
        in_row = row_offs < n_k_rows
        mask = in_row[:, None] if EVEN_D else (in_row[:, None] & (cols[None, :] < head_dim))
        g = tl.load(grad_k_ptr + ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        ref = tl.load(k_ref_ptr + ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + n_q_rows + row_offs, mask=in_row, other=0.0, eviction_policy="evict_first")
    if USE_OUT:
        mean_gu = tl.sum(g * ref, axis=1) * inv_head_dim
        dx = (rstd[:, None] * (g - ref * mean_gu[:, None])).to(dx_dtype)
    else:
        coeff = rstd * rstd * rstd * (tl.sum(g * ref, axis=1) * inv_head_dim)
        dx = (g * rstd[:, None] - ref * coeff[:, None]).to(dx_dtype)
    if full_cta:
        tl.store(dk_ptr + ptrs, dx, eviction_policy="evict_first")
    else:
        in_row = row_offs < n_k_rows
        mask = in_row[:, None] if EVEN_D else (in_row[:, None] & (cols[None, :] < head_dim))
        tl.store(dk_ptr + ptrs, dx, mask=mask, eviction_policy="evict_first")


@triton.jit(
    do_not_specialize=[
        "n_ctas",
        "q_total_ctas",
        "n_q_rows",
        "n_k_rows",
        "seq_len",
        "cos_batch",
        "q_stride_t",
        "k_stride_t",
    ]
)
def _qk_rms_norm_rope_bthd_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    rstd_ptr,
    n_ctas,
    q_total_ctas,
    n_q_rows,
    n_k_rows,
    seq_len,
    cos_batch,
    n_q_heads,
    n_k_heads,
    q_stride_t,
    k_stride_t,
    q_ctas,
    k_ctas,
    head_dim,
    half_dim,
    inv_head_dim,
    eps,
    q_scale,
    WRITE_RSTD: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    COS_BROADCAST: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    EVEN_Q: tl.constexpr,
    K_TOKS_PER_CTA: tl.constexpr,
    H_TILE: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= n_ctas:
        return
    cols = tl.arange(0, HALF_BLOCK)
    out_dtype = q_out_ptr.dtype.element_ty
    if pid < q_total_ctas:
        tok = pid // q_ctas
        h_blk = pid % q_ctas
        h_offs = h_blk * H_TILE + tl.arange(0, H_TILE)
        in_base = tok * q_stride_t + h_offs[:, None] * head_dim
        out_base = (tok * n_q_heads + h_offs[:, None]) * head_dim
        if EVEN_Q and EVEN_HALF:
            full_cols = tl.arange(0, 2 * HALF_BLOCK)
            x_full = tl.load(q_ptr + in_base + full_cols[None, :], eviction_policy="evict_first")
            x1_raw, x2_raw = tl.split(tl.permute(tl.reshape(x_full, (H_TILE, 2, HALF_BLOCK)), (0, 2, 1)))
            x1, x2 = x1_raw.to(tl.float32), x2_raw.to(tl.float32)
        elif EVEN_HALF:
            in_h = h_offs < n_q_heads
            full_cols = tl.arange(0, 2 * HALF_BLOCK)
            x_full = tl.load(
                q_ptr + in_base + full_cols[None, :], mask=in_h[:, None], other=0.0, eviction_policy="evict_first"
            )
            x1_raw, x2_raw = tl.split(tl.permute(tl.reshape(x_full, (H_TILE, 2, HALF_BLOCK)), (0, 2, 1)))
            x1, x2 = x1_raw.to(tl.float32), x2_raw.to(tl.float32)
        else:
            in_h = h_offs < n_q_heads
            mask = in_h[:, None] & (cols[None, :] < half_dim)
            x1 = tl.load(q_ptr + in_base + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            x2 = tl.load(
                q_ptr + in_base + half_dim + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=1) * inv_head_dim + eps)
        if WRITE_RSTD:
            if EVEN_Q:
                tl.store(rstd_ptr + tok * n_q_heads + h_offs, rstd, eviction_policy="evict_first")
            else:
                tl.store(
                    rstd_ptr + tok * n_q_heads + h_offs, rstd, mask=h_offs < n_q_heads, eviction_policy="evict_first"
                )
        y1 = ((x1 * rstd[:, None]).to(out_dtype).to(tl.float32) * q_scale).to(out_dtype)
        y2 = ((x2 * rstd[:, None]).to(out_dtype).to(tl.float32) * q_scale).to(out_dtype)
        if APPLY_ROPE:
            y1_f = y1.to(tl.float32)
            y2_f = y2.to(tl.float32)
            if COS_BROADCAST:
                b = tok // seq_len
                t = tok % seq_len
                cos_base = ((b % cos_batch) * seq_len + t) * head_dim
            else:
                cos_base = tok * head_dim
            qc1, qc2, qs1, qs2 = _load_rope_1d(cos_ptr, sin_ptr, cos_base, cols, half_dim, EVEN_HALF, HALF_BLOCK)
            out1 = (y1_f * qc1 - y2_f * qs1).to(out_dtype)
            out2 = (y2_f * qc2 + y1_f * qs2).to(out_dtype)
        else:
            out1 = y1
            out2 = y2
        if EVEN_Q and EVEN_HALF:
            out_full = tl.reshape(tl.permute(tl.join(out1, out2), (0, 2, 1)), (H_TILE, 2 * HALF_BLOCK))
            tl.store(q_out_ptr + out_base + full_cols[None, :], out_full, eviction_policy="evict_first")
        elif EVEN_HALF:
            in_h = h_offs < n_q_heads
            out_full = tl.reshape(tl.permute(tl.join(out1, out2), (0, 2, 1)), (H_TILE, 2 * HALF_BLOCK))
            tl.store(
                q_out_ptr + out_base + full_cols[None, :], out_full, mask=in_h[:, None], eviction_policy="evict_first"
            )
        else:
            in_h = h_offs < n_q_heads
            mask = in_h[:, None] & (cols[None, :] < half_dim)
            tl.store(q_out_ptr + out_base + cols[None, :], out1, mask=mask, eviction_policy="evict_first")
            tl.store(q_out_ptr + out_base + half_dim + cols[None, :], out2, mask=mask, eviction_policy="evict_first")
        return
    k_pid = pid - q_total_ctas
    if K_TOKS_PER_CTA > 1:
        k_row_offs = k_pid * H_TILE + tl.arange(0, H_TILE)
        k_in_h = k_row_offs < n_k_rows
        k_tok = k_row_offs // n_k_heads
        k_h = k_row_offs % n_k_heads
        k_in_base = k_tok[:, None] * k_stride_t + k_h[:, None] * head_dim
        k_out_base = k_row_offs[:, None] * head_dim
        k_rstd_offs = n_q_rows + k_row_offs
    else:
        k_tok_s = k_pid // k_ctas
        k_h_blk = k_pid % k_ctas
        k_h_offs = k_h_blk * H_TILE + tl.arange(0, H_TILE)
        k_in_h = k_h_offs < n_k_heads
        k_in_base = k_tok_s * k_stride_t + k_h_offs[:, None] * head_dim
        k_out_base = (k_tok_s * n_k_heads + k_h_offs[:, None]) * head_dim
        k_rstd_offs = n_q_rows + k_tok_s * n_k_heads + k_h_offs
    k_mask = k_in_h[:, None] if EVEN_HALF else (k_in_h[:, None] & (cols[None, :] < half_dim))
    if EVEN_HALF:
        k_full_cols = tl.arange(0, 2 * HALF_BLOCK)
        kx_full = tl.load(
            k_ptr + k_in_base + k_full_cols[None, :], mask=k_in_h[:, None], other=0.0, eviction_policy="evict_first"
        )
        kx1_raw, kx2_raw = tl.split(tl.permute(tl.reshape(kx_full, (H_TILE, 2, HALF_BLOCK)), (0, 2, 1)))
        kx1, kx2 = kx1_raw.to(tl.float32), kx2_raw.to(tl.float32)
    else:
        kx1 = tl.load(k_ptr + k_in_base + cols[None, :], mask=k_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        kx2 = tl.load(
            k_ptr + k_in_base + half_dim + cols[None, :], mask=k_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
    k_rstd = tl.rsqrt(tl.sum(kx1 * kx1 + kx2 * kx2, axis=1) * inv_head_dim + eps)
    if WRITE_RSTD:
        tl.store(rstd_ptr + k_rstd_offs, k_rstd, mask=k_in_h, eviction_policy="evict_first")
    ky1 = (kx1 * k_rstd[:, None]).to(out_dtype)
    ky2 = (kx2 * k_rstd[:, None]).to(out_dtype)
    if APPLY_ROPE:
        ky1_f = ky1.to(tl.float32)
        ky2_f = ky2.to(tl.float32)
        if K_TOKS_PER_CTA > 1:
            if COS_BROADCAST:
                kb = k_tok // seq_len
                kt = k_tok % seq_len
                k_cos_base = ((kb % cos_batch) * seq_len + kt) * head_dim
            else:
                k_cos_base = k_tok * head_dim
            kc1, kc2, ks1, ks2 = _load_rope_2d(cos_ptr, sin_ptr, k_cos_base, cols, half_dim, k_mask)
        else:
            if COS_BROADCAST:
                kb = k_tok_s // seq_len
                kt = k_tok_s % seq_len
                k_cos_base = ((kb % cos_batch) * seq_len + kt) * head_dim
            else:
                k_cos_base = k_tok_s * head_dim
            kc1, kc2, ks1, ks2 = _load_rope_1d(cos_ptr, sin_ptr, k_cos_base, cols, half_dim, EVEN_HALF, HALF_BLOCK)
        k_out1 = (ky1_f * kc1 - ky2_f * ks1).to(out_dtype)
        k_out2 = (ky2_f * kc2 + ky1_f * ks2).to(out_dtype)
    else:
        k_out1 = ky1
        k_out2 = ky2
    if EVEN_HALF:
        k_out_full = tl.reshape(tl.permute(tl.join(k_out1, k_out2), (0, 2, 1)), (H_TILE, 2 * HALF_BLOCK))
        tl.store(
            k_out_ptr + k_out_base + k_full_cols[None, :],
            k_out_full,
            mask=k_in_h[:, None],
            eviction_policy="evict_first",
        )
    else:
        tl.store(k_out_ptr + k_out_base + cols[None, :], k_out1, mask=k_mask, eviction_policy="evict_first")
        tl.store(k_out_ptr + k_out_base + half_dim + cols[None, :], k_out2, mask=k_mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_ctas", "q_total_ctas", "n_q_rows", "n_k_rows", "seq_len", "cos_batch"])
def _qk_rms_norm_rope_bthd_bwd_kernel(
    grad_q_ptr,
    grad_k_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dq_ptr,
    dk_ptr,
    n_ctas,
    q_total_ctas,
    n_q_rows,
    n_k_rows,
    seq_len,
    cos_batch,
    n_q_heads,
    n_k_heads,
    q_ctas,
    k_ctas,
    head_dim,
    half_dim,
    inv_head_dim,
    q_scale,
    inv_q_scale,
    APPLY_ROPE: tl.constexpr,
    COS_BROADCAST: tl.constexpr,
    USE_OUT: tl.constexpr,
    WRITE_Q: tl.constexpr,
    WRITE_K: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    EVEN_Q: tl.constexpr,
    K_TOKS_PER_CTA: tl.constexpr,
    H_TILE: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= n_ctas:
        return
    cols = tl.arange(0, HALF_BLOCK)
    dx_dtype = dq_ptr.dtype.element_ty
    if pid < q_total_ctas:
        if not WRITE_Q:
            return
        tok = pid // q_ctas
        h_blk = pid % q_ctas
        h_offs = h_blk * H_TILE + tl.arange(0, H_TILE)
        base = (tok * n_q_heads + h_offs[:, None]) * head_dim
        if EVEN_Q and EVEN_HALF:
            full_cols = tl.arange(0, 2 * HALF_BLOCK)
            g_full = tl.load(grad_q_ptr + base + full_cols[None, :], eviction_policy="evict_first")
            g1_raw, g2_raw = tl.split(tl.permute(tl.reshape(g_full, (H_TILE, 2, HALF_BLOCK)), (0, 2, 1)))
            g1, g2 = g1_raw.to(tl.float32), g2_raw.to(tl.float32)
            x_full = tl.load(q_ptr + base + full_cols[None, :], eviction_policy="evict_first")
            x1_raw, x2_raw = tl.split(tl.permute(tl.reshape(x_full, (H_TILE, 2, HALF_BLOCK)), (0, 2, 1)))
            x1, x2 = x1_raw.to(tl.float32), x2_raw.to(tl.float32)
            rstd = tl.load(rstd_ptr + tok * n_q_heads + h_offs, eviction_policy="evict_first")
        elif EVEN_HALF:
            in_h = h_offs < n_q_heads
            full_cols = tl.arange(0, 2 * HALF_BLOCK)
            g_full = tl.load(
                grad_q_ptr + base + full_cols[None, :], mask=in_h[:, None], other=0.0, eviction_policy="evict_first"
            )
            g1_raw, g2_raw = tl.split(tl.permute(tl.reshape(g_full, (H_TILE, 2, HALF_BLOCK)), (0, 2, 1)))
            g1, g2 = g1_raw.to(tl.float32), g2_raw.to(tl.float32)
            x_full = tl.load(
                q_ptr + base + full_cols[None, :], mask=in_h[:, None], other=0.0, eviction_policy="evict_first"
            )
            x1_raw, x2_raw = tl.split(tl.permute(tl.reshape(x_full, (H_TILE, 2, HALF_BLOCK)), (0, 2, 1)))
            x1, x2 = x1_raw.to(tl.float32), x2_raw.to(tl.float32)
            rstd = tl.load(rstd_ptr + tok * n_q_heads + h_offs, mask=in_h, other=0.0, eviction_policy="evict_first")
        else:
            in_h = h_offs < n_q_heads
            mask = in_h[:, None] & (cols[None, :] < half_dim)
            g1 = tl.load(grad_q_ptr + base + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            g2 = tl.load(
                grad_q_ptr + base + half_dim + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x1 = tl.load(q_ptr + base + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            x2 = tl.load(
                q_ptr + base + half_dim + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            rstd = tl.load(rstd_ptr + tok * n_q_heads + h_offs, mask=in_h, other=0.0, eviction_policy="evict_first")
        if USE_OUT:
            # Orthogonal RoPE preserves inner products: mean(dy * y) == mean(g * out), so dx = rstd * R^T(s*g - (c/s)*out).
            mean_gu = tl.sum(g1 * x1 + g2 * x2, axis=1) * inv_head_dim
            du1 = g1 * q_scale - x1 * (mean_gu * inv_q_scale)[:, None]
            du2 = g2 * q_scale - x2 * (mean_gu * inv_q_scale)[:, None]
            if APPLY_ROPE:
                if COS_BROADCAST:
                    b = tok // seq_len
                    t = tok % seq_len
                    cos_base = ((b % cos_batch) * seq_len + t) * head_dim
                else:
                    cos_base = tok * head_dim
                qc1, qc2, qs1, qs2 = _load_rope_1d(cos_ptr, sin_ptr, cos_base, cols, half_dim, EVEN_HALF, HALF_BLOCK)
                dx1 = ((du1 * qc1 + du2 * qs2) * rstd[:, None]).to(dx_dtype)
                dx2 = ((du2 * qc2 - du1 * qs1) * rstd[:, None]).to(dx_dtype)
            else:
                dx1 = (du1 * rstd[:, None]).to(dx_dtype)
                dx2 = (du2 * rstd[:, None]).to(dx_dtype)
        else:
            if APPLY_ROPE:
                if COS_BROADCAST:
                    b = tok // seq_len
                    t = tok % seq_len
                    cos_base = ((b % cos_batch) * seq_len + t) * head_dim
                else:
                    cos_base = tok * head_dim
                qc1, qc2, qs1, qs2 = _load_rope_1d(cos_ptr, sin_ptr, cos_base, cols, half_dim, EVEN_HALF, HALF_BLOCK)
                dy1 = (g1 * qc1 + g2 * qs2) * q_scale
                dy2 = (g2 * qc2 - g1 * qs1) * q_scale
            else:
                dy1 = g1 * q_scale
                dy2 = g2 * q_scale
            coeff = rstd * rstd * rstd * (tl.sum(dy1 * x1 + dy2 * x2, axis=1) * inv_head_dim)
            dx1 = (dy1 * rstd[:, None] - x1 * coeff[:, None]).to(dx_dtype)
            dx2 = (dy2 * rstd[:, None] - x2 * coeff[:, None]).to(dx_dtype)
        if EVEN_Q and EVEN_HALF:
            dx_full = tl.reshape(tl.permute(tl.join(dx1, dx2), (0, 2, 1)), (H_TILE, 2 * HALF_BLOCK))
            tl.store(dq_ptr + base + full_cols[None, :], dx_full, eviction_policy="evict_first")
        elif EVEN_HALF:
            in_h = h_offs < n_q_heads
            dx_full = tl.reshape(tl.permute(tl.join(dx1, dx2), (0, 2, 1)), (H_TILE, 2 * HALF_BLOCK))
            tl.store(dq_ptr + base + full_cols[None, :], dx_full, mask=in_h[:, None], eviction_policy="evict_first")
        else:
            in_h = h_offs < n_q_heads
            mask = in_h[:, None] & (cols[None, :] < half_dim)
            tl.store(dq_ptr + base + cols[None, :], dx1, mask=mask, eviction_policy="evict_first")
            tl.store(dq_ptr + base + half_dim + cols[None, :], dx2, mask=mask, eviction_policy="evict_first")
        return
    if not WRITE_K:
        return
    k_pid = pid - q_total_ctas
    if K_TOKS_PER_CTA > 1:
        k_row_offs = k_pid * H_TILE + tl.arange(0, H_TILE)
        k_in_h = k_row_offs < n_k_rows
        k_base = k_row_offs[:, None] * head_dim
        k_rstd_offs = n_q_rows + k_row_offs
    else:
        k_tok_s = k_pid // k_ctas
        k_h_blk = k_pid % k_ctas
        k_h_offs = k_h_blk * H_TILE + tl.arange(0, H_TILE)
        k_in_h = k_h_offs < n_k_heads
        k_base = (k_tok_s * n_k_heads + k_h_offs[:, None]) * head_dim
        k_rstd_offs = n_q_rows + k_tok_s * n_k_heads + k_h_offs
    k_mask = k_in_h[:, None] if EVEN_HALF else (k_in_h[:, None] & (cols[None, :] < half_dim))
    if EVEN_HALF:
        k_full_cols = tl.arange(0, 2 * HALF_BLOCK)
        kg_full = tl.load(
            grad_k_ptr + k_base + k_full_cols[None, :], mask=k_in_h[:, None], other=0.0, eviction_policy="evict_first"
        )
        kg1_raw, kg2_raw = tl.split(tl.permute(tl.reshape(kg_full, (H_TILE, 2, HALF_BLOCK)), (0, 2, 1)))
        kg1, kg2 = kg1_raw.to(tl.float32), kg2_raw.to(tl.float32)
        kx_full = tl.load(
            k_ptr + k_base + k_full_cols[None, :], mask=k_in_h[:, None], other=0.0, eviction_policy="evict_first"
        )
        kx1_raw, kx2_raw = tl.split(tl.permute(tl.reshape(kx_full, (H_TILE, 2, HALF_BLOCK)), (0, 2, 1)))
        kx1, kx2 = kx1_raw.to(tl.float32), kx2_raw.to(tl.float32)
    else:
        kg1 = tl.load(grad_k_ptr + k_base + cols[None, :], mask=k_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        kg2 = tl.load(
            grad_k_ptr + k_base + half_dim + cols[None, :], mask=k_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        kx1 = tl.load(k_ptr + k_base + cols[None, :], mask=k_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        kx2 = tl.load(
            k_ptr + k_base + half_dim + cols[None, :], mask=k_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
    k_rstd = tl.load(rstd_ptr + k_rstd_offs, mask=k_in_h, other=0.0, eviction_policy="evict_first")
    if USE_OUT:
        k_mean_gu = tl.sum(kg1 * kx1 + kg2 * kx2, axis=1) * inv_head_dim
        k_du1 = kg1 - kx1 * k_mean_gu[:, None]
        k_du2 = kg2 - kx2 * k_mean_gu[:, None]
        if APPLY_ROPE:
            if K_TOKS_PER_CTA > 1:
                k_tok = k_row_offs // n_k_heads
                if COS_BROADCAST:
                    kb = k_tok // seq_len
                    kt = k_tok % seq_len
                    k_cos_base = ((kb % cos_batch) * seq_len + kt) * head_dim
                else:
                    k_cos_base = k_tok * head_dim
                kc1, kc2, ks1, ks2 = _load_rope_2d(cos_ptr, sin_ptr, k_cos_base, cols, half_dim, k_mask)
            else:
                if COS_BROADCAST:
                    kb = k_tok_s // seq_len
                    kt = k_tok_s % seq_len
                    k_cos_base = ((kb % cos_batch) * seq_len + kt) * head_dim
                else:
                    k_cos_base = k_tok_s * head_dim
                kc1, kc2, ks1, ks2 = _load_rope_1d(cos_ptr, sin_ptr, k_cos_base, cols, half_dim, EVEN_HALF, HALF_BLOCK)
            k_dx1 = ((k_du1 * kc1 + k_du2 * ks2) * k_rstd[:, None]).to(dx_dtype)
            k_dx2 = ((k_du2 * kc2 - k_du1 * ks1) * k_rstd[:, None]).to(dx_dtype)
        else:
            k_dx1 = (k_du1 * k_rstd[:, None]).to(dx_dtype)
            k_dx2 = (k_du2 * k_rstd[:, None]).to(dx_dtype)
    else:
        if APPLY_ROPE:
            if K_TOKS_PER_CTA > 1:
                k_tok = k_row_offs // n_k_heads
                if COS_BROADCAST:
                    kb = k_tok // seq_len
                    kt = k_tok % seq_len
                    k_cos_base = ((kb % cos_batch) * seq_len + kt) * head_dim
                else:
                    k_cos_base = k_tok * head_dim
                kc1, kc2, ks1, ks2 = _load_rope_2d(cos_ptr, sin_ptr, k_cos_base, cols, half_dim, k_mask)
            else:
                if COS_BROADCAST:
                    kb = k_tok_s // seq_len
                    kt = k_tok_s % seq_len
                    k_cos_base = ((kb % cos_batch) * seq_len + kt) * head_dim
                else:
                    k_cos_base = k_tok_s * head_dim
                kc1, kc2, ks1, ks2 = _load_rope_1d(cos_ptr, sin_ptr, k_cos_base, cols, half_dim, EVEN_HALF, HALF_BLOCK)
            k_dy1 = kg1 * kc1 + kg2 * ks2
            k_dy2 = kg2 * kc2 - kg1 * ks1
        else:
            k_dy1 = kg1
            k_dy2 = kg2
        k_coeff = k_rstd * k_rstd * k_rstd * (tl.sum(k_dy1 * kx1 + k_dy2 * kx2, axis=1) * inv_head_dim)
        k_dx1 = (k_dy1 * k_rstd[:, None] - kx1 * k_coeff[:, None]).to(dx_dtype)
        k_dx2 = (k_dy2 * k_rstd[:, None] - kx2 * k_coeff[:, None]).to(dx_dtype)
    if EVEN_HALF:
        k_dx_full = tl.reshape(tl.permute(tl.join(k_dx1, k_dx2), (0, 2, 1)), (H_TILE, 2 * HALF_BLOCK))
        tl.store(
            dk_ptr + k_base + k_full_cols[None, :], k_dx_full, mask=k_in_h[:, None], eviction_policy="evict_first"
        )
    else:
        tl.store(dk_ptr + k_base + cols[None, :], k_dx1, mask=k_mask, eviction_policy="evict_first")
        tl.store(dk_ptr + k_base + half_dim + cols[None, :], k_dx2, mask=k_mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_src"])
def _input_scaled_norm_unpermute_fwd_kernel(
    y_raw_ptr,
    weight_ptr,
    weight_sw_ptr,
    inv_map_ptr,
    out_ptr,
    rstd_ptr,
    n_src,
    hidden,
    inv_hidden,
    eps,
    TOP_K: tl.constexpr,
    EVEN_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per output token row: loads scale once into registers, fuses input-scaled RMSNorm + routing weight
    # multiply + fp32 accumulation across TOP_K slots without materializing [n_src, hidden] expert_out in HBM.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    out_dtype = out_ptr.dtype.element_ty
    y_dtype = y_raw_ptr.dtype.element_ty
    if EVEN_H:
        scale = _load_centered_scale(weight_ptr, cols, None, True)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
            if src_row < n_src:
                y = tl.load(y_raw_ptr + src_row * hidden + cols, eviction_policy="evict_first").to(tl.float32)
                z = (y * scale).to(y_dtype).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(z * z, axis=0) * inv_hidden + eps)
                tl.store(rstd_ptr + src_row, rstd, eviction_policy="evict_first")
                normed = (z * rstd).to(y_dtype).to(tl.float32)
                w = tl.load(weight_sw_ptr + src_row).to(tl.float32)
                acc += normed * w
        tl.store(out_ptr + row * hidden + cols, acc.to(out_dtype), eviction_policy="evict_first")
    else:
        mask = cols < hidden
        scale = _load_centered_scale(weight_ptr, cols, mask, False)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
            if src_row < n_src:
                y = tl.load(
                    y_raw_ptr + src_row * hidden + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                z = (y * scale).to(y_dtype).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(z * z, axis=0) * inv_hidden + eps)
                tl.store(rstd_ptr + src_row, rstd, eviction_policy="evict_first")
                normed = (z * rstd).to(y_dtype).to(tl.float32)
                w = tl.load(weight_sw_ptr + src_row).to(tl.float32)
                acc += normed * w
        tl.store(out_ptr + row * hidden + cols, acc.to(out_dtype), mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_src", "grad_out_stride", "rows_per_block"])
def _input_scaled_norm_unpermute_bwd_kernel(
    grad_out_ptr,
    y_raw_ptr,
    weight_ptr,
    rstd_ptr,
    weight_sw_ptr,
    token_idx_ptr,
    dy_raw_ptr,
    grad_weight_ptr,
    dnw_part_ptr,
    n_src,
    hidden,
    inv_hidden,
    grad_out_stride,
    rows_per_block,
    WRITE_Y: tl.constexpr,
    WRITE_SW: tl.constexpr,
    WRITE_NW: tl.constexpr,
    EVEN_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    y_dtype = y_raw_ptr.dtype.element_ty
    if WRITE_NW:
        mask = cols < hidden
        scale = _load_centered_scale(weight_ptr, cols, None if EVEN_H else mask, EVEN_H)
        dnw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        row_start = pid * rows_per_block
        row_end = tl.minimum(row_start + rows_per_block, n_src)
        for row in range(row_start, row_end):
            token = tl.load(token_idx_ptr + row).to(tl.int64)
            w = tl.load(weight_sw_ptr + row).to(tl.float32)
            rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
            if EVEN_H:
                grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, eviction_policy="evict_last").to(
                    tl.float32
                )
                y = tl.load(y_raw_ptr + row * hidden + cols, eviction_policy="evict_first").to(tl.float32)
            else:
                grad = tl.load(
                    grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0, eviction_policy="evict_last"
                ).to(tl.float32)
                y = tl.load(y_raw_ptr + row * hidden + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            z = (y * scale).to(y_dtype).to(tl.float32)
            if WRITE_SW:
                normed = (z * rstd).to(y_dtype).to(tl.float32)
                tl.store(grad_weight_ptr + row, tl.sum(grad * normed, axis=0))
            d_normed = (grad * w).to(y_dtype).to(tl.float32)
            coeff = rstd * rstd * rstd * (tl.sum(d_normed * z, axis=0) * inv_hidden)
            dz = d_normed * rstd - z * coeff
            dnw_acc += dz * y
            if WRITE_Y:
                if EVEN_H:
                    tl.store(
                        dy_raw_ptr + row * hidden + cols,
                        (dz * scale).to(dy_raw_ptr.dtype.element_ty),
                        eviction_policy="evict_first",
                    )
                else:
                    tl.store(
                        dy_raw_ptr + row * hidden + cols,
                        (dz * scale).to(dy_raw_ptr.dtype.element_ty),
                        mask=mask,
                        eviction_policy="evict_first",
                    )
        if EVEN_H:
            tl.store(dnw_part_ptr + pid * hidden + cols, dnw_acc, eviction_policy="evict_first")
        else:
            tl.store(dnw_part_ptr + pid * hidden + cols, dnw_acc, mask=mask, eviction_policy="evict_first")
        return

    row_start = pid * rows_per_block
    if row_start >= n_src:
        return
    row_end = tl.minimum(row_start + rows_per_block, n_src)
    if EVEN_H:
        scale = _load_centered_scale(weight_ptr, cols, None, True)
        for row in range(row_start, row_end):
            token = tl.load(token_idx_ptr + row).to(tl.int64)
            w = tl.load(weight_sw_ptr + row).to(tl.float32)
            rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
            grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, eviction_policy="evict_last").to(tl.float32)
            y = tl.load(y_raw_ptr + row * hidden + cols, eviction_policy="evict_first").to(tl.float32)
            z = (y * scale).to(y_dtype).to(tl.float32)
            if WRITE_SW:
                normed = (z * rstd).to(y_dtype).to(tl.float32)
                tl.store(grad_weight_ptr + row, tl.sum(grad * normed, axis=0))
            if WRITE_Y:
                d_normed = (grad * w).to(y_dtype).to(tl.float32)
                coeff = rstd * rstd * rstd * (tl.sum(d_normed * z, axis=0) * inv_hidden)
                dz = d_normed * rstd - z * coeff
                tl.store(
                    dy_raw_ptr + row * hidden + cols,
                    (dz * scale).to(dy_raw_ptr.dtype.element_ty),
                    eviction_policy="evict_first",
                )
    else:
        mask = cols < hidden
        scale = _load_centered_scale(weight_ptr, cols, mask, False)
        for row in range(row_start, row_end):
            token = tl.load(token_idx_ptr + row).to(tl.int64)
            w = tl.load(weight_sw_ptr + row).to(tl.float32)
            rstd = tl.load(rstd_ptr + row, eviction_policy="evict_first")
            grad = tl.load(
                grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)
            y = tl.load(y_raw_ptr + row * hidden + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            z = (y * scale).to(y_dtype).to(tl.float32)
            if WRITE_SW:
                normed = (z * rstd).to(y_dtype).to(tl.float32)
                tl.store(grad_weight_ptr + row, tl.sum(grad * normed, axis=0))
            if WRITE_Y:
                d_normed = (grad * w).to(y_dtype).to(tl.float32)
                coeff = rstd * rstd * rstd * (tl.sum(d_normed * z, axis=0) * inv_hidden)
                dz = d_normed * rstd - z * coeff
                tl.store(
                    dy_raw_ptr + row * hidden + cols,
                    (dz * scale).to(dy_raw_ptr.dtype.element_ty),
                    mask=mask,
                    eviction_policy="evict_first",
                )


@triton.jit(do_not_specialize=["n_rows"])
def _split3_sum_scale_kernel(
    out3_ptr,
    out_ptr,
    n_rows,
    n_experts,
    scale,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS_PER_CTA
    cols = tl.arange(0, BLOCK)
    col_mask = cols < n_experts
    for r in tl.static_range(ROWS_PER_CTA):
        row = row0 + r
        if row < n_rows:
            base3 = row * (3 * n_experts)
            v0 = tl.load(out3_ptr + base3 + cols, mask=col_mask, other=0.0, eviction_policy="evict_first")
            v1 = tl.load(out3_ptr + base3 + n_experts + cols, mask=col_mask, other=0.0, eviction_policy="evict_first")
            v2 = tl.load(
                out3_ptr + base3 + 2 * n_experts + cols, mask=col_mask, other=0.0, eviction_policy="evict_first"
            )
            tl.store(
                out_ptr + row * n_experts + cols, (v0 + v1 + v2) * scale, mask=col_mask, eviction_policy="evict_first"
            )


@triton.jit(do_not_specialize=["n_rows", "grad_stride"])
def _replay_sigmoid_router_bwd_kernel(
    grad_tw_ptr,
    topk_idx_ptr,
    raw_scores_ptr,
    w_cat3_ptr,
    dx_ptr,
    n_rows,
    n_experts,
    hidden,
    grad_stride,
    output_multiplier,
    routed_scaling_factor,
    norm_eps,
    TOP_K: tl.constexpr,
    EVEN_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # Fuses sigmoid-router top-k backward + sparse top_k gather-sum over L2-resident w0+w1 ([2*E, H] bf16; w2 is
    # <=2^-16*|w0|, matching _split3_bwd_dx and cutting L2 traffic 33%). Atomic-free and deterministic.
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    h_cols = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    row_k = row * TOP_K
    g_base = row * grad_stride
    denom = norm_eps
    dot = 0.0
    for k in tl.static_range(TOP_K):
        s_k = tl.load(raw_scores_ptr + row_k + k).to(tl.float32)
        g_k = tl.load(grad_tw_ptr + g_base + k).to(tl.float32) * routed_scaling_factor
        denom += s_k
        dot += g_k * s_k
    inv_denom = 1.0 / denom
    mean_term = dot * inv_denom
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if EVEN_H:
        for k in tl.static_range(TOP_K):
            s_k = tl.load(raw_scores_ptr + row_k + k).to(tl.float32)
            g_k = tl.load(grad_tw_ptr + g_base + k).to(tl.float32) * routed_scaling_factor
            d_s = (g_k - mean_term) * inv_denom
            d_logit = d_s * s_k * (1.0 - s_k) * output_multiplier
            expert = tl.load(topk_idx_ptr + row_k + k).to(tl.int64)
            w0 = tl.load(w_cat3_ptr + expert * hidden + h_cols, eviction_policy="evict_last").to(tl.float32)
            w1 = tl.load(w_cat3_ptr + (n_experts + expert) * hidden + h_cols, eviction_policy="evict_last").to(
                tl.float32
            )
            acc += d_logit * (w0 + w1)
        tl.store(dx_ptr + row * hidden + h_cols, acc.to(dx_ptr.dtype.element_ty), eviction_policy="evict_first")
    else:
        h_mask = h_cols < hidden
        for k in tl.static_range(TOP_K):
            s_k = tl.load(raw_scores_ptr + row_k + k).to(tl.float32)
            g_k = tl.load(grad_tw_ptr + g_base + k).to(tl.float32) * routed_scaling_factor
            d_s = (g_k - mean_term) * inv_denom
            d_logit = d_s * s_k * (1.0 - s_k) * output_multiplier
            expert = tl.load(topk_idx_ptr + row_k + k).to(tl.int64)
            w0 = tl.load(
                w_cat3_ptr + expert * hidden + h_cols, mask=h_mask, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)
            w1 = tl.load(
                w_cat3_ptr + (n_experts + expert) * hidden + h_cols,
                mask=h_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            acc += d_logit * (w0 + w1)
        tl.store(
            dx_ptr + row * hidden + h_cols, acc.to(dx_ptr.dtype.element_ty), mask=h_mask, eviction_policy="evict_first"
        )


def _reduce_norm_gate_partials(
    dw_part: torch.Tensor | None,
    dg_parts: torch.Tensor | None,
    gate_1d: torch.Tensor | None,
    *,
    w_dtype: torch.dtype | None = None,
    w_shape: torch.Size | None = None,
    gate_shape: torch.Size | None = None,
    temperature: float = 1.0,
    gate_eps: float = 1e-6,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    has_w = dw_part is not None
    has_gate = dg_parts is not None and gate_1d is not None
    if not (has_w or has_gate):
        return None, None
    ref = dw_part if has_w else dg_parts
    assert ref is not None
    n_blocks = dw_part.shape[0] if has_w else dg_parts.shape[1]
    width = dw_part.shape[1] if has_w else dg_parts.shape[2]
    out_dw = (
        (
            torch.empty(width, device=ref.device, dtype=w_dtype)
            if n_blocks > 0
            else torch.zeros(width, device=ref.device, dtype=w_dtype)
        )
        if has_w
        else ref
    )
    out_dg = (
        (
            torch.empty(width, device=ref.device, dtype=gate_1d.dtype)
            if n_blocks > 0
            else torch.zeros(width, device=ref.device, dtype=gate_1d.dtype)
        )
        if has_gate
        else ref
    )
    dw_arg = dw_part if has_w else ref
    da_arg = dg_parts[0] if has_gate else ref
    db_arg = dg_parts[1] if has_gate else ref
    g_arg = gate_1d if has_gate else ref
    if n_blocks > 0 and width > 0:
        block_w = 256
        block_r = 64 if n_blocks <= 64 else 128
        even_w = width % block_w == 0
        grid_x = triton.cdiv(width, block_w)
        dev_idx = (ref.device.index or 0) if ref.is_cuda else -1
        align_or = (
            (
                dw_arg.data_ptr()
                | da_arg.data_ptr()
                | db_arg.data_ptr()
                | g_arg.data_ptr()
                | out_dw.data_ptr()
                | out_dg.data_ptr()
            )
            & 15
        ) | ((n_blocks | width) >> 31)
        key = (
            _reduce_norm_gate_partials_kernel,
            dev_idx,
            dw_arg.dtype,
            da_arg.dtype,
            g_arg.dtype,
            out_dw.dtype,
            out_dg.dtype,
            width,
            has_w,
            has_gate,
            block_r,
            block_w,
            even_w,
        )
        args = (dw_arg, da_arg, db_arg, g_arg, out_dw, out_dg, n_blocks, width, temperature, gate_eps)
        if not try_direct_launch(_reduce_norm_gate_partials_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _reduce_norm_gate_partials_kernel,
                (grid_x,),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "HAS_W": has_w,
                    "HAS_GATE": has_gate,
                    "BLOCK_R": block_r,
                    "BLOCK_W": block_w,
                    "EVEN_W": even_w,
                    "num_warps": 4,
                },
            )
    return (
        out_dw.reshape(w_shape) if (has_w and w_shape is not None) else (out_dw if has_w else None),
        out_dg.reshape(gate_shape) if (has_gate and gate_shape is not None) else (out_dg if has_gate else None),
    )


def _centered_rms_norm_scale_with_rstd_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    *,
    centered: bool = True,
    add_in_weight_dtype: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden = weight.numel()
    require_shape(x, (x.numel() // hidden, hidden), "x")
    x_2d = x.contiguous()
    w_1d = weight.contiguous()
    rstd_1d = rstd.detach().contiguous()
    if rstd_1d.dtype != torch.float32:
        rstd_1d = rstd_1d.float()
    n_rows = x_2d.shape[0]
    out = torch.empty_like(x_2d)
    if n_rows > 0:
        block = 1024 if (hidden % 1024 == 0) else 512
        num_warps = 4 if block == 1024 else 2
        even_h = hidden % block == 0
        rows_per_cta = _NORM_ROWS_PER_CTA
        grid_r = triton.cdiv(n_rows, rows_per_cta)
        grid_c = triton.cdiv(hidden, block)
        dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
        align_or = ((x_2d.data_ptr() | w_1d.data_ptr() | rstd_1d.data_ptr() | out.data_ptr()) & 15) | (
            (n_rows | hidden | rows_per_cta) >> 31
        )
        key = (
            _centered_rms_norm_scale_with_rstd_fwd_kernel,
            dev_idx,
            x_2d.dtype,
            w_1d.dtype,
            hidden,
            even_h,
            block,
            num_warps,
            centered,
            add_in_weight_dtype,
        )
        args = (x_2d, w_1d, rstd_1d, out, n_rows, hidden, rows_per_cta)
        if not try_direct_launch(
            _centered_rms_norm_scale_with_rstd_fwd_kernel, grid_r, grid_c, 1, key, dev_idx, align_or, args
        ):
            launch_triton_kernel(
                _centered_rms_norm_scale_with_rstd_fwd_kernel,
                (grid_r, grid_c),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "EVEN_H": even_h,
                    "BLOCK": block,
                    "CENTERED": centered,
                    "ADD_IN_WEIGHT_DTYPE": add_in_weight_dtype,
                    "num_warps": num_warps,
                },
            )
    return x_2d, w_1d, rstd_1d, out


def centered_rms_norm_scale_with_rstd(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    *,
    add_in_weight_dtype: bool = True,
) -> torch.Tensor:
    """Reduction-free centered RMSNorm scaling from saved ``(x_2d, weight, rstd)`` without ``tl.sum`` or ``rsqrt``."""
    return _centered_rms_norm_scale_with_rstd_impl(
        x_2d, weight, rstd, centered=True, add_in_weight_dtype=add_in_weight_dtype
    )[3]


def centered_rms_norm_lora_da_bwd(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dh_2d: torch.Tensor,
    *,
    a_param_dtype: torch.dtype,
    add_in_weight_dtype: bool = True,
) -> torch.Tensor:
    """Compute fused LoRA ``dA = dh_2d.T @ centered_rms_norm(x_2d, weight, rstd)`` without materializing ``norm_out``."""
    cols = weight.numel()
    n_rows = x_2d.shape[0]
    rank = dh_2d.shape[1]
    if n_rows == 0 or rank == 0 or cols == 0:
        return torch.zeros((rank, cols), device=x_2d.device, dtype=a_param_dtype)
    if x_2d.dtype not in (torch.bfloat16, torch.float16) or dh_2d.dtype != x_2d.dtype:
        norm_2d = centered_rms_norm_scale_with_rstd(x_2d, weight, rstd, add_in_weight_dtype=add_in_weight_dtype)
        norm_use = norm_2d if norm_2d.dtype == dh_2d.dtype else norm_2d.to(dh_2d.dtype)
        da = torch.mm(dh_2d.t(), norm_use)
        del norm_2d, norm_use
        return da if da.dtype == a_param_dtype else da.to(a_param_dtype)
    x_c = x_2d.contiguous()
    w_c = weight.contiguous()
    rstd_c = rstd.detach().contiguous()
    if rstd_c.dtype != torch.float32:
        rstd_c = rstd_c.float()
    dh_c = dh_2d.contiguous()
    block_m = 32 if n_rows < 2048 else 64
    block_k = 64
    even_k = cols % block_k == 0
    if rank <= 128:
        block_r = max(16, triton.next_power_of_2(rank))
        r_blocks = 1
        num_warps = 8 if block_r == 128 else 4
    else:
        block_r = 64
        r_blocks = triton.cdiv(rank, block_r)
        num_warps = 4
    even_r = rank % block_r == 0
    k_blocks = triton.cdiv(cols, block_k)
    split_t = max(1, min(8, triton.cdiv(n_rows, block_m), triton.cdiv(384, max(1, r_blocks * k_blocks))))
    rows_per_split = triton.cdiv(n_rows, split_t)
    da_out = (
        torch.empty((split_t, rank, cols), device=x_c.device, dtype=torch.float32)
        if split_t > 1
        else torch.empty((rank, cols), device=x_c.device, dtype=a_param_dtype)
    )
    dev_idx = (x_c.device.index or 0) if x_c.is_cuda else -1
    align_or = ((x_c.data_ptr() | w_c.data_ptr() | rstd_c.data_ptr() | dh_c.data_ptr() | da_out.data_ptr()) & 15) | (
        (n_rows | cols | rank | rows_per_split) >> 31
    )
    key = (
        _centered_rms_norm_lora_da_bwd_kernel,
        dev_idx,
        x_c.dtype,
        w_c.dtype,
        da_out.dtype,
        cols,
        rank,
        split_t,
        even_k,
        even_r,
        add_in_weight_dtype,
        block_m,
        block_k,
        block_r,
        num_warps,
    )
    args = (x_c, w_c, rstd_c, dh_c, da_out, n_rows, cols, rank, rows_per_split)
    if not try_direct_launch(
        _centered_rms_norm_lora_da_bwd_kernel, r_blocks, k_blocks, split_t, key, dev_idx, align_or, args
    ):
        launch_triton_kernel(
            _centered_rms_norm_lora_da_bwd_kernel,
            (r_blocks, k_blocks, split_t),
            key,
            dev_idx,
            align_or,
            args,
            {
                "SPLIT_T": split_t,
                "EVEN_K": even_k,
                "EVEN_R": even_r,
                "ADD_IN_WEIGHT_DTYPE": add_in_weight_dtype,
                "BLOCK_M": block_m,
                "BLOCK_K": block_k,
                "BLOCK_R": block_r,
                "num_warps": num_warps,
            },
        )
    if split_t > 1:
        da_sum = da_out.sum(dim=0)
        return da_sum if da_sum.dtype == a_param_dtype else da_sum.to(a_param_dtype)
    return da_out


def _centered_rms_norm_fwd_impl(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, write_rstd: bool, centered: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    hidden = weight.numel()
    require_shape(x, (x.numel() // hidden, hidden), "x")
    x_2d = x.contiguous()
    w_1d = weight.contiguous()
    n_rows = x_2d.shape[0]
    out = torch.empty_like(x_2d)
    rstd = torch.empty(n_rows, device=x_2d.device, dtype=torch.float32) if write_rstd else None
    if n_rows > 0:
        rstd_arg = rstd if rstd is not None else x_2d
        dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
        if _is_split3_hidden(hidden):
            rows_per_cta = _NORM_ROWS_PER_CTA
            grid_x = triton.cdiv(n_rows, rows_per_cta)
            align_or = ((x_2d.data_ptr() | w_1d.data_ptr() | out.data_ptr() | rstd_arg.data_ptr()) & 15) | (
                (n_rows | hidden | rows_per_cta) >> 31
            )
            key = (
                _centered_rms_norm_split3_fwd_kernel,
                dev_idx,
                x_2d.dtype,
                w_1d.dtype,
                rstd_arg.dtype,
                hidden,
                write_rstd,
                _SPLIT3_BLOCK_0,
                _SPLIT3_BLOCK_1,
                _SPLIT3_BLOCK_2,
                _SPLIT3_NUM_WARPS,
                centered,
            )
            args = (x_2d, w_1d, out, rstd_arg, n_rows, hidden, 1.0 / hidden, eps, rows_per_cta)
            if not try_direct_launch(_centered_rms_norm_split3_fwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _centered_rms_norm_split3_fwd_kernel,
                    (grid_x,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "WRITE_RSTD": write_rstd,
                        "BLOCK_0": _SPLIT3_BLOCK_0,
                        "BLOCK_1": _SPLIT3_BLOCK_1,
                        "BLOCK_2": _SPLIT3_BLOCK_2,
                        "CENTERED": centered,
                        "num_warps": _SPLIT3_NUM_WARPS,
                    },
                )
        else:
            block, single_pass, num_warps = _norm_launch(hidden)
            even_h = single_pass and hidden == block
            rows_per_cta = _NORM_ROWS_PER_CTA if single_pass else 1
            grid_x = triton.cdiv(n_rows, rows_per_cta)
            align_or = ((x_2d.data_ptr() | w_1d.data_ptr() | out.data_ptr() | rstd_arg.data_ptr()) & 15) | (
                (n_rows | hidden | rows_per_cta) >> 31
            )
            key = (
                _centered_rms_norm_fwd_kernel,
                dev_idx,
                x_2d.dtype,
                w_1d.dtype,
                rstd_arg.dtype,
                hidden,
                write_rstd,
                even_h,
                single_pass,
                block,
                num_warps,
                centered,
            )
            args = (x_2d, w_1d, out, rstd_arg, n_rows, hidden, 1.0 / hidden, eps, rows_per_cta)
            if not try_direct_launch(_centered_rms_norm_fwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _centered_rms_norm_fwd_kernel,
                    (grid_x,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "WRITE_RSTD": write_rstd,
                        "EVEN_H": even_h,
                        "SINGLE_PASS": single_pass,
                        "BLOCK": block,
                        "CENTERED": centered,
                        "num_warps": num_warps,
                    },
                )
    return x_2d, w_1d, out, rstd


def _rms_norm_bwd_impl(
    x_2d: torch.Tensor,
    w_1d: torch.Tensor,
    rstd: torch.Tensor,
    grad_out: torch.Tensor,
    weight_shape: torch.Size,
    *,
    need_x: bool,
    need_w: bool,
    centered: bool = True,
    grad_res: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    hidden = w_1d.numel()
    n_rows = x_2d.shape[0]
    if not (need_x or need_w):
        return None, None
    grad_2d = grad_out.reshape(n_rows, hidden).contiguous()
    has_d_res = grad_res is not None and need_x
    dres_2d = grad_res.reshape(n_rows, hidden).contiguous() if has_d_res else grad_2d
    use_split3 = _is_split3_hidden(hidden)
    block, single_pass, num_warps = _norm_launch(hidden)
    even_h = single_pass and hidden == block
    use_triton_w = need_w and (single_pass or use_split3)
    dx = torch.empty_like(x_2d) if need_x else x_2d
    dweight: torch.Tensor | None = None
    if n_rows > 0:
        if need_x or use_triton_w:
            dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
            if use_triton_w:
                n_blocks = max(1, min(triton.cdiv(n_rows, 16), _MAX_WEIGHT_GRAD_BLOCKS, n_rows))
                rows_per_block = triton.cdiv(n_rows, n_blocks)
                n_blocks = triton.cdiv(n_rows, rows_per_block)
                dw_part = torch.empty((n_blocks, hidden), device=x_2d.device, dtype=torch.float32)
                grid_x = n_blocks
            else:
                rows_per_block = _NORM_ROWS_PER_CTA if (single_pass or use_split3) else 1
                dw_part = x_2d
                grid_x = triton.cdiv(n_rows, rows_per_block)
            align_or = (
                (
                    grad_2d.data_ptr()
                    | dres_2d.data_ptr()
                    | x_2d.data_ptr()
                    | w_1d.data_ptr()
                    | rstd.data_ptr()
                    | dx.data_ptr()
                    | dw_part.data_ptr()
                )
                & 15
            ) | ((n_rows | hidden | rows_per_block) >> 31)
            args = (grad_2d, dres_2d, x_2d, w_1d, rstd, dx, dw_part, n_rows, hidden, 1.0 / hidden, rows_per_block)
            if use_split3:
                key = (
                    _centered_rms_norm_split3_bwd_kernel,
                    dev_idx,
                    grad_2d.dtype,
                    dres_2d.dtype,
                    x_2d.dtype,
                    w_1d.dtype,
                    dw_part.dtype,
                    hidden,
                    need_x,
                    use_triton_w,
                    _SPLIT3_BLOCK_0,
                    _SPLIT3_BLOCK_1,
                    _SPLIT3_BLOCK_2,
                    _SPLIT3_NUM_WARPS,
                    centered,
                    has_d_res,
                )
                if not try_direct_launch(
                    _centered_rms_norm_split3_bwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args
                ):
                    launch_triton_kernel(
                        _centered_rms_norm_split3_bwd_kernel,
                        (grid_x,),
                        key,
                        dev_idx,
                        align_or,
                        args,
                        {
                            "WRITE_X": need_x,
                            "WRITE_W": use_triton_w,
                            "BLOCK_0": _SPLIT3_BLOCK_0,
                            "BLOCK_1": _SPLIT3_BLOCK_1,
                            "BLOCK_2": _SPLIT3_BLOCK_2,
                            "CENTERED": centered,
                            "HAS_D_RES": has_d_res,
                            "num_warps": _SPLIT3_NUM_WARPS,
                        },
                    )
            else:
                key = (
                    _centered_rms_norm_bwd_kernel,
                    dev_idx,
                    grad_2d.dtype,
                    dres_2d.dtype,
                    x_2d.dtype,
                    w_1d.dtype,
                    dw_part.dtype,
                    hidden,
                    need_x,
                    use_triton_w,
                    even_h,
                    single_pass,
                    block,
                    num_warps,
                    centered,
                    has_d_res,
                )
                if not try_direct_launch(_centered_rms_norm_bwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
                    launch_triton_kernel(
                        _centered_rms_norm_bwd_kernel,
                        (grid_x,),
                        key,
                        dev_idx,
                        align_or,
                        args,
                        {
                            "WRITE_X": need_x,
                            "WRITE_W": use_triton_w,
                            "EVEN_H": even_h,
                            "SINGLE_PASS": single_pass,
                            "BLOCK": block,
                            "CENTERED": centered,
                            "HAS_D_RES": has_d_res,
                            "num_warps": num_warps,
                        },
                    )
            if use_triton_w:
                dweight = reduce_dw_part(dw_part, w_1d.dtype).reshape(weight_shape)
        if need_w and not use_triton_w:
            dw_acc = torch.zeros(hidden, device=x_2d.device, dtype=torch.float32)
            for start in range(0, n_rows, _WEIGHT_GRAD_ROWS):
                stop = start + _WEIGHT_GRAD_ROWS
                normalized = x_2d[start:stop].float() * rstd[start:stop].unsqueeze(-1)
                dw_acc += (grad_2d[start:stop].float() * normalized).sum(dim=0)
            dweight = dw_acc.reshape(weight_shape).to(w_1d.dtype)
    elif need_w:
        dweight = torch.zeros(weight_shape, device=x_2d.device, dtype=w_1d.dtype)
    return (dx if need_x else None), dweight


class _CenteredRMSNormWithRes(torch.autograd.Function):
    """Centered RMSNorm returning ``(norm_out, residual_view)`` so backward fuses ``dx + grad_res`` in one pass."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, rstd_slot: dict | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_2d, w_1d, out, rstd = _centered_rms_norm_fwd_impl(x, weight, eps, write_rstd=True, centered=True)
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd.detach()
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x_2d, w_1d, rstd)
        ctx.weight_shape = weight.shape
        res = x.view_as(x)
        if not ctx.needs_input_grad[0]:
            ctx.mark_non_differentiable(res)
        return out, res

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_norm: torch.Tensor | None, grad_res: torch.Tensor | None):
        x_2d, w_1d, rstd = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if grad_norm is None:
            dx = (
                (grad_res if grad_res.dtype == x_2d.dtype else grad_res.to(x_2d.dtype))
                if (grad_res is not None and need_x)
                else None
            )
            return dx, None, None, None
        dx, dweight = _rms_norm_bwd_impl(
            x_2d,
            w_1d,
            rstd,
            grad_norm,
            ctx.weight_shape,
            need_x=need_x,
            need_w=need_w,
            centered=True,
            grad_res=grad_res,
        )
        return dx, dweight, None, None


class _ReplayCenteredRMSNormWithRes(torch.autograd.Function):
    """Zero-launch Pass-2 replay for :class:`_CenteredRMSNormWithRes` reusing Pass-1 ``saved_out`` and ``saved_rstd``."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, saved_out: torch.Tensor, saved_rstd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = weight.numel()
        x_2d = x.contiguous().view(-1, hidden)
        w_1d = weight.contiguous().view(hidden)
        rstd = saved_rstd.detach().contiguous()
        if rstd.dtype != torch.float32:
            rstd = rstd.float()
        out_view = saved_out.detach()
        if x_2d.is_cuda:
            cur_stream = torch.cuda.current_stream(x_2d.device)
            out_view.record_stream(cur_stream)
            rstd.record_stream(cur_stream)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x_2d, w_1d, rstd)
        ctx.weight_shape = weight.shape
        res = x.view_as(x)
        if not ctx.needs_input_grad[0]:
            ctx.mark_non_differentiable(res)
        return out_view.view_as(out_view), res

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_norm: torch.Tensor | None, grad_res: torch.Tensor | None):
        dx, dweight, _, _ = _CenteredRMSNormWithRes.backward(ctx, grad_norm, grad_res)
        return dx, dweight, None, None


class _ReplayCenteredRMSNormFromRstdWithRes(torch.autograd.Function):
    """Reduction-free Pass-2 replay for :class:`_CenteredRMSNormWithRes` using only Pass-1 ``rstd`` (4 B/token)."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, saved_rstd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_2d, w_1d, rstd, out = _centered_rms_norm_scale_with_rstd_impl(x, weight, saved_rstd, centered=True)
        if x_2d.is_cuda:
            rstd.record_stream(torch.cuda.current_stream(x_2d.device))
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x_2d, w_1d, rstd)
        ctx.weight_shape = weight.shape
        res = x.view_as(x)
        if not ctx.needs_input_grad[0]:
            ctx.mark_non_differentiable(res)
        return out, res

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_norm: torch.Tensor | None, grad_res: torch.Tensor | None):
        dx, dweight, _, _ = _CenteredRMSNormWithRes.backward(ctx, grad_norm, grad_res)
        return dx, dweight, None


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, rstd_slot: dict | None = None) -> torch.Tensor:
        x_2d, w_1d, out, rstd = _centered_rms_norm_fwd_impl(x, weight, eps, write_rstd=True, centered=True)
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd.detach()
        ctx.save_for_backward(x_2d, w_1d, rstd)
        ctx.weight_shape = weight.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_1d, rstd = ctx.saved_tensors
        dx, dweight = _rms_norm_bwd_impl(
            x_2d,
            w_1d,
            rstd,
            grad_out,
            ctx.weight_shape,
            need_x=ctx.needs_input_grad[0],
            need_w=ctx.needs_input_grad[1],
            centered=True,
        )
        return dx, dweight, None, None


class _ReplayCenteredRMSNorm(torch.autograd.Function):
    """Zero-launch Pass-2 replay for :class:`_CenteredRMSNorm` reusing Pass-1 ``saved_out`` and ``saved_rstd`` (same
    3-tensor ``save_for_backward`` arity for both reentrant and non-reentrant GC)."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, saved_out: torch.Tensor, saved_rstd: torch.Tensor
    ) -> torch.Tensor:
        hidden = weight.numel()
        x_2d = x.contiguous().view(-1, hidden)
        w_1d = weight.contiguous().view(hidden)
        out_view = saved_out.detach()
        if x_2d.is_cuda:
            cur_stream = torch.cuda.current_stream(x_2d.device)
            out_view.record_stream(cur_stream)
            saved_rstd.record_stream(cur_stream)
        ctx.save_for_backward(x_2d, w_1d, saved_rstd)
        ctx.weight_shape = weight.shape
        return out_view.view_as(out_view)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_1d, rstd = ctx.saved_tensors
        dx, dweight = _rms_norm_bwd_impl(
            x_2d,
            w_1d,
            rstd,
            grad_out,
            ctx.weight_shape,
            need_x=ctx.needs_input_grad[0],
            need_w=ctx.needs_input_grad[1],
            centered=True,
        )
        return dx, dweight, None, None


class _ReplayWeightedRMSNorm(torch.autograd.Function):
    """Zero-launch Pass-2 replay for ``MuseSparkRMSNorm`` (weighted) feeding ``ReplayDispatchFunction``, whose Pass-2
    forward ignores input values while backward requires exact ``(dx, dw)`` from Pass-1 ``rstd``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, saved_rstd: torch.Tensor) -> torch.Tensor:
        hidden = weight.numel()
        n_rows = x.numel() // hidden
        x_2d = x.reshape(n_rows, hidden).contiguous()
        w_1d = weight.contiguous()
        ctx.save_for_backward(x_2d, w_1d, saved_rstd)
        ctx.weight_shape = weight.shape
        ctx.x_shape = x.shape
        if n_rows > 0:
            return x.new_empty(1).expand(x.shape)
        return x.new_empty(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_1d, rstd = ctx.saved_tensors
        dx, dweight = _rms_norm_bwd_impl(
            x_2d,
            w_1d,
            rstd,
            grad_out,
            ctx.weight_shape,
            need_x=ctx.needs_input_grad[0],
            need_w=ctx.needs_input_grad[1],
            centered=False,
        )
        return (dx.view(ctx.x_shape) if dx is not None else None), dweight, None


class _InputScaledRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        hidden = weight.numel()
        require_shape(x, (x.numel() // hidden, hidden), "x")
        x_2d = x.contiguous()
        w_1d = weight.contiguous()
        n_rows = x_2d.shape[0]
        out = torch.empty_like(x_2d)
        rstd = torch.empty(n_rows, device=x_2d.device, dtype=torch.float32)
        block, single_pass, num_warps = _norm_launch(hidden)
        if n_rows > 0:
            dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
            align_or = ((x_2d.data_ptr() | w_1d.data_ptr() | out.data_ptr() | rstd.data_ptr()) & 15) | (
                (n_rows | hidden) >> 31
            )
            key = (
                _input_scaled_rms_norm_fwd_kernel,
                dev_idx,
                x_2d.dtype,
                w_1d.dtype,
                hidden,
                single_pass,
                block,
                num_warps,
            )
            args = (x_2d, w_1d, out, rstd, n_rows, hidden, 1.0 / hidden, eps)
            if not try_direct_launch(_input_scaled_rms_norm_fwd_kernel, n_rows, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _input_scaled_rms_norm_fwd_kernel,
                    (n_rows,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {"SINGLE_PASS": single_pass, "BLOCK": block, "num_warps": num_warps},
                )
        ctx.save_for_backward(x_2d, w_1d, rstd)
        ctx.weight_shape = weight.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_1d, rstd = ctx.saved_tensors
        hidden = w_1d.numel()
        n_rows = x_2d.shape[0]
        grad_2d = grad_out.contiguous()
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x_2d)
            block, single_pass, num_warps = _norm_launch(hidden)
            if n_rows > 0:
                dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
                align_or = (
                    (grad_2d.data_ptr() | x_2d.data_ptr() | w_1d.data_ptr() | rstd.data_ptr() | dx.data_ptr()) & 15
                ) | ((n_rows | hidden) >> 31)
                key = (
                    _input_scaled_rms_norm_bwd_kernel,
                    dev_idx,
                    grad_2d.dtype,
                    x_2d.dtype,
                    w_1d.dtype,
                    hidden,
                    single_pass,
                    block,
                    num_warps,
                )
                args = (grad_2d, x_2d, w_1d, rstd, dx, n_rows, hidden, 1.0 / hidden)
                if not try_direct_launch(
                    _input_scaled_rms_norm_bwd_kernel, n_rows, 1, 1, key, dev_idx, align_or, args
                ):
                    launch_triton_kernel(
                        _input_scaled_rms_norm_bwd_kernel,
                        (n_rows,),
                        key,
                        dev_idx,
                        align_or,
                        args,
                        {"SINGLE_PASS": single_pass, "BLOCK": block, "num_warps": num_warps},
                    )
        dweight = None
        if ctx.needs_input_grad[1]:
            scale = (1.0 + w_1d).float()
            dweight = torch.zeros(hidden, device=x_2d.device, dtype=torch.float32)
            for start in range(0, n_rows, _WEIGHT_GRAD_ROWS):
                stop = start + _WEIGHT_GRAD_ROWS
                x_chunk = x_2d[start:stop].float()
                z_chunk = (x_chunk * scale).to(x_2d.dtype).float()
                dy_chunk = grad_2d[start:stop].float()
                r_chunk = rstd[start:stop].unsqueeze(-1)
                dot_chunk = (dy_chunk * z_chunk).mean(dim=-1, keepdim=True)
                dz_chunk = dy_chunk * r_chunk - z_chunk * (r_chunk * r_chunk * r_chunk) * dot_chunk
                dweight += (dz_chunk * x_chunk).sum(dim=0)
            dweight = dweight.reshape(ctx.weight_shape).to(w_1d.dtype)
        return dx, dweight, None


class _ResidualGateMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        hidden_states: torch.Tensor,
        gate: torch.Tensor,
        temperature: float,
        eps: float,
    ) -> torch.Tensor:
        hidden = gate.numel()
        n_rows = residual.numel() // hidden
        require_shape(residual, (n_rows, hidden), "residual")
        require_shape(hidden_states, (n_rows, hidden), "hidden_states")
        res_2d = residual.contiguous()
        hid_2d = hidden_states.contiguous()
        gate_1d = gate.contiguous()
        out = torch.empty_like(res_2d)
        block = min(_RESIDUAL_BLOCK, triton.next_power_of_2(hidden))
        if n_rows > 0:
            gy = triton.cdiv(hidden, block)
            dev_idx = (res_2d.device.index or 0) if res_2d.is_cuda else -1
            align_or = ((res_2d.data_ptr() | hid_2d.data_ptr() | gate_1d.data_ptr() | out.data_ptr()) & 15) | (
                (n_rows | hidden) >> 31
            )
            key = (_residual_gate_fwd_kernel, dev_idx, res_2d.dtype, hid_2d.dtype, gate_1d.dtype, hidden, block)
            args = (res_2d, hid_2d, gate_1d, out, n_rows, hidden, temperature, eps)
            if not try_direct_launch(_residual_gate_fwd_kernel, n_rows, gy, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _residual_gate_fwd_kernel, (n_rows, gy), key, dev_idx, align_or, args, {"BLOCK": block}
                )
        if ctx.needs_input_grad[2]:
            ctx.save_for_backward(gate_1d, res_2d, hid_2d)
        else:
            ctx.save_for_backward(gate_1d)
        ctx.gate_shape = gate.shape
        ctx.temperature = temperature
        ctx.eps = eps
        ctx.res_dtype = res_2d.dtype
        ctx.hid_dtype = hid_2d.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        gate_1d = saved[0]
        grad_2d = grad_out.contiguous()
        n_rows, hidden = grad_2d.shape
        write_res = ctx.needs_input_grad[0]
        write_hid = ctx.needs_input_grad[1]
        d_res = torch.empty(n_rows, hidden, device=grad_2d.device, dtype=ctx.res_dtype) if write_res else grad_2d
        d_hid = torch.empty(n_rows, hidden, device=grad_2d.device, dtype=ctx.hid_dtype) if write_hid else grad_2d
        if write_res or write_hid:
            block = min(_RESIDUAL_BLOCK, triton.next_power_of_2(hidden))
            if n_rows > 0:
                gy = triton.cdiv(hidden, block)
                dev_idx = (grad_2d.device.index or 0) if grad_2d.is_cuda else -1
                align_or = ((grad_2d.data_ptr() | gate_1d.data_ptr() | d_res.data_ptr() | d_hid.data_ptr()) & 15) | (
                    (n_rows | hidden) >> 31
                )
                key = (
                    _residual_gate_bwd_kernel,
                    dev_idx,
                    grad_2d.dtype,
                    gate_1d.dtype,
                    d_res.dtype,
                    d_hid.dtype,
                    hidden,
                    write_res,
                    write_hid,
                    block,
                )
                args = (grad_2d, gate_1d, d_res, d_hid, n_rows, hidden, ctx.temperature, ctx.eps)
                if not try_direct_launch(_residual_gate_bwd_kernel, n_rows, gy, 1, key, dev_idx, align_or, args):
                    launch_triton_kernel(
                        _residual_gate_bwd_kernel,
                        (n_rows, gy),
                        key,
                        dev_idx,
                        align_or,
                        args,
                        {"WRITE_RES": write_res, "WRITE_HID": write_hid, "BLOCK": block},
                    )
        d_gate = None
        if ctx.needs_input_grad[2]:
            res_2d, hid_2d = saved[1], saved[2]
            alpha, beta = _residual_gate_coeffs(gate_1d, ctx.temperature, ctx.eps)
            d_alpha = torch.zeros(hidden, device=grad_2d.device, dtype=torch.float32)
            d_beta = torch.zeros(hidden, device=grad_2d.device, dtype=torch.float32)
            for start in range(0, n_rows, _WEIGHT_GRAD_ROWS):
                stop = start + _WEIGHT_GRAD_ROWS
                dy_chunk = grad_2d[start:stop].float()
                d_alpha += (dy_chunk * res_2d[start:stop].float()).sum(dim=0)
                d_beta += (dy_chunk * hid_2d[start:stop].float()).sum(dim=0)
            d_gate = _residual_gate_param_grad(
                gate_1d.reshape(ctx.gate_shape), alpha, beta, d_alpha, d_beta, ctx.temperature, ctx.eps
            )
        return (d_res if write_res else None), (d_hid if write_hid else None), d_gate, None, None


class _RMSNormResidualGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        gate: torch.Tensor,
        temperature: float,
        gate_eps: float,
        norm_eps: float,
    ) -> torch.Tensor:
        hidden = gate.numel()
        n_rows = residual.numel() // hidden
        require_shape(residual, (n_rows, hidden), "residual")
        require_shape(x, (n_rows, hidden), "x")
        res_2d = residual.contiguous()
        x_2d = x.contiguous()
        gate_1d = gate.contiguous()
        out = torch.empty_like(res_2d)
        rstd = torch.empty(n_rows, device=x_2d.device, dtype=torch.float32)
        block, single_pass, num_warps = _norm_launch(hidden)
        if n_rows > 0:
            dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
            align_or = (
                (res_2d.data_ptr() | x_2d.data_ptr() | gate_1d.data_ptr() | out.data_ptr() | rstd.data_ptr()) & 15
            ) | ((n_rows | hidden) >> 31)
            key = (
                _rms_norm_residual_gate_fwd_kernel,
                dev_idx,
                res_2d.dtype,
                x_2d.dtype,
                gate_1d.dtype,
                hidden,
                single_pass,
                block,
                num_warps,
            )
            args = (res_2d, x_2d, gate_1d, out, rstd, n_rows, hidden, 1.0 / hidden, temperature, gate_eps, norm_eps)
            if not try_direct_launch(_rms_norm_residual_gate_fwd_kernel, n_rows, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _rms_norm_residual_gate_fwd_kernel,
                    (n_rows,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {"SINGLE_PASS": single_pass, "BLOCK": block, "num_warps": num_warps},
                )
        if ctx.needs_input_grad[2]:
            ctx.save_for_backward(x_2d, rstd, gate_1d, res_2d)
        else:
            ctx.save_for_backward(x_2d, rstd, gate_1d)
        ctx.gate_shape = gate.shape
        ctx.temperature = temperature
        ctx.gate_eps = gate_eps
        ctx.res_dtype = res_2d.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        x_2d, rstd, gate_1d = saved[0], saved[1], saved[2]
        grad_2d = grad_out.contiguous()
        n_rows, hidden = x_2d.shape
        write_res = ctx.needs_input_grad[0]
        write_x = ctx.needs_input_grad[1]
        d_res = torch.empty(n_rows, hidden, device=grad_2d.device, dtype=ctx.res_dtype) if write_res else grad_2d
        d_x = torch.empty_like(x_2d) if write_x else x_2d
        if write_res or write_x:
            block, single_pass, num_warps = _norm_launch(hidden)
            if n_rows > 0:
                dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
                align_or = (
                    (
                        grad_2d.data_ptr()
                        | x_2d.data_ptr()
                        | rstd.data_ptr()
                        | gate_1d.data_ptr()
                        | d_res.data_ptr()
                        | d_x.data_ptr()
                    )
                    & 15
                ) | ((n_rows | hidden) >> 31)
                key = (
                    _rms_norm_residual_gate_bwd_kernel,
                    dev_idx,
                    grad_2d.dtype,
                    x_2d.dtype,
                    gate_1d.dtype,
                    d_res.dtype,
                    d_x.dtype,
                    hidden,
                    write_res,
                    write_x,
                    single_pass,
                    block,
                    num_warps,
                )
                args = (
                    grad_2d,
                    x_2d,
                    rstd,
                    gate_1d,
                    d_res,
                    d_x,
                    n_rows,
                    hidden,
                    1.0 / hidden,
                    ctx.temperature,
                    ctx.gate_eps,
                )
                if not try_direct_launch(
                    _rms_norm_residual_gate_bwd_kernel, n_rows, 1, 1, key, dev_idx, align_or, args
                ):
                    launch_triton_kernel(
                        _rms_norm_residual_gate_bwd_kernel,
                        (n_rows,),
                        key,
                        dev_idx,
                        align_or,
                        args,
                        {
                            "WRITE_RES": write_res,
                            "WRITE_X": write_x,
                            "SINGLE_PASS": single_pass,
                            "BLOCK": block,
                            "num_warps": num_warps,
                        },
                    )
        d_gate = None
        if ctx.needs_input_grad[2]:
            res_2d = saved[3]
            alpha, beta = _residual_gate_coeffs(gate_1d, ctx.temperature, ctx.gate_eps)
            d_alpha = torch.zeros(hidden, device=grad_2d.device, dtype=torch.float32)
            d_beta = torch.zeros(hidden, device=grad_2d.device, dtype=torch.float32)
            for start in range(0, n_rows, _WEIGHT_GRAD_ROWS):
                stop = start + _WEIGHT_GRAD_ROWS
                dy_chunk = grad_2d[start:stop].float()
                normed = (x_2d[start:stop].float() * rstd[start:stop].unsqueeze(-1)).to(x_2d.dtype).float()
                d_alpha += (dy_chunk * res_2d[start:stop].float()).sum(dim=0)
                d_beta += (dy_chunk * normed).sum(dim=0)
            d_gate = _residual_gate_param_grad(
                gate_1d.reshape(ctx.gate_shape), alpha, beta, d_alpha, d_beta, ctx.temperature, ctx.gate_eps
            )
        return (d_res if write_res else None), (d_x if write_x else None), d_gate, None, None, None


def _rms_norm_residual_gate_centered_norm_fwd_impl(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    pre_weight: torch.Tensor,
    temperature: float,
    gate_eps: float,
    norm1_eps: float,
    norm2_eps: float,
    *,
    write_rstd: bool,
):
    hidden = gate.numel()
    n_rows = residual.numel() // hidden
    require_shape(residual, (n_rows, hidden), "residual")
    require_shape(x, (n_rows, hidden), "x")
    res_2d = residual.contiguous()
    x_2d = x.contiguous()
    gate_1d = gate.contiguous()
    pw_1d = pre_weight.contiguous()
    res_out = torch.empty_like(res_2d)
    norm_out = torch.empty_like(res_2d)
    rstd1 = torch.empty(n_rows, device=x_2d.device, dtype=torch.float32) if write_rstd else None
    rstd2 = torch.empty(n_rows, device=x_2d.device, dtype=torch.float32) if write_rstd else None
    block, _, num_warps = _norm_launch(hidden)
    even_h = hidden == block
    if n_rows > 0:
        r1_arg = rstd1 if rstd1 is not None else x_2d
        r2_arg = rstd2 if rstd2 is not None else x_2d
        rows_per_cta = _NORM_ROWS_PER_CTA
        grid_x = triton.cdiv(n_rows, rows_per_cta)
        dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
        align_or = (
            (
                res_2d.data_ptr()
                | x_2d.data_ptr()
                | gate_1d.data_ptr()
                | pw_1d.data_ptr()
                | res_out.data_ptr()
                | norm_out.data_ptr()
                | r1_arg.data_ptr()
                | r2_arg.data_ptr()
            )
            & 15
        ) | ((n_rows | hidden | rows_per_cta) >> 31)
        key = (
            _rms_norm_residual_gate_centered_norm_fwd_kernel,
            dev_idx,
            res_2d.dtype,
            x_2d.dtype,
            gate_1d.dtype,
            pw_1d.dtype,
            r1_arg.dtype,
            hidden,
            write_rstd,
            even_h,
            block,
            num_warps,
        )
        args = (
            res_2d,
            x_2d,
            gate_1d,
            pw_1d,
            res_out,
            norm_out,
            r1_arg,
            r2_arg,
            n_rows,
            hidden,
            1.0 / hidden,
            temperature,
            gate_eps,
            norm1_eps,
            norm2_eps,
            rows_per_cta,
        )
        if not try_direct_launch(
            _rms_norm_residual_gate_centered_norm_fwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args
        ):
            launch_triton_kernel(
                _rms_norm_residual_gate_centered_norm_fwd_kernel,
                (grid_x,),
                key,
                dev_idx,
                align_or,
                args,
                {"WRITE_RSTD": write_rstd, "EVEN_H": even_h, "BLOCK": block, "num_warps": num_warps},
            )
    return res_2d, x_2d, gate_1d, pw_1d, res_out, norm_out, rstd1, rstd2


class _RMSNormResidualGateCenteredNorm(torch.autograd.Function):
    """Fused ``post_attention_layernorm`` + ``post_attention_residual_gate`` + ``pre_feedforward_layernorm``
    returning ``(residual_out, normed_out)`` in a single HBM pass (forward and backward) for ``hidden <= 8192``."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        gate: torch.Tensor,
        pre_weight: torch.Tensor,
        temperature: float,
        gate_eps: float,
        norm1_eps: float,
        norm2_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res_2d, x_2d, gate_1d, pw_1d, res_out, norm_out, rstd1, rstd2 = _rms_norm_residual_gate_centered_norm_fwd_impl(
            residual, x, gate, pre_weight, temperature, gate_eps, norm1_eps, norm2_eps, write_rstd=True
        )
        if ctx.needs_input_grad[2]:
            ctx.save_for_backward(res_out, x_2d, rstd1, rstd2, gate_1d, pw_1d, res_2d)
        else:
            ctx.save_for_backward(res_out, x_2d, rstd1, rstd2, gate_1d, pw_1d)
        ctx.gate_shape = gate.shape
        ctx.pre_weight_shape = pre_weight.shape
        ctx.temperature = temperature
        ctx.gate_eps = gate_eps
        ctx.res_dtype = res_2d.dtype
        return res_out, norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res_out: torch.Tensor | None, grad_norm_out: torch.Tensor | None):
        saved = ctx.saved_tensors
        res_out, x_2d, rstd1, rstd2, gate_1d, pw_1d = saved[0], saved[1], saved[2], saved[3], saved[4], saved[5]
        n_rows, hidden = x_2d.shape
        gr_2d = grad_res_out.contiguous() if grad_res_out is not None else torch.zeros_like(res_out)
        gn_2d = grad_norm_out.contiguous() if grad_norm_out is not None else torch.zeros_like(res_out)
        write_res = ctx.needs_input_grad[0]
        write_x = ctx.needs_input_grad[1]
        need_gate = ctx.needs_input_grad[2]
        need_pw = ctx.needs_input_grad[3]
        d_res = torch.empty(n_rows, hidden, device=res_out.device, dtype=ctx.res_dtype) if write_res else gr_2d
        d_x = torch.empty_like(x_2d) if write_x else x_2d
        d_gate = None
        d_pre_weight = None
        if n_rows == 0:
            if need_pw:
                d_pre_weight = torch.zeros(ctx.pre_weight_shape, device=res_out.device, dtype=pw_1d.dtype)
            if need_gate:
                d_gate = torch.zeros(ctx.gate_shape, device=res_out.device, dtype=gate_1d.dtype)
            return (
                (d_res if write_res else None),
                (d_x if write_x else None),
                d_gate,
                d_pre_weight,
                None,
                None,
                None,
                None,
            )
        if write_res or write_x or need_gate or need_pw:
            block, _, num_warps = _norm_launch(hidden)
            even_h = hidden == block
            res_2d = saved[6] if need_gate else res_out
            if need_pw or need_gate:
                grid_x, rows_per_block = _weight_grad_grid(n_rows)
                dpw_part = (
                    torch.empty((grid_x, hidden), device=res_out.device, dtype=torch.float32) if need_pw else res_out
                )
                if need_gate:
                    dg_parts = torch.empty((2, grid_x, hidden), device=res_out.device, dtype=torch.float32)
                    dalpha_part, dbeta_part = dg_parts[0], dg_parts[1]
                else:
                    dg_parts = None
                    dalpha_part = res_out
                    dbeta_part = res_out
            else:
                rows_per_block = _NORM_ROWS_PER_CTA
                grid_x = triton.cdiv(n_rows, rows_per_block)
                dpw_part = res_out
                dg_parts = None
                dalpha_part = res_out
                dbeta_part = res_out
            dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
            align_or = (
                (
                    gr_2d.data_ptr()
                    | gn_2d.data_ptr()
                    | res_out.data_ptr()
                    | x_2d.data_ptr()
                    | res_2d.data_ptr()
                    | rstd1.data_ptr()
                    | rstd2.data_ptr()
                    | gate_1d.data_ptr()
                    | pw_1d.data_ptr()
                    | d_res.data_ptr()
                    | d_x.data_ptr()
                    | dpw_part.data_ptr()
                    | dalpha_part.data_ptr()
                    | dbeta_part.data_ptr()
                )
                & 15
            ) | ((n_rows | hidden | rows_per_block) >> 31)
            key = (
                _rms_norm_residual_gate_centered_norm_bwd_kernel,
                dev_idx,
                gr_2d.dtype,
                gn_2d.dtype,
                res_out.dtype,
                x_2d.dtype,
                res_2d.dtype,
                gate_1d.dtype,
                pw_1d.dtype,
                d_res.dtype,
                d_x.dtype,
                dpw_part.dtype,
                dalpha_part.dtype,
                hidden,
                write_res,
                write_x,
                need_pw,
                need_gate,
                even_h,
                block,
                num_warps,
            )
            args = (
                gr_2d,
                gn_2d,
                res_out,
                x_2d,
                res_2d,
                rstd1,
                rstd2,
                gate_1d,
                pw_1d,
                d_res,
                d_x,
                dpw_part,
                dalpha_part,
                dbeta_part,
                n_rows,
                hidden,
                1.0 / hidden,
                rows_per_block,
                ctx.temperature,
                ctx.gate_eps,
            )
            if not try_direct_launch(
                _rms_norm_residual_gate_centered_norm_bwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args
            ):
                launch_triton_kernel(
                    _rms_norm_residual_gate_centered_norm_bwd_kernel,
                    (grid_x,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "WRITE_RES": write_res,
                        "WRITE_X": write_x,
                        "WRITE_PW": need_pw,
                        "WRITE_GATE": need_gate,
                        "EVEN_H": even_h,
                        "BLOCK": block,
                        "num_warps": num_warps,
                    },
                )
            if need_pw or (need_gate and dg_parts is not None):
                d_pre_weight, d_gate = _reduce_norm_gate_partials(
                    dpw_part if need_pw else None,
                    dg_parts if need_gate else None,
                    gate_1d if need_gate else None,
                    w_dtype=pw_1d.dtype if need_pw else None,
                    w_shape=ctx.pre_weight_shape if need_pw else None,
                    gate_shape=ctx.gate_shape if need_gate else None,
                    temperature=ctx.temperature,
                    gate_eps=ctx.gate_eps,
                )
        return (d_res if write_res else None), (d_x if write_x else None), d_gate, d_pre_weight, None, None, None, None


class _ReplayRMSNormResidualGateCenteredNorm(torch.autograd.Function):
    """Zero-launch Pass-2 replay for :class:`_RMSNormResidualGateCenteredNorm` reusing Pass-1 outputs and rstds."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        gate: torch.Tensor,
        pre_weight: torch.Tensor,
        temperature: float,
        gate_eps: float,
        saved_res_out: torch.Tensor,
        saved_norm_out: torch.Tensor,
        rstd1: torch.Tensor,
        rstd2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = gate.numel()
        n_rows = residual.numel() // hidden
        require_shape(residual, (n_rows, hidden), "residual")
        require_shape(x, (n_rows, hidden), "x")
        need_gate = ctx.needs_input_grad[2]
        x_2d = x.contiguous()
        gate_1d = gate.contiguous()
        pw_1d = pre_weight.contiguous()
        r_view = saved_res_out.detach()
        n_view = saved_norm_out.detach()
        if x_2d.is_cuda:
            cur_stream = torch.cuda.current_stream(x_2d.device)
            r_view.record_stream(cur_stream)
            n_view.record_stream(cur_stream)
            rstd1.record_stream(cur_stream)
            rstd2.record_stream(cur_stream)
        res_out_2d = r_view.contiguous().view(n_rows, hidden)
        if need_gate:
            ctx.save_for_backward(res_out_2d, x_2d, rstd1, rstd2, gate_1d, pw_1d, residual.contiguous())
        else:
            ctx.save_for_backward(res_out_2d, x_2d, rstd1, rstd2, gate_1d, pw_1d)
        ctx.gate_shape = gate.shape
        ctx.pre_weight_shape = pre_weight.shape
        ctx.temperature = temperature
        ctx.gate_eps = gate_eps
        ctx.res_dtype = residual.dtype
        return r_view.view_as(r_view), n_view.view_as(n_view)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res_out: torch.Tensor | None, grad_norm_out: torch.Tensor | None):
        d_res, d_x, d_gate, d_pw, *_ = _RMSNormResidualGateCenteredNorm.backward(ctx, grad_res_out, grad_norm_out)
        return d_res, d_x, d_gate, d_pw, None, None, None, None, None, None


class _ReplayRMSNormResidualGateCenteredNormFromRstd(torch.autograd.Function):
    """Reduction-free Pass-2 replay for :class:`_RMSNormResidualGateCenteredNorm` using only Pass-1 ``(rstd1, rstd2)``."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        gate: torch.Tensor,
        pre_weight: torch.Tensor,
        temperature: float,
        gate_eps: float,
        rstd1: torch.Tensor,
        rstd2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = gate.numel()
        n_rows = residual.numel() // hidden
        require_shape(residual, (n_rows, hidden), "residual")
        require_shape(x, (n_rows, hidden), "x")
        res_2d = residual.contiguous()
        x_2d = x.contiguous()
        gate_1d = gate.contiguous()
        pw_1d = pre_weight.contiguous()
        r1 = rstd1.detach().contiguous()
        r2 = rstd2.detach().contiguous()
        if r1.dtype != torch.float32:
            r1 = r1.float()
        if r2.dtype != torch.float32:
            r2 = r2.float()
        res_out = torch.empty_like(res_2d)
        norm_out = torch.empty_like(res_2d)
        if n_rows > 0:
            block = 1024 if (hidden % 1024 == 0) else 512
            num_warps = 4 if block == 1024 else 2
            even_h = hidden % block == 0
            rows_per_cta = _NORM_ROWS_PER_CTA
            grid_r = triton.cdiv(n_rows, rows_per_cta)
            grid_c = triton.cdiv(hidden, block)
            dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
            align_or = (
                (
                    res_2d.data_ptr()
                    | x_2d.data_ptr()
                    | gate_1d.data_ptr()
                    | pw_1d.data_ptr()
                    | r1.data_ptr()
                    | r2.data_ptr()
                    | res_out.data_ptr()
                    | norm_out.data_ptr()
                )
                & 15
            ) | ((n_rows | hidden | rows_per_cta) >> 31)
            key = (
                _rms_norm_residual_gate_centered_norm_scale_with_rstd_fwd_kernel,
                dev_idx,
                res_2d.dtype,
                x_2d.dtype,
                gate_1d.dtype,
                pw_1d.dtype,
                hidden,
                even_h,
                block,
                num_warps,
            )
            args = (
                res_2d,
                x_2d,
                gate_1d,
                pw_1d,
                r1,
                r2,
                res_out,
                norm_out,
                n_rows,
                hidden,
                rows_per_cta,
                temperature,
                gate_eps,
            )
            if not try_direct_launch(
                _rms_norm_residual_gate_centered_norm_scale_with_rstd_fwd_kernel,
                grid_r,
                grid_c,
                1,
                key,
                dev_idx,
                align_or,
                args,
            ):
                launch_triton_kernel(
                    _rms_norm_residual_gate_centered_norm_scale_with_rstd_fwd_kernel,
                    (grid_r, grid_c),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {"EVEN_H": even_h, "BLOCK": block, "num_warps": num_warps},
                )
        if x_2d.is_cuda:
            cur_stream = torch.cuda.current_stream(x_2d.device)
            r1.record_stream(cur_stream)
            r2.record_stream(cur_stream)
        if ctx.needs_input_grad[2]:
            ctx.save_for_backward(res_out, x_2d, r1, r2, gate_1d, pw_1d, res_2d)
        else:
            ctx.save_for_backward(res_out, x_2d, r1, r2, gate_1d, pw_1d)
        ctx.gate_shape = gate.shape
        ctx.pre_weight_shape = pre_weight.shape
        ctx.temperature = temperature
        ctx.gate_eps = gate_eps
        ctx.res_dtype = res_2d.dtype
        return res_out, norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res_out: torch.Tensor | None, grad_norm_out: torch.Tensor | None):
        d_res, d_x, d_gate, d_pw, *_ = _RMSNormResidualGateCenteredNorm.backward(ctx, grad_res_out, grad_norm_out)
        return d_res, d_x, d_gate, d_pw, None, None, None, None


def _input_scaled_rms_norm_residual_gate_fwd_impl(
    residual: torch.Tensor,
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    gate: torch.Tensor,
    temperature: float,
    gate_eps: float,
    norm_eps: float,
    *,
    write_rstd: bool,
):
    hidden = gate.numel()
    n_rows = residual.numel() // hidden
    require_shape(residual, (n_rows, hidden), "residual")
    require_shape(x, (n_rows, hidden), "x")
    res_2d = residual.contiguous()
    x_2d = x.contiguous()
    nw_1d = norm_weight.contiguous()
    gate_1d = gate.contiguous()
    out = torch.empty_like(res_2d)
    rstd = torch.empty(n_rows, device=x_2d.device, dtype=torch.float32) if write_rstd else None
    block, single_pass, num_warps = _norm_launch(hidden)
    even_h = single_pass and hidden == block
    if n_rows > 0:
        rstd_arg = rstd if rstd is not None else x_2d
        rows_per_cta = _NORM_ROWS_PER_CTA if single_pass else 1
        grid_x = triton.cdiv(n_rows, rows_per_cta)
        dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
        align_or = (
            (
                res_2d.data_ptr()
                | x_2d.data_ptr()
                | nw_1d.data_ptr()
                | gate_1d.data_ptr()
                | out.data_ptr()
                | rstd_arg.data_ptr()
            )
            & 15
        ) | ((n_rows | hidden | rows_per_cta) >> 31)
        key = (
            _input_scaled_rms_norm_residual_gate_fwd_kernel,
            dev_idx,
            res_2d.dtype,
            x_2d.dtype,
            nw_1d.dtype,
            gate_1d.dtype,
            rstd_arg.dtype,
            hidden,
            write_rstd,
            even_h,
            single_pass,
            block,
            num_warps,
        )
        args = (
            res_2d,
            x_2d,
            nw_1d,
            gate_1d,
            out,
            rstd_arg,
            n_rows,
            hidden,
            1.0 / hidden,
            temperature,
            gate_eps,
            norm_eps,
            rows_per_cta,
        )
        if not try_direct_launch(
            _input_scaled_rms_norm_residual_gate_fwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args
        ):
            launch_triton_kernel(
                _input_scaled_rms_norm_residual_gate_fwd_kernel,
                (grid_x,),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "WRITE_RSTD": write_rstd,
                    "EVEN_H": even_h,
                    "SINGLE_PASS": single_pass,
                    "BLOCK": block,
                    "num_warps": num_warps,
                },
            )
    return res_2d, x_2d, nw_1d, gate_1d, out, rstd


def _input_scaled_rms_norm_residual_gate_bwd_impl(ctx, grad_out: torch.Tensor):
    saved = ctx.saved_tensors
    x_2d, nw_1d, rstd, gate_1d = saved[0], saved[1], saved[2], saved[3]
    grad_2d = grad_out.contiguous()
    n_rows, hidden = x_2d.shape
    write_res = ctx.needs_input_grad[0]
    write_x = ctx.needs_input_grad[1]
    need_w = ctx.needs_input_grad[2]
    need_g = ctx.needs_input_grad[3]
    d_res = torch.empty(n_rows, hidden, device=grad_2d.device, dtype=ctx.res_dtype) if write_res else grad_2d
    d_x = torch.empty_like(x_2d) if write_x else x_2d
    d_weight = None
    d_gate = None
    if n_rows == 0:
        if need_w:
            d_weight = torch.zeros(ctx.weight_shape, device=grad_2d.device, dtype=nw_1d.dtype)
        if need_g:
            d_gate = torch.zeros(ctx.gate_shape, device=grad_2d.device, dtype=gate_1d.dtype)
        return (d_res if write_res else None), (d_x if write_x else None), d_weight, d_gate
    block, single_pass, num_warps = _norm_launch(hidden)
    even_h = single_pass and hidden == block
    use_triton_wg = single_pass and (need_w or need_g)
    if write_res or write_x or use_triton_wg:
        res_2d = saved[4] if (use_triton_wg and need_g) else x_2d
        if use_triton_wg:
            grid_x, rows_per_block = _weight_grad_grid(n_rows)
            dw_part = torch.empty((grid_x, hidden), device=grad_2d.device, dtype=torch.float32) if need_w else x_2d
            if need_g:
                dg_parts = torch.empty((2, grid_x, hidden), device=grad_2d.device, dtype=torch.float32)
                dalpha_part, dbeta_part = dg_parts[0], dg_parts[1]
            else:
                dg_parts = None
                dalpha_part = x_2d
                dbeta_part = x_2d
        else:
            rows_per_block = _NORM_ROWS_PER_CTA if single_pass else 1
            grid_x = triton.cdiv(n_rows, rows_per_block)
            dw_part = x_2d
            dg_parts = None
            dalpha_part = x_2d
            dbeta_part = x_2d
        dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
        align_or = (
            (
                grad_2d.data_ptr()
                | x_2d.data_ptr()
                | res_2d.data_ptr()
                | nw_1d.data_ptr()
                | rstd.data_ptr()
                | gate_1d.data_ptr()
                | d_res.data_ptr()
                | d_x.data_ptr()
                | dw_part.data_ptr()
                | dalpha_part.data_ptr()
                | dbeta_part.data_ptr()
            )
            & 15
        ) | ((n_rows | hidden | rows_per_block) >> 31)
        write_w_k = use_triton_wg and need_w
        write_g_k = use_triton_wg and need_g
        key = (
            _input_scaled_rms_norm_residual_gate_bwd_kernel,
            dev_idx,
            grad_2d.dtype,
            x_2d.dtype,
            res_2d.dtype,
            nw_1d.dtype,
            gate_1d.dtype,
            d_res.dtype,
            d_x.dtype,
            dw_part.dtype,
            dalpha_part.dtype,
            hidden,
            write_res,
            write_x,
            write_w_k,
            write_g_k,
            even_h,
            single_pass,
            block,
            num_warps,
        )
        args = (
            grad_2d,
            x_2d,
            res_2d,
            nw_1d,
            rstd,
            gate_1d,
            d_res,
            d_x,
            dw_part,
            dalpha_part,
            dbeta_part,
            n_rows,
            hidden,
            1.0 / hidden,
            rows_per_block,
            ctx.temperature,
            ctx.gate_eps,
        )
        if not try_direct_launch(
            _input_scaled_rms_norm_residual_gate_bwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args
        ):
            launch_triton_kernel(
                _input_scaled_rms_norm_residual_gate_bwd_kernel,
                (grid_x,),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "WRITE_RES": write_res,
                    "WRITE_X": write_x,
                    "WRITE_W": write_w_k,
                    "WRITE_GATE": write_g_k,
                    "EVEN_H": even_h,
                    "SINGLE_PASS": single_pass,
                    "BLOCK": block,
                    "num_warps": num_warps,
                },
            )
        if write_w_k or (write_g_k and dg_parts is not None):
            d_weight, d_gate = _reduce_norm_gate_partials(
                dw_part if write_w_k else None,
                dg_parts if write_g_k else None,
                gate_1d if write_g_k else None,
                w_dtype=nw_1d.dtype if write_w_k else None,
                w_shape=ctx.weight_shape if write_w_k else None,
                gate_shape=ctx.gate_shape if write_g_k else None,
                temperature=ctx.temperature,
                gate_eps=ctx.gate_eps,
            )
    if (need_w or need_g) and not use_triton_wg:
        scale = (1.0 + nw_1d).float()
        alpha, beta = _residual_gate_coeffs(gate_1d, ctx.temperature, ctx.gate_eps)
        d_w_acc = torch.zeros(hidden, device=grad_2d.device, dtype=torch.float32) if need_w else None
        d_alpha = torch.zeros(hidden, device=grad_2d.device, dtype=torch.float32) if need_g else None
        d_beta = torch.zeros(hidden, device=grad_2d.device, dtype=torch.float32) if need_g else None
        res_2d = saved[4] if need_g else None
        for start in range(0, n_rows, _WEIGHT_GRAD_ROWS):
            stop = start + _WEIGHT_GRAD_ROWS
            dy_chunk = grad_2d[start:stop].float()
            x_chunk = x_2d[start:stop].float()
            z_chunk = (x_chunk * scale).to(x_2d.dtype).float()
            r_chunk = rstd[start:stop].unsqueeze(-1)
            if need_w and d_w_acc is not None:
                d_normed = dy_chunk * beta
                dot_chunk = (d_normed * z_chunk).mean(dim=-1, keepdim=True)
                dz_chunk = d_normed * r_chunk - z_chunk * (r_chunk * r_chunk * r_chunk) * dot_chunk
                d_w_acc += (dz_chunk * x_chunk).sum(dim=0)
            if need_g and d_alpha is not None and d_beta is not None and res_2d is not None:
                normed = (z_chunk * r_chunk).to(x_2d.dtype).float()
                d_alpha += (dy_chunk * res_2d[start:stop].float()).sum(dim=0)
                d_beta += (dy_chunk * normed).sum(dim=0)
        if need_w and d_w_acc is not None:
            d_weight = d_w_acc.reshape(ctx.weight_shape).to(nw_1d.dtype)
        if need_g and d_alpha is not None and d_beta is not None:
            d_gate = _residual_gate_param_grad(
                gate_1d.reshape(ctx.gate_shape), alpha, beta, d_alpha, d_beta, ctx.temperature, ctx.gate_eps
            )
    return (d_res if write_res else None), (d_x if write_x else None), d_weight, d_gate


class _InputScaledRMSNormResidualGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        gate: torch.Tensor,
        temperature: float,
        gate_eps: float,
        norm_eps: float,
        rstd_slot: dict | None = None,
    ) -> torch.Tensor:
        res_2d, x_2d, nw_1d, gate_1d, out, rstd = _input_scaled_rms_norm_residual_gate_fwd_impl(
            residual, x, norm_weight, gate, temperature, gate_eps, norm_eps, write_rstd=True
        )
        if rstd_slot is not None:
            rstd_slot["rstd"] = rstd
        if ctx.needs_input_grad[3]:
            ctx.save_for_backward(x_2d, nw_1d, rstd, gate_1d, res_2d)
        else:
            ctx.save_for_backward(x_2d, nw_1d, rstd, gate_1d)
        ctx.weight_shape = norm_weight.shape
        ctx.gate_shape = gate.shape
        ctx.temperature = temperature
        ctx.gate_eps = gate_eps
        ctx.res_dtype = res_2d.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        d_res, d_x, d_weight, d_gate = _input_scaled_rms_norm_residual_gate_bwd_impl(ctx, grad_out)
        return d_res, d_x, d_weight, d_gate, None, None, None, None


class _ReplayInputScaledRMSNormResidualGate(torch.autograd.Function):
    """Zero-launch Pass-2 replay of ``_InputScaledRMSNormResidualGate`` at the end of a reentrant checkpointed
    decoder layer whose Pass-2 output values are discarded by ``CheckpointFunction.backward``."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        gate: torch.Tensor,
        rstd: torch.Tensor,
        temperature: float,
        gate_eps: float,
    ) -> torch.Tensor:
        hidden = gate.numel()
        n_rows = residual.numel() // hidden
        require_shape(residual, (n_rows, hidden), "residual")
        require_shape(x, (n_rows, hidden), "x")
        x_2d = x.contiguous()
        nw_1d = norm_weight.contiguous()
        gate_1d = gate.contiguous()
        if ctx.needs_input_grad[3]:
            ctx.save_for_backward(x_2d, nw_1d, rstd, gate_1d, residual.contiguous())
        else:
            ctx.save_for_backward(x_2d, nw_1d, rstd, gate_1d)
        ctx.weight_shape = norm_weight.shape
        ctx.gate_shape = gate.shape
        ctx.temperature = temperature
        ctx.gate_eps = gate_eps
        ctx.res_dtype = residual.dtype
        if n_rows > 0:
            return residual.new_empty(1).expand(n_rows, hidden)
        return residual.new_empty((0, hidden))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        d_res, d_x, d_weight, d_gate = _input_scaled_rms_norm_residual_gate_bwd_impl(ctx, grad_out)
        return d_res, d_x, d_weight, d_gate, None, None, None


def _rms_norm_sigmoid_gate_fwd_impl(
    x: torch.Tensor, gate_logits: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    head_dim = x.shape[-1]
    n_rows = x.numel() // head_dim
    x_2d = x.reshape(n_rows, head_dim).contiguous()
    g_2d = gate_logits.reshape(n_rows, head_dim).contiguous()
    out = torch.empty_like(x_2d)
    rstd = torch.empty(n_rows, device=x_2d.device, dtype=torch.float32)
    if n_rows > 0:
        rows_per_cta = _head_tile(head_dim, 32)
        if head_dim <= 256:
            block, single_pass, num_warps = triton.next_power_of_2(head_dim), True, 4
            grid_x = triton.cdiv(n_rows, rows_per_cta)
        else:
            block, single_pass, num_warps = _norm_launch(head_dim)
            grid_x = n_rows
        even_d = single_pass and head_dim == block
        dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
        align_or = ((x_2d.data_ptr() | g_2d.data_ptr() | out.data_ptr() | rstd.data_ptr()) & 15) | (
            (n_rows | head_dim) >> 31
        )
        key = (
            _rms_norm_sigmoid_gate_fwd_kernel,
            dev_idx,
            x_2d.dtype,
            g_2d.dtype,
            out.dtype,
            head_dim,
            even_d,
            rows_per_cta,
            single_pass,
            block,
            num_warps,
        )
        args = (x_2d, g_2d, out, rstd, n_rows, head_dim, 1.0 / head_dim, float(eps))
        if not try_direct_launch(_rms_norm_sigmoid_gate_fwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _rms_norm_sigmoid_gate_fwd_kernel,
                (grid_x,),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "EVEN_D": even_d,
                    "ROWS_PER_CTA": rows_per_cta,
                    "SINGLE_PASS": single_pass,
                    "BLOCK": block,
                    "num_warps": num_warps,
                },
            )
    return x_2d, g_2d, out, rstd


class _RMSNormSigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_logits: torch.Tensor, eps: float) -> torch.Tensor:
        x_2d, g_2d, out, rstd = _rms_norm_sigmoid_gate_fwd_impl(x, gate_logits, eps)
        ctx.save_for_backward(x_2d, g_2d, rstd)
        ctx.orig_shape = x.shape
        ctx.gate_shape = gate_logits.shape
        return out.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, g_2d, rstd = ctx.saved_tensors
        n_rows, head_dim = x_2d.shape
        grad_2d = grad_out.reshape(n_rows, head_dim).contiguous()
        write_x = ctx.needs_input_grad[0]
        write_gate = ctx.needs_input_grad[1]
        d_x = torch.empty_like(x_2d) if write_x else x_2d
        d_gate = torch.empty_like(g_2d) if write_gate else g_2d
        if n_rows > 0 and (write_x or write_gate):
            rows_per_cta = _head_tile(head_dim, 32)
            if head_dim <= 256:
                block, single_pass, num_warps = triton.next_power_of_2(head_dim), True, 4
                gx = triton.cdiv(n_rows, rows_per_cta)
            else:
                block, single_pass, num_warps = _norm_launch(head_dim)
                gx = n_rows
            even_d = single_pass and head_dim == block
            dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
            align_or = (
                (
                    grad_2d.data_ptr()
                    | x_2d.data_ptr()
                    | g_2d.data_ptr()
                    | rstd.data_ptr()
                    | d_x.data_ptr()
                    | d_gate.data_ptr()
                )
                & 15
            ) | (head_dim >> 31)
            key = (
                _rms_norm_sigmoid_gate_bwd_kernel,
                dev_idx,
                grad_2d.dtype,
                x_2d.dtype,
                g_2d.dtype,
                head_dim,
                write_x,
                write_gate,
                even_d,
                rows_per_cta,
                single_pass,
                block,
                num_warps,
            )
            args = (grad_2d, x_2d, g_2d, rstd, d_x, d_gate, n_rows, head_dim, 1.0 / head_dim)
            if not try_direct_launch(_rms_norm_sigmoid_gate_bwd_kernel, gx, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _rms_norm_sigmoid_gate_bwd_kernel,
                    (gx,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "WRITE_X": write_x,
                        "WRITE_GATE": write_gate,
                        "EVEN_D": even_d,
                        "ROWS_PER_CTA": rows_per_cta,
                        "SINGLE_PASS": single_pass,
                        "BLOCK": block,
                        "num_warps": num_warps,
                    },
                )
        return (
            (d_x.view(ctx.orig_shape) if write_x else None),
            (d_gate.view(ctx.gate_shape) if write_gate else None),
            None,
        )


def _rms_norm_sigmoid_gate_lora_a_fwd_impl(
    x: torch.Tensor,
    gate_logits: torch.Tensor,
    a_c: torch.Tensor,
    eps: float,
    *,
    write_rstd: bool,
    split_h: int | None = None,
    rstd_head_major: bool = False,
):
    head_dim = x.shape[-1]
    n_heads = x.shape[-2]
    hidden = n_heads * head_dim
    n_tokens = x.numel() // hidden
    rank = a_c.shape[0]
    x_2d = x.reshape(n_tokens, hidden).contiguous()
    g_2d = gate_logits.reshape(n_tokens, hidden).contiguous()
    a_2d = a_c.contiguous()
    out = torch.empty_like(x_2d)
    rstd = torch.empty(n_tokens * n_heads, device=x_2d.device, dtype=torch.float32) if write_rstd else None
    block_m = 16
    block_r = max(16, triton.next_power_of_2(rank))
    even_r = rank == block_r
    resolved_split = _select_o_lora_split_h(n_tokens, n_heads, block_m) if split_h is None else split_h
    if resolved_split < 1 or n_heads % resolved_split != 0:
        resolved_split = 1
    if n_tokens == 0:
        h_out = torch.empty((0, rank), device=x_2d.device, dtype=x_2d.dtype)
        return x_2d, g_2d, out, h_out, rstd, n_tokens, n_heads, head_dim
    h_buf = (
        torch.empty((n_tokens, rank), device=x_2d.device, dtype=x_2d.dtype)
        if resolved_split == 1
        else torch.empty((resolved_split, n_tokens, rank), device=x_2d.device, dtype=torch.float32)
    )
    gx = triton.cdiv(n_tokens, block_m)
    rstd_arg = rstd if rstd is not None else x_2d
    dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
    align_or = (
        (x_2d.data_ptr() | g_2d.data_ptr() | a_2d.data_ptr() | out.data_ptr() | h_buf.data_ptr() | rstd_arg.data_ptr())
        & 15
    ) | ((n_tokens | n_heads | hidden | rank) >> 31)
    key = (
        _rms_norm_sigmoid_gate_lora_a_fwd_kernel,
        dev_idx,
        x_2d.dtype,
        g_2d.dtype,
        a_2d.dtype,
        h_buf.dtype,
        rstd_arg.dtype,
        n_heads,
        hidden,
        rank,
        write_rstd,
        even_r,
        resolved_split,
        block_m,
        head_dim,
        block_r,
        rstd_head_major,
    )
    args = (x_2d, g_2d, a_2d, out, h_buf, rstd_arg, n_tokens, n_heads, hidden, rank, 1.0 / head_dim, eps)
    if not try_direct_launch(
        _rms_norm_sigmoid_gate_lora_a_fwd_kernel, gx, resolved_split, 1, key, dev_idx, align_or, args
    ):
        launch_triton_kernel(
            _rms_norm_sigmoid_gate_lora_a_fwd_kernel,
            (gx, resolved_split),
            key,
            dev_idx,
            align_or,
            args,
            {
                "WRITE_RSTD": write_rstd,
                "EVEN_R": even_r,
                "SPLIT_H": resolved_split,
                "BLOCK_M": block_m,
                "BLOCK_D": head_dim,
                "BLOCK_R": block_r,
                "RSTD_HEAD_MAJOR": rstd_head_major,
                "num_warps": 4,
            },
        )
    h_out = h_buf if resolved_split == 1 else h_buf.sum(dim=0).to(x_2d.dtype)
    return x_2d, g_2d, out, h_out, rstd, n_tokens, n_heads, head_dim


def rms_norm_sigmoid_gate_bwd_lora_da(
    grad_gated: torch.Tensor | None,
    x_2d: torch.Tensor,
    g_2d: torch.Tensor,
    rstd: torch.Tensor,
    dh: torch.Tensor | None,
    *,
    n_heads: int,
    head_dim: int,
    write_x: bool,
    write_gate: bool,
    write_da: bool,
    a_param_dtype: torch.dtype,
    rank: int,
    rstd_head_major: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Fused 1-pass backward for ``rms_norm_sigmoid_gate`` + LoRA ``o_proj`` ``dA`` without saving ``gated``."""
    n_tokens, hidden = x_2d.shape
    if not (write_x or write_gate or write_da):
        return None, None, None
    if n_tokens == 0:
        d_x = torch.empty_like(x_2d) if write_x else None
        d_gate = torch.empty_like(g_2d) if write_gate else None
        d_a = torch.zeros((rank, hidden), device=x_2d.device, dtype=a_param_dtype) if write_da else None
        return d_x, d_gate, d_a
    grad_c = (
        grad_gated.reshape(n_tokens, hidden).contiguous()
        if ((write_x or write_gate) and grad_gated is not None)
        else x_2d
    )
    dh_c = dh.reshape(n_tokens, rank).contiguous() if (write_da and dh is not None) else x_2d
    d_x = torch.empty_like(x_2d) if write_x else x_2d
    d_gate = torch.empty_like(g_2d) if write_gate else g_2d
    block_m = 32
    block_r = max(16, triton.next_power_of_2(rank))
    even_r = rank == block_r
    if write_da and head_dim <= 128 and block_r <= 16 and (n_heads % 4 == 0):
        h_pack = 4
    elif write_da and head_dim <= 128 and block_r <= 32 and (n_heads % 2 == 0):
        h_pack = 2
    else:
        h_pack = 1
    num_warps = 8 if h_pack >= 2 else 4
    n_splits = min(16 if h_pack >= 4 else 8, triton.cdiv(n_tokens, block_m))
    toks_per_cta = triton.cdiv(n_tokens, n_splits)
    n_splits = triton.cdiv(n_tokens, toks_per_cta)
    head_groups = n_heads // h_pack
    da_part = torch.empty((n_splits, rank, hidden), device=x_2d.device, dtype=torch.float32) if write_da else x_2d
    dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
    align_or = (
        (
            grad_c.data_ptr()
            | x_2d.data_ptr()
            | g_2d.data_ptr()
            | rstd.data_ptr()
            | dh_c.data_ptr()
            | d_x.data_ptr()
            | d_gate.data_ptr()
            | da_part.data_ptr()
        )
        & 15
    ) | ((n_tokens | n_heads | hidden | rank | toks_per_cta) >> 31)
    key = (
        _rms_norm_sigmoid_gate_bwd_lora_da_kernel,
        dev_idx,
        grad_c.dtype,
        x_2d.dtype,
        g_2d.dtype,
        dh_c.dtype,
        d_x.dtype,
        d_gate.dtype,
        da_part.dtype,
        n_heads,
        hidden,
        rank,
        write_x,
        write_gate,
        write_da,
        even_r,
        block_m,
        head_dim,
        block_r,
        rstd_head_major,
        h_pack,
        num_warps,
    )
    args = (
        grad_c,
        x_2d,
        g_2d,
        rstd,
        dh_c,
        d_x,
        d_gate,
        da_part,
        n_tokens,
        n_heads,
        hidden,
        rank,
        1.0 / head_dim,
        toks_per_cta,
    )
    if not try_direct_launch(
        _rms_norm_sigmoid_gate_bwd_lora_da_kernel, n_splits, head_groups, 1, key, dev_idx, align_or, args
    ):
        launch_triton_kernel(
            _rms_norm_sigmoid_gate_bwd_lora_da_kernel,
            (n_splits, head_groups),
            key,
            dev_idx,
            align_or,
            args,
            {
                "WRITE_X": write_x,
                "WRITE_GATE": write_gate,
                "WRITE_DA": write_da,
                "EVEN_R": even_r,
                "BLOCK_M": block_m,
                "BLOCK_D": head_dim,
                "BLOCK_R": block_r,
                "RSTD_HEAD_MAJOR": rstd_head_major,
                "H_PACK": h_pack,
                "num_warps": num_warps,
            },
        )
    d_a = None
    if write_da:
        if n_splits == 1:
            da_fp32 = da_part[0]
            d_a = da_fp32 if a_param_dtype == torch.float32 else da_fp32.to(a_param_dtype)
        else:
            d_a = reduce_dw_part(da_part.view(n_splits, rank * hidden), a_param_dtype).view(rank, hidden)
    return (d_x if write_x else None), (d_gate if write_gate else None), d_a


class _RMSNormSigmoidGateWithLoRAA(torch.autograd.Function):
    """Fused ``rms_norm_sigmoid_gate`` + detached ``h = out @ a_c.t()`` for ``o_proj`` LoRA in forward; backward matches
    :class:`_RMSNormSigmoidGate` (``_FusedSingleProjLoRA`` computes ``d_a`` and ``d_x`` explicitly)."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, gate_logits: torch.Tensor, a_c: torch.Tensor, eps: float, split_h: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need_rstd = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        x_2d, g_2d, out, h_out, rstd, n_tokens, n_heads, head_dim = _rms_norm_sigmoid_gate_lora_a_fwd_impl(
            x, gate_logits, a_c, eps, write_rstd=need_rstd, split_h=split_h
        )
        ctx.mark_non_differentiable(h_out)
        ctx.save_for_backward(
            x_2d.view(n_tokens * n_heads, head_dim),
            g_2d.view(n_tokens * n_heads, head_dim),
            rstd if rstd is not None else torch.empty(1, device=x_2d.device, dtype=torch.float32),
        )
        ctx.orig_shape = x.shape
        ctx.gate_shape = gate_logits.shape
        return out.view(x.shape), h_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor, _grad_h: torch.Tensor | None):
        d_x, d_gate, _ = _RMSNormSigmoidGate.backward(ctx, grad_out)
        return d_x, d_gate, None, None, None


def _qk_rms_norm_rope_bthd_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    q_scale: float,
    *,
    write_rstd: bool,
):
    batch, seq_len, n_q_heads, head_dim = q.shape
    n_k_heads = k.shape[2]
    half_dim = head_dim // 2
    q_4d, q_stride_t = _prepare_bthd_input(q)
    k_4d, k_stride_t = _prepare_bthd_input(k)
    apply_rope = cos is not None and sin is not None
    # Always allocate contiguous BTHD outputs (torch.empty_like would preserve strided input layout).
    q_out = torch.empty(q.shape, device=q_4d.device, dtype=q_4d.dtype)
    k_out = torch.empty(k.shape, device=k_4d.device, dtype=k_4d.dtype)
    rstd = (
        torch.empty(batch * seq_len * (n_q_heads + n_k_heads), device=q_4d.device, dtype=torch.float32)
        if write_rstd
        else None
    )
    use_nope_fast = (not apply_rope) and head_dim <= 256
    cos_3d = None
    sin_3d = None
    if use_nope_fast:
        n_q_rows = batch * seq_len * n_q_heads
        n_k_rows = batch * seq_len * n_k_heads
        rows_per_cta = _head_tile(head_dim, 32)
        q_grid = triton.cdiv(n_q_rows, rows_per_cta)
        n_ctas = q_grid + triton.cdiv(n_k_rows, rows_per_cta)
        block = triton.next_power_of_2(head_dim)
        even_d = head_dim == block
        if n_ctas > 0:
            rstd_arg = rstd if rstd is not None else q_out
            dev_idx = (q_4d.device.index or 0) if q_4d.is_cuda else -1
            align_or = (
                (q_4d.data_ptr() | k_4d.data_ptr() | q_out.data_ptr() | k_out.data_ptr() | rstd_arg.data_ptr()) & 15
            ) | (
                (n_q_rows | n_k_rows | q_grid | n_ctas | head_dim | n_q_heads | n_k_heads | q_stride_t | k_stride_t)
                >> 31
            )
            key = (
                _qk_rms_norm_nope_bthd_fwd_kernel,
                dev_idx,
                q_4d.dtype,
                k_4d.dtype,
                rstd_arg.dtype,
                n_q_heads,
                n_k_heads,
                head_dim,
                write_rstd,
                even_d,
                rows_per_cta,
                block,
            )
            args = (
                q_4d,
                k_4d,
                q_out,
                k_out,
                rstd_arg,
                n_q_rows,
                n_k_rows,
                q_grid,
                n_ctas,
                n_q_heads,
                n_k_heads,
                q_stride_t,
                k_stride_t,
                head_dim,
                1.0 / head_dim,
                eps,
                q_scale,
            )
            if not try_direct_launch(_qk_rms_norm_nope_bthd_fwd_kernel, n_ctas, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _qk_rms_norm_nope_bthd_fwd_kernel,
                    (n_ctas,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "WRITE_RSTD": write_rstd,
                        "EVEN_D": even_d,
                        "ROWS_PER_CTA": rows_per_cta,
                        "BLOCK": block,
                        "num_warps": 4,
                    },
                )
    else:
        if apply_rope:
            cos_3d = (cos.unsqueeze(0) if cos.ndim == 2 else cos).contiguous()
            sin_3d = (sin.unsqueeze(0) if sin.ndim == 2 else sin).contiguous()
            cos_batch = cos_3d.shape[0]
        else:
            cos_3d = q_out
            sin_3d = q_out
            cos_batch = 1
        n_tokens = batch * seq_len
        n_q_rows = n_tokens * n_q_heads
        n_k_rows = n_tokens * n_k_heads
        h_tile = _head_tile(head_dim, max(n_q_heads, n_k_heads))
        q_ctas = triton.cdiv(n_q_heads, h_tile)
        k_toks_per_cta = h_tile // n_k_heads if (h_tile >= n_k_heads and h_tile % n_k_heads == 0) else 1
        k_ctas = 1 if k_toks_per_cta > 1 else triton.cdiv(n_k_heads, h_tile)
        q_total_ctas = n_tokens * q_ctas
        k_total_ctas = triton.cdiv(n_tokens, k_toks_per_cta) if k_toks_per_cta > 1 else n_tokens * k_ctas
        n_ctas = q_total_ctas + k_total_ctas
        half_block = triton.next_power_of_2(half_dim)
        even_half = half_dim == half_block
        even_q = n_q_heads % h_tile == 0
        num_warps = 4 if half_block <= 512 else 8
        cos_broadcast = cos_batch != batch and batch > 1
        if n_ctas > 0:
            rstd_arg = rstd if rstd is not None else q_out
            dev_idx = (q_4d.device.index or 0) if q_4d.is_cuda else -1
            align_or = (
                (
                    q_4d.data_ptr()
                    | k_4d.data_ptr()
                    | cos_3d.data_ptr()
                    | sin_3d.data_ptr()
                    | q_out.data_ptr()
                    | k_out.data_ptr()
                    | rstd_arg.data_ptr()
                )
                & 15
            ) | (
                (
                    n_ctas
                    | q_total_ctas
                    | n_q_rows
                    | n_k_rows
                    | seq_len
                    | cos_batch
                    | n_q_heads
                    | n_k_heads
                    | q_stride_t
                    | k_stride_t
                    | q_ctas
                    | k_ctas
                    | head_dim
                    | half_dim
                )
                >> 31
            )
            key = (
                _qk_rms_norm_rope_bthd_fwd_kernel,
                dev_idx,
                q_4d.dtype,
                k_4d.dtype,
                cos_3d.dtype,
                rstd_arg.dtype,
                n_q_heads,
                n_k_heads,
                q_ctas,
                k_ctas,
                head_dim,
                half_dim,
                write_rstd,
                apply_rope,
                cos_broadcast,
                even_half,
                even_q,
                k_toks_per_cta,
                h_tile,
                half_block,
                num_warps,
            )
            args = (
                q_4d,
                k_4d,
                cos_3d,
                sin_3d,
                q_out,
                k_out,
                rstd_arg,
                n_ctas,
                q_total_ctas,
                n_q_rows,
                n_k_rows,
                seq_len,
                cos_batch,
                n_q_heads,
                n_k_heads,
                q_stride_t,
                k_stride_t,
                q_ctas,
                k_ctas,
                head_dim,
                half_dim,
                1.0 / head_dim,
                eps,
                q_scale,
            )
            if not try_direct_launch(_qk_rms_norm_rope_bthd_fwd_kernel, n_ctas, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _qk_rms_norm_rope_bthd_fwd_kernel,
                    (n_ctas,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "WRITE_RSTD": write_rstd,
                        "APPLY_ROPE": apply_rope,
                        "COS_BROADCAST": cos_broadcast,
                        "EVEN_HALF": even_half,
                        "EVEN_Q": even_q,
                        "K_TOKS_PER_CTA": k_toks_per_cta,
                        "H_TILE": h_tile,
                        "HALF_BLOCK": half_block,
                        "num_warps": num_warps,
                    },
                )
    return q_4d, k_4d, q_out, k_out, rstd, cos_3d, sin_3d, apply_rope, use_nope_fast


class _ReplayRMSNormSigmoidGate(torch.autograd.Function):
    """Zero-launch Pass-2 replay for :class:`_RMSNormSigmoidGate` reusing Pass-1 ``(out, rstd)``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gate_logits: torch.Tensor,
        saved_out: torch.Tensor,
        saved_rstd: torch.Tensor,
    ) -> torch.Tensor:
        head_dim = x.shape[-1]
        n_rows = x.numel() // head_dim
        if saved_out.shape != x.shape or saved_out.device != x.device:
            raise ValueError(
                f"saved_out shape/device {(saved_out.shape, saved_out.device)} != x {(x.shape, x.device)}"
            )
        if (
            saved_rstd.ndim != 1
            or saved_rstd.numel() != n_rows
            or saved_rstd.dtype != torch.float32
            or saved_rstd.device != x.device
        ):
            raise ValueError(
                f"saved_rstd must be 1-D fp32 length {n_rows} on {x.device}, got "
                f"{(saved_rstd.shape, saved_rstd.dtype, saved_rstd.device)}"
            )
        x_2d = x.reshape(n_rows, head_dim).contiguous()
        g_2d = gate_logits.reshape(n_rows, head_dim).contiguous()
        rstd = saved_rstd.detach().contiguous()
        out = saved_out.detach()
        if out.is_cuda:
            stream = torch.cuda.current_stream(out.device)
            out.record_stream(stream)
            rstd.record_stream(stream)
        ctx.save_for_backward(x_2d, g_2d, rstd)
        ctx.orig_shape = x.shape
        ctx.gate_shape = gate_logits.shape
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        d_x, d_gate, _ = _RMSNormSigmoidGate.backward(ctx, grad_out)
        return d_x, d_gate, None, None


class _ReplayRMSNormSigmoidGateWithLoRAA(torch.autograd.Function):
    """Zero-launch Pass-2 replay for :class:`_RMSNormSigmoidGateWithLoRAA` reusing Pass-1 ``(out, h_out, rstd)``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gate_logits: torch.Tensor,
        saved_out: torch.Tensor,
        saved_h_out: torch.Tensor,
        saved_rstd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_heads = x.shape[-2]
        head_dim = x.shape[-1]
        n_tokens = x.numel() // (n_heads * head_dim)
        x_2d = x.reshape(n_tokens * n_heads, head_dim).contiguous()
        g_2d = gate_logits.reshape(n_tokens * n_heads, head_dim).contiguous()
        h_out = saved_h_out.detach()
        ctx.mark_non_differentiable(h_out)
        ctx.save_for_backward(x_2d, g_2d, saved_rstd.detach())
        ctx.orig_shape = x.shape
        ctx.gate_shape = gate_logits.shape
        out = saved_out.detach()
        return out.view_as(out), h_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor, _grad_h: torch.Tensor | None):
        d_x, d_gate, _ = _RMSNormSigmoidGate.backward(ctx, grad_out)
        return d_x, d_gate, None, None, None


class _ReplayQKRMSNormRopeBTHD(torch.autograd.Function):
    """Zero-launch Pass-2 replay for orthogonal-RoPE/NoPE :class:`_QKRMSNormRopeBTHD` reusing Pass-1
    ``(q_out, k_out, rstd)``."""

    @staticmethod
    def forward(
        ctx,
        q_stub: torch.Tensor,
        k_stub: torch.Tensor,
        saved_q_out: torch.Tensor,
        saved_k_out: torch.Tensor,
        saved_rstd: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        q_scale: float,
        in_place_dqk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q_scale == 0.0:
            raise ValueError("replay_qk_rms_norm_rope_bthd requires non-zero q_scale")
        q_out = saved_q_out.detach().contiguous()
        k_out = saved_k_out.detach().contiguous()
        rstd = saved_rstd.detach().contiguous()
        if q_out.is_cuda:
            stream = torch.cuda.current_stream(q_out.device)
            q_out.record_stream(stream)
            k_out.record_stream(stream)
            rstd.record_stream(stream)
        apply_rope = cos is not None and sin is not None
        use_nope_fast = (not apply_rope) and q_out.shape[-1] <= 256
        if apply_rope and not use_nope_fast:
            cos_3d = (cos.unsqueeze(0) if cos.ndim == 2 else cos).contiguous()
            sin_3d = (sin.unsqueeze(0) if sin.ndim == 2 else sin).contiguous()
            ctx.save_for_backward(q_out, k_out, rstd, cos_3d, sin_3d)
        else:
            ctx.save_for_backward(q_out, k_out, rstd)
        ctx.apply_rope = apply_rope
        ctx.use_nope_fast = use_nope_fast
        ctx.use_out = True
        ctx.q_scale = q_scale
        ctx.in_place_dqk = in_place_dqk
        return q_out.view_as(q_out), k_out.view_as(k_out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        dq, dk, *_ = _QKRMSNormRopeBTHD.backward(ctx, grad_q, grad_k)
        return dq, dk, None, None, None, None, None, None, None


class _QKRMSNormRopeBTHD(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        q_scale: float,
        orthogonal_rope: bool = False,
        rstd_slot: dict | None = None,
        replay_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        in_place_dqk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        apply_rope = cos is not None and sin is not None
        use_out = (not apply_rope or orthogonal_rope) and q_scale != 0.0
        if replay_data is not None and use_out:
            saved_q_out, saved_k_out, saved_rstd = replay_data
            q_out = saved_q_out.detach().contiguous()
            k_out = saved_k_out.detach().contiguous()
            rstd = saved_rstd.detach().contiguous()
            if q_out.is_cuda:
                stream = torch.cuda.current_stream(q_out.device)
                q_out.record_stream(stream)
                k_out.record_stream(stream)
                rstd.record_stream(stream)
            use_nope_fast = (not apply_rope) and q_out.shape[-1] <= 256
            if apply_rope and not use_nope_fast:
                assert cos is not None and sin is not None
                cos_3d = (cos.unsqueeze(0) if cos.ndim == 2 else cos).contiguous()
                sin_3d = (sin.unsqueeze(0) if sin.ndim == 2 else sin).contiguous()
                ctx.save_for_backward(q_out, k_out, rstd, cos_3d, sin_3d)
            else:
                ctx.save_for_backward(q_out, k_out, rstd)
            ctx.apply_rope = apply_rope
            ctx.use_nope_fast = use_nope_fast
            ctx.use_out = True
            ctx.q_scale = q_scale
            ctx.in_place_dqk = in_place_dqk
            return q_out.view_as(q_out), k_out.view_as(k_out)
        q_4d, k_4d, q_out, k_out, rstd, cos_3d, sin_3d, apply_rope, use_nope_fast = _qk_rms_norm_rope_bthd_fwd_impl(
            q, k, cos, sin, eps, q_scale, write_rstd=True
        )
        if rstd_slot is not None and use_out and rstd is not None:
            rstd_slot["qk_out"] = (q_out.detach(), k_out.detach(), rstd.detach())
        q_saved, k_saved = (q_out, k_out) if use_out else (q_4d.contiguous(), k_4d.contiguous())
        if apply_rope and not use_nope_fast:
            ctx.save_for_backward(q_saved, k_saved, rstd, cos_3d, sin_3d)
        else:
            ctx.save_for_backward(q_saved, k_saved, rstd)
        ctx.apply_rope = apply_rope
        ctx.use_nope_fast = use_nope_fast
        ctx.use_out = use_out
        ctx.q_scale = q_scale
        ctx.in_place_dqk = in_place_dqk
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        saved = ctx.saved_tensors
        q_ref, k_ref, rstd = saved[0], saved[1], saved[2]
        batch, seq_len, n_q_heads, head_dim = q_ref.shape
        n_k_heads = k_ref.shape[2]
        write_q = ctx.needs_input_grad[0] and grad_q is not None
        write_k = ctx.needs_input_grad[1] and grad_k is not None
        gq_4d = grad_q.contiguous() if write_q else q_ref
        gk_4d = grad_k.contiguous() if write_k else k_ref
        in_place_dqk = getattr(ctx, "in_place_dqk", False)
        distinct_qk = (not (write_q and write_k)) or (gq_4d.data_ptr() != gk_4d.data_ptr())
        use_ip_q = (
            in_place_dqk
            and write_q
            and distinct_qk
            and gq_4d.dtype == q_ref.dtype
            and gq_4d.shape == q_ref.shape
            and gq_4d.is_contiguous()
            and 0 not in gq_4d.stride()
            and gq_4d.data_ptr() != q_ref.data_ptr()
            and gq_4d.data_ptr() != k_ref.data_ptr()
            and (
                gq_4d._base is None
                or (
                    gq_4d.storage_offset() == 0
                    and gq_4d._base.numel() == gq_4d.numel()
                    and gq_4d._base.nbytes == gq_4d.nbytes
                )
            )
        )
        use_ip_k = (
            in_place_dqk
            and write_k
            and distinct_qk
            and gk_4d.dtype == k_ref.dtype
            and gk_4d.shape == k_ref.shape
            and gk_4d.is_contiguous()
            and 0 not in gk_4d.stride()
            and gk_4d.data_ptr() != k_ref.data_ptr()
            and gk_4d.data_ptr() != q_ref.data_ptr()
            and (
                gk_4d._base is None
                or (
                    gk_4d.storage_offset() == 0
                    and gk_4d._base.numel() == gk_4d.numel()
                    and gk_4d._base.nbytes == gk_4d.nbytes
                )
            )
        )
        dq = gq_4d if use_ip_q else (torch.empty_like(q_ref) if write_q else q_ref)
        dk = gk_4d if use_ip_k else (torch.empty_like(k_ref) if write_k else k_ref)
        if (batch * seq_len) > 0 and (write_q or write_k):
            inv_q_scale = (1.0 / ctx.q_scale) if ctx.q_scale != 0.0 else 0.0
            dev_idx = (q_ref.device.index or 0) if q_ref.is_cuda else -1
            if ctx.use_nope_fast:
                n_q_rows = batch * seq_len * n_q_heads
                n_k_rows = batch * seq_len * n_k_heads
                rows_per_cta = _head_tile(head_dim, 32)
                q_grid = triton.cdiv(n_q_rows, rows_per_cta)
                n_ctas = q_grid + triton.cdiv(n_k_rows, rows_per_cta)
                block = triton.next_power_of_2(head_dim)
                even_d = head_dim == block
                align_or = (
                    (
                        gq_4d.data_ptr()
                        | gk_4d.data_ptr()
                        | q_ref.data_ptr()
                        | k_ref.data_ptr()
                        | rstd.data_ptr()
                        | dq.data_ptr()
                        | dk.data_ptr()
                    )
                    & 15
                ) | ((n_q_rows | n_k_rows | q_grid | n_ctas | head_dim) >> 31)
                key = (
                    _qk_rms_norm_nope_bthd_bwd_kernel,
                    dev_idx,
                    gq_4d.dtype,
                    gk_4d.dtype,
                    q_ref.dtype,
                    k_ref.dtype,
                    head_dim,
                    ctx.use_out,
                    write_q,
                    write_k,
                    even_d,
                    rows_per_cta,
                    block,
                )
                args = (
                    gq_4d,
                    gk_4d,
                    q_ref,
                    k_ref,
                    rstd,
                    dq,
                    dk,
                    n_q_rows,
                    n_k_rows,
                    q_grid,
                    n_ctas,
                    head_dim,
                    1.0 / head_dim,
                    ctx.q_scale,
                    inv_q_scale,
                )
                if not try_direct_launch(
                    _qk_rms_norm_nope_bthd_bwd_kernel, n_ctas, 1, 1, key, dev_idx, align_or, args
                ):
                    launch_triton_kernel(
                        _qk_rms_norm_nope_bthd_bwd_kernel,
                        (n_ctas,),
                        key,
                        dev_idx,
                        align_or,
                        args,
                        {
                            "USE_OUT": ctx.use_out,
                            "WRITE_Q": write_q,
                            "WRITE_K": write_k,
                            "EVEN_D": even_d,
                            "ROWS_PER_CTA": rows_per_cta,
                            "BLOCK": block,
                            "num_warps": 4,
                        },
                    )
            else:
                half_dim = head_dim // 2
                n_tokens = batch * seq_len
                n_q_rows = n_tokens * n_q_heads
                n_k_rows = n_tokens * n_k_heads
                h_tile = _head_tile(head_dim, max(n_q_heads, n_k_heads))
                q_ctas = triton.cdiv(n_q_heads, h_tile)
                k_toks_per_cta = h_tile // n_k_heads if (h_tile >= n_k_heads and h_tile % n_k_heads == 0) else 1
                k_ctas = 1 if k_toks_per_cta > 1 else triton.cdiv(n_k_heads, h_tile)
                q_total_ctas = n_tokens * q_ctas
                k_total_ctas = triton.cdiv(n_tokens, k_toks_per_cta) if k_toks_per_cta > 1 else n_tokens * k_ctas
                n_ctas = q_total_ctas + k_total_ctas
                if ctx.apply_rope:
                    cos_3d, sin_3d = saved[3], saved[4]
                    cos_batch = cos_3d.shape[0]
                else:
                    cos_3d = q_ref
                    sin_3d = q_ref
                    cos_batch = 1
                half_block = triton.next_power_of_2(half_dim)
                even_half = half_dim == half_block
                even_q = n_q_heads % h_tile == 0
                num_warps = 4 if half_block <= 512 else 8
                cos_broadcast = cos_batch != batch and batch > 1
                align_or = (
                    (
                        gq_4d.data_ptr()
                        | gk_4d.data_ptr()
                        | q_ref.data_ptr()
                        | k_ref.data_ptr()
                        | cos_3d.data_ptr()
                        | sin_3d.data_ptr()
                        | rstd.data_ptr()
                        | dq.data_ptr()
                        | dk.data_ptr()
                    )
                    & 15
                ) | (
                    (
                        n_ctas
                        | q_total_ctas
                        | n_q_rows
                        | n_k_rows
                        | seq_len
                        | cos_batch
                        | n_q_heads
                        | n_k_heads
                        | q_ctas
                        | k_ctas
                        | head_dim
                        | half_dim
                    )
                    >> 31
                )
                key = (
                    _qk_rms_norm_rope_bthd_bwd_kernel,
                    dev_idx,
                    gq_4d.dtype,
                    gk_4d.dtype,
                    q_ref.dtype,
                    k_ref.dtype,
                    cos_3d.dtype,
                    n_q_heads,
                    n_k_heads,
                    q_ctas,
                    k_ctas,
                    head_dim,
                    half_dim,
                    ctx.apply_rope,
                    cos_broadcast,
                    ctx.use_out,
                    write_q,
                    write_k,
                    even_half,
                    even_q,
                    k_toks_per_cta,
                    h_tile,
                    half_block,
                    num_warps,
                )
                args = (
                    gq_4d,
                    gk_4d,
                    q_ref,
                    k_ref,
                    cos_3d,
                    sin_3d,
                    rstd,
                    dq,
                    dk,
                    n_ctas,
                    q_total_ctas,
                    n_q_rows,
                    n_k_rows,
                    seq_len,
                    cos_batch,
                    n_q_heads,
                    n_k_heads,
                    q_ctas,
                    k_ctas,
                    head_dim,
                    half_dim,
                    1.0 / head_dim,
                    ctx.q_scale,
                    inv_q_scale,
                )
                if not try_direct_launch(
                    _qk_rms_norm_rope_bthd_bwd_kernel, n_ctas, 1, 1, key, dev_idx, align_or, args
                ):
                    launch_triton_kernel(
                        _qk_rms_norm_rope_bthd_bwd_kernel,
                        (n_ctas,),
                        key,
                        dev_idx,
                        align_or,
                        args,
                        {
                            "APPLY_ROPE": ctx.apply_rope,
                            "COS_BROADCAST": cos_broadcast,
                            "USE_OUT": ctx.use_out,
                            "WRITE_Q": write_q,
                            "WRITE_K": write_k,
                            "EVEN_HALF": even_half,
                            "EVEN_Q": even_q,
                            "K_TOKS_PER_CTA": k_toks_per_cta,
                            "H_TILE": h_tile,
                            "HALF_BLOCK": half_block,
                            "num_warps": num_warps,
                        },
                    )
        return (dq if write_q else None), (dk if write_k else None), *((None,) * (len(ctx.needs_input_grad) - 2))


def _input_scaled_norm_unpermute_bwd_impl(ctx, grad_out: torch.Tensor):
    y_2d, nw_1d, rstd, w_1d, sorted_token_idx = ctx.saved_tensors
    n_src, hidden = y_2d.shape
    if grad_out.stride(-1) != 1:
        grad_out = grad_out.contiguous()
    need_y = ctx.needs_input_grad[0]
    need_nw = ctx.needs_input_grad[1]
    need_sw = ctx.needs_input_grad[2]
    dy_raw = torch.empty_like(y_2d) if need_y else y_2d
    d_sw = torch.empty(n_src if need_sw else 0, device=y_2d.device, dtype=torch.float32)
    d_nw = None
    if n_src == 0:
        if need_nw:
            d_nw = torch.zeros(ctx.weight_shape, device=y_2d.device, dtype=nw_1d.dtype)
        return dy_raw if need_y else None, d_nw, d_sw.to(w_1d.dtype) if need_sw else None
    if need_y or need_sw or need_nw:
        block = triton.next_power_of_2(hidden)
        num_warps = 8 if block >= 2048 else 4
        even_h = hidden == block
        grad_stride = grad_out.stride(0)
        if need_nw:
            grid_x, rows_per_block = _weight_grad_grid(n_src)
            dnw_part = torch.empty((grid_x, hidden), device=y_2d.device, dtype=torch.float32)
        else:
            rows_per_block = _NORM_ROWS_PER_CTA
            grid_x = triton.cdiv(n_src, rows_per_block)
            dnw_part = y_2d
        dev_idx = (y_2d.device.index or 0) if y_2d.is_cuda else -1
        align_or = (
            (
                grad_out.data_ptr()
                | y_2d.data_ptr()
                | nw_1d.data_ptr()
                | rstd.data_ptr()
                | w_1d.data_ptr()
                | sorted_token_idx.data_ptr()
                | dy_raw.data_ptr()
                | (d_sw.data_ptr() if need_sw else 0)
                | dnw_part.data_ptr()
            )
            & 15
        ) | ((n_src | hidden | grad_stride | rows_per_block) >> 31)
        key = (
            _input_scaled_norm_unpermute_bwd_kernel,
            dev_idx,
            grad_out.dtype,
            y_2d.dtype,
            nw_1d.dtype,
            w_1d.dtype,
            sorted_token_idx.dtype,
            dnw_part.dtype,
            hidden,
            need_y,
            need_sw,
            need_nw,
            even_h,
            block,
            num_warps,
        )
        args = (
            grad_out,
            y_2d,
            nw_1d,
            rstd,
            w_1d,
            sorted_token_idx,
            dy_raw,
            d_sw,
            dnw_part,
            n_src,
            hidden,
            1.0 / hidden,
            grad_stride,
            rows_per_block,
        )
        if not try_direct_launch(_input_scaled_norm_unpermute_bwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _input_scaled_norm_unpermute_bwd_kernel,
                (grid_x,),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "WRITE_Y": need_y,
                    "WRITE_SW": need_sw,
                    "WRITE_NW": need_nw,
                    "EVEN_H": even_h,
                    "BLOCK": block,
                    "num_warps": num_warps,
                },
            )
        if need_nw:
            d_nw = reduce_dw_part(dnw_part, nw_1d.dtype).reshape(ctx.weight_shape)
    return dy_raw if need_y else None, d_nw, d_sw.to(w_1d.dtype) if need_sw else None


def _input_scaled_norm_unpermute_fwd_impl(
    y_raw: torch.Tensor,
    norm_weight: torch.Tensor,
    sorted_weights: torch.Tensor,
    inv_map: torch.Tensor,
    eps: float,
    rstd_slot: dict | None = None,
):
    n_src, hidden = y_raw.shape
    n_out, top_k = inv_map.shape
    y_2d = y_raw.contiguous()
    nw_1d = norm_weight.contiguous()
    w_1d = sorted_weights.contiguous()
    inv_2d = inv_map.contiguous()
    out = torch.empty((n_out, hidden), device=y_2d.device, dtype=y_2d.dtype)
    rstd = torch.empty(n_src, device=y_2d.device, dtype=torch.float32)
    if n_out > 0:
        block = triton.next_power_of_2(hidden)
        num_warps = 8 if block >= 2048 else 4
        even_h = hidden == block
        dev_idx = (y_2d.device.index or 0) if y_2d.is_cuda else -1
        align_or = (
            (
                y_2d.data_ptr()
                | nw_1d.data_ptr()
                | w_1d.data_ptr()
                | inv_2d.data_ptr()
                | out.data_ptr()
                | rstd.data_ptr()
            )
            & 15
        ) | (hidden >> 31)
        key = (
            _input_scaled_norm_unpermute_fwd_kernel,
            dev_idx,
            y_2d.dtype,
            nw_1d.dtype,
            w_1d.dtype,
            inv_2d.dtype,
            hidden,
            top_k,
            even_h,
            block,
            num_warps,
        )
        args = (y_2d, nw_1d, w_1d, inv_2d, out, rstd, n_src, hidden, 1.0 / hidden, eps)
        if not try_direct_launch(_input_scaled_norm_unpermute_fwd_kernel, n_out, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _input_scaled_norm_unpermute_fwd_kernel,
                (n_out,),
                key,
                dev_idx,
                align_or,
                args,
                {"TOP_K": top_k, "EVEN_H": even_h, "BLOCK": block, "num_warps": num_warps},
            )
    if rstd_slot is not None:
        rstd._halo_n_out = n_out
        rstd_slot["rstd"] = rstd
    return y_2d, nw_1d, w_1d, out, rstd


class _InputScaledRMSNormWeightedUnpermute(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        y_raw: torch.Tensor,
        norm_weight: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        eps: float,
        rstd_slot: dict | None = None,
    ) -> torch.Tensor:
        y_2d, nw_1d, w_1d, out, rstd = _input_scaled_norm_unpermute_fwd_impl(
            y_raw, norm_weight, sorted_weights, inv_map, eps, rstd_slot
        )
        ctx.save_for_backward(y_2d, nw_1d, rstd, w_1d, sorted_token_idx.contiguous())
        ctx.weight_shape = norm_weight.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dy_raw, d_nw, d_sw = _input_scaled_norm_unpermute_bwd_impl(ctx, grad_out)
        return dy_raw, d_nw, d_sw, None, None, None, None


class _ReplayInputScaledRMSNormWeightedUnpermute(torch.autograd.Function):
    """Zero-launch Pass-2 replay of ``_InputScaledRMSNormWeightedUnpermute`` when ``ReplayCombineFunction`` discards
    the Pass-2 expert output: reuses Pass-1 ``rstd``, returns a 2-byte expanded view matching ``[n_out, hidden]`` for
    PyTorch's autograd shape check, and executes the exact same backward kernel."""

    @staticmethod
    def forward(
        ctx,
        y_raw: torch.Tensor,
        norm_weight: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        rstd: torch.Tensor,
        n_out: int | None = None,
    ) -> torch.Tensor:
        ctx.save_for_backward(
            y_raw.contiguous(),
            norm_weight.contiguous(),
            rstd,
            sorted_weights.contiguous(),
            sorted_token_idx.contiguous(),
        )
        ctx.weight_shape = norm_weight.shape
        rows = getattr(rstd, "_halo_n_out", 0) if n_out is None else n_out
        if rows > 0:
            return y_raw.new_empty(1).expand(rows, y_raw.shape[-1])
        return y_raw.new_empty((0, y_raw.shape[-1]))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dy_raw, d_nw, d_sw = _input_scaled_norm_unpermute_bwd_impl(ctx, grad_out)
        return dy_raw, d_nw, d_sw, None, None, None


def split3_bf16_weight(weight_fp32: torch.Tensor) -> torch.Tensor:
    """Exact 3-way BF16 decomposition ``[w0; w1; w2]`` of an FP32 ``[E, H]`` matrix: ``8 + 8 + 8 = 24`` significand
    bits reproduce every normal IEEE-754 FP32 entry bit-exactly on BF16 Tensor Cores."""
    w0 = weight_fp32.to(torch.bfloat16)
    r1 = weight_fp32 - w0.float()
    w1 = r1.to(torch.bfloat16)
    w2 = (r1 - w1.float()).to(torch.bfloat16)
    return torch.cat((w0, w1, w2), dim=0).contiguous()


def _split3_bwd_dx(grad_logits_fp32: torch.Tensor, w_cat3: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Compute ``grad_logits_fp32 @ W`` via 16-bit BF16 Tensor-Core GEMMs against ``(w0, w1)``."""
    n_experts = grad_logits_fp32.shape[-1]
    w0 = w_cat3[:n_experts]
    w1 = w_cat3[n_experts : 2 * n_experts]
    g0 = grad_logits_fp32.to(torch.bfloat16)
    g1 = (grad_logits_fp32 - g0.float()).to(torch.bfloat16)
    acc = mm_fp32(g0, w0)
    mm_fp32(g1, w0, out=acc)
    mm_fp32(g0, w1, out=acc)
    return acc.to(out_dtype)


def _split3_fp32_linear_fwd_impl(x: torch.Tensor, w_cat3: torch.Tensor, scale: float) -> torch.Tensor:
    x_2d = x.contiguous()
    n_rows = x_2d.shape[0]
    n_experts = w_cat3.shape[0] // 3
    out3 = mm_fp32(x_2d, w_cat3.t())
    out = torch.empty((n_rows, n_experts), device=x_2d.device, dtype=torch.float32)
    if n_rows > 0:
        block = triton.next_power_of_2(n_experts)
        rows_per_cta = 8 if block <= 512 else 1
        dev_idx = (x_2d.device.index or 0) if x_2d.is_cuda else -1
        align_or = ((out3.data_ptr() | out.data_ptr()) & 15) | (n_experts >> 31)
        gx = triton.cdiv(n_rows, rows_per_cta)
        key = (_split3_sum_scale_kernel, dev_idx, out3.dtype, out.dtype, n_experts, rows_per_cta, block)
        args = (out3, out, n_rows, n_experts, scale)
        if not try_direct_launch(_split3_sum_scale_kernel, gx, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _split3_sum_scale_kernel,
                (gx,),
                key,
                dev_idx,
                align_or,
                args,
                {"ROWS_PER_CTA": rows_per_cta, "BLOCK": block},
            )
    return out


class _Split3FP32Linear(torch.autograd.Function):
    """Exact ``F.linear(x.float(), W_fp32) * scale`` for BF16 ``x`` and frozen FP32 ``W`` using BF16 Tensor Cores."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_cat3: torch.Tensor, scale: float) -> torch.Tensor:
        out = _split3_fp32_linear_fwd_impl(x, w_cat3, scale)
        ctx.save_for_backward(w_cat3)
        ctx.scale = scale
        ctx.x_dtype = x.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (w_cat3,) = ctx.saved_tensors
        grad_scaled = grad_out.float() * ctx.scale if ctx.scale != 1.0 else grad_out.float()
        return _split3_bwd_dx(grad_scaled, w_cat3, ctx.x_dtype), None, None


class _ReplayFrozenSigmoidRouter(torch.autograd.Function):
    """Zero-GEMM Pass-2 replay for a frozen sigmoid-routed router: re-normalizes Pass-1 ``raw_topk_scores`` in forward
    and projects sparse ``[T, top_k]`` logit gradients back onto ``flat`` via BF16 Tensor Cores in backward."""

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        w_cat3: torch.Tensor,
        topk_indices: torch.Tensor,
        raw_topk_scores: torch.Tensor,
        output_multiplier: float,
        routed_scaling_factor: float,
        norm_eps: float,
    ) -> torch.Tensor:
        denom = raw_topk_scores.sum(dim=-1, keepdim=True) + norm_eps
        topk_weights = raw_topk_scores / denom
        if routed_scaling_factor != 1.0:
            topk_weights = topk_weights * routed_scaling_factor
        ctx.save_for_backward(w_cat3, topk_indices, raw_topk_scores)
        ctx.output_multiplier = output_multiplier
        ctx.routed_scaling_factor = routed_scaling_factor
        ctx.norm_eps = norm_eps
        ctx.flat_dtype = flat.dtype
        return topk_weights

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_topk_weights: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        w_cat3, topk_indices, s = ctx.saved_tensors
        n_rows, top_k = s.shape
        n_experts = w_cat3.shape[0] // 3
        hidden = w_cat3.shape[1]
        dx = torch.empty((n_rows, hidden), device=s.device, dtype=ctx.flat_dtype)
        if n_rows > 0 and hidden > 0:
            g_2d = grad_topk_weights if grad_topk_weights.stride(-1) == 1 else grad_topk_weights.contiguous()
            g_2d = g_2d.reshape(n_rows, top_k)
            idx_2d = topk_indices.contiguous()
            s_2d = s.contiguous()
            block_h = 2048 if hidden >= 2048 else min(1024, triton.next_power_of_2(hidden))
            num_warps = 8 if block_h >= 2048 else 4
            even_h = (hidden % block_h) == 0
            gy = triton.cdiv(hidden, block_h)
            dev_idx = (s_2d.device.index or 0) if s_2d.is_cuda else -1
            align_or = (
                (g_2d.data_ptr() | idx_2d.data_ptr() | s_2d.data_ptr() | w_cat3.data_ptr() | dx.data_ptr()) & 15
            ) | ((n_experts | hidden) >> 31)
            key = (
                _replay_sigmoid_router_bwd_kernel,
                dev_idx,
                g_2d.dtype,
                idx_2d.dtype,
                s_2d.dtype,
                w_cat3.dtype,
                dx.dtype,
                n_experts,
                hidden,
                top_k,
                even_h,
                block_h,
                num_warps,
            )
            args = (
                g_2d,
                idx_2d,
                s_2d,
                w_cat3,
                dx,
                n_rows,
                n_experts,
                hidden,
                g_2d.stride(0),
                ctx.output_multiplier,
                ctx.routed_scaling_factor,
                ctx.norm_eps,
            )
            if not try_direct_launch(_replay_sigmoid_router_bwd_kernel, n_rows, gy, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _replay_sigmoid_router_bwd_kernel,
                    (n_rows, gy),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {"TOP_K": top_k, "EVEN_H": even_h, "BLOCK_H": block_h, "num_warps": num_warps},
                )
        return dx, None, None, None, None, None, None


@torch.compiler.disable
def split3_fp32_linear(x: torch.Tensor, w_cat3: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Exact BF16 Tensor-Core ``F.linear(x.float(), W_fp32) * scale`` for frozen FP32 router weights."""
    if not torch.is_grad_enabled():
        return _split3_fp32_linear_fwd_impl(x, w_cat3, scale)
    return _Split3FP32Linear.apply(x, w_cat3, scale)


@torch.compiler.disable
def replay_frozen_sigmoid_router(
    flat: torch.Tensor,
    w_cat3: torch.Tensor,
    topk_indices: torch.Tensor,
    raw_topk_scores: torch.Tensor,
    output_multiplier: float,
    routed_scaling_factor: float,
    norm_eps: float,
) -> torch.Tensor:
    """Pass-2 zero-GEMM replay for frozen sigmoid-routed MoE routers."""
    return _ReplayFrozenSigmoidRouter.apply(
        flat, w_cat3, topk_indices, raw_topk_scores, output_multiplier, routed_scaling_factor, norm_eps
    )


def warm_split3_router(num_experts: int, hidden: int, device: torch.device, top_k: int = 8) -> None:
    """Compile the 3-split router reduction and sparse replay backward kernels on one synthetic row (memoized)."""
    if device.type != "cuda" or num_experts > _MULTI_PASS_NORM_BLOCK:
        return
    k = min(top_k, max(1, num_experts))
    key = (num_experts, hidden, device.type, device.index, k)
    if key in _warmed_split3_router:
        return
    x = torch.zeros((1, hidden), device=device, dtype=torch.bfloat16, requires_grad=True)
    w_cat3 = torch.zeros((3 * num_experts, hidden), device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        split3_fp32_linear(x, w_cat3, 1.0)
    idx = torch.zeros((1, k), device=device, dtype=torch.long)
    scores = torch.full((1, k), 0.5, device=device, dtype=torch.float32)
    out = replay_frozen_sigmoid_router(x, w_cat3, idx, scores, 1.0, 1.0, 1e-6)
    torch.autograd.grad(out, (x,), torch.ones_like(out))
    _warmed_split3_router.add(key)


@torch.compiler.disable
def centered_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, rstd_slot: dict | None = None
) -> torch.Tensor:
    """``(x.float() * rsqrt(mean(x^2) + eps) * (1 + weight).float()).to(x.dtype)`` over ``[rows, hidden]``."""
    if not torch.is_grad_enabled():
        _, _, out, rstd = _centered_rms_norm_fwd_impl(x, weight, eps, write_rstd=rstd_slot is not None, centered=True)
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd.detach()
        return out
    return _CenteredRMSNorm.apply(x, weight, eps, rstd_slot)


@torch.compiler.disable
def replay_centered_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, saved_out: torch.Tensor, saved_rstd: torch.Tensor
) -> torch.Tensor:
    """Zero-launch Pass-2 replay for :func:`centered_rms_norm` reusing Pass-1 output and ``rstd``."""
    return _ReplayCenteredRMSNorm.apply(x, weight, saved_out, saved_rstd)


@torch.compiler.disable
def centered_rms_norm_with_res(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, rstd_slot: dict | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Centered RMSNorm returning ``(norm_out, residual_view)`` with fused ``dx + grad_res`` backward."""
    if not torch.is_grad_enabled():
        _, _, out, rstd = _centered_rms_norm_fwd_impl(x, weight, eps, write_rstd=rstd_slot is not None, centered=True)
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd.detach()
        return out, x
    return _CenteredRMSNormWithRes.apply(x, weight, eps, rstd_slot)


@torch.compiler.disable
def replay_centered_rms_norm_with_res(
    x: torch.Tensor, weight: torch.Tensor, saved_out: torch.Tensor, saved_rstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-launch Pass-2 replay for :func:`centered_rms_norm_with_res`."""
    return _ReplayCenteredRMSNormWithRes.apply(x, weight, saved_out, saved_rstd)


@torch.compiler.disable
def replay_centered_rms_norm_from_rstd_with_res(
    x: torch.Tensor, weight: torch.Tensor, saved_rstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduction-free Pass-2 replay for :func:`centered_rms_norm_with_res` using only Pass-1 ``rstd``."""
    return _ReplayCenteredRMSNormFromRstdWithRes.apply(x, weight, saved_rstd)


@torch.compiler.disable
def weighted_rms_norm_with_rstd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    rstd_slot: dict | None = None,
) -> torch.Tensor:
    """Weighted RMSNorm ``(x.float() * rstd * weight.float()).to(x.dtype)`` storing Pass-1 ``rstd`` for replay."""
    hidden = weight.numel()
    x_2d = x.reshape(-1, hidden)
    _, _, out, rstd = _centered_rms_norm_fwd_impl(x_2d, weight, eps, write_rstd=rstd_slot is not None, centered=False)
    if rstd_slot is not None and rstd is not None:
        rstd_slot["rstd"] = rstd
    return out.view(x.shape)


@torch.compiler.disable
def replay_weighted_rms_norm(x: torch.Tensor, weight: torch.Tensor, saved_rstd: torch.Tensor) -> torch.Tensor:
    """Zero-launch Pass-2 replay for weighted ``MuseSparkRMSNorm`` feeding ``ReplayDispatchFunction``."""
    return _ReplayWeightedRMSNorm.apply(x, weight, saved_rstd)


@torch.compiler.disable
def input_scaled_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``rms_norm((x.float() * (1 + weight).float()).to(x.dtype).float(), eps).to(x.dtype)`` over ``[rows, hidden]``."""
    return _InputScaledRMSNorm.apply(x, weight, eps)


@torch.compiler.disable
def residual_gate_mix(
    residual: torch.Tensor,
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    """``(alpha * residual + beta * hidden_states).to(residual.dtype)`` with fp32 ``alpha``/``beta`` from ``gate``."""
    return _ResidualGateMix.apply(residual, hidden_states, gate, temperature, eps)


@torch.compiler.disable
def rms_norm_residual_gate(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    temperature: float,
    gate_eps: float,
    norm_eps: float,
) -> torch.Tensor:
    """Fused weightless RMSNorm on ``x`` followed by fp32-mixed ``MuseSparkResidualGate`` with ``residual``."""
    return _RMSNormResidualGate.apply(residual, x, gate, temperature, gate_eps, norm_eps)


@torch.compiler.disable
def rms_norm_residual_gate_centered_norm(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    pre_weight: torch.Tensor,
    temperature: float,
    gate_eps: float,
    norm1_eps: float,
    norm2_eps: float,
    *,
    stats_slot: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``post_attention_layernorm`` + ``post_attention_residual_gate`` + ``pre_feedforward_layernorm`` returning
    ``(residual_out, normed_out)`` in a single HBM pass for ``hidden <= 8192``."""
    if not torch.is_grad_enabled():
        _, _, _, _, res_out, norm_out, rstd1, rstd2 = _rms_norm_residual_gate_centered_norm_fwd_impl(
            residual,
            x,
            gate,
            pre_weight,
            temperature,
            gate_eps,
            norm1_eps,
            norm2_eps,
            write_rstd=stats_slot is not None,
        )
        if stats_slot is not None and rstd1 is not None and rstd2 is not None:
            stats_slot[0] = (rstd1.detach(), rstd2.detach())
        return res_out, norm_out
    return _RMSNormResidualGateCenteredNorm.apply(
        residual, x, gate, pre_weight, temperature, gate_eps, norm1_eps, norm2_eps
    )


@torch.compiler.disable
def replay_rms_norm_residual_gate_centered_norm(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    pre_weight: torch.Tensor,
    temperature: float,
    gate_eps: float,
    saved_res_out: torch.Tensor,
    saved_norm_out: torch.Tensor,
    rstd1: torch.Tensor,
    rstd2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-launch Pass-2 replay for :func:`rms_norm_residual_gate_centered_norm`."""
    return _ReplayRMSNormResidualGateCenteredNorm.apply(
        residual, x, gate, pre_weight, temperature, gate_eps, saved_res_out, saved_norm_out, rstd1, rstd2
    )


@torch.compiler.disable
def replay_rms_norm_residual_gate_centered_norm_from_rstd(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    pre_weight: torch.Tensor,
    temperature: float,
    gate_eps: float,
    rstd1: torch.Tensor,
    rstd2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduction-free Pass-2 replay for :func:`rms_norm_residual_gate_centered_norm` using Pass-1 ``(rstd1, rstd2)``."""
    return _ReplayRMSNormResidualGateCenteredNormFromRstd.apply(
        residual, x, gate, pre_weight, temperature, gate_eps, rstd1, rstd2
    )


@torch.compiler.disable
def input_scaled_rms_norm_residual_gate(
    residual: torch.Tensor,
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    gate: torch.Tensor,
    temperature: float,
    gate_eps: float,
    norm_eps: float,
    *,
    rstd_slot: dict | None = None,
) -> torch.Tensor:
    """Fused input-scaled RMSNorm on ``x`` followed by fp32-mixed ``MuseSparkResidualGate`` with ``residual``."""
    if not torch.is_grad_enabled():
        _, _, _, _, out, rstd = _input_scaled_rms_norm_residual_gate_fwd_impl(
            residual, x, norm_weight, gate, temperature, gate_eps, norm_eps, write_rstd=rstd_slot is not None
        )
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd
        return out
    return _InputScaledRMSNormResidualGate.apply(
        residual, x, norm_weight, gate, temperature, gate_eps, norm_eps, rstd_slot
    )


@torch.compiler.disable
def replay_input_scaled_rms_norm_residual_gate(
    residual: torch.Tensor,
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    gate: torch.Tensor,
    rstd: torch.Tensor,
    temperature: float,
    gate_eps: float,
) -> torch.Tensor:
    """Zero-launch Pass-2 replay for ``input_scaled_rms_norm_residual_gate`` at a checkpointed layer boundary."""
    return _ReplayInputScaledRMSNormResidualGate.apply(residual, x, norm_weight, gate, rstd, temperature, gate_eps)


@torch.compiler.disable
def rms_norm_sigmoid_gate(
    x: torch.Tensor,
    gate_logits: torch.Tensor,
    eps: float,
    *,
    rstd_slot: dict | None = None,
) -> torch.Tensor:
    """Fused weightless per-head RMSNorm on ``x`` multiplied by ``sigmoid(gate_logits)``; populates ``rstd_slot`` under
    ``no_grad`` for Pass-2 replay."""
    if not torch.is_grad_enabled():
        _, _, out, rstd = _rms_norm_sigmoid_gate_fwd_impl(x, gate_logits, eps)
        if rstd_slot is not None:
            rstd_slot["rstd"] = rstd
        return out.view(x.shape)
    return _RMSNormSigmoidGate.apply(x, gate_logits, eps)


@torch.compiler.disable
def replay_rms_norm_sigmoid_gate(
    x: torch.Tensor,
    gate_logits: torch.Tensor,
    saved_out: torch.Tensor,
    saved_rstd: torch.Tensor,
) -> torch.Tensor:
    """Zero-launch Pass-2 replay for ``rms_norm_sigmoid_gate``."""
    return _ReplayRMSNormSigmoidGate.apply(x, gate_logits, saved_out, saved_rstd)


@torch.compiler.disable
def rms_norm_sigmoid_gate_lora_a(
    x: torch.Tensor,
    gate_logits: torch.Tensor,
    a_c: torch.Tensor,
    eps: float,
    *,
    split_h: int | None = None,
    rstd_slot: dict | None = None,
    rstd_head_major: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused weightless per-head RMSNorm + sigmoid gate + detached ``h = out @ a_c.t()`` for ``o_proj`` LoRA."""
    if not torch.is_grad_enabled():
        _, _, out, h_out, rstd, _, _, _ = _rms_norm_sigmoid_gate_lora_a_fwd_impl(
            x,
            gate_logits,
            a_c,
            eps,
            write_rstd=rstd_slot is not None,
            split_h=split_h,
            rstd_head_major=rstd_head_major,
        )
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd
        return out.view(x.shape), h_out
    if rstd_head_major:
        raise ValueError("rms_norm_sigmoid_gate_lora_a(rstd_head_major=True) is only supported under torch.no_grad()")
    return _RMSNormSigmoidGateWithLoRAA.apply(x, gate_logits, a_c, eps, split_h)


@torch.compiler.disable
def replay_rms_norm_sigmoid_gate_lora_a(
    x: torch.Tensor,
    gate_logits: torch.Tensor,
    saved_out: torch.Tensor,
    saved_h_out: torch.Tensor,
    saved_rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-launch Pass-2 replay for ``rms_norm_sigmoid_gate_lora_a``."""
    return _ReplayRMSNormSigmoidGateWithLoRAA.apply(x, gate_logits, saved_out, saved_h_out, saved_rstd)


@torch.compiler.disable
def qk_rms_norm_rope_bthd(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    q_scale: float = 1.0,
    *,
    orthogonal_rope: bool = False,
    rstd_slot: dict | None = None,
    replay_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    in_place_dqk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q+K weightless RMSNorm, ``q_scale`` multiply on Q, and optional concatenated-halves RoPE in contiguous
    ``[B, T, H, D]`` layout. When ``orthogonal_rope=True`` (standard duplicated-halves RoPE), saves ``(q_out, k_out)``
    already held by FlashAttention instead of ``(q, k)``, cutting Pass-2 activation memory."""
    if not torch.is_grad_enabled():
        _, _, q_out, k_out, rstd, _, _, _, _ = _qk_rms_norm_rope_bthd_fwd_impl(
            q, k, cos, sin, eps, q_scale, write_rstd=rstd_slot is not None
        )
        if rstd_slot is not None and rstd is not None:
            rstd_slot["rstd"] = rstd
            if (cos is None or sin is None or orthogonal_rope) and q_scale != 0.0:
                rstd_slot["qk_out"] = (q_out.detach(), k_out.detach(), rstd.detach())
        return q_out, k_out
    return _QKRMSNormRopeBTHD.apply(
        q, k, cos, sin, eps, q_scale, orthogonal_rope, rstd_slot, replay_data, in_place_dqk
    )


@torch.compiler.disable
def replay_qk_rms_norm_rope_bthd(
    q_stub: torch.Tensor,
    k_stub: torch.Tensor,
    saved_q_out: torch.Tensor,
    saved_k_out: torch.Tensor,
    saved_rstd: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    q_scale: float = 1.0,
    *,
    in_place_dqk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-launch Pass-2 replay for orthogonal-RoPE/NoPE ``qk_rms_norm_rope_bthd``."""
    return _ReplayQKRMSNormRopeBTHD.apply(
        q_stub, k_stub, saved_q_out, saved_k_out, saved_rstd, cos, sin, q_scale, in_place_dqk
    )


@torch.compiler.disable
def input_scaled_rms_norm_weighted_unpermute(
    y_raw: torch.Tensor,
    norm_weight: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    eps: float,
    *,
    rstd_slot: dict | None = None,
) -> torch.Tensor:
    """Fused ``MuseSparkTextInputScaledRMSNorm`` + ``MoEWeightedUnpermute``: avoids materializing ``[n_src, H]``
    ``expert_out`` in HBM in both forward and backward."""
    if not torch.is_grad_enabled():
        return _input_scaled_norm_unpermute_fwd_impl(y_raw, norm_weight, sorted_weights, inv_map, eps, rstd_slot)[3]
    return _InputScaledRMSNormWeightedUnpermute.apply(
        y_raw, norm_weight, sorted_weights, sorted_token_idx, inv_map, eps, rstd_slot
    )


@torch.compiler.disable
def replay_input_scaled_rms_norm_weighted_unpermute(
    y_raw: torch.Tensor,
    norm_weight: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    rstd: torch.Tensor,
    n_out: int | None = None,
) -> torch.Tensor:
    """Pass-2 zero-launch replay for ``input_scaled_rms_norm_weighted_unpermute`` under ``ReplayCombineFunction``."""
    return _ReplayInputScaledRMSNormWeightedUnpermute.apply(
        y_raw, norm_weight, sorted_weights, sorted_token_idx, rstd, n_out
    )


def warm_post_expert_unpermute(
    hidden: int, top_k: int, device: torch.device, dtype: torch.dtype, weight_dtype: torch.dtype, eps: float
) -> None:
    """Compile fused ``post_expert_norm`` + ``MoEWeightedUnpermute`` forward and backward for ``(hidden, top_k)``
    (memoized per process so multi-layer MoEs compile once)."""
    if hidden > MAX_FUSED_POST_EXPERT_HIDDEN or device.type != "cuda":
        return
    key = (hidden, top_k, device.type, device.index, dtype, weight_dtype)
    if key in _warmed_post_expert_unpermute:
        return
    y_raw = torch.zeros((top_k, hidden), device=device, dtype=dtype, requires_grad=True)
    nw = torch.zeros(hidden, device=device, dtype=weight_dtype)
    sw = torch.zeros(top_k, device=device, dtype=dtype, requires_grad=True)
    tok_idx = torch.zeros(top_k, device=device, dtype=torch.long)
    inv_map = torch.arange(top_k, device=device, dtype=torch.long).unsqueeze(0)
    out = input_scaled_rms_norm_weighted_unpermute(y_raw, nw, sw, tok_idx, inv_map, eps)
    torch.autograd.grad(out, (y_raw, sw), torch.ones_like(out))
    # Also warm WRITE_SW=False (e.g. expert-only LoRA with frozen router) and WRITE_NW=True (Full-SFT) before DeepEP.
    out_frozen_sw = input_scaled_rms_norm_weighted_unpermute(y_raw, nw, sw.detach(), tok_idx, inv_map, eps)
    torch.autograd.grad(out_frozen_sw, (y_raw,), torch.ones_like(out_frozen_sw))
    nw_train = torch.zeros(hidden, device=device, dtype=weight_dtype, requires_grad=True)
    out_train = input_scaled_rms_norm_weighted_unpermute(y_raw, nw_train, sw, tok_idx, inv_map, eps)
    torch.autograd.grad(out_train, (y_raw, nw_train, sw), torch.ones_like(out_train))
    _warmed_post_expert_unpermute.add(key)


def _resolve_rope_warmup_batches(
    max_batch_size: int | None,
    min_batch_size: int | None,
    per_row_position_ids: bool | None,
) -> tuple[int, ...]:
    if max_batch_size == 1 or per_row_position_ids is True:
        return (1,)
    if min_batch_size is not None and min_batch_size > 1 and per_row_position_ids is not True:
        return (2,)
    return (1, 2)


def build_centered_norm_warmup_units(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    centered_layouts: set[tuple[int, float]] | frozenset[tuple[int, float]],
    *,
    warm_trainable: bool = True,
    warm_frozen: bool = True,
    warm_no_grad: bool = True,
) -> list[Callable[[], None]]:
    """Build atomic 1-kernel forward/backward warm-up units for ``centered_rms_norm``."""
    units: list[Callable[[], None]] = []
    raw_centered_bwd = inspect.unwrap(_CenteredRMSNorm.backward)
    for hidden, eps in sorted(centered_layouts):
        if warm_trainable or warm_frozen:

            def _warm_centered_fwd(h=hidden, e=eps):
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                with torch.no_grad():
                    _centered_rms_norm_fwd_impl(x, w, e, write_rstd=True)

            _warm_centered_fwd._halo_warmup_weight = 5
            units.append(_warm_centered_fwd)
        if warm_trainable:

            def _warm_centered_bwd_train(h=hidden, _bwd=raw_centered_bwd):
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                rstd = torch.ones(1, device=device, dtype=torch.float32)
                g = torch.ones(1, h, device=device, dtype=dtype)
                ctx = SimpleNamespace(
                    saved_tensors=(x, w, rstd), weight_shape=(h,), needs_input_grad=(True, True, False)
                )
                with torch.no_grad():
                    _bwd(ctx, g)
                    _rms_norm_bwd_impl(x, w, rstd, g, (h,), need_x=True, need_w=True, centered=True, grad_res=g)

            _warm_centered_bwd_train._halo_warmup_weight = 7
            units.append(_warm_centered_bwd_train)
        if warm_frozen:

            def _warm_centered_bwd_frozen(h=hidden, _bwd=raw_centered_bwd):
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                rstd = torch.ones(1, device=device, dtype=torch.float32)
                g = torch.ones(1, h, device=device, dtype=dtype)
                ctx = SimpleNamespace(
                    saved_tensors=(x, w, rstd), weight_shape=(h,), needs_input_grad=(True, False, False)
                )
                with torch.no_grad():
                    _bwd(ctx, g)
                    _rms_norm_bwd_impl(x, w, rstd, g, (h,), need_x=True, need_w=False, centered=True, grad_res=g)

            _warm_centered_bwd_frozen._halo_warmup_weight = 6
            units.append(_warm_centered_bwd_frozen)
        if warm_trainable or warm_frozen:

            def _warm_centered_rstd_scale(h=hidden):
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                rstd = torch.ones(1, device=device, dtype=torch.float32)
                with torch.no_grad():
                    _centered_rms_norm_scale_with_rstd_impl(x, w, rstd, centered=True)

            _warm_centered_rstd_scale._halo_warmup_weight = 3
            units.append(_warm_centered_rstd_scale)
        if warm_no_grad:

            def _warm_centered_ng(h=hidden, e=eps):
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                with torch.no_grad():
                    centered_rms_norm(x, w, e)

            _warm_centered_ng._halo_warmup_weight = 4
            units.append(_warm_centered_ng)
    return units


def build_qk_rope_warmup_units(
    device: torch.device,
    dtype: torch.dtype,
    attn_head_layouts: set[tuple[int, int, int, float]] | frozenset[tuple[int, int, int, float]],
    *,
    warm_no_grad: bool = True,
    max_batch_size: int | None = None,
    min_batch_size: int | None = None,
    per_row_position_ids: bool | None = None,
) -> list[Callable[[], None]]:
    """Build atomic 1-kernel forward/backward warm-up units for ``qk_rms_norm_rope_bthd`` (RoPE and NoPE)."""
    units: list[Callable[[], None]] = []
    raw_qk_bwd = inspect.unwrap(_QKRMSNormRopeBTHD.backward)
    rope_batches = _resolve_rope_warmup_batches(max_batch_size, min_batch_size, per_row_position_ids)
    for n_q_heads, n_k_heads, head_dim, eps in sorted(attn_head_layouts):
        for batch in rope_batches:

            def _warm_qk_rope_fwd(b=batch, nq=n_q_heads, nk=n_k_heads, hd=head_dim, e=eps):
                cos = torch.ones(1, 1, hd, device=device, dtype=dtype)
                sin = torch.zeros(1, 1, hd, device=device, dtype=dtype)
                q = torch.zeros(b, 1, nq, hd, device=device, dtype=dtype)
                k = torch.zeros(b, 1, nk, hd, device=device, dtype=dtype)
                with torch.no_grad():
                    _qk_rms_norm_rope_bthd_fwd_impl(q, k, cos, sin, e, 1.0, write_rstd=True)

            def _warm_qk_rope_bwd(b=batch, nq=n_q_heads, nk=n_k_heads, hd=head_dim, _bwd=raw_qk_bwd):
                cos = torch.ones(1, 1, hd, device=device, dtype=dtype)
                sin = torch.zeros(1, 1, hd, device=device, dtype=dtype)
                q = torch.zeros(b, 1, nq, hd, device=device, dtype=dtype)
                k = torch.zeros(b, 1, nk, hd, device=device, dtype=dtype)
                rstd = torch.ones(b * (nq + nk), device=device, dtype=torch.float32)
                ctx = SimpleNamespace(
                    saved_tensors=(q, k, rstd, cos, sin),
                    needs_input_grad=(True, True, False, False, False, False, False),
                    apply_rope=True,
                    use_nope_fast=False,
                    use_out=True,
                    q_scale=1.0,
                )
                with torch.no_grad():
                    _bwd(ctx, q, k)

            _warm_qk_rope_fwd._halo_warmup_weight = 8
            _warm_qk_rope_bwd._halo_warmup_weight = 10
            units.extend((_warm_qk_rope_fwd, _warm_qk_rope_bwd))
            if warm_no_grad:

                def _warm_qk_rope_b_ng(b=batch, nq=n_q_heads, nk=n_k_heads, hd=head_dim, e=eps):
                    cos = torch.ones(1, 1, hd, device=device, dtype=dtype)
                    sin = torch.zeros(1, 1, hd, device=device, dtype=dtype)
                    q = torch.zeros(b, 1, nq, hd, device=device, dtype=dtype)
                    k = torch.zeros(b, 1, nk, hd, device=device, dtype=dtype)
                    with torch.no_grad():
                        qk_rms_norm_rope_bthd(q, k, cos, sin, e, 1.0, orthogonal_rope=True)

                _warm_qk_rope_b_ng._halo_warmup_weight = 6
                units.append(_warm_qk_rope_b_ng)

        def _warm_qk_nope_fwd(nq=n_q_heads, nk=n_k_heads, hd=head_dim, e=eps):
            q = torch.zeros(1, 1, nq, hd, device=device, dtype=dtype)
            k = torch.zeros(1, 1, nk, hd, device=device, dtype=dtype)
            with torch.no_grad():
                _qk_rms_norm_rope_bthd_fwd_impl(q, k, None, None, e, 1.0, write_rstd=True)

        def _warm_qk_nope_bwd(nq=n_q_heads, nk=n_k_heads, hd=head_dim, _bwd=raw_qk_bwd):
            q = torch.zeros(1, 1, nq, hd, device=device, dtype=dtype)
            k = torch.zeros(1, 1, nk, hd, device=device, dtype=dtype)
            rstd = torch.ones(nq + nk, device=device, dtype=torch.float32)
            ctx = SimpleNamespace(
                saved_tensors=(q, k, rstd),
                needs_input_grad=(True, True, False, False, False, False, False),
                apply_rope=False,
                use_nope_fast=(hd <= 256),
                use_out=True,
                q_scale=1.0,
            )
            with torch.no_grad():
                _bwd(ctx, q, k)

        _warm_qk_nope_fwd._halo_warmup_weight = 7
        _warm_qk_nope_bwd._halo_warmup_weight = 9
        units.extend((_warm_qk_nope_fwd, _warm_qk_nope_bwd))
        if warm_no_grad:

            def _warm_qk_nope_ng(nq=n_q_heads, nk=n_k_heads, hd=head_dim, e=eps):
                q = torch.zeros(1, 1, nq, hd, device=device, dtype=dtype)
                k = torch.zeros(1, 1, nk, hd, device=device, dtype=dtype)
                with torch.no_grad():
                    qk_rms_norm_rope_bthd(q, k, None, None, e, 1.0)

            _warm_qk_nope_ng._halo_warmup_weight = 5
            units.append(_warm_qk_nope_ng)
    return units


def build_muse_spark_warmup_units(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    centered_layouts: set[tuple[int, float]],
    input_scaled_layouts: set[tuple[int, float]],
    residual_layouts: set[tuple[int, float, float]],
    fused_attn_res_layouts: set[tuple[int, float, float, float]] = frozenset(),
    fused_ffn_res_layouts: set[tuple[int, float, float, float]] = frozenset(),
    attn_head_layouts: set[tuple[int, int, int, float]] = frozenset(),
    fused_attn_res_pre_ffn_layouts: set[tuple[int, float, float, float, float]] = frozenset(),
    *,
    weighted_layouts: set[tuple[int, float]] | frozenset[tuple[int, float]] = frozenset(),
    ep_unpermute_layouts: set[tuple] | frozenset[tuple] = frozenset(),
    ep_router_layouts: set[tuple[int, int, int]] | frozenset[tuple[int, int, int]] = frozenset(),
    warm_trainable: bool = True,
    warm_frozen: bool = True,
    warm_frozen_res: bool = True,
    warm_no_grad: bool = True,
    warm_ffn_res_plain_ng: bool = True,
    warm_frozen_sw: bool = True,
    lora_rank: int = 32,
    max_seq_len: int | None = None,
    max_batch_size: int | None = None,
    min_batch_size: int | None = None,
    per_row_position_ids: bool | None = None,
) -> list[Callable[[], None]]:
    """Build atomic 1-kernel Muse Spark Triton warm-up units so callers can pool and rank-rotate them across modules."""
    units: list[Callable[[], None]] = []
    raw_attn_pre_ffn_bwd = inspect.unwrap(_RMSNormResidualGateCenteredNorm.backward)
    raw_o_gate_bwd = inspect.unwrap(_RMSNormSigmoidGate.backward)

    units.extend(
        build_centered_norm_warmup_units(
            device,
            dtype,
            weight_dtype,
            centered_layouts,
            warm_trainable=warm_trainable,
            warm_frozen=warm_frozen,
            warm_no_grad=warm_no_grad,
        )
    )

    for hidden, eps in sorted(weighted_layouts):

        def _warm_weighted_fwd(h=hidden, e=eps):
            x = torch.zeros(1, h, device=device, dtype=dtype)
            w = torch.zeros(h, device=device, dtype=weight_dtype)
            with torch.no_grad():
                weighted_rms_norm_with_rstd(x, w, e, rstd_slot={})

        _warm_weighted_fwd._halo_warmup_weight = 4
        units.append(_warm_weighted_fwd)
        if warm_frozen:

            def _warm_weighted_replay_bwd(h=hidden):
                x = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                rstd = torch.ones(1, device=device, dtype=torch.float32)
                out = replay_weighted_rms_norm(x, w, rstd)
                torch.autograd.grad(out, (x,), torch.ones_like(out))

            _warm_weighted_replay_bwd._halo_warmup_weight = 4
            units.append(_warm_weighted_replay_bwd)
        if warm_trainable:

            def _warm_weighted_replay_bwd_train(h=hidden):
                x = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                w = torch.zeros(h, device=device, dtype=weight_dtype, requires_grad=True)
                rstd = torch.ones(1, device=device, dtype=torch.float32)
                out = replay_weighted_rms_norm(x, w, rstd)
                torch.autograd.grad(out, (x, w), torch.ones_like(out))

            _warm_weighted_replay_bwd_train._halo_warmup_weight = 4
            units.append(_warm_weighted_replay_bwd_train)

    for hidden, eps in sorted(input_scaled_layouts):
        if warm_trainable:

            def _warm_in_scaled_train(h=hidden, e=eps):
                x = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                w = torch.zeros(h, device=device, dtype=weight_dtype, requires_grad=True)
                out = input_scaled_rms_norm(x, w, e)
                torch.autograd.grad(out, (x, w), torch.ones_like(out))

            _warm_in_scaled_train._halo_warmup_weight = 6
            units.append(_warm_in_scaled_train)
        if warm_frozen:

            def _warm_in_scaled_frozen(h=hidden, e=eps):
                x = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                out = input_scaled_rms_norm(x, w, e)
                torch.autograd.grad(out, (x,), torch.ones_like(out))

            _warm_in_scaled_frozen._halo_warmup_weight = 5
            units.append(_warm_in_scaled_frozen)

    for hidden, temperature, eps in sorted(residual_layouts):
        if warm_trainable:

            def _warm_residual_train(h=hidden, temp=temperature, e=eps):
                res = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                hid = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                gate = torch.zeros(h, device=device, dtype=weight_dtype, requires_grad=True)
                out = residual_gate_mix(res, hid, gate, temp, e)
                torch.autograd.grad(out, (res, hid, gate), torch.ones_like(out))

            _warm_residual_train._halo_warmup_weight = 5
            units.append(_warm_residual_train)
        if warm_frozen:

            def _warm_residual_frozen_g(h=hidden, temp=temperature, e=eps):
                res = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                hid = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                out = residual_gate_mix(res, hid, gate, temp, e)
                torch.autograd.grad(out, (res, hid), torch.ones_like(out))

            def _warm_residual_frozen_res(h=hidden, temp=temperature, e=eps):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                hid = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                out = residual_gate_mix(res, hid, gate, temp, e)
                torch.autograd.grad(out, (hid,), torch.ones_like(out))

            _warm_residual_frozen_g._halo_warmup_weight = 5
            _warm_residual_frozen_res._halo_warmup_weight = 5
            units.extend((_warm_residual_frozen_g, _warm_residual_frozen_res))

    for hidden, temperature, gate_eps, norm_eps in sorted(fused_attn_res_layouts):
        if warm_trainable:

            def _warm_attn_res_train(h=hidden, temp=temperature, ge=gate_eps, ne=norm_eps):
                res = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                x = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                gate = torch.zeros(h, device=device, dtype=weight_dtype, requires_grad=True)
                out = rms_norm_residual_gate(res, x, gate, temp, ge, ne)
                torch.autograd.grad(out, (res, x, gate), torch.ones_like(out))

            _warm_attn_res_train._halo_warmup_weight = 7
            units.append(_warm_attn_res_train)
        if warm_frozen:

            def _warm_attn_res_fg(h=hidden, temp=temperature, ge=gate_eps, ne=norm_eps):
                res = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                x = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                out = rms_norm_residual_gate(res, x, gate, temp, ge, ne)
                torch.autograd.grad(out, (res, x), torch.ones_like(out))

            def _warm_attn_res_fres(h=hidden, temp=temperature, ge=gate_eps, ne=norm_eps):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype, requires_grad=True)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                out = rms_norm_residual_gate(res, x, gate, temp, ge, ne)
                torch.autograd.grad(out, (x,), torch.ones_like(out))

            _warm_attn_res_fg._halo_warmup_weight = 7
            _warm_attn_res_fres._halo_warmup_weight = 7
            units.extend((_warm_attn_res_fg, _warm_attn_res_fres))

    for hidden, temperature, gate_eps, norm1_eps, norm2_eps in sorted(fused_attn_res_pre_ffn_layouts):
        if hidden > MAX_SINGLE_PASS_NORM:
            continue
        if warm_trainable or warm_frozen:

            def _warm_attn_res_pre_ffn_fwd(h=hidden, temp=temperature, ge=gate_eps, n1=norm1_eps, n2=norm2_eps):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                pw = torch.zeros(h, device=device, dtype=weight_dtype)
                with torch.no_grad():
                    _rms_norm_residual_gate_centered_norm_fwd_impl(res, x, gate, pw, temp, ge, n1, n2, write_rstd=True)

            _warm_attn_res_pre_ffn_fwd._halo_warmup_weight = 8
            units.append(_warm_attn_res_pre_ffn_fwd)
        if warm_trainable or warm_frozen:

            def _warm_attn_res_pre_ffn_bwd_rx(h=hidden, temp=temperature, ge=gate_eps, _bwd=raw_attn_pre_ffn_bwd):
                res_out = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                rstd1 = torch.ones(1, device=device, dtype=torch.float32)
                rstd2 = torch.ones(1, device=device, dtype=torch.float32)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                pw = torch.zeros(h, device=device, dtype=weight_dtype)
                g = torch.ones(1, h, device=device, dtype=dtype)
                ctx = SimpleNamespace(
                    saved_tensors=(res_out, x, rstd1, rstd2, gate, pw),
                    needs_input_grad=(True, True, False, False, False, False, False, False),
                    gate_shape=(h,),
                    pre_weight_shape=(h,),
                    temperature=temp,
                    gate_eps=ge,
                    res_dtype=dtype,
                )
                with torch.no_grad():
                    _bwd(ctx, g, g)

            _warm_attn_res_pre_ffn_bwd_rx._halo_warmup_weight = 9
            units.append(_warm_attn_res_pre_ffn_bwd_rx)
        if warm_trainable:

            def _warm_attn_res_pre_ffn_bwd_train(h=hidden, temp=temperature, ge=gate_eps, _bwd=raw_attn_pre_ffn_bwd):
                res_out = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                rstd1 = torch.ones(1, device=device, dtype=torch.float32)
                rstd2 = torch.ones(1, device=device, dtype=torch.float32)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                pw = torch.zeros(h, device=device, dtype=weight_dtype)
                g = torch.ones(1, h, device=device, dtype=dtype)
                ctx = SimpleNamespace(
                    saved_tensors=(res_out, x, rstd1, rstd2, gate, pw, res_out),
                    needs_input_grad=(True, True, True, True, False, False, False, False),
                    gate_shape=(h,),
                    pre_weight_shape=(h,),
                    temperature=temp,
                    gate_eps=ge,
                    res_dtype=dtype,
                )
                with torch.no_grad():
                    _bwd(ctx, g, g)

            _warm_attn_res_pre_ffn_bwd_train._halo_warmup_weight = 9
            units.append(_warm_attn_res_pre_ffn_bwd_train)
        if warm_frozen and warm_frozen_res:

            def _warm_attn_res_pre_ffn_bwd_x(h=hidden, temp=temperature, ge=gate_eps, _bwd=raw_attn_pre_ffn_bwd):
                res_out = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                rstd1 = torch.ones(1, device=device, dtype=torch.float32)
                rstd2 = torch.ones(1, device=device, dtype=torch.float32)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                pw = torch.zeros(h, device=device, dtype=weight_dtype)
                g = torch.ones(1, h, device=device, dtype=dtype)
                ctx = SimpleNamespace(
                    saved_tensors=(res_out, x, rstd1, rstd2, gate, pw),
                    needs_input_grad=(False, True, False, False, False, False, False, False),
                    gate_shape=(h,),
                    pre_weight_shape=(h,),
                    temperature=temp,
                    gate_eps=ge,
                    res_dtype=dtype,
                )
                with torch.no_grad():
                    _bwd(ctx, g, g)

            _warm_attn_res_pre_ffn_bwd_x._halo_warmup_weight = 9
            units.append(_warm_attn_res_pre_ffn_bwd_x)
        if warm_no_grad:

            def _warm_attn_res_pre_ffn_ng(h=hidden, temp=temperature, ge=gate_eps, n1=norm1_eps, n2=norm2_eps):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                pw = torch.zeros(h, device=device, dtype=weight_dtype)
                with torch.no_grad():
                    rms_norm_residual_gate_centered_norm(res, x, gate, pw, temp, ge, n1, n2)

            _warm_attn_res_pre_ffn_ng._halo_warmup_weight = 6
            units.append(_warm_attn_res_pre_ffn_ng)
        if warm_trainable or warm_frozen:

            def _warm_attn_res_pre_ffn_rstd(h=hidden, temp=temperature, ge=gate_eps):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                pw = torch.zeros(h, device=device, dtype=weight_dtype)
                r1 = torch.ones(1, device=device, dtype=torch.float32)
                r2 = torch.ones(1, device=device, dtype=torch.float32)
                with torch.no_grad():
                    replay_rms_norm_residual_gate_centered_norm_from_rstd(res, x, gate, pw, temp, ge, r1, r2)

            _warm_attn_res_pre_ffn_rstd._halo_warmup_weight = 4
            units.append(_warm_attn_res_pre_ffn_rstd)

    for hidden, temperature, gate_eps, norm_eps in sorted(fused_ffn_res_layouts):
        if warm_trainable or warm_frozen:

            def _warm_ffn_res_fwd(h=hidden, temp=temperature, ge=gate_eps, ne=norm_eps):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                with torch.no_grad():
                    _input_scaled_rms_norm_residual_gate_fwd_impl(res, x, w, gate, temp, ge, ne, write_rstd=True)

            def _warm_ffn_res_bwd_rx(h=hidden, temp=temperature, ge=gate_eps):
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                rstd = torch.ones(1, device=device, dtype=torch.float32)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                g = torch.ones(1, h, device=device, dtype=dtype)
                ctx = SimpleNamespace(
                    saved_tensors=(x, w, rstd, gate),
                    needs_input_grad=(True, True, False, False),
                    weight_shape=(h,),
                    gate_shape=(h,),
                    temperature=temp,
                    gate_eps=ge,
                    res_dtype=dtype,
                )
                with torch.no_grad():
                    _input_scaled_rms_norm_residual_gate_bwd_impl(ctx, g)

            _warm_ffn_res_fwd._halo_warmup_weight = 7
            _warm_ffn_res_bwd_rx._halo_warmup_weight = 8
            units.extend((_warm_ffn_res_fwd, _warm_ffn_res_bwd_rx))
        if warm_trainable:

            def _warm_ffn_res_bwd_train(h=hidden, temp=temperature, ge=gate_eps):
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                rstd = torch.ones(1, device=device, dtype=torch.float32)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                g = torch.ones(1, h, device=device, dtype=dtype)
                ctx = SimpleNamespace(
                    saved_tensors=(x, w, rstd, gate, x),
                    needs_input_grad=(True, True, True, True),
                    weight_shape=(h,),
                    gate_shape=(h,),
                    temperature=temp,
                    gate_eps=ge,
                    res_dtype=dtype,
                )
                with torch.no_grad():
                    _input_scaled_rms_norm_residual_gate_bwd_impl(ctx, g)

            _warm_ffn_res_bwd_train._halo_warmup_weight = 8
            units.append(_warm_ffn_res_bwd_train)
        if warm_frozen and warm_frozen_res:

            def _warm_ffn_res_bwd_x(h=hidden, temp=temperature, ge=gate_eps):
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                rstd = torch.ones(1, device=device, dtype=torch.float32)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                g = torch.ones(1, h, device=device, dtype=dtype)
                ctx = SimpleNamespace(
                    saved_tensors=(x, w, rstd, gate),
                    needs_input_grad=(False, True, False, False),
                    weight_shape=(h,),
                    gate_shape=(h,),
                    temperature=temp,
                    gate_eps=ge,
                    res_dtype=dtype,
                )
                with torch.no_grad():
                    _input_scaled_rms_norm_residual_gate_bwd_impl(ctx, g)

            _warm_ffn_res_bwd_x._halo_warmup_weight = 8
            units.append(_warm_ffn_res_bwd_x)
        if warm_no_grad:
            if warm_ffn_res_plain_ng:

                def _warm_ffn_res_ng(h=hidden, temp=temperature, ge=gate_eps, ne=norm_eps):
                    res = torch.zeros(1, h, device=device, dtype=dtype)
                    x = torch.zeros(1, h, device=device, dtype=dtype)
                    w = torch.zeros(h, device=device, dtype=weight_dtype)
                    gate = torch.zeros(h, device=device, dtype=weight_dtype)
                    with torch.no_grad():
                        input_scaled_rms_norm_residual_gate(res, x, w, gate, temp, ge, ne)

                _warm_ffn_res_ng._halo_warmup_weight = 5
                units.append(_warm_ffn_res_ng)

            def _warm_ffn_res_ng_slot(h=hidden, temp=temperature, ge=gate_eps, ne=norm_eps):
                res = torch.zeros(1, h, device=device, dtype=dtype)
                x = torch.zeros(1, h, device=device, dtype=dtype)
                w = torch.zeros(h, device=device, dtype=weight_dtype)
                gate = torch.zeros(h, device=device, dtype=weight_dtype)
                with torch.no_grad():
                    input_scaled_rms_norm_residual_gate(res, x, w, gate, temp, ge, ne, rstd_slot={})

            _warm_ffn_res_ng_slot._halo_warmup_weight = 5
            units.append(_warm_ffn_res_ng_slot)

    units.extend(
        build_qk_rope_warmup_units(
            device,
            dtype,
            attn_head_layouts,
            warm_no_grad=warm_no_grad,
            max_batch_size=max_batch_size,
            min_batch_size=min_batch_size,
            per_row_position_ids=per_row_position_ids,
        )
    )
    for n_q_heads, _n_k_heads, head_dim, eps in sorted(attn_head_layouts):
        can_o_lora = (
            warm_frozen
            and dtype in (torch.bfloat16, torch.float16)
            and 16 <= head_dim <= 128
            and (head_dim & (head_dim - 1)) == 0
            and 1 <= lora_rank <= 128
        )
        if warm_trainable or not can_o_lora:

            def _warm_o_gate_fwd(nq=n_q_heads, hd=head_dim, e=eps):
                q = torch.zeros(1, 1, nq, hd, device=device, dtype=dtype, requires_grad=True)
                g = torch.zeros(1, 1, nq, hd, device=device, dtype=dtype, requires_grad=True)
                rms_norm_sigmoid_gate(q, g, e)

            _warm_o_gate_fwd._halo_warmup_weight = 6
            units.append(_warm_o_gate_fwd)

        def _warm_o_gate_bwd(nq=n_q_heads, hd=head_dim, _bwd=raw_o_gate_bwd):
            x = torch.zeros(nq, hd, device=device, dtype=dtype)
            g = torch.zeros(nq, hd, device=device, dtype=dtype)
            rstd = torch.ones(nq, device=device, dtype=torch.float32)
            go = torch.ones(1, 1, nq, hd, device=device, dtype=dtype)
            ctx = SimpleNamespace(
                saved_tensors=(x, g, rstd),
                needs_input_grad=(True, True, False),
                orig_shape=(1, 1, nq, hd),
                gate_shape=(1, 1, nq, hd),
            )
            with torch.no_grad():
                _bwd(ctx, go)

        _warm_o_gate_bwd._halo_warmup_weight = 8
        units.append(_warm_o_gate_bwd)

        if can_o_lora:
            max_tokens = (
                max_seq_len * max_batch_size if (max_seq_len is not None and max_batch_size is not None) else None
            )
            if max_tokens is not None and max_tokens <= 4096:
                splits = [_select_o_lora_split_h(max_tokens, n_q_heads)]
            else:
                splits = sorted({_select_o_lora_split_h(1024, n_q_heads), _select_o_lora_split_h(8192, n_q_heads)})
            for split_h in splits:

                def _warm_o_lora_split_fwd(sh=split_h, nq=n_q_heads, hd=head_dim, e=eps, r=lora_rank):
                    q = torch.zeros(1, 1, nq, hd, device=device, dtype=dtype)
                    g = torch.zeros(1, 1, nq, hd, device=device, dtype=dtype)
                    a_w = torch.zeros(r, nq * hd, device=device, dtype=dtype)
                    with torch.no_grad():
                        _rms_norm_sigmoid_gate_lora_a_fwd_impl(
                            q, g, a_w, e, split_h=sh, write_rstd=True, rstd_head_major=True
                        )

                _warm_o_lora_split_fwd._halo_warmup_weight = 9
                units.append(_warm_o_lora_split_fwd)
                if warm_no_grad:

                    def _warm_o_lora_split_ng(sh=split_h, nq=n_q_heads, hd=head_dim, e=eps, r=lora_rank):
                        q = torch.zeros(1, 1, nq, hd, device=device, dtype=dtype)
                        g = torch.zeros(1, 1, nq, hd, device=device, dtype=dtype)
                        a_w = torch.zeros(r, nq * hd, device=device, dtype=dtype)
                        with torch.no_grad():
                            rms_norm_sigmoid_gate_lora_a(q, g, a_w, e, split_h=sh)

                    _warm_o_lora_split_ng._halo_warmup_weight = 5
                    units.append(_warm_o_lora_split_ng)

            def _warm_o_lora_bwd_da(nq=n_q_heads, hd=head_dim, r=lora_rank):
                h_dim = nq * hd
                grad = torch.ones((1, h_dim), device=device, dtype=dtype)
                x = torch.zeros((1, h_dim), device=device, dtype=dtype)
                g = torch.zeros((1, h_dim), device=device, dtype=dtype)
                rstd = torch.ones((nq,), device=device, dtype=torch.float32)
                dh = torch.zeros((1, r), device=device, dtype=dtype)
                with torch.no_grad():
                    rms_norm_sigmoid_gate_bwd_lora_da(
                        grad,
                        x,
                        g,
                        rstd,
                        dh,
                        n_heads=nq,
                        head_dim=hd,
                        write_x=True,
                        write_gate=True,
                        write_da=True,
                        a_param_dtype=torch.float32,
                        rank=r,
                        rstd_head_major=True,
                    )

            _warm_o_lora_bwd_da._halo_warmup_weight = 10
            units.append(_warm_o_lora_bwd_da)

    for entry in sorted(ep_unpermute_layouts, key=str):
        hidden, top_k, eps = entry[0], entry[1], entry[2]
        pen_w_dtype = entry[3] if len(entry) >= 4 else weight_dtype
        if hidden > MAX_FUSED_POST_EXPERT_HIDDEN or device.type != "cuda":
            continue

        def _warm_ep_unperm_fwd(h=hidden, k=top_k, e=eps, w_dt=pen_w_dtype):
            y_raw = torch.zeros((k, h), device=device, dtype=dtype)
            nw = torch.zeros(h, device=device, dtype=w_dt)
            sw = torch.zeros(k, device=device, dtype=dtype)
            inv_map = torch.arange(k, device=device, dtype=torch.long).unsqueeze(0)
            with torch.no_grad():
                _input_scaled_norm_unpermute_fwd_impl(y_raw, nw, sw, inv_map, e, None)

        def _warm_ep_unperm_bwd_sw(h=hidden, k=top_k, w_dt=pen_w_dtype):
            y_raw = torch.zeros((k, h), device=device, dtype=dtype)
            nw = torch.zeros(h, device=device, dtype=w_dt)
            rstd = torch.ones(k, device=device, dtype=torch.float32)
            sw = torch.zeros(k, device=device, dtype=dtype)
            tok_idx = torch.zeros(k, device=device, dtype=torch.long)
            go = torch.ones((1, h), device=device, dtype=dtype)
            ctx = SimpleNamespace(
                saved_tensors=(y_raw, nw, rstd, sw, tok_idx),
                needs_input_grad=(True, False, True, False, False, False, False),
                weight_shape=(h,),
            )
            with torch.no_grad():
                _input_scaled_norm_unpermute_bwd_impl(ctx, go)
            _warmed_post_expert_unpermute.add((h, k, device.type, device.index, dtype, w_dt))

        _warm_ep_unperm_fwd._halo_warmup_weight = 8
        _warm_ep_unperm_bwd_sw._halo_warmup_weight = 9
        units.extend((_warm_ep_unperm_fwd, _warm_ep_unperm_bwd_sw))
        if warm_trainable:

            def _warm_ep_unperm_bwd_train(h=hidden, k=top_k, w_dt=pen_w_dtype):
                y_raw = torch.zeros((k, h), device=device, dtype=dtype)
                nw = torch.zeros(h, device=device, dtype=w_dt)
                rstd = torch.ones(k, device=device, dtype=torch.float32)
                sw = torch.zeros(k, device=device, dtype=dtype)
                tok_idx = torch.zeros(k, device=device, dtype=torch.long)
                go = torch.ones((1, h), device=device, dtype=dtype)
                ctx = SimpleNamespace(
                    saved_tensors=(y_raw, nw, rstd, sw, tok_idx),
                    needs_input_grad=(True, True, True, False, False, False, False),
                    weight_shape=(h,),
                )
                with torch.no_grad():
                    _input_scaled_norm_unpermute_bwd_impl(ctx, go)

            _warm_ep_unperm_bwd_train._halo_warmup_weight = 9
            units.append(_warm_ep_unperm_bwd_train)
        if warm_frozen_sw:

            def _warm_ep_unperm_bwd_fsw(h=hidden, k=top_k, w_dt=pen_w_dtype):
                y_raw = torch.zeros((k, h), device=device, dtype=dtype)
                nw = torch.zeros(h, device=device, dtype=w_dt)
                rstd = torch.ones(k, device=device, dtype=torch.float32)
                sw = torch.zeros(k, device=device, dtype=dtype)
                tok_idx = torch.zeros(k, device=device, dtype=torch.long)
                go = torch.ones((1, h), device=device, dtype=dtype)
                ctx = SimpleNamespace(
                    saved_tensors=(y_raw, nw, rstd, sw, tok_idx),
                    needs_input_grad=(True, False, False, False, False, False, False),
                    weight_shape=(h,),
                )
                with torch.no_grad():
                    _input_scaled_norm_unpermute_bwd_impl(ctx, go)

            _warm_ep_unperm_bwd_fsw._halo_warmup_weight = 8
            units.append(_warm_ep_unperm_bwd_fsw)

    for num_experts, hidden, top_k in sorted(ep_router_layouts):
        if device.type != "cuda" or num_experts > _MULTI_PASS_NORM_BLOCK:
            continue
        k_eff = min(top_k, max(1, num_experts))

        def _warm_ep_router_fwd(ne=num_experts, h=hidden, k=k_eff):
            x = torch.zeros((1, h), device=device, dtype=torch.bfloat16)
            w_cat3 = torch.zeros((3 * ne, h), device=device, dtype=torch.bfloat16)
            with torch.no_grad():
                split3_fp32_linear(x, w_cat3, 1.0)

        def _warm_ep_router_bwd(ne=num_experts, h=hidden, k=k_eff):
            x = torch.zeros((1, h), device=device, dtype=torch.bfloat16, requires_grad=True)
            w_cat3 = torch.zeros((3 * ne, h), device=device, dtype=torch.bfloat16)
            idx = torch.zeros((1, k), device=device, dtype=torch.long)
            scores = torch.full((1, k), 0.5, device=device, dtype=torch.float32)
            out = replay_frozen_sigmoid_router(x, w_cat3, idx, scores, 1.0, 1.0, 1e-6)
            torch.autograd.grad(out, (x,), torch.ones_like(out))
            _warmed_split3_router.add((ne, h, device.type, device.index, k))

        _warm_ep_router_fwd._halo_warmup_weight = 7
        _warm_ep_router_bwd._halo_warmup_weight = 8
        units.extend((_warm_ep_router_fwd, _warm_ep_router_bwd))

    return units


def warm_muse_spark_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    centered_layouts: set[tuple[int, float]],
    input_scaled_layouts: set[tuple[int, float]],
    residual_layouts: set[tuple[int, float, float]],
    fused_attn_res_layouts: set[tuple[int, float, float, float]] = frozenset(),
    fused_ffn_res_layouts: set[tuple[int, float, float, float]] = frozenset(),
    attn_head_layouts: set[tuple[int, int, int, float]] = frozenset(),
    fused_attn_res_pre_ffn_layouts: set[tuple[int, float, float, float, float]] = frozenset(),
    *,
    weighted_layouts: set[tuple[int, float]] | frozenset[tuple[int, float]] = frozenset(),
    ep_unpermute_layouts: set[tuple] | frozenset[tuple] = frozenset(),
    ep_router_layouts: set[tuple[int, int, int]] | frozenset[tuple[int, int, int]] = frozenset(),
    warm_trainable: bool = True,
    warm_frozen: bool = True,
    warm_frozen_res: bool = True,
    warm_no_grad: bool = True,
    warm_ffn_res_plain_ng: bool = True,
    warm_frozen_sw: bool = True,
    lora_rank: int = 32,
    max_seq_len: int | None = None,
    max_batch_size: int | None = None,
    per_row_position_ids: bool | None = None,
) -> None:
    """Compile every reachable Muse Spark Triton kernel forward and backward on one synthetic row. Rank-local; units
    are split finely and rotated by ``LOCAL_RANK`` so ranks sharing ``TRITON_CACHE_DIR`` compile distinct kernels in
    parallel."""
    units = build_muse_spark_warmup_units(
        device,
        dtype,
        weight_dtype,
        centered_layouts,
        input_scaled_layouts,
        residual_layouts,
        fused_attn_res_layouts,
        fused_ffn_res_layouts,
        attn_head_layouts,
        fused_attn_res_pre_ffn_layouts,
        weighted_layouts=weighted_layouts,
        ep_unpermute_layouts=ep_unpermute_layouts,
        ep_router_layouts=ep_router_layouts,
        warm_trainable=warm_trainable,
        warm_frozen=warm_frozen,
        warm_frozen_res=warm_frozen_res,
        warm_no_grad=warm_no_grad,
        warm_ffn_res_plain_ng=warm_ffn_res_plain_ng,
        warm_frozen_sw=warm_frozen_sw,
        lora_rank=lora_rank,
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        per_row_position_ids=per_row_position_ids,
    )
    for unit in _rotated_for_local_rank(units):
        unit()
