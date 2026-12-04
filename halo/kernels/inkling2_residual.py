"""Fused Triton kernels for Inkling 2's block/message attention residuals and Inkling-2-Mini's message gate.

Single-CTA L2-resident kernels read zero-copy block tensors (or a 4D stack) and fp32 partial states in one launch per
forward/backward without ``torch.cat``, softmax launches, or fp32 normed stacks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

# Maximum block count supported by the single-CTA direct-pointer kernels (Inkling-2-Small has 8 blocks).
_MAX_DIRECT_BLOCKS = 8
# Hidden width up to which single-query fused residual kernels keep the full row in registers (one tile, no loop).
_SINGLE_TILE_MAX_H = 8192
# Columns per tile in the fallback multi-block (>8) kernels.
_RESIDUAL_MAX_BLOCK_H = 1024
# Hidden width up to which ``_dual_norm_cat`` keeps both halves in registers for a single HBM pass.
_DUAL_NORM_SINGLE_PASS_MAX_H = 4096
# Elements per CTA in the flat elementwise message-gate blend.
_BLEND_BLOCK = 1024
# Rows per chunk when computing query gradients (only active when queries train; skipped under LoRA).
_QUERY_GRAD_ROWS = 512
# Stripes for atomic norm-weight gradient reduction when RMSNorm weights train (unused under LoRA).
_DNW_STRIPES = 64
_DNW_STRIPE_MASK = tl.constexpr(_DNW_STRIPES - 1)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_dummy_tensors: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}


def _get_dummy_tensor(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return torch.empty((1,), device=device, dtype=dtype)
    dev = -1 if device.type != "cuda" else (device.index if device.index is not None else torch.cuda.current_device())
    key = (device.type, dev, dtype)
    buf = _dummy_tensors.get(key)
    if buf is None:
        buf = torch.empty((1,), device=device, dtype=dtype)
        _dummy_tensors[key] = buf
    return buf


def _residual_block_h(hidden: int) -> int:
    return min(_RESIDUAL_MAX_BLOCK_H, triton.next_power_of_2(max(hidden, 16)))


def _single_cta_block_h(hidden: int) -> int:
    """Pick a tile width dividing Inkling 2 hidden sizes (4608 = 9*512, 2304 = 9*256) with zero tail waste."""
    if hidden >= 512 and hidden % 512 == 0:
        return 512
    if hidden >= 256 and hidden % 256 == 0:
        return 256
    return min(512, triton.next_power_of_2(max(hidden, 16)))


def _residual_fused_launch(hidden: int, num_q: int, fuse_rms_norm: bool) -> tuple[bool, bool, int, int, int]:
    """Choose ``(single_tile, split_tile, block_h, block_h1, num_warps)`` for the direct-pointer residual kernels."""
    if num_q == 1 and hidden <= _SINGLE_TILE_MAX_H:
        if hidden >= 16 and (hidden & (hidden - 1)) == 0:
            num_warps = 16 if hidden >= 8192 else (8 if hidden >= 4096 else 4)
            return True, False, hidden, 1, num_warps
        p0 = 1 << (hidden.bit_length() - 1) if hidden > 0 else 0
        p1 = hidden - p0
        # Exact sum of two powers of two (e.g. 4608=4096+512, 2304=2048+256, 3072=2048+1024, 6144=4096+2048):
        # zero dead warps, zero masks, and 4 warps maximizes CTA occupancy and halves cross-warp reduction cost.
        if 256 <= p1 < p0 <= 4096 and (p1 & (p1 - 1)) == 0:
            return False, True, p0, p1, 4
        block_h = triton.next_power_of_2(max(hidden, 16))
        num_warps = 16 if block_h >= 8192 else (8 if block_h >= 4096 else 4)
        return True, False, block_h, 1, num_warps
    block_h = min(256, _single_cta_block_h(hidden)) if (num_q > 1 and fuse_rms_norm) else _single_cta_block_h(hidden)
    return False, False, block_h, 1, 4


def _dual_norm_launch(hidden: int) -> tuple[bool, int, int]:
    if hidden <= _DUAL_NORM_SINGLE_PASS_MAX_H:
        block_h = triton.next_power_of_2(max(hidden, 16))
        return True, block_h, 8 if block_h >= 2048 else 4
    return False, _RESIDUAL_MAX_BLOCK_H, 4


def _q_pad(num_queries: int) -> int:
    return 2 if num_queries <= 1 else triton.next_power_of_2(num_queries)


def _pad_block_ptrs(blocks: list[torch.Tensor], dummy: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(blocks[i] if i < len(blocks) else dummy for i in range(_MAX_DIRECT_BLOCKS))


@triton.jit(do_not_specialize=["num_rows", "num_blocks", "block_row_stride"])
def _residual_fused_fwd_kernel(
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    b4_ptr,
    b5_ptr,
    b6_ptr,
    b7_ptr,
    partial_ptr,
    queries_ptr,
    norm_w_ptr,
    rstd_ptr,
    logits_ptr,
    weights_ptr,
    out_rstd_ptr,
    out_ptr,
    num_rows,
    num_blocks,
    block_row_stride,
    hidden,
    eps,
    norm_eps,
    scale,
    FUSE_RMS_NORM: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    SAVE_STATS: tl.constexpr,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SPLIT_TILE: tl.constexpr = False,
    BLOCK_H1: tl.constexpr = 1,
):
    """Single-CTA L2-resident forward over up to 8 direct block pointers plus ``partial``."""
    row = tl.program_id(0).to(tl.int64)
    b_off = row * block_row_stride
    p_off = row * hidden
    total_states = num_blocks + 1

    sq0 = tl.full([], 0.0, tl.float32)
    sq1 = tl.full([], 0.0, tl.float32)
    sq2 = tl.full([], 0.0, tl.float32)
    sq3 = tl.full([], 0.0, tl.float32)
    sq4 = tl.full([], 0.0, tl.float32)
    sq5 = tl.full([], 0.0, tl.float32)
    sq6 = tl.full([], 0.0, tl.float32)
    sq7 = tl.full([], 0.0, tl.float32)
    sq_p = tl.full([], 0.0, tl.float32)

    if NUM_Q == 1:
        dot0 = tl.full([], 0.0, tl.float32)
        dot1 = tl.full([], 0.0, tl.float32)
        dot2 = tl.full([], 0.0, tl.float32)
        dot3 = tl.full([], 0.0, tl.float32)
        dot4 = tl.full([], 0.0, tl.float32)
        dot5 = tl.full([], 0.0, tl.float32)
        dot6 = tl.full([], 0.0, tl.float32)
        dot7 = tl.full([], 0.0, tl.float32)
        dot_p = tl.full([], 0.0, tl.float32)

        if SPLIT_TILE:
            cols0 = tl.arange(0, BLOCK_H)
            cols1 = BLOCK_H + tl.arange(0, BLOCK_H1)
            qv0 = tl.load(queries_ptr + cols0).to(tl.float32)
            qv1 = tl.load(queries_ptr + cols1).to(tl.float32)
            xp0 = tl.load(partial_ptr + p_off + cols0).to(tl.float32)
            xp1 = tl.load(partial_ptr + p_off + cols1).to(tl.float32)
            sq_p = tl.sum(xp0 * xp0, axis=0) + tl.sum(xp1 * xp1, axis=0)
            dot_p = tl.sum(xp0 * qv0, axis=0) + tl.sum(xp1 * qv1, axis=0)
            if num_blocks > 0:
                x0 = tl.load(b0_ptr + b_off + cols0).to(tl.float32)
                x1 = tl.load(b0_ptr + b_off + cols1).to(tl.float32)
                sq0 = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
                dot0 = tl.sum(x0 * qv0, axis=0) + tl.sum(x1 * qv1, axis=0)
            if num_blocks > 1:
                x0 = tl.load(b1_ptr + b_off + cols0).to(tl.float32)
                x1 = tl.load(b1_ptr + b_off + cols1).to(tl.float32)
                sq1 = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
                dot1 = tl.sum(x0 * qv0, axis=0) + tl.sum(x1 * qv1, axis=0)
            if num_blocks > 2:
                x0 = tl.load(b2_ptr + b_off + cols0).to(tl.float32)
                x1 = tl.load(b2_ptr + b_off + cols1).to(tl.float32)
                sq2 = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
                dot2 = tl.sum(x0 * qv0, axis=0) + tl.sum(x1 * qv1, axis=0)
            if num_blocks > 3:
                x0 = tl.load(b3_ptr + b_off + cols0).to(tl.float32)
                x1 = tl.load(b3_ptr + b_off + cols1).to(tl.float32)
                sq3 = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
                dot3 = tl.sum(x0 * qv0, axis=0) + tl.sum(x1 * qv1, axis=0)
            if num_blocks > 4:
                x0 = tl.load(b4_ptr + b_off + cols0).to(tl.float32)
                x1 = tl.load(b4_ptr + b_off + cols1).to(tl.float32)
                sq4 = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
                dot4 = tl.sum(x0 * qv0, axis=0) + tl.sum(x1 * qv1, axis=0)
            if num_blocks > 5:
                x0 = tl.load(b5_ptr + b_off + cols0).to(tl.float32)
                x1 = tl.load(b5_ptr + b_off + cols1).to(tl.float32)
                sq5 = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
                dot5 = tl.sum(x0 * qv0, axis=0) + tl.sum(x1 * qv1, axis=0)
            if num_blocks > 6:
                x0 = tl.load(b6_ptr + b_off + cols0).to(tl.float32)
                x1 = tl.load(b6_ptr + b_off + cols1).to(tl.float32)
                sq6 = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
                dot6 = tl.sum(x0 * qv0, axis=0) + tl.sum(x1 * qv1, axis=0)
            if num_blocks > 7:
                x0 = tl.load(b7_ptr + b_off + cols0).to(tl.float32)
                x1 = tl.load(b7_ptr + b_off + cols1).to(tl.float32)
                sq7 = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
                dot7 = tl.sum(x0 * qv0, axis=0) + tl.sum(x1 * qv1, axis=0)
        elif SINGLE_TILE:
            cols = tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            qv = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
            sq_p = tl.sum(xp * xp, axis=0)
            dot_p = tl.sum(xp * qv, axis=0)
            if num_blocks > 0:
                x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq0 = tl.sum(x * x, axis=0)
                dot0 = tl.sum(x * qv, axis=0)
            if num_blocks > 1:
                x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq1 = tl.sum(x * x, axis=0)
                dot1 = tl.sum(x * qv, axis=0)
            if num_blocks > 2:
                x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq2 = tl.sum(x * x, axis=0)
                dot2 = tl.sum(x * qv, axis=0)
            if num_blocks > 3:
                x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq3 = tl.sum(x * x, axis=0)
                dot3 = tl.sum(x * qv, axis=0)
            if num_blocks > 4:
                x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq4 = tl.sum(x * x, axis=0)
                dot4 = tl.sum(x * qv, axis=0)
            if num_blocks > 5:
                x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq5 = tl.sum(x * x, axis=0)
                dot5 = tl.sum(x * qv, axis=0)
            if num_blocks > 6:
                x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq6 = tl.sum(x * x, axis=0)
                dot6 = tl.sum(x * qv, axis=0)
            if num_blocks > 7:
                x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq7 = tl.sum(x * x, axis=0)
                dot7 = tl.sum(x * qv, axis=0)
        else:
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                qv = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq_p += tl.sum(xp * xp, axis=0)
                dot_p += tl.sum(xp * qv, axis=0)
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq0 += tl.sum(x * x, axis=0)
                    dot0 += tl.sum(x * qv, axis=0)
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq1 += tl.sum(x * x, axis=0)
                    dot1 += tl.sum(x * qv, axis=0)
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq2 += tl.sum(x * x, axis=0)
                    dot2 += tl.sum(x * qv, axis=0)
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq3 += tl.sum(x * x, axis=0)
                    dot3 += tl.sum(x * qv, axis=0)
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq4 += tl.sum(x * x, axis=0)
                    dot4 += tl.sum(x * qv, axis=0)
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq5 += tl.sum(x * x, axis=0)
                    dot5 += tl.sum(x * qv, axis=0)
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq6 += tl.sum(x * x, axis=0)
                    dot6 += tl.sum(x * qv, axis=0)
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    sq7 += tl.sum(x * x, axis=0)
                    dot7 += tl.sum(x * qv, axis=0)

        inv_h = 1.0 / hidden
        rstd_p = tl.rsqrt(sq_p * inv_h + eps)
        lp = dot_p * (rstd_p * scale)
        rstd0 = tl.rsqrt(sq0 * inv_h + eps)
        rstd1 = tl.rsqrt(sq1 * inv_h + eps)
        rstd2 = tl.rsqrt(sq2 * inv_h + eps)
        rstd3 = tl.rsqrt(sq3 * inv_h + eps)
        rstd4 = tl.rsqrt(sq4 * inv_h + eps)
        rstd5 = tl.rsqrt(sq5 * inv_h + eps)
        rstd6 = tl.rsqrt(sq6 * inv_h + eps)
        rstd7 = tl.rsqrt(sq7 * inv_h + eps)
        l0 = dot0 * (rstd0 * scale)
        l1 = dot1 * (rstd1 * scale)
        l2 = dot2 * (rstd2 * scale)
        l3 = dot3 * (rstd3 * scale)
        l4 = dot4 * (rstd4 * scale)
        l5 = dot5 * (rstd5 * scale)
        l6 = dot6 * (rstd6 * scale)
        l7 = dot7 * (rstd7 * scale)

        m_max = lp
        if num_blocks > 0:
            m_max = tl.maximum(m_max, l0)
        if num_blocks > 1:
            m_max = tl.maximum(m_max, l1)
        if num_blocks > 2:
            m_max = tl.maximum(m_max, l2)
        if num_blocks > 3:
            m_max = tl.maximum(m_max, l3)
        if num_blocks > 4:
            m_max = tl.maximum(m_max, l4)
        if num_blocks > 5:
            m_max = tl.maximum(m_max, l5)
        if num_blocks > 6:
            m_max = tl.maximum(m_max, l6)
        if num_blocks > 7:
            m_max = tl.maximum(m_max, l7)

        ep = tl.exp(lp - m_max)
        e0 = tl.where(num_blocks > 0, tl.exp(l0 - m_max), 0.0)
        e1 = tl.where(num_blocks > 1, tl.exp(l1 - m_max), 0.0)
        e2 = tl.where(num_blocks > 2, tl.exp(l2 - m_max), 0.0)
        e3 = tl.where(num_blocks > 3, tl.exp(l3 - m_max), 0.0)
        e4 = tl.where(num_blocks > 4, tl.exp(l4 - m_max), 0.0)
        e5 = tl.where(num_blocks > 5, tl.exp(l5 - m_max), 0.0)
        e6 = tl.where(num_blocks > 6, tl.exp(l6 - m_max), 0.0)
        e7 = tl.where(num_blocks > 7, tl.exp(l7 - m_max), 0.0)
        inv_sum = 1.0 / (ep + e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7)

        wp = ep * inv_sum
        w0 = e0 * inv_sum
        w1 = e1 * inv_sum
        w2 = e2 * inv_sum
        w3 = e3 * inv_sum
        w4 = e4 * inv_sum
        w5 = e5 * inv_sum
        w6 = e6 * inv_sum
        w7 = e7 * inv_sum

        if SAVE_STATS:
            s_base = row * total_states
            tl.store(rstd_ptr + s_base + num_blocks, rstd_p)
            tl.store(logits_ptr + s_base + num_blocks, lp)
            tl.store(weights_ptr + s_base + num_blocks, wp)
            if num_blocks > 0:
                tl.store(rstd_ptr + s_base + 0, rstd0)
                tl.store(logits_ptr + s_base + 0, l0)
                tl.store(weights_ptr + s_base + 0, w0)
            if num_blocks > 1:
                tl.store(rstd_ptr + s_base + 1, rstd1)
                tl.store(logits_ptr + s_base + 1, l1)
                tl.store(weights_ptr + s_base + 1, w1)
            if num_blocks > 2:
                tl.store(rstd_ptr + s_base + 2, rstd2)
                tl.store(logits_ptr + s_base + 2, l2)
                tl.store(weights_ptr + s_base + 2, w2)
            if num_blocks > 3:
                tl.store(rstd_ptr + s_base + 3, rstd3)
                tl.store(logits_ptr + s_base + 3, l3)
                tl.store(weights_ptr + s_base + 3, w3)
            if num_blocks > 4:
                tl.store(rstd_ptr + s_base + 4, rstd4)
                tl.store(logits_ptr + s_base + 4, l4)
                tl.store(weights_ptr + s_base + 4, w4)
            if num_blocks > 5:
                tl.store(rstd_ptr + s_base + 5, rstd5)
                tl.store(logits_ptr + s_base + 5, l5)
                tl.store(weights_ptr + s_base + 5, w5)
            if num_blocks > 6:
                tl.store(rstd_ptr + s_base + 6, rstd6)
                tl.store(logits_ptr + s_base + 6, l6)
                tl.store(weights_ptr + s_base + 6, w6)
            if num_blocks > 7:
                tl.store(rstd_ptr + s_base + 7, rstd7)
                tl.store(logits_ptr + s_base + 7, l7)
                tl.store(weights_ptr + s_base + 7, w7)

        cp = wp * rstd_p
        c0 = w0 * rstd0
        c1 = w1 * rstd1
        c2 = w2 * rstd2
        c3 = w3 * rstd3
        c4 = w4 * rstd4
        c5 = w5 * rstd5
        c6 = w6 * rstd6
        c7 = w7 * rstd7

        if SPLIT_TILE:
            acc0 = cp * xp0
            acc1 = cp * xp1
            if num_blocks > 0:
                acc0 += c0 * tl.load(b0_ptr + b_off + cols0).to(tl.float32)
                acc1 += c0 * tl.load(b0_ptr + b_off + cols1).to(tl.float32)
            if num_blocks > 1:
                acc0 += c1 * tl.load(b1_ptr + b_off + cols0).to(tl.float32)
                acc1 += c1 * tl.load(b1_ptr + b_off + cols1).to(tl.float32)
            if num_blocks > 2:
                acc0 += c2 * tl.load(b2_ptr + b_off + cols0).to(tl.float32)
                acc1 += c2 * tl.load(b2_ptr + b_off + cols1).to(tl.float32)
            if num_blocks > 3:
                acc0 += c3 * tl.load(b3_ptr + b_off + cols0).to(tl.float32)
                acc1 += c3 * tl.load(b3_ptr + b_off + cols1).to(tl.float32)
            if num_blocks > 4:
                acc0 += c4 * tl.load(b4_ptr + b_off + cols0).to(tl.float32)
                acc1 += c4 * tl.load(b4_ptr + b_off + cols1).to(tl.float32)
            if num_blocks > 5:
                acc0 += c5 * tl.load(b5_ptr + b_off + cols0).to(tl.float32)
                acc1 += c5 * tl.load(b5_ptr + b_off + cols1).to(tl.float32)
            if num_blocks > 6:
                acc0 += c6 * tl.load(b6_ptr + b_off + cols0).to(tl.float32)
                acc1 += c6 * tl.load(b6_ptr + b_off + cols1).to(tl.float32)
            if num_blocks > 7:
                acc0 += c7 * tl.load(b7_ptr + b_off + cols0).to(tl.float32)
                acc1 += c7 * tl.load(b7_ptr + b_off + cols1).to(tl.float32)
            if FUSE_RMS_NORM:
                out_rstd = tl.rsqrt((tl.sum(acc0 * acc0, axis=0) + tl.sum(acc1 * acc1, axis=0)) * inv_h + norm_eps)
                if SAVE_STATS:
                    tl.store(out_rstd_ptr + row, out_rstd)
                nw0 = tl.load(norm_w_ptr + cols0).to(tl.float32)
                nw1 = tl.load(norm_w_ptr + cols1).to(tl.float32)
                tl.store(
                    out_ptr + p_off + cols0,
                    (acc0 * out_rstd * nw0).to(out_ptr.dtype.element_ty),
                    eviction_policy="evict_first",
                )
                tl.store(
                    out_ptr + p_off + cols1,
                    (acc1 * out_rstd * nw1).to(out_ptr.dtype.element_ty),
                    eviction_policy="evict_first",
                )
            else:
                tl.store(out_ptr + p_off + cols0, acc0, eviction_policy="evict_first")
                tl.store(out_ptr + p_off + cols1, acc1, eviction_policy="evict_first")
        elif SINGLE_TILE:
            acc = cp * xp
            if num_blocks > 0:
                acc += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 1:
                acc += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 2:
                acc += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 3:
                acc += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 4:
                acc += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 5:
                acc += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 6:
                acc += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if num_blocks > 7:
                acc += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if FUSE_RMS_NORM:
                out_rstd = tl.rsqrt(tl.sum(acc * acc, axis=0) * inv_h + norm_eps)
                if SAVE_STATS:
                    tl.store(out_rstd_ptr + row, out_rstd)
                nw = tl.load(norm_w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                tl.store(
                    out_ptr + p_off + cols,
                    (acc * out_rstd * nw).to(out_ptr.dtype.element_ty),
                    mask=in_col,
                    eviction_policy="evict_first",
                )
            else:
                tl.store(out_ptr + p_off + cols, acc, mask=in_col, eviction_policy="evict_first")
        elif FUSE_RMS_NORM:
            sq_y = tl.full([], 0.0, tl.float32)
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                acc = cp * tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 0:
                    acc += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 1:
                    acc += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 2:
                    acc += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 3:
                    acc += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 4:
                    acc += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 5:
                    acc += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 6:
                    acc += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 7:
                    acc += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq_y += tl.sum(acc * acc, axis=0)
            out_rstd = tl.rsqrt(sq_y * inv_h + norm_eps)
            if SAVE_STATS:
                tl.store(out_rstd_ptr + row, out_rstd)

            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                acc = cp * tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 0:
                    acc += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 1:
                    acc += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 2:
                    acc += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 3:
                    acc += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 4:
                    acc += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 5:
                    acc += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 6:
                    acc += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 7:
                    acc += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                nw = tl.load(norm_w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                tl.store(out_ptr + p_off + cols, (acc * out_rstd * nw).to(out_ptr.dtype.element_ty), mask=in_col)
        else:
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                acc = cp * tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 0:
                    acc += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 1:
                    acc += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 2:
                    acc += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 3:
                    acc += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 4:
                    acc += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 5:
                    acc += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 6:
                    acc += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 7:
                    acc += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                tl.store(out_ptr + p_off + cols, acc, mask=in_col)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q
        dot0 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot1 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot2 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot3 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot4 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot5 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot6 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot7 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dot_p = tl.zeros((Q_PAD,), dtype=tl.float32)

        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            qv = tl.load(
                queries_ptr + q_idx[:, None] * hidden + cols[None, :],
                mask=q_mask[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
            sq_p += tl.sum(xp * xp, axis=0)
            dot_p += tl.sum(qv * xp[None, :], axis=1)
            if num_blocks > 0:
                x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq0 += tl.sum(x * x, axis=0)
                dot0 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 1:
                x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq1 += tl.sum(x * x, axis=0)
                dot1 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 2:
                x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq2 += tl.sum(x * x, axis=0)
                dot2 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 3:
                x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq3 += tl.sum(x * x, axis=0)
                dot3 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 4:
                x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq4 += tl.sum(x * x, axis=0)
                dot4 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 5:
                x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq5 += tl.sum(x * x, axis=0)
                dot5 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 6:
                x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq6 += tl.sum(x * x, axis=0)
                dot6 += tl.sum(qv * x[None, :], axis=1)
            if num_blocks > 7:
                x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                sq7 += tl.sum(x * x, axis=0)
                dot7 += tl.sum(qv * x[None, :], axis=1)

        inv_h = 1.0 / hidden
        rstd_p = tl.rsqrt(sq_p * inv_h + eps)
        lp = dot_p * (rstd_p * scale)
        rstd0 = tl.rsqrt(sq0 * inv_h + eps)
        rstd1 = tl.rsqrt(sq1 * inv_h + eps)
        rstd2 = tl.rsqrt(sq2 * inv_h + eps)
        rstd3 = tl.rsqrt(sq3 * inv_h + eps)
        rstd4 = tl.rsqrt(sq4 * inv_h + eps)
        rstd5 = tl.rsqrt(sq5 * inv_h + eps)
        rstd6 = tl.rsqrt(sq6 * inv_h + eps)
        rstd7 = tl.rsqrt(sq7 * inv_h + eps)
        l0 = dot0 * (rstd0 * scale)
        l1 = dot1 * (rstd1 * scale)
        l2 = dot2 * (rstd2 * scale)
        l3 = dot3 * (rstd3 * scale)
        l4 = dot4 * (rstd4 * scale)
        l5 = dot5 * (rstd5 * scale)
        l6 = dot6 * (rstd6 * scale)
        l7 = dot7 * (rstd7 * scale)

        m_max = lp
        if num_blocks > 0:
            m_max = tl.maximum(m_max, l0)
        if num_blocks > 1:
            m_max = tl.maximum(m_max, l1)
        if num_blocks > 2:
            m_max = tl.maximum(m_max, l2)
        if num_blocks > 3:
            m_max = tl.maximum(m_max, l3)
        if num_blocks > 4:
            m_max = tl.maximum(m_max, l4)
        if num_blocks > 5:
            m_max = tl.maximum(m_max, l5)
        if num_blocks > 6:
            m_max = tl.maximum(m_max, l6)
        if num_blocks > 7:
            m_max = tl.maximum(m_max, l7)

        ep = tl.exp(lp - m_max)
        e0 = tl.where(num_blocks > 0, tl.exp(l0 - m_max), 0.0)
        e1 = tl.where(num_blocks > 1, tl.exp(l1 - m_max), 0.0)
        e2 = tl.where(num_blocks > 2, tl.exp(l2 - m_max), 0.0)
        e3 = tl.where(num_blocks > 3, tl.exp(l3 - m_max), 0.0)
        e4 = tl.where(num_blocks > 4, tl.exp(l4 - m_max), 0.0)
        e5 = tl.where(num_blocks > 5, tl.exp(l5 - m_max), 0.0)
        e6 = tl.where(num_blocks > 6, tl.exp(l6 - m_max), 0.0)
        e7 = tl.where(num_blocks > 7, tl.exp(l7 - m_max), 0.0)
        inv_sum = 1.0 / (ep + e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7)

        wp = ep * inv_sum
        w0 = e0 * inv_sum
        w1 = e1 * inv_sum
        w2 = e2 * inv_sum
        w3 = e3 * inv_sum
        w4 = e4 * inv_sum
        w5 = e5 * inv_sum
        w6 = e6 * inv_sum
        w7 = e7 * inv_sum

        if SAVE_STATS:
            s_base = row * total_states
            tl.store(rstd_ptr + s_base + num_blocks, rstd_p)
            tl.store(logits_ptr + (s_base + num_blocks) * NUM_Q + q_idx, lp, mask=q_mask)
            tl.store(weights_ptr + (s_base + num_blocks) * NUM_Q + q_idx, wp, mask=q_mask)
            if num_blocks > 0:
                tl.store(rstd_ptr + s_base + 0, rstd0)
                tl.store(logits_ptr + (s_base + 0) * NUM_Q + q_idx, l0, mask=q_mask)
                tl.store(weights_ptr + (s_base + 0) * NUM_Q + q_idx, w0, mask=q_mask)
            if num_blocks > 1:
                tl.store(rstd_ptr + s_base + 1, rstd1)
                tl.store(logits_ptr + (s_base + 1) * NUM_Q + q_idx, l1, mask=q_mask)
                tl.store(weights_ptr + (s_base + 1) * NUM_Q + q_idx, w1, mask=q_mask)
            if num_blocks > 2:
                tl.store(rstd_ptr + s_base + 2, rstd2)
                tl.store(logits_ptr + (s_base + 2) * NUM_Q + q_idx, l2, mask=q_mask)
                tl.store(weights_ptr + (s_base + 2) * NUM_Q + q_idx, w2, mask=q_mask)
            if num_blocks > 3:
                tl.store(rstd_ptr + s_base + 3, rstd3)
                tl.store(logits_ptr + (s_base + 3) * NUM_Q + q_idx, l3, mask=q_mask)
                tl.store(weights_ptr + (s_base + 3) * NUM_Q + q_idx, w3, mask=q_mask)
            if num_blocks > 4:
                tl.store(rstd_ptr + s_base + 4, rstd4)
                tl.store(logits_ptr + (s_base + 4) * NUM_Q + q_idx, l4, mask=q_mask)
                tl.store(weights_ptr + (s_base + 4) * NUM_Q + q_idx, w4, mask=q_mask)
            if num_blocks > 5:
                tl.store(rstd_ptr + s_base + 5, rstd5)
                tl.store(logits_ptr + (s_base + 5) * NUM_Q + q_idx, l5, mask=q_mask)
                tl.store(weights_ptr + (s_base + 5) * NUM_Q + q_idx, w5, mask=q_mask)
            if num_blocks > 6:
                tl.store(rstd_ptr + s_base + 6, rstd6)
                tl.store(logits_ptr + (s_base + 6) * NUM_Q + q_idx, l6, mask=q_mask)
                tl.store(weights_ptr + (s_base + 6) * NUM_Q + q_idx, w6, mask=q_mask)
            if num_blocks > 7:
                tl.store(rstd_ptr + s_base + 7, rstd7)
                tl.store(logits_ptr + (s_base + 7) * NUM_Q + q_idx, l7, mask=q_mask)
                tl.store(weights_ptr + (s_base + 7) * NUM_Q + q_idx, w7, mask=q_mask)

        cp = wp * rstd_p
        c0 = w0 * rstd0
        c1 = w1 * rstd1
        c2 = w2 * rstd2
        c3 = w3 * rstd3
        c4 = w4 * rstd4
        c5 = w5 * rstd5
        c6 = w6 * rstd6
        c7 = w7 * rstd7

        if FUSE_RMS_NORM:
            sq_y_vec = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                acc = cp[:, None] * xp[None, :]
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c0[:, None] * x[None, :]
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c1[:, None] * x[None, :]
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c2[:, None] * x[None, :]
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c3[:, None] * x[None, :]
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c4[:, None] * x[None, :]
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c5[:, None] * x[None, :]
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c6[:, None] * x[None, :]
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c7[:, None] * x[None, :]
                sq_y_vec += acc * acc
            sq_y = tl.sum(sq_y_vec, axis=1)
            out_rstd = tl.rsqrt(sq_y * inv_h + norm_eps)
            if SAVE_STATS:
                tl.store(out_rstd_ptr + row * NUM_Q + q_idx, out_rstd, mask=q_mask)

            q_out_base = (q_idx[:, None].to(tl.int64) * num_rows + row) * hidden
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                acc = cp[:, None] * xp[None, :]
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c0[:, None] * x[None, :]
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c1[:, None] * x[None, :]
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c2[:, None] * x[None, :]
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c3[:, None] * x[None, :]
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c4[:, None] * x[None, :]
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c5[:, None] * x[None, :]
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c6[:, None] * x[None, :]
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c7[:, None] * x[None, :]
                nw = tl.load(
                    norm_w_ptr + q_idx[:, None] * hidden + cols[None, :],
                    mask=q_mask[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                tl.store(
                    out_ptr + q_out_base + cols[None, :],
                    (acc * out_rstd[:, None] * nw).to(out_ptr.dtype.element_ty),
                    mask=q_mask[:, None] & in_col[None, :],
                    eviction_policy="evict_first",
                )
        else:
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                acc = cp[:, None] * xp[None, :]
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c0[:, None] * x[None, :]
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c1[:, None] * x[None, :]
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c2[:, None] * x[None, :]
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c3[:, None] * x[None, :]
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c4[:, None] * x[None, :]
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c5[:, None] * x[None, :]
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c6[:, None] * x[None, :]
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    acc += c7[:, None] * x[None, :]
                tl.store(
                    out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                    acc,
                    mask=q_mask[:, None] & in_col[None, :],
                )


@triton.jit(do_not_specialize=["num_rows", "num_blocks", "block_row_stride", "write_mask"])
def _residual_fused_bwd_kernel(
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    b4_ptr,
    b5_ptr,
    b6_ptr,
    b7_ptr,
    partial_ptr,
    queries_ptr,
    norm_w_ptr,
    grad_out_ptr,
    rstd_ptr,
    logits_ptr,
    weights_ptr,
    out_rstd_ptr,
    da_ptr,
    dnw_ptr,
    dx0_ptr,
    dx1_ptr,
    dx2_ptr,
    dx3_ptr,
    dx4_ptr,
    dx5_ptr,
    dx6_ptr,
    dx7_ptr,
    dx_partial_ptr,
    skip_dxp_ptr,
    num_rows,
    num_blocks,
    block_row_stride,
    write_mask,
    hidden,
    scale,
    FUSE_RMS_NORM: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    HAS_SKIP_DXP: tl.constexpr,
    ACCUM_DX_BLOCKS: tl.constexpr,
    SAVE_DA: tl.constexpr,
    SAVE_DNW: tl.constexpr,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SPLIT_TILE: tl.constexpr = False,
    BLOCK_H1: tl.constexpr = 1,
):
    """Single-CTA L2-resident backward: computes ``dw``, softmax ``da``, RMSNorm ``proj`` in registers, and ``dx``."""
    row = tl.program_id(0).to(tl.int64)
    b_off = row * block_row_stride
    p_off = row * hidden
    total_states = num_blocks + 1
    s_base = row * total_states
    inv_h = 1.0 / hidden

    rstd_p = tl.load(rstd_ptr + s_base + num_blocks)
    rstd0 = tl.load(rstd_ptr + s_base + 0, mask=num_blocks > 0, other=0.0)
    rstd1 = tl.load(rstd_ptr + s_base + 1, mask=num_blocks > 1, other=0.0)
    rstd2 = tl.load(rstd_ptr + s_base + 2, mask=num_blocks > 2, other=0.0)
    rstd3 = tl.load(rstd_ptr + s_base + 3, mask=num_blocks > 3, other=0.0)
    rstd4 = tl.load(rstd_ptr + s_base + 4, mask=num_blocks > 4, other=0.0)
    rstd5 = tl.load(rstd_ptr + s_base + 5, mask=num_blocks > 5, other=0.0)
    rstd6 = tl.load(rstd_ptr + s_base + 6, mask=num_blocks > 6, other=0.0)
    rstd7 = tl.load(rstd_ptr + s_base + 7, mask=num_blocks > 7, other=0.0)

    if NUM_Q == 1:
        wp = tl.load(weights_ptr + s_base + num_blocks)
        w0 = tl.load(weights_ptr + s_base + 0, mask=num_blocks > 0, other=0.0)
        w1 = tl.load(weights_ptr + s_base + 1, mask=num_blocks > 1, other=0.0)
        w2 = tl.load(weights_ptr + s_base + 2, mask=num_blocks > 2, other=0.0)
        w3 = tl.load(weights_ptr + s_base + 3, mask=num_blocks > 3, other=0.0)
        w4 = tl.load(weights_ptr + s_base + 4, mask=num_blocks > 4, other=0.0)
        w5 = tl.load(weights_ptr + s_base + 5, mask=num_blocks > 5, other=0.0)
        w6 = tl.load(weights_ptr + s_base + 6, mask=num_blocks > 6, other=0.0)
        w7 = tl.load(weights_ptr + s_base + 7, mask=num_blocks > 7, other=0.0)

        dwp = tl.full([], 0.0, tl.float32)
        dw0 = tl.full([], 0.0, tl.float32)
        dw1 = tl.full([], 0.0, tl.float32)
        dw2 = tl.full([], 0.0, tl.float32)
        dw3 = tl.full([], 0.0, tl.float32)
        dw4 = tl.full([], 0.0, tl.float32)
        dw5 = tl.full([], 0.0, tl.float32)
        dw6 = tl.full([], 0.0, tl.float32)
        dw7 = tl.full([], 0.0, tl.float32)

        if SPLIT_TILE:
            cols0 = tl.arange(0, BLOCK_H)
            cols1 = BLOCK_H + tl.arange(0, BLOCK_H1)
            xp0 = tl.load(partial_ptr + p_off + cols0).to(tl.float32)
            xp1 = tl.load(partial_ptr + p_off + cols1).to(tl.float32)
            if FUSE_RMS_NORM:
                out_rstd = tl.load(out_rstd_ptr + row)
                cp = wp * rstd_p
                c0 = w0 * rstd0
                c1 = w1 * rstd1
                c2 = w2 * rstd2
                c3 = w3 * rstd3
                c4 = w4 * rstd4
                c5 = w5 * rstd5
                c6 = w6 * rstd6
                c7 = w7 * rstd7
                y0 = cp * xp0
                y1 = cp * xp1
                if num_blocks > 0:
                    y0 += c0 * tl.load(b0_ptr + b_off + cols0).to(tl.float32)
                    y1 += c0 * tl.load(b0_ptr + b_off + cols1).to(tl.float32)
                if num_blocks > 1:
                    y0 += c1 * tl.load(b1_ptr + b_off + cols0).to(tl.float32)
                    y1 += c1 * tl.load(b1_ptr + b_off + cols1).to(tl.float32)
                if num_blocks > 2:
                    y0 += c2 * tl.load(b2_ptr + b_off + cols0).to(tl.float32)
                    y1 += c2 * tl.load(b2_ptr + b_off + cols1).to(tl.float32)
                if num_blocks > 3:
                    y0 += c3 * tl.load(b3_ptr + b_off + cols0).to(tl.float32)
                    y1 += c3 * tl.load(b3_ptr + b_off + cols1).to(tl.float32)
                if num_blocks > 4:
                    y0 += c4 * tl.load(b4_ptr + b_off + cols0).to(tl.float32)
                    y1 += c4 * tl.load(b4_ptr + b_off + cols1).to(tl.float32)
                if num_blocks > 5:
                    y0 += c5 * tl.load(b5_ptr + b_off + cols0).to(tl.float32)
                    y1 += c5 * tl.load(b5_ptr + b_off + cols1).to(tl.float32)
                if num_blocks > 6:
                    y0 += c6 * tl.load(b6_ptr + b_off + cols0).to(tl.float32)
                    y1 += c6 * tl.load(b6_ptr + b_off + cols1).to(tl.float32)
                if num_blocks > 7:
                    y0 += c7 * tl.load(b7_ptr + b_off + cols0).to(tl.float32)
                    y1 += c7 * tl.load(b7_ptr + b_off + cols1).to(tl.float32)
                dz0 = tl.load(grad_out_ptr + p_off + cols0, eviction_policy="evict_first").to(tl.float32)
                dz1 = tl.load(grad_out_ptr + p_off + cols1, eviction_policy="evict_first").to(tl.float32)
                if SAVE_DNW:
                    slot = row & _DNW_STRIPE_MASK
                    tl.atomic_add(dnw_ptr + slot * hidden + cols0, dz0 * y0 * out_rstd)
                    tl.atomic_add(dnw_ptr + slot * hidden + cols1, dz1 * y1 * out_rstd)
                nw0 = tl.load(norm_w_ptr + cols0).to(tl.float32)
                nw1 = tl.load(norm_w_ptr + cols1).to(tl.float32)
                g0 = dz0 * nw0
                g1 = dz1 * nw1
                gy_dot = tl.sum(g0 * y0, axis=0) + tl.sum(g1 * y1, axis=0)
                c_norm = gy_dot * inv_h * out_rstd * out_rstd
                dy0 = out_rstd * (g0 - c_norm * y0)
                dy1 = out_rstd * (g1 - c_norm * y1)
            else:
                dy0 = tl.load(grad_out_ptr + p_off + cols0, eviction_policy="evict_first").to(tl.float32)
                dy1 = tl.load(grad_out_ptr + p_off + cols1, eviction_policy="evict_first").to(tl.float32)
            dwp = (tl.sum(dy0 * xp0, axis=0) + tl.sum(dy1 * xp1, axis=0)) * rstd_p
            if num_blocks > 0:
                dw0 = (
                    tl.sum(dy0 * tl.load(b0_ptr + b_off + cols0).to(tl.float32), axis=0)
                    + tl.sum(dy1 * tl.load(b0_ptr + b_off + cols1).to(tl.float32), axis=0)
                ) * rstd0
            if num_blocks > 1:
                dw1 = (
                    tl.sum(dy0 * tl.load(b1_ptr + b_off + cols0).to(tl.float32), axis=0)
                    + tl.sum(dy1 * tl.load(b1_ptr + b_off + cols1).to(tl.float32), axis=0)
                ) * rstd1
            if num_blocks > 2:
                dw2 = (
                    tl.sum(dy0 * tl.load(b2_ptr + b_off + cols0).to(tl.float32), axis=0)
                    + tl.sum(dy1 * tl.load(b2_ptr + b_off + cols1).to(tl.float32), axis=0)
                ) * rstd2
            if num_blocks > 3:
                dw3 = (
                    tl.sum(dy0 * tl.load(b3_ptr + b_off + cols0).to(tl.float32), axis=0)
                    + tl.sum(dy1 * tl.load(b3_ptr + b_off + cols1).to(tl.float32), axis=0)
                ) * rstd3
            if num_blocks > 4:
                dw4 = (
                    tl.sum(dy0 * tl.load(b4_ptr + b_off + cols0).to(tl.float32), axis=0)
                    + tl.sum(dy1 * tl.load(b4_ptr + b_off + cols1).to(tl.float32), axis=0)
                ) * rstd4
            if num_blocks > 5:
                dw5 = (
                    tl.sum(dy0 * tl.load(b5_ptr + b_off + cols0).to(tl.float32), axis=0)
                    + tl.sum(dy1 * tl.load(b5_ptr + b_off + cols1).to(tl.float32), axis=0)
                ) * rstd5
            if num_blocks > 6:
                dw6 = (
                    tl.sum(dy0 * tl.load(b6_ptr + b_off + cols0).to(tl.float32), axis=0)
                    + tl.sum(dy1 * tl.load(b6_ptr + b_off + cols1).to(tl.float32), axis=0)
                ) * rstd6
            if num_blocks > 7:
                dw7 = (
                    tl.sum(dy0 * tl.load(b7_ptr + b_off + cols0).to(tl.float32), axis=0)
                    + tl.sum(dy1 * tl.load(b7_ptr + b_off + cols1).to(tl.float32), axis=0)
                ) * rstd7
        elif SINGLE_TILE:
            cols = tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
            if FUSE_RMS_NORM:
                out_rstd = tl.load(out_rstd_ptr + row)
                cp = wp * rstd_p
                c0 = w0 * rstd0
                c1 = w1 * rstd1
                c2 = w2 * rstd2
                c3 = w3 * rstd3
                c4 = w4 * rstd4
                c5 = w5 * rstd5
                c6 = w6 * rstd6
                c7 = w7 * rstd7
                y = cp * xp
                if num_blocks > 0:
                    y += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 1:
                    y += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 2:
                    y += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 3:
                    y += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 4:
                    y += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 5:
                    y += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 6:
                    y += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 7:
                    y += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                dz = tl.load(grad_out_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if SAVE_DNW:
                    slot = row & _DNW_STRIPE_MASK
                    tl.atomic_add(dnw_ptr + slot * hidden + cols, dz * y * out_rstd, mask=in_col)
                nw = tl.load(norm_w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                g = dz * nw
                gy_dot = tl.sum(g * y, axis=0)
                c_norm = gy_dot * inv_h * out_rstd * out_rstd
                dy = out_rstd * (g - c_norm * y)
            else:
                dy = tl.load(grad_out_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
            dwp = tl.sum(dy * xp, axis=0) * rstd_p
            if num_blocks > 0:
                dw0 = (
                    tl.sum(dy * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd0
                )
            if num_blocks > 1:
                dw1 = (
                    tl.sum(dy * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd1
                )
            if num_blocks > 2:
                dw2 = (
                    tl.sum(dy * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd2
                )
            if num_blocks > 3:
                dw3 = (
                    tl.sum(dy * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd3
                )
            if num_blocks > 4:
                dw4 = (
                    tl.sum(dy * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd4
                )
            if num_blocks > 5:
                dw5 = (
                    tl.sum(dy * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd5
                )
            if num_blocks > 6:
                dw6 = (
                    tl.sum(dy * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd6
                )
            if num_blocks > 7:
                dw7 = (
                    tl.sum(dy * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0) * rstd7
                )
        elif FUSE_RMS_NORM:
            out_rstd = tl.load(out_rstd_ptr + row)
            cp = wp * rstd_p
            c0 = w0 * rstd0
            c1 = w1 * rstd1
            c2 = w2 * rstd2
            c3 = w3 * rstd3
            c4 = w4 * rstd4
            c5 = w5 * rstd5
            c6 = w6 * rstd6
            c7 = w7 * rstd7
            gy_dot = tl.full([], 0.0, tl.float32)
            yxp = tl.full([], 0.0, tl.float32)
            yx0 = tl.full([], 0.0, tl.float32)
            yx1 = tl.full([], 0.0, tl.float32)
            yx2 = tl.full([], 0.0, tl.float32)
            yx3 = tl.full([], 0.0, tl.float32)
            yx4 = tl.full([], 0.0, tl.float32)
            yx5 = tl.full([], 0.0, tl.float32)
            yx6 = tl.full([], 0.0, tl.float32)
            yx7 = tl.full([], 0.0, tl.float32)
            slot = row & _DNW_STRIPE_MASK

            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                y = cp * xp
                if num_blocks > 0:
                    y += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 1:
                    y += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 2:
                    y += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 3:
                    y += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 4:
                    y += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 5:
                    y += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 6:
                    y += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                if num_blocks > 7:
                    y += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                dz = tl.load(grad_out_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                nw = tl.load(norm_w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                g = dz * nw
                gy_dot += tl.sum(g * y, axis=0)
                if SAVE_DNW:
                    tl.atomic_add(dnw_ptr + slot * hidden + cols, dz * y * out_rstd, mask=in_col)
                dwp += tl.sum(g * xp, axis=0)
                yxp += tl.sum(y * xp, axis=0)
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw0 += tl.sum(g * x, axis=0)
                    yx0 += tl.sum(y * x, axis=0)
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw1 += tl.sum(g * x, axis=0)
                    yx1 += tl.sum(y * x, axis=0)
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw2 += tl.sum(g * x, axis=0)
                    yx2 += tl.sum(y * x, axis=0)
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw3 += tl.sum(g * x, axis=0)
                    yx3 += tl.sum(y * x, axis=0)
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw4 += tl.sum(g * x, axis=0)
                    yx4 += tl.sum(y * x, axis=0)
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw5 += tl.sum(g * x, axis=0)
                    yx5 += tl.sum(y * x, axis=0)
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw6 += tl.sum(g * x, axis=0)
                    yx6 += tl.sum(y * x, axis=0)
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw7 += tl.sum(g * x, axis=0)
                    yx7 += tl.sum(y * x, axis=0)

            c_norm = gy_dot * inv_h * out_rstd * out_rstd
            s_norm = out_rstd * c_norm
            dwp = (out_rstd * dwp - s_norm * yxp) * rstd_p
            dw0 = (out_rstd * dw0 - s_norm * yx0) * rstd0
            dw1 = (out_rstd * dw1 - s_norm * yx1) * rstd1
            dw2 = (out_rstd * dw2 - s_norm * yx2) * rstd2
            dw3 = (out_rstd * dw3 - s_norm * yx3) * rstd3
            dw4 = (out_rstd * dw4 - s_norm * yx4) * rstd4
            dw5 = (out_rstd * dw5 - s_norm * yx5) * rstd5
            dw6 = (out_rstd * dw6 - s_norm * yx6) * rstd6
            dw7 = (out_rstd * dw7 - s_norm * yx7) * rstd7
        else:
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                dy = tl.load(grad_out_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                dwp += tl.sum(dy * xp, axis=0)
                if num_blocks > 0:
                    dw0 += tl.sum(dy * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 1:
                    dw1 += tl.sum(dy * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 2:
                    dw2 += tl.sum(dy * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 3:
                    dw3 += tl.sum(dy * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 4:
                    dw4 += tl.sum(dy * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 5:
                    dw5 += tl.sum(dy * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 6:
                    dw6 += tl.sum(dy * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)
                if num_blocks > 7:
                    dw7 += tl.sum(dy * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32), axis=0)

            dwp *= rstd_p
            dw0 *= rstd0
            dw1 *= rstd1
            dw2 *= rstd2
            dw3 *= rstd3
            dw4 *= rstd4
            dw5 *= rstd5
            dw6 *= rstd6
            dw7 *= rstd7
        wdw_sum = wp * dwp + w0 * dw0 + w1 * dw1 + w2 * dw2 + w3 * dw3 + w4 * dw4 + w5 * dw5 + w6 * dw6 + w7 * dw7

        dap = wp * (dwp - wdw_sum)
        da0 = w0 * (dw0 - wdw_sum)
        da1 = w1 * (dw1 - wdw_sum)
        da2 = w2 * (dw2 - wdw_sum)
        da3 = w3 * (dw3 - wdw_sum)
        da4 = w4 * (dw4 - wdw_sum)
        da5 = w5 * (dw5 - wdw_sum)
        da6 = w6 * (dw6 - wdw_sum)
        da7 = w7 * (dw7 - wdw_sum)

        if SAVE_DA:
            tl.store(da_ptr + s_base + num_blocks, dap)
            if num_blocks > 0:
                tl.store(da_ptr + s_base + 0, da0)
            if num_blocks > 1:
                tl.store(da_ptr + s_base + 1, da1)
            if num_blocks > 2:
                tl.store(da_ptr + s_base + 2, da2)
            if num_blocks > 3:
                tl.store(da_ptr + s_base + 3, da3)
            if num_blocks > 4:
                tl.store(da_ptr + s_base + 4, da4)
            if num_blocks > 5:
                tl.store(da_ptr + s_base + 5, da5)
            if num_blocks > 6:
                tl.store(da_ptr + s_base + 6, da6)
            if num_blocks > 7:
                tl.store(da_ptr + s_base + 7, da7)

        if write_mask != 0:
            lp = tl.load(logits_ptr + s_base + num_blocks)
            l0 = tl.load(logits_ptr + s_base + 0, mask=num_blocks > 0, other=0.0)
            l1 = tl.load(logits_ptr + s_base + 1, mask=num_blocks > 1, other=0.0)
            l2 = tl.load(logits_ptr + s_base + 2, mask=num_blocks > 2, other=0.0)
            l3 = tl.load(logits_ptr + s_base + 3, mask=num_blocks > 3, other=0.0)
            l4 = tl.load(logits_ptr + s_base + 4, mask=num_blocks > 4, other=0.0)
            l5 = tl.load(logits_ptr + s_base + 5, mask=num_blocks > 5, other=0.0)
            l6 = tl.load(logits_ptr + s_base + 6, mask=num_blocks > 6, other=0.0)
            l7 = tl.load(logits_ptr + s_base + 7, mask=num_blocks > 7, other=0.0)
            pp = (wp * dwp + dap * lp) * inv_h * rstd_p * rstd_p
            p0 = (w0 * dw0 + da0 * l0) * inv_h * rstd0 * rstd0
            p1 = (w1 * dw1 + da1 * l1) * inv_h * rstd1 * rstd1
            p2 = (w2 * dw2 + da2 * l2) * inv_h * rstd2 * rstd2
            p3 = (w3 * dw3 + da3 * l3) * inv_h * rstd3 * rstd3
            p4 = (w4 * dw4 + da4 * l4) * inv_h * rstd4 * rstd4
            p5 = (w5 * dw5 + da5 * l5) * inv_h * rstd5 * rstd5
            p6 = (w6 * dw6 + da6 * l6) * inv_h * rstd6 * rstd6
            p7 = (w7 * dw7 + da7 * l7) * inv_h * rstd7 * rstd7

            if SPLIT_TILE:
                qv0 = tl.load(queries_ptr + cols0).to(tl.float32) * scale
                qv1 = tl.load(queries_ptr + cols1).to(tl.float32) * scale
                if (write_mask & 256) != 0:
                    dxp0 = rstd_p * (wp * dy0 + dap * qv0) - pp * xp0
                    dxp1 = rstd_p * (wp * dy1 + dap * qv1) - pp * xp1
                    if HAS_SKIP_DXP:
                        dxp0 += tl.load(skip_dxp_ptr + p_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dxp1 += tl.load(skip_dxp_ptr + p_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(
                        dx_partial_ptr + p_off + cols0,
                        dxp0.to(dx_partial_ptr.dtype.element_ty),
                        eviction_policy="evict_first",
                    )
                    tl.store(
                        dx_partial_ptr + p_off + cols1,
                        dxp1.to(dx_partial_ptr.dtype.element_ty),
                        eviction_policy="evict_first",
                    )
                if (write_mask & 1) != 0:
                    x0 = tl.load(b0_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b0_ptr + b_off + cols1).to(tl.float32)
                    dx0 = rstd0 * (w0 * dy0 + da0 * qv0) - p0 * x0
                    dx1 = rstd0 * (w0 * dy1 + da0 * qv1) - p0 * x1
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx0_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx0_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx0_ptr + b_off + cols0, dx0.to(dx0_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx0_ptr + b_off + cols1, dx1.to(dx0_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 2) != 0:
                    x0 = tl.load(b1_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b1_ptr + b_off + cols1).to(tl.float32)
                    dx0 = rstd1 * (w1 * dy0 + da1 * qv0) - p1 * x0
                    dx1 = rstd1 * (w1 * dy1 + da1 * qv1) - p1 * x1
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx1_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx1_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx1_ptr + b_off + cols0, dx0.to(dx1_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx1_ptr + b_off + cols1, dx1.to(dx1_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 4) != 0:
                    x0 = tl.load(b2_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b2_ptr + b_off + cols1).to(tl.float32)
                    dx0 = rstd2 * (w2 * dy0 + da2 * qv0) - p2 * x0
                    dx1 = rstd2 * (w2 * dy1 + da2 * qv1) - p2 * x1
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx2_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx2_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx2_ptr + b_off + cols0, dx0.to(dx2_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx2_ptr + b_off + cols1, dx1.to(dx2_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 8) != 0:
                    x0 = tl.load(b3_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b3_ptr + b_off + cols1).to(tl.float32)
                    dx0 = rstd3 * (w3 * dy0 + da3 * qv0) - p3 * x0
                    dx1 = rstd3 * (w3 * dy1 + da3 * qv1) - p3 * x1
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx3_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx3_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx3_ptr + b_off + cols0, dx0.to(dx3_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx3_ptr + b_off + cols1, dx1.to(dx3_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 16) != 0:
                    x0 = tl.load(b4_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b4_ptr + b_off + cols1).to(tl.float32)
                    dx0 = rstd4 * (w4 * dy0 + da4 * qv0) - p4 * x0
                    dx1 = rstd4 * (w4 * dy1 + da4 * qv1) - p4 * x1
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx4_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx4_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx4_ptr + b_off + cols0, dx0.to(dx4_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx4_ptr + b_off + cols1, dx1.to(dx4_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 32) != 0:
                    x0 = tl.load(b5_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b5_ptr + b_off + cols1).to(tl.float32)
                    dx0 = rstd5 * (w5 * dy0 + da5 * qv0) - p5 * x0
                    dx1 = rstd5 * (w5 * dy1 + da5 * qv1) - p5 * x1
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx5_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx5_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx5_ptr + b_off + cols0, dx0.to(dx5_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx5_ptr + b_off + cols1, dx1.to(dx5_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 64) != 0:
                    x0 = tl.load(b6_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b6_ptr + b_off + cols1).to(tl.float32)
                    dx0 = rstd6 * (w6 * dy0 + da6 * qv0) - p6 * x0
                    dx1 = rstd6 * (w6 * dy1 + da6 * qv1) - p6 * x1
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx6_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx6_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx6_ptr + b_off + cols0, dx0.to(dx6_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx6_ptr + b_off + cols1, dx1.to(dx6_ptr.dtype.element_ty), eviction_policy="evict_first")
                if (write_mask & 128) != 0:
                    x0 = tl.load(b7_ptr + b_off + cols0).to(tl.float32)
                    x1 = tl.load(b7_ptr + b_off + cols1).to(tl.float32)
                    dx0 = rstd7 * (w7 * dy0 + da7 * qv0) - p7 * x0
                    dx1 = rstd7 * (w7 * dy1 + da7 * qv1) - p7 * x1
                    if ACCUM_DX_BLOCKS:
                        dx0 += tl.load(dx7_ptr + b_off + cols0, eviction_policy="evict_first").to(tl.float32)
                        dx1 += tl.load(dx7_ptr + b_off + cols1, eviction_policy="evict_first").to(tl.float32)
                    tl.store(dx7_ptr + b_off + cols0, dx0.to(dx7_ptr.dtype.element_ty), eviction_policy="evict_first")
                    tl.store(dx7_ptr + b_off + cols1, dx1.to(dx7_ptr.dtype.element_ty), eviction_policy="evict_first")
            elif SINGLE_TILE:
                qv = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32) * scale
                if (write_mask & 256) != 0:
                    dxp = rstd_p * (wp * dy + dap * qv) - pp * xp
                    if HAS_SKIP_DXP:
                        dxp += tl.load(
                            skip_dxp_ptr + p_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx_partial_ptr + p_off + cols,
                        dxp.to(dx_partial_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 1) != 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dx = rstd0 * (w0 * dy + da0 * qv) - p0 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx0_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx0_ptr + b_off + cols,
                        dx.to(dx0_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 2) != 0:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dx = rstd1 * (w1 * dy + da1 * qv) - p1 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx1_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx1_ptr + b_off + cols,
                        dx.to(dx1_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 4) != 0:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dx = rstd2 * (w2 * dy + da2 * qv) - p2 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx2_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx2_ptr + b_off + cols,
                        dx.to(dx2_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 8) != 0:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dx = rstd3 * (w3 * dy + da3 * qv) - p3 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx3_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx3_ptr + b_off + cols,
                        dx.to(dx3_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 16) != 0:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dx = rstd4 * (w4 * dy + da4 * qv) - p4 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx4_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx4_ptr + b_off + cols,
                        dx.to(dx4_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 32) != 0:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dx = rstd5 * (w5 * dy + da5 * qv) - p5 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx5_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx5_ptr + b_off + cols,
                        dx.to(dx5_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 64) != 0:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dx = rstd6 * (w6 * dy + da6 * qv) - p6 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx6_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx6_ptr + b_off + cols,
                        dx.to(dx6_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 128) != 0:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dx = rstd7 * (w7 * dy + da7 * qv) - p7 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx7_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx7_ptr + b_off + cols,
                        dx.to(dx7_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
            else:
                for start in range(0, hidden, BLOCK_H):
                    cols = start + tl.arange(0, BLOCK_H)
                    in_col = cols < hidden
                    if FUSE_RMS_NORM:
                        xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        y = cp * xp
                        if num_blocks > 0:
                            y += c0 * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 1:
                            y += c1 * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 2:
                            y += c2 * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 3:
                            y += c3 * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 4:
                            y += c4 * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 5:
                            y += c5 * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 6:
                            y += c6 * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        if num_blocks > 7:
                            y += c7 * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dz = tl.load(grad_out_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        nw = tl.load(norm_w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                        dy = out_rstd * (dz * nw - c_norm * y)
                    else:
                        dy = tl.load(grad_out_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    qv = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32) * scale
                    if (write_mask & 256) != 0:
                        if not FUSE_RMS_NORM:
                            xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dxp = rstd_p * (wp * dy + dap * qv) - pp * xp
                        if HAS_SKIP_DXP:
                            dxp += tl.load(skip_dxp_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx_partial_ptr + p_off + cols, dxp.to(dx_partial_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 1) != 0:
                        x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = rstd0 * (w0 * dy + da0 * qv) - p0 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx0_ptr + b_off + cols, dx.to(dx0_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 2) != 0:
                        x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = rstd1 * (w1 * dy + da1 * qv) - p1 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx1_ptr + b_off + cols, dx.to(dx1_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 4) != 0:
                        x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = rstd2 * (w2 * dy + da2 * qv) - p2 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx2_ptr + b_off + cols, dx.to(dx2_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 8) != 0:
                        x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = rstd3 * (w3 * dy + da3 * qv) - p3 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx3_ptr + b_off + cols, dx.to(dx3_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 16) != 0:
                        x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = rstd4 * (w4 * dy + da4 * qv) - p4 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx4_ptr + b_off + cols, dx.to(dx4_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 32) != 0:
                        x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = rstd5 * (w5 * dy + da5 * qv) - p5 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx5_ptr + b_off + cols, dx.to(dx5_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 64) != 0:
                        x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = rstd6 * (w6 * dy + da6 * qv) - p6 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx6_ptr + b_off + cols, dx.to(dx6_ptr.dtype.element_ty), mask=in_col)
                    if (write_mask & 128) != 0:
                        x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        dx = rstd7 * (w7 * dy + da7 * qv) - p7 * x
                        if ACCUM_DX_BLOCKS:
                            dx += tl.load(dx7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                        tl.store(dx7_ptr + b_off + cols, dx.to(dx7_ptr.dtype.element_ty), mask=in_col)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q

        wp = tl.load(weights_ptr + (s_base + num_blocks) * NUM_Q + q_idx, mask=q_mask, other=0.0)
        w0 = tl.load(weights_ptr + (s_base + 0) * NUM_Q + q_idx, mask=(num_blocks > 0) & q_mask, other=0.0)
        w1 = tl.load(weights_ptr + (s_base + 1) * NUM_Q + q_idx, mask=(num_blocks > 1) & q_mask, other=0.0)
        w2 = tl.load(weights_ptr + (s_base + 2) * NUM_Q + q_idx, mask=(num_blocks > 2) & q_mask, other=0.0)
        w3 = tl.load(weights_ptr + (s_base + 3) * NUM_Q + q_idx, mask=(num_blocks > 3) & q_mask, other=0.0)
        w4 = tl.load(weights_ptr + (s_base + 4) * NUM_Q + q_idx, mask=(num_blocks > 4) & q_mask, other=0.0)
        w5 = tl.load(weights_ptr + (s_base + 5) * NUM_Q + q_idx, mask=(num_blocks > 5) & q_mask, other=0.0)
        w6 = tl.load(weights_ptr + (s_base + 6) * NUM_Q + q_idx, mask=(num_blocks > 6) & q_mask, other=0.0)
        w7 = tl.load(weights_ptr + (s_base + 7) * NUM_Q + q_idx, mask=(num_blocks > 7) & q_mask, other=0.0)

        dwp = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw0 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw1 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw2 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw3 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw4 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw5 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw6 = tl.zeros((Q_PAD,), dtype=tl.float32)
        dw7 = tl.zeros((Q_PAD,), dtype=tl.float32)

        if FUSE_RMS_NORM:
            out_rstd = tl.load(out_rstd_ptr + row * NUM_Q + q_idx, mask=q_mask, other=0.0)
            q_out_base = (q_idx[:, None].to(tl.int64) * num_rows + row) * hidden
            cp = wp * rstd_p
            c0 = w0 * rstd0
            c1 = w1 * rstd1
            c2 = w2 * rstd2
            c3 = w3 * rstd3
            c4 = w4 * rstd4
            c5 = w5 * rstd5
            c6 = w6 * rstd6
            c7 = w7 * rstd7
            gy_dot = tl.zeros((Q_PAD,), dtype=tl.float32)
            yxp = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx0 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx1 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx2 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx3 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx4 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx5 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx6 = tl.zeros((Q_PAD,), dtype=tl.float32)
            yx7 = tl.zeros((Q_PAD,), dtype=tl.float32)
            slot = row & _DNW_STRIPE_MASK

            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                y = cp[:, None] * xp[None, :]
                if num_blocks > 0:
                    y += c0[:, None] * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 1:
                    y += c1[:, None] * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 2:
                    y += c2[:, None] * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 3:
                    y += c3[:, None] * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 4:
                    y += c4[:, None] * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 5:
                    y += c5[:, None] * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 6:
                    y += c6[:, None] * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                if num_blocks > 7:
                    y += c7[:, None] * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                dz = tl.load(
                    grad_out_ptr + q_out_base + cols[None, :],
                    mask=q_mask[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                nw = tl.load(
                    norm_w_ptr + q_idx[:, None] * hidden + cols[None, :],
                    mask=q_mask[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                g = dz * nw
                gy_dot += tl.sum(g * y, axis=1)
                if SAVE_DNW:
                    tl.atomic_add(
                        dnw_ptr + (slot * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                        dz * y * out_rstd[:, None],
                        mask=q_mask[:, None] & in_col[None, :],
                    )
                dwp += tl.sum(g * xp[None, :], axis=1)
                yxp += tl.sum(y * xp[None, :], axis=1)
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw0 += tl.sum(g * x[None, :], axis=1)
                    yx0 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw1 += tl.sum(g * x[None, :], axis=1)
                    yx1 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw2 += tl.sum(g * x[None, :], axis=1)
                    yx2 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw3 += tl.sum(g * x[None, :], axis=1)
                    yx3 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw4 += tl.sum(g * x[None, :], axis=1)
                    yx4 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw5 += tl.sum(g * x[None, :], axis=1)
                    yx5 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw6 += tl.sum(g * x[None, :], axis=1)
                    yx6 += tl.sum(y * x[None, :], axis=1)
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw7 += tl.sum(g * x[None, :], axis=1)
                    yx7 += tl.sum(y * x[None, :], axis=1)

            c_norm = gy_dot * inv_h * out_rstd * out_rstd
            s_norm = out_rstd * c_norm
            dwp = (out_rstd * dwp - s_norm * yxp) * rstd_p
            dw0 = (out_rstd * dw0 - s_norm * yx0) * rstd0
            dw1 = (out_rstd * dw1 - s_norm * yx1) * rstd1
            dw2 = (out_rstd * dw2 - s_norm * yx2) * rstd2
            dw3 = (out_rstd * dw3 - s_norm * yx3) * rstd3
            dw4 = (out_rstd * dw4 - s_norm * yx4) * rstd4
            dw5 = (out_rstd * dw5 - s_norm * yx5) * rstd5
            dw6 = (out_rstd * dw6 - s_norm * yx6) * rstd6
            dw7 = (out_rstd * dw7 - s_norm * yx7) * rstd7
        else:
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                dy = tl.load(
                    grad_out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                    mask=q_mask[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                dwp += tl.sum(dy * xp[None, :], axis=1)
                if num_blocks > 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw0 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 1:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw1 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 2:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw2 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 3:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw3 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 4:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw4 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 5:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw5 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 6:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw6 += tl.sum(dy * x[None, :], axis=1)
                if num_blocks > 7:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dw7 += tl.sum(dy * x[None, :], axis=1)

            dwp *= rstd_p
            dw0 *= rstd0
            dw1 *= rstd1
            dw2 *= rstd2
            dw3 *= rstd3
            dw4 *= rstd4
            dw5 *= rstd5
            dw6 *= rstd6
            dw7 *= rstd7
        wdw_sum = wp * dwp + w0 * dw0 + w1 * dw1 + w2 * dw2 + w3 * dw3 + w4 * dw4 + w5 * dw5 + w6 * dw6 + w7 * dw7

        dap = wp * (dwp - wdw_sum)
        da0 = w0 * (dw0 - wdw_sum)
        da1 = w1 * (dw1 - wdw_sum)
        da2 = w2 * (dw2 - wdw_sum)
        da3 = w3 * (dw3 - wdw_sum)
        da4 = w4 * (dw4 - wdw_sum)
        da5 = w5 * (dw5 - wdw_sum)
        da6 = w6 * (dw6 - wdw_sum)
        da7 = w7 * (dw7 - wdw_sum)

        if SAVE_DA:
            tl.store(da_ptr + (s_base + num_blocks) * NUM_Q + q_idx, dap, mask=q_mask)
            if num_blocks > 0:
                tl.store(da_ptr + (s_base + 0) * NUM_Q + q_idx, da0, mask=q_mask)
            if num_blocks > 1:
                tl.store(da_ptr + (s_base + 1) * NUM_Q + q_idx, da1, mask=q_mask)
            if num_blocks > 2:
                tl.store(da_ptr + (s_base + 2) * NUM_Q + q_idx, da2, mask=q_mask)
            if num_blocks > 3:
                tl.store(da_ptr + (s_base + 3) * NUM_Q + q_idx, da3, mask=q_mask)
            if num_blocks > 4:
                tl.store(da_ptr + (s_base + 4) * NUM_Q + q_idx, da4, mask=q_mask)
            if num_blocks > 5:
                tl.store(da_ptr + (s_base + 5) * NUM_Q + q_idx, da5, mask=q_mask)
            if num_blocks > 6:
                tl.store(da_ptr + (s_base + 6) * NUM_Q + q_idx, da6, mask=q_mask)
            if num_blocks > 7:
                tl.store(da_ptr + (s_base + 7) * NUM_Q + q_idx, da7, mask=q_mask)

        if write_mask != 0:
            lp = tl.load(logits_ptr + (s_base + num_blocks) * NUM_Q + q_idx, mask=q_mask, other=0.0)
            l0 = tl.load(logits_ptr + (s_base + 0) * NUM_Q + q_idx, mask=(num_blocks > 0) & q_mask, other=0.0)
            l1 = tl.load(logits_ptr + (s_base + 1) * NUM_Q + q_idx, mask=(num_blocks > 1) & q_mask, other=0.0)
            l2 = tl.load(logits_ptr + (s_base + 2) * NUM_Q + q_idx, mask=(num_blocks > 2) & q_mask, other=0.0)
            l3 = tl.load(logits_ptr + (s_base + 3) * NUM_Q + q_idx, mask=(num_blocks > 3) & q_mask, other=0.0)
            l4 = tl.load(logits_ptr + (s_base + 4) * NUM_Q + q_idx, mask=(num_blocks > 4) & q_mask, other=0.0)
            l5 = tl.load(logits_ptr + (s_base + 5) * NUM_Q + q_idx, mask=(num_blocks > 5) & q_mask, other=0.0)
            l6 = tl.load(logits_ptr + (s_base + 6) * NUM_Q + q_idx, mask=(num_blocks > 6) & q_mask, other=0.0)
            l7 = tl.load(logits_ptr + (s_base + 7) * NUM_Q + q_idx, mask=(num_blocks > 7) & q_mask, other=0.0)
            pp = tl.sum(tl.where(q_mask, wp * dwp + dap * lp, 0.0), axis=0) * inv_h * rstd_p * rstd_p
            p0 = tl.sum(tl.where(q_mask, w0 * dw0 + da0 * l0, 0.0), axis=0) * inv_h * rstd0 * rstd0
            p1 = tl.sum(tl.where(q_mask, w1 * dw1 + da1 * l1, 0.0), axis=0) * inv_h * rstd1 * rstd1
            p2 = tl.sum(tl.where(q_mask, w2 * dw2 + da2 * l2, 0.0), axis=0) * inv_h * rstd2 * rstd2
            p3 = tl.sum(tl.where(q_mask, w3 * dw3 + da3 * l3, 0.0), axis=0) * inv_h * rstd3 * rstd3
            p4 = tl.sum(tl.where(q_mask, w4 * dw4 + da4 * l4, 0.0), axis=0) * inv_h * rstd4 * rstd4
            p5 = tl.sum(tl.where(q_mask, w5 * dw5 + da5 * l5, 0.0), axis=0) * inv_h * rstd5 * rstd5
            p6 = tl.sum(tl.where(q_mask, w6 * dw6 + da6 * l6, 0.0), axis=0) * inv_h * rstd6 * rstd6
            p7 = tl.sum(tl.where(q_mask, w7 * dw7 + da7 * l7, 0.0), axis=0) * inv_h * rstd7 * rstd7

            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                if FUSE_RMS_NORM:
                    xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    y = cp[:, None] * xp[None, :]
                    if num_blocks > 0:
                        y += (
                            c0[:, None]
                            * tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 1:
                        y += (
                            c1[:, None]
                            * tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 2:
                        y += (
                            c2[:, None]
                            * tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 3:
                        y += (
                            c3[:, None]
                            * tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 4:
                        y += (
                            c4[:, None]
                            * tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 5:
                        y += (
                            c5[:, None]
                            * tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 6:
                        y += (
                            c6[:, None]
                            * tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    if num_blocks > 7:
                        y += (
                            c7[:, None]
                            * tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
                        )
                    dz = tl.load(
                        grad_out_ptr + q_out_base + cols[None, :],
                        mask=q_mask[:, None] & in_col[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    nw = tl.load(
                        norm_w_ptr + q_idx[:, None] * hidden + cols[None, :],
                        mask=q_mask[:, None] & in_col[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dy = out_rstd[:, None] * (dz * nw - c_norm[:, None] * y)
                else:
                    dy = tl.load(
                        grad_out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                        mask=q_mask[:, None] & in_col[None, :],
                        other=0.0,
                    ).to(tl.float32)
                qv = (
                    tl.load(
                        queries_ptr + q_idx[:, None] * hidden + cols[None, :],
                        mask=q_mask[:, None] & in_col[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    * scale
                )
                if (write_mask & 256) != 0:
                    if not FUSE_RMS_NORM:
                        xp = tl.load(partial_ptr + p_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(wp[:, None] * dy + dap[:, None] * qv, axis=0)
                    dxp = rstd_p * dhat - pp * xp
                    if HAS_SKIP_DXP:
                        dxp += tl.load(
                            skip_dxp_ptr + p_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx_partial_ptr + p_off + cols,
                        dxp.to(dx_partial_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 1) != 0:
                    x = tl.load(b0_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w0[:, None] * dy + da0[:, None] * qv, axis=0)
                    dx = rstd0 * dhat - p0 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx0_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx0_ptr + b_off + cols,
                        dx.to(dx0_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 2) != 0:
                    x = tl.load(b1_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w1[:, None] * dy + da1[:, None] * qv, axis=0)
                    dx = rstd1 * dhat - p1 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx1_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx1_ptr + b_off + cols,
                        dx.to(dx1_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 4) != 0:
                    x = tl.load(b2_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w2[:, None] * dy + da2[:, None] * qv, axis=0)
                    dx = rstd2 * dhat - p2 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx2_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx2_ptr + b_off + cols,
                        dx.to(dx2_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 8) != 0:
                    x = tl.load(b3_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w3[:, None] * dy + da3[:, None] * qv, axis=0)
                    dx = rstd3 * dhat - p3 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx3_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx3_ptr + b_off + cols,
                        dx.to(dx3_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 16) != 0:
                    x = tl.load(b4_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w4[:, None] * dy + da4[:, None] * qv, axis=0)
                    dx = rstd4 * dhat - p4 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx4_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx4_ptr + b_off + cols,
                        dx.to(dx4_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 32) != 0:
                    x = tl.load(b5_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w5[:, None] * dy + da5[:, None] * qv, axis=0)
                    dx = rstd5 * dhat - p5 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx5_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx5_ptr + b_off + cols,
                        dx.to(dx5_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 64) != 0:
                    x = tl.load(b6_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w6[:, None] * dy + da6[:, None] * qv, axis=0)
                    dx = rstd6 * dhat - p6 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx6_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx6_ptr + b_off + cols,
                        dx.to(dx6_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )
                if (write_mask & 128) != 0:
                    x = tl.load(b7_ptr + b_off + cols, mask=in_col, other=0.0).to(tl.float32)
                    dhat = tl.sum(w7[:, None] * dy + da7[:, None] * qv, axis=0)
                    dx = rstd7 * dhat - p7 * x
                    if ACCUM_DX_BLOCKS:
                        dx += tl.load(
                            dx7_ptr + b_off + cols, mask=in_col, other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                    tl.store(
                        dx7_ptr + b_off + cols,
                        dx.to(dx7_ptr.dtype.element_ty),
                        mask=in_col,
                        eviction_policy="evict_first",
                    )


@triton.jit(do_not_specialize=["num_rows", "num_blocks"])
def _residual_stats_fwd_kernel(
    block_ptr,
    partial_ptr,
    queries_ptr,
    rstd_ptr,
    logits_ptr,
    num_rows,
    num_blocks,
    hidden,
    eps,
    scale,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """For one ``(row, state)`` pair, compute unweighted RMSNorm ``rstd`` and scaled query dot-products."""
    row = tl.program_id(0).to(tl.int64)
    state = tl.program_id(1).to(tl.int64)
    total_states = num_blocks + 1
    is_block = state < num_blocks
    block_base = (row * num_blocks + state) * hidden
    partial_base = row * hidden

    sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if NUM_Q == 1:
        dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            if is_block:
                x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
            q_val = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            sq += x * x
            dot += x * q_val
        rstd = tl.rsqrt(tl.sum(sq, axis=0) / hidden + eps)
        tl.store(rstd_ptr + row * total_states + state, rstd)
        tl.store(logits_ptr + row * total_states + state, tl.sum(dot, axis=0) * rstd * scale)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q
        dots = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            if is_block:
                x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
            q_val = tl.load(
                queries_ptr + q_idx[:, None] * hidden + cols[None, :],
                mask=q_mask[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            sq += x * x
            dots += q_val * x[None, :]
        rstd = tl.rsqrt(tl.sum(sq, axis=0) / hidden + eps)
        tl.store(rstd_ptr + row * total_states + state, rstd)
        logits = tl.sum(dots, axis=1) * (rstd * scale)
        tl.store(logits_ptr + (row * total_states + state) * NUM_Q + q_idx, logits, mask=q_mask)


@triton.jit(do_not_specialize=["num_rows", "num_blocks"])
def _residual_sum_fwd_kernel(
    block_ptr,
    partial_ptr,
    rstd_ptr,
    weights_ptr,
    out_ptr,
    num_rows,
    num_blocks,
    hidden,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Weighted sum ``sum_m (weights[t, m, q] * rstd[t, m]) * x[t, m, h]`` in fp32."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_col = cols < hidden
    total_states = num_blocks + 1

    if NUM_Q == 1:
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for state in range(0, num_blocks):
            x = tl.load(block_ptr + (row * num_blocks + state) * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            coeff = tl.load(weights_ptr + row * total_states + state) * tl.load(rstd_ptr + row * total_states + state)
            acc += coeff * x
        x_p = tl.load(partial_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        coeff_p = tl.load(weights_ptr + row * total_states + num_blocks) * tl.load(
            rstd_ptr + row * total_states + num_blocks
        )
        acc += coeff_p * x_p
        tl.store(out_ptr + row * hidden + cols, acc, mask=in_col)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q
        acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for state in range(0, num_blocks):
            x = tl.load(block_ptr + (row * num_blocks + state) * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row * total_states + state)
            w = tl.load(weights_ptr + (row * total_states + state) * NUM_Q + q_idx, mask=q_mask, other=0.0)
            acc += (w * rstd)[:, None] * x[None, :]
        x_p = tl.load(partial_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd_p = tl.load(rstd_ptr + row * total_states + num_blocks)
        w_p = tl.load(weights_ptr + (row * total_states + num_blocks) * NUM_Q + q_idx, mask=q_mask, other=0.0)
        acc += (w_p * rstd_p)[:, None] * x_p[None, :]
        tl.store(
            out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
            acc,
            mask=q_mask[:, None] & in_col[None, :],
        )


@triton.jit(do_not_specialize=["num_rows", "num_blocks"])
def _residual_dw_bwd_kernel(
    block_ptr,
    partial_ptr,
    grad_out_ptr,
    rstd_ptr,
    dw_ptr,
    num_rows,
    num_blocks,
    hidden,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Compute ``dw[t, m, q] = rstd[t, m] * sum_h(dy[t, q, h] * x[t, m, h])``."""
    row = tl.program_id(0).to(tl.int64)
    state = tl.program_id(1).to(tl.int64)
    total_states = num_blocks + 1
    is_block = state < num_blocks
    block_base = (row * num_blocks + state) * hidden
    partial_base = row * hidden
    rstd = tl.load(rstd_ptr + row * total_states + state)

    if NUM_Q == 1:
        dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            if is_block:
                x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
            dy = tl.load(grad_out_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            dot += dy * x
        tl.store(dw_ptr + row * total_states + state, tl.sum(dot, axis=0) * rstd)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q
        dots = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            if is_block:
                x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
            dy = tl.load(
                grad_out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                mask=q_mask[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            dots += dy * x[None, :]
        tl.store(dw_ptr + (row * total_states + state) * NUM_Q + q_idx, tl.sum(dots, axis=1) * rstd, mask=q_mask)


@triton.jit(do_not_specialize=["num_rows", "num_blocks"])
def _residual_dx_bwd_kernel(
    block_ptr,
    partial_ptr,
    queries_ptr,
    grad_out_ptr,
    rstd_ptr,
    weights_ptr,
    da_ptr,
    proj_ptr,
    dx_block_ptr,
    dx_partial_ptr,
    num_rows,
    num_blocks,
    hidden,
    scale,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused weighted-sum, softmax and unweighted-RMSNorm backward for all states of one ``(row, h_tile)``."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_col = cols < hidden
    total_states = num_blocks + 1

    if NUM_Q == 1:
        dy = tl.load(grad_out_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        q_val = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32) * scale
        for state in range(0, num_blocks):
            idx = row * total_states + state
            x = tl.load(block_ptr + (row * num_blocks + state) * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + idx)
            w = tl.load(weights_ptr + idx)
            da = tl.load(da_ptr + idx)
            proj = tl.load(proj_ptr + idx)
            dhat = w * dy + da * q_val
            dx = rstd * dhat - (proj * rstd * rstd) * x
            tl.store(
                dx_block_ptr + (row * num_blocks + state) * hidden + cols,
                dx.to(dx_block_ptr.dtype.element_ty),
                mask=in_col,
            )
        idx_p = row * total_states + num_blocks
        x_p = tl.load(partial_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd_p = tl.load(rstd_ptr + idx_p)
        w_p = tl.load(weights_ptr + idx_p)
        da_p = tl.load(da_ptr + idx_p)
        proj_p = tl.load(proj_ptr + idx_p)
        dhat_p = w_p * dy + da_p * q_val
        dx_p = rstd_p * dhat_p - (proj_p * rstd_p * rstd_p) * x_p
        tl.store(dx_partial_ptr + row * hidden + cols, dx_p.to(dx_partial_ptr.dtype.element_ty), mask=in_col)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q
        dy = tl.load(
            grad_out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
            mask=q_mask[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        q_val = (
            tl.load(
                queries_ptr + q_idx[:, None] * hidden + cols[None, :],
                mask=q_mask[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            * scale
        )
        for state in range(0, num_blocks):
            idx = row * total_states + state
            x = tl.load(block_ptr + (row * num_blocks + state) * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + idx)
            w = tl.load(weights_ptr + idx * NUM_Q + q_idx, mask=q_mask, other=0.0)
            da = tl.load(da_ptr + idx * NUM_Q + q_idx, mask=q_mask, other=0.0)
            proj = tl.load(proj_ptr + idx)
            dhat = tl.sum(w[:, None] * dy + da[:, None] * q_val, axis=0)
            dx = rstd * dhat - (proj * rstd * rstd) * x
            tl.store(
                dx_block_ptr + (row * num_blocks + state) * hidden + cols,
                dx.to(dx_block_ptr.dtype.element_ty),
                mask=in_col,
            )
        idx_p = row * total_states + num_blocks
        x_p = tl.load(partial_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd_p = tl.load(rstd_ptr + idx_p)
        w_p = tl.load(weights_ptr + idx_p * NUM_Q + q_idx, mask=q_mask, other=0.0)
        da_p = tl.load(da_ptr + idx_p * NUM_Q + q_idx, mask=q_mask, other=0.0)
        proj_p = tl.load(proj_ptr + idx_p)
        dhat_p = tl.sum(w_p[:, None] * dy + da_p[:, None] * q_val, axis=0)
        dx_p = rstd_p * dhat_p - (proj_p * rstd_p * rstd_p) * x_p
        tl.store(dx_partial_ptr + row * hidden + cols, dx_p.to(dx_partial_ptr.dtype.element_ty), mask=in_col)


class _BlockAttentionResidualFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        hidden = partial_block_states.shape[-1]
        lead_shape = partial_block_states.shape[:-1]
        num_rows = partial_block_states.numel() // hidden
        num_blocks = block_states.shape[-2]
        num_q = queries.shape[0]
        total_states = num_blocks + 1
        scale = hidden**-0.5

        if num_rows == 0:
            out = torch.empty((*lead_shape, num_q, hidden), device=partial_block_states.device, dtype=torch.float32)
            ctx.save_for_backward(block_states, partial_block_states, queries)
            ctx.meta = (num_rows, num_blocks, hidden, num_q, scale)
            return out

        block_2d = block_states.contiguous().reshape(num_rows, num_blocks, hidden)
        partial_2d = partial_block_states.contiguous().reshape(num_rows, hidden)
        queries_2d = queries.contiguous().reshape(num_q, hidden)
        save_stats = any(ctx.needs_input_grad)
        out = torch.empty((num_rows, num_q, hidden), device=partial_2d.device, dtype=torch.float32)
        q_pad = _q_pad(num_q)
        if num_blocks <= _MAX_DIRECT_BLOCKS:
            rstd = (
                torch.empty((num_rows, total_states), device=partial_2d.device, dtype=torch.float32)
                if save_stats
                else out
            )
            logits = (
                torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
                if save_stats
                else out
            )
            weights = (
                torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
                if save_stats
                else out
            )
            dummy = _get_dummy_tensor(partial_2d.device, block_2d.dtype)
            b_ptrs = _pad_block_ptrs([block_2d[:, m, :] for m in range(num_blocks)], dummy)
            single_tile, split_tile, block_h, block_h1, num_warps = _residual_fused_launch(hidden, num_q, False)
            _residual_fused_fwd_kernel[(num_rows,)](
                *b_ptrs,
                partial_2d,
                queries_2d,
                queries_2d,
                rstd,
                logits,
                weights,
                rstd,
                out,
                num_rows,
                num_blocks,
                num_blocks * hidden,
                hidden,
                eps,
                0.0,
                scale,
                FUSE_RMS_NORM=False,
                SINGLE_TILE=single_tile,
                SAVE_STATS=save_stats,
                NUM_Q=num_q,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
                SPLIT_TILE=split_tile,
                BLOCK_H1=block_h1,
                num_warps=num_warps,
            )
        else:
            rstd = torch.empty((num_rows, total_states), device=partial_2d.device, dtype=torch.float32)
            logits = torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            block_h = _residual_block_h(hidden)
            _residual_stats_fwd_kernel[(num_rows, total_states)](
                block_2d,
                partial_2d,
                queries_2d,
                rstd,
                logits,
                num_rows,
                num_blocks,
                hidden,
                eps,
                scale,
                NUM_Q=num_q,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
            )
            weights = torch.softmax(logits, dim=1)
            _residual_sum_fwd_kernel[(num_rows, triton.cdiv(hidden, block_h))](
                block_2d,
                partial_2d,
                rstd,
                weights,
                out,
                num_rows,
                num_blocks,
                hidden,
                NUM_Q=num_q,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
            )
        if save_stats:
            ctx.save_for_backward(block_2d, partial_2d, queries_2d, rstd, logits, weights)
        ctx.meta = (num_rows, num_blocks, hidden, num_q, scale, block_states.shape, partial_block_states.shape)
        return out.reshape(*lead_shape, num_q, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.meta[0] == 0:
            block_states, partial_block_states, queries = ctx.saved_tensors
            return (
                torch.zeros_like(block_states) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(partial_block_states) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(queries) if ctx.needs_input_grad[2] else None,
                None,
            )

        need_block, need_partial, need_queries = ctx.needs_input_grad[:3]
        if not (need_block or need_partial or need_queries):
            return None, None, None, None

        block_2d, partial_2d, queries_2d, rstd, logits, weights = ctx.saved_tensors
        num_rows, num_blocks, hidden, num_q, scale, block_shape, partial_shape = ctx.meta
        total_states = num_blocks + 1
        grad_2d = grad_out.contiguous().reshape(num_rows, num_q, hidden)
        q_pad = _q_pad(num_q)

        grad_block = None
        grad_partial = None
        if num_blocks <= _MAX_DIRECT_BLOCKS:
            dummy_b = _get_dummy_tensor(partial_2d.device, block_2d.dtype)
            b_ptrs = _pad_block_ptrs([block_2d[:, m, :] for m in range(num_blocks)], dummy_b)
            write_mask = (256 if need_partial else 0) | (((1 << num_blocks) - 1) if need_block else 0)
            dx_block = torch.empty_like(block_2d) if (need_block and num_blocks > 0) else None
            dx_ptrs = (
                _pad_block_ptrs([dx_block[:, m, :] for m in range(num_blocks)], dummy_b)
                if dx_block is not None
                else (dummy_b,) * _MAX_DIRECT_BLOCKS
            )
            dx_partial = torch.empty_like(partial_2d) if need_partial else None
            da = (
                torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
                if need_queries
                else rstd
            )
            single_tile, split_tile, block_h, block_h1, num_warps = _residual_fused_launch(hidden, num_q, False)
            _residual_fused_bwd_kernel[(num_rows,)](
                *b_ptrs,
                partial_2d,
                queries_2d,
                queries_2d,
                grad_2d,
                rstd,
                logits,
                weights,
                rstd,
                da,
                rstd,
                *dx_ptrs,
                dx_partial if dx_partial is not None else partial_2d,
                partial_2d,
                num_rows,
                num_blocks,
                num_blocks * hidden,
                write_mask,
                hidden,
                scale,
                FUSE_RMS_NORM=False,
                SINGLE_TILE=single_tile,
                HAS_SKIP_DXP=False,
                ACCUM_DX_BLOCKS=False,
                SAVE_DA=need_queries,
                SAVE_DNW=False,
                NUM_Q=num_q,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
                SPLIT_TILE=split_tile,
                BLOCK_H1=block_h1,
                num_warps=num_warps,
            )
            if need_block:
                grad_block = (
                    dx_block.reshape(block_shape)
                    if dx_block is not None
                    else torch.empty(block_shape, device=block_2d.device, dtype=block_2d.dtype)
                )
            if need_partial:
                grad_partial = dx_partial.reshape(partial_shape)
        else:
            block_h = _residual_block_h(hidden)
            dw = torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            _residual_dw_bwd_kernel[(num_rows, total_states)](
                block_2d,
                partial_2d,
                grad_2d,
                rstd,
                dw,
                num_rows,
                num_blocks,
                hidden,
                NUM_Q=num_q,
                Q_PAD=q_pad,
                BLOCK_H=block_h,
            )
            # Softmax backward and exact RMSNorm projection coefficient: sum_d(dhat * xhat) = sum_q(w * dw + da * a).
            da = weights * (dw - (weights * dw).sum(dim=1, keepdim=True))
            if need_block or need_partial:
                proj = (weights * dw + da * logits).sum(dim=-1) / hidden
                dx_block = torch.empty_like(block_2d)
                dx_partial = torch.empty_like(partial_2d)
                _residual_dx_bwd_kernel[(num_rows, triton.cdiv(hidden, block_h))](
                    block_2d,
                    partial_2d,
                    queries_2d,
                    grad_2d,
                    rstd,
                    weights,
                    da,
                    proj,
                    dx_block,
                    dx_partial,
                    num_rows,
                    num_blocks,
                    hidden,
                    scale,
                    NUM_Q=num_q,
                    Q_PAD=q_pad,
                    BLOCK_H=block_h,
                )
                if need_block:
                    grad_block = dx_block.reshape(block_shape)
                if need_partial:
                    grad_partial = dx_partial.reshape(partial_shape)

        grad_queries = None
        if need_queries:
            da_r = da * rstd.unsqueeze(-1) * scale
            dqueries = torch.zeros((num_q, hidden), device=queries_2d.device, dtype=torch.float32)
            for start in range(0, num_rows, _QUERY_GRAD_ROWS):
                stop = min(start + _QUERY_GRAD_ROWS, num_rows)
                if num_blocks > 0:
                    dqueries.addmm_(
                        da_r[start:stop, :num_blocks].reshape(-1, num_q).transpose(0, 1),
                        block_2d[start:stop].reshape(-1, hidden).float(),
                    )
                dqueries.addmm_(
                    da_r[start:stop, num_blocks].transpose(0, 1),
                    partial_2d[start:stop].float(),
                )
            grad_queries = dqueries.to(queries_2d.dtype)

        return grad_block, grad_partial, grad_queries, None


class _BlockAttentionResidualBlocksFunction(torch.autograd.Function):
    """Zero-copy single-CTA attention residual over ``0..8`` separate ``[B, L, H]`` block tensors."""

    @staticmethod
    def forward(
        ctx,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
        *blocks: torch.Tensor,
    ) -> torch.Tensor:
        hidden = partial_block_states.shape[-1]
        lead_shape = partial_block_states.shape[:-1]
        num_rows = partial_block_states.numel() // hidden
        num_blocks = len(blocks)
        num_q = queries.shape[0]
        total_states = num_blocks + 1
        scale = hidden**-0.5

        if num_rows == 0:
            out = torch.empty((*lead_shape, num_q, hidden), device=partial_block_states.device, dtype=torch.float32)
            ctx.save_for_backward(partial_block_states, queries, *blocks)
            ctx.meta = (num_rows, num_blocks, hidden, num_q, scale, partial_block_states.shape)
            return out

        partial_2d = partial_block_states.contiguous().reshape(num_rows, hidden)
        queries_2d = queries.contiguous().reshape(num_q, hidden)
        blocks_2d = [b.contiguous().reshape(num_rows, hidden) for b in blocks]
        block_dtype = blocks_2d[0].dtype if num_blocks > 0 else queries_2d.dtype
        dummy = _get_dummy_tensor(partial_2d.device, block_dtype)
        b_ptrs = _pad_block_ptrs(blocks_2d, dummy)

        save_stats = any(ctx.needs_input_grad)
        out = torch.empty((num_rows, num_q, hidden), device=partial_2d.device, dtype=torch.float32)
        rstd = (
            torch.empty((num_rows, total_states), device=partial_2d.device, dtype=torch.float32) if save_stats else out
        )
        logits = (
            torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            if save_stats
            else out
        )
        weights = (
            torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            if save_stats
            else out
        )
        single_tile, split_tile, block_h, block_h1, num_warps = _residual_fused_launch(hidden, num_q, False)
        q_pad = _q_pad(num_q)

        _residual_fused_fwd_kernel[(num_rows,)](
            *b_ptrs,
            partial_2d,
            queries_2d,
            queries_2d,
            rstd,
            logits,
            weights,
            rstd,
            out,
            num_rows,
            num_blocks,
            hidden,
            hidden,
            eps,
            0.0,
            scale,
            FUSE_RMS_NORM=False,
            SINGLE_TILE=single_tile,
            SAVE_STATS=save_stats,
            NUM_Q=num_q,
            Q_PAD=q_pad,
            BLOCK_H=block_h,
            SPLIT_TILE=split_tile,
            BLOCK_H1=block_h1,
            num_warps=num_warps,
        )
        if save_stats:
            ctx.save_for_backward(partial_2d, queries_2d, rstd, logits, weights, *blocks_2d)
        ctx.meta = (num_rows, num_blocks, hidden, num_q, scale, partial_block_states.shape)
        return out.reshape(*lead_shape, num_q, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        num_rows, num_blocks, hidden, num_q, scale, partial_shape = ctx.meta
        need_partial, need_queries = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_blocks = ctx.needs_input_grad[3 : 3 + num_blocks]

        if num_rows == 0:
            partial_block_states, queries, *blocks = ctx.saved_tensors
            return (
                torch.zeros_like(partial_block_states) if need_partial else None,
                torch.zeros_like(queries) if need_queries else None,
                None,
                *(torch.zeros_like(b) if need else None for b, need in zip(blocks, need_blocks, strict=True)),
            )

        if not (need_partial or need_queries or any(need_blocks)):
            return (None, None, None, *((None,) * num_blocks))

        partial_2d, queries_2d, rstd, logits, weights, *blocks_2d = ctx.saved_tensors
        total_states = num_blocks + 1
        grad_2d = grad_out.contiguous().reshape(num_rows, num_q, hidden)
        block_dtype = blocks_2d[0].dtype if num_blocks > 0 else queries_2d.dtype
        dummy_b = _get_dummy_tensor(partial_2d.device, block_dtype)
        b_ptrs = _pad_block_ptrs(blocks_2d, dummy_b)

        write_mask = 256 if need_partial else 0
        dx_blocks: list[torch.Tensor | None] = []
        dx_args: list[torch.Tensor] = []
        for idx, (b_2d, need) in enumerate(zip(blocks_2d, need_blocks, strict=True)):
            if need:
                write_mask |= 1 << idx
                buf = torch.empty_like(b_2d)
                dx_blocks.append(buf)
                dx_args.append(buf)
            else:
                dx_blocks.append(None)
                dx_args.append(dummy_b)
        dx_ptrs = _pad_block_ptrs(dx_args, dummy_b)
        dx_partial = torch.empty_like(partial_2d) if need_partial else None
        da = (
            torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            if need_queries
            else rstd
        )
        single_tile, split_tile, block_h, block_h1, num_warps = _residual_fused_launch(hidden, num_q, False)
        q_pad = _q_pad(num_q)

        _residual_fused_bwd_kernel[(num_rows,)](
            *b_ptrs,
            partial_2d,
            queries_2d,
            queries_2d,
            grad_2d,
            rstd,
            logits,
            weights,
            rstd,
            da,
            rstd,
            *dx_ptrs,
            dx_partial if dx_partial is not None else partial_2d,
            partial_2d,
            num_rows,
            num_blocks,
            hidden,
            write_mask,
            hidden,
            scale,
            FUSE_RMS_NORM=False,
            SINGLE_TILE=single_tile,
            HAS_SKIP_DXP=False,
            ACCUM_DX_BLOCKS=False,
            SAVE_DA=need_queries,
            SAVE_DNW=False,
            NUM_Q=num_q,
            Q_PAD=q_pad,
            BLOCK_H=block_h,
            SPLIT_TILE=split_tile,
            BLOCK_H1=block_h1,
            num_warps=num_warps,
        )

        grad_queries = None
        if need_queries:
            da_r = da * rstd.unsqueeze(-1) * scale
            dqueries = torch.zeros((num_q, hidden), device=queries_2d.device, dtype=torch.float32)
            for start in range(0, num_rows, _QUERY_GRAD_ROWS):
                stop = min(start + _QUERY_GRAD_ROWS, num_rows)
                for idx, b_2d in enumerate(blocks_2d):
                    dqueries.addmm_(da_r[start:stop, idx].transpose(0, 1), b_2d[start:stop].float())
                dqueries.addmm_(da_r[start:stop, num_blocks].transpose(0, 1), partial_2d[start:stop].float())
            grad_queries = dqueries.to(queries_2d.dtype)

        return (
            dx_partial.reshape(partial_shape) if dx_partial is not None else None,
            grad_queries,
            None,
            *(dx.reshape(partial_shape) if dx is not None else None for dx in dx_blocks),
        )


class _BlockAttentionResidualBlocksRmsNormFunction(torch.autograd.Function):
    """Zero-copy single-CTA attention residual fused with ``Inkling2RMSNorm`` and output dtype cast, emitting
    contiguous ``[num_q, *lead_shape, hidden]`` in ``out_dtype`` without saving fp32 pre-norm intermediates."""

    @staticmethod
    def forward(
        ctx,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        norm_weights: torch.Tensor,
        eps: float,
        norm_eps: float,
        out_dtype: torch.dtype,
        skip_dxp_box: list[torch.Tensor | None] | None,
        accum_dx_blocks_box: list[list[torch.Tensor | None] | None] | None,
        emit_dx_blocks_box: list[list[torch.Tensor | None] | None] | None,
        emit_block_grad_mask: int,
        emit_last_skip_box: list[torch.Tensor | None] | None,
        *blocks: torch.Tensor,
    ) -> torch.Tensor:
        hidden = partial_block_states.shape[-1]
        lead_shape = partial_block_states.shape[:-1]
        num_rows = partial_block_states.numel() // hidden
        num_blocks = len(blocks)
        num_q = queries.shape[0]
        total_states = num_blocks + 1
        scale = hidden**-0.5

        if num_rows == 0:
            out = torch.empty((num_q, *lead_shape, hidden), device=partial_block_states.device, dtype=out_dtype)
            ctx.save_for_backward(partial_block_states, queries, norm_weights, *blocks)
            ctx.meta = (num_rows, num_blocks, hidden, num_q, scale, partial_block_states.shape, out_dtype)
            ctx.skip_dxp_box = skip_dxp_box
            ctx.accum_dx_blocks_box = accum_dx_blocks_box
            ctx.emit_dx_blocks_box = emit_dx_blocks_box
            ctx.emit_block_grad_mask = emit_block_grad_mask
            ctx.emit_last_skip_box = emit_last_skip_box
            return out

        partial_2d = partial_block_states.contiguous().reshape(num_rows, hidden)
        queries_2d = queries.contiguous().reshape(num_q, hidden)
        norm_w_2d = norm_weights.contiguous().reshape(num_q, hidden)
        blocks_2d = [b.contiguous().reshape(num_rows, hidden) for b in blocks]
        block_dtype = blocks_2d[0].dtype if num_blocks > 0 else out_dtype
        dummy = _get_dummy_tensor(partial_2d.device, block_dtype)
        b_ptrs = _pad_block_ptrs(blocks_2d, dummy)

        save_stats = any(ctx.needs_input_grad) or emit_block_grad_mask != 0
        out = torch.empty((num_q, num_rows, hidden), device=partial_2d.device, dtype=out_dtype)
        rstd = (
            torch.empty((num_rows, total_states), device=partial_2d.device, dtype=torch.float32) if save_stats else out
        )
        logits = (
            torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            if save_stats
            else out
        )
        weights = (
            torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            if save_stats
            else out
        )
        out_rstd = torch.empty((num_rows, num_q), device=partial_2d.device, dtype=torch.float32) if save_stats else out
        single_tile, split_tile, block_h, block_h1, num_warps = _residual_fused_launch(hidden, num_q, True)
        q_pad = _q_pad(num_q)

        _residual_fused_fwd_kernel[(num_rows,)](
            *b_ptrs,
            partial_2d,
            queries_2d,
            norm_w_2d,
            rstd,
            logits,
            weights,
            out_rstd,
            out,
            num_rows,
            num_blocks,
            hidden,
            hidden,
            eps,
            norm_eps,
            scale,
            FUSE_RMS_NORM=True,
            SINGLE_TILE=single_tile,
            SAVE_STATS=save_stats,
            NUM_Q=num_q,
            Q_PAD=q_pad,
            BLOCK_H=block_h,
            SPLIT_TILE=split_tile,
            BLOCK_H1=block_h1,
            num_warps=num_warps,
        )
        if save_stats:
            ctx.save_for_backward(partial_2d, queries_2d, norm_w_2d, rstd, logits, weights, out_rstd, *blocks_2d)
        ctx.meta = (num_rows, num_blocks, hidden, num_q, scale, partial_block_states.shape, out_dtype)
        ctx.skip_dxp_box = skip_dxp_box
        ctx.accum_dx_blocks_box = accum_dx_blocks_box
        ctx.emit_dx_blocks_box = emit_dx_blocks_box
        ctx.emit_block_grad_mask = emit_block_grad_mask
        ctx.emit_last_skip_box = emit_last_skip_box
        return out.reshape(num_q, *lead_shape, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        num_rows, num_blocks, hidden, num_q, scale, partial_shape, out_dtype = ctx.meta
        need_partial, need_queries, need_norm_w = ctx.needs_input_grad[:3]
        need_blocks = ctx.needs_input_grad[11 : 11 + num_blocks]
        emit_mask = ctx.emit_block_grad_mask
        skip_dxp = None
        if ctx.skip_dxp_box is not None:
            skip_dxp = ctx.skip_dxp_box[0]
            ctx.skip_dxp_box[0] = None
        accum_dx = None
        if ctx.accum_dx_blocks_box is not None:
            accum_dx = ctx.accum_dx_blocks_box[0]
            ctx.accum_dx_blocks_box[0] = None

        if num_rows == 0:
            partial_block_states, queries, norm_weights, *blocks = ctx.saved_tensors
            return (
                torch.zeros_like(partial_block_states) if need_partial else None,
                torch.zeros_like(queries) if need_queries else None,
                torch.zeros_like(norm_weights) if need_norm_w else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                *(torch.zeros_like(b) if need else None for b, need in zip(blocks, need_blocks, strict=True)),
            )

        if not (need_partial or need_queries or need_norm_w or any(need_blocks) or emit_mask != 0):
            return (None, None, None, None, None, None, None, None, None, None, None, *((None,) * num_blocks))

        partial_2d, queries_2d, norm_w_2d, rstd, logits, weights, out_rstd, *blocks_2d = ctx.saved_tensors
        total_states = num_blocks + 1
        grad_2d = grad_out.contiguous().reshape(num_q, num_rows, hidden)
        block_dtype = blocks_2d[0].dtype if num_blocks > 0 else out_dtype
        dummy_b = _get_dummy_tensor(partial_2d.device, block_dtype)
        b_ptrs = _pad_block_ptrs(blocks_2d, dummy_b)

        eff_needs = [need or bool((emit_mask >> idx) & 1) for idx, need in enumerate(need_blocks)]
        use_accum = (
            accum_dx is not None
            and len(accum_dx) == num_blocks
            and any(eff_needs)
            and all(
                accum_dx[idx] is not None
                and accum_dx[idx].is_contiguous()
                and accum_dx[idx].device == blocks_2d[idx].device
                and accum_dx[idx].shape == blocks_2d[idx].shape
                and accum_dx[idx].dtype == blocks_2d[idx].dtype
                for idx, need in enumerate(eff_needs)
                if need
            )
        )
        write_mask = 256 if need_partial else 0
        dx_blocks: list[torch.Tensor | None] = []
        dx_args: list[torch.Tensor] = []
        for idx, (b_2d, need) in enumerate(zip(blocks_2d, eff_needs, strict=True)):
            if need:
                write_mask |= 1 << idx
                buf = accum_dx[idx] if use_accum else torch.empty_like(b_2d)
                dx_blocks.append(buf)
                dx_args.append(buf)
            else:
                dx_blocks.append(None)
                dx_args.append(dummy_b)
        dx_ptrs = _pad_block_ptrs(dx_args, dummy_b)
        dx_partial = torch.empty_like(partial_2d) if need_partial else None
        da = (
            torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            if need_queries
            else rstd
        )
        dnw_partial = (
            torch.zeros((_DNW_STRIPES, num_q, hidden), device=partial_2d.device, dtype=torch.float32)
            if need_norm_w
            else rstd
        )
        single_tile, split_tile, block_h, block_h1, num_warps = _residual_fused_launch(hidden, num_q, True)
        q_pad = _q_pad(num_q)

        has_skip_dxp = skip_dxp is not None and need_partial
        skip_dxp_2d = skip_dxp.contiguous().reshape(num_rows, hidden) if has_skip_dxp else partial_2d
        _residual_fused_bwd_kernel[(num_rows,)](
            *b_ptrs,
            partial_2d,
            queries_2d,
            norm_w_2d,
            grad_2d,
            rstd,
            logits,
            weights,
            out_rstd,
            da,
            dnw_partial,
            *dx_ptrs,
            dx_partial if dx_partial is not None else partial_2d,
            skip_dxp_2d,
            num_rows,
            num_blocks,
            hidden,
            write_mask,
            hidden,
            scale,
            FUSE_RMS_NORM=True,
            SINGLE_TILE=single_tile,
            HAS_SKIP_DXP=has_skip_dxp,
            ACCUM_DX_BLOCKS=use_accum,
            SAVE_DA=need_queries,
            SAVE_DNW=need_norm_w,
            NUM_Q=num_q,
            Q_PAD=q_pad,
            BLOCK_H=block_h,
            SPLIT_TILE=split_tile,
            BLOCK_H1=block_h1,
            num_warps=num_warps,
        )

        # Fallback accumulation if accum_dx was only partially populated (never drop an emitted block grad).
        if accum_dx is not None and not use_accum:
            for idx, need in enumerate(eff_needs):
                if need and idx < len(accum_dx) and accum_dx[idx] is not None:
                    dx_blocks[idx].add_(accum_dx[idx])

        grad_queries = None
        if need_queries:
            da_r = da * rstd.unsqueeze(-1) * scale
            dqueries = torch.zeros((num_q, hidden), device=queries_2d.device, dtype=torch.float32)
            for start in range(0, num_rows, _QUERY_GRAD_ROWS):
                stop = min(start + _QUERY_GRAD_ROWS, num_rows)
                for idx, b_2d in enumerate(blocks_2d):
                    dqueries.addmm_(da_r[start:stop, idx].transpose(0, 1), b_2d[start:stop].float())
                dqueries.addmm_(da_r[start:stop, num_blocks].transpose(0, 1), partial_2d[start:stop].float())
            grad_queries = dqueries.to(queries_2d.dtype)

        grad_norm_w = dnw_partial.sum(dim=0).to(norm_w_2d.dtype) if need_norm_w else None

        ret_dx_blocks: list[torch.Tensor | None] = [
            dx.reshape(partial_shape) if (dx is not None and need) else None
            for dx, need in zip(dx_blocks, need_blocks, strict=True)
        ]
        if emit_mask != 0:
            n_shared = num_blocks - 1 if ctx.emit_last_skip_box is not None else num_blocks
            if ctx.emit_last_skip_box is not None and num_blocks > 0 and ((emit_mask >> (num_blocks - 1)) & 1):
                ctx.emit_last_skip_box[0] = dx_blocks[num_blocks - 1].reshape(partial_shape)
                ret_dx_blocks[num_blocks - 1] = None
            if ctx.emit_dx_blocks_box is not None:
                ctx.emit_dx_blocks_box[0] = [
                    dx_blocks[idx] if ((emit_mask >> idx) & 1) else None for idx in range(n_shared)
                ]
                for idx in range(n_shared):
                    if (emit_mask >> idx) & 1:
                        ret_dx_blocks[idx] = None

        return (
            dx_partial.reshape(partial_shape) if dx_partial is not None else None,
            grad_queries,
            grad_norm_w,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            *ret_dx_blocks,
        )


@triton.jit(do_not_specialize=["num_rows"])
def _dual_norm_cat_fwd_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    rstd_a_ptr,
    rstd_b_ptr,
    num_rows,
    hidden,
    eps,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Unweighted RMSNorm of ``a`` and ``b`` concatenated along the last dim into ``out``."""
    row = tl.program_id(0).to(tl.int64)
    in_base = row * hidden
    out_a_base = row * (2 * hidden)
    out_b_base = out_a_base + hidden
    out_dtype = out_ptr.dtype.element_ty

    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd_a = tl.rsqrt(tl.sum(a * a, axis=0) / hidden + eps)
        rstd_b = tl.rsqrt(tl.sum(b * b, axis=0) / hidden + eps)
        tl.store(rstd_a_ptr + row, rstd_a)
        tl.store(rstd_b_ptr + row, rstd_b)
        tl.store(out_ptr + out_a_base + cols, (a * rstd_a).to(out_dtype), mask=in_col)
        tl.store(out_ptr + out_b_base + cols, (b * rstd_b).to(out_dtype), mask=in_col)
    else:
        sq_a = tl.zeros((BLOCK_H,), dtype=tl.float32)
        sq_b = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            sq_a += a * a
            sq_b += b * b
        rstd_a = tl.rsqrt(tl.sum(sq_a, axis=0) / hidden + eps)
        rstd_b = tl.rsqrt(tl.sum(sq_b, axis=0) / hidden + eps)
        tl.store(rstd_a_ptr + row, rstd_a)
        tl.store(rstd_b_ptr + row, rstd_b)

        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(out_ptr + out_a_base + cols, (a * rstd_a).to(out_dtype), mask=in_col)
            tl.store(out_ptr + out_b_base + cols, (b * rstd_b).to(out_dtype), mask=in_col)


@triton.jit(do_not_specialize=["num_rows"])
def _dual_norm_cat_bwd_kernel(
    a_ptr,
    b_ptr,
    grad_out_ptr,
    rstd_a_ptr,
    rstd_b_ptr,
    da_ptr,
    db_ptr,
    num_rows,
    hidden,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Unweighted RMSNorm backward for both concatenated halves."""
    row = tl.program_id(0).to(tl.int64)
    in_base = row * hidden
    out_a_base = row * (2 * hidden)
    out_b_base = out_a_base + hidden
    rstd_a = tl.load(rstd_a_ptr + row)
    rstd_b = tl.load(rstd_b_ptr + row)

    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
        ga = tl.load(grad_out_ptr + out_a_base + cols, mask=in_col, other=0.0).to(tl.float32)
        gb = tl.load(grad_out_ptr + out_b_base + cols, mask=in_col, other=0.0).to(tl.float32)
        coeff_a = rstd_a * rstd_a * rstd_a * tl.sum(ga * a, axis=0) / hidden
        coeff_b = rstd_b * rstd_b * rstd_b * tl.sum(gb * b, axis=0) / hidden
        tl.store(da_ptr + in_base + cols, (ga * rstd_a - a * coeff_a).to(da_ptr.dtype.element_ty), mask=in_col)
        tl.store(db_ptr + in_base + cols, (gb * rstd_b - b * coeff_b).to(db_ptr.dtype.element_ty), mask=in_col)
    else:
        dot_a = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dot_b = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            ga = tl.load(grad_out_ptr + out_a_base + cols, mask=in_col, other=0.0).to(tl.float32)
            gb = tl.load(grad_out_ptr + out_b_base + cols, mask=in_col, other=0.0).to(tl.float32)
            dot_a += ga * a
            dot_b += gb * b
        coeff_a = rstd_a * rstd_a * rstd_a * tl.sum(dot_a, axis=0) / hidden
        coeff_b = rstd_b * rstd_b * rstd_b * tl.sum(dot_b, axis=0) / hidden

        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            ga = tl.load(grad_out_ptr + out_a_base + cols, mask=in_col, other=0.0).to(tl.float32)
            gb = tl.load(grad_out_ptr + out_b_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(da_ptr + in_base + cols, (ga * rstd_a - a * coeff_a).to(da_ptr.dtype.element_ty), mask=in_col)
            tl.store(db_ptr + in_base + cols, (gb * rstd_b - b * coeff_b).to(db_ptr.dtype.element_ty), mask=in_col)


class _DualNormCatFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        hidden = a.shape[-1]
        lead_shape = a.shape[:-1]
        num_rows = a.numel() // hidden
        a_2d = a.contiguous().reshape(num_rows, hidden)
        b_2d = b.contiguous().reshape(num_rows, hidden)
        out = torch.empty((num_rows, 2 * hidden), device=a.device, dtype=out_dtype)
        rstd_a = torch.empty((num_rows,), device=a.device, dtype=torch.float32)
        rstd_b = torch.empty((num_rows,), device=a.device, dtype=torch.float32)
        if num_rows > 0:
            single_pass, block_h, num_warps = _dual_norm_launch(hidden)
            _dual_norm_cat_fwd_kernel[(num_rows,)](
                a_2d,
                b_2d,
                out,
                rstd_a,
                rstd_b,
                num_rows,
                hidden,
                eps,
                SINGLE_PASS=single_pass,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
        ctx.save_for_backward(a_2d, b_2d, rstd_a, rstd_b)
        ctx.shapes = (a.shape, b.shape, num_rows, hidden)
        return out.reshape(*lead_shape, 2 * hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_2d, b_2d, rstd_a, rstd_b = ctx.saved_tensors
        a_shape, b_shape, num_rows, hidden = ctx.shapes
        da = torch.empty_like(a_2d)
        db = torch.empty_like(b_2d)
        if num_rows > 0:
            grad_2d = grad_out.contiguous().reshape(num_rows, 2 * hidden)
            single_pass, block_h, num_warps = _dual_norm_launch(hidden)
            _dual_norm_cat_bwd_kernel[(num_rows,)](
                a_2d,
                b_2d,
                grad_2d,
                rstd_a,
                rstd_b,
                da,
                db,
                num_rows,
                hidden,
                SINGLE_PASS=single_pass,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
        return (
            da.reshape(a_shape) if ctx.needs_input_grad[0] else None,
            db.reshape(b_shape) if ctx.needs_input_grad[1] else None,
            None,
            None,
        )


@triton.jit(do_not_specialize=["n_elements"])
def _tanh_gate_blend_fwd_kernel(h_ptr, msg_ptr, f_ptr, m_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    m = tanh(tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    tl.store(out_ptr + offs, (1.0 - f) * h + m * msg, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _tanh_gate_blend_bwd_kernel(
    h_ptr,
    msg_ptr,
    f_ptr,
    m_ptr,
    dy_ptr,
    dh_ptr,
    dmsg_ptr,
    df_ptr,
    dm_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    m = tanh(tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(dh_ptr + offs, (dy * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dmsg_ptr + offs, (dy * m).to(dmsg_ptr.dtype.element_ty), mask=mask)
    tl.store(df_ptr + offs, (-dy * h * (1.0 - f * f)).to(df_ptr.dtype.element_ty), mask=mask)
    tl.store(dm_ptr + offs, (dy * msg * (1.0 - m * m)).to(dm_ptr.dtype.element_ty), mask=mask)


class _TanhGateBlendFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, message_logits: torch.Tensor
    ) -> torch.Tensor:
        hidden_c = hidden.contiguous()
        message_c = message.contiguous()
        forget_c = forget_logits.contiguous()
        msg_logits_c = message_logits.contiguous()
        n_elements = hidden_c.numel()
        out = torch.empty(hidden_c.shape, device=hidden_c.device, dtype=torch.float32)
        if n_elements > 0:
            _tanh_gate_blend_fwd_kernel[(triton.cdiv(n_elements, _BLEND_BLOCK),)](
                hidden_c, message_c, forget_c, msg_logits_c, out, n_elements, BLOCK=_BLEND_BLOCK
            )
        ctx.save_for_backward(hidden_c, message_c, forget_c, msg_logits_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        hidden_c, message_c, forget_c, msg_logits_c = ctx.saved_tensors
        n_elements = hidden_c.numel()
        dh = torch.empty_like(hidden_c)
        dmsg = torch.empty_like(message_c)
        df = torch.empty_like(forget_c)
        dm = torch.empty_like(msg_logits_c)
        if n_elements > 0:
            _tanh_gate_blend_bwd_kernel[(triton.cdiv(n_elements, _BLEND_BLOCK),)](
                hidden_c,
                message_c,
                forget_c,
                msg_logits_c,
                grad_out.contiguous(),
                dh,
                dmsg,
                df,
                dm,
                n_elements,
                BLOCK=_BLEND_BLOCK,
            )
        return (
            dh if ctx.needs_input_grad[0] else None,
            dmsg if ctx.needs_input_grad[1] else None,
            df if ctx.needs_input_grad[2] else None,
            dm if ctx.needs_input_grad[3] else None,
        )


def supports_fused_attention_residual(*tensors: torch.Tensor) -> bool:
    return all(t.is_cuda and t.dtype in _SUPPORTED_DTYPES for t in tensors)


def supports_fused_residual_blocks_rms_norm(
    blocks: tuple[torch.Tensor, ...],
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    norm_weights: tuple[torch.Tensor, ...],
    out_dtype: torch.dtype,
) -> bool:
    """Whether :func:`fused_attention_residual_blocks_rms_norm` supports these tensors."""
    device = partial_block_states.device
    return (
        len(blocks) <= _MAX_DIRECT_BLOCKS
        and (len(blocks) <= 1 or all(b.dtype == blocks[0].dtype for b in blocks))
        and all(b.device == device and b.shape == partial_block_states.shape for b in blocks)
        and queries.device == device
        and not hasattr(queries, "_local_tensor")
        and out_dtype in _SUPPORTED_DTYPES
        and len(norm_weights) == queries.shape[0]
        and all(
            w.ndim == 1
            and w.shape[0] == partial_block_states.shape[-1]
            and w.dtype == norm_weights[0].dtype
            and w.device == device
            and not hasattr(w, "_local_tensor")
            for w in norm_weights
        )
        and supports_fused_attention_residual(partial_block_states, queries, *norm_weights, *blocks)
    )


def fused_attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``softmax((norm([block_states, partial]) @ queries.T) * H^-0.5).T @ norm([block_states, partial])`` in fp32."""
    return _BlockAttentionResidualFunction.apply(block_states, partial_block_states, queries, float(eps))


def fused_attention_residual_blocks(
    partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float, *blocks: torch.Tensor
) -> torch.Tensor:
    """Zero-copy attention residual over separate ``[B, L, H]`` block tensors without ``torch.cat``."""
    if len(blocks) <= _MAX_DIRECT_BLOCKS and (len(blocks) <= 1 or all(b.dtype == blocks[0].dtype for b in blocks)):
        return _BlockAttentionResidualBlocksFunction.apply(partial_block_states, queries, float(eps), *blocks)
    stacked = torch.stack(blocks, dim=-2)
    return _BlockAttentionResidualFunction.apply(stacked, partial_block_states, queries, float(eps))


def fused_attention_residual_blocks_rms_norm(
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    norm_weights: torch.Tensor,
    eps: float,
    norm_eps: float,
    out_dtype: torch.dtype,
    *blocks: torch.Tensor,
    skip_dxp_box: list[torch.Tensor | None] | None = None,
    accum_dx_blocks_box: list[list[torch.Tensor | None] | None] | None = None,
    emit_dx_blocks_box: list[list[torch.Tensor | None] | None] | None = None,
    emit_block_grad_mask: int = 0,
    emit_last_skip_box: list[torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Fused zero-copy attention residual + ``Inkling2RMSNorm`` + cast returning contiguous ``[num_q, *lead, H]``."""
    return _BlockAttentionResidualBlocksRmsNormFunction.apply(
        partial_block_states,
        queries,
        norm_weights,
        float(eps),
        float(norm_eps),
        out_dtype,
        skip_dxp_box,
        accum_dx_blocks_box,
        emit_dx_blocks_box,
        int(emit_block_grad_mask),
        emit_last_skip_box,
        *blocks,
    )


def fused_dual_norm_cat(a: torch.Tensor, b: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``cat([norm(a.float()), norm(b.float())], dim=-1).to(out_dtype)`` without fp32 intermediates."""
    return _DualNormCatFunction.apply(a, b, float(eps), out_dtype)


def fused_tanh_gate_blend(
    hidden: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, message_logits: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget_logits)) * hidden + tanh(message_logits) * message`` in fp32."""
    return _TanhGateBlendFunction.apply(hidden, message, forget_logits, message_logits)


def warm_inkling2_residual_kernels(
    device: torch.device,
    block_dtype: torch.dtype,
    query_dtype: torch.dtype,
    hidden: int,
    query_counts: tuple[int, ...],
    eps: float,
    *,
    with_message_gate: bool = False,
) -> None:
    """Compile the attention-residual kernels (and Mini's message-gate kernels) for one row, forward and backward."""
    if device.type != "cuda" or block_dtype not in _SUPPORTED_DTYPES or query_dtype not in _SUPPORTED_DTYPES:
        return
    with torch.enable_grad():
        for num_q in sorted(set(query_counts)):
            block = torch.zeros(1, 1, hidden, device=device, dtype=block_dtype, requires_grad=True)
            for partial_dtype in {block_dtype, torch.float32}:
                partial = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
                for req_q in (True, False):
                    queries = torch.zeros(num_q, hidden, device=device, dtype=query_dtype, requires_grad=req_q)
                    out = fused_attention_residual(block, partial, queries, eps)
                    targets = (block, partial, queries) if req_q else (block, partial)
                    torch.autograd.grad(out.sum(), targets)
                with torch.no_grad():
                    fused_attention_residual(
                        block.detach(),
                        partial.detach(),
                        torch.zeros(num_q, hidden, device=device, dtype=query_dtype),
                        eps,
                    )
                blk_1 = torch.zeros(1, hidden, device=device, dtype=block_dtype, requires_grad=True)
                for nw_dtype in {block_dtype, torch.float32}:
                    with torch.no_grad():
                        fused_attention_residual_blocks_rms_norm(
                            partial.detach(),
                            torch.zeros(num_q, hidden, device=device, dtype=query_dtype),
                            torch.ones(num_q, hidden, device=device, dtype=nw_dtype),
                            eps,
                            eps,
                            block_dtype,
                            blk_1.detach(),
                        )
                    for req_q, req_nw in ((False, False), (True, True)):
                        queries_f = torch.zeros(num_q, hidden, device=device, dtype=query_dtype, requires_grad=req_q)
                        norm_w = torch.ones(num_q, hidden, device=device, dtype=nw_dtype, requires_grad=req_nw)
                        out_rn = fused_attention_residual_blocks_rms_norm(
                            partial, queries_f, norm_w, eps, eps, block_dtype, blk_1
                        )
                        rn_targets = (partial, blk_1, queries_f, norm_w) if req_q else (partial, blk_1)
                        torch.autograd.grad(out_rn.sum(), rn_targets)
                        accum_box: list[list[torch.Tensor | None] | None] = [
                            [torch.zeros(1, hidden, device=device, dtype=block_dtype)]
                        ]
                        out_rn_acc = fused_attention_residual_blocks_rms_norm(
                            partial, queries_f, norm_w, eps, eps, block_dtype, blk_1, accum_dx_blocks_box=accum_box
                        )
                        torch.autograd.grad(out_rn_acc.sum(), rn_targets)
                        skip_box: list[torch.Tensor | None] = [
                            torch.zeros(1, hidden, device=device, dtype=block_dtype)
                        ]
                        out_rn_skip = fused_attention_residual_blocks_rms_norm(
                            partial, queries_f, norm_w, eps, eps, block_dtype, blk_1, skip_dxp_box=skip_box
                        )
                        torch.autograd.grad(out_rn_skip.sum(), rn_targets)
                        if partial_dtype == block_dtype:
                            accum_box2: list[list[torch.Tensor | None] | None] = [
                                [torch.zeros(1, hidden, device=device, dtype=block_dtype)]
                            ]
                            skip_box2: list[torch.Tensor | None] = [
                                torch.zeros(1, hidden, device=device, dtype=block_dtype)
                            ]
                            out_rn_both = fused_attention_residual_blocks_rms_norm(
                                partial,
                                queries_f,
                                norm_w,
                                eps,
                                eps,
                                block_dtype,
                                blk_1,
                                skip_dxp_box=skip_box2,
                                accum_dx_blocks_box=accum_box2,
                            )
                            torch.autograd.grad(out_rn_both.sum(), rn_targets)
        if with_message_gate:
            for h_dtype in {block_dtype, torch.float32}:
                h = torch.zeros(1, hidden, device=device, dtype=h_dtype, requires_grad=True)
                msg = torch.zeros(1, hidden, device=device, dtype=torch.float32, requires_grad=True)
                for proj_dtype in {block_dtype, torch.float32}:
                    normed = fused_dual_norm_cat(h, msg, eps, proj_dtype)
                    torch.autograd.grad(normed.sum(), (h, msg))
                    f_log = torch.zeros(1, hidden, device=device, dtype=proj_dtype, requires_grad=True)
                    m_log = torch.zeros(1, hidden, device=device, dtype=proj_dtype, requires_grad=True)
                    blended = fused_tanh_gate_blend(h, msg, f_log, m_log)
                    torch.autograd.grad(blended.sum(), (h, msg, f_log, m_log))
