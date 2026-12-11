"""Triton kernels for MLA query rotary + llama-4 logarithmic scale and KV rotary + head expansion. Each program owns
disjoint output elements with no atomics, so runs stay deterministic, and token counts are unspecialized so one
warm-up compiles the binary every sequence length uses."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_Q_HEAD_TILE = 8
_KV_HEAD_TILE = 8
_MIN_SKIP_DV_COPY_TOKENS = 2048
_use_unified_fwd = True
_use_unified_bwd = True


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "num_heads",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
        "pos_b_stride",
        "pos_s_stride",
    ]
)
def _mla_q_rope_scale_fwd_kernel(
    q_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_ptr,
    n_tokens,
    seq_len,
    num_heads,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    pos_b_stride,
    pos_s_stride,
    d_nope,
    d_rope,
    beta,
    orig_max_pe,
    INTERLEAVE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE_HALF: tl.constexpr,
):
    """2-D head-tiled Q rotary + llama-4 log scale with coalesced interleaved-in ``tl.split``."""
    token = tl.program_id(0).to(tl.int64)
    head_start = tl.program_id(1).to(tl.int64) * HEAD_TILE
    if token >= n_tokens or head_start >= num_heads:
        return
    batch_idx = token // seq_len
    seq_idx = token - batch_idx * seq_len
    d_q = d_nope + d_rope
    half_rope = d_rope // 2
    cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
    sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride
    pos_off = batch_idx * pos_b_stride + seq_idx * pos_s_stride
    out_dtype = out_ptr.dtype.element_ty

    pos_val = tl.load(pos_ptr + pos_off).to(tl.float32)
    scale = (1.0 + beta * tl.math.log(1.0 + tl.math.floor(pos_val / orig_max_pe))).to(out_dtype).to(tl.float32)

    heads = head_start + tl.arange(0, HEAD_TILE)
    h_mask = heads < num_heads
    q_rows = (token * num_heads + heads) * d_q

    nope_off = tl.arange(0, BLOCK_NOPE)
    nope_mask = h_mask[:, None] & (nope_off < d_nope)[None, :]
    q_nope = tl.load(q_ptr + q_rows[:, None] + nope_off[None, :], mask=nope_mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + q_rows[:, None] + nope_off[None, :], (q_nope * scale).to(out_dtype), mask=nope_mask)

    j = tl.arange(0, BLOCK_ROPE_HALF)
    j_mask = j < half_rope
    j_mask_2d = h_mask[:, None] & j_mask[None, :]
    if INTERLEAVE:
        rot_cols = tl.arange(0, 2 * BLOCK_ROPE_HALF)
        rot_mask_2d = h_mask[:, None] & (rot_cols < d_rope)[None, :]
        q_pair = tl.load(q_ptr + q_rows[:, None] + d_nope + rot_cols[None, :], mask=rot_mask_2d, other=0.0).to(
            tl.float32
        )
        q1, q2 = tl.split(tl.reshape(q_pair, (HEAD_TILE, BLOCK_ROPE_HALF, 2)))
        c = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        r1 = (q1 * c[None, :] - q2 * s[None, :]).to(out_dtype).to(tl.float32)
        r2 = (q2 * c[None, :] + q1 * s[None, :]).to(out_dtype).to(tl.float32)
    else:
        q1 = tl.load(q_ptr + q_rows[:, None] + d_nope + j[None, :], mask=j_mask_2d, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + q_rows[:, None] + d_nope + half_rope + j[None, :], mask=j_mask_2d, other=0.0).to(
            tl.float32
        )
        c1 = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        r1 = (q1 * c1[None, :] - q2 * s1[None, :]).to(out_dtype).to(tl.float32)
        r2 = (q2 * c2[None, :] + q1 * s2[None, :]).to(out_dtype).to(tl.float32)
    tl.store(out_ptr + q_rows[:, None] + d_nope + j[None, :], (r1 * scale).to(out_dtype), mask=j_mask_2d)
    tl.store(out_ptr + q_rows[:, None] + d_nope + half_rope + j[None, :], (r2 * scale).to(out_dtype), mask=j_mask_2d)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "num_heads",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
        "pos_b_stride",
        "pos_s_stride",
    ]
)
def _mla_q_rope_scale_bwd_kernel(
    dy_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dq_ptr,
    n_tokens,
    seq_len,
    num_heads,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    pos_b_stride,
    pos_s_stride,
    d_nope,
    d_rope,
    beta,
    orig_max_pe,
    INTERLEAVE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE_HALF: tl.constexpr,
):
    """2-D head-tiled Q rotary + llama-4 log scale backward with coalesced interleaved-out ``tl.join``."""
    token = tl.program_id(0).to(tl.int64)
    head_start = tl.program_id(1).to(tl.int64) * HEAD_TILE
    if token >= n_tokens or head_start >= num_heads:
        return
    batch_idx = token // seq_len
    seq_idx = token - batch_idx * seq_len
    d_q = d_nope + d_rope
    half_rope = d_rope // 2
    cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
    sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride
    pos_off = batch_idx * pos_b_stride + seq_idx * pos_s_stride
    out_dtype = dq_ptr.dtype.element_ty

    pos_val = tl.load(pos_ptr + pos_off).to(tl.float32)
    scale = (1.0 + beta * tl.math.log(1.0 + tl.math.floor(pos_val / orig_max_pe))).to(out_dtype).to(tl.float32)

    heads = head_start + tl.arange(0, HEAD_TILE)
    h_mask = heads < num_heads
    q_rows = (token * num_heads + heads) * d_q

    nope_off = tl.arange(0, BLOCK_NOPE)
    nope_mask = h_mask[:, None] & (nope_off < d_nope)[None, :]
    dy_nope = tl.load(dy_ptr + q_rows[:, None] + nope_off[None, :], mask=nope_mask, other=0.0).to(tl.float32)
    tl.store(dq_ptr + q_rows[:, None] + nope_off[None, :], (dy_nope * scale).to(out_dtype), mask=nope_mask)

    j = tl.arange(0, BLOCK_ROPE_HALF)
    j_mask = j < half_rope
    j_mask_2d = h_mask[:, None] & j_mask[None, :]
    dy1 = (
        tl.load(dy_ptr + q_rows[:, None] + d_nope + j[None, :], mask=j_mask_2d, other=0.0).to(tl.float32) * scale
    ).to(out_dtype)
    dy2 = (
        tl.load(dy_ptr + q_rows[:, None] + d_nope + half_rope + j[None, :], mask=j_mask_2d, other=0.0).to(tl.float32)
        * scale
    ).to(out_dtype)
    dy1_f, dy2_f = dy1.to(tl.float32), dy2.to(tl.float32)
    if INTERLEAVE:
        c = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        dq1 = (dy1_f * c[None, :] + dy2_f * s[None, :]).to(out_dtype)
        dq2 = (-dy1_f * s[None, :] + dy2_f * c[None, :]).to(out_dtype)
        rot_cols = tl.arange(0, 2 * BLOCK_ROPE_HALF)
        rot_mask_2d = h_mask[:, None] & (rot_cols < d_rope)[None, :]
        dq_pair = tl.reshape(tl.join(dq1, dq2), (HEAD_TILE, 2 * BLOCK_ROPE_HALF))
        tl.store(dq_ptr + q_rows[:, None] + d_nope + rot_cols[None, :], dq_pair, mask=rot_mask_2d)
    else:
        c1 = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        dq1 = (dy1_f * c1[None, :] + dy2_f * s2[None, :]).to(out_dtype)
        dq2 = (-dy1_f * s1[None, :] + dy2_f * c2[None, :]).to(out_dtype)
        tl.store(dq_ptr + q_rows[:, None] + d_nope + j[None, :], dq1, mask=j_mask_2d)
        tl.store(dq_ptr + q_rows[:, None] + d_nope + half_rope + j[None, :], dq2, mask=j_mask_2d)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "num_heads",
        "kr_b_stride",
        "kr_s_stride",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
    ]
)
def _mla_kv_rope_expand_fwd_kernel(
    kv_b_ptr,
    k_rot_ptr,
    cos_ptr,
    sin_ptr,
    k_out_ptr,
    v_out_ptr,
    n_tokens,
    seq_len,
    num_heads,
    kr_b_stride,
    kr_s_stride,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    d_nope,
    d_rope,
    d_v,
    INTERLEAVE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE_HALF: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head_start = tl.program_id(1).to(tl.int64) * HEAD_TILE
    if token >= n_tokens or head_start >= num_heads:
        return
    batch_idx = token // seq_len
    seq_idx = token - batch_idx * seq_len
    half_rope = d_rope // 2
    d_kv = d_nope + d_v
    d_k = d_nope + d_rope
    kr_row = batch_idx * kr_b_stride + seq_idx * kr_s_stride
    cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
    sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride
    out_dtype = k_out_ptr.dtype.element_ty

    j = tl.arange(0, BLOCK_ROPE_HALF)
    j_mask = j < half_rope
    if INTERLEAVE:
        rot_cols = tl.arange(0, 2 * BLOCK_ROPE_HALF)
        k_pair = tl.load(k_rot_ptr + kr_row + rot_cols, mask=rot_cols < d_rope, other=0.0).to(tl.float32)
        k1, k2 = tl.split(tl.reshape(k_pair, (BLOCK_ROPE_HALF, 2)))
        c = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        kr1 = (k1 * c - k2 * s).to(out_dtype)
        kr2 = (k2 * c + k1 * s).to(out_dtype)
    else:
        k1 = tl.load(k_rot_ptr + kr_row + j, mask=j_mask, other=0.0).to(tl.float32)
        k2 = tl.load(k_rot_ptr + kr_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        kr1 = (k1 * c1 - k2 * s1).to(out_dtype)
        kr2 = (k2 * c2 + k1 * s2).to(out_dtype)

    heads = head_start + tl.arange(0, HEAD_TILE)
    h_mask = heads < num_heads
    idxs = token * num_heads + heads
    kv_rows = idxs * d_kv
    k_rows = idxs * d_k
    v_rows = idxs * d_v

    nope_off = tl.arange(0, BLOCK_NOPE)
    nope_mask = h_mask[:, None] & (nope_off < d_nope)[None, :]
    k_nope = tl.load(kv_b_ptr + kv_rows[:, None] + nope_off[None, :], mask=nope_mask)
    tl.store(k_out_ptr + k_rows[:, None] + nope_off[None, :], k_nope, mask=nope_mask)

    j_mask_2d = h_mask[:, None] & j_mask[None, :]
    tl.store(
        k_out_ptr + k_rows[:, None] + d_nope + j[None, :],
        tl.broadcast_to(kr1[None, :], (HEAD_TILE, BLOCK_ROPE_HALF)),
        mask=j_mask_2d,
    )
    tl.store(
        k_out_ptr + k_rows[:, None] + d_nope + half_rope + j[None, :],
        tl.broadcast_to(kr2[None, :], (HEAD_TILE, BLOCK_ROPE_HALF)),
        mask=j_mask_2d,
    )

    v_off = tl.arange(0, BLOCK_V)
    v_mask = h_mask[:, None] & (v_off < d_v)[None, :]
    v_vals = tl.load(kv_b_ptr + kv_rows[:, None] + d_nope + v_off[None, :], mask=v_mask)
    tl.store(v_out_ptr + v_rows[:, None] + v_off[None, :], v_vals, mask=v_mask)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "num_heads",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
    ]
)
def _mla_kv_rope_expand_bwd_kernel(
    dk_ptr,
    dv_ptr,
    cos_ptr,
    sin_ptr,
    dkv_b_ptr,
    dk_rot_ptr,
    n_tokens,
    seq_len,
    num_heads,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    d_nope,
    d_rope,
    d_v,
    INTERLEAVE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE_HALF: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    if token >= n_tokens:
        return
    batch_idx = token // seq_len
    seq_idx = token - batch_idx * seq_len
    half_rope = d_rope // 2
    d_kv = d_nope + d_v
    d_k = d_nope + d_rope
    cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
    sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride
    dk_rot_row = token * d_rope
    out_dtype = dk_rot_ptr.dtype.element_ty

    nope_off = tl.arange(0, BLOCK_NOPE)
    j = tl.arange(0, BLOCK_ROPE_HALF)
    j_mask = j < half_rope
    v_off = tl.arange(0, BLOCK_V)

    acc1 = tl.zeros((BLOCK_ROPE_HALF,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_ROPE_HALF,), dtype=tl.float32)

    head_base = token * num_heads
    for h_start in range(0, num_heads, HEAD_TILE):
        heads = h_start + tl.arange(0, HEAD_TILE)
        h_mask = heads < num_heads
        idxs = head_base + heads
        kv_rows = idxs * d_kv
        k_rows = idxs * d_k
        v_rows = idxs * d_v

        nope_mask = h_mask[:, None] & (nope_off < d_nope)[None, :]
        dk_nope = tl.load(dk_ptr + k_rows[:, None] + nope_off[None, :], mask=nope_mask)
        tl.store(dkv_b_ptr + kv_rows[:, None] + nope_off[None, :], dk_nope, mask=nope_mask)

        v_mask = h_mask[:, None] & (v_off < d_v)[None, :]
        dv_vals = tl.load(dv_ptr + v_rows[:, None] + v_off[None, :], mask=v_mask)
        tl.store(dkv_b_ptr + kv_rows[:, None] + d_nope + v_off[None, :], dv_vals, mask=v_mask)

        j_mask_2d = h_mask[:, None] & j_mask[None, :]
        acc1 += tl.sum(
            tl.load(dk_ptr + k_rows[:, None] + d_nope + j[None, :], mask=j_mask_2d, other=0.0).to(tl.float32),
            axis=0,
        )
        acc2 += tl.sum(
            tl.load(dk_ptr + k_rows[:, None] + d_nope + half_rope + j[None, :], mask=j_mask_2d, other=0.0).to(
                tl.float32
            ),
            axis=0,
        )

    if INTERLEAVE:
        c = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        dk1 = (acc1 * c + acc2 * s).to(out_dtype)
        dk2 = (-acc1 * s + acc2 * c).to(out_dtype)
        rot_cols = tl.arange(0, 2 * BLOCK_ROPE_HALF)
        dk_pair = tl.reshape(tl.join(dk1, dk2), (2 * BLOCK_ROPE_HALF,))
        tl.store(dk_rot_ptr + dk_rot_row + rot_cols, dk_pair, mask=rot_cols < d_rope)
    else:
        c1 = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        dk1 = (acc1 * c1 + acc2 * s2).to(out_dtype)
        dk2 = (-acc1 * s1 + acc2 * c2).to(out_dtype)
        tl.store(dk_rot_ptr + dk_rot_row + j, dk1, mask=j_mask)
        tl.store(dk_rot_ptr + dk_rot_row + half_rope + j, dk2, mask=j_mask)


@triton.jit
def _load_opt_mask(ptr, mask, EVEN: tl.constexpr, EVICT_FIRST: tl.constexpr):
    if EVEN:
        if EVICT_FIRST:
            return tl.load(ptr, eviction_policy="evict_first")
        return tl.load(ptr)
    if EVICT_FIRST:
        return tl.load(ptr, mask=mask, other=0.0, eviction_policy="evict_first")
    return tl.load(ptr, mask=mask, other=0.0)


@triton.jit
def _store_opt_mask(ptr, val, mask, EVEN: tl.constexpr, EVICT_FIRST: tl.constexpr):
    if EVEN:
        if EVICT_FIRST:
            tl.store(ptr, val, eviction_policy="evict_first")
        else:
            tl.store(ptr, val)
    elif EVICT_FIRST:
        tl.store(ptr, val, mask=mask, eviction_policy="evict_first")
    else:
        tl.store(ptr, val, mask=mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "seq_shift",
        "kr_b_stride",
        "kr_s_stride",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
        "pos_b_stride",
        "pos_s_stride",
    ]
)
def _mla_qkv_rope_scale_expand_fwd_kernel(
    q_ptr,
    kv_b_ptr,
    k_rot_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    seq_len,
    seq_shift,
    kr_b_stride,
    kr_s_stride,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    pos_b_stride,
    pos_s_stride,
    beta,
    orig_max_pe,
    NUM_HEADS: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    D_V: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    IN_PLACE_Q: tl.constexpr,
    ZERO_COPY_V: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    EVEN_DIMS: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    N_HEAD_TILES: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE_HALF: tl.constexpr,
    BLOCK_V: tl.constexpr,
    POW2_SEQ: tl.constexpr = False,
    SKIP_Q: tl.constexpr = False,
    UNIT_SCALE: tl.constexpr = False,
):
    """Single-launch 1-D forward fusing Q rotary+llama-4 scale and KV rotary+expand in BSHD layout. With
    ``N_HEAD_TILES == 1`` (1 CTA/token, ``HEAD_TILE == NUM_HEADS``), a single CTA loads ``cos``/``sin``/``pos``/``k_rot``
    once per token with zero tile div/mod and coalesced 128-bit rotary stores."""
    if N_HEAD_TILES == 1:
        token_i32 = tl.program_id(0)
        head_start = 0
    else:
        pid = tl.program_id(0)
        tile_idx = pid % N_HEAD_TILES
        token_i32 = pid // N_HEAD_TILES
        head_start = tile_idx * HEAD_TILE
    token = token_i32.to(tl.int64)
    if SINGLE_BATCH:
        kr_row = token * kr_s_stride
        cos_row = token * cos_s_stride
        sin_row = token * sin_s_stride
        if (not SKIP_Q) and (not UNIT_SCALE):
            pos_off = token * pos_s_stride
    else:
        if POW2_SEQ:
            batch_idx = (token_i32 >> seq_shift).to(tl.int64)
            seq_idx = (token_i32 & (seq_len - 1)).to(tl.int64)
        else:
            batch_idx = (token_i32 // seq_len).to(tl.int64)
            seq_idx = (token_i32 % seq_len).to(tl.int64)
        kr_row = batch_idx * kr_b_stride + seq_idx * kr_s_stride
        cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
        sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride
        if (not SKIP_Q) and (not UNIT_SCALE):
            pos_off = batch_idx * pos_b_stride + seq_idx * pos_s_stride
    D_Q: tl.constexpr = D_NOPE + D_ROPE
    D_KV: tl.constexpr = D_NOPE + D_V
    HALF_ROPE: tl.constexpr = D_ROPE // 2
    out_dtype = k_out_ptr.dtype.element_ty

    if (not SKIP_Q) and (not UNIT_SCALE):
        pos_val = tl.load(pos_ptr + pos_off).to(tl.float32)
        # Warp-uniform check: 100% of tokens at 0 <= pos < orig_max_pe (16384 on Mistral4) have exact scale == 1.0.
        is_unit_scale = (pos_val >= 0.0) & (pos_val < orig_max_pe)
        scale = tl.full((), 1.0, dtype=tl.float32)
        if not is_unit_scale:
            scale = (1.0 + beta * tl.math.log(1.0 + tl.math.floor(pos_val / orig_max_pe))).to(out_dtype).to(tl.float32)

    token_heads = token * NUM_HEADS
    if not SKIP_Q:
        q_tok_ptr = q_ptr + token_heads * D_Q
        q_out_tok_ptr = q_out_ptr + token_heads * D_Q
    kv_tok_ptr = kv_b_ptr + token_heads * D_KV
    k_out_tok_ptr = k_out_ptr + token_heads * D_Q

    heads = head_start + tl.arange(0, HEAD_TILE)
    h_mask = heads < NUM_HEADS
    q_rows = heads * D_Q
    kv_rows = heads * D_KV

    j = tl.arange(0, BLOCK_ROPE_HALF)
    j_mask = j < HALF_ROPE
    j_mask_2d = h_mask[:, None] & j_mask[None, :]
    if INTERLEAVE:
        c = _load_opt_mask(cos_ptr + cos_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        s = _load_opt_mask(sin_ptr + sin_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        rot_cols = tl.arange(0, 2 * BLOCK_ROPE_HALF)
        rot_mask_1d = rot_cols < D_ROPE
        if not SKIP_Q:
            rot_mask_2d = h_mask[:, None] & rot_mask_1d[None, :]
            q_pair = _load_opt_mask(
                q_tok_ptr + q_rows[:, None] + D_NOPE + rot_cols[None, :], rot_mask_2d, EVEN_DIMS, not IN_PLACE_Q
            ).to(tl.float32)
            q1, q2 = tl.split(tl.reshape(q_pair, (HEAD_TILE, BLOCK_ROPE_HALF, 2)))
            r1_raw = (q1 * c[None, :] - q2 * s[None, :]).to(out_dtype)
            r2_raw = (q2 * c[None, :] + q1 * s[None, :]).to(out_dtype)
            if not UNIT_SCALE:
                r1 = r1_raw.to(tl.float32)
                r2 = r2_raw.to(tl.float32)
        k_pair = _load_opt_mask(k_rot_ptr + kr_row + rot_cols, rot_mask_1d, EVEN_DIMS, N_HEAD_TILES == 1).to(
            tl.float32
        )
        k1, k2 = tl.split(tl.reshape(k_pair, (BLOCK_ROPE_HALF, 2)))
        kr1 = (k1 * c - k2 * s).to(out_dtype)
        kr2 = (k2 * c + k1 * s).to(out_dtype)
    else:
        c1 = _load_opt_mask(cos_ptr + cos_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        s1 = _load_opt_mask(sin_ptr + sin_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        c2 = _load_opt_mask(cos_ptr + cos_row + HALF_ROPE + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        s2 = _load_opt_mask(sin_ptr + sin_row + HALF_ROPE + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        if not SKIP_Q:
            q1 = _load_opt_mask(
                q_tok_ptr + q_rows[:, None] + D_NOPE + j[None, :], j_mask_2d, EVEN_DIMS, not IN_PLACE_Q
            ).to(tl.float32)
            q2 = _load_opt_mask(
                q_tok_ptr + q_rows[:, None] + D_NOPE + HALF_ROPE + j[None, :], j_mask_2d, EVEN_DIMS, not IN_PLACE_Q
            ).to(tl.float32)
            r1_raw = (q1 * c1[None, :] - q2 * s1[None, :]).to(out_dtype)
            r2_raw = (q2 * c2[None, :] + q1 * s2[None, :]).to(out_dtype)
            if not UNIT_SCALE:
                r1 = r1_raw.to(tl.float32)
                r2 = r2_raw.to(tl.float32)
        k1 = _load_opt_mask(k_rot_ptr + kr_row + j, j_mask, EVEN_DIMS, N_HEAD_TILES == 1).to(tl.float32)
        k2 = _load_opt_mask(k_rot_ptr + kr_row + HALF_ROPE + j, j_mask, EVEN_DIMS, N_HEAD_TILES == 1).to(tl.float32)
        kr1 = (k1 * c1 - k2 * s1).to(out_dtype)
        kr2 = (k2 * c2 + k1 * s2).to(out_dtype)

    nope_off = tl.arange(0, BLOCK_NOPE)
    nope_mask = h_mask[:, None] & (nope_off < D_NOPE)[None, :]
    # Issue k_nope load ahead of q_rot stores so its 4 KiB HBM fetch overlaps with Q rotary writeback.
    k_nope = _load_opt_mask(kv_tok_ptr + kv_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True)
    if EVEN_DIMS:
        rot_cols_all = tl.arange(0, 2 * BLOCK_ROPE_HALF)
    if not SKIP_Q:
        COALESCED_Q_OUT: tl.constexpr = EVEN_DIMS and (not IN_PLACE_Q) and (D_NOPE == D_ROPE)
        if UNIT_SCALE:
            q_r1_out, q_r2_out = r1_raw, r2_raw
            if not IN_PLACE_Q:
                q_nope_out = _load_opt_mask(
                    q_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True
                ).to(out_dtype)
                if not COALESCED_Q_OUT:
                    _store_opt_mask(
                        q_out_tok_ptr + q_rows[:, None] + nope_off[None, :], q_nope_out, nope_mask, EVEN_DIMS, False
                    )
        else:
            if IN_PLACE_Q:
                if not is_unit_scale:
                    q_nope = _load_opt_mask(
                        q_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, False
                    ).to(tl.float32)
                    _store_opt_mask(
                        q_out_tok_ptr + q_rows[:, None] + nope_off[None, :],
                        (q_nope * scale).to(out_dtype),
                        nope_mask,
                        EVEN_DIMS,
                        False,
                    )
            elif is_unit_scale:
                q_nope_out = _load_opt_mask(
                    q_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True
                ).to(out_dtype)
                if not COALESCED_Q_OUT:
                    _store_opt_mask(
                        q_out_tok_ptr + q_rows[:, None] + nope_off[None, :], q_nope_out, nope_mask, EVEN_DIMS, False
                    )
            else:
                q_nope = _load_opt_mask(
                    q_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True
                ).to(tl.float32)
                q_nope_out = (q_nope * scale).to(out_dtype)
                if not COALESCED_Q_OUT:
                    _store_opt_mask(
                        q_out_tok_ptr + q_rows[:, None] + nope_off[None, :], q_nope_out, nope_mask, EVEN_DIMS, False
                    )
            if is_unit_scale:
                q_r1_out, q_r2_out = r1_raw, r2_raw
            else:
                q_r1_out, q_r2_out = (r1 * scale).to(out_dtype), (r2 * scale).to(out_dtype)
        if COALESCED_Q_OUT:
            q_rot_out = tl.reshape(
                tl.permute(tl.join(q_r1_out, q_r2_out), (0, 2, 1)), (HEAD_TILE, 2 * BLOCK_ROPE_HALF)
            )
            q_full = tl.reshape(tl.permute(tl.join(q_nope_out, q_rot_out), (0, 2, 1)), (HEAD_TILE, 2 * BLOCK_NOPE))
            q_full_cols = tl.arange(0, 2 * BLOCK_NOPE)
            tl.store(q_out_tok_ptr + q_rows[:, None] + q_full_cols[None, :], q_full)
        elif EVEN_DIMS:
            q_rot_out = tl.reshape(
                tl.permute(tl.join(q_r1_out, q_r2_out), (0, 2, 1)), (HEAD_TILE, 2 * BLOCK_ROPE_HALF)
            )
            tl.store(q_out_tok_ptr + q_rows[:, None] + D_NOPE + rot_cols_all[None, :], q_rot_out)
        else:
            _store_opt_mask(
                q_out_tok_ptr + q_rows[:, None] + D_NOPE + j[None, :], q_r1_out, j_mask_2d, EVEN_DIMS, False
            )
            _store_opt_mask(
                q_out_tok_ptr + q_rows[:, None] + D_NOPE + HALF_ROPE + j[None, :],
                q_r2_out,
                j_mask_2d,
                EVEN_DIMS,
                False,
            )

    if EVEN_DIMS:
        kr_all = tl.reshape(tl.permute(tl.join(kr1, kr2), (1, 0)), (2 * BLOCK_ROPE_HALF,))
        if D_NOPE == D_ROPE:
            kr_bcast = tl.broadcast_to(kr_all[None, :], (HEAD_TILE, D_ROPE))
            k_full = tl.reshape(tl.permute(tl.join(k_nope.to(out_dtype), kr_bcast), (0, 2, 1)), (HEAD_TILE, D_Q))
            tl.store(k_out_tok_ptr + q_rows[:, None] + tl.arange(0, D_Q)[None, :], k_full)
        else:
            _store_opt_mask(k_out_tok_ptr + q_rows[:, None] + nope_off[None, :], k_nope, nope_mask, EVEN_DIMS, False)
            tl.store(
                k_out_tok_ptr + q_rows[:, None] + D_NOPE + rot_cols_all[None, :],
                tl.broadcast_to(kr_all[None, :], (HEAD_TILE, 2 * BLOCK_ROPE_HALF)),
            )
    else:
        _store_opt_mask(k_out_tok_ptr + q_rows[:, None] + nope_off[None, :], k_nope, nope_mask, EVEN_DIMS, False)
        _store_opt_mask(
            k_out_tok_ptr + q_rows[:, None] + D_NOPE + j[None, :],
            tl.broadcast_to(kr1[None, :], (HEAD_TILE, BLOCK_ROPE_HALF)),
            j_mask_2d,
            EVEN_DIMS,
            False,
        )
        _store_opt_mask(
            k_out_tok_ptr + q_rows[:, None] + D_NOPE + HALF_ROPE + j[None, :],
            tl.broadcast_to(kr2[None, :], (HEAD_TILE, BLOCK_ROPE_HALF)),
            j_mask_2d,
            EVEN_DIMS,
            False,
        )

    if not ZERO_COPY_V:
        v_out_tok_ptr = v_out_ptr + token_heads * D_V
        v_rows = heads * D_V
        v_off = tl.arange(0, BLOCK_V)
        v_mask = h_mask[:, None] & (v_off < D_V)[None, :]
        v_vals = _load_opt_mask(kv_tok_ptr + kv_rows[:, None] + D_NOPE + v_off[None, :], v_mask, EVEN_DIMS, True)
        _store_opt_mask(v_out_tok_ptr + v_rows[:, None] + v_off[None, :], v_vals, v_mask, EVEN_DIMS, False)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "seq_shift",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
        "pos_b_stride",
        "pos_s_stride",
    ]
)
def _mla_qkv_rope_scale_expand_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    dv_out_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dq_ptr,
    dkv_b_ptr,
    dk_rot_ptr,
    seq_len,
    seq_shift,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    pos_b_stride,
    pos_s_stride,
    beta,
    orig_max_pe,
    NUM_HEADS: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    D_V: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    SKIP_DV_COPY: tl.constexpr,
    EVEN_DIMS: tl.constexpr,
    EVEN_REDUCE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    N_HEAD_TILES: tl.constexpr,
    REDUCE_TILE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE_HALF: tl.constexpr,
    BLOCK_V: tl.constexpr,
    UNIFIED: tl.constexpr = False,
    POW2_SEQ: tl.constexpr = False,
    IN_PLACE_DQ: tl.constexpr = False,
    UNIT_SCALE: tl.constexpr = False,
):
    """Single-launch 1-D backward. With ``UNIFIED=True`` (1 CTA/token, ``HEAD_TILE == NUM_HEADS``), a single CTA
    computes ``dk_rot``, ``dq``, and ``dk_nope`` contiguously with zero role-split div/mod and 1x ``cos``/``sin``
    loads. Otherwise ``role < N_HEAD_TILES`` runs head-parallel ``dq`` + ``dkv_b`` and ``role == N_HEAD_TILES``
    reduces ``dk_rope`` across heads into ``dk_rot`` without atomics."""
    if UNIFIED:
        token_i32 = tl.program_id(0)
        role = 0
    else:
        N_ROLES: tl.constexpr = N_HEAD_TILES + 1
        pid = tl.program_id(0)
        role = pid % N_ROLES
        token_i32 = pid // N_ROLES
    token = token_i32.to(tl.int64)
    if SINGLE_BATCH:
        cos_row = token * cos_s_stride
        sin_row = token * sin_s_stride
    else:
        if POW2_SEQ:
            batch_idx = (token_i32 >> seq_shift).to(tl.int64)
            seq_idx = (token_i32 & (seq_len - 1)).to(tl.int64)
        else:
            batch_idx = (token_i32 // seq_len).to(tl.int64)
            seq_idx = (token_i32 % seq_len).to(tl.int64)
        cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
        sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride
    D_Q: tl.constexpr = D_NOPE + D_ROPE
    D_KV_OUT: tl.constexpr = D_NOPE if SKIP_DV_COPY else (D_NOPE + D_V)
    HALF_ROPE: tl.constexpr = D_ROPE // 2
    out_dtype = dq_ptr.dtype.element_ty

    j = tl.arange(0, BLOCK_ROPE_HALF)
    j_mask = j < HALF_ROPE
    rot_cols = tl.arange(0, 2 * BLOCK_ROPE_HALF)
    rot_mask_1d = rot_cols < D_ROPE
    if INTERLEAVE:
        c = _load_opt_mask(cos_ptr + cos_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        s = _load_opt_mask(sin_ptr + sin_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
    else:
        c1 = _load_opt_mask(cos_ptr + cos_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        s1 = _load_opt_mask(sin_ptr + sin_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        c2 = _load_opt_mask(cos_ptr + cos_row + HALF_ROPE + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        s2 = _load_opt_mask(sin_ptr + sin_row + HALF_ROPE + j, j_mask, EVEN_DIMS, False).to(tl.float32)

    token_heads = token * NUM_HEADS
    dk_tok_ptr = dk_out_ptr + token_heads * D_Q
    dkv_b_tok_ptr = dkv_b_ptr + token_heads * D_KV_OUT
    COALESCED_DK: tl.constexpr = UNIFIED and EVEN_DIMS and EVEN_REDUCE and (D_NOPE == D_ROPE)

    if UNIFIED or role == N_HEAD_TILES:
        if COALESCED_DK:
            # Single contiguous 256B load of [dk_nope | dk_rot] per head; store dk_nope immediately and reduce dk_rot.
            acc_all = tl.zeros((2 * BLOCK_ROPE_HALF,), dtype=tl.float32)
            full_cols = tl.arange(0, D_Q)
            nope_cols_r = tl.arange(0, D_NOPE)
            for h_start in tl.static_range(0, NUM_HEADS, REDUCE_TILE):
                r_heads = h_start + tl.arange(0, REDUCE_TILE)
                dk_full = tl.load(
                    dk_tok_ptr + (r_heads * D_Q)[:, None] + full_cols[None, :], eviction_policy="evict_first"
                )
                dk_nope_tile, dk_rot_tile = tl.split(
                    tl.permute(tl.reshape(dk_full, (REDUCE_TILE, 2, D_NOPE)), (0, 2, 1))
                )
                tl.store(dkv_b_tok_ptr + (r_heads * D_KV_OUT)[:, None] + nope_cols_r[None, :], dk_nope_tile)
                acc_all += tl.sum(dk_rot_tile.to(tl.float32), axis=0)
            acc1, acc2 = tl.split(tl.permute(tl.reshape(acc_all, (2, BLOCK_ROPE_HALF)), (1, 0)))
        elif EVEN_DIMS and EVEN_REDUCE:
            # Coalesce both rotary halves into one 128-bit load and a single axis-0 reduction (1 bar.sync vs 2).
            acc_all = tl.zeros((2 * BLOCK_ROPE_HALF,), dtype=tl.float32)
            for h_start in tl.static_range(0, NUM_HEADS, REDUCE_TILE):
                r_q_rows = (h_start + tl.arange(0, REDUCE_TILE)) * D_Q
                dk_rot_tile = tl.load(
                    dk_tok_ptr + r_q_rows[:, None] + D_NOPE + rot_cols[None, :], eviction_policy="evict_first"
                ).to(tl.float32)
                acc_all += tl.sum(dk_rot_tile, axis=0)
            acc1, acc2 = tl.split(tl.permute(tl.reshape(acc_all, (2, BLOCK_ROPE_HALF)), (1, 0)))
        else:
            acc1 = tl.zeros((BLOCK_ROPE_HALF,), dtype=tl.float32)
            acc2 = tl.zeros((BLOCK_ROPE_HALF,), dtype=tl.float32)
            for h_start in tl.static_range(0, NUM_HEADS, REDUCE_TILE):
                r_heads = h_start + tl.arange(0, REDUCE_TILE)
                r_h_mask = r_heads < NUM_HEADS
                r_j_mask = r_h_mask[:, None] & j_mask[None, :]
                r_q_rows = r_heads * D_Q
                acc1 += tl.sum(
                    _load_opt_mask(
                        dk_tok_ptr + r_q_rows[:, None] + D_NOPE + j[None, :], r_j_mask, EVEN_REDUCE, True
                    ).to(tl.float32),
                    axis=0,
                )
                acc2 += tl.sum(
                    _load_opt_mask(
                        dk_tok_ptr + r_q_rows[:, None] + D_NOPE + HALF_ROPE + j[None, :], r_j_mask, EVEN_REDUCE, True
                    ).to(tl.float32),
                    axis=0,
                )
        dk_rot_tok_ptr = dk_rot_ptr + token * D_ROPE
        if INTERLEAVE:
            dk1 = (acc1 * c + acc2 * s).to(out_dtype)
            dk2 = (-acc1 * s + acc2 * c).to(out_dtype)
            dk_pair = tl.reshape(tl.join(dk1, dk2), (2 * BLOCK_ROPE_HALF,))
            _store_opt_mask(dk_rot_tok_ptr + rot_cols, dk_pair, rot_mask_1d, EVEN_DIMS, False)
        else:
            dk1 = (acc1 * c1 + acc2 * s2).to(out_dtype)
            dk2 = (-acc1 * s1 + acc2 * c2).to(out_dtype)
            _store_opt_mask(dk_rot_tok_ptr + j, dk1, j_mask, EVEN_DIMS, False)
            _store_opt_mask(dk_rot_tok_ptr + HALF_ROPE + j, dk2, j_mask, EVEN_DIMS, False)
        if not UNIFIED:
            return

    if not UNIT_SCALE:
        if SINGLE_BATCH:  # noqa: SIM108
            pos_off = token * pos_s_stride
        else:
            pos_off = batch_idx * pos_b_stride + seq_idx * pos_s_stride
        pos_val = tl.load(pos_ptr + pos_off).to(tl.float32)
        is_unit_scale = (pos_val >= 0.0) & (pos_val < orig_max_pe)
        scale = tl.full((), 1.0, dtype=tl.float32)
        if not is_unit_scale:
            scale = (1.0 + beta * tl.math.log(1.0 + tl.math.floor(pos_val / orig_max_pe))).to(out_dtype).to(tl.float32)

    dq_out_tok_ptr = dq_out_ptr + token_heads * D_Q
    dq_tok_ptr = dq_ptr + token_heads * D_Q

    heads = tl.arange(0, HEAD_TILE) if UNIFIED else (role * HEAD_TILE + tl.arange(0, HEAD_TILE))
    h_mask = heads < NUM_HEADS
    q_rows = heads * D_Q
    kv_rows = heads * D_KV_OUT

    # When SKIP_DV_COPY=True, dk_nope is consumed immediately while cold dq waits behind 4 kv_b_proj GEMMs;
    # evict_first on dq stores keeps dk_nope resident in L2.
    nope_off = tl.arange(0, BLOCK_NOPE)
    nope_mask = h_mask[:, None] & (nope_off < D_NOPE)[None, :]
    if UNIT_SCALE:
        if not IN_PLACE_DQ:
            dy_nope_raw = _load_opt_mask(
                dq_out_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True
            )
            _store_opt_mask(
                dq_tok_ptr + q_rows[:, None] + nope_off[None, :], dy_nope_raw, nope_mask, EVEN_DIMS, SKIP_DV_COPY
            )
    else:
        if is_unit_scale:
            if not IN_PLACE_DQ:
                dy_nope_raw = _load_opt_mask(
                    dq_out_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True
                )
                _store_opt_mask(
                    dq_tok_ptr + q_rows[:, None] + nope_off[None, :], dy_nope_raw, nope_mask, EVEN_DIMS, SKIP_DV_COPY
                )
        else:
            dy_nope = _load_opt_mask(
                dq_out_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True
            ).to(tl.float32)
            _store_opt_mask(
                dq_tok_ptr + q_rows[:, None] + nope_off[None, :],
                (dy_nope * scale).to(out_dtype),
                nope_mask,
                EVEN_DIMS,
                SKIP_DV_COPY,
            )

    j_mask_2d = h_mask[:, None] & j_mask[None, :]
    if EVEN_DIMS:
        dy_rot = tl.load(dq_out_tok_ptr + q_rows[:, None] + D_NOPE + rot_cols[None, :], eviction_policy="evict_first")
        dy1_raw, dy2_raw = tl.split(tl.permute(tl.reshape(dy_rot, (HEAD_TILE, 2, BLOCK_ROPE_HALF)), (0, 2, 1)))
        if UNIT_SCALE:
            dy1_f, dy2_f = dy1_raw.to(tl.float32), dy2_raw.to(tl.float32)
        else:
            if is_unit_scale:
                dy1_f, dy2_f = dy1_raw.to(tl.float32), dy2_raw.to(tl.float32)
            else:
                dy1_f = (dy1_raw.to(tl.float32) * scale).to(out_dtype).to(tl.float32)
                dy2_f = (dy2_raw.to(tl.float32) * scale).to(out_dtype).to(tl.float32)
    else:
        if UNIT_SCALE:
            dy1_f = _load_opt_mask(
                dq_out_tok_ptr + q_rows[:, None] + D_NOPE + j[None, :], j_mask_2d, EVEN_DIMS, True
            ).to(tl.float32)
            dy2_f = _load_opt_mask(
                dq_out_tok_ptr + q_rows[:, None] + D_NOPE + HALF_ROPE + j[None, :], j_mask_2d, EVEN_DIMS, True
            ).to(tl.float32)
        else:
            if is_unit_scale:
                dy1_f = _load_opt_mask(
                    dq_out_tok_ptr + q_rows[:, None] + D_NOPE + j[None, :], j_mask_2d, EVEN_DIMS, True
                ).to(tl.float32)
                dy2_f = _load_opt_mask(
                    dq_out_tok_ptr + q_rows[:, None] + D_NOPE + HALF_ROPE + j[None, :], j_mask_2d, EVEN_DIMS, True
                ).to(tl.float32)
            else:
                dy1 = (
                    _load_opt_mask(
                        dq_out_tok_ptr + q_rows[:, None] + D_NOPE + j[None, :], j_mask_2d, EVEN_DIMS, True
                    ).to(tl.float32)
                    * scale
                ).to(out_dtype)
                dy2 = (
                    _load_opt_mask(
                        dq_out_tok_ptr + q_rows[:, None] + D_NOPE + HALF_ROPE + j[None, :], j_mask_2d, EVEN_DIMS, True
                    ).to(tl.float32)
                    * scale
                ).to(out_dtype)
                dy1_f, dy2_f = dy1.to(tl.float32), dy2.to(tl.float32)
    if INTERLEAVE:
        dq1 = (dy1_f * c[None, :] + dy2_f * s[None, :]).to(out_dtype)
        dq2 = (-dy1_f * s[None, :] + dy2_f * c[None, :]).to(out_dtype)
        rot_mask_2d = h_mask[:, None] & rot_mask_1d[None, :]
        dq_pair = tl.reshape(tl.join(dq1, dq2), (HEAD_TILE, 2 * BLOCK_ROPE_HALF))
        _store_opt_mask(
            dq_tok_ptr + q_rows[:, None] + D_NOPE + rot_cols[None, :], dq_pair, rot_mask_2d, EVEN_DIMS, SKIP_DV_COPY
        )
    else:
        dq1 = (dy1_f * c1[None, :] + dy2_f * s2[None, :]).to(out_dtype)
        dq2 = (-dy1_f * s1[None, :] + dy2_f * c2[None, :]).to(out_dtype)
        if EVEN_DIMS:
            dq_full = tl.reshape(tl.permute(tl.join(dq1, dq2), (0, 2, 1)), (HEAD_TILE, 2 * BLOCK_ROPE_HALF))
            rot_cols_all = tl.arange(0, 2 * BLOCK_ROPE_HALF)
            if SKIP_DV_COPY:
                tl.store(
                    dq_tok_ptr + q_rows[:, None] + D_NOPE + rot_cols_all[None, :],
                    dq_full,
                    eviction_policy="evict_first",
                )
            else:
                tl.store(dq_tok_ptr + q_rows[:, None] + D_NOPE + rot_cols_all[None, :], dq_full)
        else:
            _store_opt_mask(
                dq_tok_ptr + q_rows[:, None] + D_NOPE + j[None, :], dq1, j_mask_2d, EVEN_DIMS, SKIP_DV_COPY
            )
            _store_opt_mask(
                dq_tok_ptr + q_rows[:, None] + D_NOPE + HALF_ROPE + j[None, :], dq2, j_mask_2d, EVEN_DIMS, SKIP_DV_COPY
            )

    if not COALESCED_DK:
        dk_nope = _load_opt_mask(dk_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True)
        _store_opt_mask(dkv_b_tok_ptr + kv_rows[:, None] + nope_off[None, :], dk_nope, nope_mask, EVEN_DIMS, False)

    if not SKIP_DV_COPY:
        dv_tok_ptr = dv_out_ptr + token_heads * D_V
        v_rows = heads * D_V
        v_off = tl.arange(0, BLOCK_V)
        v_mask = h_mask[:, None] & (v_off < D_V)[None, :]
        dv_vals = _load_opt_mask(dv_tok_ptr + v_rows[:, None] + v_off[None, :], v_mask, EVEN_DIMS, True)
        _store_opt_mask(dkv_b_tok_ptr + kv_rows[:, None] + D_NOPE + v_off[None, :], dv_vals, v_mask, EVEN_DIMS, False)


def _prepare_bs_strides(tensor: torch.Tensor, *, has_feature_dim: bool = False) -> tuple[torch.Tensor, int, int]:
    """Keep a ``[B_or_1, S_or_1, ...]`` tensor zero-copy when its inner dim is contiguous, returning
    ``(tensor, b_stride, s_stride)`` with zero stride along broadcast batch/sequence axes."""
    t = tensor if tensor.stride(-1) == 1 else tensor.contiguous()
    if t.ndim == 1:
        return t, 0, (0 if t.shape[0] == 1 else t.stride(0))
    if has_feature_dim and t.ndim == 2:
        return t, 0, (0 if t.shape[0] == 1 else t.stride(0))
    return t, (0 if t.shape[0] == 1 else t.stride(0)), (0 if t.shape[1] == 1 else t.stride(1))


def _launch_mla_q_rope_scale_fwd(
    q_c: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    pos_t: torch.Tensor,
    out: torch.Tensor,
    n_tokens: int,
    seq_len: int,
    num_heads: int,
    strides: tuple[int, int, int, int, int, int],
    d_nope: int,
    d_rope: int,
    beta: float,
    orig_max_pe: float,
    interleave: bool,
) -> None:
    cos_b_s, cos_s_s, sin_b_s, sin_s_s, pos_b_s, pos_s_s = strides
    block_nope = max(16, triton.next_power_of_2(d_nope))
    block_rope_half = max(16, triton.next_power_of_2(d_rope // 2))
    gy = triton.cdiv(num_heads, _Q_HEAD_TILE)
    dev_idx = (q_c.device.index or 0) if q_c.is_cuda else -1
    align_or = ((q_c.data_ptr() | cos_t.data_ptr() | sin_t.data_ptr() | pos_t.data_ptr() | out.data_ptr()) & 15) | (
        (n_tokens | seq_len | num_heads | cos_b_s | cos_s_s | sin_b_s | sin_s_s | pos_b_s | pos_s_s | d_nope | d_rope)
        >> 31
    )
    key = (
        _mla_q_rope_scale_fwd_kernel,
        dev_idx,
        q_c.dtype,
        cos_t.dtype,
        sin_t.dtype,
        pos_t.dtype,
        d_nope,
        d_rope,
        interleave,
        _Q_HEAD_TILE,
        block_nope,
        block_rope_half,
    )
    args = (
        q_c,
        cos_t,
        sin_t,
        pos_t,
        out,
        n_tokens,
        seq_len,
        num_heads,
        cos_b_s,
        cos_s_s,
        sin_b_s,
        sin_s_s,
        pos_b_s,
        pos_s_s,
        d_nope,
        d_rope,
        float(beta),
        float(orig_max_pe),
    )
    if not try_direct_launch(_mla_q_rope_scale_fwd_kernel, n_tokens, gy, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _mla_q_rope_scale_fwd_kernel,
            (n_tokens, gy),
            key,
            dev_idx,
            align_or,
            args,
            {
                "INTERLEAVE": interleave,
                "HEAD_TILE": _Q_HEAD_TILE,
                "BLOCK_NOPE": block_nope,
                "BLOCK_ROPE_HALF": block_rope_half,
                "num_warps": 4,
            },
        )


def _launch_mla_q_rope_scale_bwd(
    dy: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    pos_t: torch.Tensor,
    dq: torch.Tensor,
    n_tokens: int,
    seq_len: int,
    num_heads: int,
    strides: tuple[int, int, int, int, int, int],
    d_nope: int,
    d_rope: int,
    beta: float,
    orig_max_pe: float,
    interleave: bool,
) -> None:
    cos_b_s, cos_s_s, sin_b_s, sin_s_s, pos_b_s, pos_s_s = strides
    block_nope = max(16, triton.next_power_of_2(d_nope))
    block_rope_half = max(16, triton.next_power_of_2(d_rope // 2))
    gy = triton.cdiv(num_heads, _Q_HEAD_TILE)
    dev_idx = (dy.device.index or 0) if dy.is_cuda else -1
    align_or = ((dy.data_ptr() | cos_t.data_ptr() | sin_t.data_ptr() | pos_t.data_ptr() | dq.data_ptr()) & 15) | (
        (n_tokens | seq_len | num_heads | cos_b_s | cos_s_s | sin_b_s | sin_s_s | pos_b_s | pos_s_s | d_nope | d_rope)
        >> 31
    )
    key = (
        _mla_q_rope_scale_bwd_kernel,
        dev_idx,
        dy.dtype,
        cos_t.dtype,
        sin_t.dtype,
        pos_t.dtype,
        d_nope,
        d_rope,
        interleave,
        _Q_HEAD_TILE,
        block_nope,
        block_rope_half,
    )
    args = (
        dy,
        cos_t,
        sin_t,
        pos_t,
        dq,
        n_tokens,
        seq_len,
        num_heads,
        cos_b_s,
        cos_s_s,
        sin_b_s,
        sin_s_s,
        pos_b_s,
        pos_s_s,
        d_nope,
        d_rope,
        float(beta),
        float(orig_max_pe),
    )
    if not try_direct_launch(_mla_q_rope_scale_bwd_kernel, n_tokens, gy, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _mla_q_rope_scale_bwd_kernel,
            (n_tokens, gy),
            key,
            dev_idx,
            align_or,
            args,
            {
                "INTERLEAVE": interleave,
                "HEAD_TILE": _Q_HEAD_TILE,
                "BLOCK_NOPE": block_nope,
                "BLOCK_ROPE_HALF": block_rope_half,
                "num_warps": 4,
            },
        )


def _launch_mla_kv_rope_expand_fwd(
    kv_b_c: torch.Tensor,
    k_rot_t: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    n_tokens: int,
    seq_len: int,
    num_heads: int,
    kr_b_s: int,
    kr_s_s: int,
    cos_b_s: int,
    cos_s_s: int,
    sin_b_s: int,
    sin_s_s: int,
    d_nope: int,
    d_rope: int,
    d_v: int,
    interleave: bool,
) -> None:
    block_nope = max(16, triton.next_power_of_2(d_nope))
    block_rope_half = max(16, triton.next_power_of_2(d_rope // 2))
    block_v = max(16, triton.next_power_of_2(d_v))
    gy = triton.cdiv(num_heads, _KV_HEAD_TILE)
    dev_idx = (kv_b_c.device.index or 0) if kv_b_c.is_cuda else -1
    align_or = (
        (
            kv_b_c.data_ptr()
            | k_rot_t.data_ptr()
            | cos_t.data_ptr()
            | sin_t.data_ptr()
            | k_out.data_ptr()
            | v_out.data_ptr()
        )
        & 15
    ) | (
        (
            n_tokens
            | seq_len
            | num_heads
            | kr_b_s
            | kr_s_s
            | cos_b_s
            | cos_s_s
            | sin_b_s
            | sin_s_s
            | d_nope
            | d_rope
            | d_v
        )
        >> 31
    )
    key = (
        _mla_kv_rope_expand_fwd_kernel,
        dev_idx,
        kv_b_c.dtype,
        k_rot_t.dtype,
        cos_t.dtype,
        sin_t.dtype,
        d_nope,
        d_rope,
        d_v,
        interleave,
        _KV_HEAD_TILE,
        block_nope,
        block_rope_half,
        block_v,
    )
    args = (
        kv_b_c,
        k_rot_t,
        cos_t,
        sin_t,
        k_out,
        v_out,
        n_tokens,
        seq_len,
        num_heads,
        kr_b_s,
        kr_s_s,
        cos_b_s,
        cos_s_s,
        sin_b_s,
        sin_s_s,
        d_nope,
        d_rope,
        d_v,
    )
    if not try_direct_launch(_mla_kv_rope_expand_fwd_kernel, n_tokens, gy, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _mla_kv_rope_expand_fwd_kernel,
            (n_tokens, gy),
            key,
            dev_idx,
            align_or,
            args,
            {
                "INTERLEAVE": interleave,
                "HEAD_TILE": _KV_HEAD_TILE,
                "BLOCK_NOPE": block_nope,
                "BLOCK_ROPE_HALF": block_rope_half,
                "BLOCK_V": block_v,
                "num_warps": 4,
            },
        )


def _launch_mla_kv_rope_expand_bwd(
    dk: torch.Tensor,
    dv: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    dkv_b: torch.Tensor,
    dk_rot_flat: torch.Tensor,
    n_tokens: int,
    seq_len: int,
    num_heads: int,
    cos_b_s: int,
    cos_s_s: int,
    sin_b_s: int,
    sin_s_s: int,
    d_nope: int,
    d_rope: int,
    d_v: int,
    interleave: bool,
) -> None:
    block_nope = max(16, triton.next_power_of_2(d_nope))
    block_rope_half = max(16, triton.next_power_of_2(d_rope // 2))
    block_v = max(16, triton.next_power_of_2(d_v))
    dev_idx = (dk.device.index or 0) if dk.is_cuda else -1
    align_or = (
        (
            dk.data_ptr()
            | dv.data_ptr()
            | cos_t.data_ptr()
            | sin_t.data_ptr()
            | dkv_b.data_ptr()
            | dk_rot_flat.data_ptr()
        )
        & 15
    ) | ((n_tokens | seq_len | num_heads | cos_b_s | cos_s_s | sin_b_s | sin_s_s | d_nope | d_rope | d_v) >> 31)
    key = (
        _mla_kv_rope_expand_bwd_kernel,
        dev_idx,
        dk.dtype,
        dv.dtype,
        cos_t.dtype,
        sin_t.dtype,
        d_nope,
        d_rope,
        d_v,
        interleave,
        _KV_HEAD_TILE,
        block_nope,
        block_rope_half,
        block_v,
    )
    args = (
        dk,
        dv,
        cos_t,
        sin_t,
        dkv_b,
        dk_rot_flat,
        n_tokens,
        seq_len,
        num_heads,
        cos_b_s,
        cos_s_s,
        sin_b_s,
        sin_s_s,
        d_nope,
        d_rope,
        d_v,
    )
    if not try_direct_launch(_mla_kv_rope_expand_bwd_kernel, n_tokens, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _mla_kv_rope_expand_bwd_kernel,
            (n_tokens,),
            key,
            dev_idx,
            align_or,
            args,
            {
                "INTERLEAVE": interleave,
                "HEAD_TILE": _KV_HEAD_TILE,
                "BLOCK_NOPE": block_nope,
                "BLOCK_ROPE_HALF": block_rope_half,
                "BLOCK_V": block_v,
                "num_warps": 4,
            },
        )


class _MlaQRopeScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        d_nope: int,
        d_rope: int,
        beta: float,
        orig_max_pe: int,
        interleave: bool,
    ) -> torch.Tensor:
        batch_size, seq_len, num_heads, _ = q.shape
        n_tokens = batch_size * seq_len
        q_c = q.contiguous()
        cos_t, cos_b_s, cos_s_s = _prepare_bs_strides(cos, has_feature_dim=True)
        sin_t, sin_b_s, sin_s_s = _prepare_bs_strides(sin, has_feature_dim=True)
        pos_t, pos_b_s, pos_s_s = _prepare_bs_strides(position_ids)
        out = torch.empty_like(q_c)
        strides = (cos_b_s, cos_s_s, sin_b_s, sin_s_s, pos_b_s, pos_s_s)
        _launch_mla_q_rope_scale_fwd(
            q_c,
            cos_t,
            sin_t,
            pos_t,
            out,
            n_tokens,
            seq_len,
            num_heads,
            strides,
            d_nope,
            d_rope,
            beta,
            orig_max_pe,
            interleave,
        )
        ctx.save_for_backward(cos_t, sin_t, pos_t)
        ctx.strides = strides
        ctx.dims = (d_nope, d_rope, float(beta), float(orig_max_pe), interleave)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        cos_t, sin_t, pos_t = ctx.saved_tensors
        d_nope, d_rope, beta, orig_max_pe, interleave = ctx.dims
        batch_size, seq_len, num_heads, _ = grad_out.shape
        n_tokens = batch_size * seq_len
        dy = grad_out.contiguous()
        dq = torch.empty_like(dy)
        _launch_mla_q_rope_scale_bwd(
            dy,
            cos_t,
            sin_t,
            pos_t,
            dq,
            n_tokens,
            seq_len,
            num_heads,
            ctx.strides,
            d_nope,
            d_rope,
            beta,
            orig_max_pe,
            interleave,
        )
        return dq, None, None, None, None, None, None, None, None


class _MlaKvRopeExpand(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        kv_b: torch.Tensor,
        k_rot: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        d_nope: int,
        d_rope: int,
        d_v: int,
        interleave: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, num_heads, _ = kv_b.shape
        n_tokens = batch_size * seq_len
        kv_b_c = kv_b.contiguous()
        k_rot_t, kr_b_s, kr_s_s = _prepare_bs_strides(k_rot)
        cos_t, cos_b_s, cos_s_s = _prepare_bs_strides(cos, has_feature_dim=True)
        sin_t, sin_b_s, sin_s_s = _prepare_bs_strides(sin, has_feature_dim=True)
        k_out = kv_b_c.new_empty(batch_size, seq_len, num_heads, d_nope + d_rope)
        v_out = kv_b_c.new_empty(batch_size, seq_len, num_heads, d_v)
        _launch_mla_kv_rope_expand_fwd(
            kv_b_c,
            k_rot_t,
            cos_t,
            sin_t,
            k_out,
            v_out,
            n_tokens,
            seq_len,
            num_heads,
            kr_b_s,
            kr_s_s,
            cos_b_s,
            cos_s_s,
            sin_b_s,
            sin_s_s,
            d_nope,
            d_rope,
            d_v,
            interleave,
        )
        ctx.save_for_backward(cos_t, sin_t)
        ctx.strides = (cos_b_s, cos_s_s, sin_b_s, sin_s_s)
        ctx.dims = (d_nope, d_rope, d_v, interleave)
        ctx.k_rot_shape = k_rot.shape
        return k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_k: torch.Tensor, grad_v: torch.Tensor):
        cos_t, sin_t = ctx.saved_tensors
        cos_b_s, cos_s_s, sin_b_s, sin_s_s = ctx.strides
        d_nope, d_rope, d_v, interleave = ctx.dims
        batch_size, seq_len, num_heads, _ = grad_k.shape
        n_tokens = batch_size * seq_len
        dk = grad_k.contiguous()
        dv = grad_v.contiguous()
        dkv_b = dk.new_empty(batch_size, seq_len, num_heads, d_nope + d_v)
        dk_rot = dk.new_empty(n_tokens, d_rope)
        _launch_mla_kv_rope_expand_bwd(
            dk,
            dv,
            cos_t,
            sin_t,
            dkv_b,
            dk_rot,
            n_tokens,
            seq_len,
            num_heads,
            cos_b_s,
            cos_s_s,
            sin_b_s,
            sin_s_s,
            d_nope,
            d_rope,
            d_v,
            interleave,
        )
        return dkv_b, dk_rot.view(ctx.k_rot_shape), None, None, None, None, None, None


@functools.cache
def _mla_qkv_launch_shape(
    num_heads: int, d_nope: int, d_rope: int, d_v: int
) -> tuple[int, int, int, bool, int, int, bool]:
    block_nope = max(16, triton.next_power_of_2(d_nope))
    block_rope_half = max(16, triton.next_power_of_2(d_rope // 2))
    block_v = max(16, triton.next_power_of_2(d_v))
    even_dims = (
        d_nope == block_nope and d_rope == 2 * block_rope_half and d_v == block_v and num_heads % _KV_HEAD_TILE == 0
    )
    n_head_tiles = triton.cdiv(num_heads, _KV_HEAD_TILE)
    reduce_tile = min(32, max(_KV_HEAD_TILE, triton.next_power_of_2(num_heads)))
    even_reduce = (num_heads % reduce_tile == 0) and (d_rope == 2 * block_rope_half)
    return block_nope, block_rope_half, block_v, even_dims, n_head_tiles, reduce_tile, even_reduce


def _launch_mla_qkv_fwd(
    q: torch.Tensor,
    kv_b: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    d_nope: int,
    d_rope: int,
    d_v: int,
    beta: float,
    orig_max_pe: int,
    interleave: bool,
    *,
    in_place_q: bool,
    zero_copy_v: bool,
    skip_q: bool = False,
    unit_scale: bool = False,
):
    d_q = d_nope + d_rope
    if q.ndim == 3:
        batch_size, seq_len, flat_q = q.shape
        num_heads = flat_q // d_q
    else:
        batch_size, seq_len, num_heads, _ = q.shape
    q_c = q if (skip_q or q.is_contiguous()) else q.contiguous()
    kv_b_c = kv_b if kv_b.is_contiguous() else kv_b.contiguous()
    # Autograd forbids mark_dirty on a view inside a multi-output Function when grad is enabled; 3-D non-view q from
    # q_b_proj has _base is None and stays in-place on both Pass 1 and Pass 2.
    use_in_place_q = (
        not skip_q
        and in_place_q
        and (q_c is q)
        and not (q.requires_grad and q.is_leaf)
        and (not torch.is_grad_enabled() or q_c._base is None)
    )
    use_zero_copy_v = zero_copy_v and (kv_b_c is kv_b)
    k_rot_t, kr_b_s, kr_s_s = _prepare_bs_strides(k_rot)
    cos_t, cos_b_s, cos_s_s = _prepare_bs_strides(cos, has_feature_dim=True)
    sin_t, sin_b_s, sin_s_s = _prepare_bs_strides(sin, has_feature_dim=True)
    pos_t, pos_b_s, pos_s_s = _prepare_bs_strides(position_ids)
    k_out = (kv_b_c if skip_q else q_c).new_empty(batch_size, seq_len, num_heads, d_q)
    q_out = k_out if skip_q else (q_c if use_in_place_q else torch.empty_like(q_c))
    q_arg = k_out if skip_q else q_c
    v_out = kv_b_c[..., d_nope:] if use_zero_copy_v else kv_b_c.new_empty(batch_size, seq_len, num_heads, d_v)
    block_nope, block_rope_half, block_v, even_dims, n_head_tiles, _, _ = _mla_qkv_launch_shape(
        num_heads, d_nope, d_rope, d_v
    )
    dev_idx = (q_c.device.index or 0) if q_c.device.type == "cuda" else -1
    align_or = (
        q_arg.data_ptr()
        | kv_b_c.data_ptr()
        | k_rot_t.data_ptr()
        | cos_t.data_ptr()
        | sin_t.data_ptr()
        | pos_t.data_ptr()
        | q_out.data_ptr()
        | k_out.data_ptr()
        | v_out.data_ptr()
    ) & 15
    single_batch = batch_size == 1
    pow2_seq = (not single_batch) and seq_len > 0 and (seq_len & (seq_len - 1)) == 0
    seq_shift = (seq_len.bit_length() - 1) if pow2_seq else 0
    unit_scale = unit_scale and not skip_q
    use_unified_fwd = _use_unified_fwd and even_dims and num_heads in (16, 32)
    fwd_head_tile = num_heads if use_unified_fwd else _KV_HEAD_TILE
    fwd_n_tiles = 1 if use_unified_fwd else n_head_tiles
    fwd_warps = 4 if (unit_scale and use_in_place_q) else (8 if (use_unified_fwd and num_heads == 32) else 4)
    gx = batch_size * seq_len * fwd_n_tiles
    cache_key = (
        _mla_qkv_rope_scale_expand_fwd_kernel,
        dev_idx,
        q_arg.dtype,
        kv_b_c.dtype,
        k_rot_t.dtype,
        cos_t.dtype,
        sin_t.dtype,
        pos_t.dtype,
        num_heads,
        d_nope,
        d_rope,
        d_v,
        interleave,
        use_in_place_q,
        use_zero_copy_v,
        single_batch,
        pow2_seq,
        use_unified_fwd,
        skip_q,
        unit_scale,
    )
    runtime_args = (
        q_arg,
        kv_b_c,
        k_rot_t,
        cos_t,
        sin_t,
        pos_t,
        q_out,
        k_out,
        v_out,
        seq_len,
        seq_shift,
        kr_b_s,
        kr_s_s,
        cos_b_s,
        cos_s_s,
        sin_b_s,
        sin_s_s,
        pos_b_s,
        pos_s_s,
        float(beta),
        float(orig_max_pe),
    )
    if not try_direct_launch(
        _mla_qkv_rope_scale_expand_fwd_kernel, gx, 1, 1, cache_key, dev_idx, align_or, runtime_args
    ):
        launch_triton_kernel(
            _mla_qkv_rope_scale_expand_fwd_kernel,
            (gx,),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "NUM_HEADS": num_heads,
                "D_NOPE": d_nope,
                "D_ROPE": d_rope,
                "D_V": d_v,
                "INTERLEAVE": interleave,
                "IN_PLACE_Q": use_in_place_q,
                "ZERO_COPY_V": use_zero_copy_v,
                "SINGLE_BATCH": single_batch,
                "EVEN_DIMS": even_dims,
                "HEAD_TILE": fwd_head_tile,
                "N_HEAD_TILES": fwd_n_tiles,
                "BLOCK_NOPE": block_nope,
                "BLOCK_ROPE_HALF": block_rope_half,
                "BLOCK_V": block_v,
                "POW2_SEQ": pow2_seq,
                "SKIP_Q": skip_q,
                "UNIT_SCALE": unit_scale,
                "num_warps": fwd_warps,
            },
        )
    return (
        q_out,
        k_out,
        v_out,
        q_c,
        use_in_place_q,
        cos_t,
        sin_t,
        pos_t,
        (cos_b_s, cos_s_s, sin_b_s, sin_s_s, pos_b_s, pos_s_s),
    )


def _launch_mla_qkv_bwd_fused(
    dy: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    pos_t: torch.Tensor,
    strides: tuple[int, int, int, int, int, int],
    d_nope: int,
    d_rope: int,
    d_v: int,
    beta: float,
    orig_max_pe: float,
    interleave: bool,
    k_rot_shape: tuple[int, ...],
    *,
    skip_dv_copy: bool,
    in_place_dq: bool = False,
    unit_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, seq_len, num_heads, _ = dy.shape
    cos_b_s, cos_s_s, sin_b_s, sin_s_s, pos_b_s, pos_s_s = strides
    use_in_place_dq = (
        in_place_dq
        and dy.is_contiguous()
        and 0 not in dy.stride()
        and dy.data_ptr() != dk.data_ptr()
        and (skip_dv_copy or dy.data_ptr() != dv.data_ptr())
        and (
            dy._base is None
            or (dy.storage_offset() == 0 and dy._base.numel() == dy.numel() and dy._base.nbytes == dy.nbytes)
        )
    )
    dq = dy if use_in_place_dq else torch.empty_like(dy)
    dkv_b = dy.new_empty(batch_size, seq_len, num_heads, d_nope if skip_dv_copy else (d_nope + d_v))
    dk_rot = dy.new_empty(k_rot_shape)
    block_nope, block_rope_half, block_v, even_dims, n_head_tiles, reduce_tile, even_reduce = _mla_qkv_launch_shape(
        num_heads, d_nope, d_rope, d_v
    )
    dev_idx = (dy.device.index or 0) if dy.device.type == "cuda" else -1
    align_or = (
        dy.data_ptr()
        | dk.data_ptr()
        | dv.data_ptr()
        | cos_t.data_ptr()
        | sin_t.data_ptr()
        | pos_t.data_ptr()
        | dq.data_ptr()
        | dkv_b.data_ptr()
        | dk_rot.data_ptr()
    ) & 15
    single_batch = batch_size == 1
    pow2_seq = (not single_batch) and seq_len > 0 and (seq_len & (seq_len - 1)) == 0
    seq_shift = (seq_len.bit_length() - 1) if pow2_seq else 0
    use_unified = _use_unified_bwd and even_dims and num_heads in (16, 32)
    bwd_head_tile = num_heads if use_unified else _KV_HEAD_TILE
    bwd_n_tiles = 1 if use_unified else n_head_tiles
    bwd_warps = 4 if (unit_scale and use_in_place_dq) else (8 if (use_unified and num_heads == 32) else 4)
    gx = (batch_size * seq_len) if use_unified else (batch_size * seq_len * (n_head_tiles + 1))
    cache_key = (
        _mla_qkv_rope_scale_expand_bwd_kernel,
        dev_idx,
        dy.dtype,
        dk.dtype,
        dv.dtype,
        cos_t.dtype,
        sin_t.dtype,
        pos_t.dtype,
        num_heads,
        d_nope,
        d_rope,
        d_v,
        interleave,
        single_batch,
        pow2_seq,
        skip_dv_copy,
        use_unified,
        use_in_place_dq,
        unit_scale,
    )
    runtime_args = (
        dy,
        dk,
        dv,
        cos_t,
        sin_t,
        pos_t,
        dq,
        dkv_b,
        dk_rot,
        seq_len,
        seq_shift,
        cos_b_s,
        cos_s_s,
        sin_b_s,
        sin_s_s,
        pos_b_s,
        pos_s_s,
        float(beta),
        float(orig_max_pe),
    )
    if not try_direct_launch(
        _mla_qkv_rope_scale_expand_bwd_kernel, gx, 1, 1, cache_key, dev_idx, align_or, runtime_args
    ):
        launch_triton_kernel(
            _mla_qkv_rope_scale_expand_bwd_kernel,
            (gx,),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "NUM_HEADS": num_heads,
                "D_NOPE": d_nope,
                "D_ROPE": d_rope,
                "D_V": d_v,
                "INTERLEAVE": interleave,
                "SINGLE_BATCH": single_batch,
                "SKIP_DV_COPY": skip_dv_copy,
                "EVEN_DIMS": even_dims,
                "EVEN_REDUCE": even_reduce,
                "HEAD_TILE": bwd_head_tile,
                "N_HEAD_TILES": bwd_n_tiles,
                "REDUCE_TILE": reduce_tile,
                "BLOCK_NOPE": block_nope,
                "BLOCK_ROPE_HALF": block_rope_half,
                "BLOCK_V": block_v,
                "UNIFIED": use_unified,
                "POW2_SEQ": pow2_seq,
                "IN_PLACE_DQ": use_in_place_dq,
                "UNIT_SCALE": unit_scale,
                "num_warps": bwd_warps,
            },
        )
    return dq, dkv_b, dk_rot


class _MlaQkvRopeScaleExpand(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        kv_b: torch.Tensor,
        k_rot: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        d_nope: int,
        d_rope: int,
        d_v: int,
        beta: float,
        orig_max_pe: int,
        interleave: bool,
        in_place_q: bool = False,
        zero_copy_v: bool = False,
        in_place_dq: bool = False,
        unit_scale: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_out, k_out, v_out, q_c, use_in_place_q, cos_t, sin_t, pos_t, strides = _launch_mla_qkv_fwd(
            q,
            kv_b,
            k_rot,
            cos,
            sin,
            position_ids,
            d_nope,
            d_rope,
            d_v,
            beta,
            orig_max_pe,
            interleave,
            in_place_q=in_place_q,
            zero_copy_v=zero_copy_v,
            unit_scale=unit_scale,
        )
        if use_in_place_q:
            ctx.mark_dirty(q_c)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(cos_t, sin_t, pos_t)
        ctx.strides = strides
        ctx.dims = (d_nope, d_rope, d_v, float(beta), float(orig_max_pe), interleave)
        ctx.q_shape = q.shape
        ctx.k_rot_shape = k_rot.shape
        ctx.in_place_dq = in_place_dq
        ctx.unit_scale = unit_scale
        return q_out, k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        cos_t, sin_t, pos_t = ctx.saved_tensors
        cos_b_s, cos_s_s, sin_b_s, sin_s_s, pos_b_s, pos_s_s = ctx.strides
        d_nope, d_rope, d_v, beta, orig_max_pe, interleave = ctx.dims
        need_q = grad_q is not None and ctx.needs_input_grad[0]
        need_kv = (grad_k is not None or grad_v is not None) and (ctx.needs_input_grad[1] or ctx.needs_input_grad[2])

        if need_q and need_kv:
            d_q = d_nope + d_rope
            dy_c = grad_q if grad_q.is_contiguous() else grad_q.contiguous()
            if dy_c.ndim == 3:
                batch_size, seq_len, flat_q = dy_c.shape
                num_heads = flat_q // d_q
                dy = dy_c.view(batch_size, seq_len, num_heads, d_q)
            else:
                batch_size, seq_len, num_heads, _ = dy_c.shape
                dy = dy_c
            dk = (
                (grad_k if grad_k.is_contiguous() else grad_k.contiguous())
                if grad_k is not None
                else dy.new_zeros(batch_size, seq_len, num_heads, d_q)
            )
            dv = (
                (grad_v if grad_v.is_contiguous() else grad_v.contiguous())
                if grad_v is not None
                else dy.new_zeros(batch_size, seq_len, num_heads, d_v)
            )
            dq, dkv_b, dk_rot = _launch_mla_qkv_bwd_fused(
                dy,
                dk,
                dv,
                cos_t,
                sin_t,
                pos_t,
                ctx.strides,
                d_nope,
                d_rope,
                d_v,
                beta,
                orig_max_pe,
                interleave,
                ctx.k_rot_shape,
                skip_dv_copy=False,
                in_place_dq=ctx.in_place_dq,
                unit_scale=ctx.unit_scale,
            )
            return (
                dq.view(ctx.q_shape),
                dkv_b if ctx.needs_input_grad[1] else None,
                dk_rot if ctx.needs_input_grad[2] else None,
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
                None,
                None,
            )

        dq = None
        if need_q:
            d_q = d_nope + d_rope
            dy_c = grad_q.contiguous()
            if dy_c.ndim == 3:
                batch_size, seq_len, flat_q = dy_c.shape
                num_heads = flat_q // d_q
                dy = dy_c.view(batch_size, seq_len, num_heads, d_q)
            else:
                batch_size, seq_len, num_heads, _ = dy_c.shape
                dy = dy_c
            n_tokens = batch_size * seq_len
            dq = torch.empty_like(dy)
            _launch_mla_q_rope_scale_bwd(
                dy,
                cos_t,
                sin_t,
                pos_t,
                dq,
                n_tokens,
                seq_len,
                num_heads,
                ctx.strides,
                d_nope,
                d_rope,
                beta,
                orig_max_pe,
                interleave,
            )

        dkv_b = dk_rot = None
        if need_kv:
            ref = grad_k if grad_k is not None else grad_v
            batch_size, seq_len, num_heads, _ = ref.shape
            n_tokens = batch_size * seq_len
            dk = (
                grad_k.contiguous()
                if grad_k is not None
                else ref.new_zeros(batch_size, seq_len, num_heads, d_nope + d_rope)
            )
            dv = grad_v.contiguous() if grad_v is not None else ref.new_zeros(batch_size, seq_len, num_heads, d_v)
            dkv_b = dk.new_empty(batch_size, seq_len, num_heads, d_nope + d_v)
            dk_rot_flat = dk.new_empty(n_tokens, d_rope)
            _launch_mla_kv_rope_expand_bwd(
                dk,
                dv,
                cos_t,
                sin_t,
                dkv_b,
                dk_rot_flat,
                n_tokens,
                seq_len,
                num_heads,
                cos_b_s,
                cos_s_s,
                sin_b_s,
                sin_s_s,
                d_nope,
                d_rope,
                d_v,
                interleave,
            )
            dk_rot = dk_rot_flat.view(ctx.k_rot_shape)
        return (
            dq.view(ctx.q_shape) if dq is not None else None,
            dkv_b if ctx.needs_input_grad[1] else None,
            dk_rot if ctx.needs_input_grad[2] else None,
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
            None,
            None,
        )


def mla_q_rope_scale(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    d_nope: int,
    d_rope: int,
    beta: float,
    orig_max_pe: int,
    interleave: bool,
) -> torch.Tensor:
    """Apply MLA rotary embedding to ``q[..., d_nope:]`` and llama-4 log scale across all channels in one BSHD pass."""
    return _MlaQRopeScale.apply(q, cos, sin, position_ids, d_nope, d_rope, beta, orig_max_pe, interleave)


def mla_kv_rope_expand(
    kv_b: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    d_nope: int,
    d_rope: int,
    d_v: int,
    interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate shared ``k_rot`` once per token and assemble contiguous BSHD ``(K, V)`` from ``kv_b``."""
    return _MlaKvRopeExpand.apply(kv_b, k_rot, cos, sin, d_nope, d_rope, d_v, interleave)


def mla_qkv_rope_scale_expand(
    q: torch.Tensor,
    kv_b: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    d_nope: int,
    d_rope: int,
    d_v: int,
    beta: float,
    orig_max_pe: int,
    interleave: bool,
    in_place_q: bool = False,
    zero_copy_v: bool = False,
    in_place_dq: bool = False,
    unit_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch BSHD MLA Q-RoPE+llama-4 scale and KV-RoPE+expand, loading ``cos``/``sin`` once per token.
    ``in_place_q`` overwrites a non-leaf non-view contiguous ``q`` and skips ``q_nope`` where ``scale == 1.0``;
    ``zero_copy_v`` returns the strided BSHD view ``kv_b[..., d_nope:]`` without copying ``V``."""
    if not torch.is_grad_enabled() or not (q.requires_grad or kv_b.requires_grad or k_rot.requires_grad):
        q_out, k_out, v_out, *_ = _launch_mla_qkv_fwd(
            q,
            kv_b,
            k_rot,
            cos,
            sin,
            position_ids,
            d_nope,
            d_rope,
            d_v,
            beta,
            orig_max_pe,
            interleave,
            in_place_q=in_place_q,
            zero_copy_v=zero_copy_v,
            unit_scale=unit_scale,
        )
        return q_out, k_out, v_out
    return _MlaQkvRopeScaleExpand.apply(
        q,
        kv_b,
        k_rot,
        cos,
        sin,
        position_ids,
        d_nope,
        d_rope,
        d_v,
        beta,
        orig_max_pe,
        interleave,
        in_place_q,
        zero_copy_v,
        in_place_dq,
        unit_scale,
    )


@triton.jit(do_not_specialize=["d_nope", "d_v", "kv_rank"])
def _split_w_kv_b_kernel(
    w_ptr,
    wk_ptr,
    wv_ptr,
    d_nope,
    d_v,
    kv_rank,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Single-pass coalesced unpack of contiguous ``w_kv_b [H, d_nope + d_v, kv_rank]`` into ``w_k`` and ``w_v``."""
    h = tl.program_id(0).to(tl.int64)
    r_start = tl.program_id(1).to(tl.int64) * BLOCK_R
    d_kv = d_nope + d_v
    is_k = r_start < d_nope
    r_offs = tl.arange(0, BLOCK_R)[:, None]
    src_rows = (h * d_kv + r_start + r_offs) * kv_rank
    dst_rows = (h * d_nope + r_start + r_offs) * kv_rank if is_k else (h * d_v + (r_start - d_nope) + r_offs) * kv_rank
    offs = tl.arange(0, BLOCK_K)[None, :]
    for col in range(0, kv_rank, BLOCK_K):
        c = col + offs
        if EVEN_K:
            vals = tl.load(w_ptr + src_rows + c, eviction_policy="evict_first")
            if is_k:
                tl.store(wk_ptr + dst_rows + c, vals)
            else:
                tl.store(wv_ptr + dst_rows + c, vals)
        else:
            mask = c < kv_rank
            vals = tl.load(w_ptr + src_rows + c, mask=mask, other=0, eviction_policy="evict_first")
            if is_k:
                tl.store(wk_ptr + dst_rows + c, vals, mask=mask)
            else:
                tl.store(wv_ptr + dst_rows + c, vals, mask=mask)


@triton.jit(do_not_specialize=["d_nope", "d_v", "kv_rank"])
def _pack_dw_kv_b_kernel(
    dwk_ptr,
    dwv_ptr,
    dw_ptr,
    d_nope,
    d_v,
    kv_rank,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Single-pass coalesced pack of ``dw_k [H, d_nope, kv_rank]`` and ``dw_v [H, d_v, kv_rank]`` into ``d_w_kv_b``."""
    h = tl.program_id(0).to(tl.int64)
    r_start = tl.program_id(1).to(tl.int64) * BLOCK_R
    d_kv = d_nope + d_v
    is_k = r_start < d_nope
    r_offs = tl.arange(0, BLOCK_R)[:, None]
    src_rows = (h * d_nope + r_start + r_offs) * kv_rank if is_k else (h * d_v + (r_start - d_nope) + r_offs) * kv_rank
    dst_rows = (h * d_kv + r_start + r_offs) * kv_rank
    offs = tl.arange(0, BLOCK_K)[None, :]
    for col in range(0, kv_rank, BLOCK_K):
        c = col + offs
        if EVEN_K:
            vals = (
                tl.load(dwk_ptr + src_rows + c, eviction_policy="evict_first")
                if is_k
                else tl.load(dwv_ptr + src_rows + c, eviction_policy="evict_first")
            )
            tl.store(dw_ptr + dst_rows + c, vals)
        else:
            mask = c < kv_rank
            vals = (
                tl.load(dwk_ptr + src_rows + c, mask=mask, other=0, eviction_policy="evict_first")
                if is_k
                else tl.load(dwv_ptr + src_rows + c, mask=mask, other=0, eviction_policy="evict_first")
            )
            tl.store(dw_ptr + dst_rows + c, vals, mask=mask)


def _split_w_kv_b(w_kv_b: torch.Tensor, num_heads: int, d_nope: int, d_v: int) -> tuple[torch.Tensor, torch.Tensor]:
    kv_rank = w_kv_b.shape[-1]
    wk = w_kv_b.new_empty(num_heads * d_nope, kv_rank)
    wv = w_kv_b.new_empty(num_heads * d_v, kv_rank)
    block_r = 16 if (d_nope % 16 == 0 and d_v % 16 == 0) else 1
    gy = (d_nope + d_v) // block_r
    block_k = min(512, max(64, triton.next_power_of_2(kv_rank)))
    even_k = kv_rank % block_k == 0
    dev_idx = (w_kv_b.device.index or 0) if w_kv_b.device.type == "cuda" else -1
    align_or = ((w_kv_b.data_ptr() | wk.data_ptr() | wv.data_ptr()) & 15) | (
        (num_heads * (d_nope + d_v) * kv_rank) >> 31
    )
    cache_key = (_split_w_kv_b_kernel, dev_idx, w_kv_b.dtype, block_r, block_k, even_k)
    runtime_args = (w_kv_b, wk, wv, d_nope, d_v, kv_rank)
    if not try_direct_launch(_split_w_kv_b_kernel, num_heads, gy, 1, cache_key, dev_idx, align_or, runtime_args):
        launch_triton_kernel(
            _split_w_kv_b_kernel,
            (num_heads, gy),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {"BLOCK_R": block_r, "BLOCK_K": block_k, "EVEN_K": even_k, "num_warps": 4},
        )
    return wk, wv


def _pack_dw_kv_b(
    dw_k: torch.Tensor, dw_v: torch.Tensor, num_heads: int, d_nope: int, d_v: int, out_shape: tuple[int, ...]
) -> torch.Tensor:
    if not dw_k.is_cuda:
        return torch.cat((dw_k, dw_v), dim=1).view(out_shape)
    kv_rank = dw_k.shape[-1]
    dw_k_c = dw_k.contiguous()
    dw_v_c = dw_v.contiguous()
    dw = dw_k_c.new_empty(out_shape)
    block_r = 16 if (d_nope % 16 == 0 and d_v % 16 == 0) else 1
    gy = (d_nope + d_v) // block_r
    block_k = min(512, max(64, triton.next_power_of_2(kv_rank)))
    even_k = kv_rank % block_k == 0
    dev_idx = dw_k_c.device.index or 0
    align_or = ((dw_k_c.data_ptr() | dw_v_c.data_ptr() | dw.data_ptr()) & 15) | (
        (num_heads * (d_nope + d_v) * kv_rank) >> 31
    )
    cache_key = (_pack_dw_kv_b_kernel, dev_idx, dw_k_c.dtype, dw_v_c.dtype, block_r, block_k, even_k)
    runtime_args = (dw_k_c, dw_v_c, dw, d_nope, d_v, kv_rank)
    if not try_direct_launch(_pack_dw_kv_b_kernel, num_heads, gy, 1, cache_key, dev_idx, align_or, runtime_args):
        launch_triton_kernel(
            _pack_dw_kv_b_kernel,
            (num_heads, gy),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {"BLOCK_R": block_r, "BLOCK_K": block_k, "EVEN_K": even_k, "num_warps": 4},
        )
    return dw


def _mla_kv_proj_bwd_core(
    kv_normed: torch.Tensor,
    w_kv_b: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    pos_t: torch.Tensor,
    strides: tuple[int, ...],
    dims: tuple[int, int, int, float, float, bool],
    k_rot_shape: tuple[int, ...],
    grad_q: torch.Tensor | None,
    grad_k: torch.Tensor | None,
    grad_v: torch.Tensor | None,
    *,
    need_q: bool,
    need_kv_in: bool,
    need_w_kv: bool,
    need_k_rot: bool,
    skip_dv_copy: bool = True,
    in_place_dq: bool = False,
    unit_scale: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Shared backward for ``_MlaKvProjQkvRopeScaleExpand`` and ``_ReplayMlaPreAttn``."""
    d_nope, d_rope, d_v, beta, orig_max_pe, interleave = dims
    need_kv = (grad_k is not None or grad_v is not None) and (need_kv_in or need_w_kv or need_k_rot)
    work_dtype = w_kv_b.dtype
    if grad_q is not None and grad_q.dtype != work_dtype:
        grad_q = grad_q.to(work_dtype)
    if grad_k is not None and grad_k.dtype != work_dtype:
        grad_k = grad_k.to(work_dtype)
    if grad_v is not None and grad_v.dtype != work_dtype:
        grad_v = grad_v.to(work_dtype)

    if need_q and need_kv:
        d_q = d_nope + d_rope
        dy_c = grad_q if grad_q.is_contiguous() else grad_q.contiguous()
        if dy_c.ndim == 3:
            batch_size, seq_len, flat_q = dy_c.shape
            num_heads = flat_q // d_q
            dy = dy_c.view(batch_size, seq_len, num_heads, d_q)
        else:
            batch_size, seq_len, num_heads, _ = dy_c.shape
            dy = dy_c
        n_tokens = batch_size * seq_len
        kv_rank = kv_normed.shape[-1]
        dk = (
            (grad_k if grad_k.is_contiguous() else grad_k.contiguous())
            if grad_k is not None
            else dy.new_zeros(batch_size, seq_len, num_heads, d_q)
        )
        # Only split kv_b backward into 4 GEMMs + _split_w_kv_b/_pack_dw_kv_b when dv copy exceeds weight/dweight
        # unpack+pack traffic (crossover ~T=2048 on Mistral4; at 1k fused 2-GEMM saves 4 launches + ~11 MiB/layer).
        dv_copy_bytes = n_tokens * num_heads * d_v * dy.element_size()
        w_pack_bytes = w_kv_b.nbytes * (2 if need_w_kv else 1)
        use_skip_dv_copy = skip_dv_copy and (dv_copy_bytes > w_pack_bytes)
        if not use_skip_dv_copy:
            dv_in = (
                (grad_v if grad_v.is_contiguous() else grad_v.contiguous())
                if grad_v is not None
                else dy.new_zeros(batch_size, seq_len, num_heads, d_v)
            )
            dq, dkv_b, dk_rot = _launch_mla_qkv_bwd_fused(
                dy,
                dk,
                dv_in,
                cos_t,
                sin_t,
                pos_t,
                strides,
                d_nope,
                d_rope,
                d_v,
                beta,
                orig_max_pe,
                interleave,
                k_rot_shape,
                skip_dv_copy=False,
                in_place_dq=in_place_dq,
                unit_scale=unit_scale,
            )
            d_kv_normed = None
            d_w_kv_b = None
            if need_kv_in or need_w_kv:
                dkv_2d = dkv_b.view(n_tokens, num_heads * (d_nope + d_v))
                if need_kv_in:
                    d_kv_normed = torch.mm(dkv_2d, w_kv_b).view(batch_size, seq_len, kv_rank)
                if need_w_kv:
                    d_w_kv_b = torch.mm(dkv_2d.t(), kv_normed.reshape(n_tokens, kv_rank))
            return dq, d_kv_normed, d_w_kv_b, (dk_rot if need_k_rot else None)
        dq, dk_nope, dk_rot = _launch_mla_qkv_bwd_fused(
            dy,
            dk,
            dy,
            cos_t,
            sin_t,
            pos_t,
            strides,
            d_nope,
            d_rope,
            d_v,
            beta,
            orig_max_pe,
            interleave,
            k_rot_shape,
            skip_dv_copy=True,
            in_place_dq=in_place_dq,
            unit_scale=unit_scale,
        )
        d_kv_normed = None
        d_w_kv_b = None
        if need_kv_in or need_w_kv:
            dk_nope_2d = dk_nope.view(n_tokens, num_heads * d_nope)
            dv_2d = (
                (grad_v if grad_v.is_contiguous() else grad_v.contiguous()).view(n_tokens, num_heads * d_v)
                if grad_v is not None
                else None
            )
            # Consume freshly written dk_nope first while hot in L2, then pair both dv GEMMs together.
            if need_kv_in and dv_2d is not None and w_kv_b.is_cuda and w_kv_b.is_contiguous():
                w_k_2d, w_v_2d = _split_w_kv_b(w_kv_b, num_heads, d_nope, d_v)
            elif need_kv_in:
                w_3d = w_kv_b.view(num_heads, d_nope + d_v, kv_rank)
                w_k_2d = w_3d[:, :d_nope, :].reshape(num_heads * d_nope, kv_rank)
                w_v_2d = w_3d[:, d_nope:, :].reshape(num_heads * d_v, kv_rank) if dv_2d is not None else None
            else:
                w_k_2d = w_v_2d = None
            kv_2d = kv_normed.reshape(n_tokens, kv_rank) if need_w_kv else None
            d_kv_2d = torch.mm(dk_nope_2d, w_k_2d) if (need_kv_in and w_k_2d is not None) else None
            dw_k = torch.mm(dk_nope_2d.t(), kv_2d).view(num_heads, d_nope, kv_rank) if need_w_kv else None
            if dv_2d is not None:
                if need_kv_in and w_v_2d is not None:
                    torch.addmm(d_kv_2d, dv_2d, w_v_2d, out=d_kv_2d)
                if need_w_kv:
                    dw_v = torch.mm(dv_2d.t(), kv_2d).view(num_heads, d_v, kv_rank)
            elif need_w_kv:
                dw_v = w_kv_b.new_zeros(num_heads, d_v, kv_rank)
            if need_kv_in:
                d_kv_normed = d_kv_2d.view(batch_size, seq_len, kv_rank)
            if need_w_kv:
                assert dw_k is not None
                d_w_kv_b = _pack_dw_kv_b(dw_k, dw_v, num_heads, d_nope, d_v, w_kv_b.shape)
        return dq, d_kv_normed, d_w_kv_b, (dk_rot if need_k_rot else None)

    batch_size, seq_len, kv_rank = kv_normed.shape
    num_heads = w_kv_b.shape[0] // (d_nope + d_v)
    n_tokens = batch_size * seq_len
    dq = None
    if need_q:
        dy_c = grad_q.contiguous()
        dy = dy_c.view(batch_size, seq_len, num_heads, d_nope + d_rope) if dy_c.ndim == 3 else dy_c
        dq = torch.empty_like(dy)
        _launch_mla_q_rope_scale_bwd(
            dy,
            cos_t,
            sin_t,
            pos_t,
            dq,
            n_tokens,
            seq_len,
            num_heads,
            strides,
            d_nope,
            d_rope,
            beta,
            orig_max_pe,
            interleave,
        )
    d_kv_normed = None
    d_w_kv_b = None
    dk_rot = None
    if need_kv:
        cos_b_s, cos_s_s, sin_b_s, sin_s_s, _, _ = strides
        ref_t = grad_k if grad_k is not None else grad_v
        dk_nope_2d = (
            grad_k[..., :d_nope].contiguous().view(n_tokens, num_heads * d_nope) if grad_k is not None else None
        )
        dv_2d = (
            (grad_v if grad_v.is_contiguous() else grad_v.contiguous()).view(n_tokens, num_heads * d_v)
            if grad_v is not None
            else None
        )
        if need_kv_in:
            w_3d = w_kv_b.view(num_heads, d_nope + d_v, kv_rank)
            d_kv_2d = None
            if dv_2d is not None:
                d_kv_2d = torch.mm(dv_2d, w_3d[:, d_nope:, :].reshape(num_heads * d_v, kv_rank))
            if dk_nope_2d is not None:
                w_k = w_3d[:, :d_nope, :].reshape(num_heads * d_nope, kv_rank)
                if d_kv_2d is None:
                    d_kv_2d = torch.mm(dk_nope_2d, w_k)
                else:
                    torch.addmm(d_kv_2d, dk_nope_2d, w_k, out=d_kv_2d)
            d_kv_normed = (
                d_kv_2d.view(batch_size, seq_len, kv_rank) if d_kv_2d is not None else torch.zeros_like(kv_normed)
            )
        if need_w_kv:
            kv_2d = kv_normed.reshape(n_tokens, kv_rank)
            dw_k = (
                torch.mm(dk_nope_2d.t(), kv_2d).view(num_heads, d_nope, kv_rank)
                if dk_nope_2d is not None
                else w_kv_b.new_zeros(num_heads, d_nope, kv_rank)
            )
            dw_v = (
                torch.mm(dv_2d.t(), kv_2d).view(num_heads, d_v, kv_rank)
                if dv_2d is not None
                else w_kv_b.new_zeros(num_heads, d_v, kv_rank)
            )
            d_w_kv_b = _pack_dw_kv_b(dw_k, dw_v, num_heads, d_nope, d_v, w_kv_b.shape)
        if need_k_rot:
            if grad_k is not None:
                dk_c = grad_k if grad_k.is_contiguous() else grad_k.contiguous()
                dv_tmp = dk_c.new_zeros(batch_size, seq_len, num_heads, d_v)
                dkv_b_tmp = dk_c.new_empty(batch_size, seq_len, num_heads, d_nope + d_v)
                dk_rot_flat = dk_c.new_empty(n_tokens, d_rope)
                _launch_mla_kv_rope_expand_bwd(
                    dk_c,
                    dv_tmp,
                    cos_t,
                    sin_t,
                    dkv_b_tmp,
                    dk_rot_flat,
                    n_tokens,
                    seq_len,
                    num_heads,
                    cos_b_s,
                    cos_s_s,
                    sin_b_s,
                    sin_s_s,
                    d_nope,
                    d_rope,
                    d_v,
                    interleave,
                )
                dk_rot = dk_rot_flat.view(k_rot_shape)
            else:
                dk_rot = ref_t.new_zeros(k_rot_shape)
    return dq, d_kv_normed, d_w_kv_b, dk_rot


class _MlaKvProjQkvRopeScaleExpand(torch.autograd.Function):
    """Fuses bias-free ``kv_b_proj`` with ``mla_qkv_rope_scale_expand`` so backward computes ``d_kv_normed`` and
    ``d_w_kv_b`` directly from contiguous ``dv`` and ``dk_nope`` without allocating or copying ``dkv_b``."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        kv_normed: torch.Tensor,
        w_kv_b: torch.Tensor,
        k_rot: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        d_nope: int,
        d_rope: int,
        d_v: int,
        beta: float,
        orig_max_pe: int,
        interleave: bool,
        in_place_q: bool = False,
        zero_copy_v: bool = False,
        in_place_dq: bool = False,
        unit_scale: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if q.ndim == 3:
            batch_size, seq_len, flat_q = q.shape
            num_heads = flat_q // (d_nope + d_rope)
        else:
            batch_size, seq_len, num_heads, _ = q.shape
        kv_b = F.linear(kv_normed, w_kv_b).view(batch_size, seq_len, num_heads, d_nope + d_v)
        q_out, k_out, v_out, q_c, use_in_place_q, cos_t, sin_t, pos_t, strides = _launch_mla_qkv_fwd(
            q,
            kv_b,
            k_rot,
            cos,
            sin,
            position_ids,
            d_nope,
            d_rope,
            d_v,
            beta,
            orig_max_pe,
            interleave,
            in_place_q=in_place_q,
            zero_copy_v=zero_copy_v,
            unit_scale=unit_scale,
        )
        if use_in_place_q:
            ctx.mark_dirty(q_c)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(kv_normed, w_kv_b, cos_t, sin_t, pos_t)
        ctx.strides = strides
        ctx.dims = (d_nope, d_rope, d_v, float(beta), float(orig_max_pe), interleave)
        ctx.q_shape = q.shape
        ctx.k_rot_shape = k_rot.shape
        ctx.in_place_dq = in_place_dq
        ctx.unit_scale = unit_scale
        return q_out, k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        kv_normed, w_kv_b, cos_t, sin_t, pos_t = ctx.saved_tensors
        dq, d_kv_normed, d_w_kv_b, dk_rot = _mla_kv_proj_bwd_core(
            kv_normed,
            w_kv_b,
            cos_t,
            sin_t,
            pos_t,
            ctx.strides,
            ctx.dims,
            ctx.k_rot_shape,
            grad_q,
            grad_k,
            grad_v,
            need_q=grad_q is not None and ctx.needs_input_grad[0],
            need_kv_in=ctx.needs_input_grad[1],
            need_w_kv=ctx.needs_input_grad[2],
            need_k_rot=ctx.needs_input_grad[3],
            in_place_dq=ctx.in_place_dq,
            unit_scale=ctx.unit_scale,
        )
        return (
            dq.view(ctx.q_shape) if dq is not None else None,
            d_kv_normed,
            d_w_kv_b,
            dk_rot,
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
            None,
            None,
        )


def mla_pre_attn_forward_no_grad(
    q_in: torch.Tensor,
    w_q: torch.Tensor,
    kv_normed: torch.Tensor,
    w_kv_b: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    d_nope: int,
    d_rope: int,
    d_v: int,
    beta: float,
    orig_max_pe: int,
    interleave: bool,
    zero_copy_v: bool = False,
    unit_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple]:
    """Run bias-free ``q_b_proj`` + ``kv_b_proj`` + MLA RoPE/scale/expand without autograd so uncheckpointed MLA
    attention can drop ``(Q, K, V)`` across backward and recompute them on demand."""
    batch_size, seq_len = q_in.shape[0], q_in.shape[1]
    num_heads = w_q.shape[0] // (d_nope + d_rope)
    with torch.no_grad(), torch.amp.autocast(w_q.device.type, enabled=False):
        q_states = F.linear(q_in, w_q)
        kv_b = F.linear(kv_normed, w_kv_b).view(batch_size, seq_len, num_heads, d_nope + d_v)
        q_out, k_out, v_out, _, _, cos_t, sin_t, pos_t, strides = _launch_mla_qkv_fwd(
            q_states,
            kv_b,
            k_rot,
            cos,
            sin,
            position_ids,
            d_nope,
            d_rope,
            d_v,
            beta,
            orig_max_pe,
            interleave,
            in_place_q=True,
            zero_copy_v=zero_copy_v,
            unit_scale=unit_scale,
        )
        q_out = q_out.view(batch_size, seq_len, num_heads, d_nope + d_rope)
    return q_out, k_out, v_out, cos_t, sin_t, pos_t, strides


def mla_pre_attn_backward_from_dqkv(
    q_in: torch.Tensor,
    w_q: torch.Tensor,
    kv_normed: torch.Tensor,
    w_kv_b: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    pos_t: torch.Tensor,
    strides: tuple,
    dims: tuple,
    k_rot_shape: tuple[int, ...],
    grad_q: torch.Tensor | None,
    grad_k: torch.Tensor | None,
    grad_v: torch.Tensor | None,
    *,
    need_q_in: bool,
    need_w_q: bool,
    need_kv_in: bool,
    need_w_kv: bool,
    need_k_rot: bool,
    in_place_dq: bool = False,
    unit_scale: bool = False,
):
    """Fused MLA backward from ``(grad_q, grad_k, grad_v)`` directly to ``(d_q_in, d_w_q, d_kv_normed, d_w_kv_b, d_k_rot)``."""
    need_q_proj = grad_q is not None and (need_q_in or need_w_q)
    n_tokens = q_in.shape[0] * q_in.shape[1]
    dq_raw, d_kv_normed, d_w_kv_b, dk_rot = _mla_kv_proj_bwd_core(
        kv_normed,
        w_kv_b,
        cos_t,
        sin_t,
        pos_t,
        strides,
        dims,
        k_rot_shape,
        grad_q,
        grad_k,
        grad_v,
        need_q=need_q_proj,
        need_kv_in=need_kv_in,
        need_w_kv=need_w_kv,
        need_k_rot=need_k_rot,
        skip_dv_copy=n_tokens >= _MIN_SKIP_DV_COPY_TOKENS,
        in_place_dq=in_place_dq,
        unit_scale=unit_scale,
    )
    d_q_in = None
    d_w_q = None
    if dq_raw is not None:
        with torch.amp.autocast(w_q.device.type, enabled=False):
            dq_2d = dq_raw.reshape(n_tokens, -1)
            if dq_2d.dtype != w_q.dtype:
                dq_2d = dq_2d.to(w_q.dtype)
            if need_q_in:
                d_q_in = torch.mm(dq_2d, w_q).view_as(q_in)
                if d_q_in.dtype != q_in.dtype:
                    d_q_in = d_q_in.to(q_in.dtype)
            if need_w_q:
                q_2d = q_in.reshape(n_tokens, -1)
                if 0 in q_2d.stride():
                    q_2d = q_2d.contiguous()
                if q_2d.dtype != w_q.dtype:
                    q_2d = q_2d.to(w_q.dtype)
                d_w_q = torch.mm(dq_2d.t(), q_2d)
    return d_q_in, d_w_q, d_kv_normed, d_w_kv_b, dk_rot


def _replay_mla_bwd_core(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
    q_in, w_q, kv_normed, w_kv_b, cos_t, sin_t, pos_t = ctx.saved_tensors
    return mla_pre_attn_backward_from_dqkv(
        q_in,
        w_q,
        kv_normed,
        w_kv_b,
        cos_t,
        sin_t,
        pos_t,
        ctx.strides,
        ctx.dims,
        ctx.k_rot_shape,
        grad_q,
        grad_k,
        grad_v,
        need_q_in=ctx.needs_input_grad[0],
        need_w_q=ctx.needs_input_grad[1],
        need_kv_in=ctx.needs_input_grad[2],
        need_w_kv=ctx.needs_input_grad[3],
        need_k_rot=ctx.needs_input_grad[4],
        in_place_dq=getattr(ctx, "in_place_dq", False),
        unit_scale=getattr(ctx, "unit_scale", False),
    )


class _ReplayMlaPreAttn(torch.autograd.Function):
    """Replay Pass-1 MLA ``(Q, K, V)`` during Pass-2 recompute, skipping ``q_b_proj`` + ``kv_b_proj`` + MLA RoPE
    forward while running the exact fused backward against Pass-2's live unsharded FSDP2 weights."""

    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,
        w_q: torch.Tensor,
        kv_normed: torch.Tensor,
        w_kv_b: torch.Tensor,
        k_rot: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        saved_q: torch.Tensor,
        saved_k: torch.Tensor,
        saved_v: torch.Tensor,
        d_nope: int,
        d_rope: int,
        d_v: int,
        beta: float,
        orig_max_pe: int,
        interleave: bool,
        in_place_dq: bool = False,
        unit_scale: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cos_t, cos_b_s, cos_s_s = _prepare_bs_strides(cos, has_feature_dim=True)
        sin_t, sin_b_s, sin_s_s = _prepare_bs_strides(sin, has_feature_dim=True)
        pos_t, pos_b_s, pos_s_s = _prepare_bs_strides(position_ids)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(q_in, w_q, kv_normed, w_kv_b, cos_t, sin_t, pos_t)
        ctx.strides = (cos_b_s, cos_s_s, sin_b_s, sin_s_s, pos_b_s, pos_s_s)
        ctx.dims = (d_nope, d_rope, d_v, float(beta), float(orig_max_pe), interleave)
        ctx.k_rot_shape = k_rot.shape
        ctx.in_place_dq = in_place_dq
        ctx.unit_scale = unit_scale
        q_out = saved_q.detach()
        k_out = saved_k.detach()
        v_out = saved_v.detach()
        if q_out.is_cuda:
            stream = torch.cuda.current_stream(q_out.device)
            q_out.record_stream(stream)
            k_out.record_stream(stream)
            v_out.record_stream(stream)
        return q_out.view_as(q_out), k_out.view_as(k_out), v_out.view_as(v_out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        return (*_replay_mla_bwd_core(ctx, grad_q, grad_k, grad_v), *(None,) * 14)


class _ReplayMlaQProj(torch.autograd.Function):
    """Lean Tier-3a Pass-2 MLA replay: reuses Pass-1 ``saved_q`` (skipping ``q_b_proj`` + Q-RoPE + Q-scale at 1/3 the
    stash bytes of full ``(Q, K, V)``) while recomputing ``kv_b_proj`` + zero-copy-V KV RoPE-expand."""

    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,
        w_q: torch.Tensor,
        kv_normed: torch.Tensor,
        w_kv_b: torch.Tensor,
        k_rot: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        saved_q: torch.Tensor,
        d_nope: int,
        d_rope: int,
        d_v: int,
        beta: float,
        orig_max_pe: int,
        interleave: bool,
        zero_copy_v: bool = True,
        in_place_dq: bool = False,
        unit_scale: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, num_heads, _ = saved_q.shape
        kv_b = F.linear(kv_normed, w_kv_b).view(batch_size, seq_len, num_heads, d_nope + d_v)
        _, k_out, v_out, _, _, cos_t, sin_t, pos_t, strides = _launch_mla_qkv_fwd(
            saved_q,
            kv_b,
            k_rot,
            cos,
            sin,
            position_ids,
            d_nope,
            d_rope,
            d_v,
            beta,
            orig_max_pe,
            interleave,
            in_place_q=False,
            zero_copy_v=zero_copy_v,
            skip_q=True,
            unit_scale=unit_scale,
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(q_in, w_q, kv_normed, w_kv_b, cos_t, sin_t, pos_t)
        ctx.strides = strides
        ctx.dims = (d_nope, d_rope, d_v, float(beta), float(orig_max_pe), interleave)
        ctx.k_rot_shape = k_rot.shape
        ctx.in_place_dq = in_place_dq
        ctx.unit_scale = unit_scale
        q_out = saved_q.detach()
        if q_out.is_cuda:
            q_out.record_stream(torch.cuda.current_stream(q_out.device))
        return q_out.view_as(q_out), k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        return (*_replay_mla_bwd_core(ctx, grad_q, grad_k, grad_v), *(None,) * 13)


def mla_q_replay_kv_proj_rope_expand(
    q_in: torch.Tensor,
    w_q: torch.Tensor,
    kv_normed: torch.Tensor,
    w_kv_b: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    saved_q: torch.Tensor,
    *,
    d_nope: int,
    d_rope: int,
    d_v: int,
    beta: float,
    orig_max_pe: int,
    interleave: bool,
    zero_copy_v: bool = True,
    in_place_dq: bool = False,
    unit_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lean Pass-2 MLA replay: reuses Pass-1 ``saved_q`` while recomputing ``kv_b_proj`` + KV RoPE-expand."""
    return _ReplayMlaQProj.apply(
        q_in,
        w_q,
        kv_normed,
        w_kv_b,
        k_rot,
        cos,
        sin,
        position_ids,
        saved_q,
        d_nope,
        d_rope,
        d_v,
        beta,
        orig_max_pe,
        interleave,
        zero_copy_v,
        in_place_dq,
        unit_scale,
    )


def mla_pre_attn_replay(
    q_in: torch.Tensor,
    w_q: torch.Tensor,
    kv_normed: torch.Tensor,
    w_kv_b: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    saved_q: torch.Tensor,
    saved_k: torch.Tensor,
    saved_v: torch.Tensor,
    *,
    d_nope: int,
    d_rope: int,
    d_v: int,
    beta: float,
    orig_max_pe: int,
    interleave: bool,
    in_place_dq: bool = False,
    unit_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pass-2 recompute replay for ``q_proj/q_b_proj`` + ``kv_b_proj`` + MLA RoPE+scale+expand."""
    return _ReplayMlaPreAttn.apply(
        q_in,
        w_q,
        kv_normed,
        w_kv_b,
        k_rot,
        cos,
        sin,
        position_ids,
        saved_q,
        saved_k,
        saved_v,
        d_nope,
        d_rope,
        d_v,
        beta,
        orig_max_pe,
        interleave,
        in_place_dq,
        unit_scale,
    )


def mla_kv_proj_qkv_rope_scale_expand(
    q: torch.Tensor,
    kv_normed: torch.Tensor,
    w_kv_b: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    d_nope: int,
    d_rope: int,
    d_v: int,
    beta: float,
    orig_max_pe: int,
    interleave: bool,
    in_place_q: bool = False,
    zero_copy_v: bool = False,
    in_place_dq: bool = False,
    unit_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ``kv_b_proj`` + ``mla_qkv_rope_scale_expand`` avoiding the ``dv`` backward packing copy into ``dkv_b``."""
    return _MlaKvProjQkvRopeScaleExpand.apply(
        q,
        kv_normed,
        w_kv_b,
        k_rot,
        cos,
        sin,
        position_ids,
        d_nope,
        d_rope,
        d_v,
        beta,
        orig_max_pe,
        interleave,
        in_place_q,
        zero_copy_v,
        in_place_dq,
        unit_scale,
    )


def warm_mla_rotary_kernels(
    device: torch.device,
    dtype: torch.dtype,
    num_heads: int,
    d_nope: int,
    d_rope: int,
    d_v: int,
    interleave: bool,
    *,
    batch_sizes: tuple[int, ...] = (1, 2),
    zero_copy_v_choices: tuple[bool, ...] = (False, True),
    warm_unfused: bool = True,
    warm_fused: bool = True,
    seq_len_is_pow2: bool | None = None,
) -> None:
    """Compile forward and backward MLA rotary kernels for tiny inputs so no training step triggers JIT. Rank-local."""
    with torch.cuda.device(device), torch.enable_grad():
        for bsz in batch_sizes:
            if bsz == 1 or seq_len_is_pow2 is True:
                seq_lens: tuple[int, ...] = (1,)
            elif seq_len_is_pow2 is False:
                seq_lens = (3,)
            else:
                seq_lens = (1, 3)
            for seq_len in seq_lens:
                kv_b = torch.zeros(
                    bsz, seq_len, num_heads, d_nope + d_v, device=device, dtype=dtype, requires_grad=True
                )
                k_rot = torch.zeros(bsz, seq_len, d_rope, device=device, dtype=dtype, requires_grad=True)
                cos = torch.ones(bsz, seq_len, d_rope, device=device, dtype=dtype)
                sin = torch.zeros(bsz, seq_len, d_rope, device=device, dtype=dtype)
                pos = torch.zeros(bsz, seq_len, device=device, dtype=torch.long)
                q_shape = (bsz, seq_len, num_heads, d_nope + d_rope)
                if warm_unfused:
                    for zero_copy_v in zero_copy_v_choices:
                        for unit_scale in (False, True):
                            q_base = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=True)
                            q_in = q_base + 0
                            q_out, k_out, v_out = mla_qkv_rope_scale_expand(
                                q_in,
                                kv_b,
                                k_rot,
                                cos,
                                sin,
                                pos,
                                d_nope=d_nope,
                                d_rope=d_rope,
                                d_v=d_v,
                                beta=0.1,
                                orig_max_pe=16384,
                                interleave=interleave,
                                in_place_q=True,
                                zero_copy_v=zero_copy_v,
                                unit_scale=unit_scale,
                            )
                            loss = q_out.sum() + k_out.sum() + v_out.sum()
                            torch.autograd.grad(loss, (q_base, kv_b, k_rot))
                if warm_fused:
                    wk_w, wv_w = _split_w_kv_b(
                        torch.zeros(num_heads * (d_nope + d_v), 512, device=device, dtype=dtype),
                        num_heads,
                        d_nope,
                        d_v,
                    )
                    _pack_dw_kv_b(
                        wk_w.view(num_heads, d_nope, 512),
                        wv_w.view(num_heads, d_v, 512),
                        num_heads,
                        d_nope,
                        d_v,
                        (num_heads * (d_nope + d_v), 512),
                    )
                    kv_normed = torch.zeros(bsz, seq_len, 16, device=device, dtype=dtype, requires_grad=True)
                    w_kv_b = torch.zeros(
                        num_heads * (d_nope + d_v), 16, device=device, dtype=dtype, requires_grad=True
                    )
                    for zero_copy_v in zero_copy_v_choices:
                        for unit_scale in (False, True):
                            q_base = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=True)
                            q_out, k_out, v_out = mla_kv_proj_qkv_rope_scale_expand(
                                q_base + 0,
                                kv_normed,
                                w_kv_b,
                                k_rot,
                                cos,
                                sin,
                                pos,
                                d_nope=d_nope,
                                d_rope=d_rope,
                                d_v=d_v,
                                beta=0.1,
                                orig_max_pe=16384,
                                interleave=interleave,
                                in_place_q=True,
                                zero_copy_v=zero_copy_v,
                                in_place_dq=True,
                                unit_scale=unit_scale,
                            )
                            torch.autograd.grad(
                                q_out.sum() + k_out.sum() + v_out.sum(), (q_base, kv_normed, w_kv_b, k_rot)
                            )
                            # Warm the skip_dv_copy=True backward kernel explicitly (seq_len=1 uses skip_dv_copy=False).
                            cos_w, cos_sb_w, cos_ss_w = _prepare_bs_strides(cos, has_feature_dim=True)
                            sin_w, sin_sb_w, sin_ss_w = _prepare_bs_strides(sin, has_feature_dim=True)
                            pos_w, pos_sb_w, pos_ss_w = _prepare_bs_strides(pos, has_feature_dim=False)
                            _launch_mla_qkv_bwd_fused(
                                q_out.detach(),
                                k_out.detach(),
                                q_out.detach(),
                                cos_w,
                                sin_w,
                                pos_w,
                                (cos_sb_w, cos_ss_w, sin_sb_w, sin_ss_w, pos_sb_w, pos_ss_w),
                                d_nope,
                                d_rope,
                                d_v,
                                0.1,
                                16384.0,
                                interleave,
                                k_rot.shape,
                                skip_dv_copy=True,
                                in_place_dq=True,
                                unit_scale=unit_scale,
                            )
                        q_in_r = torch.zeros(bsz, seq_len, 16, device=device, dtype=dtype, requires_grad=True)
                        w_q_r = torch.zeros(
                            num_heads * (d_nope + d_rope), 16, device=device, dtype=dtype, requires_grad=True
                        )
                        saved_q = torch.zeros(q_shape, device=device, dtype=dtype)
                        qr, kr, vr = mla_q_replay_kv_proj_rope_expand(
                            q_in_r,
                            w_q_r,
                            kv_normed,
                            w_kv_b,
                            k_rot,
                            cos,
                            sin,
                            pos,
                            saved_q,
                            d_nope=d_nope,
                            d_rope=d_rope,
                            d_v=d_v,
                            beta=0.1,
                            orig_max_pe=16384,
                            interleave=interleave,
                            zero_copy_v=zero_copy_v,
                            in_place_dq=True,
                        )
                        torch.autograd.grad(qr.sum() + kr.sum() + vr.sum(), (q_in_r, w_q_r, kv_normed, w_kv_b, k_rot))
