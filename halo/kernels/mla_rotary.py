"""Triton kernels for MLA query rotary + llama-4 logarithmic scale and KV rotary + head expansion. Each program owns
disjoint output elements with no atomics, so runs stay deterministic, and token counts are unspecialized so one
warm-up compiles the binary every sequence length uses."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_Q_HEAD_TILE = 8
_KV_HEAD_TILE = 8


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
    EVEN_DIMS: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    N_HEAD_TILES: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE_HALF: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Single-launch 1-D token-outer / head-tile-inner forward fusing Q rotary+llama-4 scale and KV rotary+expand in
    BSHD layout so all head tiles of token ``t`` share L2-resident ``cos``/``sin``/``pos``/``k_rot``."""
    pid = tl.program_id(0).to(tl.int64)
    tile_idx = (pid % N_HEAD_TILES).to(tl.int32)
    token = pid // N_HEAD_TILES
    batch_idx = token // seq_len
    seq_idx = token % seq_len
    head_start = tile_idx * HEAD_TILE
    D_Q: tl.constexpr = D_NOPE + D_ROPE
    D_KV: tl.constexpr = D_NOPE + D_V
    HALF_ROPE: tl.constexpr = D_ROPE // 2
    kr_row = batch_idx * kr_b_stride + seq_idx * kr_s_stride
    cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
    sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride
    pos_off = batch_idx * pos_b_stride + seq_idx * pos_s_stride
    out_dtype = q_out_ptr.dtype.element_ty

    pos_val = tl.load(pos_ptr + pos_off).to(tl.float32)
    # Warp-uniform check: 100% of tokens at 0 <= pos < orig_max_pe (16384 on Mistral4) have exact scale == 1.0.
    is_unit_scale = (pos_val >= 0.0) & (pos_val < orig_max_pe)
    scale = tl.full((), 1.0, dtype=tl.float32)
    if not is_unit_scale:
        scale = (1.0 + beta * tl.math.log(1.0 + tl.math.floor(pos_val / orig_max_pe))).to(out_dtype).to(tl.float32)

    token_heads = token * NUM_HEADS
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
        rot_mask_2d = h_mask[:, None] & rot_mask_1d[None, :]
        q_pair = _load_opt_mask(
            q_tok_ptr + q_rows[:, None] + D_NOPE + rot_cols[None, :], rot_mask_2d, EVEN_DIMS, not IN_PLACE_Q
        ).to(tl.float32)
        q1, q2 = tl.split(tl.reshape(q_pair, (HEAD_TILE, BLOCK_ROPE_HALF, 2)))
        r1 = (q1 * c[None, :] - q2 * s[None, :]).to(out_dtype).to(tl.float32)
        r2 = (q2 * c[None, :] + q1 * s[None, :]).to(out_dtype).to(tl.float32)
        k_pair = _load_opt_mask(k_rot_ptr + kr_row + rot_cols, rot_mask_1d, EVEN_DIMS, False).to(tl.float32)
        k1, k2 = tl.split(tl.reshape(k_pair, (BLOCK_ROPE_HALF, 2)))
        kr1 = (k1 * c - k2 * s).to(out_dtype)
        kr2 = (k2 * c + k1 * s).to(out_dtype)
    else:
        c1 = _load_opt_mask(cos_ptr + cos_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        s1 = _load_opt_mask(sin_ptr + sin_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        c2 = _load_opt_mask(cos_ptr + cos_row + HALF_ROPE + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        s2 = _load_opt_mask(sin_ptr + sin_row + HALF_ROPE + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        q1 = _load_opt_mask(
            q_tok_ptr + q_rows[:, None] + D_NOPE + j[None, :], j_mask_2d, EVEN_DIMS, not IN_PLACE_Q
        ).to(tl.float32)
        q2 = _load_opt_mask(
            q_tok_ptr + q_rows[:, None] + D_NOPE + HALF_ROPE + j[None, :], j_mask_2d, EVEN_DIMS, not IN_PLACE_Q
        ).to(tl.float32)
        r1 = (q1 * c1[None, :] - q2 * s1[None, :]).to(out_dtype).to(tl.float32)
        r2 = (q2 * c2[None, :] + q1 * s2[None, :]).to(out_dtype).to(tl.float32)
        k1 = _load_opt_mask(k_rot_ptr + kr_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        k2 = _load_opt_mask(k_rot_ptr + kr_row + HALF_ROPE + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        kr1 = (k1 * c1 - k2 * s1).to(out_dtype)
        kr2 = (k2 * c2 + k1 * s2).to(out_dtype)

    nope_off = tl.arange(0, BLOCK_NOPE)
    nope_mask = h_mask[:, None] & (nope_off < D_NOPE)[None, :]
    if IN_PLACE_Q:
        if not is_unit_scale:
            q_nope = _load_opt_mask(q_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, False).to(
                tl.float32
            )
            _store_opt_mask(
                q_out_tok_ptr + q_rows[:, None] + nope_off[None, :],
                (q_nope * scale).to(out_dtype),
                nope_mask,
                EVEN_DIMS,
                False,
            )
    elif is_unit_scale:
        q_nope_raw = _load_opt_mask(q_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True)
        _store_opt_mask(q_out_tok_ptr + q_rows[:, None] + nope_off[None, :], q_nope_raw, nope_mask, EVEN_DIMS, False)
    else:
        q_nope = _load_opt_mask(q_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True).to(
            tl.float32
        )
        _store_opt_mask(
            q_out_tok_ptr + q_rows[:, None] + nope_off[None, :],
            (q_nope * scale).to(out_dtype),
            nope_mask,
            EVEN_DIMS,
            False,
        )
    if is_unit_scale:
        q_r1_out, q_r2_out = r1.to(out_dtype), r2.to(out_dtype)
    else:
        q_r1_out, q_r2_out = (r1 * scale).to(out_dtype), (r2 * scale).to(out_dtype)
    _store_opt_mask(q_out_tok_ptr + q_rows[:, None] + D_NOPE + j[None, :], q_r1_out, j_mask_2d, EVEN_DIMS, False)
    _store_opt_mask(
        q_out_tok_ptr + q_rows[:, None] + D_NOPE + HALF_ROPE + j[None, :], q_r2_out, j_mask_2d, EVEN_DIMS, False
    )

    k_nope = _load_opt_mask(kv_tok_ptr + kv_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True)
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
    EVEN_DIMS: tl.constexpr,
    EVEN_REDUCE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    N_HEAD_TILES: tl.constexpr,
    REDUCE_TILE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE_HALF: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Single-launch 1-D token-outer / role-inner backward: ``role < N_HEAD_TILES`` runs loop-free head-parallel
    ``dq`` + ``dkv_b``; ``role == N_HEAD_TILES`` reduces ``dk_rope`` across heads into ``dk_rot`` without atomics,
    keeping all roles of token ``t`` L2-resident on ``cos``/``sin``/``pos``/``dk_out``."""
    N_ROLES: tl.constexpr = N_HEAD_TILES + 1
    pid = tl.program_id(0).to(tl.int64)
    role = (pid % N_ROLES).to(tl.int32)
    token = pid // N_ROLES
    batch_idx = token // seq_len
    seq_idx = token % seq_len
    D_Q: tl.constexpr = D_NOPE + D_ROPE
    D_KV: tl.constexpr = D_NOPE + D_V
    HALF_ROPE: tl.constexpr = D_ROPE // 2
    cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
    sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride
    out_dtype = dq_ptr.dtype.element_ty

    j = tl.arange(0, BLOCK_ROPE_HALF)
    j_mask = j < HALF_ROPE
    if INTERLEAVE:
        c = _load_opt_mask(cos_ptr + cos_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        s = _load_opt_mask(sin_ptr + sin_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        rot_cols = tl.arange(0, 2 * BLOCK_ROPE_HALF)
        rot_mask_1d = rot_cols < D_ROPE
    else:
        c1 = _load_opt_mask(cos_ptr + cos_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        s1 = _load_opt_mask(sin_ptr + sin_row + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        c2 = _load_opt_mask(cos_ptr + cos_row + HALF_ROPE + j, j_mask, EVEN_DIMS, False).to(tl.float32)
        s2 = _load_opt_mask(sin_ptr + sin_row + HALF_ROPE + j, j_mask, EVEN_DIMS, False).to(tl.float32)

    token_heads = token * NUM_HEADS
    dk_tok_ptr = dk_out_ptr + token_heads * D_Q

    if role == N_HEAD_TILES:
        acc1 = tl.zeros((BLOCK_ROPE_HALF,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_ROPE_HALF,), dtype=tl.float32)
        for h_start in tl.static_range(0, NUM_HEADS, REDUCE_TILE):
            r_heads = h_start + tl.arange(0, REDUCE_TILE)
            r_h_mask = r_heads < NUM_HEADS
            r_j_mask = r_h_mask[:, None] & j_mask[None, :]
            r_q_rows = r_heads * D_Q
            acc1 += tl.sum(
                _load_opt_mask(dk_tok_ptr + r_q_rows[:, None] + D_NOPE + j[None, :], r_j_mask, EVEN_REDUCE, True).to(
                    tl.float32
                ),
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
        return

    pos_off = batch_idx * pos_b_stride + seq_idx * pos_s_stride
    pos_val = tl.load(pos_ptr + pos_off).to(tl.float32)
    is_unit_scale = (pos_val >= 0.0) & (pos_val < orig_max_pe)
    scale = tl.full((), 1.0, dtype=tl.float32)
    if not is_unit_scale:
        scale = (1.0 + beta * tl.math.log(1.0 + tl.math.floor(pos_val / orig_max_pe))).to(out_dtype).to(tl.float32)

    dq_out_tok_ptr = dq_out_ptr + token_heads * D_Q
    dq_tok_ptr = dq_ptr + token_heads * D_Q
    dv_tok_ptr = dv_out_ptr + token_heads * D_V
    dkv_b_tok_ptr = dkv_b_ptr + token_heads * D_KV

    heads = role * HEAD_TILE + tl.arange(0, HEAD_TILE)
    h_mask = heads < NUM_HEADS
    q_rows = heads * D_Q
    kv_rows = heads * D_KV
    v_rows = heads * D_V

    nope_off = tl.arange(0, BLOCK_NOPE)
    nope_mask = h_mask[:, None] & (nope_off < D_NOPE)[None, :]
    if is_unit_scale:
        dy_nope_raw = _load_opt_mask(dq_out_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True)
        _store_opt_mask(dq_tok_ptr + q_rows[:, None] + nope_off[None, :], dy_nope_raw, nope_mask, EVEN_DIMS, False)
    else:
        dy_nope = _load_opt_mask(dq_out_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True).to(
            tl.float32
        )
        _store_opt_mask(
            dq_tok_ptr + q_rows[:, None] + nope_off[None, :],
            (dy_nope * scale).to(out_dtype),
            nope_mask,
            EVEN_DIMS,
            False,
        )

    j_mask_2d = h_mask[:, None] & j_mask[None, :]
    if is_unit_scale:
        dy1_f = _load_opt_mask(
            dq_out_tok_ptr + q_rows[:, None] + D_NOPE + j[None, :], j_mask_2d, EVEN_DIMS, True
        ).to(tl.float32)
        dy2_f = _load_opt_mask(
            dq_out_tok_ptr + q_rows[:, None] + D_NOPE + HALF_ROPE + j[None, :], j_mask_2d, EVEN_DIMS, True
        ).to(tl.float32)
    else:
        dy1 = (
            _load_opt_mask(dq_out_tok_ptr + q_rows[:, None] + D_NOPE + j[None, :], j_mask_2d, EVEN_DIMS, True).to(
                tl.float32
            )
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
            dq_tok_ptr + q_rows[:, None] + D_NOPE + rot_cols[None, :], dq_pair, rot_mask_2d, EVEN_DIMS, False
        )
    else:
        dq1 = (dy1_f * c1[None, :] + dy2_f * s2[None, :]).to(out_dtype)
        dq2 = (-dy1_f * s1[None, :] + dy2_f * c2[None, :]).to(out_dtype)
        _store_opt_mask(dq_tok_ptr + q_rows[:, None] + D_NOPE + j[None, :], dq1, j_mask_2d, EVEN_DIMS, False)
        _store_opt_mask(
            dq_tok_ptr + q_rows[:, None] + D_NOPE + HALF_ROPE + j[None, :], dq2, j_mask_2d, EVEN_DIMS, False
        )

    dk_nope = _load_opt_mask(dk_tok_ptr + q_rows[:, None] + nope_off[None, :], nope_mask, EVEN_DIMS, True)
    _store_opt_mask(dkv_b_tok_ptr + kv_rows[:, None] + nope_off[None, :], dk_nope, nope_mask, EVEN_DIMS, False)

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
        _mla_q_rope_scale_fwd_kernel[(n_tokens, triton.cdiv(num_heads, _Q_HEAD_TILE))](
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
            INTERLEAVE=interleave,
            HEAD_TILE=_Q_HEAD_TILE,
            BLOCK_NOPE=max(16, triton.next_power_of_2(d_nope)),
            BLOCK_ROPE_HALF=max(16, triton.next_power_of_2(d_rope // 2)),
            num_warps=4,
        )
        ctx.save_for_backward(cos_t, sin_t, pos_t)
        ctx.strides = (cos_b_s, cos_s_s, sin_b_s, sin_s_s, pos_b_s, pos_s_s)
        ctx.dims = (d_nope, d_rope, float(beta), float(orig_max_pe), interleave)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        cos_t, sin_t, pos_t = ctx.saved_tensors
        cos_b_s, cos_s_s, sin_b_s, sin_s_s, pos_b_s, pos_s_s = ctx.strides
        d_nope, d_rope, beta, orig_max_pe, interleave = ctx.dims
        batch_size, seq_len, num_heads, _ = grad_out.shape
        n_tokens = batch_size * seq_len
        dy = grad_out.contiguous()
        dq = torch.empty_like(dy)
        _mla_q_rope_scale_bwd_kernel[(n_tokens, triton.cdiv(num_heads, _Q_HEAD_TILE))](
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
            beta,
            orig_max_pe,
            INTERLEAVE=interleave,
            HEAD_TILE=_Q_HEAD_TILE,
            BLOCK_NOPE=max(16, triton.next_power_of_2(d_nope)),
            BLOCK_ROPE_HALF=max(16, triton.next_power_of_2(d_rope // 2)),
            num_warps=4,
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
        _mla_kv_rope_expand_fwd_kernel[(n_tokens, triton.cdiv(num_heads, _KV_HEAD_TILE))](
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
            INTERLEAVE=interleave,
            HEAD_TILE=_KV_HEAD_TILE,
            BLOCK_NOPE=max(16, triton.next_power_of_2(d_nope)),
            BLOCK_ROPE_HALF=max(16, triton.next_power_of_2(d_rope // 2)),
            BLOCK_V=max(16, triton.next_power_of_2(d_v)),
            num_warps=4,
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
        _mla_kv_rope_expand_bwd_kernel[(n_tokens,)](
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
            INTERLEAVE=interleave,
            HEAD_TILE=_KV_HEAD_TILE,
            BLOCK_NOPE=max(16, triton.next_power_of_2(d_nope)),
            BLOCK_ROPE_HALF=max(16, triton.next_power_of_2(d_rope // 2)),
            BLOCK_V=max(16, triton.next_power_of_2(d_v)),
            num_warps=4,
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
        d_nope == block_nope
        and d_rope == 2 * block_rope_half
        and d_v == block_v
        and num_heads % _KV_HEAD_TILE == 0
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
):
    batch_size, seq_len, num_heads, _ = q.shape
    q_c = q if q.is_contiguous() else q.contiguous()
    kv_b_c = kv_b if kv_b.is_contiguous() else kv_b.contiguous()
    use_in_place_q = in_place_q and (q_c is q) and not (q.requires_grad and q.is_leaf)
    use_zero_copy_v = zero_copy_v and (kv_b_c is kv_b)
    k_rot_t, kr_b_s, kr_s_s = _prepare_bs_strides(k_rot)
    cos_t, cos_b_s, cos_s_s = _prepare_bs_strides(cos, has_feature_dim=True)
    sin_t, sin_b_s, sin_s_s = _prepare_bs_strides(sin, has_feature_dim=True)
    pos_t, pos_b_s, pos_s_s = _prepare_bs_strides(position_ids)
    q_out = q_c if use_in_place_q else torch.empty_like(q_c)
    k_out = torch.empty_like(q_c)
    v_out = kv_b_c[..., d_nope:] if use_zero_copy_v else kv_b_c.new_empty(batch_size, seq_len, num_heads, d_v)
    block_nope, block_rope_half, block_v, even_dims, n_head_tiles, _, _ = _mla_qkv_launch_shape(
        num_heads, d_nope, d_rope, d_v
    )
    dev_idx = (q_c.device.index or 0) if q_c.device.type == "cuda" else -1
    align_or = (
        q_c.data_ptr()
        | kv_b_c.data_ptr()
        | k_rot_t.data_ptr()
        | cos_t.data_ptr()
        | sin_t.data_ptr()
        | pos_t.data_ptr()
        | q_out.data_ptr()
        | k_out.data_ptr()
        | v_out.data_ptr()
    ) & 15
    gx = batch_size * seq_len * n_head_tiles
    cache_key = (
        _mla_qkv_rope_scale_expand_fwd_kernel,
        dev_idx,
        q_c.dtype,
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
    )
    runtime_args = (
        q_c,
        kv_b_c,
        k_rot_t,
        cos_t,
        sin_t,
        pos_t,
        q_out,
        k_out,
        v_out,
        seq_len,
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
                "EVEN_DIMS": even_dims,
                "HEAD_TILE": _KV_HEAD_TILE,
                "N_HEAD_TILES": n_head_tiles,
                "BLOCK_NOPE": block_nope,
                "BLOCK_ROPE_HALF": block_rope_half,
                "BLOCK_V": block_v,
                "num_warps": 4,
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
        )
        if use_in_place_q:
            ctx.mark_dirty(q_c)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(cos_t, sin_t, pos_t)
        ctx.strides = strides
        ctx.dims = (d_nope, d_rope, d_v, float(beta), float(orig_max_pe), interleave)
        ctx.k_rot_shape = k_rot.shape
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
            batch_size, seq_len, num_heads, _ = grad_q.shape
            dy = grad_q if grad_q.is_contiguous() else grad_q.contiguous()
            dk = (
                (grad_k if grad_k.is_contiguous() else grad_k.contiguous())
                if grad_k is not None
                else dy.new_zeros(batch_size, seq_len, num_heads, d_nope + d_rope)
            )
            dv = (
                (grad_v if grad_v.is_contiguous() else grad_v.contiguous())
                if grad_v is not None
                else dy.new_zeros(batch_size, seq_len, num_heads, d_v)
            )
            dq = torch.empty_like(dy)
            dkv_b = dy.new_empty(batch_size, seq_len, num_heads, d_nope + d_v)
            dk_rot = dy.new_empty(ctx.k_rot_shape)
            block_nope, block_rope_half, block_v, even_dims, n_head_tiles, reduce_tile, even_reduce = (
                _mla_qkv_launch_shape(num_heads, d_nope, d_rope, d_v)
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
            gx = batch_size * seq_len * (n_head_tiles + 1)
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
                cos_b_s,
                cos_s_s,
                sin_b_s,
                sin_s_s,
                pos_b_s,
                pos_s_s,
                beta,
                orig_max_pe,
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
                        "EVEN_DIMS": even_dims,
                        "EVEN_REDUCE": even_reduce,
                        "HEAD_TILE": _KV_HEAD_TILE,
                        "N_HEAD_TILES": n_head_tiles,
                        "REDUCE_TILE": reduce_tile,
                        "BLOCK_NOPE": block_nope,
                        "BLOCK_ROPE_HALF": block_rope_half,
                        "BLOCK_V": block_v,
                        "num_warps": 4,
                    },
                )
            return (
                dq,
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
            )

        block_nope = max(16, triton.next_power_of_2(d_nope))
        block_rope_half = max(16, triton.next_power_of_2(d_rope // 2))

        dq = None
        if need_q:
            batch_size, seq_len, num_heads, _ = grad_q.shape
            n_tokens = batch_size * seq_len
            dy = grad_q.contiguous()
            dq = torch.empty_like(dy)
            _mla_q_rope_scale_bwd_kernel[(n_tokens, triton.cdiv(num_heads, _Q_HEAD_TILE))](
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
                beta,
                orig_max_pe,
                INTERLEAVE=interleave,
                HEAD_TILE=_Q_HEAD_TILE,
                BLOCK_NOPE=block_nope,
                BLOCK_ROPE_HALF=block_rope_half,
                num_warps=4,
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
            _mla_kv_rope_expand_bwd_kernel[(n_tokens,)](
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
                INTERLEAVE=interleave,
                HEAD_TILE=_KV_HEAD_TILE,
                BLOCK_NOPE=block_nope,
                BLOCK_ROPE_HALF=block_rope_half,
                BLOCK_V=max(16, triton.next_power_of_2(d_v)),
                num_warps=4,
            )
            dk_rot = dk_rot_flat.view(ctx.k_rot_shape)
        return (
            dq,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch BSHD MLA Q-RoPE+llama-4 scale and KV-RoPE+expand, loading ``cos``/``sin`` once per token.
    ``in_place_q`` overwrites a non-leaf contiguous ``q`` and skips ``q_nope`` where ``scale == 1.0``; ``zero_copy_v``
    returns the strided BSHD view ``kv_b[..., d_nope:]`` without copying ``V``."""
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
    )


def warm_mla_rotary_kernels(
    device: torch.device,
    dtype: torch.dtype,
    num_heads: int,
    d_nope: int,
    d_rope: int,
    d_v: int,
    interleave: bool,
) -> None:
    """Compile forward and backward MLA rotary kernels for one token so no training step triggers JIT. Rank-local."""
    with torch.cuda.device(device), torch.enable_grad():
        kv_b = torch.zeros(1, 1, num_heads, d_nope + d_v, device=device, dtype=dtype, requires_grad=True)
        k_rot = torch.zeros(1, 1, d_rope, device=device, dtype=dtype, requires_grad=True)
        cos = torch.ones(1, 1, d_rope, device=device, dtype=dtype)
        sin = torch.zeros(1, 1, d_rope, device=device, dtype=dtype)
        pos = torch.zeros(1, 1, device=device, dtype=torch.long)
        for in_place_q, zero_copy_v in ((False, False), (True, False), (True, True)):
            q_base = torch.zeros(1, 1, num_heads, d_nope + d_rope, device=device, dtype=dtype, requires_grad=True)
            q_in = q_base + 0 if in_place_q else q_base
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
                in_place_q=in_place_q,
                zero_copy_v=zero_copy_v,
            )
            loss = q_out.sum() + k_out.sum() + v_out.sum()
            torch.autograd.grad(loss, (q_base, kv_b, k_rot))
