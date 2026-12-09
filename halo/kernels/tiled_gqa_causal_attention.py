"""Query-tiled GQA causal attention using fp32-output cuBLAS batched matmuls and fused Triton causal softmax kernels.
Serves wide-head global layers (e.g. Gemma 4 ``head_dim=512``) at O(B*H*S) saved memory and native Tensor Core speed
without repeating KV heads across query groups."""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.hardware import is_cuda_stream_capturing, read_cuda_memory_watermarks
from halo.kernels.fp32_matmul import bmm_fp32, gemm_dtype, to_autocast_dtype, wide_dtype
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

# 128M fp32 scores (512 MiB transient, freed per tile) halves tile count and K/V re-reads at 16k-32k while keeping
# every batched GEMM compute-bound across Hopper and Blackwell; 256M tier on >=200 GiB GPUs halves 32k tiles again.
_DEFAULT_TILE_SCORE_ELEMENTS = 1 << 27
TILE_SCORE_ELEMENTS = _DEFAULT_TILE_SCORE_ELEMENTS
_LARGE_VRAM_TILE_SCORE_ELEMENTS = 1 << 28
_LARGE_VRAM_THRESHOLD_BYTES = 200 * 1024**3
_LARGE_VRAM_MIN_FREE_BYTES = 16 * 1024**3
_SAVE_PROBS_MIN_ELEMS = 8_000_000
_SAVE_PROBS_MAX_BYTES = 4608 * 1024 * 1024
_SAVE_PROBS_MIN_HEADROOM_BYTES = 16 * 1024**3
_MIN_TILE_Q = 128
_MAX_TILE_Q = 1024
_FWD_BLOCK_K = 4096
_FWD_SINGLE_PASS_MAX_K = 16384
_BWD_MIN_BLOCK_K = 256
_BWD_BLOCK_K = 2048
_DELTA_BLOCK_D = 512
_NUM_WARPS = 8


@functools.cache
def _device_total_memory(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).total_memory


def _has_cuda_headroom(device: torch.device, needed_bytes: int) -> bool:
    if (
        device.type != "cuda"
        or is_cuda_stream_capturing()
        or torch.compiler.is_compiling()
        or torch.cuda.get_sync_debug_mode() != 0
    ):
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        total_mem = _device_total_memory(dev_idx)
        allocated, _, _, _ = read_cuda_memory_watermarks(dev_idx, need_reserved=False, need_peak_alloc=False)
    except RuntimeError:
        return False
    return (total_mem - allocated) >= needed_bytes


def _resolve_tile_budget(device: torch.device, seq: int) -> int:
    if TILE_SCORE_ELEMENTS == _DEFAULT_TILE_SCORE_ELEMENTS and seq > 8192 and device.type == "cuda":
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        if _device_total_memory(dev_idx) >= _LARGE_VRAM_THRESHOLD_BYTES and _has_cuda_headroom(
            device, _LARGE_VRAM_MIN_FREE_BYTES
        ):
            return _LARGE_VRAM_TILE_SCORE_ELEMENTS
    return TILE_SCORE_ELEMENTS


def _saved_tensors_hooks_active() -> bool:
    getter = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    return getter(False) is not None if getter is not None else True


def _should_save_probs(
    device: torch.device, dtype: torch.dtype, total_tile_elems: int, *, records_grad: bool, has_docs: bool
) -> bool:
    if (
        not records_grad
        or has_docs
        or device.type != "cuda"
        or dtype != torch.bfloat16
        or _saved_tensors_hooks_active()
    ):
        return False
    if total_tile_elems <= 0 or total_tile_elems < _SAVE_PROBS_MIN_ELEMS:
        return False
    probs_bytes = total_tile_elems * dtype.itemsize
    if probs_bytes > _SAVE_PROBS_MAX_BYTES:
        return False
    return _has_cuda_headroom(device, probs_bytes + _SAVE_PROBS_MIN_HEADROOM_BYTES)


class _QueryTile(NamedTuple):
    b_start: int
    b_end: int
    q_start: int
    q_end: int


@functools.lru_cache(maxsize=64)
def _plan_query_tiles_cached(
    batch: int, heads: int, seq: int, budget: int, min_tile_q: int, max_tile_q: int
) -> tuple[_QueryTile, ...]:
    q_spans: list[tuple[int, int]] = []
    q_start = 0
    while q_start < seq:
        remaining = seq - q_start
        step = min(max_tile_q, remaining)
        while step > min_tile_q and heads * step * (q_start + step) > budget:
            step //= 2
        if remaining > min_tile_q and step < min_tile_q:
            step = min_tile_q
        q_end = min(q_start + step, seq)
        q_spans.append((q_start, q_end))
        q_start = q_end

    tiles: list[_QueryTile] = []
    for q_start, q_end in q_spans:
        q_tile = q_end - q_start
        b_chunk = max(1, min(batch, budget // max(1, heads * q_tile * q_end)))
        for b_start in range(0, batch, b_chunk):
            tiles.append(_QueryTile(b_start, min(b_start + b_chunk, batch), q_start, q_end))
    return tuple(tiles)


def _plan_query_tiles(batch: int, heads: int, seq: int, *, budget: int | None = None) -> tuple[_QueryTile, ...]:
    """Adaptive lower-triangular query tiles that stay within ``budget`` without host syncs."""
    # Finer Q tiles on 1k..8k shrink upper-triangle causal waste (25% fewer FLOPs at 2048x5, 37.5% at 1024x8)
    # while keeping every batched GEMM Tensor-Core saturated and the score/prob planes L2-friendly.
    if batch >= 2 and seq <= 2048:
        max_tile_q = min(_MAX_TILE_Q, 256)
    elif seq <= 8192:
        max_tile_q = min(_MAX_TILE_Q, 512)
    else:
        max_tile_q = _MAX_TILE_Q
    tile_budget = TILE_SCORE_ELEMENTS if budget is None else budget
    return _plan_query_tiles_cached(batch, heads, seq, tile_budget, _MIN_TILE_Q, max_tile_q)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "kv_heads",
        "group",
        "q_tile",
        "k_len",
        "q_start",
        "b_start",
        "seq_len",
        "scale",
    ]
)
def _causal_softmax_fwd_single_pass_kernel(
    scores_ptr,
    probs_ptr,
    lse_ptr,
    doc_ids_ptr,
    n_rows,
    kv_heads,
    group,
    q_tile,
    k_len,
    q_start,
    b_start,
    seq_len,
    scale,
    HAS_DOC_IDS: tl.constexpr,
    SCALE_IS_ONE: tl.constexpr,
    ALIGNED_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Register-resident single-pass causal softmax writing ``probs`` and ``lse`` without re-reading ``scores``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    g_local = row % group
    rq = row // group
    q_local = rq % q_tile
    bkv = rq // q_tile
    kv_h = bkv % kv_heads
    b_local = bkv // kv_heads
    heads = kv_heads * group
    h_local = kv_h * group + g_local
    q_pos = q_start + q_local
    row_offset = row * k_len
    if ALIGNED_K:
        row_offset = tl.multiple_of(row_offset, 8)

    ks = tl.arange(0, BLOCK_K)
    in_bounds = ks < k_len
    valid = ks <= q_pos
    if HAS_DOC_IDS:
        doc_row_offset = (b_start + b_local) * seq_len
        q_doc = tl.load(doc_ids_ptr + doc_row_offset + q_pos)
        k_doc = tl.load(doc_ids_ptr + doc_row_offset + ks, mask=in_bounds, other=-1)
        valid = valid & (k_doc == q_doc)

    s = tl.load(scores_ptr + row_offset + ks, mask=valid, other=-float("inf"), eviction_policy="evict_first")
    if not SCALE_IS_ONE:
        s = s * scale
        s = tl.where(valid, s, -float("inf"))
    m_i = tl.max(s, axis=0)
    e = tl.where(valid, tl.exp(s - m_i), 0.0)
    d_i = tl.sum(e, axis=0)
    lse = m_i + tl.log(d_i)
    lse_idx = ((b_start + b_local) * heads + h_local) * seq_len + q_pos
    tl.store(lse_ptr + lse_idx, lse)
    inv_d = 1.0 / d_i
    tl.store(probs_ptr + row_offset + ks, e * inv_d, mask=in_bounds, eviction_policy="evict_last")


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "kv_heads",
        "group",
        "q_tile",
        "k_len",
        "q_start",
        "b_start",
        "seq_len",
        "scale",
    ]
)
def _causal_softmax_fwd_kernel(
    scores_ptr,
    probs_ptr,
    lse_ptr,
    doc_ids_ptr,
    n_rows,
    kv_heads,
    group,
    q_tile,
    k_len,
    q_start,
    b_start,
    seq_len,
    scale,
    HAS_DOC_IDS: tl.constexpr,
    SCALE_IS_ONE: tl.constexpr,
    ALIGNED_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    g_local = row % group
    rq = row // group
    q_local = rq % q_tile
    bkv = rq // q_tile
    kv_h = bkv % kv_heads
    b_local = bkv // kv_heads
    heads = kv_heads * group
    h_local = kv_h * group + g_local
    q_pos = q_start + q_local
    row_offset = row * k_len
    if ALIGNED_K:
        row_offset = tl.multiple_of(row_offset, 8)

    if HAS_DOC_IDS:
        doc_row_offset = (b_start + b_local) * seq_len
        q_doc = tl.load(doc_ids_ptr + doc_row_offset + q_pos)
    else:
        doc_row_offset = 0
        q_doc = 0

    m_i = -float("inf")
    d_i = 0.0
    for k_start in range(0, k_len, BLOCK_K):
        if k_start <= q_pos:
            ks = k_start + tl.arange(0, BLOCK_K)
            if not HAS_DOC_IDS and (k_start + BLOCK_K) <= (q_pos + 1):
                # Keep scores hot in L2 for Pass 2 (16-20 MiB active working set fits inside Hopper/Blackwell L2).
                s = tl.load(scores_ptr + row_offset + ks, eviction_policy="evict_last")
                if not SCALE_IS_ONE:
                    s = s * scale
                block_max = tl.max(s, axis=0)
                new_max = tl.maximum(m_i, block_max)
                d_i = tl.where(d_i == 0.0, 0.0, d_i * tl.exp(m_i - new_max)) + tl.sum(tl.exp(s - new_max), axis=0)
                m_i = new_max
            else:
                valid = ks <= q_pos
                if HAS_DOC_IDS:
                    k_doc = tl.load(doc_ids_ptr + doc_row_offset + ks, mask=ks < k_len, other=-1)
                    valid = valid & (k_doc == q_doc)
                s = tl.load(
                    scores_ptr + row_offset + ks, mask=valid, other=-float("inf"), eviction_policy="evict_last"
                )
                if not SCALE_IS_ONE:
                    s = s * scale
                    s = tl.where(valid, s, -float("inf"))
                block_max = tl.max(s, axis=0)
                new_max = tl.maximum(m_i, block_max)
                # An all-masked K block (earlier packed document) leaves new_max == -inf; avoid (-inf) - (-inf) = NaN.
                safe_max = tl.where(new_max > -float("inf"), new_max, 0.0)
                d_i = tl.where(d_i == 0.0, 0.0, d_i * tl.exp(m_i - safe_max)) + tl.sum(
                    tl.where(valid, tl.exp(s - safe_max), 0.0), axis=0
                )
                m_i = new_max

    lse = m_i + tl.log(d_i)
    lse_idx = ((b_start + b_local) * heads + h_local) * seq_len + q_pos
    tl.store(lse_ptr + lse_idx, lse)

    for k_start in range(0, k_len, BLOCK_K):
        ks = k_start + tl.arange(0, BLOCK_K)
        if not HAS_DOC_IDS and (k_start + BLOCK_K) <= (q_pos + 1):
            s = tl.load(scores_ptr + row_offset + ks, eviction_policy="evict_first")
            if not SCALE_IS_ONE:
                s = s * scale
            tl.store(probs_ptr + row_offset + ks, tl.exp(s - lse), eviction_policy="evict_first")
        else:
            in_bounds = ks < k_len
            if k_start <= q_pos:
                valid = ks <= q_pos
                if HAS_DOC_IDS:
                    k_doc = tl.load(doc_ids_ptr + doc_row_offset + ks, mask=in_bounds, other=-1)
                    valid = valid & (k_doc == q_doc)
                s = tl.load(scores_ptr + row_offset + ks, mask=valid, other=0.0, eviction_policy="evict_first")
                if not SCALE_IS_ONE:
                    s = s * scale
                p = tl.where(valid, tl.exp(s - lse), 0.0)
                tl.store(probs_ptr + row_offset + ks, p, mask=in_bounds, eviction_policy="evict_first")
            else:
                tl.store(probs_ptr + row_offset + ks, 0.0, mask=in_bounds, eviction_policy="evict_first")


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "kv_heads",
        "group",
        "q_tile",
        "k_len",
        "q_start",
        "b_start",
        "seq_len",
        "scale",
    ]
)
def _causal_softmax_bwd_kernel(
    scores_ptr,
    upstream_ptr,
    lse_ptr,
    delta_ptr,
    doc_ids_ptr,
    probs_ptr,
    d_scores_ptr,
    n_rows,
    kv_heads,
    group,
    q_tile,
    k_len,
    q_start,
    b_start,
    seq_len,
    scale,
    HAS_DOC_IDS: tl.constexpr,
    HAS_PROBS: tl.constexpr,
    HAS_D_SCORES: tl.constexpr,
    SCALE_IS_ONE: tl.constexpr,
    ALIGNED_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    k_start = tl.program_id(1) * BLOCK_K
    ks = k_start + tl.arange(0, BLOCK_K)
    row_offset = row * k_len
    if ALIGNED_K:
        row_offset = tl.multiple_of(row_offset, 8)
    offsets = row_offset + ks

    g_local = row % group
    rq = row // group
    q_local = rq % q_tile
    q_pos = q_start + q_local
    if k_start > q_pos:
        in_bounds = ks < k_len
        if HAS_PROBS:
            tl.store(probs_ptr + offsets, 0.0, mask=in_bounds, eviction_policy="evict_first")
        if HAS_D_SCORES:
            tl.store(d_scores_ptr + offsets, 0.0, mask=in_bounds, eviction_policy="evict_first")
        return

    bkv = rq // q_tile
    kv_h = bkv % kv_heads
    b_local = bkv // kv_heads
    heads = kv_heads * group
    h_local = kv_h * group + g_local
    lse_idx = ((b_start + b_local) * heads + h_local) * seq_len + q_pos
    lse = tl.load(lse_ptr + lse_idx)

    if not HAS_DOC_IDS and (k_start + BLOCK_K) <= (q_pos + 1):
        scores = tl.load(scores_ptr + offsets, eviction_policy="evict_first")
        scaled = scores if SCALE_IS_ONE else scores * scale
        probs = tl.exp(scaled - lse)
        if HAS_PROBS:
            tl.store(probs_ptr + offsets, probs, eviction_policy="evict_first")
        if HAS_D_SCORES:
            upstream = tl.load(upstream_ptr + offsets, eviction_policy="evict_first").to(tl.float32)
            delta = tl.load(delta_ptr + lse_idx)
            ds = probs * (upstream - delta)
            if not SCALE_IS_ONE:
                ds = ds * scale
            tl.store(d_scores_ptr + offsets, ds, eviction_policy="evict_last")
        return

    in_bounds = ks < k_len
    valid = ks <= q_pos
    if HAS_DOC_IDS:
        doc_row_offset = (b_start + b_local) * seq_len
        q_doc = tl.load(doc_ids_ptr + doc_row_offset + q_pos)
        k_doc = tl.load(doc_ids_ptr + doc_row_offset + ks, mask=in_bounds, other=-1)
        valid = valid & (k_doc == q_doc)

    scores = tl.load(scores_ptr + offsets, mask=valid, other=0.0, eviction_policy="evict_first")
    scaled = scores if SCALE_IS_ONE else scores * scale
    probs = tl.where(valid, tl.exp(scaled - lse), 0.0)

    if HAS_PROBS:
        tl.store(probs_ptr + offsets, probs, mask=in_bounds, eviction_policy="evict_first")
    if HAS_D_SCORES:
        upstream = tl.load(upstream_ptr + offsets, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        delta = tl.load(delta_ptr + lse_idx)
        ds = probs * (upstream - delta)
        if not SCALE_IS_ONE:
            ds = ds * scale
        tl.store(d_scores_ptr + offsets, ds, mask=in_bounds, eviction_policy="evict_last")


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "kv_heads",
        "group",
        "q_tile",
        "k_len",
        "q_start",
        "b_start",
        "seq_len",
        "scale",
    ]
)
def _saved_probs_d_scores_kernel(
    probs_ptr,
    upstream_ptr,
    delta_ptr,
    d_scores_ptr,
    n_rows,
    kv_heads,
    group,
    q_tile,
    k_len,
    q_start,
    b_start,
    seq_len,
    scale,
    SCALE_IS_ONE: tl.constexpr,
    ALIGNED_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Compute ``d_scores = probs * (upstream - delta) * scale`` directly from saved lower-triangular ``probs`` and
    fp32 ``upstream`` / ``delta``, eliminating backward ``Q @ K^T`` recompute and ``tl.exp``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    k_start = tl.program_id(1) * BLOCK_K
    ks = k_start + tl.arange(0, BLOCK_K)
    row_offset = row * k_len
    if ALIGNED_K:
        row_offset = tl.multiple_of(row_offset, 8)
    offsets = row_offset + ks

    g_local = row % group
    rq = row // group
    q_local = rq % q_tile
    q_pos = q_start + q_local
    if k_start > q_pos:
        tl.store(d_scores_ptr + offsets, 0.0, mask=ks < k_len, eviction_policy="evict_first")
        return

    bkv = rq // q_tile
    kv_h = bkv % kv_heads
    b_local = bkv // kv_heads
    heads = kv_heads * group
    h_local = kv_h * group + g_local
    lse_idx = ((b_start + b_local) * heads + h_local) * seq_len + q_pos
    delta = tl.load(delta_ptr + lse_idx)

    if (k_start + BLOCK_K) <= (q_pos + 1):
        probs = tl.load(probs_ptr + offsets, eviction_policy="evict_first").to(tl.float32)
        upstream = tl.load(upstream_ptr + offsets, eviction_policy="evict_first").to(tl.float32)
        ds = probs * (upstream - delta)
        if not SCALE_IS_ONE:
            ds = ds * scale
        tl.store(d_scores_ptr + offsets, ds, eviction_policy="evict_last")
        return

    in_bounds = ks < k_len
    valid = ks <= q_pos
    probs = tl.load(probs_ptr + offsets, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
    upstream = tl.load(upstream_ptr + offsets, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
    ds = tl.where(valid, probs * (upstream - delta), 0.0)
    if not SCALE_IS_ONE:
        ds = ds * scale
    tl.store(d_scores_ptr + offsets, ds, mask=in_bounds, eviction_policy="evict_last")


@triton.jit(do_not_specialize=["n_rows", "seq_len", "heads", "head_dim"])
def _attention_delta_kernel(
    grad_ptr,
    out_ptr,
    delta_ptr,
    n_rows,
    seq_len,
    heads,
    head_dim,
    EVEN_D: tl.constexpr,
    ALIGNED_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    h = row % heads
    bs = row // heads
    s = bs % seq_len
    b = bs // seq_len
    base = row * head_dim
    if ALIGNED_D:
        base = tl.multiple_of(base, 8)
    if EVEN_D:
        ds = tl.arange(0, BLOCK_D)
        g = tl.load(grad_ptr + base + ds).to(tl.float32)
        o = tl.load(out_ptr + base + ds).to(tl.float32)
        tl.store(delta_ptr + (b * heads + h) * seq_len + s, tl.sum(g * o, axis=0))
        return
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for d_start in range(0, head_dim, BLOCK_D):
        ds = d_start + tl.arange(0, BLOCK_D)
        mask = ds < head_dim
        g = tl.load(grad_ptr + base + ds, mask=mask, other=0.0).to(tl.float32)
        o = tl.load(out_ptr + base + ds, mask=mask, other=0.0).to(tl.float32)
        acc += g * o
    tl.store(delta_ptr + (b * heads + h) * seq_len + s, tl.sum(acc, axis=0))


@triton.jit(do_not_specialize=["n_rows", "seq_len", "kv_heads", "group", "head_dim"])
def _attention_delta_transpose_kernel(
    grad_ptr,
    out_ptr,
    delta_ptr,
    grad_gh_ptr,
    n_rows,
    seq_len,
    kv_heads,
    group,
    head_dim,
    EVEN_D: tl.constexpr,
    ALIGNED_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused 1-pass ``delta = (grad * out).sum(-1)`` plus ``[B, S, H, D] -> [B, H_kv, S, group, D]`` grad transpose."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    heads = kv_heads * group
    h = row % heads
    bs = row // heads
    s = bs % seq_len
    b = bs // seq_len
    kv_h = h // group
    g_local = h % group
    base = row * head_dim
    gh_base = (((b * kv_heads + kv_h) * seq_len + s) * group + g_local) * head_dim
    if ALIGNED_D:
        base = tl.multiple_of(base, 8)
        gh_base = tl.multiple_of(gh_base, 8)
    if EVEN_D:
        ds = tl.arange(0, BLOCK_D)
        g_raw = tl.load(grad_ptr + base + ds, eviction_policy="evict_first")
        tl.store(grad_gh_ptr + gh_base + ds, g_raw, eviction_policy="evict_first")
        o = tl.load(out_ptr + base + ds, eviction_policy="evict_first").to(tl.float32)
        tl.store(delta_ptr + (b * heads + h) * seq_len + s, tl.sum(g_raw.to(tl.float32) * o, axis=0))
        return
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for d_start in range(0, head_dim, BLOCK_D):
        ds = d_start + tl.arange(0, BLOCK_D)
        mask = ds < head_dim
        g_raw = tl.load(grad_ptr + base + ds, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(grad_gh_ptr + gh_base + ds, g_raw, mask=mask, eviction_policy="evict_first")
        o = tl.load(out_ptr + base + ds, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc += g_raw.to(tl.float32) * o
    tl.store(delta_ptr + (b * heads + h) * seq_len + s, tl.sum(acc, axis=0))


@triton.jit(do_not_specialize=["n_rows", "seq_len", "kv_heads", "group", "head_dim"])
def _out_gh_to_bshd_kernel(
    out_gh_ptr,
    out_ptr,
    n_rows,
    seq_len,
    kv_heads,
    group,
    head_dim,
    EVEN_D: tl.constexpr,
    ALIGNED_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Coalesced 128-bit ``[B, H_kv, S, group, D] -> [B, S, H, D]`` row copy replacing ATen's generic 5D permute."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    heads = kv_heads * group
    h = row % heads
    bs = row // heads
    s = bs % seq_len
    b = bs // seq_len
    kv_h = h // group
    g_local = h % group
    base = row * head_dim
    gh_base = (((b * kv_heads + kv_h) * seq_len + s) * group + g_local) * head_dim
    if ALIGNED_D:
        base = tl.multiple_of(base, 8)
        gh_base = tl.multiple_of(gh_base, 8)
    if EVEN_D:
        ds = tl.arange(0, BLOCK_D)
        vals = tl.load(out_gh_ptr + gh_base + ds, eviction_policy="evict_first")
        tl.store(out_ptr + base + ds, vals, eviction_policy="evict_first")
        return
    for d_start in range(0, head_dim, BLOCK_D):
        ds = d_start + tl.arange(0, BLOCK_D)
        mask = ds < head_dim
        vals = tl.load(out_gh_ptr + gh_base + ds, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(out_ptr + base + ds, vals, mask=mask, eviction_policy="evict_first")


def _transpose_out_gh_to_bshd(out_gh: torch.Tensor) -> torch.Tensor:
    batch, kv_heads, seq, group, dim = out_gh.shape
    heads = kv_heads * group
    if out_gh.is_cuda:
        out = torch.empty((batch, seq, heads, dim), dtype=out_gh.dtype, device=out_gh.device)
        n_rows = batch * seq * heads
        if n_rows > 0:
            block_d = min(_DELTA_BLOCK_D, triton.next_power_of_2(dim))
            dev_idx = out_gh.device.index if out_gh.device.index is not None else -1
            even_d = dim == block_d
            aligned_d = dim % 8 == 0
            cache_key = ("g4_out_gh_to_bshd", dev_idx, out_gh.dtype, even_d, aligned_d, block_d)
            ptr_align = (out_gh.data_ptr() | out.data_ptr()) & 15
            runtime_args = (out_gh, out, n_rows, seq, kv_heads, group, dim)
            if not try_direct_launch(
                _out_gh_to_bshd_kernel, n_rows, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _out_gh_to_bshd_kernel,
                    (n_rows,),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {"EVEN_D": even_d, "ALIGNED_D": aligned_d, "BLOCK_D": block_d, "num_warps": 2},
                )
        return out
    return out_gh.permute(0, 2, 1, 3, 4).reshape(batch, seq, heads, dim).contiguous()


def compute_attention_delta(grad_c: torch.Tensor, out: torch.Tensor, wide: torch.dtype) -> torch.Tensor:
    """Fused 1-pass ``(grad * out).sum(-1).transpose(1, 2)`` in ``wide`` precision for attention backward."""
    batch, seq, heads, dim = out.shape
    if grad_c.is_cuda and wide == torch.float32:
        delta = torch.empty((batch, heads, seq), dtype=torch.float32, device=out.device)
        n_rows = batch * seq * heads
        if n_rows > 0:
            block_d = min(_DELTA_BLOCK_D, triton.next_power_of_2(dim))
            dev_idx = out.device.index if out.device.index is not None else -1
            even_d = dim == block_d
            aligned_d = dim % 8 == 0
            cache_key = ("g4_attn_delta", dev_idx, grad_c.dtype, out.dtype, even_d, aligned_d, block_d)
            ptr_align = (grad_c.data_ptr() | out.data_ptr() | delta.data_ptr()) & 15
            runtime_args = (grad_c, out, delta, n_rows, seq, heads, dim)
            if not try_direct_launch(
                _attention_delta_kernel, n_rows, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _attention_delta_kernel,
                    (n_rows,),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {"EVEN_D": even_d, "ALIGNED_D": aligned_d, "BLOCK_D": block_d, "num_warps": 4},
                )
        return delta
    return (grad_c.to(wide) * out.to(wide)).sum(-1).transpose(1, 2).contiguous()


def _compute_delta_and_grad_gh(
    grad_c: torch.Tensor, out: torch.Tensor, kv_heads: int, wide: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq, heads, dim = out.shape
    group = heads // kv_heads
    if grad_c.is_cuda and wide == torch.float32:
        delta = torch.empty((batch, heads, seq), dtype=torch.float32, device=out.device)
        grad_gh = torch.empty((batch, kv_heads, seq, group, dim), dtype=grad_c.dtype, device=out.device)
        n_rows = batch * seq * heads
        if n_rows > 0:
            block_d = min(_DELTA_BLOCK_D, triton.next_power_of_2(dim))
            dev_idx = out.device.index if out.device.index is not None else -1
            even_d = dim == block_d
            aligned_d = dim % 8 == 0
            cache_key = ("g4_attn_delta_t", dev_idx, grad_c.dtype, out.dtype, even_d, aligned_d, block_d)
            ptr_align = (grad_c.data_ptr() | out.data_ptr() | delta.data_ptr() | grad_gh.data_ptr()) & 15
            runtime_args = (grad_c, out, delta, grad_gh, n_rows, seq, kv_heads, group, dim)
            if not try_direct_launch(
                _attention_delta_transpose_kernel, n_rows, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _attention_delta_transpose_kernel,
                    (n_rows,),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {"EVEN_D": even_d, "ALIGNED_D": aligned_d, "BLOCK_D": block_d, "num_warps": 2},
                )
        return delta, grad_gh
    delta = (grad_c.to(wide) * out.to(wide)).sum(-1).transpose(1, 2).contiguous()
    grad_gh = grad_c.view(batch, seq, kv_heads, group, dim).permute(0, 2, 1, 3, 4).contiguous()
    return delta, grad_gh


def _causal_mask_torch(tile: _QueryTile, doc_ids: torch.Tensor | None, device: torch.device) -> torch.Tensor:
    q_pos = torch.arange(tile.q_start, tile.q_end, device=device)
    k_pos = torch.arange(tile.q_end, device=device)
    allowed = k_pos[None, :] <= q_pos[:, None]
    if doc_ids is None:
        return allowed[None, None, :, :]
    b_docs = doc_ids[tile.b_start : tile.b_end]
    same_doc = b_docs[:, tile.q_start : tile.q_end, None] == b_docs[:, None, : tile.q_end]
    return (same_doc & allowed[None, :, :])[:, None, :, :]


def _softmax_fwd_tile(
    scores: torch.Tensor,
    lse: torch.Tensor,
    doc_ids: torch.Tensor | None,
    tile: _QueryTile,
    kv_heads: int,
    group: int,
    seq: int,
    scale: float,
    out_dtype: torch.dtype,
    *,
    probs_out: torch.Tensor | None = None,
) -> torch.Tensor:
    b_size = tile.b_end - tile.b_start
    q_tile = tile.q_end - tile.q_start
    k_len = tile.q_end
    heads = kv_heads * group
    if scores.is_cuda and scores.dtype == torch.float32:
        scale = float(scale)
        probs = (
            probs_out if probs_out is not None else torch.empty(scores.shape, dtype=out_dtype, device=scores.device)
        )
        n_rows = b_size * heads * q_tile
        aligned_k = k_len % 8 == 0
        scale_is_one = scale == 1.0
        dev_idx = scores.device.index if scores.device.index is not None else -1
        has_doc_ids = doc_ids is not None
        doc_dtype = doc_ids.dtype if has_doc_ids else None
        ptr_align = (
            scores.data_ptr() | probs.data_ptr() | lse.data_ptr() | (doc_ids.data_ptr() if has_doc_ids else 0)
        ) & 15
        runtime_args = (
            scores,
            probs,
            lse,
            doc_ids,
            n_rows,
            kv_heads,
            group,
            q_tile,
            k_len,
            tile.q_start,
            tile.b_start,
            seq,
            scale,
        )
        if k_len <= _FWD_SINGLE_PASS_MAX_K:
            block_k = max(128, triton.next_power_of_2(k_len))
            num_warps = 4 if block_k <= 512 else (_NUM_WARPS if block_k <= 4096 else 16)
            cache_key = (
                "g4_sm_fwd_1p",
                dev_idx,
                probs.dtype,
                lse.dtype,
                doc_dtype,
                has_doc_ids,
                scale_is_one,
                aligned_k,
                block_k,
                num_warps,
            )
            if not try_direct_launch(
                _causal_softmax_fwd_single_pass_kernel, n_rows, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
            ):
                launch_triton_kernel(
                    _causal_softmax_fwd_single_pass_kernel,
                    (n_rows,),
                    cache_key,
                    dev_idx,
                    ptr_align,
                    runtime_args,
                    {
                        "HAS_DOC_IDS": has_doc_ids,
                        "SCALE_IS_ONE": scale_is_one,
                        "ALIGNED_K": aligned_k,
                        "BLOCK_K": block_k,
                        "num_warps": num_warps,
                    },
                )
            return probs
        cache_key = (
            "g4_sm_fwd",
            dev_idx,
            probs.dtype,
            lse.dtype,
            doc_dtype,
            has_doc_ids,
            scale_is_one,
            aligned_k,
            _FWD_BLOCK_K,
            _NUM_WARPS,
        )
        if not try_direct_launch(
            _causal_softmax_fwd_kernel, n_rows, 1, 1, cache_key, dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _causal_softmax_fwd_kernel,
                (n_rows,),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {
                    "HAS_DOC_IDS": has_doc_ids,
                    "SCALE_IS_ONE": scale_is_one,
                    "ALIGNED_K": aligned_k,
                    "BLOCK_K": _FWD_BLOCK_K,
                    "num_warps": _NUM_WARPS,
                },
            )
        return probs

    allowed = _causal_mask_torch(tile, doc_ids, scores.device)
    scores_bh = (
        scores.view(b_size, kv_heads, q_tile, group, k_len).transpose(2, 3).reshape(b_size, heads, q_tile, k_len)
    )
    masked = (scores_bh * scale).masked_fill(~allowed, float("-inf"))
    tile_lse = torch.logsumexp(masked, dim=-1)
    lse[tile.b_start : tile.b_end, :, tile.q_start : tile.q_end] = tile_lse
    probs_bh = torch.exp(masked - tile_lse.unsqueeze(-1)).masked_fill(~allowed, 0.0)
    probs_gh = (
        probs_bh.view(b_size, kv_heads, group, q_tile, k_len).transpose(2, 3).reshape(scores.shape).to(out_dtype)
    )
    if probs_out is not None:
        probs_out.copy_(probs_gh)
        return probs_out
    return probs_gh


def _softmax_bwd_tile(
    scores: torch.Tensor,
    upstream: torch.Tensor | None,
    lse: torch.Tensor,
    delta: torch.Tensor | None,
    doc_ids: torch.Tensor | None,
    tile: _QueryTile,
    kv_heads: int,
    group: int,
    seq: int,
    scale: float,
    writes_probs: bool,
    out_dtype: torch.dtype,
    *,
    probs_out: torch.Tensor | None = None,
    d_scores_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    b_size = tile.b_end - tile.b_start
    q_tile = tile.q_end - tile.q_start
    k_len = tile.q_end
    heads = kv_heads * group
    probs = (
        (probs_out if probs_out is not None else torch.empty(scores.shape, dtype=out_dtype, device=scores.device))
        if writes_probs
        else None
    )
    d_scores = (
        (
            d_scores_out
            if d_scores_out is not None
            else torch.empty(scores.shape, dtype=out_dtype, device=scores.device)
        )
        if upstream is not None
        else None
    )
    if scores.is_cuda and scores.dtype == torch.float32:
        scale = float(scale)
        n_rows = b_size * heads * q_tile
        block_k = min(_BWD_BLOCK_K, max(_BWD_MIN_BLOCK_K, triton.next_power_of_2(k_len)))
        num_warps = 4 if block_k <= 512 else _NUM_WARPS
        dev_idx = scores.device.index if scores.device.index is not None else -1
        gy = triton.cdiv(k_len, block_k)
        has_doc_ids = doc_ids is not None
        has_probs = probs is not None
        has_d_scores = d_scores is not None
        scale_is_one = scale == 1.0
        aligned_k = k_len % 8 == 0
        cache_key = (
            "g4_sm_bwd",
            dev_idx,
            upstream.dtype if upstream is not None else None,
            lse.dtype,
            delta.dtype if delta is not None else None,
            doc_ids.dtype if has_doc_ids else None,
            probs.dtype if has_probs else None,
            d_scores.dtype if has_d_scores else None,
            has_doc_ids,
            has_probs,
            has_d_scores,
            scale_is_one,
            aligned_k,
            block_k,
            num_warps,
        )
        ptr_align = (
            scores.data_ptr()
            | (upstream.data_ptr() if upstream is not None else 0)
            | lse.data_ptr()
            | (delta.data_ptr() if delta is not None else 0)
            | (doc_ids.data_ptr() if has_doc_ids else 0)
            | (probs.data_ptr() if has_probs else 0)
            | (d_scores.data_ptr() if has_d_scores else 0)
        ) & 15
        runtime_args = (
            scores,
            upstream,
            lse,
            delta,
            doc_ids,
            probs,
            d_scores,
            n_rows,
            kv_heads,
            group,
            q_tile,
            k_len,
            tile.q_start,
            tile.b_start,
            seq,
            scale,
        )
        if not try_direct_launch(
            _causal_softmax_bwd_kernel, n_rows, gy, 1, cache_key, dev_idx, ptr_align, runtime_args
        ):
            launch_triton_kernel(
                _causal_softmax_bwd_kernel,
                (n_rows, gy),
                cache_key,
                dev_idx,
                ptr_align,
                runtime_args,
                {
                    "HAS_DOC_IDS": has_doc_ids,
                    "HAS_PROBS": has_probs,
                    "HAS_D_SCORES": has_d_scores,
                    "SCALE_IS_ONE": scale_is_one,
                    "ALIGNED_K": aligned_k,
                    "BLOCK_K": block_k,
                    "num_warps": num_warps,
                },
            )
        return probs, d_scores

    allowed = _causal_mask_torch(tile, doc_ids, scores.device)
    tile_lse = lse[tile.b_start : tile.b_end, :, tile.q_start : tile.q_end].unsqueeze(-1)
    scores_bh = (
        scores.view(b_size, kv_heads, q_tile, group, k_len).transpose(2, 3).reshape(b_size, heads, q_tile, k_len)
    )
    probs_f = torch.exp(scores_bh * scale - tile_lse).masked_fill(~allowed, 0.0)
    if writes_probs:
        out_probs = (
            probs_f.view(b_size, kv_heads, group, q_tile, k_len).transpose(2, 3).reshape(scores.shape).to(out_dtype)
        )
        if probs is not None:
            probs.copy_(out_probs)
            out_probs = probs
    else:
        out_probs = None
    if upstream is None:
        return out_probs, None
    assert delta is not None
    tile_delta = delta[tile.b_start : tile.b_end, :, tile.q_start : tile.q_end].unsqueeze(-1)
    upstream_bh = (
        upstream.view(b_size, kv_heads, q_tile, group, k_len).transpose(2, 3).reshape(b_size, heads, q_tile, k_len)
    )
    d_scores_f = probs_f * (upstream_bh - tile_delta) * scale
    out_ds = (
        d_scores_f.view(b_size, kv_heads, group, q_tile, k_len).transpose(2, 3).reshape(scores.shape).to(out_dtype)
    )
    if d_scores is not None:
        d_scores.copy_(out_ds)
        out_ds = d_scores
    return out_probs, out_ds


def _saved_probs_to_d_scores(
    probs: torch.Tensor,
    upstream: torch.Tensor,
    delta: torch.Tensor,
    tile: _QueryTile,
    kv_heads: int,
    group: int,
    seq_len: int,
    scale: float,
    d_scores_out: torch.Tensor,
) -> torch.Tensor:
    scale = float(scale)
    b_size = tile.b_end - tile.b_start
    q_tile = tile.q_end - tile.q_start
    k_len = tile.q_end
    n_rows = b_size * kv_heads * q_tile * group
    scale_is_one = scale == 1.0
    aligned_k = (k_len & 7) == 0
    block_k = min(_BWD_BLOCK_K, max(_BWD_MIN_BLOCK_K, triton.next_power_of_2(k_len)))
    num_warps = 4 if block_k <= 512 else _NUM_WARPS
    gx, gy = n_rows, triton.cdiv(k_len, block_k)
    dev_idx = probs.device.index if probs.is_cuda else -1
    align_or = ((probs.data_ptr() | upstream.data_ptr() | delta.data_ptr() | d_scores_out.data_ptr()) & 15) | (
        (n_rows | kv_heads | group | q_tile | k_len | tile.q_start | tile.b_start | seq_len) >> 31
    )
    key = (
        _saved_probs_d_scores_kernel,
        dev_idx,
        probs.dtype,
        upstream.dtype,
        delta.dtype,
        d_scores_out.dtype,
        scale_is_one,
        aligned_k,
        block_k,
        num_warps,
    )
    args = (
        probs,
        upstream,
        delta,
        d_scores_out,
        n_rows,
        kv_heads,
        group,
        q_tile,
        k_len,
        tile.q_start,
        tile.b_start,
        seq_len,
        scale,
    )
    if not try_direct_launch(_saved_probs_d_scores_kernel, gx, gy, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _saved_probs_d_scores_kernel,
            (gx, gy),
            key,
            dev_idx,
            align_or,
            args,
            {
                "SCALE_IS_ONE": scale_is_one,
                "ALIGNED_K": aligned_k,
                "BLOCK_K": block_k,
                "num_warps": num_warps,
            },
        )
    return d_scores_out


def _kv_tile_flat(tensor: torch.Tensor, tile: _QueryTile) -> torch.Tensor:
    """Zero-copy ``[b_size * kv_heads, q_end, dim]`` view over contiguous ``tensor[b_start:b_end, :, :q_end]``."""
    b_size = tile.b_end - tile.b_start
    kv_heads, seq, dim = tensor.shape[1], tensor.shape[2], tensor.shape[3]
    return tensor.as_strided(
        (b_size * kv_heads, tile.q_end, dim),
        (seq * dim, dim, 1),
        storage_offset=tensor.storage_offset() + tile.b_start * kv_heads * seq * dim,
    )


def _q_tile_flat(tensor_gh: torch.Tensor, tile: _QueryTile) -> torch.Tensor:
    """Zero-copy ``[b_size * kv_heads, q_tile * group, dim]`` view over contiguous ``[B, H_kv, S, group, D]``."""
    b_size = tile.b_end - tile.b_start
    q_tile = tile.q_end - tile.q_start
    kv_heads, seq, group, dim = tensor_gh.shape[1], tensor_gh.shape[2], tensor_gh.shape[3], tensor_gh.shape[4]
    gd = group * dim
    return tensor_gh.as_strided(
        (b_size * kv_heads, q_tile * group, dim),
        (seq * gd, dim, 1),
        storage_offset=tensor_gh.storage_offset() + (tile.b_start * kv_heads * seq + tile.q_start) * gd,
    )


def _bmm_into_fp32(
    a: torch.Tensor, b: torch.Tensor, dst: torch.Tensor, *, use_tc_out_dtype: bool, wide: torch.dtype
) -> torch.Tensor:
    if use_tc_out_dtype:
        return torch.bmm(a, b, out_dtype=wide, out=dst)
    return torch.bmm(a.to(wide), b.to(wide), out=dst)


def _accumulate_kv_grad(
    dst: torch.Tensor,
    left_t: torch.Tensor,
    right: torch.Tensor,
    tile: _QueryTile,
    *,
    seq: int,
    use_tc_out_dtype: bool,
    wide: torch.dtype,
) -> None:
    """Accumulate ``left_t @ right`` in fp32 directly into ``dst[b_start:b_end, :, :q_end]`` (pure overwrite on the
    largest trailing tiles ``q_end == seq``, which run first in reverse tile order)."""
    target = _kv_tile_flat(dst, tile)
    if tile.q_end == seq:
        _bmm_into_fp32(left_t, right, target, use_tc_out_dtype=use_tc_out_dtype, wide=wide)
    elif use_tc_out_dtype:
        torch.baddbmm(target, left_t, right, out_dtype=wide, out=target)
    else:
        target.add_(torch.bmm(left_t.to(wide), right.to(wide)))


class _TiledGQACausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        doc_ids: torch.Tensor | None,
        scale: float,
        replay_slot: dict | None = None,
        is_recompute: bool = False,
        replay_headroom: bool = False,
    ) -> torch.Tensor:
        query_is_gh = query.ndim == 5
        if query_is_gh:
            batch, kv_heads, seq, group, dim = query.shape
            heads = kv_heads * group
            q_gh = query.contiguous()
        else:
            batch, heads, seq, dim = query.shape
            kv_heads = key.shape[1]
            group = heads // kv_heads
            q_gh = query.view(batch, kv_heads, group, seq, dim).transpose(2, 3).contiguous()
        records_grad = (not replay_headroom) and any(ctx.needs_input_grad[:3])
        wide = wide_dtype(query.dtype)
        use_tc_out_dtype = gemm_dtype(query) != torch.float32

        k_c = key.contiguous()
        v_c = value.contiguous()
        docs_c = None if doc_ids is None else doc_ids.contiguous()
        if is_recompute and replay_slot is not None:
            entry = replay_slot.pop("tiled_gqa", None)
            if entry is not None and records_grad:
                saved_out, saved_lse, saved_p, saved_tiles, saved_tile_sizes, saved_tile_slots = entry
                if (
                    saved_out.shape == (batch, seq, heads, dim)
                    and saved_out.dtype == q_gh.dtype
                    and saved_out.device == q_gh.device
                ):
                    if (
                        saved_p is not None
                        and saved_p.shape == (sum(saved_tile_slots),)
                        and saved_p.dtype == q_gh.dtype
                        and saved_p.device == q_gh.device
                        and docs_c is None
                    ):
                        ctx.save_for_backward(q_gh, k_c, v_c, saved_out, None, docs_c, saved_p)
                        ctx.tiles = saved_tiles
                        ctx.tile_sizes = saved_tile_sizes
                        ctx.tile_slots = saved_tile_slots
                        ctx.scale = scale
                        ctx.query_is_gh = query_is_gh
                        out_d = saved_out.detach()
                        return out_d.view_as(out_d)
                    if (
                        saved_lse is not None
                        and saved_lse.shape == (batch, heads, seq)
                        and saved_lse.dtype == wide
                        and saved_lse.device == q_gh.device
                        and not _should_save_probs(
                            q_gh.device,
                            q_gh.dtype,
                            sum(saved_tile_slots),
                            records_grad=True,
                            has_docs=(docs_c is not None),
                        )
                    ):
                        ctx.save_for_backward(q_gh, k_c, v_c, saved_out, saved_lse, docs_c, None)
                        ctx.tiles = saved_tiles
                        ctx.tile_sizes = saved_tile_sizes
                        ctx.tile_slots = saved_tile_slots
                        ctx.scale = scale
                        ctx.query_is_gh = query_is_gh
                        out_d = saved_out.detach()
                        return out_d.view_as(out_d)

        tiles = _plan_query_tiles(batch, heads, seq, budget=_resolve_tile_budget(q_gh.device, seq))

        out_gh = torch.empty((batch, kv_heads, seq, group, dim), dtype=q_gh.dtype, device=q_gh.device)
        lse = torch.empty((batch, heads, seq), dtype=wide, device=q_gh.device)

        tile_sizes = tuple((t.b_end - t.b_start) * heads * (t.q_end - t.q_start) * t.q_end for t in tiles)
        tile_slots = tuple((s + 7) & ~7 for s in tile_sizes)
        max_tile_elems = max(tile_sizes) if tile_sizes else 0
        total_tile_slots = sum(tile_slots)
        stash_replay = not records_grad and not is_recompute and replay_slot is not None and replay_headroom
        if records_grad:
            save_probs = _should_save_probs(
                q_gh.device, q_gh.dtype, total_tile_slots, records_grad=True, has_docs=(docs_c is not None)
            )
        elif stash_replay:
            # In Pass 1 of reentrant GC, save both (out, saved_probs) when headroom covers probs+out so Pass 2 skips
            # forward AND backward skips Q@K^T + tl.exp; otherwise fall back to compact (out, lse) replay.
            out_bytes = batch * seq * heads * dim * q_gh.element_size()
            probs_bytes = total_tile_slots * q_gh.element_size()
            save_probs = _should_save_probs(
                q_gh.device, q_gh.dtype, total_tile_slots, records_grad=True, has_docs=(docs_c is not None)
            ) and _has_cuda_headroom(q_gh.device, out_bytes + probs_bytes + _SAVE_PROBS_MIN_HEADROOM_BYTES)
        else:
            save_probs = False
        scores_buf = torch.empty((max_tile_elems,), dtype=wide, device=q_gh.device) if max_tile_elems else None
        if save_probs:
            saved_probs: torch.Tensor | None = torch.empty((total_tile_slots,), dtype=q_gh.dtype, device=q_gh.device)
            probs_buf = None
        else:
            saved_probs = None
            probs_buf = (
                torch.empty((max_tile_elems,), dtype=q_gh.dtype, device=q_gh.device) if max_tile_elems else None
            )

        probs_off = 0
        for tile, tile_elems, tile_slot in zip(tiles, tile_sizes, tile_slots, strict=True):
            b_size = tile.b_end - tile.b_start
            q_tile = tile.q_end - tile.q_start
            q_flat = _q_tile_flat(q_gh, tile)
            k_flat = _kv_tile_flat(k_c, tile)
            v_flat = _kv_tile_flat(v_c, tile)

            assert scores_buf is not None
            tile_shape = (b_size * kv_heads, q_tile * group, tile.q_end)
            scores = scores_buf[:tile_elems].view(tile_shape)
            if saved_probs is not None:
                probs_view = saved_probs[probs_off : probs_off + tile_elems].view(tile_shape)
                probs_off += tile_slot
            else:
                assert probs_buf is not None
                probs_view = probs_buf[:tile_elems].view(tile_shape)

            _bmm_into_fp32(q_flat, k_flat.transpose(1, 2), scores, use_tc_out_dtype=use_tc_out_dtype, wide=wide)
            probs = _softmax_fwd_tile(
                scores, lse, docs_c, tile, kv_heads, group, seq, scale, q_gh.dtype, probs_out=probs_view
            )
            out_flat = _q_tile_flat(out_gh, tile)
            if q_gh.is_cuda:
                torch.bmm(probs, v_flat, out=out_flat)
            else:
                out_flat.copy_(bmm_fp32(probs, v_flat).to(q_gh.dtype))

        del scores_buf, probs_buf
        out = _transpose_out_gh_to_bshd(out_gh)
        del out_gh

        if records_grad:
            ctx.save_for_backward(q_gh, k_c, v_c, out, None if saved_probs is not None else lse, docs_c, saved_probs)
            ctx.tiles = tiles
            ctx.tile_sizes = tile_sizes
            ctx.tile_slots = tile_slots
            ctx.scale = scale
            ctx.query_is_gh = query_is_gh
        elif stash_replay and replay_slot is not None:
            if saved_probs is not None:
                replay_slot["tiled_gqa"] = (
                    out.detach(),
                    None,
                    saved_probs.detach(),
                    tiles,
                    tile_sizes,
                    tile_slots,
                )
            elif not _should_save_probs(
                q_gh.device, q_gh.dtype, total_tile_slots, records_grad=True, has_docs=(docs_c is not None)
            ):
                replay_slot["tiled_gqa"] = (out.detach(), lse.detach(), None, tiles, tile_sizes, tile_slots)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        q_gh, k_c, v_c, out, lse, docs_c, saved_probs = ctx.saved_tensors
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        batch, kv_heads, seq, group, dim = q_gh.shape
        heads = kv_heads * group
        wide = wide_dtype(q_gh.dtype)
        use_tc_out_dtype = gemm_dtype(q_gh) != torch.float32

        grad_c = grad.to(q_gh.dtype).contiguous()
        needs_scores_grad = needs_q or needs_k
        if needs_scores_grad:
            delta, grad_gh = _compute_delta_and_grad_gh(grad_c, out, kv_heads, wide)
        else:
            delta = None
            grad_gh = grad_c.view(batch, seq, kv_heads, group, dim).permute(0, 2, 1, 3, 4).contiguous()
        del grad_c

        d_q_gh = torch.empty_like(q_gh) if needs_q else None
        d_k = torch.empty(k_c.shape, dtype=wide, device=k_c.device) if needs_k else None
        d_v = torch.empty(v_c.shape, dtype=wide, device=v_c.device) if needs_v else None

        tiles = ctx.tiles
        tile_sizes = ctx.tile_sizes
        tile_slots = ctx.tile_slots
        max_tile_elems = max(tile_sizes) if tile_sizes else 0
        scores_buf = (
            torch.empty((max_tile_elems,), dtype=wide, device=q_gh.device)
            if (max_tile_elems and saved_probs is None)
            else None
        )
        upstream_buf = (
            torch.empty((max_tile_elems,), dtype=wide, device=q_gh.device)
            if (max_tile_elems and needs_scores_grad)
            else None
        )
        probs_buf = (
            torch.empty((max_tile_elems,), dtype=q_gh.dtype, device=q_gh.device)
            if (max_tile_elems and needs_v and saved_probs is None)
            else None
        )
        d_scores_buf = (
            torch.empty((max_tile_elems,), dtype=q_gh.dtype, device=q_gh.device)
            if (max_tile_elems and needs_scores_grad)
            else None
        )

        with torch.autocast(q_gh.device.type, enabled=False):
            probs_off = sum(tile_slots)
            for tile, tile_elems, tile_slot in zip(
                reversed(tiles), reversed(tile_sizes), reversed(tile_slots), strict=True
            ):
                b_size = tile.b_end - tile.b_start
                q_tile = tile.q_end - tile.q_start
                q_flat = _q_tile_flat(q_gh, tile)
                k_flat = _kv_tile_flat(k_c, tile)
                v_flat = _kv_tile_flat(v_c, tile)
                g_flat = _q_tile_flat(grad_gh, tile)

                tile_shape = (b_size * kv_heads, q_tile * group, tile.q_end)
                if saved_probs is not None:
                    probs_off -= tile_slot
                    probs: torch.Tensor | None = saved_probs[probs_off : probs_off + tile_elems].view(tile_shape)
                    # Run d_v before upstream/d_scores so probs & g_flat warm L2 and d_scores stays hot for d_q & d_k.
                    if d_v is not None:
                        _accumulate_kv_grad(
                            d_v,
                            probs.transpose(1, 2),
                            g_flat,
                            tile,
                            seq=seq,
                            use_tc_out_dtype=use_tc_out_dtype,
                            wide=wide,
                        )
                    if needs_scores_grad:
                        assert upstream_buf is not None and d_scores_buf is not None and delta is not None
                        upstream: torch.Tensor | None = upstream_buf[:tile_elems].view(tile_shape)
                        _bmm_into_fp32(
                            g_flat, v_flat.transpose(1, 2), upstream, use_tc_out_dtype=use_tc_out_dtype, wide=wide
                        )
                        d_scores: torch.Tensor | None = _saved_probs_to_d_scores(
                            probs,
                            upstream,
                            delta,
                            tile,
                            kv_heads,
                            group,
                            seq,
                            ctx.scale,
                            d_scores_buf[:tile_elems].view(tile_shape),
                        )
                    else:
                        d_scores = None
                    if d_q_gh is not None:
                        assert d_scores is not None
                        dq_flat = _q_tile_flat(d_q_gh, tile)
                        if q_gh.is_cuda:
                            torch.bmm(d_scores, k_flat, out=dq_flat)
                        else:
                            dq_flat.copy_(bmm_fp32(d_scores, k_flat).to(q_gh.dtype))
                    if d_k is not None:
                        assert d_scores is not None
                        _accumulate_kv_grad(
                            d_k,
                            d_scores.transpose(1, 2),
                            q_flat,
                            tile,
                            seq=seq,
                            use_tc_out_dtype=use_tc_out_dtype,
                            wide=wide,
                        )
                else:
                    assert scores_buf is not None
                    scores = scores_buf[:tile_elems].view(tile_shape)
                    _bmm_into_fp32(
                        q_flat, k_flat.transpose(1, 2), scores, use_tc_out_dtype=use_tc_out_dtype, wide=wide
                    )

                    if needs_scores_grad:
                        assert upstream_buf is not None and d_scores_buf is not None
                        upstream = upstream_buf[:tile_elems].view(tile_shape)
                        _bmm_into_fp32(
                            g_flat, v_flat.transpose(1, 2), upstream, use_tc_out_dtype=use_tc_out_dtype, wide=wide
                        )
                        d_scores_view: torch.Tensor | None = d_scores_buf[:tile_elems].view(tile_shape)
                    else:
                        upstream = None
                        d_scores_view = None

                    probs_view = probs_buf[:tile_elems].view(tile_shape) if probs_buf is not None else None
                    probs, d_scores = _softmax_bwd_tile(
                        scores,
                        upstream,
                        lse,
                        delta,
                        docs_c,
                        tile,
                        kv_heads,
                        group,
                        seq,
                        ctx.scale,
                        needs_v,
                        q_gh.dtype,
                        probs_out=probs_view,
                        d_scores_out=d_scores_view,
                    )
                    # Consume d_scores immediately while warm in L2 before d_v streams probs & g_flat through L2.
                    if d_q_gh is not None:
                        assert d_scores is not None
                        dq_flat = _q_tile_flat(d_q_gh, tile)
                        if q_gh.is_cuda:
                            torch.bmm(d_scores, k_flat, out=dq_flat)
                        else:
                            dq_flat.copy_(bmm_fp32(d_scores, k_flat).to(q_gh.dtype))
                    if d_k is not None:
                        assert d_scores is not None
                        _accumulate_kv_grad(
                            d_k,
                            d_scores.transpose(1, 2),
                            q_flat,
                            tile,
                            seq=seq,
                            use_tc_out_dtype=use_tc_out_dtype,
                            wide=wide,
                        )
                    if d_v is not None:
                        assert probs is not None
                        _accumulate_kv_grad(
                            d_v,
                            probs.transpose(1, 2),
                            g_flat,
                            tile,
                            seq=seq,
                            use_tc_out_dtype=use_tc_out_dtype,
                            wide=wide,
                        )

        del scores_buf, upstream_buf, probs_buf, d_scores_buf, grad_gh
        if d_q_gh is None:
            d_q = None
        elif ctx.query_is_gh:
            d_q = d_q_gh
        else:
            d_q = d_q_gh.transpose(2, 3).reshape(batch, heads, seq, dim).contiguous()
        return (
            d_q,
            None if d_k is None else d_k.to(k_c.dtype),
            None if d_v is None else d_v.to(v_c.dtype),
            None,
            None,
            None,
            None,
            None,
        )


def tiled_gqa_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
    *,
    doc_ids: torch.Tensor | None = None,
    replay_slot: dict | None = None,
    is_recompute: bool = False,
    replay_headroom: bool = False,
) -> torch.Tensor:
    """Causal or packed-document GQA attention for ``[B, H, S, D]`` (or pre-transposed ``[B, H_kv, S, group, D]``)
    queries and ``[B, H_kv, S, D]`` keys/values. Returns ``[B, S, H, D]``."""
    record_replay = (
        (not torch.is_grad_enabled()) and (not is_recompute) and (replay_slot is not None) and replay_headroom
    )
    query, key, value = to_autocast_dtype(query, key, value)
    with torch.autocast(query.device.type, enabled=False):
        return _TiledGQACausalAttention.apply(
            query, key, value, doc_ids, scaling, replay_slot, is_recompute, record_replay
        )


def warm_tiled_gqa_causal_kernels(*, dtype: torch.dtype, device: torch.device | None = None) -> None:
    """Compile the forward and backward Triton softmax variants at load so no rank compiles mid-step."""
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    side = 8
    scores = torch.zeros((1, side, side), dtype=torch.float32, device=device)
    lse = torch.zeros((1, 1, side), dtype=torch.float32, device=device)
    docs = torch.zeros((1, side), dtype=torch.int32, device=device)
    sample = torch.zeros((1, side, 1, _DELTA_BLOCK_D), dtype=dtype, device=device)
    compute_attention_delta(sample, sample, wide_dtype(dtype))
    _compute_delta_and_grad_gh(sample, sample, 1, wide_dtype(dtype))
    _transpose_out_gh_to_bshd(torch.zeros((1, 1, side, 1, _DELTA_BLOCK_D), dtype=dtype, device=device))
    tile = _QueryTile(0, 1, 0, side)
    for doc_ids in (None, docs):
        for scale in (1.0, 0.125):
            _softmax_fwd_tile(scores, lse, doc_ids, tile, 1, 1, side, scale, dtype)
            _softmax_bwd_tile(scores, scores, lse, lse, doc_ids, tile, 1, 1, side, scale, True, dtype)
            _softmax_bwd_tile(scores, scores, lse, lse, doc_ids, tile, 1, 1, side, scale, False, dtype)
            _softmax_bwd_tile(scores, None, lse, None, doc_ids, tile, 1, 1, side, scale, True, dtype)
            # Also warm the 2-pass forward kernel (used when k_len > _FWD_SINGLE_PASS_MAX_K, e.g. 32k).
            probs = torch.empty(scores.shape, dtype=dtype, device=device)
            dev_idx = scores.device.index if scores.device.index is not None else -1
            has_doc_ids = doc_ids is not None
            scale_is_one = scale == 1.0
            cache_key = (
                "g4_sm_fwd",
                dev_idx,
                probs.dtype,
                lse.dtype,
                doc_ids.dtype if has_doc_ids else None,
                has_doc_ids,
                scale_is_one,
                True,
                _FWD_BLOCK_K,
                _NUM_WARPS,
            )
            ptr_align = (
                scores.data_ptr() | probs.data_ptr() | lse.data_ptr() | (doc_ids.data_ptr() if has_doc_ids else 0)
            ) & 15
            launch_triton_kernel(
                _causal_softmax_fwd_kernel,
                (side,),
                cache_key,
                dev_idx,
                ptr_align,
                (scores, probs, lse, doc_ids, side, 1, 1, side, side, 0, 0, side, scale),
                {
                    "HAS_DOC_IDS": has_doc_ids,
                    "SCALE_IS_ONE": scale_is_one,
                    "ALIGNED_K": True,
                    "BLOCK_K": _FWD_BLOCK_K,
                    "num_warps": _NUM_WARPS,
                },
            )
    if dtype == torch.bfloat16:
        probs_bf16 = torch.zeros(scores.shape, dtype=dtype, device=device)
        ds_bf16 = torch.empty(scores.shape, dtype=dtype, device=device)
        dev_idx = scores.device.index if scores.device.index is not None else -1
        align_or = (probs_bf16.data_ptr() | scores.data_ptr() | lse.data_ptr() | ds_bf16.data_ptr()) & 15
        for scale in (1.0, 0.125):
            _saved_probs_to_d_scores(probs_bf16, scores, lse, tile, 1, 1, side, scale, ds_bf16)
            for block_k in (512, 1024, _BWD_BLOCK_K):
                num_warps = 4 if block_k <= 512 else _NUM_WARPS
                scale_is_one = scale == 1.0
                key = (
                    _saved_probs_d_scores_kernel,
                    dev_idx,
                    probs_bf16.dtype,
                    scores.dtype,
                    lse.dtype,
                    ds_bf16.dtype,
                    scale_is_one,
                    True,
                    block_k,
                    num_warps,
                )
                launch_triton_kernel(
                    _saved_probs_d_scores_kernel,
                    (side, 1),
                    key,
                    dev_idx,
                    align_or,
                    (probs_bf16, scores, lse, ds_bf16, side, 1, 1, side, side, 0, 0, side, float(scale)),
                    {
                        "SCALE_IS_ONE": scale_is_one,
                        "ALIGNED_K": True,
                        "BLOCK_K": block_k,
                        "num_warps": num_warps,
                    },
                )
