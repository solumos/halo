"""Query-tiled GQA causal attention using fp32-output cuBLAS batched matmuls and fused Triton causal softmax kernels.
Serves wide-head global layers (e.g. Gemma 4 ``head_dim=512``) at O(B*H*S) saved memory and native Tensor Core speed
without repeating KV heads across query groups."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype, wide_dtype

# 128M fp32 scores (512 MiB transient, freed per tile) halves tile count and K/V re-reads at 16k-32k while keeping
# every batched GEMM compute-bound across Hopper and Blackwell.
TILE_SCORE_ELEMENTS = 1 << 27
_MIN_TILE_Q = 128
_MAX_TILE_Q = 1024
_FWD_BLOCK_K = 4096
_FWD_SINGLE_PASS_MAX_K = 16384
_BWD_BLOCK_K = 2048
_DELTA_BLOCK_D = 512
_FULL_SOFTMAX_MAX_K = 4096
_NUM_WARPS = 8


def tiled_wide_bf16_dp_enabled() -> bool:
    return env_flag("HALO_TILED_WIDE_BF16_DP", True)


class _QueryTile(NamedTuple):
    b_start: int
    b_end: int
    q_start: int
    q_end: int


def _plan_query_tiles(batch: int, heads: int, seq: int) -> list[_QueryTile]:
    """Adaptive lower-triangular query tiles that stay within :data:`TILE_SCORE_ELEMENTS` without host syncs."""
    q_spans: list[tuple[int, int]] = []
    q_start = 0
    while q_start < seq:
        remaining = seq - q_start
        step = min(_MAX_TILE_Q, remaining)
        while step > _MIN_TILE_Q and heads * step * (q_start + step) > TILE_SCORE_ELEMENTS:
            step //= 2
        if remaining > _MIN_TILE_Q and step < _MIN_TILE_Q:
            step = _MIN_TILE_Q
        q_end = min(q_start + step, seq)
        q_spans.append((q_start, q_end))
        q_start = q_end

    tiles: list[_QueryTile] = []
    for q_start, q_end in q_spans:
        q_tile = q_end - q_start
        b_chunk = max(1, min(batch, TILE_SCORE_ELEMENTS // max(1, heads * q_tile * q_end)))
        for b_start in range(0, batch, b_chunk):
            tiles.append(_QueryTile(b_start, min(b_start + b_chunk, batch), q_start, q_end))
    return tiles


@triton.jit(do_not_specialize=["n_rows", "heads", "q_tile", "k_len", "q_start", "b_start", "seq_len", "scale"])
def _causal_softmax_fwd_single_pass_kernel(
    scores_ptr,
    probs_ptr,
    lse_ptr,
    doc_ids_ptr,
    n_rows,
    heads,
    q_tile,
    k_len,
    q_start,
    b_start,
    seq_len,
    scale,
    HAS_DOC_IDS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Register-resident single-pass causal softmax writing ``probs`` and ``lse`` without re-reading ``scores``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    q_local = row % q_tile
    q_pos = q_start + q_local
    bh = row // q_tile
    b_local = bh // heads
    h_local = bh % heads
    row_offset = row * k_len

    ks = tl.arange(0, BLOCK_K)
    in_bounds = ks < k_len
    valid = ks <= q_pos
    if HAS_DOC_IDS:
        doc_row_offset = (b_start + b_local) * seq_len
        q_doc = tl.load(doc_ids_ptr + doc_row_offset + q_pos)
        k_doc = tl.load(doc_ids_ptr + doc_row_offset + ks, mask=in_bounds, other=-1)
        valid = valid & (k_doc == q_doc)

    s = tl.load(scores_ptr + row_offset + ks, mask=valid, other=-float("inf"), eviction_policy="evict_first") * scale
    s = tl.where(valid, s, -float("inf"))
    m_i = tl.max(s, axis=0)
    e = tl.where(valid, tl.exp(s - m_i), 0.0)
    d_i = tl.sum(e, axis=0)
    lse = m_i + tl.log(d_i)
    lse_idx = ((b_start + b_local) * heads + h_local) * seq_len + q_pos
    tl.store(lse_ptr + lse_idx, lse)
    tl.store(probs_ptr + row_offset + ks, e / d_i, mask=in_bounds, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "heads", "q_tile", "k_len", "q_start", "b_start", "seq_len", "scale"])
def _causal_softmax_fwd_kernel(
    scores_ptr,
    probs_ptr,
    lse_ptr,
    doc_ids_ptr,
    n_rows,
    heads,
    q_tile,
    k_len,
    q_start,
    b_start,
    seq_len,
    scale,
    HAS_DOC_IDS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    q_local = row % q_tile
    q_pos = q_start + q_local
    bh = row // q_tile
    b_local = bh // heads
    h_local = bh % heads
    row_offset = row * k_len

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
            valid = ks <= q_pos
            if HAS_DOC_IDS:
                k_doc = tl.load(doc_ids_ptr + doc_row_offset + ks, mask=ks < k_len, other=-1)
                valid = valid & (k_doc == q_doc)
            s = (
                tl.load(scores_ptr + row_offset + ks, mask=valid, other=-float("inf"), eviction_policy="evict_first")
                * scale
            )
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
        in_bounds = ks < k_len
        if k_start <= q_pos:
            valid = ks <= q_pos
            if HAS_DOC_IDS:
                k_doc = tl.load(doc_ids_ptr + doc_row_offset + ks, mask=in_bounds, other=-1)
                valid = valid & (k_doc == q_doc)
            s = tl.load(scores_ptr + row_offset + ks, mask=valid, other=0.0, eviction_policy="evict_first") * scale
            p = tl.where(valid, tl.exp(s - lse), 0.0)
            tl.store(probs_ptr + row_offset + ks, p, mask=in_bounds, eviction_policy="evict_first")
        else:
            tl.store(probs_ptr + row_offset + ks, 0.0, mask=in_bounds, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "heads", "q_tile", "k_len", "q_start", "b_start", "seq_len", "scale"])
def _causal_softmax_bwd_kernel(
    scores_ptr,
    upstream_ptr,
    lse_ptr,
    delta_ptr,
    doc_ids_ptr,
    probs_ptr,
    d_scores_ptr,
    n_rows,
    heads,
    q_tile,
    k_len,
    q_start,
    b_start,
    seq_len,
    scale,
    HAS_DOC_IDS: tl.constexpr,
    HAS_PROBS: tl.constexpr,
    HAS_D_SCORES: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    k_start = tl.program_id(1) * BLOCK_K
    ks = k_start + tl.arange(0, BLOCK_K)
    in_bounds = ks < k_len
    offsets = row * k_len + ks

    q_local = row % q_tile
    q_pos = q_start + q_local
    if k_start > q_pos:
        if HAS_PROBS:
            tl.store(probs_ptr + offsets, 0.0, mask=in_bounds, eviction_policy="evict_first")
        if HAS_D_SCORES:
            tl.store(d_scores_ptr + offsets, 0.0, mask=in_bounds, eviction_policy="evict_first")
        return

    bh = row // q_tile
    b_local = bh // heads
    h_local = bh % heads

    valid = ks <= q_pos
    if HAS_DOC_IDS:
        doc_row_offset = (b_start + b_local) * seq_len
        q_doc = tl.load(doc_ids_ptr + doc_row_offset + q_pos)
        k_doc = tl.load(doc_ids_ptr + doc_row_offset + ks, mask=in_bounds, other=-1)
        valid = valid & (k_doc == q_doc)

    lse_idx = ((b_start + b_local) * heads + h_local) * seq_len + q_pos
    lse = tl.load(lse_ptr + lse_idx)
    scores = tl.load(scores_ptr + offsets, mask=valid, other=0.0, eviction_policy="evict_first")
    probs = tl.where(valid, tl.exp(scores * scale - lse), 0.0)

    if HAS_PROBS:
        tl.store(probs_ptr + offsets, probs, mask=in_bounds, eviction_policy="evict_first")
    if HAS_D_SCORES:
        upstream = tl.load(upstream_ptr + offsets, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
        delta = tl.load(delta_ptr + lse_idx)
        tl.store(
            d_scores_ptr + offsets,
            probs * (upstream - delta) * scale,
            mask=in_bounds,
            eviction_policy="evict_first",
        )


@triton.jit(do_not_specialize=["n_rows", "seq_len", "heads", "head_dim"])
def _attention_delta_kernel(
    grad_ptr,
    out_ptr,
    delta_ptr,
    n_rows,
    seq_len,
    heads,
    head_dim,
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
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for d_start in range(0, head_dim, BLOCK_D):
        ds = d_start + tl.arange(0, BLOCK_D)
        mask = ds < head_dim
        g = tl.load(grad_ptr + base + ds, mask=mask, other=0.0).to(tl.float32)
        o = tl.load(out_ptr + base + ds, mask=mask, other=0.0).to(tl.float32)
        acc += g * o
    tl.store(delta_ptr + (b * heads + h) * seq_len + s, tl.sum(acc, axis=0))


def compute_attention_delta(grad_c: torch.Tensor, out: torch.Tensor, wide: torch.dtype) -> torch.Tensor:
    """Fused 1-pass ``(grad * out).sum(-1).transpose(1, 2)`` in ``wide`` precision for attention backward."""
    batch, seq, heads, dim = out.shape
    if grad_c.is_cuda and wide == torch.float32:
        delta = torch.empty((batch, heads, seq), dtype=torch.float32, device=out.device)
        n_rows = batch * seq * heads
        if n_rows > 0:
            block_d = min(_DELTA_BLOCK_D, triton.next_power_of_2(dim))
            _attention_delta_kernel[(n_rows,)](
                grad_c, out, delta, n_rows, seq, heads, dim, BLOCK_D=block_d, num_warps=4
            )
        return delta
    return (grad_c.to(wide) * out.to(wide)).sum(-1).transpose(1, 2).contiguous()


@triton.jit(do_not_specialize=["n_rows", "q_len", "kv_len", "scale"])
def _causal_softmax_full_fwd_kernel(
    scores_ptr,
    probs_ptr,
    n_rows,
    q_len,
    kv_len,
    scale,
    BLOCK_K: tl.constexpr,
):
    """Single-pass fp32 causal softmax writing only storage-dtype ``probs`` (cuts saved memory 3x vs fp32+bf16)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    q_pos = row % q_len
    cols = tl.arange(0, BLOCK_K)
    valid = cols <= q_pos
    base = row * kv_len
    x = tl.load(scores_ptr + base + cols, mask=valid, other=-float("inf"), eviction_policy="evict_first").to(tl.float32)
    x = tl.where(valid, x * scale, -float("inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    p = e / tl.sum(e, axis=0)
    tl.store(
        probs_ptr + base + cols,
        p.to(probs_ptr.dtype.element_ty),
        mask=cols < kv_len,
        eviction_policy="evict_first",
    )


@triton.jit(do_not_specialize=["n_rows", "q_len", "kv_len", "scale"])
def _causal_softmax_full_bwd_kernel(
    probs_ptr,
    dprobs_ptr,
    dscores_ptr,
    n_rows,
    q_len,
    kv_len,
    scale,
    BLOCK_K: tl.constexpr,
):
    """Single-pass backward for :func:`_causal_softmax_full_fwd_kernel`, returning storage-dtype ``d_scores``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    q_pos = row % q_len
    cols = tl.arange(0, BLOCK_K)
    valid = cols <= q_pos
    base = row * kv_len
    p = tl.load(probs_ptr + base + cols, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
    dp = tl.load(dprobs_ptr + base + cols, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
    dot = tl.sum(p * dp, axis=0)
    ds = p * (dp - dot) * scale
    tl.store(
        dscores_ptr + base + cols,
        ds.to(dscores_ptr.dtype.element_ty),
        mask=cols < kv_len,
        eviction_policy="evict_first",
    )


class _FusedCausalSoftmaxToDtype(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores: torch.Tensor, q_len: int, scale: float, out_dtype: torch.dtype) -> torch.Tensor:
        scores_c = scores.contiguous()
        kv_len = scores_c.shape[-1]
        n_rows = scores_c.numel() // kv_len
        probs = torch.empty(scores_c.shape, dtype=out_dtype, device=scores_c.device)
        if n_rows > 0:
            block_k = max(16, triton.next_power_of_2(kv_len))
            num_warps = 16 if block_k >= 4096 else (8 if block_k >= 1024 else 4)
            _causal_softmax_full_fwd_kernel[(n_rows,)](
                scores_c, probs, n_rows, q_len, kv_len, float(scale), BLOCK_K=block_k, num_warps=num_warps
            )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(probs)
            ctx.q_len = q_len
            ctx.scale = float(scale)
            ctx.out_dtype = out_dtype
        return probs

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_probs: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        (probs,) = ctx.saved_tensors
        dp_c = grad_probs.to(probs.dtype).contiguous()
        kv_len = probs.shape[-1]
        n_rows = probs.numel() // kv_len
        d_scores = torch.empty(probs.shape, dtype=ctx.out_dtype, device=probs.device)
        if n_rows > 0:
            block_k = max(16, triton.next_power_of_2(kv_len))
            num_warps = 16 if block_k >= 4096 else (8 if block_k >= 1024 else 4)
            _causal_softmax_full_bwd_kernel[(n_rows,)](
                probs, dp_c, d_scores, n_rows, ctx.q_len, kv_len, ctx.scale, BLOCK_K=block_k, num_warps=num_warps
            )
        return d_scores, None, None, None


def supports_fused_causal_softmax(scores: torch.Tensor, q_len: int) -> bool:
    """Whether ``scores`` qualifies for single-pass fused causal softmax saving only storage-dtype ``probs``."""
    kv_len = scores.shape[-1]
    return (
        scores.is_cuda
        and scores.dtype == torch.float32
        and kv_len == q_len
        and 1 < kv_len <= _FULL_SOFTMAX_MAX_K
    )


def fused_causal_softmax_to_dtype(
    scores: torch.Tensor, q_len: int, scale: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """Fused single-pass causal softmax over fp32 ``scores`` returning ``out_dtype`` probabilities."""
    return _FusedCausalSoftmaxToDtype.apply(scores, q_len, scale, out_dtype)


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
    heads: int,
    seq: int,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    b_size = tile.b_end - tile.b_start
    q_tile = tile.q_end - tile.q_start
    k_len = tile.q_end
    if scores.is_cuda and scores.dtype == torch.float32:
        probs = torch.empty(scores.shape, dtype=out_dtype, device=scores.device)
        n_rows = b_size * heads * q_tile
        if k_len <= _FWD_SINGLE_PASS_MAX_K:
            block_k = max(128, triton.next_power_of_2(k_len))
            num_warps = 16 if block_k >= 4096 else _NUM_WARPS
            _causal_softmax_fwd_single_pass_kernel[(n_rows,)](
                scores,
                probs,
                lse,
                doc_ids,
                n_rows,
                heads,
                q_tile,
                k_len,
                tile.q_start,
                tile.b_start,
                seq,
                scale,
                HAS_DOC_IDS=doc_ids is not None,
                BLOCK_K=block_k,
                num_warps=num_warps,
            )
            return probs
        _causal_softmax_fwd_kernel[(n_rows,)](
            scores,
            probs,
            lse,
            doc_ids,
            n_rows,
            heads,
            q_tile,
            k_len,
            tile.q_start,
            tile.b_start,
            seq,
            scale,
            HAS_DOC_IDS=doc_ids is not None,
            BLOCK_K=_FWD_BLOCK_K,
            num_warps=_NUM_WARPS,
        )
        return probs

    allowed = _causal_mask_torch(tile, doc_ids, scores.device)
    scaled = scores.view(b_size, heads, q_tile, k_len) * scale
    masked = scaled.masked_fill(~allowed, float("-inf"))
    tile_lse = torch.logsumexp(masked, dim=-1)
    lse[tile.b_start : tile.b_end, :, tile.q_start : tile.q_end] = tile_lse
    probs = torch.exp(masked - tile_lse.unsqueeze(-1)).masked_fill(~allowed, 0.0)
    return probs.to(out_dtype).view(scores.shape)


def _softmax_bwd_tile(
    scores: torch.Tensor,
    upstream: torch.Tensor | None,
    lse: torch.Tensor,
    delta: torch.Tensor | None,
    doc_ids: torch.Tensor | None,
    tile: _QueryTile,
    heads: int,
    seq: int,
    scale: float,
    writes_probs: bool,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    b_size = tile.b_end - tile.b_start
    q_tile = tile.q_end - tile.q_start
    k_len = tile.q_end
    probs = torch.empty(scores.shape, dtype=out_dtype, device=scores.device) if writes_probs else None
    d_scores = torch.empty(scores.shape, dtype=out_dtype, device=scores.device) if upstream is not None else None
    if scores.is_cuda and scores.dtype == torch.float32:
        n_rows = b_size * heads * q_tile
        grid = (n_rows, triton.cdiv(k_len, _BWD_BLOCK_K))
        _causal_softmax_bwd_kernel[grid](
            scores,
            upstream,
            lse,
            delta,
            doc_ids,
            probs,
            d_scores,
            n_rows,
            heads,
            q_tile,
            k_len,
            tile.q_start,
            tile.b_start,
            seq,
            scale,
            HAS_DOC_IDS=doc_ids is not None,
            HAS_PROBS=probs is not None,
            HAS_D_SCORES=d_scores is not None,
            BLOCK_K=_BWD_BLOCK_K,
            num_warps=_NUM_WARPS,
        )
        return probs, d_scores

    allowed = _causal_mask_torch(tile, doc_ids, scores.device)
    tile_lse = lse[tile.b_start : tile.b_end, :, tile.q_start : tile.q_end].unsqueeze(-1)
    probs_f = torch.exp(scores.view(b_size, heads, q_tile, k_len) * scale - tile_lse).masked_fill(~allowed, 0.0)
    out_probs = probs_f.to(out_dtype).view(scores.shape) if writes_probs else None
    if upstream is None:
        return out_probs, None
    assert delta is not None
    tile_delta = delta[tile.b_start : tile.b_end, :, tile.q_start : tile.q_end].unsqueeze(-1)
    d_scores_f = probs_f * (upstream.view(b_size, heads, q_tile, k_len) - tile_delta) * scale
    return out_probs, d_scores_f.to(out_dtype).view(scores.shape)


def _kv_tile_flat(tensor: torch.Tensor, tile: _QueryTile) -> torch.Tensor:
    """Zero-copy ``[b_size * kv_heads, q_end, dim]`` view over contiguous ``tensor[b_start:b_end, :, :q_end]``."""
    b_size = tile.b_end - tile.b_start
    kv_heads, seq, dim = tensor.shape[1], tensor.shape[2], tensor.shape[3]
    return tensor.as_strided(
        (b_size * kv_heads, tile.q_end, dim),
        (seq * dim, dim, 1),
        storage_offset=tensor.storage_offset() + tile.b_start * kv_heads * seq * dim,
    )


def _accumulate_kv_grad(
    dst: torch.Tensor, left_t: torch.Tensor, right: torch.Tensor, tile: _QueryTile
) -> None:
    """Accumulate ``left_t @ right`` in fp32 directly into ``dst[b_start:b_end, :, :q_end]``."""
    bmm_fp32(left_t, right, out=_kv_tile_flat(dst, tile))


class _TiledGQACausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        doc_ids: torch.Tensor | None,
        scale: float,
    ) -> torch.Tensor:
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        records_grad = any(ctx.needs_input_grad[:3])

        q_c = query.contiguous()
        k_c = key.contiguous()
        v_c = value.contiguous()
        docs_c = None if doc_ids is None else doc_ids.contiguous()
        tiles = _plan_query_tiles(batch, heads, seq)

        out = torch.empty((batch, seq, heads, dim), dtype=q_c.dtype, device=q_c.device)
        lse = torch.empty((batch, heads, seq), dtype=wide_dtype(q_c.dtype), device=q_c.device)

        for tile in tiles:
            b_size = tile.b_end - tile.b_start
            q_tile = tile.q_end - tile.q_start
            q_flat = q_c[tile.b_start : tile.b_end, :, tile.q_start : tile.q_end].reshape(
                b_size * kv_heads, group * q_tile, dim
            )
            k_flat = _kv_tile_flat(k_c, tile)
            v_flat = _kv_tile_flat(v_c, tile)

            scores = bmm_fp32(q_flat, k_flat.transpose(1, 2))
            probs = _softmax_fwd_tile(scores, lse, docs_c, tile, heads, seq, scale, q_c.dtype)
            del scores
            tile_out = torch.bmm(probs, v_flat) if q_c.is_cuda else bmm_fp32(probs, v_flat).to(q_c.dtype)
            del probs
            out[tile.b_start : tile.b_end, tile.q_start : tile.q_end] = tile_out.view(
                b_size, heads, q_tile, dim
            ).transpose(1, 2)

        if records_grad:
            ctx.save_for_backward(q_c, k_c, v_c, out, lse, docs_c)
            ctx.tiles = tiles
            ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        q_c, k_c, v_c, out, lse, docs_c = ctx.saved_tensors
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        batch, heads, seq, dim = q_c.shape
        kv_heads = k_c.shape[1]
        group = heads // kv_heads
        wide = wide_dtype(q_c.dtype)

        grad_c = grad.to(q_c.dtype).contiguous()
        needs_scores_grad = needs_q or needs_k
        delta = compute_attention_delta(grad_c, out, wide) if needs_scores_grad else None
        d_q = torch.empty_like(q_c) if needs_q else None
        d_k = torch.zeros(k_c.shape, dtype=wide, device=k_c.device) if needs_k else None
        d_v = torch.zeros(v_c.shape, dtype=wide, device=v_c.device) if needs_v else None

        with torch.autocast(grad_c.device.type, enabled=False):
            for tile in ctx.tiles:
                b_size = tile.b_end - tile.b_start
                q_tile = tile.q_end - tile.q_start
                q_flat = q_c[tile.b_start : tile.b_end, :, tile.q_start : tile.q_end].reshape(
                    b_size * kv_heads, group * q_tile, dim
                )
                k_flat = _kv_tile_flat(k_c, tile)
                v_flat = _kv_tile_flat(v_c, tile)
                g_flat = (
                    grad_c[tile.b_start : tile.b_end, tile.q_start : tile.q_end]
                    .transpose(1, 2)
                    .reshape(b_size * kv_heads, group * q_tile, dim)
                )

                scores = bmm_fp32(q_flat, k_flat.transpose(1, 2))
                if needs_scores_grad:
                    if q_c.is_cuda and tiled_wide_bf16_dp_enabled():
                        upstream = torch.bmm(g_flat, v_flat.transpose(1, 2))
                    else:
                        upstream = bmm_fp32(g_flat, v_flat.transpose(1, 2))
                else:
                    upstream = None
                probs, d_scores = _softmax_bwd_tile(
                    scores,
                    upstream,
                    lse,
                    delta,
                    docs_c,
                    tile,
                    heads,
                    seq,
                    ctx.scale,
                    needs_v,
                    q_c.dtype,
                )
                del scores, upstream

                if d_q is not None:
                    assert d_scores is not None
                    dq_tile = (
                        torch.bmm(d_scores, k_flat)
                        if q_c.is_cuda
                        else bmm_fp32(d_scores, k_flat).to(q_c.dtype)
                    )
                    d_q[tile.b_start : tile.b_end, :, tile.q_start : tile.q_end] = dq_tile.view(
                        b_size, heads, q_tile, dim
                    )
                if d_k is not None:
                    assert d_scores is not None
                    _accumulate_kv_grad(d_k, d_scores.transpose(1, 2), q_flat, tile)
                if d_v is not None:
                    assert probs is not None
                    _accumulate_kv_grad(d_v, probs.transpose(1, 2), g_flat, tile)

        return (
            d_q,
            None if d_k is None else d_k.to(k_c.dtype),
            None if d_v is None else d_v.to(v_c.dtype),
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
) -> torch.Tensor:
    """Causal or packed-document GQA attention for ``[B, H, S, D]`` queries and ``[B, H_kv, S, D]`` keys/values.
    Returns ``[B, S, H, D]``."""
    query, key, value = to_autocast_dtype(query, key, value)
    with torch.autocast(query.device.type, enabled=False):
        return _TiledGQACausalAttention.apply(query, key, value, doc_ids, scaling)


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
    upstream_probe = torch.zeros(
        (1, side, side), dtype=dtype if tiled_wide_bf16_dp_enabled() else torch.float32, device=device
    )
    tile = _QueryTile(0, 1, 0, side)
    for doc_ids in (None, docs):
        _softmax_fwd_tile(scores, lse, doc_ids, tile, 1, side, 1.0, dtype)
        _softmax_bwd_tile(scores, upstream_probe, lse, lse, doc_ids, tile, 1, side, 1.0, True, dtype)
        _softmax_bwd_tile(scores, upstream_probe, lse, lse, doc_ids, tile, 1, side, 1.0, False, dtype)
        _softmax_bwd_tile(scores, None, lse, None, doc_ids, tile, 1, side, 1.0, True, dtype)
    for k_side in (1024, 2048, 4096):
        s_probe = torch.zeros((1, 2, k_side), dtype=torch.float32, device=device, requires_grad=True)
        fused_causal_softmax_to_dtype(s_probe, k_side, 1.0, dtype).sum().backward()
