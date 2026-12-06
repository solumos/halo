"""The element-wise half of a masked softmax's backward as one launch over a tile's fp32 scores, whose separate passes
run at memory bandwidth: from the scores to the probabilities and the cotangent the matmuls then read."""

import torch
import triton
import triton.language as tl

_BLOCK_KEYS = 1024
_HEAD_TILE = 4


# Tile shapes and the mask's and normalizers' view offsets change on every call; specialized, each class of them would
# compile its own binary mid-step. A ``None`` output is a constant the compile drops.
@triton.jit(
    do_not_specialize=[
        "n_heads",
        "n_queries",
        "n_keys",
        "stride_allowed",
        "stride_lse_h",
        "stride_lse_q",
        "stride_delta_h",
        "stride_delta_q",
    ],
    do_not_specialize_on_alignment=["allowed_ptr", "lse_ptr", "delta_ptr"],
)
def _softmax_backward_kernel(
    scores_ptr,
    allowed_ptr,
    lse_ptr,
    upstream_ptr,
    delta_ptr,
    probs_ptr,
    d_scores_ptr,
    n_heads,
    n_queries,
    n_keys,
    stride_allowed,
    stride_lse_h,
    stride_lse_q,
    stride_delta_h,
    stride_delta_q,
    scale,
    HEAD_TILE: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
):
    h_base = tl.program_id(0) * HEAD_TILE
    q = tl.program_id(1).to(tl.int64)
    keys = tl.program_id(2) * BLOCK_KEYS + tl.arange(0, BLOCK_KEYS)
    mask = keys < n_keys
    allowed = tl.load(allowed_ptr + q * stride_allowed + keys, mask=mask, other=0)
    # Sparse DSA / causal tiles are mostly masked; skip all score/upstream loads and exp() on all-zero blocks.
    if tl.max(allowed, axis=0) == 0:
        zeros = tl.zeros((BLOCK_KEYS,), dtype=tl.float32)
        for h_off in tl.static_range(HEAD_TILE):
            h = h_base + h_off
            if h < n_heads:
                # int64, as rows * n_keys can exceed 2**31.
                offsets = (h.to(tl.int64) * n_queries + q) * n_keys + keys
                if probs_ptr is not None:
                    tl.store(probs_ptr + offsets, zeros, mask=mask)
                if d_scores_ptr is not None:
                    tl.store(d_scores_ptr + offsets, zeros, mask=mask)
        return

    is_allowed = allowed > 0
    for h_off in tl.static_range(HEAD_TILE):
        h = h_base + h_off
        if h < n_heads:
            h64 = h.to(tl.int64)
            offsets = (h64 * n_queries + q) * n_keys + keys
            scores = tl.load(scores_ptr + offsets, mask=mask)
            lse = tl.load(lse_ptr + h64 * stride_lse_h + q * stride_lse_q)
            probs = tl.where(is_allowed, tl.exp(scores * scale - lse), 0.0)
            if probs_ptr is not None:
                tl.store(probs_ptr + offsets, probs, mask=mask)
            if d_scores_ptr is not None:
                upstream = tl.load(upstream_ptr + offsets, mask=mask)
                delta = tl.load(delta_ptr + h64 * stride_delta_h + q * stride_delta_q)
                tl.store(d_scores_ptr + offsets, probs * (upstream - delta) * scale, mask=mask)


def masked_softmax_backward(
    scores: torch.Tensor,
    allowed: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    upstream_scores: torch.Tensor | None,
    delta: torch.Tensor | None,
    writes_probs: bool,
    dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """``probs = exp(scores * scale - lse)`` under the ``[Q, K]`` mask ``allowed``, and with ``upstream_scores`` the
    softmax's backward onto its scores, ``probs * (upstream_scores - delta) * scale``, both ``[H, Q, K]`` in ``dtype``.
    ``scores`` and ``upstream_scores`` are ``[H, Q, K]``, ``lse`` and ``delta`` ``[H, Q]``."""
    heads, queries, keys = scores.shape
    probs = torch.empty(scores.shape, dtype=dtype, device=scores.device) if writes_probs else None
    d_scores = None if upstream_scores is None else torch.empty(scores.shape, dtype=dtype, device=scores.device)
    allowed = allowed.contiguous() if allowed.stride(-1) != 1 else allowed
    stride_delta_h = 0 if delta is None else delta.stride(0)
    stride_delta_q = 0 if delta is None else delta.stride(1)
    _softmax_backward_kernel[triton.cdiv(heads, _HEAD_TILE), queries, triton.cdiv(keys, _BLOCK_KEYS)](
        scores.contiguous(),
        allowed.view(torch.uint8),
        lse,
        None if upstream_scores is None else upstream_scores.contiguous(),
        delta,
        probs,
        d_scores,
        heads,
        queries,
        keys,
        allowed.stride(0),
        lse.stride(0),
        lse.stride(1),
        stride_delta_h,
        stride_delta_q,
        scale,
        HEAD_TILE=_HEAD_TILE,
        BLOCK_KEYS=_BLOCK_KEYS,
        num_warps=4,
    )
    return probs, d_scores
