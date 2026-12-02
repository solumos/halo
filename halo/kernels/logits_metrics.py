"""Fused no-grad Triton token accuracy and Shannon entropy over a logits plane, skipping ignored labels in one pass
without materializing ``softmax(logits)`` or copying a sliced ``[B, S, V]`` view."""

import torch
import triton
import triton.language as tl

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Tile width bounds along the vocabulary dimension: 4096 with 4 warps hits >2 TB/s on H100 without register spilling.
_MAX_BLOCK_V = 4096
_MIN_BLOCK_V = 128
_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _logits_accuracy_entropy_kernel(
    logits_ptr,
    labels_ptr,
    correct_ptr,
    entropy_ptr,
    valid_ptr,
    seq_len,
    vocab_size,
    stride_b,
    stride_s,
    label_stride_b,
    label_stride_s,
    ignore_index,
    BLOCK_V: tl.constexpr,
):
    """One program per ``(b, s)`` row. Ignored rows return immediately without reading ``logits``; supervised rows
    stream across ``vocab_size`` once to track left-tie-broken ``argmax`` and shifted online logsumexp entropy."""
    pid = tl.program_id(0).to(tl.int64)
    b = pid // seq_len
    s = pid - b * seq_len
    label = tl.load(labels_ptr + b * label_stride_b + s * label_stride_s)
    if label == ignore_index:
        tl.store(correct_ptr + pid, 0)
        tl.store(entropy_ptr + pid, 0.0)
        tl.store(valid_ptr + pid, 0)
        return

    row_ptr = logits_ptr + b * stride_b + s * stride_s
    neg_inf = float("-inf")
    log2e = 1.4426950408889634
    m = neg_inf
    d = 0.0
    weighted = 0.0
    best_val = neg_inf
    best_idx = 0

    for col_start in range(0, vocab_size, BLOCK_V):
        cols = col_start + tl.arange(0, BLOCK_V)
        col_mask = cols < vocab_size
        x = tl.load(row_ptr + cols, mask=col_mask, other=neg_inf).to(tl.float32)

        tile_max, tile_argmax = tl.max(x, axis=0, return_indices=True)
        # Strict > keeps the smallest index on ties, matching torch.argmax.
        is_better = tile_max > best_val
        best_val = tl.where(is_better, tile_max, best_val)
        best_idx = tl.where(is_better, col_start + tile_argmax, best_idx)

        m_new = tl.maximum(m, tile_max)
        has_prev = d > 0.0
        delta = tl.where(has_prev, m - m_new, 0.0)
        alpha = tl.where(has_prev, tl.math.exp2(delta * log2e), 0.0)
        # Guard m_new > -inf so (-inf) - (-inf) never turns masked tiles into NaN, while real NaN propagates.
        u = tl.where(m_new > neg_inf, x - m_new, neg_inf)
        e = tl.math.exp2(u * log2e)
        ue = tl.where(e == 0.0, 0.0, u * e)
        weighted = alpha * (weighted + delta * d) + tl.sum(ue, axis=0)
        d = d * alpha + tl.sum(e, axis=0)
        m = m_new

    entropy = tl.log(d) - weighted / d
    tl.store(correct_ptr + pid, (best_idx == label).to(tl.int32))
    tl.store(entropy_ptr + pid, entropy)
    tl.store(valid_ptr + pid, 1)


def _block_v(vocab_size: int) -> int:
    return max(_MIN_BLOCK_V, min(_MAX_BLOCK_V, triton.next_power_of_2(vocab_size)))


def _eager_logits_accuracy_and_entropy(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eager fallback for CPU or non-unit-last-stride inputs; indexes supervised rows only."""
    mask = labels != ignore_index
    tokens = mask.sum()
    if logits.numel() == 0:
        zero_i = logits.new_zeros((), dtype=torch.int64)
        zero_f = logits.new_zeros((), dtype=torch.float32)
        return zero_i, zero_f, tokens.to(torch.int64)
    flat_logits = logits.reshape(-1, logits.size(-1)) if logits.is_contiguous() else None
    if flat_logits is not None:
        flat_mask = mask.reshape(-1)
        valid_logits = flat_logits[flat_mask]
        valid_labels = labels.reshape(-1)[flat_mask]
    else:
        valid_logits = logits[mask]
        valid_labels = labels[mask]
    if valid_logits.size(0) == 0:
        zero_i = logits.new_zeros((), dtype=torch.int64)
        zero_f = logits.new_zeros((), dtype=torch.float32)
        return zero_i, zero_f, tokens.to(torch.int64)
    correct = (valid_logits.argmax(dim=-1) == valid_labels).sum()
    # Compute in fp32 for numeric parity with the Triton kernel and TRL's entropy_from_logits.
    fp32_logits = valid_logits.float()
    probs = torch.softmax(fp32_logits, dim=-1)
    log_z = torch.logsumexp(fp32_logits, dim=-1)
    weighted = torch.where(probs > 0, probs * fp32_logits, 0.0).sum(dim=-1)
    entropy_sum = (log_z - weighted).sum()
    return correct.to(torch.int64), entropy_sum, tokens.to(torch.int64)


def _triton_logits_accuracy_and_entropy(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if logits.dim() == 2:
        logits_3d = logits.unsqueeze(0)
        labels_2d = labels.unsqueeze(0)
    else:
        logits_3d = logits
        labels_2d = labels
    batch_size, seq_len, vocab_size = logits_3d.shape
    num_rows = batch_size * seq_len
    if num_rows == 0 or vocab_size == 0:
        zero_i = logits.new_zeros((), dtype=torch.int64)
        zero_f = logits.new_zeros((), dtype=torch.float32)
        return zero_i, zero_f, zero_i
    correct = torch.empty(num_rows, device=logits.device, dtype=torch.int32)
    entropy = torch.empty(num_rows, device=logits.device, dtype=torch.float32)
    valid = torch.empty(num_rows, device=logits.device, dtype=torch.int32)
    block_v = _block_v(vocab_size)
    num_warps = 4 if block_v >= 4096 else 2
    _logits_accuracy_entropy_kernel[(num_rows,)](
        logits_3d,
        labels_2d,
        correct,
        entropy,
        valid,
        seq_len,
        vocab_size,
        logits_3d.stride(0),
        logits_3d.stride(1),
        labels_2d.stride(0),
        labels_2d.stride(1),
        ignore_index,
        BLOCK_V=block_v,
        num_warps=num_warps,
    )
    return correct.sum(dtype=torch.int64), entropy.sum(dtype=torch.float32), valid.sum(dtype=torch.int64)


@torch.no_grad()
def logits_accuracy_and_entropy(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = LABEL_IGNORE_INDEX
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(correct_sum, entropy_sum, token_count)`` over positions with ``labels != ignore_index``, with no host sync.
    Accepts 2-D ``[N, V]`` or 3-D ``[B, S, V]`` logits (including non-contiguous slices with unit last stride)."""
    if logits.dim() not in (2, 3) or labels.shape != logits.shape[:-1]:
        raise ValueError(
            f"logits_accuracy_and_entropy takes 2-D [N, V] or 3-D [B, S, V] logits with matching labels, got "
            f"logits {tuple(logits.shape)} and labels {tuple(labels.shape)}."
        )
    if logits.is_cuda and logits.stride(-1) == 1 and logits.dtype in _TRITON_DTYPES:
        return _triton_logits_accuracy_and_entropy(logits, labels, ignore_index)
    return _eager_logits_accuracy_and_entropy(logits, labels, ignore_index)
