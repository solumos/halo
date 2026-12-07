"""Fused no-grad Triton token accuracy and Shannon entropy over a logits plane, skipping ignored labels in one pass
without materializing ``softmax(logits)`` or copying a sliced ``[B, S, V]`` view."""

import torch
import triton
import triton.language as tl

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Tile width bounds along the vocabulary dimension: 4096 with 8 warps keeps ~64 regs/thread for high H100/B300 occupancy.
_MAX_BLOCK_V = 4096
_MIN_BLOCK_V = 128
_SPLIT_V_MAX_ROWS = 1024
_SPLIT_V_MIN_VOCAB = 65536
_SPLIT_V_COUNT = 8
_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit(do_not_specialize=["seq_len", "stride_b", "label_stride_b"])
def _logits_accuracy_entropy_kernel(
    logits_ptr,
    labels_ptr,
    counts_ptr,
    entropy_ptr,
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
        tl.store(entropy_ptr + pid, 0.0)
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
        u = tl.where(m_new == neg_inf, neg_inf, x - m_new)
        e = tl.math.exp2(u * log2e)
        ue = tl.where(e == 0.0, 0.0, u * e)
        weighted = alpha * (weighted + delta * d) + tl.sum(ue, axis=0)
        d = d * alpha + tl.sum(e, axis=0)
        m = m_new

    entropy = tl.log(d) - weighted / d
    tl.store(entropy_ptr + pid, entropy)
    tl.atomic_add(counts_ptr + 1, 1)
    if best_idx == label:
        tl.atomic_add(counts_ptr, 1)


@triton.jit(do_not_specialize=["seq_len", "stride_b", "label_stride_b"])
def _logits_metrics_split_v_kernel(
    logits_ptr,
    labels_ptr,
    part_m_ptr,
    part_d_ptr,
    part_w_ptr,
    part_val_ptr,
    part_idx_ptr,
    seq_len,
    vocab_size,
    stride_b,
    stride_s,
    label_stride_b,
    label_stride_s,
    ignore_index,
    chunk_cols,
    SPLIT_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Short-sequence 2-D split-V stage filling SMs across ``(num_rows, SPLIT_V)`` before the tiny combine pass."""
    pid = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1)
    b = pid // seq_len
    s = pid - b * seq_len
    if tl.load(labels_ptr + b * label_stride_b + s * label_stride_s) == ignore_index:
        return

    col_begin = split_id * chunk_cols
    col_end = tl.minimum(col_begin + chunk_cols, vocab_size)
    row_ptr = logits_ptr + b * stride_b + s * stride_s
    neg_inf = float("-inf")
    log2e = 1.4426950408889634
    m = neg_inf
    d = 0.0
    weighted = 0.0
    best_val = neg_inf
    best_idx = 0

    for col_start in range(col_begin, col_end, BLOCK_V):
        cols = col_start + tl.arange(0, BLOCK_V)
        col_mask = cols < col_end
        x = tl.load(row_ptr + cols, mask=col_mask, other=neg_inf).to(tl.float32)

        tile_max, tile_argmax = tl.max(x, axis=0, return_indices=True)
        is_better = tile_max > best_val
        best_val = tl.where(is_better, tile_max, best_val)
        best_idx = tl.where(is_better, col_start + tile_argmax, best_idx)

        m_new = tl.maximum(m, tile_max)
        has_prev = d > 0.0
        delta = tl.where(has_prev, m - m_new, 0.0)
        alpha = tl.where(has_prev, tl.math.exp2(delta * log2e), 0.0)
        u = tl.where(m_new == neg_inf, neg_inf, x - m_new)
        e = tl.math.exp2(u * log2e)
        ue = tl.where(e == 0.0, 0.0, u * e)
        weighted = alpha * (weighted + delta * d) + tl.sum(ue, axis=0)
        d = d * alpha + tl.sum(e, axis=0)
        m = m_new

    out_slot = pid * SPLIT_V + split_id
    tl.store(part_m_ptr + out_slot, m)
    tl.store(part_d_ptr + out_slot, d)
    tl.store(part_w_ptr + out_slot, weighted)
    tl.store(part_val_ptr + out_slot, best_val)
    tl.store(part_idx_ptr + out_slot, best_idx)


@triton.jit(do_not_specialize=["seq_len", "label_stride_b"])
def _logits_metrics_combine_kernel(
    labels_ptr,
    part_m_ptr,
    part_d_ptr,
    part_w_ptr,
    part_val_ptr,
    part_idx_ptr,
    counts_ptr,
    entropy_ptr,
    seq_len,
    label_stride_b,
    label_stride_s,
    ignore_index,
    SPLIT_V: tl.constexpr,
):
    """Combine ``SPLIT_V`` shifted online-LSE and left-tie-broken argmax partials per supervised row."""
    pid = tl.program_id(0).to(tl.int64)
    b = pid // seq_len
    s = pid - b * seq_len
    label = tl.load(labels_ptr + b * label_stride_b + s * label_stride_s)
    if label == ignore_index:
        tl.store(entropy_ptr + pid, 0.0)
        return

    base = pid * SPLIT_V
    neg_inf = float("-inf")
    log2e = 1.4426950408889634
    m = neg_inf
    d = 0.0
    weighted = 0.0
    best_val = neg_inf
    best_idx = 0

    for k in tl.static_range(SPLIT_V):
        slot = base + k
        vk = tl.load(part_val_ptr + slot)
        ik = tl.load(part_idx_ptr + slot)
        is_better = vk > best_val
        best_val = tl.where(is_better, vk, best_val)
        best_idx = tl.where(is_better, ik, best_idx)

        mk = tl.load(part_m_ptr + slot)
        dk = tl.load(part_d_ptr + slot)
        wk = tl.load(part_w_ptr + slot)
        # Keep NaN in dk/wk alive while skipping empty chunks (dk == 0.0).
        has_k = ~(dk == 0.0)
        m_new = tl.where(has_k, tl.maximum(m, mk), m)
        has_prev = ~(d == 0.0)
        delta_prev = tl.where(has_prev, m - m_new, 0.0)
        alpha_prev = tl.where(has_prev, tl.math.exp2(delta_prev * log2e), 0.0)
        delta_k = tl.where(has_k, mk - m_new, 0.0)
        alpha_k = tl.where(has_k, tl.math.exp2(delta_k * log2e), 0.0)
        weighted = alpha_prev * (weighted + delta_prev * d) + tl.where(has_k, alpha_k * (wk + delta_k * dk), 0.0)
        d = d * alpha_prev + tl.where(has_k, dk * alpha_k, 0.0)
        m = m_new

    entropy = tl.log(d) - weighted / d
    tl.store(entropy_ptr + pid, entropy)
    tl.atomic_add(counts_ptr + 1, 1)
    if best_idx == label:
        tl.atomic_add(counts_ptr, 1)


def _block_v(vocab_size: int) -> int:
    return max(_MIN_BLOCK_V, min(_MAX_BLOCK_V, triton.next_power_of_2(vocab_size)))


def _num_warps_for_block(block_v: int) -> int:
    if block_v >= 4096:
        return 8
    return 4 if block_v >= 1024 else 2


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
    counts = torch.zeros(2, device=logits.device, dtype=torch.int32)
    entropy = torch.empty(num_rows, device=logits.device, dtype=torch.float32)
    block_v = _block_v(vocab_size)
    num_warps = _num_warps_for_block(block_v)
    if num_rows < _SPLIT_V_MAX_ROWS and vocab_size >= _SPLIT_V_MIN_VOCAB:
        split_v = _SPLIT_V_COUNT
        chunk_cols = triton.cdiv(triton.cdiv(vocab_size, split_v), block_v) * block_v
        part_m = torch.empty((num_rows, split_v), device=logits.device, dtype=torch.float32)
        part_d = torch.empty((num_rows, split_v), device=logits.device, dtype=torch.float32)
        part_w = torch.empty((num_rows, split_v), device=logits.device, dtype=torch.float32)
        part_val = torch.empty((num_rows, split_v), device=logits.device, dtype=torch.float32)
        part_idx = torch.empty((num_rows, split_v), device=logits.device, dtype=torch.int32)
        _logits_metrics_split_v_kernel[(num_rows, split_v)](
            logits_3d,
            labels_2d,
            part_m,
            part_d,
            part_w,
            part_val,
            part_idx,
            seq_len,
            vocab_size,
            logits_3d.stride(0),
            logits_3d.stride(1),
            labels_2d.stride(0),
            labels_2d.stride(1),
            ignore_index,
            chunk_cols,
            SPLIT_V=split_v,
            BLOCK_V=block_v,
            num_warps=num_warps,
        )
        _logits_metrics_combine_kernel[(num_rows,)](
            labels_2d,
            part_m,
            part_d,
            part_w,
            part_val,
            part_idx,
            counts,
            entropy,
            seq_len,
            labels_2d.stride(0),
            labels_2d.stride(1),
            ignore_index,
            SPLIT_V=split_v,
            num_warps=1,
        )
    else:
        _logits_accuracy_entropy_kernel[(num_rows,)](
            logits_3d,
            labels_2d,
            counts,
            entropy,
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
    return counts[0].to(torch.int64), entropy.sum(dtype=torch.float32), counts[1].to(torch.int64)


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
