#!/usr/bin/env python
"""The sync-free routing histogram replacing ``torch.bincount``, whose read-back costs a sync per MoE layer per
forward. Miscounts mis-slice experts silently; DeepEP hands back int32 ids."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.histogram import accumulate_bincount, sync_free_bincount, sync_free_masked_bincount
from tests.common.repo import probe_findings

_HIST_MARKER = "HISTOGRAM_TRITON_MISMATCHES:"
_HIST_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.histogram import _triton_histogram_into, _triton_masked_histogram_into

findings = []
gen = torch.Generator().manual_seed(17)

# 1. Privatized path (size <= 512, unweighted) across index & output dtypes and non-power-of-2 sizes.
for size in (3, 17, 64, 130):
    for idtype in (torch.int16, torch.int32, torch.int64):
        for odtype in (torch.int64, torch.float32):
            idx = torch.randint(0, size, (37, 5), generator=gen).to(idtype)
            out = torch.zeros(size, dtype=odtype)
            _triton_histogram_into(out, idx, size, None)
            ref = torch.bincount(idx.flatten().long(), minlength=size).to(odtype)
            if not torch.equal(out, ref):
                findings.append(f"priv size={{size}} {{idtype}}->{{odtype}} mismatch")

# 2. In-place accumulation on existing counter (non-zero initial values).
init = torch.arange(17, dtype=torch.float32)
out = init.clone()
idx = torch.randint(0, 17, (123,), generator=gen, dtype=torch.int32)
_triton_histogram_into(out, idx, 17, None)
ref = init + torch.bincount(idx.long(), minlength=17).float()
if not torch.equal(out, ref):
    findings.append("priv in-place accumulate mismatch")

# 3. Scatter path: weighted small-size AND unweighted large-size (> 512), including non-contiguous indices.
idx_w = torch.randint(0, 19, (24, 4), generator=gen, dtype=torch.int32).t()
w = torch.randint(1, 7, (4, 24), generator=gen, dtype=torch.int32)
assert not idx_w.is_contiguous()
out_w = torch.ones(19, dtype=torch.float32)
_triton_histogram_into(out_w, idx_w, 19, w)
ref_w = torch.ones(19, dtype=torch.float32)
ref_w.scatter_add_(0, idx_w.contiguous().flatten().long(), w.contiguous().flatten().float())
if not torch.equal(out_w, ref_w):
    findings.append("scatter weighted non-contiguous mismatch")

idx_big = torch.randint(0, 600, (513,), generator=gen, dtype=torch.int32)
out_big = torch.zeros(600, dtype=torch.int64)
_triton_histogram_into(out_big, idx_big, 600, None)
ref_big = torch.bincount(idx_big.long(), minlength=600)
if not torch.equal(out_big, ref_big):
    findings.append("scatter large-size mismatch")

# 4. Masked repeated histogram: privatized (<= 512) and scatter (> 512), across bool/int64/int32/uint8 masks.
for size in (5, 32, 130, 600):
    for mdtype in (torch.bool, torch.int64, torch.int32, torch.uint8):
        for odtype in (torch.float32, torch.int64):
            num_layers, num_tokens, top_k = 4, 29, 4
            idx_m = torch.randint(0, size, (num_layers * num_tokens, top_k), generator=gen, dtype=torch.int64)
            raw_mask = torch.randint(0, 2, (num_tokens,), generator=gen)
            mask_t = raw_mask.bool() if mdtype is torch.bool else raw_mask.to(mdtype)
            out_m = torch.zeros(size, dtype=odtype)
            _triton_masked_histogram_into(out_m, idx_m, mask_t, size)
            weights_ref = raw_mask.repeat(num_layers).repeat_interleave(top_k).to(odtype)
            ref_m = torch.zeros(size, dtype=odtype).scatter_add_(0, idx_m.reshape(-1), weights_ref)
            if not torch.equal(out_m, ref_m):
                findings.append(f"masked size={{size}} {{mdtype}}->{{odtype}} mismatch")

# 5. Non-contiguous indices and non-contiguous bool mask.
idx_nc = torch.randint(0, 32, (4, 3 * 11), generator=gen, dtype=torch.int32).t()
mask_nc = torch.randint(0, 2, (2, 11), generator=gen).bool()[1, ::1]
assert not idx_nc.is_contiguous()
out_nc = torch.zeros(32, dtype=torch.float32)
_triton_masked_histogram_into(out_nc, idx_nc, mask_nc, 32)
weights_nc = mask_nc.to(torch.float32).repeat(3).repeat_interleave(4)
ref_nc = torch.zeros(32, dtype=torch.float32).scatter_add_(0, idx_nc.contiguous().reshape(-1).long(), weights_nc)
if not torch.equal(out_nc, ref_nc):
    findings.append("masked non-contiguous mismatch")

print({_HIST_MARKER!r} + "|".join(findings))
"""


def test_counts_match_bincount():
    indices = torch.tensor([3, 0, 0, 7, 3, 3])
    counts = sync_free_bincount(indices, 8, dtype=torch.long)
    assert torch.equal(counts, torch.bincount(indices, minlength=8))


def test_a_multi_dimensional_selection_is_flattened():
    """Routing selections arrive as ``[T, top_k]``."""
    topk_indices = torch.tensor([[0, 1], [1, 2], [1, 1]])
    counts = sync_free_bincount(topk_indices, 4, dtype=torch.long)
    assert counts.tolist() == [1, 4, 1, 0]
    assert int(counts.sum()) == topk_indices.numel()


def test_empty_selection_yields_a_zero_histogram():
    counts = sync_free_bincount(torch.empty(0, dtype=torch.long), 3, dtype=torch.long)
    assert counts.tolist() == [0, 0, 0]


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64, torch.int16])
def test_narrow_index_dtypes_are_accepted(index_dtype):
    """DeepEP returns int32 expert ids at ``ep_size > 1``; scatter_add_ demands int64."""
    indices = torch.tensor([2, 2, 0], dtype=index_dtype)
    assert sync_free_bincount(indices, 3, dtype=torch.long).tolist() == [1, 0, 2]


@pytest.mark.parametrize("dtype", [torch.float32, torch.long])
def test_the_counter_dtype_is_the_callers(dtype):
    counts = sync_free_bincount(torch.tensor([1, 1]), 2, dtype=dtype)
    assert counts.dtype is dtype


def test_size_is_the_counter_width_not_the_max_index():
    """No host read-back of ``indices.max()``."""
    assert sync_free_bincount(torch.tensor([0]), 16, dtype=torch.long).numel() == 16


def test_accumulate_creates_on_the_first_call_and_adds_afterwards():
    counter = accumulate_bincount(None, torch.tensor([0, 1]), 3)
    assert counter.tolist() == [1.0, 1.0, 0.0]
    assert counter.dtype is torch.float32

    same = accumulate_bincount(counter, torch.tensor([1, 2]), 3)
    assert same is counter, "the accumulation must be in place — a fresh tensor per step leaks"
    assert counter.tolist() == [1.0, 2.0, 1.0]


def test_weights_count_an_occurrence_that_many_times():
    """What a token shared by several examples needs."""
    indices = torch.tensor([[0, 2], [2, 1]])
    weights = torch.tensor([[3, 3], [1, 1]])
    assert sync_free_bincount(indices, 4, weights=weights).tolist() == [3.0, 1.0, 4.0, 0.0]
    counter = accumulate_bincount(torch.ones(4), indices, 4, weights=weights)
    assert counter.tolist() == [4.0, 2.0, 5.0, 1.0]


def test_triton_histogram_kernels_match_reference_interpreted():
    assert probe_findings(_HIST_PROBE, _HIST_MARKER) == []


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int64, torch.int32, torch.uint8])
def test_masked_bincount_repeats_token_mask_across_layers(mask_dtype):
    num_layers, num_tokens, top_k, num_experts = 3, 7, 2, 8
    gen = torch.Generator().manual_seed(42)
    indices = torch.randint(0, num_experts, (num_layers * num_tokens, top_k), generator=gen)
    raw_mask = torch.tensor([1, 0, 1, 1, 0, 0, 1])
    mask = raw_mask.bool() if mask_dtype is torch.bool else raw_mask.to(mask_dtype)

    counts = sync_free_masked_bincount(indices, mask, num_experts, dtype=torch.float32)
    expected = torch.zeros(num_experts, dtype=torch.float32).scatter_add_(
        0, indices.reshape(-1), raw_mask.float().repeat(num_layers).repeat_interleave(top_k)
    )
    assert torch.equal(counts, expected)


def test_masked_bincount_handles_all_zero_mask_and_rejects_bad_shapes():
    indices = torch.tensor([[0, 1], [2, 3], [1, 2], [0, 3]])
    assert sync_free_masked_bincount(indices, torch.zeros(2, dtype=torch.long), 4).tolist() == [0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="ndim >= 2"):
        sync_free_masked_bincount(torch.tensor([0, 1]), torch.tensor([1, 1]), 4)
    with pytest.raises(ValueError, match="not a multiple"):
        sync_free_masked_bincount(indices, torch.tensor([1, 1, 1]), 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
