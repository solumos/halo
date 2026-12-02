#!/usr/bin/env python
"""The sync-free routing histogram replacing ``torch.bincount``, whose read-back costs a sync per MoE layer per
forward. Miscounts mis-slice experts silently; DeepEP hands back int32 ids."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.histogram import accumulate_bincount, sync_free_bincount
from tests.common.repo import probe_findings

_HIST_MARKER = "HISTOGRAM_TRITON_MISMATCHES:"
_HIST_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.histogram import _triton_histogram_into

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
