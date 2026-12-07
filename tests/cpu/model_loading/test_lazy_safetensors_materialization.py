#!/usr/bin/env python
"""Shard-grouped rank-staggered loading in ``halo/model_loading/lazy_safetensors/materialization.py``."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from halo.model_loading.lazy_safetensors import materialization
from halo.model_loading.lazy_safetensors.materialization import (
    SafetensorsWeightLoader,
    WeightAction,
    WeightPlan,
    _pread_into_buffer,
    _rotated_shard_order,
    _shard_header_meta,
    _shard_key_spans,
    _shard_readahead_ranges,
)


def test_rotated_shard_order_staggers_by_local_rank(monkeypatch):
    shards = ["model-00003.safetensors", "model-00001.safetensors", "model-00002.safetensors"]
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert _rotated_shard_order(shards) == [
        "model-00001.safetensors",
        "model-00002.safetensors",
        "model-00003.safetensors",
    ]
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert _rotated_shard_order(shards) == [
        "model-00002.safetensors",
        "model-00003.safetensors",
        "model-00001.safetensors",
    ]
    monkeypatch.setenv("LOCAL_RANK", "4")
    assert _rotated_shard_order(shards) == [
        "model-00002.safetensors",
        "model-00003.safetensors",
        "model-00001.safetensors",
    ]
    monkeypatch.setenv("LOCAL_RANK", "not-an-int")
    assert _rotated_shard_order(shards) == [
        "model-00001.safetensors",
        "model-00002.safetensors",
        "model-00003.safetensors",
    ]
    # With LOCAL_WORLD_SIZE set and more shards than local ranks, space ranks maximally apart.
    many = [f"model-{i:05d}.safetensors" for i in range(8)]
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert _rotated_shard_order(many)[0] == "model-00002.safetensors"
    monkeypatch.setenv("LOCAL_RANK", "3")
    assert _rotated_shard_order(many)[0] == "model-00006.safetensors"


def test_loader_streams_by_rotated_shard_and_preserves_values(tmp_path, monkeypatch):
    torch.manual_seed(0)
    w0 = torch.randn(4, 4, dtype=torch.bfloat16)
    w1 = torch.randn(4, 4, dtype=torch.bfloat16)
    save_file({"a.weight": w0}, str(tmp_path / "shard-00001.safetensors"))
    save_file({"b.weight": w1}, str(tmp_path / "shard-00002.safetensors"))

    class _Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4, bias=False, device="meta")
            self.b = nn.Linear(4, 4, bias=False, device="meta")

    model = _Tiny()
    plans = [
        WeightPlan(WeightAction.REPLICATE, "shard-00001.safetensors", "a.weight", "a.weight"),
        WeightPlan(WeightAction.REPLICATE, "shard-00002.safetensors", "b.weight", "b.weight"),
    ]
    weight_map = {"a.weight": "shard-00001.safetensors", "b.weight": "shard-00002.safetensors"}
    monkeypatch.setenv("LOCAL_RANK", "1")
    loader = SafetensorsWeightLoader(str(tmp_path), weight_map, device="cpu")
    read_order: list[str] = []
    orig_read = loader._read

    def _recording_read(disk_key: str, plan: WeightPlan) -> torch.Tensor:
        read_order.append(disk_key)
        return orig_read(disk_key, plan)

    monkeypatch.setattr(loader, "_read", _recording_read)
    loader.load_into_model(model, plans, dtype=torch.bfloat16)
    assert read_order == ["b.weight", "a.weight"]
    assert torch.equal(model.a.weight.detach(), w0)
    assert torch.equal(model.b.weight.detach(), w1)


def test_slice_exact_readahead_advises_only_local_expert_bytes(tmp_path, monkeypatch):
    """For dim-0 ``EXPERT_SHARD`` plans, ``advise_willneed`` receives only this rank's exact byte slice instead of
    the full expert bank."""
    shard_path = tmp_path / "experts.safetensors"
    # 8 experts x 1024 x 64 bf16 = 1,048,576 bytes total -> 131,072 bytes per expert.
    bank = torch.zeros(8, 1024, 64, dtype=torch.bfloat16)
    save_file({"experts.gate_up_proj": bank}, str(shard_path))

    data_start, spans = _shard_key_spans(str(shard_path))
    assert data_start > 8
    start, end = spans["experts.gate_up_proj"]
    assert end - start == bank.numel() * bank.element_size()

    # Rank 3 owns experts [6, 8) out of 8 -> exactly 1/4 of the tensor starting at expert 6.
    plan = WeightPlan(
        WeightAction.EXPERT_SHARD,
        "experts.safetensors",
        "experts.gate_up_proj",
        "experts.gate_up_proj",
        shard_dim=0,
        shard_start=6,
        shard_end=8,
        shard_total=8,
    )
    ranges = _shard_readahead_ranges(data_start, spans, [plan])
    per_expert = (end - start) // 8
    assert ranges == [(data_start + start + 6 * per_expert, 2 * per_expert)]

    # End-to-end loader passes those exact ranges to advise_willneed without re-reading the header.
    seen_advises: list[tuple[str, list[tuple[int, int]] | None]] = []
    monkeypatch.setattr(
        materialization, "advise_willneed", lambda path, ranges=None: seen_advises.append((path, ranges))
    )

    class _BankModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.Module()
            self.experts.gate_up_proj = nn.Parameter(torch.empty(2, 1024, 64, dtype=torch.bfloat16, device="meta"))

    model = _BankModel()
    loader = SafetensorsWeightLoader(str(tmp_path), {"experts.gate_up_proj": "experts.safetensors"}, device="cpu")
    loader.load_into_model(model, [plan], dtype=torch.bfloat16)
    assert seen_advises == [(str(shard_path), ranges)]


def test_pread_header_meta_and_direct_slice_reading(tmp_path, monkeypatch):
    """``_shard_header_meta`` + ``_pread_into_buffer`` read exact bytes (single- and multi-threaded) and match
    safetensors slice values bit-for-bit."""
    torch.manual_seed(7)
    bank = torch.randn(8, 32, 64, dtype=torch.bfloat16)
    shard_path = tmp_path / "bank.safetensors"
    save_file({"experts.w": bank}, str(shard_path))

    fd = os.open(str(shard_path), os.O_RDONLY)
    try:
        data_start, meta_map = _shard_header_meta(str(shard_path), fd=fd)
        dtype_str, shape, start_byte, end_byte = meta_map["experts.w"]
        assert dtype_str == "BF16"
        assert shape == (8, 32, 64)
        total_bytes = end_byte - start_byte
        per_expert = total_bytes // 8
        file_off = data_start + start_byte + 2 * per_expert
        # Single-threaded path (below threshold).
        buf_st = torch.empty(3 * per_expert, dtype=torch.uint8)
        _pread_into_buffer(fd, buf_st, file_off, None, 1)
        assert torch.equal(buf_st.view(torch.bfloat16).reshape(3, 32, 64), bank[2:5])
        # Multi-threaded striped path (above threshold).
        monkeypatch.setattr(materialization, "_PARALLEL_STAGE_MIN_BYTES", 1024)
        buf_mt = torch.empty(3 * per_expert, dtype=torch.uint8)
        with ThreadPoolExecutor(max_workers=3) as pool:
            _pread_into_buffer(fd, buf_mt, file_off, pool, 3)
        assert torch.equal(buf_mt.view(torch.bfloat16).reshape(3, 32, 64), bank[2:5])
    finally:
        os.close(fd)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
