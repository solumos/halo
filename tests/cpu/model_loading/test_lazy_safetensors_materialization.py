#!/usr/bin/env python
"""Shard-grouped rank-staggered loading in ``halo/model_loading/lazy_safetensors/materialization.py``."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from halo.model_loading.lazy_safetensors.materialization import (
    SafetensorsWeightLoader,
    WeightAction,
    WeightPlan,
    _rotated_shard_order,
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
