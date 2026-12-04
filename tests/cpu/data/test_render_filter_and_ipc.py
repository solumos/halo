#!/usr/bin/env python3
"""Parity tests for vectorized empty-conversation filtering, cached tokenizer content sigs, and fast IPC tables."""

from __future__ import annotations

import json
import os
import tempfile

import pytest
from datasets import Dataset, concatenate_datasets, load_from_disk
from tokenizers import AddedToken, Tokenizer, models

from halo.data.pipeline import map_cache_key as map_cache_key_mod
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR, _tokenizer_content_sig
from halo.data.preprocessed.preparation import _extract_fast_ipc_table, _save_dataset_dict_fast, shard_dataset
from halo.data.render_columns import filter_empty_conversations


def test_filter_empty_conversations_vectorized_list_string_null_and_selected() -> None:
    """Vectorized PyArrow empty-conversation filter handles lists, JSON strings, nulls, selections, and passthrough."""
    # 1. Passthrough when zero rows are empty (zero-copy identity return, cache key stamped).
    clean = Dataset.from_dict(
        {
            "messages": [
                [{"role": "user", "content": "a"}],
                [{"role": "user", "content": "b"}],
            ],
            "extra": [10, 20],
        }
    )
    kept_clean = filter_empty_conversations(clean, "messages", split_name="train")
    assert kept_clean is clean
    assert getattr(kept_clean, CACHE_KEY_ATTR, None) == clean._fingerprint

    # 2. List column with empty list and None dropped; selection indices honored; cache key carried.
    mixed = Dataset.from_dict(
        {
            "messages": [
                [{"role": "user", "content": "keep0"}],
                [],
                None,
                [{"role": "user", "content": "keep3"}],
                [],
                [{"role": "user", "content": "keep5"}],
            ],
            "id": [0, 1, 2, 3, 4, 5],
        }
    )
    selected = mixed.select([5, 2, 0, 1, 3])
    filtered = filter_empty_conversations(selected, "messages", split_name="train")
    assert filtered["id"] == [5, 0, 3]
    assert getattr(filtered, CACHE_KEY_ATTR, None) is not None
    assert getattr(filtered, CACHE_KEY_ATTR) != getattr(selected, CACHE_KEY_ATTR)

    # 3. JSON string column with empty string and None dropped.
    str_ds = Dataset.from_dict({"messages": ['[{"role":"user","content":"hi"}]', "", None, '[{"role":"user"}]']})
    str_filtered = filter_empty_conversations(str_ds, "messages", split_name="test")
    assert len(str_filtered) == 2
    assert str_filtered["messages"] == ['[{"role":"user","content":"hi"}]', '[{"role":"user"}]']

    # 4. All rows empty -> 0-row dataset, no crash.
    all_empty = Dataset.from_dict({"messages": [[], None]})
    assert len(filter_empty_conversations(all_empty, "messages", split_name="train")) == 0


def test_tokenizer_content_sig_caches_repeated_parses_and_invalidates_on_mutation(monkeypatch) -> None:
    """_tokenizer_content_sig caches repeated backend JSON hashes and invalidates on any backend mutation."""

    class _FastHolder:
        def __init__(self, backend):
            self.backend_tokenizer = backend

    backend = Tokenizer(models.BPE(vocab={"a": 0, "b": 1}, merges=[]))
    holder = _FastHolder(backend)

    map_cache_key_mod._backend_sig_cache.clear()
    loads_calls = 0
    real_loads = json.loads

    def _counting_loads(*args, **kwargs):
        nonlocal loads_calls
        loads_calls += 1
        return real_loads(*args, **kwargs)

    monkeypatch.setattr(map_cache_key_mod.json, "loads", _counting_loads)

    sig1 = _tokenizer_content_sig(holder)
    assert sig1 is not None
    assert loads_calls == 1

    # Second call with identical backend state hits cache without re-running json.loads.
    sig2 = _tokenizer_content_sig(holder)
    assert sig2 == sig1
    assert loads_calls == 1

    # Mutating vocab/added tokens changes raw JSON -> cache miss and new digest.
    backend.add_special_tokens([AddedToken("<|extra|>", special=True)])
    sig3 = _tokenizer_content_sig(holder)
    assert sig3 != sig1
    assert loads_calls == 2

    # Per-call padding/truncation must still produce the exact same digest as unpadded state.
    backend.enable_padding(length=16)
    backend.enable_truncation(max_length=16)
    sig4 = _tokenizer_content_sig(holder)
    assert sig4 == sig3


def test_extract_fast_ipc_table_handles_concatenation_and_selected_datasets() -> None:
    """_extract_fast_ipc_table supports ConcatenationTable and _indices datasets for parallel IPC save & sharding."""
    ds1 = Dataset.from_dict({"input_ids": [[1, 2], [3, 4, 5]], "seq_lengths": [[2], [3]]})
    ds2 = Dataset.from_dict({"input_ids": [[6], [7, 8]], "seq_lengths": [[1], [2]]})
    cat = concatenate_datasets([ds1, ds2])
    sel = cat.select([3, 1, 0])

    for ds in (cat, sel):
        tbl = _extract_fast_ipc_table(ds)
        assert tbl is not None
        assert tbl.num_rows == len(ds)
        assert tbl.column("input_ids").to_pylist() == ds["input_ids"]

    with tempfile.TemporaryDirectory(prefix="halo_ipc_test_") as tmp_dir:
        out_dir = os.path.join(tmp_dir, "saved")
        _save_dataset_dict_fast({"train": sel}, out_dir, num_workers=2)
        reloaded = load_from_disk(out_dir)["train"]
        assert reloaded["input_ids"] == sel["input_ids"]
        assert reloaded["seq_lengths"] == sel["seq_lengths"]

        shard_dir = os.path.join(tmp_dir, "sharded")
        idx = shard_dataset(sel, num_shards=2, output_dir=shard_dir, split_name="train")
        assert idx.total_examples == len(sel)
        assert len(idx.shards) == 2
        reloaded_rows = []
        for s in idx.shards:
            reloaded_rows.extend(load_from_disk(os.path.join(shard_dir, s.path))["input_ids"])
        assert reloaded_rows == sel["input_ids"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
