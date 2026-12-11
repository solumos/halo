#!/usr/bin/env python3
"""Parity tests for vectorized empty-conversation filtering, cached tokenizer content sigs, and fast IPC tables."""

from __future__ import annotations

import json
import os
import tempfile
import threading

import pyarrow as pa
import pytest
from datasets import (
    Dataset,
    DatasetDict,
    Features,
    Image,
    Json,
    Sequence,
    Value,
    concatenate_datasets,
    load_dataset,
    load_from_disk,
)
from datasets.table import InMemoryTable
from tokenizers import AddedToken, Tokenizer, models, processors

from halo.data.arrow_ipc import extract_fast_ipc_table, save_dataset_dict_fast, save_dataset_fast
from halo.data.pipeline import coordinated_map as coordinated_map_mod
from halo.data.pipeline import map_cache_key as map_cache_key_mod
from halo.data.pipeline.coordinated_map import coordinated_map_and_filter, coordinated_pack
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR, _tokenizer_content_sig
from halo.data.preprocessed.preparation import shard_dataset
from halo.data.preprocessed.shard_index import ShardIndex, ShardInfo
from halo.data.render_columns import filter_empty_conversations
from halo.data.sources import loading as loading_mod
from halo.data.sources.loading import load_dataset_from_source
from halo.data.sources.sharded_dataset import ShardedDatasetLoader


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

    # Large BPE tokenizer (>64 KiB) hits the span-stripped fast path, canonicalizes TemplateProcessing.special_tokens,
    # produces identical digests under padding/truncation, and detects vocab/merge mutations.
    big_vocab = {f"tok_{i:05d}": i for i in range(4500)}
    big_vocab["<|bos|>"] = 4500
    big_vocab["<|eos|>"] = 4501
    big_vocab["tok_00000tok_00001"] = 4502
    big_vocab["tok_00002tok_00003"] = 4503
    big_merges = [("tok_00000", "tok_00001"), ("tok_00002", "tok_00003")]
    big_backend = Tokenizer(models.BPE(vocab=big_vocab, merges=big_merges))
    big_backend.post_processor = processors.TemplateProcessing(
        single="<|bos|> $A <|eos|>",
        special_tokens=[("<|bos|>", 4500), ("<|eos|>", 4501)],
    )
    big_raw = big_backend.to_str().encode()
    assert len(big_raw) >= map_cache_key_mod._FAST_STRIP_MIN_BYTES
    assert map_cache_key_mod._strip_bpe_vocab_merges_spans(big_raw) is not None
    # Trailing top-level keys after "model" (e.g. ending with `]}}`) must not be absorbed into merges_md5.
    assert map_cache_key_mod._strip_bpe_vocab_merges_spans(big_raw[:-2] + b'},"trailing":{"k":[]}}') is None
    big_holder = _FastHolder(big_backend)
    map_cache_key_mod._backend_sig_cache.clear()
    big_sig1 = _tokenizer_content_sig(big_holder)
    big_backend.enable_padding(length=32)
    big_backend.enable_truncation(max_length=32)
    big_sig2 = _tokenizer_content_sig(big_holder)
    assert big_sig1 is not None and big_sig2 == big_sig1
    big_backend.add_tokens(["brand_new_token_xyz"])
    big_sig3 = _tokenizer_content_sig(big_holder)
    assert big_sig3 is not None and big_sig3 != big_sig1


def test_extract_fast_ipc_table_handles_concatenation_and_selected_datasets() -> None:
    """_extract_fast_ipc_table supports ConcatenationTable and _indices datasets for parallel IPC save & sharding."""
    ds1 = Dataset.from_dict({"input_ids": [[1, 2], [3, 4, 5]], "seq_lengths": [[2], [3]]})
    ds2 = Dataset.from_dict({"input_ids": [[6], [7, 8]], "seq_lengths": [[1], [2]]})
    cat = concatenate_datasets([ds1, ds2])
    sel = cat.select([3, 1, 0])

    for ds in (cat, sel):
        tbl = extract_fast_ipc_table(ds)
        assert tbl is not None
        assert tbl.num_rows == len(ds)
        assert tbl.column("input_ids").to_pylist() == ds["input_ids"]

    with tempfile.TemporaryDirectory(prefix="halo_ipc_test_") as tmp_dir:
        out_dir = os.path.join(tmp_dir, "saved")
        save_dataset_dict_fast({"train": sel}, out_dir, num_workers=2)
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

        # VLM-style binary blobs and 2D primitive lists also round-trip through parallel Arrow IPC.
        vlm_feats = Features(
            {
                "input_ids": Sequence(Value("int64")),
                "pixel_values": Value("binary"),
                "image_grid_thw": Sequence(Sequence(Value("int64"))),
            }
        )
        vlm_ds = Dataset.from_dict(
            {
                "input_ids": [[1, 2, 3], [4, 5]],
                "pixel_values": [b"\x01\x02\x03\x04", b""],
                "image_grid_thw": [[[1, 2, 2], [1, 4, 4]], []],
            },
            features=vlm_feats,
        )
        assert extract_fast_ipc_table(vlm_ds) is not None
        vlm_dir = os.path.join(tmp_dir, "vlm_saved")
        save_dataset_fast(vlm_ds, vlm_dir, num_workers=2)
        vlm_reloaded = load_from_disk(vlm_dir)
        assert vlm_reloaded["input_ids"] == vlm_ds["input_ids"]
        assert vlm_reloaded["pixel_values"] == vlm_ds["pixel_values"]
        assert vlm_reloaded["image_grid_thw"] == vlm_ds["image_grid_thw"]

        # Conversational list<struct> and all-null columns round-trip through parallel Arrow IPC.
        chat_ds = Dataset.from_dict(
            {
                "messages": [
                    [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
                    [{"role": "user", "content": "bye"}],
                ],
                "null_col": [None, None],
            },
            features=Features(
                {
                    "messages": [{"role": Value("string"), "content": Value("string")}],
                    "null_col": Value("null"),
                }
            ),
        )
        assert extract_fast_ipc_table(chat_ds) is not None
        chat_dir = os.path.join(tmp_dir, "chat_saved")
        save_dataset_fast(chat_ds, chat_dir, num_workers=2)
        chat_reloaded = load_from_disk(chat_dir)
        assert chat_reloaded["messages"] == chat_ds["messages"]
        assert chat_reloaded["null_col"] == [None, None]

        # HF Image() (top-level or nested inside a struct) and Json() must be rejected.
        img_ds = Dataset.from_dict({"img": [None]}, features=Features({"img": Image()}))
        assert extract_fast_ipc_table(img_ds) is None
        nested_img_ds = Dataset.from_dict(
            {"items": [[{"img": None}]]}, features=Features({"items": [{"img": Image()}]})
        )
        assert extract_fast_ipc_table(nested_img_ds) is None
        json_ds = Dataset.from_dict({"payload": ['{"a": 1}']}, features=Features({"payload": Json()}))
        assert extract_fast_ipc_table(json_ds) is None


def test_coordinated_map_and_filter_vectorizes_rejection_filter_bit_for_bit(tmp_path, monkeypatch) -> None:
    """Vectorized rejection filter matches is_valid_example across masks, nulls, slices, DatasetDict & zero disk I/O."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    raw = Dataset.from_dict(
        {
            "row_id": [0, 1, 2, 3, 4, 5, 6, 7],
            "ids": [[1, 2], [], None, [3, 4], [5, 6], [7], [8, 9], [10]],
            "mask": [[1, 1], [1], [1], [0, 0], [0, 1], None, [0, 0], [1]],
        }
    )
    # Build a DatasetDict including a sliced chunk (offset > 0) and a clean split (0 dropped).
    sliced = Dataset(raw.data.slice(1, 6))
    clean = Dataset.from_dict({"row_id": [10, 11], "ids": [[1], [2, 3]], "mask": [[1], [1, 1]]})
    ds_dict = DatasetDict({"train": sliced, "test": clean})

    def _pass_through(row):
        return {"row_id": row["row_id"], "input_ids": row["ids"], "attention_mask": row["mask"]}

    # Force legacy coordinated_filter reference first via monkeypatching is_valid_example wrapper.
    real_valid = coordinated_map_mod.is_valid_example
    with monkeypatch.context() as mp:
        mp.setattr(
            coordinated_map_mod,
            "is_valid_example",
            lambda row, filter_field="input_ids": real_valid(row, filter_field),
        )
        ref = coordinated_map_and_filter(ds_dict, _pass_through, remove_columns=["ids", "mask"], num_proc=1)

    # Fast path must NOT call Dataset.filter and must write zero extra .arrow files on cache reuse.
    cache_before = set(os.listdir(tmp_path / "cache"))
    with monkeypatch.context() as mp:
        mp.setattr(
            Dataset, "filter", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast path must bypass filter()"))
        )
        got = coordinated_map_and_filter(ds_dict, _pass_through, remove_columns=["ids", "mask"], num_proc=1)
    cache_after = set(os.listdir(tmp_path / "cache"))

    assert cache_after == cache_before
    assert got["train"]["row_id"] == ref["train"]["row_id"] == [4, 5]
    assert got["test"]["row_id"] == ref["test"]["row_id"] == [10, 11]

    # Also verify a multi-chunk Arrow table with null elements inside attention_mask and _indices selection.
    t1 = pa.table({"input_ids": [[1, 2], [3]], "attention_mask": [[None, 0], [None, 1]]})
    t2 = pa.table({"input_ids": [[4, 5], []], "attention_mask": [None, [1]]})
    chunked_ds = Dataset(InMemoryTable(pa.concat_tables([t1, t2]))).select([3, 2, 1, 0], keep_in_memory=True)
    got_chunked = coordinated_map_mod._filter_valid_split_fast(chunked_ds, "input_ids")
    assert got_chunked["input_ids"] == [[4, 5], [3]]

    # Parity across large_list, uint64 (> 2**53), negative int mask, bool mask, list<string>, missing field & all-drop.
    edge_tbl = pa.table(
        {
            "input_ids": pa.array([[1], [2], [3], [4], []], type=pa.large_list(pa.int64())),
            "attention_mask": pa.array(
                [[0, 1 << 55], [0, 0], None, [1], [1]],
                type=pa.large_list(pa.uint64()),
            ),
        }
    )
    edge_ds = Dataset(InMemoryTable(edge_tbl))
    assert coordinated_map_mod._filter_valid_split_fast(edge_ds, "input_ids")["input_ids"] == [[1], [3], [4]]

    neg_bool_tbl = pa.table(
        {
            "ids": pa.array([["  "], [""], []], type=pa.list_(pa.string())),
            "attention_mask": pa.array([[False, True], [None, False], [True]], type=pa.list_(pa.bool_())),
        }
    )
    neg_bool_ds = Dataset(InMemoryTable(neg_bool_tbl))
    assert coordinated_map_mod._filter_valid_split_fast(neg_bool_ds, "ids")["ids"] == [["  "]]

    neg_int_ds = Dataset.from_dict({"input_ids": [[1], [2]], "attention_mask": [[-1, 0], [0, 0]]})
    assert coordinated_map_mod._filter_valid_split_fast(neg_int_ds, "input_ids")["input_ids"] == [[1]]
    assert len(coordinated_map_mod._filter_valid_split_fast(neg_int_ds, "missing_col")) == 0

    # Non-vectorizable string filter_field falls back to coordinated_filter and drops blank strings.
    str_raw = Dataset.from_dict({"prompt": ["hello", "   ", "world"]})
    str_got = coordinated_map_and_filter(str_raw, lambda r: r, filter_field="prompt", num_proc=1)
    assert str_got["prompt"] == ["hello", "world"]

    # Chained coordinated_map_and_filter -> coordinated_pack writes a filename-safe cache file (no '|' or ':').
    packable = got["train"].remove_columns("row_id").select([0, 1], keep_in_memory=True)
    packed = coordinated_pack(packable, seq_length=8, strategy="bfd", num_proc=1)
    assert len(packed) > 0
    for fname in os.listdir(tmp_path / "cache"):
        assert "|" not in fname and ":" not in fname, f"unsafe cache filename: {fname}"


def test_direct_local_arrow_and_jsonl_loading_and_parallel_s3_shards(tmp_path, monkeypatch) -> None:
    """Local .arrow/.jsonl bypass HF load_dataset cache copy (preserving mtime fingerprint); S3 shards fan out."""
    # 1. Local .arrow IPC stream loads zero-copy via MemoryMappedTable without calling load_dataset.
    arrow_path = tmp_path / "sample.arrow"
    tbl = pa.table({"text": ["alpha", "beta", "gamma"], "score": [1, 2, 3]})
    with pa.OSFile(str(arrow_path), "wb") as sink, pa.ipc.new_stream(sink, tbl.schema) as writer:
        writer.write_table(tbl)

    with monkeypatch.context() as mp:
        mp.setattr(
            loading_mod,
            "load_dataset",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("local .arrow must bypass load_dataset()")),
        )
        loaded_arrow = load_dataset_from_source(str(arrow_path))
        loaded_arrow_proj = load_dataset_from_source(str(arrow_path), columns=["text"])
    assert loaded_arrow["train"]["text"] == ["alpha", "beta", "gamma"]
    assert loaded_arrow["train"]["score"] == [1, 2, 3]
    assert loaded_arrow_proj["train"].column_names == ["text"]
    assert loaded_arrow_proj["train"]["text"] == ["alpha", "beta", "gamma"]

    # 2. Local .jsonl loads directly via PyArrow with column projection, nested parity & mtime fingerprint.
    jsonl_path = tmp_path / "sample.jsonl"
    jsonl_path.write_text(
        '{"text": "one", "extra": 10, "meta": {"k": 1.5}}\n\n{"text": "two", "extra": 20, "meta": {"k": 2}}\n',
        encoding="utf-8",
    )
    ref_jsonl = load_dataset("json", data_files=str(jsonl_path), keep_in_memory=True)
    with monkeypatch.context() as mp:
        mp.setattr(
            loading_mod,
            "load_dataset",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("local .jsonl must bypass load_dataset()")),
        )
        mp.setattr(loading_mod, "_DEFAULT_LOAD_DATASET", loading_mod.load_dataset)
        loaded_j_full = load_dataset_from_source(str(jsonl_path))
        loaded_j1 = load_dataset_from_source(str(jsonl_path), columns=["text"])
    assert loaded_j_full["train"].to_dict() == ref_jsonl["train"].to_dict()
    assert loaded_j1["train"].column_names == ["text"]
    assert loaded_j1["train"]["text"] == ["one", "two"]

    stat = os.stat(jsonl_path)
    os.utime(jsonl_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    loaded_j2 = load_dataset_from_source(str(jsonl_path), columns=["text"])
    assert loaded_j2["train"]._fingerprint != loaded_j1["train"]._fingerprint

    # JSON array (.json) and temporal ISO-8601 (.jsonl) fall back cleanly to load_dataset.
    json_arr = tmp_path / "arr.json"
    json_arr.write_text('[{"text": "a"}, {"text": "b"}]', encoding="utf-8")
    assert load_dataset_from_source(str(json_arr))["train"]["text"] == ["a", "b"]

    iso_jsonl = tmp_path / "dates.jsonl"
    iso_jsonl.write_text('{"created": "2026-01-01T00:00:00Z", "text": "a"}\n', encoding="utf-8")
    assert loading_mod._load_local_jsonl(str(iso_jsonl)) is None

    # 3. Parallel S3 shard loading initializes shard 0 first, runs shards 1..N concurrently, preserves order & fails fast.
    loader = ShardedDatasetLoader.__new__(ShardedDatasetLoader)
    loader.dataset_path = "s3://bucket/prefix"
    loader.dp_rank = 0
    loader.dp_size = 1
    loader.source_type = "s3"
    loader.bucket = "bucket"
    loader.key = "prefix"
    loader._s3_client = None
    loader._s3_fingerprint_unavailable = False
    shards = [ShardInfo(id=i, path=f"train/shard_{i:05d}", num_examples=2, byte_size=10) for i in range(6)]
    loader._shard_indices = {"train": ShardIndex(split="train", num_shards=6, total_examples=12, shards=shards)}

    order_seen: list[int] = []
    first_done = False
    # Barrier of 2 proves at least 2 shards execute concurrently (a sequential loop would deadlock/timeout).
    fanout_barrier = threading.Barrier(2, timeout=5.0)
    entered_barrier = 0
    barrier_lock = threading.Lock()

    def _fake_load_shard(shard: ShardInfo) -> Dataset:
        nonlocal first_done, entered_barrier
        if shard.id == 0:
            order_seen.append(0)
            first_done = True
        else:
            assert first_done, "shard 0 must complete before parallel fan-out"
            with barrier_lock:
                should_wait = entered_barrier < 2
                if should_wait:
                    entered_barrier += 1
            if should_wait:
                fanout_barrier.wait()
            order_seen.append(shard.id)
        return Dataset.from_dict({"shard_id": [shard.id, shard.id]})

    loader._load_shard = _fake_load_shard
    combined = loader.load_split("train")
    assert combined["shard_id"] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert order_seen[0] == 0 and sorted(order_seen) == [0, 1, 2, 3, 4, 5]

    # Exception in a fan-out worker propagates cleanly.
    def _failing_shard(shard: ShardInfo) -> Dataset:
        if shard.id == 3:
            raise RuntimeError("boom shard 3")
        return Dataset.from_dict({"shard_id": [shard.id]})

    loader._load_shard = _failing_shard
    with pytest.raises(RuntimeError, match="boom shard 3"):
        loader.load_split("train")


def test_filter_empty_conversations_falls_back_on_json_feature():
    """Arrow-string ``Json()`` columns encode ``[]`` and ``None`` as non-empty JSON text; fast path must fall back."""
    ds = Dataset.from_dict(
        {"messages": [[{"role": "user", "content": "hi"}], [], None, [{"role": "user", "content": "ok"}]]},
        features=Features({"messages": Json()}),
    )
    filtered = filter_empty_conversations(ds, "messages", "train")
    assert len(filtered) == 2
    assert [row["messages"][0]["content"] for row in filtered] == ["hi", "ok"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
