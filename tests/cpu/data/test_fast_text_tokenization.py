#!/usr/bin/env python3
"""Bit-exact parity and edge cases for fast raw-text tokenization, fused packing, and direct Parquet loading."""

import random
from typing import get_args

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from datasets import Dataset, DatasetDict, load_from_disk
from datasets.table import InMemoryTable
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.arrow_ipc import save_dataset_dict_fast, write_arrow_ipc_split
from halo.data.completion_spans import PADDED_SPAN_POLICY, mask_batch_to_completion_spans, resolve_span_bounds
from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_chat_row_processor, build_text_row_processor
from halo.data.preprocessed import preparation as preparation_module
from halo.data.preprocessed import text_tokenization as text_tokenization_module
from halo.data.preprocessed.bpe_encoder import _SUPPORTED_REGEX_MODES, build_native_bpe_encoder
from halo.data.preprocessed.metadata import PreprocessingConfig, _PackingStrategy, load_preprocessed_metadata
from halo.data.preprocessed.preparation import (
    direct_ipc_bake_context,
    preprocess_dataset,
    shard_dataset,
)
from halo.data.preprocessed.text_tokenization import (
    _MIN_FORK_ROWS,
    can_fuse_text_pack,
    tokenize_and_pack_text_dataset,
    tokenize_text_dataset,
)
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import loading as loading_module
from halo.data.turn_markers import tokenize_response_template

WORDS = ["alpha", "beta", "gamma", "delta", "kappa", "lambda", "sigma", "omega", "theta", "zeta", "rho", "tau"]
EOS = "<eos>"
# Spans multiple 1,000-row packing chunks and exceeds _MIN_FORK_ROWS so COW-fork workers execute.
FORK_ROWS = _MIN_FORK_ROWS + 455
MAX_LENGTH = 32


def _make_texts(count: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.choice(WORDS) for _ in range(rng.randrange(1, 28))) for _ in range(count)]


@pytest.fixture(scope="module")
def bpe_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=260, special_tokens=[EOS, "<pad>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    backend.train_from_iterator(_make_texts(64), trainer)
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS, pad_token="<pad>")


def _reference_ids(
    texts: list[str | None],
    tokenizer: PreTrainedTokenizerFast,
    *,
    max_length: int,
    append_eos: bool,
    truncate: bool,
) -> list[list[int]]:
    processor = build_text_row_processor(
        tokenizer=tokenizer, max_length=max_length, text_field="text", append_eos=append_eos, truncate=truncate
    )
    expected = []
    for text in texts:
        out = processor({"text": text})
        if out["attention_mask"] != [0]:
            expected.append(out["input_ids"])
    return expected


@pytest.mark.parametrize("pack_sequences", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("append_eos", [True, False], ids=["eos", "no-eos"])
def test_text_tokenization_matches_row_processor_with_empty_and_null_rows(bpe_tokenizer, pack_sequences, append_eos):
    texts: list[str | None] = _make_texts(96, seed=7)
    texts[0] = ""
    texts[17] = None
    texts[53] = ""
    dataset = Dataset.from_dict({"text": texts, "extra": list(range(len(texts)))})
    config = PreprocessingConfig(
        model_name_or_path="tiny/bpe",
        mode="text",
        max_length=MAX_LENGTH,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        num_proc=1,
    )

    tokenized = tokenize_dataset(dataset, bpe_tokenizer, config)
    expected = _reference_ids(
        texts, bpe_tokenizer, max_length=MAX_LENGTH, append_eos=append_eos, truncate=not pack_sequences
    )

    assert tokenized["input_ids"] == expected
    assert "extra" not in tokenized.column_names
    assert ("attention_mask" in tokenized.column_names) != pack_sequences
    if not pack_sequences:
        assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]


def test_text_tokenization_honors_dataset_selection_indices(bpe_tokenizer):
    texts = _make_texts(64, seed=11)
    selected = Dataset.from_dict({"text": texts}).select([50, 3, 19, 0, 63])
    config = PreprocessingConfig(
        model_name_or_path="tiny/bpe", mode="text", max_length=MAX_LENGTH, pack_sequences=False, num_proc=1
    )

    tokenized = tokenize_dataset(selected, bpe_tokenizer, config)
    expected = _reference_ids(
        [texts[i] for i in (50, 3, 19, 0, 63)], bpe_tokenizer, max_length=MAX_LENGTH, append_eos=True, truncate=True
    )
    assert tokenized["input_ids"] == expected


@pytest.mark.parametrize("use_scratch", [False, True], ids=["osfile", "scratch-mmap"])
def test_fork_workers_match_single_process_tokenization_bit_for_bit(bpe_tokenizer, tmp_path, use_scratch):
    texts: list[str | None] = _make_texts(FORK_ROWS, seed=21)
    texts[10] = ""
    texts[1001] = None
    texts[2005] = ""
    dataset = Dataset.from_dict({"text": texts})
    cfg_single = PreprocessingConfig(
        model_name_or_path="tiny/bpe", mode="text", max_length=MAX_LENGTH, pack_sequences=True, num_proc=1
    )
    cfg_fork = PreprocessingConfig(
        model_name_or_path="tiny/bpe", mode="text", max_length=MAX_LENGTH, pack_sequences=True, num_proc=4
    )

    single = tokenize_text_dataset(dataset, bpe_tokenizer, cfg_single)
    if use_scratch:
        with scratch_dataset_maps(str(tmp_path / "scratch")):
            forked = tokenize_text_dataset(dataset, bpe_tokenizer, cfg_fork)
            forked_ids = forked["input_ids"]
    else:
        forked = tokenize_text_dataset(dataset, bpe_tokenizer, cfg_fork)
        forked_ids = forked["input_ids"]

    assert forked_ids == single["input_ids"]
    assert len(forked_ids) == FORK_ROWS - 3


@pytest.mark.parametrize("strategy", get_args(_PackingStrategy))
def test_fused_tokenize_and_pack_matches_separate_stages_across_workers(
    bpe_tokenizer, tmp_path, monkeypatch, strategy
):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"cache-{strategy}"))
    texts: list[str | None] = _make_texts(FORK_ROWS, seed=33)
    texts[5] = ""
    texts[999] = None
    texts[1500] = ""
    dataset = Dataset.from_dict({"text": texts})

    config = PreprocessingConfig(
        model_name_or_path="tiny/bpe",
        mode="text",
        max_length=MAX_LENGTH,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=4,
    )
    assert can_fuse_text_pack(config, bpe_tokenizer)

    tokenized_only = tokenize_text_dataset(dataset, bpe_tokenizer, config)
    separate = coordinated_pack(tokenized_only, seq_length=MAX_LENGTH, strategy=strategy, num_proc=1)

    with scratch_dataset_maps(str(tmp_path / f"scratch-{strategy}")):
        fused = tokenize_and_pack_text_dataset(dataset, bpe_tokenizer, config)
        fused_ids = fused["input_ids"]
        fused_lengths = fused["seq_lengths"]

    assert fused_ids == separate["input_ids"]
    assert fused_lengths == separate["seq_lengths"]

    # preprocess_dataset routes packed text splits through the fused path end to end.
    baked = preprocess_dataset(dataset, bpe_tokenizer, config)["train"]
    assert baked["input_ids"] == separate["input_ids"]
    assert baked["seq_lengths"] == separate["seq_lengths"]
    assert "attention_mask" not in baked.column_names


def test_fast_text_tokenization_preserves_backend_padding_and_truncation(bpe_tokenizer):
    backend = bpe_tokenizer.backend_tokenizer
    backend.enable_padding(length=16, pad_id=0, pad_token="<pad>")
    backend.enable_truncation(max_length=8)
    try:
        dataset = Dataset.from_dict({"text": _make_texts(12, seed=5)})
        config = PreprocessingConfig(
            model_name_or_path="tiny/bpe", mode="text", max_length=64, pack_sequences=True, num_proc=1
        )
        tokenized = tokenize_text_dataset(dataset, bpe_tokenizer, config)
        assert any(len(ids) > 8 for ids in tokenized["input_ids"]), "backend truncation leaked into text bake"
        assert backend.padding is not None and backend.padding["length"] == 16
        assert backend.truncation is not None and backend.truncation["max_length"] == 8
    finally:
        backend.no_padding()
        backend.no_truncation()


def test_local_parquet_fast_path_and_ram_fallback(tmp_path, monkeypatch):
    path = tmp_path / "sample.parquet"
    table = pa.table({"id": ["a", "b", "c"], "text": ["hello", "world", "halo"]})
    pq.write_table(table, path)

    loaded = loading_module.load_dataset_from_source(str(path))
    assert loaded["train"]["text"] == ["hello", "world", "halo"]
    assert loaded["train"]._fingerprint

    # When available RAM is below the threshold, _load_local_parquet returns None and load_dataset handles it.
    monkeypatch.setattr(loading_module, "available_host_ram_bytes", lambda: 1)
    assert loading_module._load_local_parquet(str(path)) is None
    fallback = loading_module.load_dataset_from_source(str(path))
    assert fallback["train"]["text"] == ["hello", "world", "halo"]


def test_fast_arrow_ipc_writer_matches_hf_save_to_disk(tmp_path) -> None:
    """Parallel Arrow IPC writer round-trips identically through load_from_disk across single and multi-file shards."""
    chunks_ids = [
        pa.array([[i * 10 + j for j in range(5)] for i in range(b * 20, (b + 1) * 20)], type=pa.list_(pa.int32()))
        for b in range(8)
    ]
    chunks_lens = [pa.array([[5] for _ in range(20)], type=pa.list_(pa.int32())) for _ in range(8)]
    table = pa.Table.from_arrays(
        [pa.chunked_array(chunks_ids), pa.chunked_array(chunks_lens)],
        names=["input_ids", "seq_lengths"],
    )
    ds = Dataset(InMemoryTable(table))

    ref_dir = tmp_path / "ref"
    fast_dir = tmp_path / "fast"
    multi_dir = tmp_path / "multi"
    DatasetDict({"train": ds}).save_to_disk(str(ref_dir))
    save_dataset_dict_fast({"train": ds}, str(fast_dir), num_workers=4)
    write_arrow_ipc_split(table, ds, str(multi_dir), num_workers=4, min_shard_bytes=0)

    ref_loaded = load_from_disk(str(ref_dir))["train"]
    fast_loaded = load_from_disk(str(fast_dir))["train"]
    multi_loaded = load_from_disk(str(multi_dir))

    assert len(list(multi_dir.glob("data-*.arrow"))) == 4
    for loaded in (fast_loaded, multi_loaded):
        assert loaded.features == ref_loaded.features
        assert loaded["input_ids"] == ref_loaded["input_ids"]
        assert loaded["seq_lengths"] == ref_loaded["seq_lengths"]
        assert loaded._fingerprint == ref_loaded._fingerprint

    # Sharded save round-trips disjointly with distinct shard fingerprints.
    sharded_dir = tmp_path / "sharded"
    idx = shard_dataset(ds, num_shards=4, output_dir=str(sharded_dir), split_name="train")
    assert idx.num_shards == 4
    rebuilt = []
    fps = set()
    for shard in idx.shards:
        s_ds = load_from_disk(str(sharded_dir / shard.path))
        rebuilt.extend(s_ds["input_ids"])
        fps.add(s_ds._fingerprint)
    assert rebuilt == ref_loaded["input_ids"]
    assert len(fps) == 4


def test_fused_batched_chat_tokenization_matches_single_row_and_tensor_mask(bpe_tokenizer, tmp_path) -> None:
    """Fused batched --mode chat matches build_chat_row_processor + tensor mask_batch_to_completion_spans."""
    bpe_tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}"
        "{% if m['role'] == 'assistant' %}<eos>{% else %}\n{% endif %}{% endfor %}"
    )
    eos_ids = frozenset({bpe_tokenizer.eos_token_id})
    marker = "assistant: "
    # Include short kept rows, multi-turn rows, and over-max_length rows that must be dropped.
    conversations = [
        [
            {"role": "user", "content": f"alpha beta {i}"},
            {"role": "assistant", "content": f"gamma delta {i}"},
        ]
        for i in range(25)
    ]
    conversations.insert(0, [{"role": "user", "content": "alpha " * 60}, {"role": "assistant", "content": "beta"}])
    conversations.insert(10, [{"role": "user", "content": "gamma " * 60}, {"role": "assistant", "content": "delta"}])
    dataset = Dataset.from_dict({"messages": conversations})

    cfg = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="chat",
        conversation_field="messages",
        max_length=64,
        train_on_completions_only=True,
        assistant_message_template=marker,
        pack_sequences=False,
        num_proc=2,
    )
    with scratch_dataset_maps(str(tmp_path / "chat_cache")):
        got = tokenize_dataset(dataset, bpe_tokenizer, cfg, split_name="train", eos_token_ids=eos_ids)

    row_fn = build_chat_row_processor(
        tokenizer=bpe_tokenizer,
        max_length=cfg.max_length,
        conversation_field="messages",
        eos_token_ids=eos_ids,
    )
    resp_ids = tokenize_response_template(marker, bpe_tokenizer)
    bounds = resolve_span_bounds(bpe_tokenizer, marker, eos_ids)
    expected_ids = []
    expected_labels = []
    for conv in conversations:
        row = row_fn({"messages": conv})
        if not is_valid_example(row):
            continue
        ids = row["input_ids"]
        expected_ids.append(ids)
        t_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
        masked = mask_batch_to_completion_spans(
            {"input_ids": t_ids, "labels": t_ids.clone()},
            resp_ids,
            eos_ids,
            train_on_last_assistant_only=False,
            response_prompt_template=marker,
            tokenizer=bpe_tokenizer,
            span_policy=PADDED_SPAN_POLICY,
            span_bounds=bounds,
        )
        expected_labels.append(masked["labels"][0].tolist())

    assert len(got) == 25
    assert got["input_ids"] == expected_ids
    assert got["labels"] == expected_labels
    assert got.features["labels"] == got.features["input_ids"]


@pytest.fixture(scope="module")
def native_bpe_tokenizer() -> PreTrainedTokenizerFast:
    """Real Rust ByteLevel-BPE tokenizer matching the Qwen3 Split+ByteLevel+NFC spec for C99 native BPE."""
    qwen3_pattern = next(iter(_SUPPORTED_REGEX_MODES.keys()))
    backend = Tokenizer(models.BPE())
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(qwen3_pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300, special_tokens=[EOS, "<pad>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    backend.train_from_iterator(_make_texts(128, seed=3), trainer)
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS, pad_token="<pad>")


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
@pytest.mark.parametrize("num_proc", [1, 4])
def test_direct_c99_arrow_ipc_streaming_matches_pyarrow_path(
    native_bpe_tokenizer, tmp_path, monkeypatch, strategy: str, num_proc: int
) -> None:
    """C99 direct-to-Arrow-IPC writev() streaming matches PyArrow path bit-for-bit across bfd/bfd_split,
    multi-shard output, tail-splitting, dual splits, empty rows, and fallback spans, and emits valid Arrow IPC V5."""
    probe = build_native_bpe_encoder(native_bpe_tokenizer.backend_tokenizer, num_threads=1)
    assert probe is not None, "native_bpe_tokenizer fixture must be C99-native eligible"
    probe.close()

    # 448 rows with PACK_BATCH_ROWS=64 produces 7 batches (>= 64 rows/batch -> tail-splitting runs on num_proc=4).
    train_texts = _make_texts(448, seed=17)
    train_texts[0] = ""
    train_texts[17] = "alpha " + EOS + " beta"
    train_texts[43] = "caf\u0065\u0301 gamma delta"
    train_texts[88] = ""
    train_texts[211] = "omega " + EOS + " sigma"
    test_texts = _make_texts(96, seed=29)
    test_texts[5] = "caf\u0065\u0301 alpha"
    ds = DatasetDict(
        {"train": Dataset.from_dict({"text": train_texts}), "test": Dataset.from_dict({"text": test_texts})}
    )

    monkeypatch.setattr(text_tokenization_module, "PACK_BATCH_ROWS", 64)
    monkeypatch.setattr(text_tokenization_module, "FAST_IPC_MIN_SHARD_BYTES", 0)

    cfg = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        text_field="text",
        max_length=MAX_LENGTH,
        append_eos=True,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=num_proc,
        num_shards=1,
    )

    direct_dir = tmp_path / f"direct_{strategy}_{num_proc}"
    bake_dir = tmp_path / f"bake_{strategy}_{num_proc}"
    ref_dir = tmp_path / f"ref_{strategy}_{num_proc}"

    # Verify backend padding/truncation settings are neutralized during direct IPC fallback encoding and restored after.
    backend = native_bpe_tokenizer.backend_tokenizer
    backend.enable_padding(pad_id=native_bpe_tokenizer.pad_token_id, length=12)
    backend.enable_truncation(max_length=8)
    ipc_hits: list[tuple[str, int]] = []
    orig_ipc = preparation_module.tokenize_and_pack_text_to_ipc

    def _spy_ipc(*args, **kwargs):
        out = orig_ipc(*args, **kwargs)
        assert out is not None, "C99 direct IPC path unexpectedly fell back"
        ipc_hits.append((args[3], out[0]))
        return out

    try:
        monkeypatch.setattr(preparation_module, "tokenize_and_pack_text_to_ipc", _spy_ipc)
        direct_out = preprocess_dataset(ds, native_bpe_tokenizer, cfg, output_dir=str(direct_dir))
        assert backend.padding is not None and backend.padding["length"] == 12
        assert backend.truncation is not None and backend.truncation["max_length"] == 8

        with direct_ipc_bake_context():
            bake_out = preprocess_dataset(ds, native_bpe_tokenizer, cfg, output_dir=str(bake_dir))
        assert "train" not in bake_out and "test" not in bake_out and "metadata" in bake_out
        assert len(ipc_hits) == 4  # train + test for direct_out and bake_out

        monkeypatch.setattr(preparation_module, "tokenize_and_pack_text_to_ipc", lambda *a, **kw: None)
        ref_out = preprocess_dataset(ds, native_bpe_tokenizer, cfg, output_dir=str(ref_dir))
    finally:
        backend.no_padding()
        backend.no_truncation()

    ref_meta = load_preprocessed_metadata(str(ref_dir))
    direct_meta = load_preprocessed_metadata(str(direct_dir))
    assert direct_meta.total_train_examples == ref_meta.total_train_examples
    assert direct_meta.total_test_examples == ref_meta.total_test_examples
    assert direct_meta.packed is True and direct_meta.packing_strategy == strategy
    assert bake_out["metadata"].total_train_examples == ref_meta.total_train_examples
    assert bake_out["metadata"].total_test_examples == ref_meta.total_test_examples

    for split_name in ("train", "test"):
        ref_loaded = load_from_disk(str(ref_dir))[split_name]
        direct_loaded = load_from_disk(str(direct_dir))[split_name]
        bake_loaded = load_from_disk(str(bake_dir))[split_name]
        assert direct_out[split_name]["input_ids"] == ref_out[split_name]["input_ids"]
        for loaded in (direct_loaded, bake_loaded):
            assert loaded.features == ref_loaded.features
            assert loaded["input_ids"] == ref_loaded["input_ids"]
            assert loaded["seq_lengths"] == ref_loaded["seq_lengths"]
            assert loaded._fingerprint == ref_loaded._fingerprint

    arrow_files = sorted((direct_dir / "train").glob("data-*.arrow"))
    assert len(arrow_files) >= (2 if num_proc > 1 else 1)
    stream_rows = 0
    for arrow_path in arrow_files:
        with pa.memory_map(str(arrow_path), "r") as src, pa.ipc.open_stream(src) as reader:
            for batch in reader:
                assert batch.schema.names == ["input_ids", "seq_lengths"]
                assert batch.column(0).null_count == 0
                assert batch.column(1).null_count == 0
                stream_rows += batch.num_rows
    assert stream_rows == direct_meta.total_train_examples


def test_direct_c99_arrow_ipc_falls_back_cleanly_without_native_encoder(
    native_bpe_tokenizer, tmp_path, monkeypatch
) -> None:
    """When native BPE encoder is unavailable, preprocess_dataset transparently uses the PyArrow path."""
    ds = Dataset.from_dict({"text": _make_texts(64, seed=9)})
    cfg = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        text_field="text",
        max_length=MAX_LENGTH,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=1,
        num_shards=1,
    )
    ref_dir = tmp_path / "ref"
    fb_dir = tmp_path / "fb"
    preprocess_dataset(ds, native_bpe_tokenizer, cfg, output_dir=str(ref_dir))
    monkeypatch.setattr(text_tokenization_module, "build_native_bpe_encoder", lambda *a, **kw: None)
    preprocess_dataset(ds, native_bpe_tokenizer, cfg, output_dir=str(fb_dir))
    assert load_from_disk(str(fb_dir))["train"]["input_ids"] == load_from_disk(str(ref_dir))["train"]["input_ids"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
