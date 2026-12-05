#!/usr/bin/env python3
"""Parity tests for offline tool fast paths: code-pool joins/filters, length-sorted dedup, resume, tree, and VLM."""

from __future__ import annotations

import types
from unittest.mock import patch

import numpy as np
import pytest
import torch
from datasets import Dataset, DatasetDict, load_from_disk
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.completion_spans import build_training_labels
from halo.data.deduplication import embed_texts
from halo.data.pipeline import tree_rows as tree_rows_mod
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import _vlm_labels
from halo.entrypoints.code_pool_preparation import (
    band_configs,
    drop_listed_rows,
    join_suites,
    join_tests,
)
from halo.entrypoints.resumable_generation import load_prompts_with_resume
from halo.environments.tasks.coding.contest_datasets import JOINED_CHECKER_FIELD, JOINED_TESTS_FIELD

_CHAT_TEMPLATE = "{%- for m in messages -%}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{%- endfor -%}"


def _build_local_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<unk>": 3}
    for idx, tok in enumerate(("user", "assistant", "hello", "world", "alpha", "beta", "gamma", "reply"), start=4):
        vocab[tok] = idx
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<|endoftext|>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token="<unk>",
        chat_template=_CHAT_TEMPLATE,
    )


def test_code_pool_vectorized_join_exclusions_and_bands(tmp_path) -> None:
    """Vectorized join_suites, drop_listed_rows, and band_configs match reference behavior across slices and nulls."""
    full_table = Dataset.from_dict(
        {
            "key": ["p0", "p1", "p2", "p3"],
            "tests": ["t0", "t1", "t2", "t3"],
            "checker": [None, "chk1", None, "chk3"],
        }
    )
    # Sliced table with _indices to verify index remapping.
    sliced_table = full_table.select([3, 1])
    index = {key: pos for pos, key in enumerate(sliced_table["key"])}

    raw_train = Dataset.from_dict({"id": ["p1", "missing", "p3", "p2"], "rating": [1600, None, 2200, 2900]})
    sliced_train = raw_train.select([0, 1, 2, 3])
    joined = join_suites({"train": sliced_train}, sliced_table, index)["train"]
    ref = sliced_train.map(join_tests, fn_kwargs={"table": sliced_table, "index": index})
    assert joined[JOINED_TESTS_FIELD] == ref[JOINED_TESTS_FIELD] == ["t1", None, "t3", None]
    assert joined[JOINED_CHECKER_FIELD] == ref[JOINED_CHECKER_FIELD] == ["chk1", None, "chk3", None]

    # Exclusions file with exact and prefix entries.
    excl = tmp_path / "exclude.txt"
    excl.write_text("# comment\nmissing\np2*\n")
    kept = drop_listed_rows(joined, str(excl))
    assert kept["id"] == ["p1", "p3"]

    # Band configs partition in one pass.
    ds_dict = DatasetDict({"train": raw_train, "test": raw_train.select([0])})
    configs = band_configs(ds_dict)
    assert configs["medium"]["train"]["id"] == ["p1"]
    assert configs["hard"]["train"]["id"] == ["p3"]
    assert configs["extra-hard"]["train"]["id"] == ["p2"]
    assert len(configs["medium"]["test"]) == 1

    # Disk-loaded split carries b"huggingface" schema metadata and may already contain joined columns.
    disk_dir = tmp_path / "disk_split"
    raw_train.add_column(JOINED_TESTS_FIELD, ["old"] * len(raw_train)).save_to_disk(str(disk_dir))
    disk_split = load_from_disk(str(disk_dir))
    rejoined = join_suites({"train": disk_split}, sliced_table, index)["train"]
    assert rejoined[JOINED_TESTS_FIELD] == ["t1", None, "t3", None]
    assert rejoined[JOINED_CHECKER_FIELD] == ["chk1", None, "chk3", None]
    assert rejoined.features[JOINED_TESTS_FIELD] == sliced_table.features["tests"]


def test_embed_texts_length_sorted_matches_unsorted_and_cuts_padding() -> None:
    """Length-sorted embed_texts returns exact original-order embeddings while cutting padded token count."""
    texts = ["a", "x " * 40, "bb", "y " * 38, "ccc", "z " * 36, "dddd", "w " * 34]
    seen_padded_tokens = {"total": 0}

    def _fake_tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True):
        lens = [max(1, len(t.split())) for t in batch_texts]
        max_len = max(lens)
        seen_padded_tokens["total"] += len(batch_texts) * max_len
        ids = torch.zeros((len(batch_texts), max_len), dtype=torch.long)
        mask = torch.zeros((len(batch_texts), max_len), dtype=torch.long)
        for row, (text, length) in enumerate(zip(batch_texts, lens, strict=True)):
            val = ord(text[0])
            ids[row, :length] = val
            mask[row, :length] = 1
        return {"input_ids": ids, "attention_mask": mask}

    class _FakeModel:
        def __call__(self, input_ids, attention_mask):
            # Each token's embedding is [token_id, position_index] so mean-pooling is sensitive to exact order & mask.
            pos = torch.arange(input_ids.shape[1], dtype=torch.float32).unsqueeze(0).expand_as(input_ids)
            hidden = torch.stack([input_ids.float(), pos], dim=-1)
            return types.SimpleNamespace(last_hidden_state=hidden)

    model = _FakeModel()
    # Reference: single giant batch (no cross-batch order change).
    ref = embed_texts(texts, batch_size=len(texts), model=model, tokenizer=_fake_tokenizer, device=torch.device("cpu"))
    seen_padded_tokens["total"] = 0
    got = embed_texts(texts, batch_size=2, model=model, tokenizer=_fake_tokenizer, device=torch.device("cpu"))

    np.testing.assert_allclose(got, ref, atol=1e-6)
    # Unsorted batch_size=2 would pad every pair to ~40 tokens (~320 total); sorted keeps short rows at length 1.
    assert seen_padded_tokens["total"] < 180

    # Empty input and normalize=False edge cases.
    empty = embed_texts([], batch_size=2, model=model, tokenizer=_fake_tokenizer, device=torch.device("cpu"))
    assert empty.shape == (0, 0)
    raw_ref = embed_texts(
        texts,
        batch_size=len(texts),
        model=model,
        tokenizer=_fake_tokenizer,
        device=torch.device("cpu"),
        normalize=False,
    )
    raw_got = embed_texts(
        texts, batch_size=2, model=model, tokenizer=_fake_tokenizer, device=torch.device("cpu"), normalize=False
    )
    np.testing.assert_allclose(raw_got, raw_ref, atol=1e-6)


def test_load_prompts_with_resume_avoids_dataset_filter(monkeypatch) -> None:
    """load_prompts_with_resume selects pending rows directly without invoking HF dataset.filter."""
    ds = Dataset.from_dict({"id": ["a", "b", "c"], "prompt": ["p1", "p2", "p3"]})
    existing = Dataset.from_dict({"id": ["b"], "prompt": ["p2"], "reply": ["ok"]})

    def _forbid_filter(*args, **kwargs):
        raise AssertionError("dataset.filter must not be called")

    monkeypatch.setattr(Dataset, "filter", _forbid_filter)
    args = types.SimpleNamespace(dataset="s3://bucket/in", subfolder=None, prompt_field="prompt", id_field="id")

    with (
        patch("halo.entrypoints.resumable_generation.load_dataset_from_s3_uri", side_effect=[ds, existing]),
        patch("halo.entrypoints.resumable_generation.S3Client.exists", return_value=True),
        patch("halo.entrypoints.resumable_generation.S3Client.__post_init__", return_value=None),
    ):
        pending, done = load_prompts_with_resume(args, "s3://bucket/out")
    assert [row["id"] for row in pending] == ["a", "c"]
    assert [row["id"] for row in done] == ["b"]

    # Empty processed_ids and non-string (int) IDs.
    int_ds = Dataset.from_dict({"id": [10, 20, 30], "prompt": ["p1", "p2", "p3"]})
    int_done = Dataset.from_dict({"id": [20], "prompt": ["p2"], "reply": ["ok"]})
    with (
        patch("halo.entrypoints.resumable_generation.load_dataset_from_s3_uri", return_value=int_ds),
        patch("halo.entrypoints.resumable_generation.S3Client.exists", return_value=False),
        patch("halo.entrypoints.resumable_generation.S3Client.__post_init__", return_value=None),
    ):
        all_pending, none_done = load_prompts_with_resume(args, "s3://bucket/out")
    assert [row["id"] for row in all_pending] == [10, 20, 30]
    assert none_done == []
    with (
        patch("halo.entrypoints.resumable_generation.load_dataset_from_s3_uri", side_effect=[int_ds, int_done]),
        patch("halo.entrypoints.resumable_generation.S3Client.exists", return_value=True),
        patch("halo.entrypoints.resumable_generation.S3Client.__post_init__", return_value=None),
    ):
        rem_pending, rem_done = load_prompts_with_resume(args, "s3://bucket/out")
    assert [row["id"] for row in rem_pending] == [10, 30]
    assert [row["id"] for row in rem_done] == [20]


def test_vlm_labels_direct_matches_build_training_labels() -> None:
    """Full-sequence _vlm_labels matches build_training_labels bit-for-bit including image tokens and pad==eos."""
    tok = _build_local_tokenizer()
    tok.pad_token = tok.eos_token
    cfg = PreprocessingConfig(model_name_or_path="dummy", max_length=32, train_on_completions_only=False)
    input_ids = [4, 99, 5, tok.eos_token_id, 99, 6]
    attention_mask = [1, 1, 1, 1, 1, 0]
    image_token_ids = (99,)

    got = _vlm_labels(
        input_ids,
        attention_mask,
        tokenizer=tok,
        config=cfg,
        response_token_ids=None,
        image_token_ids=image_token_ids,
        eos_token_ids=frozenset({tok.eos_token_id}),
        span_bounds=None,
    )
    ref = build_training_labels(
        torch.tensor(input_ids, dtype=torch.long),
        tok,
        None,
        False,
        extra_ignore_token_ids=image_token_ids,
        attention_mask=torch.tensor(attention_mask, dtype=torch.long),
    ).tolist()
    assert got == ref


def test_tokenize_tree_batch_batched_render_matches_per_row(monkeypatch) -> None:
    """_tokenize_tree_batch's batched apply_chat_template matches per-row render_conversation bit-for-bit."""
    tok = _build_local_tokenizer()
    eos_ids = frozenset({tok.eos_token_id})
    convs = [
        [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}],
        [{"role": "user", "content": "alpha"}, {"role": "assistant", "content": "beta"}],
        [{"role": "user", "content": "gamma"}, {"role": "assistant", "content": "reply"}],
    ]
    rows = [{"messages": c} for c in convs]

    got = tree_rows_mod._tokenize_tree_batch(
        rows, convs, tokenizer=tok, eos_token_ids=eos_ids, conversation_field="messages"
    )
    # Fallback path when batched apply_chat_template rejects a batch must not double-fold system prompts.
    sys_convs = [[{"role": "user", "content": "hello"}], [{"role": "user", "content": "alpha"}]]
    sys_rows = [{"messages": [dict(m) for m in c]} for c in sys_convs]
    orig_apply = tok.apply_chat_template

    def _single_only_apply(conv, *args, **kwargs):
        if isinstance(conv, list) and conv and isinstance(conv[0], list):
            raise TypeError("batched template unsupported")
        return orig_apply(conv, *args, **kwargs)

    sys_ref = tree_rows_mod._tokenize_tree_batch(
        sys_rows,
        [[dict(m) for m in c] for c in sys_convs],
        tokenizer=tok,
        eos_token_ids=eos_ids,
        conversation_field="messages",
        system_prompt="SYS",
        model_supports_system_role=False,
    )
    monkeypatch.setattr(tok, "apply_chat_template", _single_only_apply)
    sys_fallback = tree_rows_mod._tokenize_tree_batch(
        sys_rows,
        [[dict(m) for m in c] for c in sys_convs],
        tokenizer=tok,
        eos_token_ids=eos_ids,
        conversation_field="messages",
        system_prompt="SYS",
        model_supports_system_role=False,
    )
    assert sys_fallback == sys_ref
    monkeypatch.setattr(tok, "apply_chat_template", orig_apply)

    # Force fallback per-row path via sentinel mismatch.
    monkeypatch.setattr(tree_rows_mod, "_DEFAULT_RENDER_CONVERSATION", object())
    ref = tree_rows_mod._tokenize_tree_batch(
        rows, convs, tokenizer=tok, eos_token_ids=eos_ids, conversation_field="messages"
    )
    assert got == ref


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
