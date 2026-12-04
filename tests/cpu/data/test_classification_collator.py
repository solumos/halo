#!/usr/bin/env python3
"""The classification collator pads only model inputs: ``remove_unused_columns`` defaults to False, so raw ``text``
and string-label columns reach it, and ``tokenizer.pad`` cannot tensorize a string. Requires the Qwen3 tokenizer
in the HF cache."""

import pytest
import torch
from tokenizers import AddedToken, Tokenizer, models
from transformers import PreTrainedTokenizerFast

from halo.data.collators.classification import ClassificationDataCollatorWithPadding
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer


def _features(tokenizer):
    """Two rows as the classification map leaves them: tokenized inputs plus the source columns."""
    rows = []
    for text, label in [("the first sentence", 0), ("a much longer second sentence here", 1)]:
        tokenized = tokenizer(text)
        rows.append(
            {
                "input_ids": tokenized["input_ids"],
                "attention_mask": tokenized["attention_mask"],
                "label": label,
                "text": text,
                "prompt": [{"role": "user", "content": text}],
            }
        )
    return rows


def test_collator_drops_source_columns():
    tokenizer = load_cached_tokenizer(QWEN3_0_6B, trust_remote_code=True)
    collator = ClassificationDataCollatorWithPadding(tokenizer, max_length=64)

    batch = collator(_features(tokenizer))

    assert set(batch) == {"input_ids", "attention_mask", "labels"}, f"unexpected batch keys: {sorted(batch)}"
    assert batch["input_ids"].shape[0] == 2
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert torch.equal(batch["labels"], torch.tensor([0, 1]))


def test_multi_label_targets_survive():
    """Multi-label rows carry a float vector in `label`; it must reach the batch as `labels`."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B, trust_remote_code=True)
    collator = ClassificationDataCollatorWithPadding(tokenizer, max_length=64)

    features = _features(tokenizer)
    for feature, target in zip(features, ([1.0, 0.0], [0.0, 1.0]), strict=True):
        feature["label"] = target

    batch = collator(features)

    assert torch.equal(batch["labels"], torch.tensor([[1.0, 0.0], [0.0, 1.0]]))


def _build_synthetic_tokenizer(padding_side: str) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE(vocab={chr(i): i for i in range(33, 127)}, merges=[]))
    backend.add_special_tokens([AddedToken("<|pad|>", special=True)])
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<|pad|>", padding_side=padding_side)


@pytest.mark.parametrize("padding_side", ["right", "left"])
@pytest.mark.parametrize("padding", [True, "longest", "max_length"])
@pytest.mark.parametrize("pad_to_multiple_of", [None, 8])
def test_classification_collator_direct_fast_path_matches_legacy(
    monkeypatch, padding_side: str, padding: bool | str, pad_to_multiple_of: int | None
):
    """Direct PyTorch padding bypasses HF tokenizer.pad() and matches super().__call__ across label/pad modes."""
    tok = _build_synthetic_tokenizer(padding_side)

    class _LegacyCls(ClassificationDataCollatorWithPadding):
        pass

    kwargs = {"padding": padding, "max_length": 13, "pad_to_multiple_of": pad_to_multiple_of}
    fast = ClassificationDataCollatorWithPadding(tok, **kwargs)
    legacy = _LegacyCls(tok, **kwargs)

    batches = [
        [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "label": 0, "text": "raw"},
            {"input_ids": [4, 5, 6, 7, 8], "attention_mask": [1, 0, 1, 1, 1], "label": 1, "text": "raw2"},
        ],
        [
            {"input_ids": [1, 2], "label": [1.0, 0.0], "extra": "drop"},
            {"input_ids": [3, 4, 5, 6], "label": [0.0, 1.0], "extra": "drop2"},
        ],
        [
            {"input_ids": [10, 11], "labels": 2, "text": "infer"},
            {"input_ids": [12, 13, 14], "labels": 0, "text": "infer2"},
        ],
        [
            {"input_ids": [10, 11], "text": "no_label"},
            {"input_ids": [12, 13, 14], "text": "no_label2"},
        ],
        [
            {"input_ids": [1, 2], "label": 0.25},
            {"input_ids": [3, 4, 5], "label": 1.5},
        ],
        [
            {"input_ids": [1, 2], "label": 0},
            {"input_ids": [3, 4, 5], "label": 1.0},
        ],
        [
            {"input_ids": torch.tensor([1, 2], dtype=torch.long), "label": torch.tensor(0, dtype=torch.long)},
            {"input_ids": torch.tensor([3, 4, 5], dtype=torch.long), "label": torch.tensor(1, dtype=torch.long)},
        ],
    ]
    for rows in batches:
        with monkeypatch.context() as mp:
            mp.setattr(
                tok, "pad", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast path must bypass pad()"))
            )
            got = fast(rows)
        ref = legacy(rows)
        assert set(got.keys()) == set(ref.keys())
        for k in ref:
            assert got[k].dtype == ref[k].dtype
            assert torch.equal(got[k], ref[k])


def test_classification_collator_fallback_cases_match_legacy():
    """Ineligible inputs (padding=False, max_length < row, token_type_ids, int32 labels) match legacy exactly."""
    tok = _build_synthetic_tokenizer("right")
    tok.model_input_names = ["input_ids", "attention_mask", "token_type_ids"]

    class _LegacyCls(ClassificationDataCollatorWithPadding):
        pass

    cases = [
        (
            {"padding": False},
            [
                {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "label": 0, "text": "raw"},
                {"input_ids": [4, 5, 6], "attention_mask": [1, 1, 1], "label": 1, "text": "raw2"},
            ],
        ),
        (
            {"padding": True},
            [
                {"input_ids": [1, 2], "token_type_ids": [0, 0], "label": 0},
                {"input_ids": [3, 4, 5], "token_type_ids": [0, 1, 1], "label": 1},
            ],
        ),
        (
            {"padding": True},
            [
                {"input_ids": [1, 2], "label": torch.tensor(0, dtype=torch.int32)},
                {"input_ids": [3, 4, 5], "label": torch.tensor(1, dtype=torch.int32)},
            ],
        ),
    ]
    for kwargs, rows in cases:
        fast = ClassificationDataCollatorWithPadding(tok, **kwargs)
        legacy = _LegacyCls(tok, **kwargs)
        got = fast(rows)
        ref = legacy(rows)
        assert set(got.keys()) == set(ref.keys())
        for k in ref:
            assert got[k].dtype == ref[k].dtype
            assert torch.equal(got[k], ref[k])

    # max_length < max_row falls back to HF tokenizer.pad, which raises on ragged unpadded rows.
    over_rows = [
        {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "label": 0},
        {"input_ids": [4, 5, 6, 7, 8], "attention_mask": [1, 1, 1, 1, 1], "label": 1},
    ]
    with pytest.raises(ValueError):
        ClassificationDataCollatorWithPadding(tok, padding="max_length", max_length=3)(over_rows)
    with pytest.raises(ValueError):
        _LegacyCls(tok, padding="max_length", max_length=3)(over_rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
