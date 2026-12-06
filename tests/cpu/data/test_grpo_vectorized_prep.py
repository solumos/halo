"""CPU tests for vectorized GRPO valid-example filters and batched RLVR / Environmental GRPO prep."""

from __future__ import annotations

import json

import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict, Features, Json, Value
from datasets.table import InMemoryTable

from halo.configs.grpo_environmental import EnvironmentalGRPOScriptArguments
from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.data.pipeline import coordinated_map as cm_mod
from halo.data.pipeline.coordinated_map import filter_valid_examples
from halo.data.pipeline.rejected_rows import is_valid_example
from scripts.training.grpo import environmental as env_script
from scripts.training.grpo.online import build_rlvr_batch_fn, build_rlvr_row_fn
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


class _StubGenTokenizer:
    name_or_path = "stub/gen-tok"
    vocab_size = 128
    bos_token_id = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return " ".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens=True, **kwargs):
        return {"input_ids": [1] * len(text.split()), "attention_mask": [1] * len(text.split())}

    def decode(self, ids, **kwargs):
        return ""


def test_filter_valid_examples_string_column_parity_and_no_filter_fallback(monkeypatch):
    def _forbid_filter(*args, **kwargs):
        raise AssertionError("Expected PyArrow SIMD fast path, not coordinated_filter")

    monkeypatch.setattr(cm_mod, "coordinated_filter", _forbid_filter)
    monkeypatch.setattr(cm_mod, "_DEFAULT_COORDINATED_FILTER", _forbid_filter)

    prompts = [
        "hello",
        "",
        "   \t\n ",
        "\x1c\x1d\x1e\x1f",
        "\u2000\u3000\u00a0",
        "line1\n  line2",
        None,
        " \x1f a ",
    ]
    ds = Dataset.from_dict({"prompt": prompts, "id": list(range(len(prompts)))})
    expected = [row for row in ds if is_valid_example(row, "prompt")]
    actual = list(filter_valid_examples(ds, filter_field="prompt"))
    assert actual == expected

    indexed = ds.select([6, 0, 3, 5, 2, 7])
    assert list(filter_valid_examples(indexed, filter_field="prompt")) == [
        row for row in indexed if is_valid_example(row, "prompt")
    ]


def test_filter_valid_examples_message_list_column_parity(monkeypatch):
    def _forbid_filter(*args, **kwargs):
        raise AssertionError("Expected PyArrow SIMD fast path, not coordinated_filter")

    monkeypatch.setattr(cm_mod, "coordinated_filter", _forbid_filter)
    monkeypatch.setattr(cm_mod, "_DEFAULT_COORDINATED_FILTER", _forbid_filter)

    rows = [
        [{"role": "user", "content": "solve x + 1 = 2"}],
        [{"role": "user", "content": ""}],
        [{"role": "user", "content": "  \t\x1c\u3000 "}],
        [{"role": "user", "content": ""}, {"role": "assistant", "content": "ok"}],
        [],
        None,
        [{"role": "user", "content": None}],
    ]
    ds = Dataset.from_dict({"prompt": rows, "id": list(range(len(rows)))})
    expected = [row for row in ds if is_valid_example(row, "prompt")]
    actual = list(filter_valid_examples(ds, filter_field="prompt"))
    assert actual == expected

    struct_type = pa.struct([("role", pa.string()), ("content", pa.string())])
    arr1 = pa.array([[{"role": "user", "content": ""}], [None]], type=pa.list_(struct_type))
    arr2 = pa.array([[{"role": "user", "content": "keep"}], []], type=pa.list_(struct_type))
    tbl = pa.table({"prompt": pa.chunked_array([arr1, arr2]), "id": [0, 1, 2, 3]})
    chunked_ds = Dataset(InMemoryTable(tbl))
    assert list(filter_valid_examples(chunked_ds, filter_field="prompt")) == [
        row for row in chunked_ds if is_valid_example(row, "prompt")
    ]


def test_filter_valid_examples_json_feature_falls_back_cleanly():
    ds = Dataset.from_dict(
        {
            "prompt": [
                json.dumps([{"role": "user", "content": ""}]),
                json.dumps([{"role": "user", "content": "real question"}]),
            ],
            "id": [0, 1],
        },
        features=Features({"prompt": Json(), "id": Value("int64")}),
    )
    assert not cm_mod._can_vectorize_valid_filter(ds, "prompt")
    expected = [row for row in ds if is_valid_example(row, "prompt")]
    assert list(filter_valid_examples(ds, filter_field="prompt")) == expected


def test_filter_valid_examples_respects_attention_mask_with_string_column(monkeypatch):
    def _forbid_filter(*args, **kwargs):
        raise AssertionError("Expected PyArrow SIMD fast path, not coordinated_filter")

    monkeypatch.setattr(cm_mod, "coordinated_filter", _forbid_filter)
    monkeypatch.setattr(cm_mod, "_DEFAULT_COORDINATED_FILTER", _forbid_filter)

    ds = Dataset.from_dict(
        {
            "prompt": ["keep", "drop_mask", "  ", "keep2"],
            "attention_mask": [[1, 1], [0, 0], [1], [0, 1]],
        }
    )
    assert list(filter_valid_examples(ds, filter_field="prompt")) == [
        row for row in ds if is_valid_example(row, "prompt")
    ]


def test_build_rlvr_batch_fn_matches_row_fn_bit_for_bit():
    tok = load_cached_tokenizer(QWEN3_0_6B)
    args = OnlineGRPOScriptArguments(
        dataset="dummy/dataset",
        system_prompt="You are helpful.",
        max_prompt_length=32,
        answer_field="answer",
    )
    row_fn = build_rlvr_row_fn(args, tok)
    batch_fn = build_rlvr_batch_fn(args, tok)

    rows = [
        {"prompt": [{"role": "user", "content": "What is 2 + 2?"}], "answer": 4},
        {"prompt": "Short string prompt", "answer": "ok"},
        {"prompt": [{"role": "user", "content": " ".join(["long"] * 80)}], "answer": "too_long"},
        {"prompt": [{"role": "system", "content": "Custom"}, {"role": "user", "content": "Hi"}], "answer": None},
    ]
    batch = {k: [r[k] for r in rows] for k in rows[0]}
    got_batch = batch_fn(batch)
    expected_rows = [row_fn(r) for r in rows]
    for i, exp in enumerate(expected_rows):
        got = {k: got_batch[k][i] for k in got_batch}
        assert got == exp


def test_environmental_process_dataset_batched_parity_and_rejections():
    tok = _StubGenTokenizer()
    args = EnvironmentalGRPOScriptArguments(
        dataset="dummy/dataset",
        max_prompt_length=4,
        answer_field="solution",
        context_fields=["meta"],
    )
    raw = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "prompt": [
                        [{"role": "user", "content": "two words"}],
                        [{"role": "user", "content": "one two three four five six"}],
                        [{"role": "user", "content": "three short words"}],
                    ],
                    "solution": ["a", "b", "c"],
                    "meta": [10, 20, 30],
                    "unused": ["x", "y", "z"],
                }
            ),
            "test": Dataset.from_dict(
                {
                    "prompt": [[{"role": "user", "content": "hi"}]],
                    "solution": ["z"],
                    "meta": [99],
                }
            ),
        }
    )
    processed = env_script.process_dataset(args, tok, raw)
    assert len(processed["train"]) == 2
    assert processed["train"]["answer"] == ["a", "c"]
    assert processed["train"]["meta"] == [10, 30]
    assert set(processed["train"].column_names) == {"prompt", "answer", "meta"}
    assert len(processed["test"]) == 1
    assert processed["test"]["answer"] == ["z"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
