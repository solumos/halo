"""CPU tests for fused DPO/SMPO preference pre-tokenization (parity, extra columns, keep_start, COW-fork, bypass)."""

from __future__ import annotations

import threading
from typing import get_args, get_type_hints

import datasets
import pytest
from datasets import Dataset

from halo.data.pipeline import preferences as pref_mod
from halo.data.pipeline.preferences import (
    PreferencePretokenizeConfig,
    prepare_preference_datasets,
    render_preference_row,
    tokenize_preference_row,
)
from halo.data.preprocessed.text_tokenization import is_fork_worker_safe
from halo.trainers.preference.dpo import DistributedDPOTrainer
from halo.trainers.preference.smpo import SMPOTrainer
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


class _MergeBoundaryTokenizer:
    """Deterministic tokenizer that adds BOS and merges 'a<' across the prompt/completion boundary -> token 99."""

    name_or_path = "stub/merge-boundary"
    vocab_size = 512
    bos_token = "<bos>"
    bos_token_id = 1
    eos_token = "<eos>"
    eos_token_id = 2
    is_fast = False

    def __init__(self, *, adds_bos: bool = True, close_turn: bool = True) -> None:
        self._adds_bos = adds_bos
        self._close_turn = close_turn
        self.chat_template = f"merge-boundary:bos={adds_bos}:close={close_turn}"

    def apply_chat_template(self, conversations, tokenize=False, add_generation_prompt=False, **kwargs):
        def _fmt_one(conv):
            parts = []
            if kwargs.get("tools"):
                parts.append("[TOOLS]")
            if kwargs.get("reasoning_effort"):
                parts.append(f"[EFFORT:{kwargs['reasoning_effort']}]")
            for msg in conv:
                end = "<eos>\n" if (self._close_turn and msg["role"] == "assistant") else ""
                parts.append(f"<{msg['role']}>{msg['content']}{end}")
            return "".join(parts)

        if conversations and isinstance(conversations[0], list):
            return [_fmt_one(c) for c in conversations]
        return _fmt_one(conversations)

    def _encode_one(self, text: str, add_special_tokens: bool) -> list[int]:
        ids: list[int] = [self.bos_token_id] if (add_special_tokens and self._adds_bos) else []
        i = 0
        while i < len(text):
            if text.startswith("<eos>", i):
                ids.append(self.eos_token_id)
                i += 5
            elif text[i : i + 2] == "a<":
                ids.append(99)
                i += 2
            elif text[i] == "\n":
                ids.append(10)
                i += 1
            else:
                ids.append(100 + ord(text[i]))
                i += 1
        return ids

    def __call__(self, text, add_special_tokens=True, **kwargs):
        if isinstance(text, list):
            return {"input_ids": [self._encode_one(t, add_special_tokens) for t in text]}
        return {"input_ids": self._encode_one(text, add_special_tokens)}

    def decode(self, ids, **kwargs) -> str:
        out = []
        for tid in ids:
            if tid == self.eos_token_id:
                out.append("<eos>")
            elif tid == 10:
                out.append("\n")
            elif tid == 99:
                out.append("a<")
            elif tid >= 100:
                out.append(chr(tid - 100))
        return "".join(out)


def _sample_preference_dataset(include_extras: bool = False) -> Dataset:
    data: dict[str, list] = {
        "prompt": [
            [{"role": "user", "content": "Hello a"}],
            [{"role": "user", "content": "Short question"}],
            [{"role": "user", "content": "A much longer prompt that exceeds a tight prompt length cap easily"}],
        ],
        "chosen": [
            [{"role": "assistant", "content": "b world"}],
            [{"role": "assistant", "content": "Great answer"}],
            [{"role": "assistant", "content": "Detailed response"}],
        ],
        "rejected": [
            [{"role": "assistant", "content": "c bad"}],
            [{"role": "assistant", "content": "Weak answer"}],
            [{"role": "assistant", "content": "Bad response"}],
        ],
    }
    if include_extras:
        data["ref_chosen_logps"] = [-1.5, -2.5, -3.5]
        data["ref_rejected_logps"] = [-4.0, -5.0, -6.0]
        data["margin"] = [0.5, 1.0, 1.5]
    return Dataset.from_dict(data)


def _legacy_smpo_rows(ds: Dataset, tokenizer, cfg: PreferencePretokenizeConfig, **render_kw) -> list[dict]:
    out = []
    for row in ds:
        rendered = render_preference_row(dict(row), tokenizer, **render_kw)
        tok = tokenize_preference_row(
            rendered,
            tokenizer,
            max_prompt_length=cfg.max_prompt_length,
            max_completion_length=cfg.max_completion_length,
            truncation_mode=cfg.truncation_mode,
            eos_token_ids=cfg.eos_token_ids or frozenset(),
        )
        out.append(tok)
    return out


def _legacy_dpo_rows(ds: Dataset, tokenizer, cfg: PreferencePretokenizeConfig, **render_kw) -> list[dict]:
    out = []
    for row in ds:
        rendered = render_preference_row(dict(row), tokenizer, **render_kw)
        tok = tokenize_preference_row(
            rendered,
            tokenizer,
            max_prompt_length=None,
            max_completion_length=None,
            truncation_mode=cfg.truncation_mode,
            eos_token_ids=cfg.eos_token_ids or frozenset(),
        )
        prompt_ids = tok["prompt_input_ids"]
        if cfg.drop_full_prompt_max_length is not None and len(prompt_ids) >= cfg.drop_full_prompt_max_length:
            continue
        item = {
            "prompt_ids": prompt_ids,
            "chosen_ids": tok["chosen_input_ids"],
            "rejected_ids": tok["rejected_input_ids"],
        }
        for k, v in row.items():
            if k not in ("prompt", "chosen", "rejected"):
                item[k] = v
        out.append(item)
    return out


@pytest.mark.parametrize("truncation_mode", ["keep_end", "keep_start"])
@pytest.mark.parametrize("adds_bos", [True, False])
@pytest.mark.parametrize("close_turn", [True, False])
def test_smpo_pretokenization_matches_legacy_bit_for_bit(truncation_mode, adds_bos, close_turn):
    tok = _MergeBoundaryTokenizer(adds_bos=adds_bos, close_turn=close_turn)
    ds = _sample_preference_dataset(include_extras=True)
    cfg = PreferencePretokenizeConfig(
        mode="smpo",
        eos_token_ids=frozenset({tok.eos_token_id}),
        max_prompt_length=20,
        max_completion_length=15,
        truncation_mode=truncation_mode,
    )
    train_fast, eval_fast = prepare_preference_datasets(ds, ds.select([0, 2]), tok, num_proc=1, pretokenize=cfg)

    assert train_fast.column_names == ["prompt_input_ids", "chosen_input_ids", "rejected_input_ids"]
    assert list(train_fast) == _legacy_smpo_rows(ds, tok, cfg)
    assert list(eval_fast) == _legacy_smpo_rows(ds.select([0, 2]), tok, cfg)

    # Verify row 0 actually exercised the joint boundary split ('a' + '<' merged to token 99).
    raw_prompt_len = len(tok("<user>Hello a", add_special_tokens=False)["input_ids"]) + (1 if adds_bos else 0)
    assert len(train_fast[0]["prompt_input_ids"]) == raw_prompt_len - 1
    assert train_fast[0]["chosen_input_ids"][0] == 99


def test_dpo_pretokenization_preserves_extras_and_keep_start_drops():
    tok = _MergeBoundaryTokenizer(adds_bos=True, close_turn=False)
    ds = _sample_preference_dataset(include_extras=True)
    cfg = PreferencePretokenizeConfig(
        mode="dpo",
        eos_token_ids=frozenset({tok.eos_token_id}),
        truncation_mode="keep_start",
        drop_full_prompt_max_length=30,
    )
    train_fast, eval_fast = prepare_preference_datasets(ds, ds.select([1, 2]), tok, num_proc=1, pretokenize=cfg)

    assert len(train_fast) == 2
    assert len(eval_fast) == 1
    assert set(train_fast.column_names) == {
        "prompt_ids",
        "chosen_ids",
        "rejected_ids",
        "ref_chosen_logps",
        "ref_rejected_logps",
        "margin",
    }
    assert list(train_fast) == _legacy_dpo_rows(ds, tok, cfg)
    assert list(eval_fast) == _legacy_dpo_rows(ds.select([1, 2]), tok, cfg)


def test_dpo_pretokenization_handles_none_eval_dataset():
    tok = _MergeBoundaryTokenizer(adds_bos=True, close_turn=True)
    ds = _sample_preference_dataset()
    cfg = PreferencePretokenizeConfig(mode="dpo", eos_token_ids=frozenset({tok.eos_token_id}))
    train_out, eval_out = prepare_preference_datasets(ds, None, tok, num_proc=1, pretokenize=cfg)
    assert eval_out is None
    assert list(train_out) == _legacy_dpo_rows(ds, tok, cfg)


def test_dpo_keep_start_all_dropped_falls_back_to_strings():
    tok = _MergeBoundaryTokenizer(adds_bos=False, close_turn=True)
    ds = _sample_preference_dataset(include_extras=True)
    cfg = PreferencePretokenizeConfig(
        mode="dpo",
        eos_token_ids=frozenset({tok.eos_token_id}),
        truncation_mode="keep_start",
        drop_full_prompt_max_length=1,
    )
    train_out, _ = prepare_preference_datasets(ds, ds, tok, num_proc=1, pretokenize=cfg)
    assert "prompt" in train_out.column_names
    assert "prompt_ids" not in train_out.column_names
    expected = [render_preference_row(dict(row), tok) for row in ds]
    assert list(train_out) == expected


def test_pretokenization_qwen3_c99_and_cow_fork_parity(monkeypatch):
    tok = load_cached_tokenizer(QWEN3_0_6B)
    base_rows = {
        "prompt": [[{"role": "user", "content": f"Explain concept {i} in two sentences."}] for i in range(600)],
        "chosen": [
            [{"role": "assistant", "content": f"Concept {i} is a core idea. It improves clarity."}] for i in range(600)
        ],
        "rejected": [[{"role": "assistant", "content": f"I do not know about {i}."}] for i in range(600)],
    }
    ds = Dataset.from_dict(base_rows)
    cfg = PreferencePretokenizeConfig(
        mode="smpo",
        eos_token_ids=frozenset({tok.eos_token_id}),
        max_prompt_length=64,
        max_completion_length=64,
        truncation_mode="keep_end",
    )

    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    train_fork, eval_fork = prepare_preference_datasets(ds, ds.select(range(16)), tok, num_proc=2, pretokenize=cfg)
    assert len(train_fork) == 600
    assert list(eval_fork) == _legacy_smpo_rows(ds.select(range(16)), tok, cfg)
    for idx in (0, 1, 299, 300, 599):
        expected = _legacy_smpo_rows(ds.select([idx]), tok, cfg)[0]
        assert train_fork[idx] == expected


def test_pretokenization_disabled_cache_gives_distinct_fingerprints():
    tok = _MergeBoundaryTokenizer(adds_bos=True, close_turn=True)
    ds = _sample_preference_dataset()
    cfg = PreferencePretokenizeConfig(mode="smpo", eos_token_ids=frozenset({tok.eos_token_id}))
    prev = datasets.is_caching_enabled()
    datasets.disable_caching()
    try:
        train_ds, eval_ds = prepare_preference_datasets(ds, ds, tok, num_proc=1, pretokenize=cfg)
    finally:
        if prev:
            datasets.enable_caching()
    assert train_ds._fingerprint != eval_ds._fingerprint


def test_pretokenization_short_circuits_smpo_and_dpo_trainers():
    tok = _MergeBoundaryTokenizer(adds_bos=True, close_turn=True)
    ds = _sample_preference_dataset(include_extras=True)

    smpo_cfg = PreferencePretokenizeConfig(mode="smpo", eos_token_ids=frozenset({tok.eos_token_id}))
    smpo_train, _ = prepare_preference_datasets(ds, ds, tok, num_proc=1, pretokenize=smpo_cfg)
    smpo_stub = object.__new__(SMPOTrainer)
    smpo_stub.is_vlm = False
    assert SMPOTrainer._prepare_dataset(smpo_stub, smpo_train, tok, None, "train") is smpo_train

    dpo_cfg = PreferencePretokenizeConfig(mode="dpo", eos_token_ids=frozenset({tok.eos_token_id}))
    dpo_train, _ = prepare_preference_datasets(ds, ds, tok, num_proc=1, pretokenize=dpo_cfg)
    dpo_stub = object.__new__(DistributedDPOTrainer)
    assert DistributedDPOTrainer._prepare_dataset(dpo_stub, dpo_train, tok, None, "train") is dpo_train


def test_pretokenization_mode_literal_matches_column_map():
    mode_values = set(get_args(get_type_hints(PreferencePretokenizeConfig)["mode"]))
    assert set(pref_mod._PREF_MODE_COLUMNS) == mode_values


def test_is_fork_worker_safe_rejects_multithreaded_process(monkeypatch):
    tok = _MergeBoundaryTokenizer()
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    ready = threading.Event()
    stop = threading.Event()

    def _worker():
        ready.set()
        stop.wait(timeout=5.0)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    try:
        ready.wait(timeout=5.0)
        assert not is_fork_worker_safe(4, 1000, 512, tok)
    finally:
        stop.set()
        thread.join(timeout=5.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
