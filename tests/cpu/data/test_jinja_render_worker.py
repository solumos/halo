#!/usr/bin/env python3
"""Parity and error-propagation tests for the zero-torch standalone Jinja subprocess renderer."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
from datasets import ClassLabel, Dataset, Features
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data import jinja_render_worker as worker_mod
from halo.data.pipeline import preferences as pref_mod
from halo.data.pipeline import prompt_completion as pc_mod
from halo.data.preprocessed import chat_tokenization as chat_mod

_CHAT_TEMPLATE = (
    "{%- for m in messages -%}"
    "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
)


def _build_local_chat_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<unk>": 3}
    for idx, tok in enumerate(
        (
            "user",
            "assistant",
            "system",
            "Question",
            "Explain",
            "Detailed",
            "Weak",
            "Good",
            "Bad",
            "Better",
            "Worse",
            "Prompt",
            "The",
            "answer",
            "is",
            "Be",
            "concise.",
            "topic",
            "what",
            "ok",
            "reply",
        ),
        start=4,
    ):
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


def test_jinja_subprocess_chat_render_matches_in_process_and_runs_under_threads(monkeypatch) -> None:
    """When a background thread disables COW fork, chat rendering fans out to zero-torch subprocesses bit-exact."""
    tokenizer = _build_local_chat_tokenizer()
    rows = [
        [
            {"role": "user", "content": f"Question {i}: what is {i} + {i}?"},
            {"role": "assistant", "content": f"The answer is {2 * i}."},
        ]
        for i in range(600)
    ]
    ds = Dataset.from_dict({"messages": rows})
    render_kwargs = {
        "conversation_field": "messages",
        "system_prompt": "Be concise.",
        "model_supports_system_role": False,
        "interleaved_thinking": False,
        "tools_field": None,
        "reasoning_effort_field": None,
    }

    # Reference: single-worker in-process rendering.
    ref_texts, ref_flags = chat_mod._render_all_rows(
        ds, tokenizer, render_kwargs, strip_bos_token=tokenizer.bos_token, num_proc=1
    )

    # Under a live background thread, COW fork is disabled and subprocess workers must fire.
    called = {"count": 0}
    real_run = worker_mod.run_jinja_render_subprocesses

    def _spy(*args, **kwargs):
        called["count"] += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr(chat_mod, "run_jinja_render_subprocesses", _spy)
    monkeypatch.setattr(chat_mod, "_MIN_SUBPROCESS_ROWS", 16)
    monkeypatch.setattr(chat_mod, "_SUBPROCESS_ROWS_PER_WORKER", 64)

    stop = threading.Event()
    bg = threading.Thread(target=stop.wait, daemon=True)
    bg.start()
    try:
        sub_texts, sub_flags = chat_mod._render_all_rows(
            ds, tokenizer, render_kwargs, strip_bos_token=tokenizer.bos_token, num_proc=2
        )
    finally:
        stop.set()
        bg.join(timeout=2)

    assert called["count"] == 1
    assert sub_texts.to_pylist() == ref_texts.to_pylist()
    assert np.array_equal(sub_flags, ref_flags)


def test_jinja_subprocess_pref_render_matches_in_process_and_surfaces_value_error(monkeypatch) -> None:
    """Preference rendering fans out to zero-torch subprocesses under live threads and preserves ValueError."""
    tokenizer = _build_local_chat_tokenizer()
    ds = Dataset.from_dict(
        {
            "prompt": [[{"role": "user", "content": f"Explain topic {i}."}] for i in range(600)],
            "chosen": [[{"role": "assistant", "content": f"Detailed answer {i}."}] for i in range(600)],
            "rejected": [[{"role": "assistant", "content": f"Weak answer {i}."}] for i in range(600)],
        }
    )

    ref_p, ref_fc, ref_fr = pref_mod._render_pref_columns(
        ds, tokenizer, tools_field=None, reasoning_effort_field=None, num_proc=1
    )

    called = {"count": 0}
    real_run = worker_mod.run_jinja_render_subprocesses

    def _spy(*args, **kwargs):
        called["count"] += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr(pref_mod, "run_jinja_render_subprocesses", _spy)
    monkeypatch.setattr(pref_mod, "_PREF_MIN_SUBPROCESS_ROWS", 16)
    monkeypatch.setattr(pref_mod, "_PREF_SUBPROCESS_ROWS_PER_WORKER", 64)

    stop = threading.Event()
    bg = threading.Thread(target=stop.wait, daemon=True)
    bg.start()
    try:
        sub_p, sub_fc, sub_fr = pref_mod._render_pref_columns(
            ds, tokenizer, tools_field=None, reasoning_effort_field=None, num_proc=2
        )
    finally:
        stop.set()
        bg.join(timeout=2)

    assert called["count"] == 1
    assert sub_p.to_pylist() == ref_p.to_pylist()
    assert sub_fc.to_pylist() == ref_fc.to_pylist()
    assert sub_fr.to_pylist() == ref_fr.to_pylist()

    # Error propagation: an image content part in a later worker slice must still raise ValueError (chat AND pref).
    bad_rows = [[{"role": "user", "content": [{"type": "text", "text": f"ok {i}"}]}] for i in range(64)]
    bad_rows[-1] = [{"role": "user", "content": [{"type": "image", "image": "img.png"}]}]
    bad_ds = Dataset.from_dict(
        {
            "messages": [
                [*msgs, {"role": "assistant", "content": [{"type": "text", "text": "reply"}]}] for msgs in bad_rows
            ]
        }
    )
    bad_pref_ds = Dataset.from_dict(
        {
            "prompt": [[{"role": "user", "content": f"Q {i}"}] for i in range(64)],
            "chosen": [[{"role": "assistant", "content": f"A {i}"}] for i in range(64)],
            "rejected": [
                [{"role": "assistant", "content": f"B {i}"}]
                if i < 63
                else [{"role": "user", "content": "not assistant"}]
                for i in range(64)
            ],
        }
    )
    monkeypatch.setattr(chat_mod, "_MIN_SUBPROCESS_ROWS", 16)
    monkeypatch.setattr(chat_mod, "_SUBPROCESS_ROWS_PER_WORKER", 16)
    monkeypatch.setattr(pref_mod, "_PREF_MIN_SUBPROCESS_ROWS", 16)
    monkeypatch.setattr(pref_mod, "_PREF_SUBPROCESS_ROWS_PER_WORKER", 16)
    stop2 = threading.Event()
    bg2 = threading.Thread(target=stop2.wait, daemon=True)
    bg2.start()
    try:
        with pytest.raises(ValueError, match="image content part"):
            chat_mod._render_all_rows(
                bad_ds,
                tokenizer,
                {
                    "conversation_field": "messages",
                    "system_prompt": None,
                    "model_supports_system_role": True,
                    "interleaved_thinking": False,
                    "tools_field": None,
                    "reasoning_effort_field": None,
                },
                strip_bos_token=None,
                num_proc=2,
            )
        with pytest.raises(ValueError, match="not an assistant continuation"):
            pref_mod._render_pref_columns(
                bad_pref_ds, tokenizer, tools_field=None, reasoning_effort_field=None, num_proc=2
            )
    finally:
        stop2.set()
        bg2.join(timeout=2)


def test_jinja_subprocess_pref_handles_string_prompt_padded_keys_and_skywork_rows(monkeypatch) -> None:
    """Subprocess preference renderer strips repeated prompts across Arrow-padded nullable keys and promptless rows."""
    tokenizer = _build_local_chat_tokenizer()
    # String prompt + full-conversation chosen/rejected with an extra nullable assistant key (Arrow struct pads None).
    str_prompt_ds = Dataset.from_dict(
        {
            "prompt": [f"Question {i}" for i in range(128)],
            "chosen": [
                [
                    {"role": "user", "content": f"Question {i}", "reasoning_content": None},
                    {"role": "assistant", "content": f"Good {i}", "reasoning_content": "thought"},
                ]
                for i in range(128)
            ],
            "rejected": [
                [
                    {"role": "user", "content": f"Question {i}", "reasoning_content": None},
                    {"role": "assistant", "content": f"Bad {i}", "reasoning_content": None},
                ]
                for i in range(128)
            ],
        }
    )
    # Promptless Skywork-Reward style rows.
    skywork_ds = Dataset.from_dict(
        {
            "chosen": [
                [{"role": "user", "content": f"Prompt {i}"}, {"role": "assistant", "content": f"Better {i}"}]
                for i in range(128)
            ],
            "rejected": [
                [{"role": "user", "content": f"Prompt {i}"}, {"role": "assistant", "content": f"Worse {i}"}]
                for i in range(128)
            ],
        }
    )
    monkeypatch.setattr(pref_mod, "_PREF_MIN_SUBPROCESS_ROWS", 16)
    monkeypatch.setattr(pref_mod, "_PREF_SUBPROCESS_ROWS_PER_WORKER", 32)

    for ds in (str_prompt_ds, skywork_ds):
        ref_p, ref_fc, ref_fr = pref_mod._render_pref_columns(
            ds, tokenizer, tools_field=None, reasoning_effort_field=None, num_proc=1
        )
        stop = threading.Event()
        bg = threading.Thread(target=stop.wait, daemon=True)
        bg.start()
        try:
            sub_p, sub_fc, sub_fr = pref_mod._render_pref_columns(
                ds, tokenizer, tools_field=None, reasoning_effort_field=None, num_proc=2
            )
        finally:
            stop.set()
            bg.join(timeout=2)
        assert sub_p.to_pylist() == ref_p.to_pylist()
        assert sub_fc.to_pylist() == ref_fc.to_pylist()
        assert sub_fr.to_pylist() == ref_fr.to_pylist()


def test_extract_slim_arrow_table_rejects_non_plain_features() -> None:
    """Non-plain HF decoding features (ClassLabel, Image) are rejected by extract_slim_arrow_table."""
    cls_ds = Dataset.from_dict({"label": [0, 1]}, features=Features({"label": ClassLabel(names=["a", "b"])}))
    assert worker_mod.extract_slim_arrow_table(cls_ds) is None


def test_jinja_subprocess_renders_muse_spark_generation_tag_template(monkeypatch) -> None:
    """The standalone Jinja worker compiles HF ``{% generation %}`` blocks (used by Muse Spark's template)
    identically to transformers' ``apply_chat_template`` instead of failing over to single-core Python."""
    template_path = Path(__file__).resolve().parents[3] / "jinja-templates/muse-spark/muse-spark-fixed-date.jinja"
    template_str = template_path.read_text(encoding="utf-8")
    tokenizer = _build_local_chat_tokenizer()
    tokenizer.chat_template = template_str

    # Direct template compilation in the worker must succeed without TemplateSyntaxError.
    compiled = worker_mod._compile_jinja_template(template_str)
    assert compiled is not None

    rows = [
        [
            {"role": "user", "content": f"Question {i}: what is {i}?"},
            {"role": "assistant", "content": f"The answer is {i}."},
        ]
        for i in range(64)
    ]
    ds = Dataset.from_dict({"messages": rows})
    render_kwargs = {
        "conversation_field": "messages",
        "system_prompt": None,
        "model_supports_system_role": True,
        "interleaved_thinking": False,
        "tools_field": None,
        "reasoning_effort_field": None,
    }
    ref_texts, ref_flags = chat_mod._render_all_rows(ds, tokenizer, render_kwargs, strip_bos_token=None, num_proc=1)

    called = {"count": 0}
    real_run = worker_mod.run_jinja_render_subprocesses

    def _spy(*args, **kwargs):
        called["count"] += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr(chat_mod, "run_jinja_render_subprocesses", _spy)
    monkeypatch.setattr(chat_mod, "_MIN_SUBPROCESS_ROWS", 16)
    monkeypatch.setattr(chat_mod, "_SUBPROCESS_ROWS_PER_WORKER", 16)
    stop = threading.Event()
    bg = threading.Thread(target=stop.wait, daemon=True)
    bg.start()
    try:
        sub_texts, sub_flags = chat_mod._render_all_rows(
            ds, tokenizer, render_kwargs, strip_bos_token=None, num_proc=2
        )
    finally:
        stop.set()
        bg.join(timeout=2)

    assert called["count"] == 1
    assert sub_texts.to_pylist() == ref_texts.to_pylist()
    assert np.array_equal(sub_flags, ref_flags)


def test_jinja_subprocess_offline_grpo_render_matches_batched_and_preserves_columns(monkeypatch) -> None:
    """Offline GRPO zero-torch subprocess rendering matches render_prompt_completions_batch bit-for-bit across
    both standard and ``{% generation %}`` templates, preserves extra columns, and surfaces prefix/image errors."""
    repo_root = Path(__file__).resolve().parents[3]
    muse_spark_template = (repo_root / "jinja-templates/muse-spark/muse-spark-fixed-date.jinja").read_text(
        encoding="utf-8"
    )
    muse_glimmer_template = (repo_root / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text(
        encoding="utf-8"
    )

    n_rows = 560
    prompts = [[{"role": "user", "content": f"Question {i}: what is {i}?"}] for i in range(n_rows)]
    completions = [
        []
        if i == 0
        else [
            [{"role": "assistant", "content": f"Good {i}"}],
            [{"role": "assistant", "content": f"Bad {i}"}],
        ]
        for i in range(n_rows)
    ]
    rewards = [[] if i == 0 else [1.0, 0.0] for i in range(n_rows)]
    ds = Dataset.from_dict({"prompt": prompts, "completions": completions, "rewards": rewards})
    comp_groups = [[("completions", c) for c in comps] for comps in completions]

    for tpl in (_CHAT_TEMPLATE, muse_spark_template, muse_glimmer_template):
        tokenizer = _build_local_chat_tokenizer()
        tokenizer.chat_template = tpl
        ref_prompts, ref_comps = pc_mod.render_prompt_completions_batch(tokenizer, prompts, comp_groups)

        called = {"count": 0}
        real_run = worker_mod.run_jinja_render_subprocesses

        def _spy(*args, _real=real_run, _called=called, **kwargs):
            _called["count"] += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(pc_mod, "run_jinja_render_subprocesses", _spy)
        out_ds = pc_mod.render_offline_grpo_split_fast(ds, tokenizer, num_workers=2)
        assert out_ds is not None
        assert called["count"] == 1
        assert out_ds["prompt"] == ref_prompts
        assert out_ds["completions"] == ref_comps
        assert out_ds["rewards"] == rewards
        assert out_ds.features["prompt"].dtype == "string"

    # Error propagation: image content part in prompt or completions, and prefix-invariant violation in worker.
    tokenizer_plain = _build_local_chat_tokenizer()
    bad_prompts = [[{"role": "user", "content": [{"type": "text", "text": f"ok {i}"}]}] for i in range(560)]
    bad_prompts[-1] = [{"role": "user", "content": [{"type": "image", "image": "img.png"}]}]
    bad_ds = Dataset.from_dict(
        {
            "prompt": bad_prompts,
            "completions": [
                [[{"role": "assistant", "content": [{"type": "text", "text": "reply"}]}]] for _ in range(560)
            ],
        }
    )
    with pytest.raises(ValueError, match="image content part"):
        pc_mod.render_offline_grpo_split_fast(bad_ds, tokenizer_plain, num_workers=2)

    bad_comps = [[[{"role": "assistant", "content": [{"type": "text", "text": "reply"}]}]] for _ in range(560)]
    bad_comps[-1] = [[{"role": "assistant", "content": [{"type": "image", "image": "img.png"}]}]]
    bad_comp_ds = Dataset.from_dict(
        {
            "prompt": [[{"role": "user", "content": [{"type": "text", "text": f"ok {i}"}]}] for i in range(560)],
            "completions": bad_comps,
        }
    )
    with pytest.raises(ValueError, match="image content part"):
        pc_mod.render_offline_grpo_split_fast(bad_comp_ds, tokenizer_plain, num_workers=2)

    # Prefix-invariant violation: template emits message count prefix so template(prompt + comp) != template(prompt)+...
    prefix_bad_tok = _build_local_chat_tokenizer()
    prefix_bad_tok.chat_template = "{{ messages | length }}:{% for m in messages %}{{ m['content'] }}{% endfor %}"
    with pytest.raises(ValueError, match="prefix invariant"):
        pc_mod.render_offline_grpo_split_fast(ds, prefix_bad_tok, num_workers=2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
