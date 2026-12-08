#!/usr/bin/env python3
"""Parity and error-propagation tests for the zero-torch standalone Jinja subprocess renderer."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
from datasets import ClassLabel, Dataset, Features, Json, List, Value
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data import jinja_render_worker as worker_mod
from halo.data.chat_render import render_generation_prompts_batch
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


def test_jinja_subprocess_rlvr_online_matches_batched_and_filters_budget(monkeypatch) -> None:
    """RLVR Online zero-torch subprocess rendering matches render_generation_prompts_batch bit-for-bit across
    string and message-list prompts, Muse Glimmer template, system prompt, and max_prompt_length filtering."""
    repo_root = Path(__file__).resolve().parents[3]
    muse_glimmer_template = (repo_root / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text(
        encoding="utf-8"
    )
    n_rows = 560
    sys_prompt = "Be concise."
    questions = [f"Question {i}: " + ("Explain topic " * (60 if i in (7, 300, 559) else 1)) for i in range(n_rows)]
    answers = [str(i) for i in range(n_rows)]
    str_ds = Dataset.from_dict({"question": questions, "answer": answers})
    conv_ds = Dataset.from_dict(
        {
            "prompt": [[{"role": "user", "content": q}] for q in questions],
            "answer": answers,
        }
    )
    conv_feat = List({"role": Value("string"), "content": Value("string")})
    out_features = Features({"prompt": Value("string"), "conversation": conv_feat, "answer": Value("string")})

    for tpl in (_CHAT_TEMPLATE, muse_glimmer_template):
        tokenizer = _build_local_chat_tokenizer()
        tokenizer.chat_template = tpl
        for ds_in, p_field in ((str_ds, "question"), (conv_ds, "prompt")):
            ref_msgs = [[{"role": "system", "content": sys_prompt}, {"role": "user", "content": q}] for q in questions]
            ref_prompts = render_generation_prompts_batch(tokenizer, ref_msgs, max_prompt_length=80)
            expected_prompts = [p for p in ref_prompts if p is not None and p.strip()]
            expected_convs = [m for p, m in zip(ref_prompts, ref_msgs, strict=True) if p is not None and p.strip()]
            expected_ans = [a for p, a in zip(ref_prompts, answers, strict=True) if p is not None and p.strip()]
            assert len(expected_prompts) == n_rows - 3

            called = {"count": 0}
            real_run = worker_mod.run_jinja_render_subprocesses

            def _spy(*args, _real=real_run, _called=called, **kwargs):
                _called["count"] += 1
                return _real(*args, **kwargs)

            monkeypatch.setattr(pc_mod, "run_jinja_render_subprocesses", _spy)
            out_ds = pc_mod.render_rlvr_online_split_fast(
                ds_in,
                tokenizer,
                features=out_features,
                prompt_field=p_field,
                answer_field="answer",
                system_prompt=sys_prompt,
                max_prompt_length=80,
                num_workers=2,
            )
            assert out_ds is not None
            assert called["count"] == 1
            assert out_ds.features == out_features
            assert out_ds["prompt"] == expected_prompts
            assert out_ds["conversation"] == expected_convs
            assert out_ds["answer"] == expected_ans

    # Edge cases: fixed reasoning_effort, random fallback, Json-feature fallback, missing/int answer, 0 kept rows.
    glimmer_tok = _build_local_chat_tokenizer()
    glimmer_tok.chat_template = muse_glimmer_template
    assert (
        pc_mod.render_rlvr_online_split_fast(
            str_ds,
            glimmer_tok,
            features=out_features,
            prompt_field="question",
            reasoning_effort="random",
            num_workers=2,
        )
        is None
    )
    json_features = Features({"prompt": Value("string"), "conversation": List(Json()), "answer": Value("string")})
    assert (
        pc_mod.render_rlvr_online_split_fast(
            str_ds, glimmer_tok, features=json_features, prompt_field="question", num_workers=2
        )
        is None
    )
    no_ans_ds = Dataset.from_dict(
        {"question": [f"Question {i}" for i in range(n_rows)], "ans_int": list(range(n_rows))}
    )
    low_out = pc_mod.render_rlvr_online_split_fast(
        no_ans_ds,
        glimmer_tok,
        features=out_features,
        prompt_field="question",
        answer_field="ans_int",
        reasoning_effort="low",
        max_prompt_length=80,
        num_workers=2,
    )
    assert low_out is not None
    assert len(low_out) == n_rows
    assert low_out["answer"][:3] == ["0", "1", "2"]
    assert all("Reasoning strength: low" in p for p in low_out["prompt"][:3])

    empty_out = pc_mod.render_rlvr_online_split_fast(
        str_ds,
        glimmer_tok,
        features=out_features,
        prompt_field="question",
        max_prompt_length=1,
        num_workers=2,
    )
    assert empty_out is not None
    assert len(empty_out) == 0
    assert empty_out.features == out_features

    # Error propagation: image content part in a later worker slice surfaces ValueError.
    tokenizer_plain = _build_local_chat_tokenizer()
    bad_prompts = [[{"role": "user", "content": [{"type": "text", "text": f"ok {i}"}]}] for i in range(560)]
    bad_prompts[-1] = [{"role": "user", "content": [{"type": "image", "image": "img.png"}]}]
    bad_ds = Dataset.from_dict({"prompt": bad_prompts, "answer": ["0"] * 560})
    bad_features = Features(
        {"prompt": Value("string"), "conversation": bad_ds.features["prompt"], "answer": Value("string")}
    )
    with pytest.raises(ValueError, match="image content part"):
        pc_mod.render_rlvr_online_split_fast(
            bad_ds,
            tokenizer_plain,
            features=bad_features,
            prompt_field="prompt",
            answer_field="answer",
            system_prompt=None,
            max_prompt_length=64,
            num_workers=2,
        )


def test_fast_meta_muse_template_renderers_match_jinja_bit_for_bit() -> None:
    """Pure-Python Meta Muse fast-path renderers match compiled Jinja2 bit-for-bit across all standard cases
    and return None (falling back to Jinja2) on every non-standard message field."""
    repo_root = Path(__file__).resolve().parents[3]
    spark_tpl = (repo_root / "jinja-templates/muse-spark/muse-spark-fixed-date.jinja").read_text(encoding="utf-8")
    glimmer_tpl = (repo_root / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text(
        encoding="utf-8"
    )
    std_convs = [
        [],
        [{"role": "user", "content": "Hello!"}],
        [
            {"role": "user", "content": "Check <|eot|> <image> <video> <audio> tags."},
            {"role": "assistant", "content": "Escaped <|start|> ok."},
            {"role": "user", "content": ""},
            {"role": "assistant", "content": None},
        ],
        [
            {
                "role": "system",
                "content": "Use Reasoning effort: low. Reasoning Effort / reasoning effort / REASONING EFFORT.",
            },
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
        ],
        [
            {"role": "system", "content": "Keep reasoning strength: medium."},
            {"role": "user", "content": "Q2"},
            {"role": "user", "content": "Q3"},
            {"role": "assistant", "content": "A2"},
            {"role": "assistant", "content": "A3"},
        ],
    ]
    fallback_convs = [
        [{"role": "user", "content": [{"type": "text", "text": "part"}]}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "think"}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "recipient": "commentary"}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "end_turn": False}],
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]},
        ],
        [{"role": "tool", "name": "f", "content": "out"}],
    ]

    for tpl, efforts in ((spark_tpl, (None, "low", "high", "xhigh")), (glimmer_tpl, (None, "low", "medium", "high"))):
        compiled = worker_mod._compile_jinja_template(tpl)
        for add_gen in (False, True):
            for effort in efforts:
                for cur_date in (None, "2026-06-01"):
                    ctx = {
                        **worker_mod._BASE_RENDER_KWARGS,
                        "bos_token": "<|endoftext|>",
                        "add_generation_prompt": add_gen,
                    }
                    if effort is not None:
                        ctx["reasoning_effort"] = effort
                    if cur_date is not None:
                        ctx["current_date"] = cur_date
                    fast = worker_mod.build_fast_template_renderer(tpl, ctx)
                    assert fast is not None
                    for conv in std_convs:
                        got = fast(conv)
                        expected = compiled.render(messages=conv, **ctx)
                        assert got == expected, f"Mismatch for add_gen={add_gen} effort={effort} conv={conv}"
                    for conv in fallback_convs:
                        assert fast(conv) is None, f"Expected fallback None for {conv}"
        # Spark-specific developer role and render_timestamp fallback.
        if tpl is spark_tpl:
            ctx = {**worker_mod._BASE_RENDER_KWARGS, "bos_token": "<|endoftext|>"}
            fast = worker_mod.build_fast_template_renderer(tpl, ctx)
            assert fast is not None
            dev_conv = [{"role": "developer", "content": "Dev rules"}, {"role": "user", "content": "hi"}]
            assert fast(dev_conv) == compiled.render(messages=dev_conv, **ctx)
            ts_conv = [{"role": "user", "content": "hi", "render_timestamp": True, "timestamp": "2026-01-01"}]
            assert fast(ts_conv) is None


def test_in_process_fast_offline_grpo_and_rlvr_online_cover_small_splits_and_fallback() -> None:
    """In-process pure-Python Meta Muse renderers handle small (<512-row) Offline GRPO and Online RLVR splits
    bit-for-bit without spawning subprocesses, and return None cleanly on reasoning_content rows."""
    repo_root = Path(__file__).resolve().parents[3]
    spark_tpl = (repo_root / "jinja-templates/muse-spark/muse-spark-fixed-date.jinja").read_text(encoding="utf-8")
    glimmer_tpl = (repo_root / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text(
        encoding="utf-8"
    )
    n_rows = 12  # Below _MIN_OFFLINE_GRPO_SUBPROCESS_ROWS (512): tests small-split in-process fast path.
    prompts = [[{"role": "user", "content": f"Question {i}"}] for i in range(n_rows)]
    completions = [
        [[{"role": "assistant", "content": f"Good {i}"}], [{"role": "assistant", "content": f"Bad {i}"}]]
        for i in range(n_rows)
    ]
    offline_ds = Dataset.from_dict({"prompt": prompts, "completions": completions})
    comp_groups = [[("completions", c) for c in comps] for comps in completions]

    questions = [f"Question {i}: Explain topic" for i in range(n_rows)]
    answers = [str(i) for i in range(n_rows)]
    rlvr_ds = Dataset.from_dict({"question": questions, "answer": answers})
    conv_feat = List({"role": Value("string"), "content": Value("string")})
    rlvr_features = Features({"prompt": Value("string"), "conversation": conv_feat, "answer": Value("string")})

    for tpl in (spark_tpl, glimmer_tpl):
        tok = _build_local_chat_tokenizer()
        tok.chat_template = tpl
        ref_p, ref_c = pc_mod.render_prompt_completions_batch(tok, prompts, comp_groups)
        got_off = pc_mod.render_offline_grpo_split_fast(offline_ds, tok, num_workers=1)
        assert got_off is not None
        assert got_off["prompt"] == ref_p
        assert got_off["completions"] == ref_c

        ref_msgs = [[{"role": "system", "content": "Be concise."}, {"role": "user", "content": q}] for q in questions]
        ref_gen = render_generation_prompts_batch(tok, ref_msgs, max_prompt_length=512)
        assert all(p is not None for p in ref_gen)
        got_rlvr = pc_mod.render_rlvr_online_split_fast(
            rlvr_ds,
            tok,
            features=rlvr_features,
            prompt_field="question",
            answer_field="answer",
            system_prompt="Be concise.",
            max_prompt_length=512,
            num_workers=1,
        )
        assert got_rlvr is not None
        assert got_rlvr["prompt"] == ref_gen
        assert got_rlvr["conversation"] == ref_msgs
        assert got_rlvr["answer"] == answers

        # Tight max_prompt_length must drop over-budget rows identically to render_generation_prompts_batch.
        ref_tight = [p for p in render_generation_prompts_batch(tok, ref_msgs, max_prompt_length=5) if p is not None]
        got_tight = pc_mod.render_rlvr_online_split_fast(
            rlvr_ds,
            tok,
            features=rlvr_features,
            prompt_field="question",
            answer_field="answer",
            system_prompt="Be concise.",
            max_prompt_length=5,
            num_workers=1,
        )
        assert got_tight is not None
        assert list(got_tight["prompt"]) == ref_tight

    # Sampling probe falls back to None (multi-worker Jinja) when rows carry reasoning_content.
    reason_ds = Dataset.from_dict(
        {
            "prompt": prompts,
            "completions": [
                [[{"role": "assistant", "content": f"Ans {i}", "reasoning_content": "step"}]] for i in range(n_rows)
            ],
        }
    )
    tbl = worker_mod.extract_slim_arrow_table(reason_ds)
    assert tbl is not None
    assert (
        worker_mod.render_offline_grpo_table_in_process_fast(
            tbl, template_str=glimmer_tpl, special_tokens={"bos_token": "<|endoftext|>"}, wire_form_ok=True
        )
        is None
    )
    # End-to-end small-split fallback renders in-process via lazy Jinja2 without spawning a 1-worker subprocess.
    tok_glimmer = _build_local_chat_tokenizer()
    tok_glimmer.chat_template = glimmer_tpl
    reason_groups = [[("completions", c) for c in comps] for comps in reason_ds["completions"]]
    ref_rp, ref_rc = pc_mod.render_prompt_completions_batch(tok_glimmer, prompts, reason_groups)
    got_reason = pc_mod.render_offline_grpo_split_fast(reason_ds, tok_glimmer, num_workers=1)
    assert got_reason is not None
    assert got_reason["prompt"] == ref_rp
    assert got_reason["completions"] == ref_rc


def test_extract_jinja_render_spec_skips_jinja_compile_on_muse_fast_path(monkeypatch) -> None:
    """Verified Meta Muse fast-path templates bypass eager Jinja2 sandbox compilation in extract_jinja_render_spec."""
    repo_root = Path(__file__).resolve().parents[3]
    for rel in (
        "jinja-templates/muse-spark/muse-spark-fixed-date.jinja",
        "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
    ):
        tpl = (repo_root / rel).read_text(encoding="utf-8")
        tok = _build_local_chat_tokenizer()
        tok.chat_template = tpl
        probe = [[{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "World"}]]
        expected = [tok.apply_chat_template(probe[0], tokenize=False, add_generation_prompt=False)]
        monkeypatch.setattr(
            worker_mod,
            "_compile_jinja_template",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not compile Jinja on Muse fast path")),
        )
        spec = worker_mod.extract_jinja_render_spec(
            tok,
            sample_conversations=probe,
            expected_renders=expected,
            static_kwargs={"add_generation_prompt": False},
        )
        assert spec is not None and spec[0] == tpl


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
