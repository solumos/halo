#!/usr/bin/env python3
"""Prompt+completion tokenization under the two length budgets, on fixtures recorded from SMPO's joint tokenizer and
offline GRPO's per-completion one, both of which cut completions plainly at ``max_completion_length``."""

import copy
from functools import partial

import pytest
from datasets import Dataset

from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.preferences import (
    prepare_generative_dataset,
    prepare_preference_datasets,
    render_preference_batch,
    render_preference_row,
)
from halo.data.pipeline.prompt_completion import (
    render_prompt_completions_batch,
    tokenize_completions_jointly,
    tokenize_prompt_completions,
)
from halo.data.pipeline.text_rows import prepare_generative_batch, prepare_generative_row
from scripts.training.grpo.offline import render_offline_grpo_batch, render_offline_grpo_row
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

BOS, EOS, END, MERGED = 1, 2, 3, 4

# Multi-character spellings the stub tokenizes to one id; "ab" is the merge a prompt boundary can split.
SPECIALS = {"<s>": BOS, "</s>": EOS, "<end>": END, "ab": MERGED}

QWEN_PROMPT = "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n"
# The first merges its leading "\n" with the prompt's last one; the second ends without a terminator.
QWEN_COMPLETIONS = ("\nFour<|im_end|>\n", "Five is the answer")
QWEN_IM_END = 151645


class CharTokenizer:
    """One id per character (its code point) but the :data:`SPECIALS`; ``adds_bos`` makes the post-processor emit
    BOS (Llama-style), otherwise BOS is nominal (gpt-oss-style). Truncation follows HF: ``max_length=None`` cuts at
    ``model_max_length``."""

    bos_token_id = BOS
    model_max_length = 3

    def __init__(self, adds_bos=False, truncation_side="right", eos_token_id=EOS):
        self.adds_bos = adds_bos
        self.truncation_side = truncation_side
        self.eos_token_id = eos_token_id

    def __call__(self, text, add_special_tokens=True, truncation=False, max_length=None):
        ids = []
        while text:
            special = next((spelling for spelling in SPECIALS if text.startswith(spelling)), text[0])
            ids.append(SPECIALS[special] if special in SPECIALS else ord(special))
            text = text[len(special) :]
        if truncation:
            bound = self.model_max_length if max_length is None else max_length
            ids = ids[:bound] if self.truncation_side == "right" else ids[-bound:]
        return {"input_ids": [BOS] + ids if add_special_tokens and self.adds_bos else ids}

    def decode(self, ids):
        names = {token_id: spelling for spelling, token_id in SPECIALS.items()} | {MERGED: "[ab]"}
        return "".join(names.get(token_id, chr(token_id)) for token_id in ids)


def _case(prompt, completions, expected_prompt, expected_completions, *, joint, tokenizer=None, **kwargs):
    budgets = {"max_prompt_length": None, "max_completion_length": None, "truncation_mode": "keep_end"} | kwargs
    return pytest.param(
        tokenizer or {},
        prompt,
        completions,
        {"joint_boundary": joint, **budgets},
        expected_prompt,
        expected_completions,
    )


SMPO = {"joint": True}
OFFLINE = {"joint": False}
POST_PROCESSOR_BOS = {"adds_bos": True}

CASES = {
    "joint-no-merge": _case("xyz", ["qq", "rr"], "xyz", ["qq</s>", "rr</s>"], **SMPO),
    "joint-merge-one-side": _case("xya", ["bz", "qq"], "xy", ["[ab]z</s>", "aqq</s>"], **SMPO),
    "joint-merge-both-sides-no-eos": _case(
        "xya", ["bz", "bq"], "xy", ["[ab]z", "[ab]q"], tokenizer={"eos_token_id": None}, **SMPO
    ),
    "joint-bos-keep-start": _case(
        "wxyz",
        ["q", "r"],
        "<s>wx",
        ["q</s>", "r</s>"],
        tokenizer=POST_PROCESSOR_BOS,
        max_prompt_length=3,
        truncation_mode="keep_start",
        **SMPO,
    ),
    "joint-bos-keep-end": _case(
        "wxyz", ["q", "r"], "xyz", ["q</s>", "r</s>"], tokenizer=POST_PROCESSOR_BOS, max_prompt_length=3, **SMPO
    ),
    "joint-eos-fills-cap": _case("p", ["qq", "rr"], "p", ["qq</s>", "rr</s>"], max_completion_length=3, **SMPO),
    "joint-terminators": _case(
        "p",
        ["qq</s>\n", "rr<end>"],
        "p",
        ["qq</s>", "rr<end>"],
        max_completion_length=3,
        eos_token_ids=frozenset({EOS, END}),
        **SMPO,
    ),
    "joint-over-cap": _case("p", ["qrst", "u"], "p", ["qrs", "u</s>"], max_completion_length=3, **SMPO),
    "joint-content-fills-cap": _case("p", ["qqq", "u"], "p", ["qqq", "u</s>"], max_completion_length=3, **SMPO),
    "joint-zero-caps": _case(
        "pp", ["qrst", "u"], "pp", ["qrst</s>", "u</s>"], max_prompt_length=0, max_completion_length=0, **SMPO
    ),
    "joint-empty-prompt-bos": _case("", ["q", "r"], "<s>", ["q</s>", "r</s>"], tokenizer=POST_PROCESSOR_BOS, **SMPO),
    "alone-no-merge": _case("xya", ["bz"], "xya", ["bz</s>"], **OFFLINE),
    "alone-bos-within-budget": _case(
        "xy", ["q"], "<s>xy", ["q</s>"], tokenizer=POST_PROCESSOR_BOS, max_prompt_length=3, **OFFLINE
    ),
    "alone-bos-at-full-budget": _case(
        "xyz", ["q"], "xyz", ["q</s>"], tokenizer=POST_PROCESSOR_BOS, max_prompt_length=3, **OFFLINE
    ),
    "alone-prompt-keeps-end": _case("vwxyz", ["q"], "xyz", ["q</s>"], max_prompt_length=3, **OFFLINE),
    "alone-cuts": _case("p", ["qq", "qqq", "qrst"], "p", ["qq</s>", "qqq", "qrs"], max_completion_length=3, **OFFLINE),
    "alone-terminators": _case(
        "p", ["qq</s>\n", "rr<end>"], "p", ["qq</s>\n", "rr<end>"], eos_token_ids=frozenset({EOS, END}), **OFFLINE
    ),
    "alone-terminator-cut": _case("p", ["qq</s>\n"], "p", ["qq</s>"], max_completion_length=3, **OFFLINE),
    "alone-left-truncation-side": _case(
        "p", ["qrst"], "p", ["rst"], tokenizer={"truncation_side": "left"}, max_completion_length=3, **OFFLINE
    ),
    "alone-unset-caps": _case("vwxyz", ["qrst"], "vwxyz", ["qrst</s>"], max_prompt_length=0, **OFFLINE),
    "alone-empty-prompt-bos": _case("", ["q"], "<s>", ["q</s>"], tokenizer=POST_PROCESSOR_BOS, **OFFLINE),
}


def _tokenize_stub(tokenizer_kwargs, prompt, completions, kwargs):
    tokenizer = CharTokenizer(**tokenizer_kwargs)
    prompt_ids, completion_ids = tokenize_prompt_completions(
        prompt, completions, tokenizer, **{"eos_token_ids": frozenset(), **kwargs}
    )
    return tokenizer.decode(prompt_ids), [tokenizer.decode(ids) for ids in completion_ids]


@pytest.mark.parametrize(
    ("tokenizer_kwargs", "prompt", "completions", "kwargs", "expected_prompt", "expected_completions"),
    list(CASES.values()),
    ids=list(CASES),
)
def test_stub_fixture(tokenizer_kwargs, prompt, completions, kwargs, expected_prompt, expected_completions):
    assert _tokenize_stub(tokenizer_kwargs, prompt, completions, kwargs) == (expected_prompt, expected_completions)


# The joint cases whose boundary merges, so the split moves one prompt token into the completions.
MERGING_JOINT_CASES = {"joint-merge-one-side", "joint-merge-both-sides-no-eos"}


@pytest.mark.parametrize("case", [name for name in CASES if name.startswith("joint-")])
def test_jointly_tokenized_completions_count_the_moved_prompt_tokens(case):
    """A prompt tokenized elsewhere (the VLM collator's) gets the joint completions unchanged, and the count of
    prompt tokens they start with, which that prompt must drop."""
    tokenizer_kwargs, prompt, completions, kwargs, _, expected_completions = CASES[case].values
    tokenizer = CharTokenizer(**tokenizer_kwargs)
    completion_ids, overlap = tokenize_completions_jointly(
        prompt,
        completions,
        tokenizer,
        max_completion_length=kwargs["max_completion_length"],
        eos_token_ids=kwargs.get("eos_token_ids", frozenset()),
    )
    assert [tokenizer.decode(ids) for ids in completion_ids] == expected_completions
    assert overlap == int(case in MERGING_JOINT_CASES)


QWEN_CASES = {
    "joint-merge": (
        {"joint_boundary": True, "max_prompt_length": None, "max_completion_length": None},
        [151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, 151645, 198, 151644, 77091],
        [[271, 26972, 151645, 198], [198, 37020, 374, 279, 4226, 151645]],
    ),
    "joint-cuts": (
        {"joint_boundary": True, "max_prompt_length": 4, "max_completion_length": 3},
        [151645, 198, 151644, 77091],
        [[271, 26972, 151645], [198, 37020, 374]],
    ),
    "alone-cuts": (
        {"joint_boundary": False, "max_prompt_length": 6, "max_completion_length": 3},
        [30, 151645, 198, 151644, 77091, 198],
        [[198, 26972, 151645], [37020, 374, 279]],
    ),
    "alone-cuts-left-truncation-side": (
        {"joint_boundary": False, "max_prompt_length": 6, "max_completion_length": 3, "truncation_side": "left"},
        [30, 151645, 198, 151644, 77091, 198],
        [[26972, 151645, 198], [374, 279, 4226]],
    ),
}


@pytest.mark.parametrize(
    ("kwargs", "expected_prompt", "expected_completions"), list(QWEN_CASES.values()), ids=list(QWEN_CASES)
)
def test_hf_tokenizer_fixture(kwargs, expected_prompt, expected_completions):
    kwargs = {"truncation_side": "right", "truncation_mode": "keep_end"} | kwargs
    tokenizer = copy.deepcopy(load_cached_tokenizer(QWEN3_0_6B))
    tokenizer.truncation_side = kwargs.pop("truncation_side")
    prompt_ids, completion_ids = tokenize_prompt_completions(
        QWEN_PROMPT, QWEN_COMPLETIONS, tokenizer, eos_token_ids=frozenset({QWEN_IM_END}), **kwargs
    )
    assert (prompt_ids, completion_ids) == (expected_prompt, expected_completions)


def test_split_jointly_batches_fast_tokenizer_in_one_call():
    """Fast tokenizers encode prompt and all prompt+completion strings in one batched call, matching unbatched."""

    class _BatchedFastCharTokenizer(CharTokenizer):
        is_fast = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls: list[object] = []

        def __call__(self, text, **kwargs):
            self.calls.append(text)
            if isinstance(text, list):
                return {
                    "input_ids": [
                        super(_BatchedFastCharTokenizer, self).__call__(t, **kwargs)["input_ids"] for t in text
                    ]
                }
            return super().__call__(text, **kwargs)

    fast_tok = _BatchedFastCharTokenizer()
    slow_tok = CharTokenizer()
    got = tokenize_prompt_completions(
        "xa",
        ("by", "cz"),
        fast_tok,
        max_prompt_length=None,
        max_completion_length=None,
        truncation_mode="keep_end",
        joint_boundary=True,
        eos_token_ids=frozenset({fast_tok.eos_token_id}),
    )
    ref = tokenize_prompt_completions(
        "xa",
        ("by", "cz"),
        slow_tok,
        max_prompt_length=None,
        max_completion_length=None,
        truncation_mode="keep_end",
        joint_boundary=True,
        eos_token_ids=frozenset({slow_tok.eos_token_id}),
    )
    assert got == ref
    # Expect exactly 1 batched list call (plus the 1 empty-string probe from lacks_emitted_bos).
    batched_calls = [c for c in fast_tok.calls if isinstance(c, list)]
    assert batched_calls == [["xa", "xaby", "xacz"]]


def test_batched_preference_offline_grpo_and_generative_render_parity(monkeypatch, tmp_path):
    """Batched preference, offline GRPO, and generative renders match single-row helpers bit-for-bit using a single
    batched apply_chat_template call."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tok = load_cached_tokenizer(QWEN3_0_6B)

    pref_rows = [
        {
            "prompt": [{"role": "user", "content": f"Question {i}?"}],
            "chosen": [{"role": "assistant", "content": f"Good answer {i}."}],
            "rejected": [{"role": "assistant", "content": f"Bad answer {i}."}],
        }
        for i in range(4)
    ]
    pref_batch = {k: [r[k] for r in pref_rows] for k in pref_rows[0]}

    batched_template_calls = 0
    orig_apply = tok.apply_chat_template

    def _spy(convs, *args, **kwargs):
        nonlocal batched_template_calls
        if isinstance(convs, list) and convs and isinstance(convs[0], list):
            batched_template_calls += 1
        return orig_apply(convs, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(tok, "apply_chat_template", _spy)
        got_pref = render_preference_batch(pref_batch, tok)
    assert batched_template_calls == 1
    ref_pref = [render_preference_row(copy.deepcopy(r), tok) for r in pref_rows]
    for col in ("prompt", "chosen", "rejected"):
        assert got_pref[col] == [r[col] for r in ref_pref]

    # Offline GRPO batch parity + single batched apply_chat_template call.
    grpo_rows = [
        {
            "prompt": [{"role": "user", "content": f"Solve {i}"}],
            "completions": [
                [{"role": "assistant", "content": f"Ans A {i}"}],
                [{"role": "assistant", "content": f"Ans B {i}"}],
            ],
        }
        for i in range(3)
    ]
    grpo_batch = {k: [r[k] for r in grpo_rows] for k in grpo_rows[0]}
    batched_template_calls = 0
    with monkeypatch.context() as mp:
        mp.setattr(tok, "apply_chat_template", _spy)
        got_grpo = render_offline_grpo_batch(grpo_batch, tok, None, None)
    assert batched_template_calls == 1
    ref_grpo = [render_offline_grpo_row(copy.deepcopy(r), tok, None, None) for r in grpo_rows]
    assert got_grpo["prompt"] == [r["prompt"] for r in ref_grpo]
    assert got_grpo["completions"] == [r["completions"] for r in ref_grpo]

    # Generative batch parity without cross-row padding across None, 0, and bounded caps + left truncation.
    gen_batch = {"prompt": [r["prompt"] for r in pref_rows]}
    for side in ("right", "left"):
        tok.truncation_side = side
        for cap in (None, 0, 12):
            got_gen = prepare_generative_batch(gen_batch, tok, max_length=cap)
            ref_gen = [prepare_generative_row({"prompt": r["prompt"]}, tok, max_length=cap) for r in pref_rows]
            assert got_gen["input_ids"] == [r["input_ids"] for r in ref_gen]
            assert got_gen["attention_mask"] == [r["attention_mask"] for r in ref_gen]
    tok.truncation_side = "right"

    # Skywork-Reward (no prompt column) + extra margin column preservation via Dataset.map(..., batched=True).
    skywork = Dataset.from_list(
        [
            {
                "chosen": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "good"}],
                "rejected": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "bad"}],
                "margin": 0.5,
            }
        ]
    )
    tr_out, ev_out = prepare_preference_datasets(skywork, skywork, tok, num_proc=1)
    assert (
        tr_out[0]["margin"] == 0.5 and "prompt" in tr_out.column_names and ev_out[0]["chosen"] == tr_out[0]["chosen"]
    )
    gen_out = prepare_generative_dataset(skywork, tok, max_prompt_length=64, num_proc=1)
    assert len(gen_out[0]["input_ids"]) > 0

    # Single-row empty completions, length validation, and cache-key fingerprinting.
    p_one, c_one = render_prompt_completions_batch(tok, [pref_rows[0]["prompt"]], [[]])
    assert len(p_one) == 1 and c_one == [[]]
    assert render_prompt_completions_batch(tok, [], []) == ([], [])
    with pytest.raises(ValueError, match="equal length"):
        render_prompt_completions_batch(tok, [pref_rows[0]["prompt"]], [[]], template_kwargs_list=[])
    assert map_cache_file_name(
        "map", partial(render_preference_batch, tokenizer=tok), skywork, "pref", {"batched": True}
    ).endswith(".arrow")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
