"""CPU parity tests for direct preallocated tensor collation across SMPO, DPO, KTO, Reward, Offline GRPO, and Self-Distill."""

from __future__ import annotations

import types
import warnings

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer as RustTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from trl.trainer.dpo_trainer import DataCollatorForPreference as TRLDPODataCollatorForPreference
from trl.trainer.kto_trainer import DataCollatorForUnpairedPreference as TRLDataCollatorForUnpairedPreference
from trl.trainer.reward_trainer import DataCollatorForPreference as TRLRewardDataCollatorForPreference
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling as TRLDataCollatorForLanguageModeling
from trl.trainer.utils import pad

from halo.data.collators.classification import ClassificationDataCollatorWithPadding
from halo.data.collators.offline_grpo import (
    REF_PER_TOKEN_LOGPS_COLUMN,
    OfflineGRPOCPDataCollatorWithPadding,
    OfflineGRPODataCollatorWithPadding,
)
from halo.data.collators.packing import DataCollatorForCompletionOnlyLMWithPacking, DataCollatorWithPacking
from halo.data.collators.padded import (
    DataCollatorForCausalLMWithPadding,
    DataCollatorForLanguageModelingWithVarlen,
    _try_collate_padded_direct,
    _try_collate_trl_lm_direct,
)
from halo.data.collators.preference import (
    DirectDataCollatorForDPOPreference,
    DirectDataCollatorForRewardPreference,
    DirectDataCollatorForUnpairedPreference,
)
from halo.data.collators.self_distill import SelfDistillTextCollator
from halo.data.collators.smpo import DataCollatorForSMPO
from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SELF_DISTILL_SPAN_POLICY,
    InjectedBlock,
    SpanBounds,
    build_span_labels,
    mask_batch_to_completion_spans,
    resolve_spans_or_warn,
)
from halo.data.preprocessed.bpe_encoder import build_chat_labels_array
from halo.kernels.logprobs import LABEL_IGNORE_INDEX


def test_smpo_collator_matches_trl_pad_exactly():
    pad_id = 99
    examples = [
        {"prompt_input_ids": [1, 2], "chosen_input_ids": [10, 11, 12], "rejected_input_ids": [20]},
        {"prompt_input_ids": [3, 4, 5, 6], "chosen_input_ids": [13], "rejected_input_ids": [21, 22, 23, 24]},
        {
            "prompt_input_ids": torch.tensor([7], dtype=torch.long),
            "chosen_input_ids": torch.tensor([14, 15], dtype=torch.long),
            "rejected_input_ids": torch.tensor([25, 26], dtype=torch.long),
        },
    ]
    got = DataCollatorForSMPO(pad_token_id=pad_id)(examples)

    for side, pside in (("prompt", "left"), ("chosen", "right"), ("rejected", "right")):
        tensors = [torch.as_tensor(ex[f"{side}_input_ids"], dtype=torch.long) for ex in examples]
        exp_ids = pad(tensors, padding_value=pad_id, padding_side=pside)
        exp_mask = pad([torch.ones_like(t) for t in tensors], padding_value=0, padding_side=pside)
        assert torch.equal(got[f"{side}_input_ids"], exp_ids)
        assert torch.equal(got[f"{side}_attention_mask"], exp_mask)
        assert got[f"{side}_input_ids"].dtype == exp_ids.dtype
        assert got[f"{side}_attention_mask"].dtype == exp_mask.dtype


@pytest.mark.parametrize("with_ref", [False, True])
def test_offline_grpo_collator_matches_trl_pad_including_empty_completion(with_ref):
    pad_id = 7
    features = [
        {
            "prompt_input_ids": [1, 2],
            "completion_input_ids": [10, 11, 12],
            "group_id": 0,
            "group_size": 2,
            "advantage": 1.0,
        },
        {
            "prompt_input_ids": [3, 4, 5, 6],
            "completion_input_ids": [],
            "group_id": 0,
            "group_size": 2,
            "advantage": -1.0,
        },
        {"prompt_input_ids": [8], "completion_input_ids": [13], "group_id": 1, "group_size": 1, "advantage": 0.5},
    ]
    if with_ref:
        features[0][REF_PER_TOKEN_LOGPS_COLUMN] = [-0.5, -1.0, -1.5]
        features[1][REF_PER_TOKEN_LOGPS_COLUMN] = []
        features[2][REF_PER_TOKEN_LOGPS_COLUMN] = [-0.25]

    got = OfflineGRPODataCollatorWithPadding(pad_token_id=pad_id)(features)

    p_list = [torch.tensor(f["prompt_input_ids"], dtype=torch.long) for f in features]
    c_list = [torch.tensor(f["completion_input_ids"] or [pad_id], dtype=torch.long) for f in features]
    cm_list = [
        torch.zeros_like(t) if not f["completion_input_ids"] else torch.ones_like(t)
        for t, f in zip(c_list, features, strict=True)
    ]
    assert torch.equal(got["prompt_input_ids"], pad(p_list, padding_value=pad_id, padding_side="left"))
    assert torch.equal(
        got["prompt_attention_mask"], pad([torch.ones_like(t) for t in p_list], padding_value=0, padding_side="left")
    )
    assert torch.equal(got["completion_input_ids"], pad(c_list, padding_value=pad_id))
    assert torch.equal(got["completion_attention_mask"], pad(cm_list, padding_value=0))
    if with_ref:
        ref_list = [torch.tensor(f[REF_PER_TOKEN_LOGPS_COLUMN] or [0.0], dtype=torch.float32) for f in features]
        assert torch.equal(got[REF_PER_TOKEN_LOGPS_COLUMN], pad(ref_list, padding_value=0))


@pytest.mark.parametrize("with_ref", [False, True])
def test_offline_grpo_cp_collator_layout_and_empty_completion(with_ref):
    pad_id = 7
    features = [
        {
            "prompt_input_ids": [1, 2],
            "completion_input_ids": [10, 11],
            "group_id": 0,
            "group_size": 2,
            "advantage": 1.0,
        },
        {"prompt_input_ids": [3, 4, 5], "completion_input_ids": [], "group_id": 0, "group_size": 2, "advantage": -1.0},
    ]
    if with_ref:
        features[0][REF_PER_TOKEN_LOGPS_COLUMN] = [-0.5, -1.5]
        features[1][REF_PER_TOKEN_LOGPS_COLUMN] = []

    got = OfflineGRPOCPDataCollatorWithPadding(pad_token_id=pad_id, cp_size=4)(features)
    assert got["input_ids"].shape == (2, 4)
    assert got["input_ids"][0].tolist() == [1, 2, 10, 11]
    assert got["attention_mask"][0].tolist() == [1, 1, 1, 1]
    assert got["labels"][0].tolist() == [LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, 10, 11]
    assert got["input_ids"][1].tolist() == [3, 4, 5, pad_id]
    assert got["attention_mask"][1].tolist() == [1, 1, 1, 0]
    assert got["labels"][1].tolist() == [LABEL_IGNORE_INDEX] * 4
    if with_ref:
        assert got[REF_PER_TOKEN_LOGPS_COLUMN][0].tolist() == [0.0, 0.0, -0.5, -1.5]
        assert got[REF_PER_TOKEN_LOGPS_COLUMN][1].tolist() == [0.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_self_distill_text_collator_pad_matches_trl_pad(padding_side):
    collator = object.__new__(SelfDistillTextCollator)
    collator.tokenizer = types.SimpleNamespace(padding_side=padding_side, pad_token_id=42)
    rows = [
        {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
        {"input_ids": [4], "labels": [4]},
        {"input_ids": [5, 6, 7, 8, 9], "labels": [-100, -100, 7, 8, 9]},
    ]
    got = collator._pad(rows, "")

    id_tensors = [torch.tensor(r["input_ids"], dtype=torch.long) for r in rows]
    lbl_tensors = [torch.tensor(r["labels"], dtype=torch.long) for r in rows]
    assert torch.equal(got["input_ids"], pad(id_tensors, padding_value=42, padding_side=padding_side))
    assert torch.equal(got["attention_mask"], pad([torch.ones_like(t) for t in id_tensors], padding_side=padding_side))
    assert torch.equal(got["labels"], pad(lbl_tensors, padding_value=LABEL_IGNORE_INDEX, padding_side=padding_side))


@pytest.mark.parametrize("pad_to_multiple_of", [None, 8])
@pytest.mark.parametrize("with_labels", [False, True])
def test_trl_lm_varlen_collator_matches_trl_parent(pad_to_multiple_of, with_labels):
    pad_id = 7
    rows = [
        {"input_ids": [1, 2, 7, 4]},
        {"input_ids": [5, 6]},
    ]
    if with_labels:
        rows[0]["labels"] = [LABEL_IGNORE_INDEX, 2, 7, 4]
        rows[1]["labels"] = [LABEL_IGNORE_INDEX, 6]

    fast = _try_collate_trl_lm_direct(
        rows,
        pad_token_id=pad_id,
        pad_to_multiple_of=pad_to_multiple_of,
        padding_free=False,
        return_tensors="pt",
        return_position_ids=False,
    )
    assert fast is not None
    got = DataCollatorForLanguageModelingWithVarlen(pad_token_id=pad_id, pad_to_multiple_of=pad_to_multiple_of)(
        [dict(r) for r in rows]
    )
    ref = TRLDataCollatorForLanguageModeling(pad_token_id=pad_id, pad_to_multiple_of=pad_to_multiple_of)(
        [dict(r) for r in rows]
    )
    assert set(got) == set(ref)
    for key in ref:
        assert torch.equal(got[key], ref[key]), key

    # All-ones attention_mask and 1-row unpadded varlen set also take the direct path cleanly.
    one_row = [{"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}]
    if with_labels:
        one_row[0]["labels"] = [LABEL_IGNORE_INDEX, 2, 3]
    assert (
        _try_collate_trl_lm_direct(
            one_row,
            pad_token_id=pad_id,
            pad_to_multiple_of=None,
            padding_free=False,
            return_tensors="pt",
            return_position_ids=False,
        )
        is not None
    )
    one_got = DataCollatorForLanguageModelingWithVarlen(pad_token_id=pad_id)([dict(one_row[0])])
    assert one_got["max_length_q"] == 3 and one_got["cu_seq_lens_q"].tolist() == [0, 3]

    # Fallback when completion_mask or non-all-ones attention_mask is present.
    assert (
        _try_collate_trl_lm_direct(
            [{"input_ids": [1, 2], "completion_mask": [0, 1]}],
            pad_token_id=pad_id,
            pad_to_multiple_of=None,
            padding_free=False,
            return_tensors="pt",
            return_position_ids=False,
        )
        is None
    )
    assert (
        _try_collate_trl_lm_direct(
            [{"input_ids": [1, 2], "attention_mask": [1, 0]}],
            pad_token_id=pad_id,
            pad_to_multiple_of=None,
            padding_free=False,
            return_tensors="pt",
            return_position_ids=False,
        )
        is None
    )


@pytest.mark.parametrize("policy", [PADDED_SPAN_POLICY, PACKED_SPAN_POLICY, SELF_DISTILL_SPAN_POLICY])
@pytest.mark.parametrize("last_only", [False, True])
def test_c99_chat_labels_match_python_across_all_policies_and_last_only(policy, last_only):
    """C99 build_chat_labels_array matches Python resolve_spans_or_warn across sequential, bounded, and last-only."""
    resp = [10, 11]
    eos = frozenset({2, 20})
    sb = SpanBounds(turn_opener=10, injected_block=InjectedBlock(opener=20, head=21, closer=22))
    sequences = [
        # Two assistant turns, both closed
        [10, 50, 5, 10, 11, 30, 31, 2, 10, 50, 6, 10, 11, 40, 41, 2],
        # First turn closed, second turn truncated (no terminator)
        [10, 50, 5, 10, 11, 30, 2, 10, 50, 6, 10, 11, 40, 41],
        # Injected tool-reply block inside final assistant turn followed by resumed span
        [10, 50, 5, 10, 11, 30, 20, 70, 22, 21, 71, 22, 40, 41, 2],
        # No marker at all
        [1, 3, 4, 5, 2],
        # Unclosed turn cut by another turn_opener
        [10, 11, 30, 31, 10, 50, 6, 2],
        # Marker right at end of sequence
        [1, 3, 10, 11],
        # Consecutive markers inside one sequential span
        [10, 11, 30, 10, 11, 31, 2],
    ]
    flat = np.asarray([tok for seq in sequences for tok in seq], dtype=np.int32)
    offs = np.zeros(len(sequences) + 1, dtype=np.int32)
    np.cumsum([len(seq) for seq in sequences], out=offs[1:])

    built = build_chat_labels_array(
        flat,
        offs,
        response_token_ids=resp,
        eos_token_ids=eos,
        include_marker=bool(policy["include_marker"]),
        bound_by_next_start=bool(policy["bound_by_next_start"]),
        eos_fallback_to_end=bool(policy["eos_fallback_to_end"]),
        train_on_last_assistant_only=last_only,
        turn_opener=sb.turn_opener,
        inj_opener=sb.injected_block.opener,
        inj_head=sb.injected_block.head,
        inj_closer=sb.injected_block.closer,
        ignore_index=LABEL_IGNORE_INDEX,
        num_threads=1,
    )
    assert built is not None
    c_labels, c_miss = built

    for idx, seq in enumerate(sequences):
        s0, s1 = int(offs[idx]), int(offs[idx + 1])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            spans = resolve_spans_or_warn(
                seq,
                resp,
                eos,
                train_on_last_assistant_only=last_only,
                span_policy=policy,
                response_prompt_template=resp,
                tokenizer=None,
                row_label=f"row {idx}",
                span_bounds=sb,
            )
        ref = build_span_labels(seq, seq, spans)
        assert c_labels[s0:s1].tolist() == ref
        assert bool(c_miss[idx]) == (spans is None)
        if spans is None:
            assert caught
            msg = str(caught[0].message)
            if int(c_miss[idx]) == 2:
                assert "matched but no completion span has a terminator" in msg
            else:
                assert "Could not find response key" in msg


def test_mask_batch_to_completion_spans_self_distill_and_last_only_parity():
    """mask_batch_to_completion_spans matches Python reference on SELF_DISTILL_SPAN_POLICY and last_only."""
    input_ids = torch.tensor(
        [
            [10, 50, 10, 11, 30, 2, 10, 50, 10, 11, 40, 2, 0, 0],
            [10, 50, 10, 11, 30, 31, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    attention_mask = (input_ids != 0).long()
    resp = [10, 11]
    eos = frozenset({2})

    for policy, last_only in ((SELF_DISTILL_SPAN_POLICY, False), (PADDED_SPAN_POLICY, True)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = mask_batch_to_completion_spans(
                {"input_ids": input_ids.clone(), "labels": torch.empty_like(input_ids)},
                resp,
                eos,
                train_on_last_assistant_only=last_only,
                response_prompt_template=resp,
                span_policy=policy,
                attention_mask=attention_mask,
            )["labels"]

        expected = torch.full_like(input_ids, LABEL_IGNORE_INDEX)
        for row_i in range(input_ids.shape[0]):
            real_len = int(attention_mask[row_i].sum())
            real_ids = input_ids[row_i, :real_len]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                spans = resolve_spans_or_warn(
                    real_ids.tolist(),
                    resp,
                    eos,
                    train_on_last_assistant_only=last_only,
                    span_policy=policy,
                    response_prompt_template=resp,
                    tokenizer=None,
                    row_label=f"example {row_i}",
                )
            expected[row_i, :real_len] = build_span_labels(real_ids, real_ids, spans)
        assert torch.equal(got, expected)


@pytest.mark.parametrize("mode", ["plain", "precomputed", "completion_all", "completion_last"])
@pytest.mark.parametrize("pad_is_eos", [False, True])
def test_pp_packed_collator_fast_path_matches_slow_path_exactly(mode, pad_is_eos, monkeypatch):
    """DataCollatorWithPacking(flatten_to_single_row=False) fast path matches parent HF pad path bit-for-bit."""
    vocab = {"<pad>": 0, "<eos>": 1, "<asst>": 2, "a": 3, "b": 4, "c": 5, "d": 6}
    rt = RustTokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    rt.pre_tokenizer = Whitespace()
    pad_tok = "<eos>" if pad_is_eos else "<pad>"
    tok = PreTrainedTokenizerFast(tokenizer_object=rt, pad_token=pad_tok, eos_token="<eos>", padding_side="right")

    examples = [
        {"input_ids": [3, 2, 4, 1, 5, 2, 6, 1], "seq_lengths": [4, 4]},
        # Include trailing pad token beyond sum(seq_lengths) to pin trailing-pad parity.
        {"input_ids": [3, 2, 4, 1, 5, 2, 6, 1, 3, 2, 5, 1, tok.pad_token_id], "seq_lengths": [8, 4]},
    ]
    if mode == "precomputed":
        examples[0]["labels"] = [-100, -100, 4, 1, -100, -100, 6, 1]
        examples[1]["labels"] = [-100, -100, 4, 1, -100, -100, 6, 1, -100, -100, 5, 1, -100]

    for batch_examples, emit_one_doc in ((examples, False), (examples[:1], True)):
        if mode in ("plain", "precomputed"):
            collator = DataCollatorWithPacking(
                tokenizer=tok, return_seq_idx=True, emit_varlen_one_document=emit_one_doc
            )
        else:
            collator = DataCollatorForCompletionOnlyLMWithPacking(
                response_prompt_template=[2],
                tokenizer=tok,
                train_on_last_assistant_only=(mode == "completion_last"),
                return_seq_idx=True,
                emit_varlen_one_document=emit_one_doc,
            )
        collator.flatten_to_single_row = False

        fast_out = collator(batch_examples)
        monkeypatch.setattr(collator, "_try_collate_packed_direct", lambda _ex: None)
        slow_out = collator(batch_examples)
        monkeypatch.undo()

        assert set(fast_out.keys()) == set(slow_out.keys())
        for key in slow_out:
            assert torch.equal(fast_out[key], slow_out[key]), (
                f"mismatch on key {key!r} in mode={mode!r}, pad_is_eos={pad_is_eos}, emit_one_doc={emit_one_doc}"
            )


@pytest.mark.parametrize("truncation_mode", ["keep_start", "keep_end"])
@pytest.mark.parametrize("max_length", [None, 3, 5, 8, 20])
@pytest.mark.parametrize("pad_to_multiple_of", [None, 4, 8])
@pytest.mark.parametrize("with_ref_logps", [False, True])
@pytest.mark.parametrize("as_tensors", [False, True])
def test_direct_dpo_preference_collator_matches_trl_parent_bit_for_bit(
    truncation_mode, max_length, pad_to_multiple_of, with_ref_logps, as_tensors
):
    raw = [
        {"prompt_ids": [1, 2, 3, 4], "chosen_ids": [10, 11, 12], "rejected_ids": [20]},
        {"prompt_ids": [5, 6], "chosen_ids": [13], "rejected_ids": [21, 22, 23, 24, 25]},
        {"prompt_ids": [], "chosen_ids": [14, 15], "rejected_ids": []},
    ]
    if with_ref_logps:
        for idx, ex in enumerate(raw):
            ex["ref_chosen_logps"] = -0.5 * (idx + 1)
            ex["ref_rejected_logps"] = -1.25 * (idx + 1)
    examples = (
        [
            {
                **ex,
                "prompt_ids": torch.tensor(ex["prompt_ids"], dtype=torch.long),
                "chosen_ids": torch.tensor(ex["chosen_ids"], dtype=torch.long),
                "rejected_ids": torch.tensor(ex["rejected_ids"], dtype=torch.long),
            }
            for ex in raw
        ]
        if as_tensors
        else raw
    )
    direct = DirectDataCollatorForDPOPreference(
        pad_token_id=99,
        max_length=max_length,
        truncation_mode=truncation_mode,
        pad_to_multiple_of=pad_to_multiple_of,
    )
    ref = TRLDPODataCollatorForPreference(
        pad_token_id=99,
        max_length=max_length,
        truncation_mode=truncation_mode,
        pad_to_multiple_of=pad_to_multiple_of,
    )

    assert direct._try_collate_direct(examples) is not None
    got = direct(examples)
    expected = ref(raw)
    assert set(got) == set(expected)
    for key in expected:
        assert got[key].dtype == expected[key].dtype, f"dtype mismatch on {key}"
        assert torch.equal(got[key], expected[key]), f"value mismatch on {key}"


def test_direct_preference_collators_fallback_edge_cases():
    dpo_bad = DirectDataCollatorForDPOPreference(pad_token_id=0, max_length=4, truncation_mode="bogus")
    with pytest.raises(ValueError, match="Unsupported truncation mode"):
        dpo_bad([{"prompt_ids": [1, 2], "chosen_ids": [3, 4, 5], "rejected_ids": [6]}])

    # Empty row 0 in plain lists: must fall back to TRL parent to preserve float32 dtype parity.
    dpo = DirectDataCollatorForDPOPreference(pad_token_id=0)
    dpo_ref = TRLDPODataCollatorForPreference(pad_token_id=0)
    dpo_empty_r0 = [
        {"prompt_ids": [], "chosen_ids": [], "rejected_ids": [1]},
        {"prompt_ids": [2], "chosen_ids": [3], "rejected_ids": [4]},
    ]
    assert dpo._try_collate_direct(dpo_empty_r0) is None
    for k, exp in dpo_ref(dpo_empty_r0).items():
        got = dpo(dpo_empty_r0)[k]
        assert got.dtype == exp.dtype and torch.equal(got, exp)

    rew = DirectDataCollatorForRewardPreference(pad_token_id=0)
    rew_ref = TRLRewardDataCollatorForPreference(pad_token_id=0)
    rew_empty_r0 = [{"chosen_ids": [], "rejected_ids": [1]}, {"chosen_ids": [2, 3], "rejected_ids": [4]}]
    assert rew._try_collate_direct(rew_empty_r0) is None
    for k, exp in rew_ref(rew_empty_r0).items():
        got = rew(rew_empty_r0)[k]
        assert got.dtype == exp.dtype and torch.equal(got, exp)

    # Float at index > 0 must NOT silently truncate to int64; falls back cleanly to parent.
    dpo_float = [{"prompt_ids": [1, 2.5], "chosen_ids": [3], "rejected_ids": [4]}]
    assert dpo._try_collate_direct(dpo_float) is None
    assert dpo(dpo_float)["input_ids"].dtype == dpo_ref(dpo_float)["input_ids"].dtype
    rew_float = [{"chosen_ids": [1, 2.5], "rejected_ids": [3]}]
    assert rew._try_collate_direct(rew_float) is None
    assert rew(rew_float)["input_ids"].dtype == rew_ref(rew_float)["input_ids"].dtype


@pytest.mark.parametrize("pad_to_multiple_of", [None, 4, 8])
@pytest.mark.parametrize("with_margin", [False, True])
@pytest.mark.parametrize("as_tensors", [False, True])
def test_direct_reward_preference_collator_matches_trl_parent_bit_for_bit(pad_to_multiple_of, with_margin, as_tensors):
    raw = [
        {"chosen_ids": [1, 2, 3, 4, 5], "rejected_ids": [6, 7]},
        {"chosen_ids": [8], "rejected_ids": [9, 10, 11, 12, 13, 14]},
        {"chosen_ids": [], "rejected_ids": [15, 16]},
    ]
    if with_margin:
        for idx, ex in enumerate(raw):
            ex["margin"] = float(idx) * 0.5
    examples = (
        [
            {
                **ex,
                "chosen_ids": torch.tensor(ex["chosen_ids"], dtype=torch.long),
                "rejected_ids": torch.tensor(ex["rejected_ids"], dtype=torch.long),
            }
            for ex in raw
        ]
        if as_tensors
        else raw
    )
    direct = DirectDataCollatorForRewardPreference(pad_token_id=99, pad_to_multiple_of=pad_to_multiple_of)
    ref = TRLRewardDataCollatorForPreference(pad_token_id=99, pad_to_multiple_of=pad_to_multiple_of)

    assert direct._try_collate_direct(examples) is not None
    got = direct(examples)
    expected = ref(raw)
    assert set(got) == set(expected)
    for key in expected:
        assert got[key].dtype == expected[key].dtype, f"dtype mismatch on {key}"
        assert torch.equal(got[key], expected[key]), f"value mismatch on {key}"


@pytest.mark.parametrize("with_kl", [False, True])
@pytest.mark.parametrize("max_length", [None, 3, 6])
@pytest.mark.parametrize("pad_to_multiple_of", [None, 4])
@pytest.mark.parametrize("with_ref", [False, True])
@pytest.mark.parametrize("as_tensors", [False, True])
def test_direct_unpaired_kto_collator_matches_trl_parent_bit_for_bit(
    with_kl, max_length, pad_to_multiple_of, with_ref, as_tensors
):
    raw = [
        {"prompt_ids": [], "completion_ids": [], "label": True},
        {"prompt_ids": [1, 2, 3], "completion_ids": [4, 5], "label": False},
        {"prompt_ids": [6, 7], "completion_ids": [8, 9, 10, 11], "label": True},
    ]
    if with_kl:
        kl_comps = [[12, 13, 14], [15], []]
        for ex, kl in zip(raw, kl_comps, strict=True):
            ex["KL_completion_ids"] = kl
    if with_ref:
        for idx, ex in enumerate(raw):
            ex["ref_logps"] = -0.5 * (idx + 1)
            if with_kl:
                ex["ref_KL_logps"] = -0.25 * (idx + 1)
    examples = (
        [
            {
                **ex,
                "prompt_ids": torch.tensor(ex["prompt_ids"], dtype=torch.long),
                "completion_ids": torch.tensor(ex["completion_ids"], dtype=torch.long),
                **({"KL_completion_ids": torch.tensor(ex["KL_completion_ids"], dtype=torch.long)} if with_kl else {}),
            }
            for ex in raw
        ]
        if as_tensors
        else raw
    )
    direct = DirectDataCollatorForUnpairedPreference(
        pad_token_id=99, max_length=max_length, pad_to_multiple_of=pad_to_multiple_of
    )
    ref = TRLDataCollatorForUnpairedPreference(
        pad_token_id=99, max_length=max_length, pad_to_multiple_of=pad_to_multiple_of
    )

    assert direct._try_collate_direct(examples) is not None
    got = direct(examples)
    expected = ref(raw)
    assert set(got) == set(expected)
    for key in expected:
        assert got[key].dtype == expected[key].dtype, f"dtype mismatch on {key}"
        assert torch.equal(got[key], expected[key]), f"value mismatch on {key}"

    # Float-in-list and all-empty (max_len == 0) rows fall back cleanly to TRL parent.
    kto_float = [{"prompt_ids": [1, 2.5], "completion_ids": [3], "label": True}]
    assert direct._try_collate_direct(kto_float) is None
    assert torch.equal(direct(kto_float)["input_ids"], ref(kto_float)["input_ids"])

    kto_empty = [{"prompt_ids": [], "completion_ids": [], "label": False}]
    assert direct._try_collate_direct(kto_empty) is None
    got_empty, exp_empty = direct(kto_empty), ref(kto_empty)
    for key in exp_empty:
        assert got_empty[key].dtype == exp_empty[key].dtype and torch.equal(got_empty[key], exp_empty[key])

    # Mixed tensor + list row takes the per-row tensor path and matches TRL parent bit-for-bit.
    kto_mixed = [
        {"prompt_ids": torch.tensor([1, 2], dtype=torch.long), "completion_ids": [3, 4], "label": True},
        {"prompt_ids": [5], "completion_ids": torch.tensor([6, 7, 8], dtype=torch.long), "label": False},
    ]
    kto_mixed_lists = [
        {"prompt_ids": [1, 2], "completion_ids": [3, 4], "label": True},
        {"prompt_ids": [5], "completion_ids": [6, 7, 8], "label": False},
    ]
    assert direct._try_collate_direct(kto_mixed) is not None
    got_mixed, exp_mixed = direct(kto_mixed), ref(kto_mixed_lists)
    for key in exp_mixed:
        assert got_mixed[key].dtype == exp_mixed[key].dtype and torch.equal(got_mixed[key], exp_mixed[key])


def test_flat_buffer_padding_parity_and_non_int_fallback():
    """Flat-buffer fast paths match per-row tensor collation and fall back cleanly on float lists."""
    # 1. SMPO all-plain-lists vs tensor inputs
    smpo = DataCollatorForSMPO(pad_token_id=0)
    smpo_plain = [
        {"prompt_input_ids": [1, 2], "chosen_input_ids": [10, 11, 12], "rejected_input_ids": []},
        {"prompt_input_ids": [3, 4, 5], "chosen_input_ids": [13], "rejected_input_ids": [20, 21]},
    ]
    smpo_tensors = [{k: torch.tensor(v, dtype=torch.long) for k, v in ex.items()} for ex in smpo_plain]
    got_plain = smpo(smpo_plain)
    got_tensors = smpo(smpo_tensors)
    for k in got_plain:
        assert got_plain[k].dtype == got_tensors[k].dtype and torch.equal(got_plain[k], got_tensors[k])

    # 2. Classification & Padded LM float-in-list fallback (must not silently truncate floats to int64)
    vocab = {"<pad>": 0, "<eos>": 1, "a": 2, "b": 3, "c": 4}
    tok = PreTrainedTokenizerFast(
        tokenizer_object=RustTokenizer(WordLevel(vocab=vocab, unk_token="<eos>")),
        pad_token="<pad>",
        eos_token="<eos>",
    )
    cls_col = ClassificationDataCollatorWithPadding(tokenizer=tok, pad_to_multiple_of=4)
    cls_plain = [{"input_ids": [2, 3], "label": 1}, {"input_ids": [2, 3, 4], "label": 0}]
    cls_tens = [{"input_ids": torch.tensor([2, 3]), "label": 1}, {"input_ids": torch.tensor([2, 3, 4]), "label": 0}]
    assert cls_col._try_collate_direct(cls_plain) is not None
    got_c1, got_c2 = cls_col(cls_plain), cls_col(cls_tens)
    for k in got_c1:
        assert torch.equal(got_c1[k], got_c2[k])
    assert cls_col._try_collate_direct([{"input_ids": [2, 3.5], "label": 1}]) is None

    for pside in ("right", "left"):
        tok.padding_side = pside
        padded_col = DataCollatorForCausalLMWithPadding(tokenizer=tok, mlm=False, pad_to_multiple_of=4)
        p_plain = [{"input_ids": [2, 3], "labels": [-100, 3]}, {"input_ids": [2, 3, 4], "labels": [-100, -100, 4]}]
        p_tens = [{k: torch.tensor(v) for k, v in ex.items()} for ex in p_plain]
        assert (
            _try_collate_padded_direct(
                p_plain,
                tok,
                mlm=False,
                return_tensors="pt",
                pad_to_multiple_of=4,
                preserve_precomputed_labels=True,
                build_labels=True,
            )
            is not None
        )
        got_p1, got_p2 = padded_col(p_plain), padded_col(p_tens)
        for k in got_p1:
            assert torch.equal(got_p1[k], got_p2[k])
        assert (
            _try_collate_padded_direct(
                [{"input_ids": [2, 3.5]}],
                tok,
                mlm=False,
                return_tensors="pt",
                pad_to_multiple_of=None,
                preserve_precomputed_labels=True,
                build_labels=True,
            )
            is None
        )
    tok.padding_side = "right"

    # 3. TRL varlen collator with non-1 attention_mask falls back cleanly to super()
    assert (
        _try_collate_trl_lm_direct(
            [{"input_ids": [2, 3], "attention_mask": [1, 0]}],
            pad_token_id=0,
            pad_to_multiple_of=None,
            padding_free=False,
            return_tensors="pt",
            return_position_ids=False,
        )
        is None
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
