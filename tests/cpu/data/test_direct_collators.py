"""CPU parity tests for direct preallocated tensor collation across SMPO, DPO, Reward, Offline GRPO, and Self-Distill."""

from __future__ import annotations

import types
import warnings

import pytest
import torch
from trl.trainer.dpo_trainer import DataCollatorForPreference as TRLDPODataCollatorForPreference
from trl.trainer.reward_trainer import DataCollatorForPreference as TRLRewardDataCollatorForPreference
from trl.trainer.utils import pad

from halo.data.collators.offline_grpo import (
    REF_PER_TOKEN_LOGPS_COLUMN,
    OfflineGRPOCPDataCollatorWithPadding,
    OfflineGRPODataCollatorWithPadding,
)
from halo.data.collators.preference import (
    DirectDataCollatorForDPOPreference,
    DirectDataCollatorForRewardPreference,
)
from halo.data.collators.self_distill import SelfDistillTextCollator
from halo.data.collators.smpo import DataCollatorForSMPO
from halo.data.completion_spans import (
    PADDED_SPAN_POLICY,
    SELF_DISTILL_SPAN_POLICY,
    build_span_labels,
    mask_batch_to_completion_spans,
    resolve_spans_or_warn,
)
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
