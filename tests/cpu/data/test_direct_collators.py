"""CPU parity tests for direct preallocated tensor collation in SMPO, Offline GRPO, and Self-Distill collators."""

from __future__ import annotations

import types

import pytest
import torch
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling as TRLDataCollatorForLanguageModeling
from trl.trainer.utils import pad

from halo.data.collators.offline_grpo import (
    REF_PER_TOKEN_LOGPS_COLUMN,
    OfflineGRPOCPDataCollatorWithPadding,
    OfflineGRPODataCollatorWithPadding,
)
from halo.data.collators.padded import DataCollatorForLanguageModelingWithVarlen, _try_collate_trl_lm_direct
from halo.data.collators.self_distill import SelfDistillTextCollator
from halo.data.collators.smpo import DataCollatorForSMPO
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
