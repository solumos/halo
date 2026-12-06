"""Offline GRPO batch collation to the layout ``OfflineGRPOTrainer.compute_loss`` expects."""

from dataclasses import dataclass
from typing import Any

import torch

from halo.data.collators.tensor_padding import (
    copy_flat_into_2d,
    try_flatten_float_sequences,
    try_flatten_int_sequences,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.log import info_logger
from halo.runtime.ranks import is_global_main_process

logger = info_logger(__name__)

# Raw reference scores align with completion tokens, independent of the scoring parallelism.
REF_PER_TOKEN_LOGPS_COLUMN = "ref_per_token_logps"


def _group_tensors(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {
        column: torch.tensor([row[column] for row in features]) for column in ("group_id", "group_size", "advantage")
    }


def _has_reference_rows(features: list[dict[str, Any]]) -> bool:
    """Both layouts require references to match the same raw completion tokens."""
    if not features:
        raise ValueError("Offline GRPO needs at least one row per batch")
    has_reference = REF_PER_TOKEN_LOGPS_COLUMN in features[0]
    for row in features:
        if (REF_PER_TOKEN_LOGPS_COLUMN in row) != has_reference:
            raise ValueError("Offline GRPO cannot mix rows with and without reference log-probs")
        if has_reference:
            values, tokens = row[REF_PER_TOKEN_LOGPS_COLUMN], row["completion_input_ids"]
            if len(values) != len(tokens):
                raise ValueError(
                    f"{REF_PER_TOKEN_LOGPS_COLUMN} holds {len(values)} values for a completion of "
                    f"{len(tokens)} tokens; the raw reference must match tokenization: scores must be "
                    "one per completion token under the run's own length caps."
                )
    return has_reference


@dataclass
class OfflineGRPODataCollatorWithPadding:
    """Pads to the batch's max length, prompts left-padded."""

    pad_token_id: int = 0

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        has_ref_logps = _has_reference_rows(features)
        batch_size = len(features)

        prompts: list[Any] = []
        completions: list[Any] = []
        substituted: list[bool] = []
        max_prompt_len = 0
        max_comp_len = 0

        for example in features:
            # Never empty: the trainer's tokenize map refuses a prompt with no tokens.
            prompt = example["prompt_input_ids"]
            prompts.append(prompt)
            if len(prompt) > max_prompt_len:
                max_prompt_len = len(prompt)

            comp_ids = example["completion_input_ids"]
            is_empty = len(comp_ids) == 0
            substituted.append(is_empty)
            if is_empty:
                if is_global_main_process():
                    logger.warning("Empty completion_input_ids found, using pad token")
                comp_ids = [self.pad_token_id]
            completions.append(comp_ids)
            if len(comp_ids) > max_comp_len:
                max_comp_len = len(comp_ids)

        prompt_input_ids = torch.full((batch_size, max_prompt_len), self.pad_token_id, dtype=torch.long)
        prompt_attention_mask = torch.zeros((batch_size, max_prompt_len), dtype=torch.long)
        completion_input_ids = torch.full((batch_size, max_comp_len), self.pad_token_id, dtype=torch.long)
        completion_attention_mask = torch.zeros((batch_size, max_comp_len), dtype=torch.long)
        ref_logps = torch.zeros((batch_size, max_comp_len), dtype=torch.float32) if has_ref_logps else None

        flat_prompts = try_flatten_int_sequences(prompts) if max_prompt_len > 0 else None
        if flat_prompts is not None:
            copy_flat_into_2d(flat_prompts, prompts, prompt_input_ids, prompt_attention_mask, left=True)
        else:
            for i, prompt in enumerate(prompts):
                p_len = len(prompt)
                if p_len:
                    p_start = max_prompt_len - p_len
                    prompt_input_ids[i, p_start:] = torch.as_tensor(prompt, dtype=torch.long)
                    prompt_attention_mask[i, p_start:] = 1

        flat_comps = try_flatten_int_sequences(completions) if max_comp_len > 0 else None
        if flat_comps is not None:
            offset = 0
            for i, comp in enumerate(completions):
                c_len = len(comp)
                completion_input_ids[i, :c_len] = flat_comps[offset : offset + c_len]
                offset += c_len
                # A substituted row is masked out: the pad token stands in for a completion the policy never
                # produced, so training it would reinforce that token at this row's advantage.
                if not substituted[i]:
                    completion_attention_mask[i, :c_len] = 1
        else:
            for i, comp in enumerate(completions):
                c_len = len(comp)
                completion_input_ids[i, :c_len] = torch.as_tensor(comp, dtype=torch.long)
                # A substituted row is masked out: the pad token stands in for a completion the policy never
                # produced, so training it would reinforce that token at this row's advantage.
                if not substituted[i]:
                    completion_attention_mask[i, :c_len] = 1

        if ref_logps is not None:
            ref_seqs = [row[REF_PER_TOKEN_LOGPS_COLUMN] for row in features]
            flat_refs = try_flatten_float_sequences(ref_seqs)
            if flat_refs is not None:
                copy_flat_into_2d(flat_refs, ref_seqs, ref_logps, left=False)
            else:
                for i, values in enumerate(ref_seqs):
                    if len(values):
                        ref_logps[i, : len(values)] = torch.as_tensor(values, dtype=torch.float32)

        output = {
            "prompt_input_ids": prompt_input_ids,
            "prompt_attention_mask": prompt_attention_mask,
            "completion_input_ids": completion_input_ids,
            "completion_attention_mask": completion_attention_mask,
            **_group_tensors(features),
        }
        if ref_logps is not None:
            output[REF_PER_TOKEN_LOGPS_COLUMN] = ref_logps

        return output


@dataclass
class OfflineGRPOCPDataCollatorWithPadding:
    """Right-pad whole rows so CP attention never sees a pad before a real token; the labels and the optional
    reference grid are indexed by the target token's position in ``input_ids``."""

    pad_token_id: int = 0
    cp_size: int = 1

    def __post_init__(self):
        if self.cp_size < 1:
            raise ValueError(f"cp_size must be positive, got {self.cp_size}")

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        has_reference = _has_reference_rows(features)
        batch_size = len(features)

        width = max(len(row["prompt_input_ids"]) + max(1, len(row["completion_input_ids"])) for row in features)
        width = max(self.cp_size, ((width + self.cp_size - 1) // self.cp_size) * self.cp_size)
        token_rows = torch.full((batch_size, width), self.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(token_rows)
        target_rows = torch.full_like(token_rows, LABEL_IGNORE_INDEX)
        reference_rows = torch.zeros((batch_size, width), dtype=torch.float32) if has_reference else None

        prompts = [row["prompt_input_ids"] for row in features]
        completions = [row["completion_input_ids"] for row in features]
        flat_prompts = try_flatten_int_sequences(prompts)
        flat_comps = try_flatten_int_sequences(completions)
        ref_seqs = [row[REF_PER_TOKEN_LOGPS_COLUMN] for row in features] if reference_rows is not None else None
        flat_refs = try_flatten_float_sequences(ref_seqs) if ref_seqs is not None else None

        p_off = 0
        c_off = 0
        r_off = 0
        for index in range(batch_size):
            prompt = prompts[index]
            completion = completions[index]
            p_len = len(prompt)
            c_len = len(completion)
            if p_len:
                if flat_prompts is not None:
                    token_rows[index, :p_len] = flat_prompts[p_off : p_off + p_len]
                    p_off += p_len
                else:
                    token_rows[index, :p_len] = torch.as_tensor(prompt, dtype=torch.long)
                attention[index, :p_len] = 1
            if c_len:
                if flat_comps is not None:
                    comp_t = flat_comps[c_off : c_off + c_len]
                    c_off += c_len
                else:
                    comp_t = torch.as_tensor(completion, dtype=torch.long)
                token_rows[index, p_len : p_len + c_len] = comp_t
                target_rows[index, p_len : p_len + c_len] = comp_t
                attention[index, p_len : p_len + c_len] = 1
                if reference_rows is not None and ref_seqs is not None:
                    if flat_refs is not None:
                        reference_rows[index, p_len : p_len + c_len] = flat_refs[r_off : r_off + c_len]
                        r_off += c_len
                    else:
                        reference_rows[index, p_len : p_len + c_len] = torch.as_tensor(
                            ref_seqs[index], dtype=torch.float32
                        )

        output = {
            "input_ids": token_rows,
            "attention_mask": attention,
            "labels": target_rows,
            **_group_tensors(features),
        }
        if reference_rows is not None:
            output[REF_PER_TOKEN_LOGPS_COLUMN] = reference_rows
        return output
