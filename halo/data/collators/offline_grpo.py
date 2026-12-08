"""Offline GRPO batch collation to the layout ``OfflineGRPOTrainer.compute_loss`` expects."""

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from transformers import ProcessorMixin
from trl.trainer.utils import pad

from halo.data.chat_render import lacks_emitted_bos
from halo.data.vlm_detection import VLM_RAW_IMAGE_COLUMNS
from halo.data.vlm_render import SEQUENCE_ALIGNED_VISION_KEYS, run_vlm_processor
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.log import info_logger
from halo.runtime.ranks import is_global_main_process

logger = info_logger(__name__)

# Raw reference scores align with completion tokens, independent of the scoring parallelism.
REF_PER_TOKEN_LOGPS_COLUMN = "ref_per_token_logps"
# An image run's rows: the rendered prompt the collator expands again, and a hash of the group's images.
PROMPT_TEXT_COLUMN = "prompt_text"
IMAGE_DIGEST_COLUMN = "image_digest"
# The batch key holding an image run's processor tensors, which the forward passes to the model as they are.
VISION_INPUTS_KEY = "vision_inputs"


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

        for i in range(batch_size):
            prompt = prompts[i]
            p_len = len(prompt)
            if p_len:
                p_start = max_prompt_len - p_len
                prompt_input_ids[i, p_start:] = torch.as_tensor(prompt, dtype=torch.long)
                prompt_attention_mask[i, p_start:] = 1

            comp = completions[i]
            c_len = len(comp)
            completion_input_ids[i, :c_len] = torch.as_tensor(comp, dtype=torch.long)
            # A substituted row is masked out: the pad token stands in for a completion the policy never
            # produced, so training it would reinforce that token at this row's advantage.
            if not substituted[i]:
                completion_attention_mask[i, :c_len] = 1
            if ref_logps is not None:
                values = features[i][REF_PER_TOKEN_LOGPS_COLUMN]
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
class OfflineGRPOVLMDataCollatorWithPadding(OfflineGRPODataCollatorWithPadding):
    """An image run's rows, their prompts expanded again by the processor beside their pixels. The ids must match the
    ones the tokenize map stored, which its length budget and reference identity were read off. The processor's tensors
    go under :data:`VISION_INPUTS_KEY`, the per-token ones left-padded with the prompt and zero over the completion."""

    processor: ProcessorMixin = field(kw_only=True)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        tokenizer = self.processor.tokenizer
        images = VLM_RAW_IMAGE_COLUMNS[0]
        # One call for the batch: a processor padding images to the batch's largest (Pixtral) cannot be concatenated
        # from per-row calls.
        encoded = run_vlm_processor(
            self.processor,
            [example[PROMPT_TEXT_COLUMN] for example in features],
            [example.get(images) or [] for example in features],
            padding=True,
        )
        real_tokens = encoded["attention_mask"].bool()
        aligned: dict[str, list[torch.Tensor]] = {}
        for row, example in enumerate(features):
            prompt_ids = encoded["input_ids"][row][real_tokens[row]].tolist()
            bos_prepended = lacks_emitted_bos(prompt_ids, tokenizer)
            if bos_prepended:
                prompt_ids = [tokenizer.bos_token_id, *prompt_ids]
            if prompt_ids != list(example["prompt_input_ids"]):
                raise ValueError(
                    f"Group {example['group_id']}'s prompt expands to {len(prompt_ids)} tokens at collation but was "
                    f"stored as {len(example['prompt_input_ids'])} at tokenization, so the stored ids no longer match "
                    "the processor's: its image geometry or template changed since the map ran. Clear the dataset "
                    "cache, or load the processor the map used."
                )
            for key in SEQUENCE_ALIGNED_VISION_KEYS & encoded.keys():
                values = encoded[key][row][real_tokens[row]]
                aligned.setdefault(key, []).append(F.pad(values, (1, 0)) if bos_prepended else values)

        output = super().__call__(features)
        completion_width = output["completion_input_ids"].size(1)
        vision_inputs = {
            key: value
            for key, value in encoded.items()
            if key not in ("input_ids", "attention_mask") and key not in SEQUENCE_ALIGNED_VISION_KEYS
        }
        for key, values in aligned.items():
            vision_inputs[key] = F.pad(pad(values, padding_value=0, padding_side="left"), (0, completion_width))
        output[VISION_INPUTS_KEY] = vision_inputs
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

        for index, row in enumerate(features):
            prompt = row["prompt_input_ids"]
            completion = row["completion_input_ids"]
            p_len = len(prompt)
            c_len = len(completion)
            if p_len:
                token_rows[index, :p_len] = torch.as_tensor(prompt, dtype=torch.long)
                attention[index, :p_len] = 1
            if c_len:
                comp_t = torch.as_tensor(completion, dtype=torch.long)
                token_rows[index, p_len : p_len + c_len] = comp_t
                target_rows[index, p_len : p_len + c_len] = comp_t
                attention[index, p_len : p_len + c_len] = 1
            if reference_rows is not None:
                values = row[REF_PER_TOKEN_LOGPS_COLUMN]
                if len(values):
                    reference_rows[index, p_len : p_len + len(values)] = torch.as_tensor(values, dtype=torch.float32)

        output = {
            "input_ids": token_rows,
            "attention_mask": attention,
            "labels": target_rows,
            **_group_tensors(features),
        }
        if reference_rows is not None:
            output[REF_PER_TOKEN_LOGPS_COLUMN] = reference_rows
        return output
