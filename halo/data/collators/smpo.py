"""SMPO preference collators and ``concatenate_pairs``, which joins a batch into one ``[chosen ⧺ rejected]`` forward.
Prompts are left-padded so the completion boundary aligns across a batch; completions are right-padded."""

from dataclasses import dataclass
from typing import Any

import torch
from transformers import ProcessorMixin
from transformers.data.data_collator import DataCollatorMixin

from halo.data.chat_render import lacks_emitted_bos
from halo.data.collators.tensor_padding import copy_flat_into_2d, try_flatten_int_sequences
from halo.data.completion_spans import completion_labels
from halo.data.pipeline.preferences import PROMPT_OVERLAP_COLUMN
from halo.data.vlm_render import SEQUENCE_ALIGNED_VISION_KEYS, run_vlm_processor
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Text keys the SMPO collators emit; anything else is a VLM vision tensor.
_PREFERENCE_BATCH_KEYS = frozenset(
    {f"{side}_{suffix}" for side in ("prompt", "chosen", "rejected") for suffix in ("input_ids", "attention_mask")}
)


def _pad_tensors_left(tensors: list[torch.Tensor], pad_value: int) -> torch.Tensor:
    max_len = max(tensor.size(0) for tensor in tensors)
    first = tensors[0]
    out = first.new_full((len(tensors), max_len, *first.shape[1:]), pad_value)
    for row_idx, tensor in enumerate(tensors):
        length = tensor.size(0)
        if length > 0:
            out[row_idx, max_len - length :] = tensor
    return out


def _pad_sequences_with_mask(seqs: list[Any], pad_value: int, *, left: bool) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = len(seqs)
    max_len = max((len(seq) for seq in seqs), default=0)
    first_tensor = next((seq for seq in seqs if isinstance(seq, torch.Tensor)), None)
    dtype = first_tensor.dtype if first_tensor is not None else (torch.long if max_len > 0 else torch.float32)
    ids = torch.full((batch_size, max_len), pad_value, dtype=dtype)
    mask = torch.zeros((batch_size, max_len), dtype=dtype)
    if max_len == 0:
        return ids, mask
    if first_tensor is None:
        flat_t = try_flatten_int_sequences(seqs)
        if flat_t is not None:
            copy_flat_into_2d(flat_t, seqs, ids, mask, left=left)
            return ids, mask
    for row_idx, seq in enumerate(seqs):
        length = len(seq)
        if length == 0:
            continue
        row_t = seq if isinstance(seq, torch.Tensor) else torch.as_tensor(seq, dtype=dtype)
        if left:
            start = max_len - length
            ids[row_idx, start:] = row_t
            mask[row_idx, start:] = 1
        else:
            ids[row_idx, :length] = row_t
            mask[row_idx, :length] = 1
    return ids, mask


@dataclass
class DataCollatorForSMPO(DataCollatorMixin):
    pad_token_id: int
    return_tensors: str = "pt"

    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        prompt_ids, prompt_mask = _pad_sequences_with_mask(
            [ex["prompt_input_ids"] for ex in examples], self.pad_token_id, left=True
        )
        chosen_ids, chosen_mask = _pad_sequences_with_mask(
            [ex["chosen_input_ids"] for ex in examples], self.pad_token_id, left=False
        )
        rejected_ids, rejected_mask = _pad_sequences_with_mask(
            [ex["rejected_input_ids"] for ex in examples], self.pad_token_id, left=False
        )
        return {
            "prompt_input_ids": prompt_ids,
            "prompt_attention_mask": prompt_mask,
            "chosen_input_ids": chosen_ids,
            "chosen_attention_mask": chosen_mask,
            "rejected_input_ids": rejected_ids,
            "rejected_attention_mask": rejected_mask,
        }


@dataclass
class DataCollatorForVLMSMPO(DataCollatorForSMPO):
    """For VLM rows: images expand here rather than in the Arrow cache, and extra processor tensors concatenate
    row-major. Prompts are never truncated (that desyncs placeholders from pixels): an over-length one raises."""

    processor: ProcessorMixin | None = None
    max_prompt_length: int | None = None

    def __post_init__(self):
        if self.processor is None:
            raise ValueError("DataCollatorForVLMSMPO requires a processor.")

    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        tokenizer = self.processor.tokenizer
        enriched_examples = []
        sequence_features: dict[str, list[torch.Tensor]] = {}
        # One call for the batch: a processor padding images to the batch's largest (Pixtral) cannot be concatenated
        # from per-row calls.
        encoded = run_vlm_processor(
            self.processor,
            [example["prompt_text"] for example in examples],
            [example.get("images") or [] for example in examples],
            padding=True,
        )
        real_tokens = encoded["attention_mask"].bool()
        for row, example in enumerate(examples):
            row_ids = encoded["input_ids"][row][real_tokens[row]]
            prompt_length = row_ids.size(0) - example[PROMPT_OVERLAP_COLUMN]

            # run_vlm_processor adds no specials, so the post-processor's BOS is restored here, as on the text path.
            prompt_ids = row_ids[:prompt_length].tolist()
            bos_prepended = lacks_emitted_bos(prompt_ids, tokenizer)
            if bos_prepended:
                prompt_ids = [tokenizer.bos_token_id, *prompt_ids]
            if self.max_prompt_length is not None and len(prompt_ids) > self.max_prompt_length:
                raise ValueError(
                    f"VLM prompt expands to {len(prompt_ids)} tokens, over "
                    f"max_prompt_length={self.max_prompt_length}. VLM prompts cannot be truncated "
                    f"(cutting expanded image placeholder tokens desyncs them from pixel_values); "
                    f"raise max_prompt_length or pre-filter over-length rows."
                )
            enriched_examples.append({**example, "prompt_input_ids": prompt_ids})

            for key in encoded:
                if key in SEQUENCE_ALIGNED_VISION_KEYS:
                    aligned = encoded[key][row][real_tokens[row]][:prompt_length]
                    if bos_prepended:  # keep 1:1 with prompt_input_ids (BOS is a text position → 0)
                        aligned = torch.cat([aligned.new_zeros(1), aligned])
                    sequence_features.setdefault(key, []).append(aligned)

        output = super().torch_call(enriched_examples)
        for key, value in encoded.items():
            if key not in ("input_ids", "attention_mask") and key not in SEQUENCE_ALIGNED_VISION_KEYS:
                output[key] = value
        for key, values in sequence_features.items():
            output[key] = _pad_tensors_left(values, pad_value=0)
        return output


def _gather_flushed(
    src: torch.Tensor,
    index: torch.Tensor,
    *,
    raw_width: int,
    total_width: int,
    fill: int,
) -> torch.Tensor:
    """Gather rows left-flushed by ``index``, directly into a CP-padded buffer when ``total_width > raw_width``."""
    if total_width == raw_width:
        return src.gather(1, index)
    dst = src.new_full((src.size(0), total_width), fill)
    torch.gather(src, 1, index, out=dst[:, :raw_width])
    return dst


def concatenate_pairs(batch: dict[str, torch.Tensor], pad_token_id: int, cp_size: int = 1) -> dict[str, torch.Tensor]:
    """One ``[chosen ⧺ rejected]`` batch for a single forward. Rows are flushed left so default positions are real
    tokens' positions: attention reading absolute positions (Mistral4's llama-4 query scale) or cutting KV windows at
    fixed indices (DeepSeek-V4's compressors) scores a padded row as unpadded, and mask-ignoring CP attention never
    reaches a pad from a real token. Under CP rows are then right-padded to a multiple of ``cp_size``."""
    prompt_ids = batch["prompt_input_ids"]
    prompt_mask = batch["prompt_attention_mask"]
    chosen_ids = batch["chosen_input_ids"]
    chosen_mask = batch["chosen_attention_mask"]
    rejected_ids = batch["rejected_input_ids"]
    rejected_mask = batch["rejected_attention_mask"]

    batch_size, prompt_len = prompt_ids.shape
    chosen_len = chosen_ids.shape[1]
    rejected_len = rejected_ids.shape[1]
    max_completion_len = max(chosen_len, rejected_len)
    raw_width = prompt_len + max_completion_len
    tail = -raw_width % cp_size if cp_size > 1 else 0
    total_width = raw_width + tail
    rows = 2 * batch_size

    full_ids = prompt_ids.new_full((rows, raw_width), pad_token_id)
    if prompt_len:
        full_ids[:batch_size, :prompt_len] = prompt_ids
        full_ids[batch_size:, :prompt_len] = prompt_ids
    if chosen_len:
        full_ids[:batch_size, prompt_len : prompt_len + chosen_len] = chosen_ids
    if rejected_len:
        full_ids[batch_size:, prompt_len : prompt_len + rejected_len] = rejected_ids

    full_mask = prompt_mask.new_zeros((rows, raw_width))
    if prompt_len:
        full_mask[:batch_size, :prompt_len] = prompt_mask
        full_mask[batch_size:, :prompt_len] = prompt_mask
    if chosen_len:
        full_mask[:batch_size, prompt_len : prompt_len + chosen_len] = chosen_mask
    if rejected_len:
        full_mask[batch_size:, prompt_len : prompt_len + rejected_len] = rejected_mask

    full_labels = prompt_ids.new_full((rows, raw_width), LABEL_IGNORE_INDEX)
    if chosen_len:
        full_labels[:batch_size, prompt_len : prompt_len + chosen_len] = completion_labels(chosen_ids, chosen_mask)
    if rejected_len:
        full_labels[batch_size:, prompt_len : prompt_len + rejected_len] = completion_labels(
            rejected_ids, rejected_mask
        )

    # Flush each row left by its leading-pad count without truncating columns, avoiding any device-to-host sync.
    leading_pads = (full_mask.cumsum(dim=1) == 0).sum(dim=1, keepdim=True)
    index = (torch.arange(raw_width, device=full_mask.device) + leading_pads) % raw_width

    output: dict[str, Any] = {
        "input_ids": _gather_flushed(full_ids, index, raw_width=raw_width, total_width=total_width, fill=pad_token_id),
        "attention_mask": _gather_flushed(full_mask, index, raw_width=raw_width, total_width=total_width, fill=0),
        "labels": _gather_flushed(
            full_labels, index, raw_width=raw_width, total_width=total_width, fill=LABEL_IGNORE_INDEX
        ),
        "num_chosen": batch_size,
    }

    # The rejected rows repeat the same prompts, so vision tensors need an identical second copy;
    # sequence-aligned token types must first extend over the completion region and flush with the mask.
    for key, value in batch.items():
        if key in _PREFERENCE_BATCH_KEYS:
            continue
        if key in SEQUENCE_ALIGNED_VISION_KEYS:
            aligned = value.new_zeros((rows, raw_width))
            width = value.size(1)
            if width:
                aligned[:batch_size, :width] = value
                aligned[batch_size:, :width] = value
            output[key] = _gather_flushed(aligned, index, raw_width=raw_width, total_width=total_width, fill=0)
        else:
            output[key] = torch.cat([value, value], dim=0)

    return output
