"""Padded LM collators: completion-only masking, TRL's SFT collator with the one-document varlen set, and the CP
route's label-preserving padder."""

from collections.abc import Callable, Mapping
from typing import Any

import torch
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerBase
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling as TRLDataCollatorForLanguageModeling

from halo.data.completion_spans import mask_batch_to_completion_spans, resolve_span_bounds
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template, warn_if_pad_equals_eos
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.segment_markers import single_row_varlen_kwargs

_FAST_PADDED_KEYS = frozenset({"input_ids", "attention_mask"})
_FAST_PADDED_WITH_LABELS_KEYS = frozenset({"input_ids", "attention_mask", "labels"})


def _should_emit_attention_mask(tokenizer: PreTrainedTokenizerBase) -> bool:
    names = getattr(tokenizer, "model_input_names", None)
    return not isinstance(names, (list, tuple, set, frozenset)) or "attention_mask" in names


def _coerce_fast_1d_long(value: Any) -> torch.Tensor | None:
    """Convert a non-empty 1D CPU integer tensor or plain Python ``int`` sequence to ``torch.long``, else ``None``."""
    if isinstance(value, torch.Tensor):
        if value.ndim != 1 or value.device.type != "cpu" or value.dtype != torch.long or value.shape[0] <= 0:
            return None
        return value
    if not isinstance(value, (list, tuple)) or not value or type(value[0]) is not int:
        return None
    try:
        tensor = torch.as_tensor(value, dtype=torch.long)
    except (TypeError, ValueError, RuntimeError):
        return None
    if tensor.ndim != 1 or tensor.shape[0] != len(value):
        return None
    return tensor


def _try_collate_padded_direct(
    examples: list[Any],
    tokenizer: PreTrainedTokenizerBase,
    *,
    mlm: bool,
    return_tensors: str,
    pad_to_multiple_of: int | None,
    preserve_precomputed_labels: bool,
    build_labels: bool,
) -> dict[str, Any] | None:
    """Direct single-pass padded collation bypassing HF ``tokenizer.pad()`` and redundant label clones."""
    if mlm or return_tensors != "pt" or not examples:
        return None
    pad_id = tokenizer.pad_token_id
    padding_side = getattr(tokenizer, "padding_side", "right")
    if not isinstance(pad_id, int) or isinstance(pad_id, bool) or padding_side not in ("right", "left"):
        return None
    if pad_to_multiple_of is not None and (
        isinstance(pad_to_multiple_of, bool) or not isinstance(pad_to_multiple_of, int) or pad_to_multiple_of <= 0
    ):
        return None

    first = examples[0]
    if not isinstance(first, Mapping) or "input_ids" not in first:
        return None
    has_precomputed = preserve_precomputed_labels and "labels" in first
    allowed_keys = _FAST_PADDED_WITH_LABELS_KEYS if has_precomputed else _FAST_PADDED_KEYS
    has_attn = "attention_mask" in first

    id_rows: list[torch.Tensor] = []
    attn_rows: list[torch.Tensor] = []
    label_rows: list[torch.Tensor] = []
    for ex in examples:
        if not isinstance(ex, Mapping) or "input_ids" not in ex or not (set(ex.keys()) <= allowed_keys):
            return None
        if ("labels" in ex) != has_precomputed or ("attention_mask" in ex) != has_attn:
            return None
        ids_t = _coerce_fast_1d_long(ex["input_ids"])
        if ids_t is None:
            return None
        row_len = int(ids_t.shape[0])
        if has_attn:
            attn_t = _coerce_fast_1d_long(ex["attention_mask"])
            if attn_t is None or int(attn_t.shape[0]) != row_len:
                return None
            attn_rows.append(attn_t)
        if has_precomputed:
            lbl_t = _coerce_fast_1d_long(ex["labels"])
            if lbl_t is None or int(lbl_t.shape[0]) != row_len:
                return None
            label_rows.append(lbl_t)
        id_rows.append(ids_t)

    width = max(int(t.shape[0]) for t in id_rows)
    if pad_to_multiple_of is not None:
        rem = width % pad_to_multiple_of
        if rem:
            width += pad_to_multiple_of - rem

    n_rows = len(examples)
    left_pad = padding_side == "left"
    emit_mask = has_attn or _should_emit_attention_mask(tokenizer)

    input_ids = torch.full((n_rows, width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((n_rows, width), dtype=torch.long) if emit_mask else None
    labels = (
        torch.full((n_rows, width), LABEL_IGNORE_INDEX, dtype=torch.long)
        if build_labels
        else torch.empty((n_rows, width), dtype=torch.long)
    )

    for i, row_ids_t in enumerate(id_rows):
        row_len = int(row_ids_t.shape[0])
        lo = width - row_len if left_pad else 0
        hi = width if left_pad else row_len
        input_ids[i, lo:hi] = row_ids_t
        if attention_mask is not None:
            if has_attn:
                attention_mask[i, lo:hi] = attn_rows[i]
            else:
                attention_mask[i, lo:hi] = 1
        if build_labels:
            if has_precomputed:
                labels[i, lo:hi] = label_rows[i]
            else:
                labels[i, lo:hi] = row_ids_t

    if build_labels and not has_precomputed:
        eos_id = tokenizer.eos_token_id
        if pad_id != eos_id or attention_mask is None:
            labels[labels == pad_id] = LABEL_IGNORE_INDEX
        elif has_attn:
            # Match DataCollatorForLanguageModeling + pad==eos restore: preserve non-pad tokens even at mask==0.
            labels[(labels == pad_id) & ~attention_mask.bool()] = LABEL_IGNORE_INDEX

    batch: dict[str, Any] = {"input_ids": input_ids, "labels": labels}
    if attention_mask is not None:
        batch["attention_mask"] = attention_mask
    return batch


class DataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):
    """Every label outside the assistant completions is ignored. Pass ``response_prompt_template`` as token ids where
    the tokenizer encodes it context-dependently."""

    def __init__(
        self,
        response_prompt_template: str | list[int],
        *args,
        train_on_last_assistant_only: bool = False,
        eos_token_ids: frozenset[int] | None = None,
        emit_varlen_one_document: bool = False,
        **kwargs,
    ):
        super().__init__(*args, mlm=False, **kwargs)

        self.response_prompt_template = response_prompt_template
        self.train_on_last_assistant_only = train_on_last_assistant_only
        self.response_token_ids = tokenize_response_template(response_prompt_template, self.tokenizer)
        self.eos_token_ids = eos_token_ids if eos_token_ids is not None else resolve_eos_token_ids(self.tokenizer)
        self.span_bounds = resolve_span_bounds(self.tokenizer, self.response_token_ids, self.eos_token_ids)
        self.emit_varlen_one_document = emit_varlen_one_document

        warn_if_pad_equals_eos(self.tokenizer)

    def torch_call(self, examples: list[list[int] | Any | dict[str, Any]]) -> dict[str, Any]:
        batch = (
            _try_collate_padded_direct(
                examples,
                self.tokenizer,
                mlm=self.mlm,
                return_tensors=self.return_tensors,
                pad_to_multiple_of=self.pad_to_multiple_of,
                preserve_precomputed_labels=False,
                build_labels=False,
            )
            if type(self) is DataCollatorForCompletionOnlyLM
            else None
        )
        if batch is None:
            batch = super().torch_call(examples)
        batch = mask_batch_to_completion_spans(
            batch,
            self.response_token_ids,
            self.eos_token_ids,
            self.train_on_last_assistant_only,
            self.response_prompt_template,
            tokenizer=self.tokenizer,
            span_bounds=self.span_bounds,
        )
        if self.emit_varlen_one_document:
            batch.update(single_row_varlen_kwargs(batch))
        return batch


def _try_collate_trl_lm_direct(
    examples: list[Any],
    *,
    pad_token_id: Any,
    pad_to_multiple_of: int | None,
    padding_free: bool,
    return_tensors: str,
    return_position_ids: bool,
) -> dict[str, Any] | None:
    """Direct preallocated right-padding matching TRL's ``DataCollatorForLanguageModeling`` when no special masks
    or padding-free flattening apply."""
    if padding_free or return_position_ids or return_tensors != "pt" or not examples:
        return None
    if not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool):
        return None
    if pad_to_multiple_of is not None and (
        isinstance(pad_to_multiple_of, bool) or not isinstance(pad_to_multiple_of, int) or pad_to_multiple_of <= 0
    ):
        return None

    first = examples[0]
    if not isinstance(first, Mapping) or "input_ids" not in first:
        return None
    has_precomputed = "labels" in first
    has_attn = "attention_mask" in first

    id_rows: list[torch.Tensor] = []
    label_rows: list[torch.Tensor] = []
    for ex in examples:
        if (
            not isinstance(ex, Mapping)
            or "input_ids" not in ex
            or not (set(ex.keys()) <= _FAST_PADDED_WITH_LABELS_KEYS)
        ):
            return None
        if ("labels" in ex) != has_precomputed or ("attention_mask" in ex) != has_attn:
            return None
        ids_t = _coerce_fast_1d_long(ex["input_ids"])
        if ids_t is None:
            return None
        row_len = int(ids_t.shape[0])
        if has_attn:
            attn_t = _coerce_fast_1d_long(ex["attention_mask"])
            if attn_t is None or int(attn_t.shape[0]) != row_len or not bool((attn_t == 1).all()):
                return None
        if has_precomputed:
            lbl_t = _coerce_fast_1d_long(ex["labels"])
            if lbl_t is None or int(lbl_t.shape[0]) != row_len:
                return None
            label_rows.append(lbl_t)
        id_rows.append(ids_t)

    width = max(int(t.shape[0]) for t in id_rows)
    if pad_to_multiple_of is not None:
        rem = width % pad_to_multiple_of
        if rem:
            width += pad_to_multiple_of - rem

    n_rows = len(examples)
    input_ids = torch.full((n_rows, width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((n_rows, width), dtype=torch.long)
    labels = torch.full((n_rows, width), LABEL_IGNORE_INDEX, dtype=torch.long)
    for i, row_ids_t in enumerate(id_rows):
        row_len = int(row_ids_t.shape[0])
        input_ids[i, :row_len] = row_ids_t
        attention_mask[i, :row_len] = 1
        labels[i, :row_len] = label_rows[i] if has_precomputed else row_ids_t

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class DataCollatorForLanguageModelingWithVarlen(TRLDataCollatorForLanguageModeling):
    """TRL's SFT collator, handing a one-document batch its varlen set."""

    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        batch = (
            _try_collate_trl_lm_direct(
                examples,
                pad_token_id=self.pad_token_id,
                pad_to_multiple_of=self.pad_to_multiple_of,
                padding_free=getattr(self, "padding_free", False),
                return_tensors=self.return_tensors,
                return_position_ids=getattr(self, "return_position_ids", False),
            )
            if type(self) is DataCollatorForLanguageModelingWithVarlen
            else None
        )
        if batch is None:
            batch = super().torch_call(examples)
        batch.update(single_row_varlen_kwargs(batch))
        return batch


def collate_preserving_precomputed_labels(
    super_call: Callable[[list[Any]], dict[str, Any]],
    examples: list[Any],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Any]:
    """``tokenizer.pad`` pads only model inputs, so ragged precomputed ``labels`` would fail the parent's tensor
    conversion: pop them, collate, then re-pad with the ignore index. Only rows without precomputed labels get the pad
    == eos restore. ``examples`` must already be a copy, since the pop mutates rows."""
    has_precomputed = bool(examples) and all(isinstance(ex, Mapping) and "labels" in ex for ex in examples)
    label_rows = [ex.pop("labels") for ex in examples] if has_precomputed else None

    batch = super_call(examples)
    if label_rows is None:
        # The parent masks every pad-valued label, so pad == eos (GLM-4) loses the stop signal: restore real positions.
        pad_is_eos = tokenizer.pad_token_id is not None and tokenizer.pad_token_id == tokenizer.eos_token_id
        if pad_is_eos and "labels" in batch and "attention_mask" in batch:
            batch["labels"] = torch.where(batch["attention_mask"].bool(), batch["input_ids"], batch["labels"])
        return batch

    padded = torch.full_like(batch["labels"], LABEL_IGNORE_INDEX)
    for i, row in enumerate(label_rows):
        row_t = torch.as_tensor(row, dtype=padded.dtype)
        if tokenizer.padding_side == "left":
            padded[i, padded.shape[1] - len(row_t) :] = row_t
        else:
            padded[i, : len(row_t)] = row_t
    batch["labels"] = padded
    return batch


class DataCollatorForCausalLMWithPadding(DataCollatorForLanguageModeling):
    """CP route: the parent cannot convert ragged precomputed ``labels``, so they are padded with the ignore index,
    keeping offline prompt-masking intact."""

    def torch_call(self, examples: list) -> dict:
        if type(self) is DataCollatorForCausalLMWithPadding:
            fast = _try_collate_padded_direct(
                examples,
                self.tokenizer,
                mlm=self.mlm,
                return_tensors=self.return_tensors,
                pad_to_multiple_of=self.pad_to_multiple_of,
                preserve_precomputed_labels=True,
                build_labels=True,
            )
            if fast is not None:
                return fast
        examples = [dict(ex) for ex in examples]  # pop must not mutate the caller's rows
        return collate_preserving_precomputed_labels(super().torch_call, examples, self.tokenizer)
