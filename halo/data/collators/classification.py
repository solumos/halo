"""Classification collator: strips non-model source columns and pads directly in PyTorch when eligible."""

from collections.abc import Mapping
from typing import Any

import torch
from transformers import DataCollatorWithPadding

from halo.data.collators.tensor_padding import (
    copy_flat_into_2d,
    is_cpu_long_1d,
    is_plain_int_seq,
    try_flatten_int_sequences,
)

_FAST_INPUT_KEYS = frozenset({"input_ids", "attention_mask"})


def _coerce_1d_long(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        if is_cpu_long_1d(value) and value.shape[0] > 0:
            return value
        return None
    if not is_plain_int_seq(value) or not value:
        return None
    try:
        tensor = torch.as_tensor(value)
    except (TypeError, ValueError, RuntimeError):
        return None
    if tensor.dtype != torch.long or tensor.ndim != 1 or tensor.shape[0] != len(value):
        return None
    return tensor


def _resolve_column_1d(raw_rows: list[Any], all_plain: bool) -> tuple[torch.Tensor | None, list[torch.Tensor] | None]:
    if all_plain:
        flat = try_flatten_int_sequences(raw_rows)
        return (flat, None) if flat is not None else (None, None)
    tensors: list[torch.Tensor] = []
    for raw in raw_rows:
        t = _coerce_1d_long(raw)
        if t is None:
            return None, None
        tensors.append(t)
    return None, tensors


def _build_labels_tensor(raw_labels: list[Any]) -> torch.Tensor | None:
    first = raw_labels[0]
    if isinstance(first, torch.Tensor):
        if (
            first.device.type != "cpu"
            or first.dtype not in (torch.long, torch.float32)
            or any(
                not isinstance(v, torch.Tensor)
                or v.device.type != "cpu"
                or v.shape != first.shape
                or v.dtype != first.dtype
                for v in raw_labels
            )
        ):
            return None
        return torch.stack(raw_labels)
    if type(first) in (int, float):
        if not all(type(v) in (int, float) for v in raw_labels):
            return None
        has_float = any(type(v) is float for v in raw_labels)
        return torch.tensor(raw_labels, dtype=torch.float32 if has_float else torch.long)
    if isinstance(first, (list, tuple)) and first:
        row_len = len(first)
        if not all(isinstance(v, (list, tuple)) and len(v) == row_len for v in raw_labels):
            return None
        has_float = False
        for row in raw_labels:
            for x in row:
                tx = type(x)
                if tx is float:
                    has_float = True
                elif tx is not int:
                    return None
        return torch.tensor(raw_labels, dtype=torch.float32 if has_float else torch.long)
    return None


class ClassificationDataCollatorWithPadding(DataCollatorWithPadding):
    """Pad only the model inputs plus the label: source columns reach the collator (``remove_unused_columns`` defaults
    to False) and ``tokenizer.pad`` fails tensorizing a string."""

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        fast = self._try_collate_direct(features) if type(self) is ClassificationDataCollatorWithPadding else None
        if fast is not None:
            return fast
        keep = set(self.tokenizer.model_input_names).union(("label", "labels"))
        return super().__call__([{k: v for k, v in feature.items() if k in keep} for feature in features])

    def _try_collate_direct(self, features: list[dict[str, Any]]) -> dict[str, Any] | None:
        if (
            self.return_tensors != "pt"
            or not features
            or (self.padding is not True and self.padding not in ("longest", "max_length"))
        ):
            return None
        pad_id = self.tokenizer.pad_token_id
        padding_side = getattr(self.tokenizer, "padding_side", "right")
        if not isinstance(pad_id, int) or isinstance(pad_id, bool) or padding_side not in ("right", "left"):
            return None
        pad_mult = self.pad_to_multiple_of
        if pad_mult is not None and (isinstance(pad_mult, bool) or not isinstance(pad_mult, int) or pad_mult <= 0):
            return None
        names = getattr(self.tokenizer, "model_input_names", None)
        if not isinstance(names, (list, tuple)) or not names or names[0] != "input_ids":
            return None
        model_inputs = frozenset(names)
        extra_model_inputs = model_inputs - _FAST_INPUT_KEYS

        first = features[0]
        if not isinstance(first, Mapping) or "input_ids" not in first:
            return None
        has_attn = "attention_mask" in model_inputs and "attention_mask" in first
        label_key = "labels" if "labels" in first else ("label" if "label" in first else None)
        if "label" in first and "labels" in first:
            return None

        raw_ids: list[Any] = []
        raw_attn: list[Any] = []
        raw_labels: list[Any] = []
        ids_plain = True
        attn_plain = True
        max_row = 0
        for ex in features:
            if not isinstance(ex, Mapping) or "input_ids" not in ex:
                return None
            if any(k in ex for k in extra_model_inputs):
                return None
            if ("attention_mask" in model_inputs and ("attention_mask" in ex) != has_attn) or (
                "label" in ex and "labels" in ex
            ):
                return None
            ex_label_key = "labels" if "labels" in ex else ("label" if "label" in ex else None)
            if ex_label_key != label_key:
                return None
            ids_v = ex["input_ids"]
            p_ids = is_plain_int_seq(ids_v)
            if not (p_ids or is_cpu_long_1d(ids_v)):
                return None
            row_len = len(ids_v)
            if row_len <= 0:
                return None
            ids_plain = ids_plain and p_ids
            if row_len > max_row:
                max_row = row_len
            if has_attn:
                attn_v = ex["attention_mask"]
                p_attn = is_plain_int_seq(attn_v)
                if not (p_attn or is_cpu_long_1d(attn_v)) or len(attn_v) != row_len:
                    return None
                attn_plain = attn_plain and p_attn
                raw_attn.append(attn_v)
            if label_key is not None:
                raw_labels.append(ex[label_key])
            raw_ids.append(ids_v)

        if self.padding == "max_length":
            if (
                self.max_length is None
                or isinstance(self.max_length, bool)
                or not isinstance(self.max_length, int)
                or self.max_length < max_row
            ):
                return None
            width = self.max_length
        else:
            width = max_row
        if pad_mult is not None:
            rem = width % pad_mult
            if rem:
                width += pad_mult - rem

        labels_t = _build_labels_tensor(raw_labels) if label_key is not None else None
        if label_key is not None and labels_t is None:
            return None

        flat_ids, id_rows = _resolve_column_1d(raw_ids, ids_plain)
        if flat_ids is None and id_rows is None:
            return None

        flat_attn: torch.Tensor | None = None
        attn_rows: list[torch.Tensor] | None = None
        if has_attn:
            flat_attn, attn_rows = _resolve_column_1d(raw_attn, attn_plain)
            if flat_attn is None and attn_rows is None:
                return None

        n_rows = len(features)
        left_pad = padding_side == "left"
        emit_mask = has_attn or "attention_mask" in model_inputs
        input_ids = torch.full((n_rows, width), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((n_rows, width), dtype=torch.long) if emit_mask else None

        if flat_ids is not None:
            copy_flat_into_2d(
                flat_ids,
                raw_ids,
                input_ids,
                None if has_attn else attention_mask,
                left=left_pad,
            )
        else:
            assert id_rows is not None
            for i, row_ids_t in enumerate(id_rows):
                row_len = int(row_ids_t.shape[0])
                lo = width - row_len if left_pad else 0
                hi = width if left_pad else row_len
                input_ids[i, lo:hi] = row_ids_t
                if attention_mask is not None and not has_attn:
                    attention_mask[i, lo:hi] = 1

        if attention_mask is not None and has_attn:
            if flat_attn is not None:
                copy_flat_into_2d(flat_attn, raw_attn, attention_mask, left=left_pad)
            else:
                assert attn_rows is not None
                for i, row_attn_t in enumerate(attn_rows):
                    row_len = int(row_attn_t.shape[0])
                    lo = width - row_len if left_pad else 0
                    hi = width if left_pad else row_len
                    attention_mask[i, lo:hi] = row_attn_t

        batch: dict[str, Any] = {"input_ids": input_ids}
        if attention_mask is not None:
            batch["attention_mask"] = attention_mask
        if labels_t is not None:
            batch["labels"] = labels_t
        return batch
