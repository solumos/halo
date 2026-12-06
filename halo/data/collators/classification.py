"""Classification collator: strips non-model source columns and pads directly in PyTorch when eligible."""

from collections.abc import Mapping
from typing import Any

import torch
from transformers import DataCollatorWithPadding

_FAST_INPUT_KEYS = frozenset({"input_ids", "attention_mask"})


def _coerce_1d_long(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        if value.ndim != 1 or value.device.type != "cpu" or value.dtype != torch.long or value.shape[0] <= 0:
            return None
        return value
    if not isinstance(value, (list, tuple)) or not value or type(value[0]) is not int:
        return None
    try:
        tensor = torch.as_tensor(value)
    except (TypeError, ValueError, RuntimeError):
        return None
    if tensor.dtype != torch.long or tensor.ndim != 1 or tensor.shape[0] != len(value):
        return None
    return tensor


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

        id_rows: list[torch.Tensor] = []
        attn_rows: list[torch.Tensor] = []
        raw_labels: list[Any] = []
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
            ids_t = _coerce_1d_long(ex["input_ids"])
            if ids_t is None:
                return None
            row_len = int(ids_t.shape[0])
            if has_attn:
                attn_t = _coerce_1d_long(ex["attention_mask"])
                if attn_t is None or int(attn_t.shape[0]) != row_len:
                    return None
                attn_rows.append(attn_t)
            if label_key is not None:
                raw_labels.append(ex[label_key])
            id_rows.append(ids_t)

        max_row = max(int(t.shape[0]) for t in id_rows)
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

        n_rows = len(features)
        left_pad = padding_side == "left"
        emit_mask = has_attn or "attention_mask" in model_inputs
        input_ids = torch.full((n_rows, width), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((n_rows, width), dtype=torch.long) if emit_mask else None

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

        batch: dict[str, Any] = {"input_ids": input_ids}
        if attention_mask is not None:
            batch["attention_mask"] = attention_mask
        if labels_t is not None:
            batch["labels"] = labels_t
        return batch
