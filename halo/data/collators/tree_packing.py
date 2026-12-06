"""Tree-packing collator: prefix-sharing trees as one flattened row plus tensors giving each token its own path."""

from typing import Any

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase

from halo.data.collators.packing import DataCollatorWithPacking
from halo.data.collators.tensor_padding import try_flatten_int_sequences
from halo.data.tree_layout import DEPTH_COLUMN, POSITION_COLUMN, TRAINED_COLUMN
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.tree_plan import (
    FULL_ATTENTION_FORMS,
    TREE_ATTENTION_KEY,
    FullAttentionForm,
    build_node_table,
    build_tree_attention_plan,
)


class DataCollatorWithTreePacking(DataCollatorWithPacking):
    """One ``[1, total]`` row whose labels are the trained tokens, plus the attention plan under ``tree_attention``
    (skipped for plain documents unless ``conv_kernel`` or key-selecting ``sparse_attention`` layers read segments off
    it). A packing collator by class, so every trainer gate matching one applies."""

    required_dataset_columns: tuple[str, ...] = (TRAINED_COLUMN, POSITION_COLUMN, DEPTH_COLUMN)

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        *,
        sliding_window: int | None,
        full_form: FullAttentionForm,
        conv_kernel: int | None = None,
        sparse_attention: bool = False,
    ):
        if full_form not in FULL_ATTENTION_FORMS:
            raise ValueError(f"full_form must be one of {FULL_ATTENTION_FORMS}, got {full_form!r}.")
        super().__init__(tokenizer=tokenizer)
        self.sliding_window = sliding_window
        self.full_form = full_form
        self.conv_kernel = conv_kernel
        self.sparse_attention = sparse_attention

    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.flatten_to_single_row:
            raise ValueError(
                "tree packing flattens the batch into one row and cannot keep packed rows apart, "
                "which pipeline parallelism requires. Disable tree packing under pipeline parallelism."
            )

        def _to_1d_tensor(value: Any, dtype: torch.dtype) -> torch.Tensor:
            if isinstance(value, np.ndarray) and not value.flags.writeable:
                value = value.copy()
            return torch.as_tensor(value, dtype=dtype)

        def column(name: str, dtype: torch.dtype) -> torch.Tensor:
            if len(examples) == 1:
                tensor = _to_1d_tensor(examples[0][name], dtype)
                return tensor.clone() if isinstance(examples[0][name], torch.Tensor) else tensor
            if not examples:
                return torch.empty(0, dtype=dtype)
            raw = [example[name] for example in examples]
            if dtype == torch.long:
                flat = try_flatten_int_sequences(raw)
                if flat is not None:
                    return flat
            elif dtype == torch.bool and all(
                isinstance(seq, (list, tuple)) and (not seq or type(seq[0]) is bool) for seq in raw
            ):
                flat_b: list[bool] = []
                for seq in raw:
                    if seq:
                        flat_b.extend(seq)
                if flat_b:
                    try:
                        tensor = torch.tensor(flat_b, dtype=torch.bool)
                        if tensor.ndim == 1 and tensor.shape[0] == len(flat_b):
                            return tensor
                    except (TypeError, ValueError, RuntimeError):
                        pass
            parts = [_to_1d_tensor(value, dtype) for value in raw]
            return torch.cat(parts, dim=0)

        input_ids, position_ids = column("input_ids", torch.long), column(POSITION_COLUMN, torch.long)
        trained = column(TRAINED_COLUMN, torch.bool)
        table = build_node_table(position_ids, column(DEPTH_COLUMN, torch.long))
        if trained[table.starts].any():
            raise ValueError(
                "a tree node starts on a trained token: the loss pairs every label with the token "
                "before it in the row, which across a node boundary belongs to another branch."
            )
        labels = input_ids.masked_fill(~trained, LABEL_IGNORE_INDEX)
        batch = {"input_ids": input_ids[None], "labels": labels[None], POSITION_COLUMN: position_ids[None]}
        if table.has_branches or self.conv_kernel is not None or self.sparse_attention:
            batch[TREE_ATTENTION_KEY] = build_tree_attention_plan(
                table,
                sliding_window=self.sliding_window,
                full_form=self.full_form,
                conv_kernel=self.conv_kernel,
                sparse_attention=self.sparse_attention,
            )
        return batch
