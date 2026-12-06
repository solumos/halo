"""Flattened-row SFT collators: packed rows whose position_ids reset at each document of TRL's ``seq_lengths``, and
padding-free batches for a varlen flash kernel. TRL forces ``padding_free`` for "bfd" and rejects custom collators, so
these run with ``padding_free=False`` and ``skip_prepare_dataset``."""

import threading
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerBase
from transformers.data.data_collator import DefaultDataCollator

from halo.data.collators.padded import collate_preserving_precomputed_labels
from halo.data.collators.tensor_padding import copy_flat_into_2d, try_flatten_int_sequences
from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    SpanBounds,
    build_span_labels,
    mask_batch_to_completion_spans,
    resolve_span_bounds,
    resolve_spans_or_warn,
    warn_completion_span_miss,
)
from halo.data.preprocessed.bpe_encoder import build_chat_labels_array
from halo.data.turn_markers import (
    reject_missing_response_marker,
    resolve_eos_token_ids,
    tokenize_response_template,
    warn_if_pad_equals_eos,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.segment_markers import (
    SegmentMarkers,
    positions_restart,
    segment_marker_kwargs,
    single_row_varlen_kwargs,
)

# Every position-0 reset is a varlen segment the FA4 backward pays for; a ramped pad tail bounds their count.
PAD_TAIL_SEGMENT_CHUNK = 256
_FAST_PACKED_KEYS = frozenset({"input_ids", "labels", "seq_lengths"})

_shared_arange: torch.Tensor | None = None
_shared_arange_lock = threading.Lock()


def _get_shared_arange(length: int) -> torch.Tensor:
    """Return a read-only ``int64`` view ``0..length-1`` without allocating a new tensor per document."""
    global _shared_arange
    buf = _shared_arange
    if buf is None or buf.numel() < length:
        with _shared_arange_lock:
            buf = _shared_arange
            if buf is None or buf.numel() < length:
                buf = torch.arange(max(length, 65536), dtype=torch.long)
                _shared_arange = buf
    return buf[:length]


def _mask_flat_documents_c99(
    input_ids_1d: torch.Tensor,
    doc_offs: np.ndarray,
    *,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
    response_prompt_template: str | list[int],
    tokenizer: PreTrainedTokenizerBase,
    row_label: str,
    train_on_last_assistant_only: bool = False,
) -> torch.Tensor | None:
    """Mask all packed/flattened documents in one C99 call under ``PACKED_SPAN_POLICY``, else ``None``."""
    ids_np = input_ids_1d.numpy()
    if ids_np.size > 0 and (int(ids_np.min()) < 0 or int(ids_np.max()) > 0x7FFFFFFF):
        return None
    ids_i32 = ids_np.astype(np.int32, copy=False)
    sb = span_bounds or SpanBounds()
    inj = sb.injected_block
    built = build_chat_labels_array(
        ids_i32,
        doc_offs,
        response_token_ids=response_token_ids,
        eos_token_ids=eos_token_ids,
        include_marker=True,
        bound_by_next_start=True,
        eos_fallback_to_end=True,
        train_on_last_assistant_only=train_on_last_assistant_only,
        turn_opener=sb.turn_opener,
        inj_opener=inj.opener if inj is not None else None,
        inj_head=inj.head if inj is not None else None,
        inj_closer=inj.closer if inj is not None else None,
        ignore_index=LABEL_IGNORE_INDEX,
        num_threads=1,
    )
    if built is None:
        return None
    labels_i32, miss_u8 = built
    # Preserve document-boundary masking at position 0 of each document (matches position_ids == 0 masking).
    if len(doc_offs) > 1:
        labels_i32[doc_offs[:-1]] = LABEL_IGNORE_INDEX
    for miss_idx in np.flatnonzero(miss_u8).tolist():
        s0, s1 = int(doc_offs[miss_idx]), int(doc_offs[miss_idx + 1])
        warn_completion_span_miss(
            ids_i32[s0:s1].tolist(),
            response_prompt_template,
            tokenizer,
            matched_marker=(int(miss_u8[miss_idx]) == 2),
            row_label=row_label,
        )
    return torch.from_numpy(labels_i32.astype(np.int64, copy=False))


def pad_tail_positions(n: int, dtype: torch.dtype = torch.long) -> torch.Tensor:
    return torch.arange(n, dtype=dtype) % PAD_TAIL_SEGMENT_CHUNK


def flatten_packed_batch(batch: dict[str, Any], real_lengths: list[int]) -> dict[str, Any]:
    """Concatenate a packed batch into one ``[1, total]`` row, dropping inter-row padding. transformers detects a
    packed sequence only at batch size 1, and a ``[B>1, L]`` batch without attention_mask attends across documents.
    Each pad would be its own length-1 segment (a final partial pack contributes tens of thousands), and dropping them
    changes no trained value."""
    rows, cols = batch["input_ids"].shape
    keep = torch.cat([torch.arange(n, dtype=torch.long) + i * cols for i, n in enumerate(real_lengths)])
    # ndim == 2 exactly: the gather indexes with token strides, so [B, L, X] would be misindexed.
    return {
        k: v.reshape(1, -1)[:, keep] if isinstance(v, torch.Tensor) and v.ndim == 2 and v.shape == (rows, cols) else v
        for k, v in batch.items()
    }


def _packed_position_ids(input_ids: torch.Tensor, examples: list[Any]) -> torch.Tensor:
    """Restart at 0 at each document of a row's ``seq_lengths``; a row without them is one document over its width."""
    seq_len = input_ids.shape[1]
    position_ids = torch.zeros_like(input_ids)
    for i, example in enumerate(examples):
        seq_lengths = example.get("seq_lengths") if isinstance(example, dict) else None
        if not isinstance(seq_lengths, list):
            position_ids[i] = _get_shared_arange(seq_len)
            continue
        offset = 0
        for length in seq_lengths:
            position_ids[i, offset : offset + length] = _get_shared_arange(length)
            offset += length
        # The kept-rows (PP) path ships this tail to the kernels, so it must be chunked.
        if offset < seq_len:
            position_ids[i, offset:] = pad_tail_positions(seq_len - offset)
    return position_ids


class DataCollatorWithPacking(DataCollatorForLanguageModeling):
    """Packed rows: position_ids reset at each document, no attention_mask, flattened to one ``[1, total]`` row.

    Flash runs its varlen kernel over the ``cu_seq_lens`` handed over, or derives them from position_ids; eager/SDPA
    build a dense ``[L, L]`` packed-sequence mask from them. Both need the family to plumb position_ids or the varlen
    set through (matrix in ``agent-docs/data/collators.md``). Requires right padding, since leading pads would become
    an attended document.

    ``emit_varlen_always`` emits the varlen set on every flattened row, for a mixer that reads it;
    ``emit_varlen_on_flash_restart`` where transformers would derive it on a flash run's multi-document row;
    ``emit_varlen_one_document`` on a one-document batch, which transformers would test for packing. Handing it over
    spares every attention layer that derivation or test and its device syncs."""

    # Kept through HF's signature-column pruning: without ``seq_lengths`` every row is one document.
    required_dataset_columns: tuple[str, ...] = ("seq_lengths",)

    # PP turns this off: its dim-0 microbatch split keeps the rows apart.
    flatten_to_single_row: bool = True

    # The run's opt-in, recorded by the collator factory so a trainer's own check admits what the factory did.
    allow_cross_document_linear_attention: bool = False

    _warned_no_seq_lengths: bool = False

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        return_seq_idx: bool = False,
        emit_varlen_always: bool = False,
        emit_varlen_on_flash_restart: bool = False,
        emit_varlen_one_document: bool = False,
    ):
        if getattr(tokenizer, "padding_side", "right") != "right":
            raise ValueError(
                f"DataCollatorWithPacking requires a right-padding tokenizer, got "
                f"padding_side={tokenizer.padding_side!r}. Packed position_ids are laid out from "
                f"index 0 forward, so leading pads become an attended document and push a real "
                f"document out of the loss entirely. The training loaders force right padding; set "
                f"tokenizer.padding_side='right' if you are constructing this collator directly."
            )
        super().__init__(tokenizer=tokenizer, mlm=False, return_tensors="pt")
        self.return_seq_idx = return_seq_idx
        self.emit_varlen_always = emit_varlen_always
        self.emit_varlen_on_flash_restart = emit_varlen_on_flash_restart
        self.emit_varlen_one_document = emit_varlen_one_document

    def torch_call(self, examples: list[list[int] | Any | dict[str, Any]]) -> dict[str, Any]:
        # Copy mappings first: the pops must not mutate the caller's rows.
        examples = [dict(ex) if isinstance(ex, Mapping) else ex for ex in examples]
        has_packing = any("seq_lengths" in ex for ex in examples if isinstance(ex, dict))

        if not has_packing and not self._warned_no_seq_lengths:
            self._warned_no_seq_lengths = True
            warnings.warn(
                "DataCollatorWithPacking received rows without `seq_lengths`: each row collates as "
                "ONE document, so any concatenated documents inside it attend across each other. "
                "Pack with `bfd`, `bfd_split` or `wrapped`, which all emit the document lengths, "
                "or ignore this if cross-document attention is intended.",
                stacklevel=2,
            )

        if has_packing:
            fast_batch = self._try_collate_packed_direct(examples)
            if fast_batch is not None:
                return fast_batch

        # Popped before the parent tensorizes, one entry per example so the zip below stays row-aligned.
        seq_lengths_list = []
        if has_packing:
            for ex in examples:
                seq_lengths_list.append(ex.pop("seq_lengths", None) if isinstance(ex, dict) else None)

        batch = collate_preserving_precomputed_labels(super().torch_call, examples, self.tokenizer)

        if has_packing:
            for ex, seq_lens in zip(examples, seq_lengths_list, strict=True):
                if isinstance(ex, dict) and seq_lens is not None:
                    ex["seq_lengths"] = seq_lens
            batch["position_ids"] = _packed_position_ids(batch["input_ids"], examples)
            # Dropping the dense all-ones mask lets FA take its varlen path; keeping it leaks.
            batch.pop("attention_mask", None)
            # At a boundary the causal shift predicts across blocked attention, which is noise. Pad tails are ignored
            # by every other route.
            batch["labels"][batch["position_ids"] == 0] = LABEL_IGNORE_INDEX
            batch = self._mask_packed_labels(batch, examples)
            row_lengths = self._real_row_lengths(batch, examples)
            if self.flatten_to_single_row:
                batch = flatten_packed_batch(batch, row_lengths)
            else:
                # Rows keep their padding and carry no mask, so the real tokens count off the lengths.
                batch["row_lengths"] = torch.tensor(row_lengths, dtype=torch.long)
            # The varlen set is only defined on the flattened [1, total] row; PP keeps its rows.
            varlen = self.emit_varlen_always or (
                self.emit_varlen_on_flash_restart and positions_restart(batch["position_ids"])
            )
            markers = SegmentMarkers(seq_idx=self.return_seq_idx, cu_seq_lens=varlen and self.flatten_to_single_row)
            batch.update(segment_marker_kwargs(batch["position_ids"], markers))
        if self.emit_varlen_one_document:
            batch.update(single_row_varlen_kwargs(batch))

        return batch

    @staticmethod
    def _real_row_lengths(batch: dict[str, Any], examples: list[Any]) -> list[int]:
        """A row's ``seq_lengths`` sum, else the full padded width (one document whose pads cannot be told apart)."""
        width = batch["input_ids"].shape[1]
        lengths = []
        for i in range(batch["input_ids"].shape[0]):
            example = examples[i] if i < len(examples) else None
            seq_lengths = example.get("seq_lengths") if isinstance(example, dict) else None
            lengths.append(min(sum(seq_lengths), width) if isinstance(seq_lengths, list) else width)
        return lengths

    def _mask_packed_labels(self, batch: dict[str, Any], examples: list[dict[str, Any]]) -> dict[str, Any]:
        """Per-row label hook on the ``[B, L]`` batch before flattening; subclasses mask completions here."""
        return batch

    def _try_collate_packed_direct(self, examples: list[Any]) -> dict[str, Any] | None:
        """Direct single-pass packed collation bypassing HF ``tokenizer.pad()`` for both flattened and PP batches."""
        if self.mlm or self.pad_to_multiple_of is not None or not examples:
            return None
        is_completion = type(self) is DataCollatorForCompletionOnlyLMWithPacking
        if type(self) is not DataCollatorWithPacking and not is_completion:
            return None

        first = examples[0]
        if not isinstance(first, dict) or "input_ids" not in first:
            return None
        has_precomputed = "labels" in first
        if is_completion and (has_precomputed or not self.response_token_ids):
            return None
        pad_id = self.tokenizer.pad_token_id
        if not self.flatten_to_single_row and pad_id is None:
            return None

        row_lengths: list[int] = []
        raw_lengths: list[int] = []
        all_doc_lens: list[int] = []
        for ex in examples:
            if not isinstance(ex, dict) or not (set(ex.keys()) <= _FAST_PACKED_KEYS):
                return None
            if ("labels" in ex) != has_precomputed or "input_ids" not in ex:
                return None
            seq_lens = ex.get("seq_lengths")
            if not isinstance(seq_lens, list) or not seq_lens:
                return None
            rlen = 0
            for doc_len in seq_lens:
                if isinstance(doc_len, bool) or not isinstance(doc_len, int) or doc_len <= 0:
                    return None
                rlen += doc_len
                all_doc_lens.append(doc_len)
            raw_len = len(ex["input_ids"])
            if raw_len < rlen or (has_precomputed and len(ex["labels"]) != raw_len):
                return None
            row_lengths.append(rlen)
            raw_lengths.append(raw_len)

        total = sum(row_lengths)
        if total <= 0 or total > 0x7FFFFFFF:
            return None

        if self.flatten_to_single_row:
            raw_ids = [ex["input_ids"] for ex in examples]
            flat_ids = (
                try_flatten_int_sequences(raw_ids)
                if all(raw_len == rlen for raw_len, rlen in zip(raw_lengths, row_lengths, strict=True))
                else None
            )
            if flat_ids is not None and int(flat_ids.shape[0]) == total:
                input_ids = flat_ids.unsqueeze(0)
                ids_1d = flat_ids
            else:
                input_ids = torch.empty((1, total), dtype=torch.long)
                ids_1d = input_ids[0]
                cursor = 0
                for seq, rlen in zip(raw_ids, row_lengths, strict=True):
                    row_t = torch.as_tensor(seq, dtype=torch.long)
                    ids_1d[cursor : cursor + rlen] = row_t[:rlen]
                    cursor += rlen
            position_ids = torch.empty((1, total), dtype=torch.long)
            pos_1d = position_ids[0]

            doc_offs = np.empty(len(all_doc_lens) + 1, dtype=np.int32)
            doc_offs[0] = 0
            doc_cursor = 0
            for idx, doc_len in enumerate(all_doc_lens):
                pos_1d[doc_cursor : doc_cursor + doc_len] = _get_shared_arange(doc_len)
                doc_cursor += doc_len
                doc_offs[idx + 1] = doc_cursor

            if is_completion:
                masked_1d = _mask_flat_documents_c99(
                    ids_1d,
                    doc_offs,
                    response_token_ids=self.response_token_ids,
                    eos_token_ids=self.eos_token_ids,
                    span_bounds=self.span_bounds,
                    response_prompt_template=self.response_prompt_template,
                    tokenizer=self.tokenizer,
                    row_label="packed document",
                    train_on_last_assistant_only=self.train_on_last_assistant_only,
                )
                if masked_1d is None:
                    return None
                labels = masked_1d.unsqueeze(0)
            else:
                if has_precomputed:
                    raw_labels = [ex["labels"] for ex in examples]
                    flat_lbl = (
                        try_flatten_int_sequences(raw_labels)
                        if all(len(lbl) == rlen for lbl, rlen in zip(raw_labels, row_lengths, strict=True))
                        else None
                    )
                    if flat_lbl is not None and int(flat_lbl.shape[0]) == total:
                        labels = flat_lbl.unsqueeze(0)
                        lbl_1d = flat_lbl
                    else:
                        labels = torch.empty((1, total), dtype=torch.long)
                        lbl_1d = labels[0]
                        cursor = 0
                        for lbl, rlen in zip(raw_labels, row_lengths, strict=True):
                            lbl_t = torch.as_tensor(lbl, dtype=torch.long)
                            lbl_1d[cursor : cursor + rlen] = lbl_t[:rlen]
                            cursor += rlen
                else:
                    labels = torch.empty((1, total), dtype=torch.long)
                    lbl_1d = labels[0]
                    lbl_1d.copy_(ids_1d)
                    if pad_id is not None and pad_id != self.tokenizer.eos_token_id:
                        lbl_1d[lbl_1d == pad_id] = LABEL_IGNORE_INDEX
                lbl_1d[torch.from_numpy(doc_offs[:-1].astype(np.int64))] = LABEL_IGNORE_INDEX

            batch: dict[str, Any] = {"input_ids": input_ids, "labels": labels, "position_ids": position_ids}
            varlen = self.emit_varlen_always or (self.emit_varlen_on_flash_restart and positions_restart(position_ids))
            markers = SegmentMarkers(seq_idx=self.return_seq_idx, cu_seq_lens=varlen)
            batch.update(segment_marker_kwargs(position_ids, markers))
            if self.emit_varlen_one_document:
                batch.update(single_row_varlen_kwargs(batch))
            return batch

        # Pipeline-parallel kept-rows path (flatten_to_single_row=False): preserve [B, width] shape and row_lengths.
        width = max(raw_lengths)
        n_rows = len(examples)
        input_ids = torch.full((n_rows, width), pad_id, dtype=torch.long)
        position_ids = torch.empty((n_rows, width), dtype=torch.long)
        raw_ids = [ex["input_ids"] for ex in examples]
        flat_ids = try_flatten_int_sequences(raw_ids)
        if flat_ids is not None:
            copy_flat_into_2d(flat_ids, raw_ids, input_ids, left=False)
        else:
            for i, (seq, raw_len) in enumerate(zip(raw_ids, raw_lengths, strict=True)):
                input_ids[i, :raw_len] = torch.as_tensor(seq, dtype=torch.long)
        for i, ex in enumerate(examples):
            offset = 0
            for doc_len in ex["seq_lengths"]:
                position_ids[i, offset : offset + doc_len] = _get_shared_arange(doc_len)
                offset += doc_len
            if offset < width:
                position_ids[i, offset:] = pad_tail_positions(width - offset)

        labels = torch.full((n_rows, width), LABEL_IGNORE_INDEX, dtype=torch.long)
        if is_completion:
            flat_ids = torch.empty(total, dtype=torch.long)
            doc_offs = np.empty(len(all_doc_lens) + 1, dtype=np.int32)
            doc_offs[0] = 0
            cursor = 0
            doc_idx = 0
            for i, (ex, rlen) in enumerate(zip(examples, row_lengths, strict=True)):
                flat_ids[cursor : cursor + rlen] = input_ids[i, :rlen]
                for doc_len in ex["seq_lengths"]:
                    cursor += doc_len
                    doc_idx += 1
                    doc_offs[doc_idx] = cursor
            masked_1d = _mask_flat_documents_c99(
                flat_ids,
                doc_offs,
                response_token_ids=self.response_token_ids,
                eos_token_ids=self.eos_token_ids,
                span_bounds=self.span_bounds,
                response_prompt_template=self.response_prompt_template,
                tokenizer=self.tokenizer,
                row_label="packed document",
                train_on_last_assistant_only=self.train_on_last_assistant_only,
            )
            if masked_1d is None:
                return None
            cursor = 0
            for i, rlen in enumerate(row_lengths):
                labels[i, :rlen] = masked_1d[cursor : cursor + rlen]
                cursor += rlen
        elif has_precomputed:
            raw_labels = [ex["labels"] for ex in examples]
            flat_lbl = try_flatten_int_sequences(raw_labels)
            if flat_lbl is not None:
                copy_flat_into_2d(flat_lbl, raw_labels, labels, left=False)
            else:
                for i, (lbl, raw_len) in enumerate(zip(raw_labels, raw_lengths, strict=True)):
                    labels[i, :raw_len] = torch.as_tensor(lbl, dtype=torch.long)
            labels[position_ids == 0] = LABEL_IGNORE_INDEX
        else:
            for i, raw_len in enumerate(raw_lengths):
                labels[i, :raw_len] = input_ids[i, :raw_len]
            emits_mask = "attention_mask" in getattr(self.tokenizer, "model_input_names", ("attention_mask",))
            if not (pad_id == self.tokenizer.eos_token_id and emits_mask):
                labels[labels == pad_id] = LABEL_IGNORE_INDEX
            labels[position_ids == 0] = LABEL_IGNORE_INDEX

        batch = {
            "input_ids": input_ids,
            "labels": labels,
            "position_ids": position_ids,
            "row_lengths": torch.tensor(row_lengths, dtype=torch.long),
        }
        markers = SegmentMarkers(seq_idx=self.return_seq_idx, cu_seq_lens=False)
        batch.update(segment_marker_kwargs(position_ids, markers))
        if self.emit_varlen_one_document:
            batch.update(single_row_varlen_kwargs(batch))
        return batch


class DataCollatorForCompletionOnlyLMWithPacking(DataCollatorWithPacking):
    """Plus completion-only masking, packed or not; ``response_prompt_template`` (text or ids) marks the start."""

    def __init__(
        self,
        response_prompt_template: str | list[int],
        tokenizer: PreTrainedTokenizerBase,
        train_on_last_assistant_only: bool = False,
        eos_token_ids: frozenset[int] | None = None,
        return_seq_idx: bool = False,
        emit_varlen_always: bool = False,
        emit_varlen_on_flash_restart: bool = False,
        emit_varlen_one_document: bool = False,
    ):
        super().__init__(
            tokenizer=tokenizer,
            return_seq_idx=return_seq_idx,
            emit_varlen_always=emit_varlen_always,
            emit_varlen_on_flash_restart=emit_varlen_on_flash_restart,
            emit_varlen_one_document=emit_varlen_one_document,
        )

        self.response_prompt_template = response_prompt_template
        self.train_on_last_assistant_only = train_on_last_assistant_only
        self.response_token_ids = tokenize_response_template(response_prompt_template, self.tokenizer)
        self.eos_token_ids = eos_token_ids if eos_token_ids is not None else resolve_eos_token_ids(self.tokenizer)
        self.span_bounds = resolve_span_bounds(self.tokenizer, self.response_token_ids, self.eos_token_ids)

        warn_if_pad_equals_eos(self.tokenizer)

    def torch_call(self, examples: list[list[int] | Any | dict[str, Any]]) -> dict[str, Any]:
        # Packed rows are masked in the parent's flow via _mask_packed_labels (pre-flattening).
        batch = super().torch_call(examples)

        has_packing = any("seq_lengths" in ex for ex in examples if isinstance(ex, dict))
        if not has_packing:
            # Unmask only template→EOS spans, as DataCollatorForCompletionOnlyLM does.
            batch = mask_batch_to_completion_spans(
                batch,
                self.response_token_ids,
                self.eos_token_ids,
                self.train_on_last_assistant_only,
                self.response_prompt_template,
                tokenizer=self.tokenizer,
                span_bounds=self.span_bounds,
            )

        return batch

    def _mask_packed_labels(self, batch: dict[str, Any], examples: list[dict[str, Any]]) -> dict[str, Any]:
        for i, example in enumerate(examples):
            labels = batch["labels"][i]
            input_ids = batch["input_ids"][i]
            if not isinstance(example, dict) or "seq_lengths" not in example:
                batch["labels"][i] = self._mask_sequence(labels, input_ids=input_ids)
                continue

            # Every token of a document is real, so a pad-valued one the parent masked trains as on the padded routes.
            restored = (input_ids == self.tokenizer.pad_token_id) & (batch["position_ids"][i] != 0)
            document_labels = torch.where(restored, input_ids, labels)
            new_labels = torch.full_like(labels, LABEL_IGNORE_INDEX)
            offset = 0
            for seq_len in example["seq_lengths"]:
                seq_labels = document_labels[offset : offset + seq_len]
                seq_input_ids = input_ids[offset : offset + seq_len]
                new_labels[offset : offset + seq_len] = self._mask_sequence(seq_labels, input_ids=seq_input_ids)
                offset += seq_len

            batch["labels"][i] = new_labels

        return batch

    def _mask_sequence(self, labels: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Under :data:`~halo.data.completion_spans.PACKED_SPAN_POLICY`, the offline bake's policy. Spans are searched
        in ``input_ids`` but train ``labels``, so a template starting at a document boundary keeps its mask."""
        spans = resolve_spans_or_warn(
            input_ids.tolist(),
            self.response_token_ids,
            self.eos_token_ids,
            train_on_last_assistant_only=self.train_on_last_assistant_only,
            span_policy=PACKED_SPAN_POLICY,
            response_prompt_template=self.response_prompt_template,
            tokenizer=self.tokenizer,
            row_label="packed document",
            span_bounds=self.span_bounds,
        )
        return build_span_labels(labels, input_ids, spans, restore_end=True)


@dataclass
class DataCollatorWithFlattening(DefaultDataCollator):
    """Padding-free: the mini-batch as one ``[1, total_tokens]`` sequence for a varlen flash kernel."""

    tokenizer: PreTrainedTokenizerBase = None
    return_seq_idx: bool = False
    allow_cross_document_linear_attention: bool = False

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        is_labels_provided = "labels" in features[0]

        is_base = type(self) is DataCollatorWithFlattening
        is_completion = type(self) is DataCollatorWithFlatteningAndCompletionMask
        if is_base or is_completion:
            lens = [len(sample["input_ids"]) for sample in features]
            total = sum(lens)
            labels_ok = (not is_labels_provided) or all(
                "labels" in sample and len(sample["labels"]) == doc_len
                for sample, doc_len in zip(features, lens, strict=True)
            )
            if (
                0 < total <= 0x7FFFFFFF
                and all(doc_len > 0 for doc_len in lens)
                and (
                    (is_base and labels_ok)
                    or (is_completion and not is_labels_provided and bool(self.response_token_ids))
                )
            ):
                raw_ids = [sample["input_ids"] for sample in features]
                flat_ids = try_flatten_int_sequences(raw_ids)
                if flat_ids is not None and int(flat_ids.shape[0]) == total:
                    input_ids = flat_ids.unsqueeze(0)
                    ids_1d = flat_ids
                else:
                    input_ids = torch.empty((1, total), dtype=torch.long)
                    ids_1d = input_ids[0]
                    cursor = 0
                    for seq, doc_len in zip(raw_ids, lens, strict=True):
                        ids_1d[cursor : cursor + doc_len] = torch.as_tensor(seq, dtype=torch.long)
                        cursor += doc_len
                position_ids = torch.empty((1, total), dtype=torch.long)
                pos_1d = position_ids[0]
                doc_offs = np.empty(len(lens) + 1, dtype=np.int32)
                doc_offs[0] = 0
                cursor = 0
                for idx, doc_len in enumerate(lens):
                    pos_1d[cursor : cursor + doc_len] = _get_shared_arange(doc_len)
                    cursor += doc_len
                    doc_offs[idx + 1] = cursor

                labels_t: torch.Tensor | None
                if is_completion:
                    masked_1d = _mask_flat_documents_c99(
                        ids_1d,
                        doc_offs,
                        response_token_ids=self.response_token_ids,
                        eos_token_ids=self.eos_token_ids,
                        span_bounds=self.span_bounds,
                        response_prompt_template=self.response_prompt_template,
                        tokenizer=self.tokenizer,
                        row_label="flattened sample",
                        train_on_last_assistant_only=self.train_on_last_assistant_only,
                    )
                    labels_t = masked_1d.unsqueeze(0) if masked_1d is not None else None
                else:
                    if is_labels_provided:
                        raw_labels = [sample["labels"] for sample in features]
                        flat_lbl = try_flatten_int_sequences(raw_labels)
                        if flat_lbl is not None and int(flat_lbl.shape[0]) == total:
                            labels_t = flat_lbl.unsqueeze(0)
                            lbl_1d = flat_lbl
                        else:
                            labels_t = torch.empty((1, total), dtype=torch.long)
                            lbl_1d = labels_t[0]
                            cursor = 0
                            for lbl, doc_len in zip(raw_labels, lens, strict=True):
                                lbl_1d[cursor : cursor + doc_len] = torch.as_tensor(lbl, dtype=torch.long)
                                cursor += doc_len
                    else:
                        labels_t = torch.empty((1, total), dtype=torch.long)
                        lbl_1d = labels_t[0]
                        lbl_1d.copy_(ids_1d)
                    lbl_1d[torch.from_numpy(doc_offs[:-1].astype(np.int64))] = LABEL_IGNORE_INDEX

                if labels_t is not None:
                    batch: dict[str, Any] = {
                        "input_ids": input_ids,
                        "labels": labels_t,
                        "position_ids": position_ids,
                    }
                    markers = SegmentMarkers(seq_idx=self.return_seq_idx, cu_seq_lens=True)
                    batch.update(segment_marker_kwargs(position_ids, markers))
                    return batch

        batch = {"input_ids": [], "labels": [], "position_ids": []}

        for sample in features:
            input_ids = sample["input_ids"]
            if isinstance(input_ids, torch.Tensor):
                input_ids = input_ids.tolist()

            batch["input_ids"] += input_ids

            if is_labels_provided:
                labels = sample["labels"]
                if isinstance(labels, torch.Tensor):
                    labels = labels.tolist()
            else:
                labels = input_ids.copy()

            labels = self._sample_labels(labels, input_ids)

            # A flattened row has no preceding token for the first label, and the shift would read across documents.
            batch["labels"] += [LABEL_IGNORE_INDEX] + labels[1:]

            batch["position_ids"] += list(range(len(input_ids)))

        batch = {key: torch.tensor([value], dtype=torch.int64) for key, value in batch.items()}
        markers = SegmentMarkers(seq_idx=self.return_seq_idx, cu_seq_lens=True)
        batch.update(segment_marker_kwargs(batch["position_ids"], markers))
        return batch

    def _sample_labels(self, labels: list[int], input_ids: list[int]) -> list[int]:
        """Per-sample label hook; subclasses mask here."""
        return labels


@dataclass
class DataCollatorWithFlatteningAndCompletionMask(DataCollatorWithFlattening):
    response_prompt_template: str | list[int] = None
    train_on_last_assistant_only: bool = False
    eos_token_ids: frozenset[int] | None = None

    def __post_init__(self):
        if self.tokenizer is None:
            raise ValueError("tokenizer must be provided")
        reject_missing_response_marker(self.response_prompt_template, True, type(self).__name__)
        self.response_token_ids = tokenize_response_template(self.response_prompt_template, self.tokenizer)

        if self.eos_token_ids is None:
            self.eos_token_ids = resolve_eos_token_ids(self.tokenizer)
        self.span_bounds = resolve_span_bounds(self.tokenizer, self.response_token_ids, self.eos_token_ids)

        warn_if_pad_equals_eos(self.tokenizer)

    def _sample_labels(self, labels: list[int], input_ids: list[int]) -> list[int]:
        """Under ``PACKED_SPAN_POLICY``, as a padding-free sequence has no pad for a terminator-less turn to run into.
        Spans are searched in ``input_ids``: labels with the marker or EOS baked to ``-100`` would match nothing."""
        spans = resolve_spans_or_warn(
            input_ids,
            self.response_token_ids,
            self.eos_token_ids,
            train_on_last_assistant_only=self.train_on_last_assistant_only,
            span_policy=PACKED_SPAN_POLICY,
            response_prompt_template=self.response_prompt_template,
            tokenizer=self.tokenizer,
            row_label="flattened sample",
            span_bounds=self.span_bounds,
        )
        return build_span_labels(labels, input_ids, spans)
