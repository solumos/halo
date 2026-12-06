"""Direct single-pass preallocated preference collators subclassing TRL's DPO, KTO, and reward preference collators."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from trl.trainer.dpo_trainer import DataCollatorForPreference as TRLDPODataCollatorForPreference
from trl.trainer.kto_trainer import DataCollatorForUnpairedPreference as TRLDataCollatorForUnpairedPreference
from trl.trainer.reward_trainer import DataCollatorForPreference as TRLRewardDataCollatorForPreference

from halo.data.collators.tensor_padding import is_cpu_long_1d, is_plain_int_seq


def _is_valid_pad_multiple(pad_to_multiple_of: int | None) -> bool:
    return pad_to_multiple_of is None or (
        isinstance(pad_to_multiple_of, int) and not isinstance(pad_to_multiple_of, bool) and pad_to_multiple_of > 0
    )


def _round_width(max_len: int, pad_to_multiple_of: int | None) -> int:
    if pad_to_multiple_of is None:
        return max_len
    rem = max_len % pad_to_multiple_of
    return max_len + (pad_to_multiple_of - rem) if rem else max_len


def _coerce_strict_1d_long(seq: Any, expected_len: int) -> torch.Tensor | None:
    """Convert ``seq`` without forced integer truncation, returning ``None`` unless it is a 1D ``torch.long`` tensor."""
    if isinstance(seq, torch.Tensor):
        if seq.ndim == 1 and seq.device.type == "cpu" and seq.dtype == torch.long and seq.shape[0] == expected_len:
            return seq
        return None
    try:
        tensor = torch.as_tensor(seq)
    except (TypeError, ValueError, RuntimeError):
        return None
    if tensor.ndim != 1 or tensor.dtype != torch.long or tensor.shape[0] != expected_len:
        return None
    return tensor


def _dpo_slice_bounds(
    n_prompt: int, n_comp: int, max_length: int | None, truncation_mode: str
) -> tuple[int, int, int, int]:
    """Return ``(p_lo, p_hi, c_lo, c_hi)`` matching ``(prompt + comp)[sl]`` without allocating intermediate lists."""
    total = n_prompt + n_comp
    if max_length is None or total <= max_length:
        return 0, n_prompt, 0, n_comp
    if truncation_mode == "keep_start":
        p_hi = min(n_prompt, max_length)
        return 0, p_hi, 0, max_length - p_hi
    drop = total - max_length
    if drop < n_prompt:
        return drop, n_prompt, 0, n_comp
    return n_prompt, n_prompt, drop - n_prompt, n_comp


@dataclass
class DirectDataCollatorForDPOPreference(TRLDPODataCollatorForPreference):
    """Single-pass preallocated drop-in replacement for TRL's ``dpo_trainer.DataCollatorForPreference``.

    Avoids per-row list concatenations, Python mask list allocations, per-row ``torch.tensor`` calls, and three
    ``trl.trainer.utils.pad`` passes. Falls back to ``super().torch_call`` on non-standard inputs or edge configs.
    """

    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        batch = self._try_collate_direct(examples)
        if batch is not None:
            return batch
        return super().torch_call(examples)

    def _try_collate_direct(self, examples: list[dict[str, Any]]) -> dict[str, Any] | None:
        if (
            self.return_tensors != "pt"
            or not examples
            or self.truncation_mode not in ("keep_start", "keep_end")
            or not isinstance(self.pad_token_id, int)
            or isinstance(self.pad_token_id, bool)
            or not _is_valid_pad_multiple(self.pad_to_multiple_of)
        ):
            return None
        max_length = self.max_length
        if max_length is not None and (
            not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0
        ):
            return None

        n_examples = len(examples)
        all_plain_lists = True
        rows_meta: list[tuple[Any, Any, int, int, int, int]] = []
        max_len = 0

        # Chosen half first (0..B-1), rejected half second (B..2B-1), matching TRL's concatenated batch layout.
        for side_key in ("chosen_ids", "rejected_ids"):
            for ex in examples:
                if not isinstance(ex, Mapping) or "prompt_ids" not in ex or side_key not in ex:
                    return None
                p_seq = ex["prompt_ids"]
                c_seq = ex[side_key]
                p_plain = is_plain_int_seq(p_seq)
                c_plain = is_plain_int_seq(c_seq)
                if not (p_plain or is_cpu_long_1d(p_seq)) or not (c_plain or is_cpu_long_1d(c_seq)):
                    return None
                if not (p_plain and c_plain):
                    all_plain_lists = False
                p_lo, p_hi, c_lo, c_hi = _dpo_slice_bounds(len(p_seq), len(c_seq), max_length, self.truncation_mode)
                row_len = (p_hi - p_lo) + (c_hi - c_lo)
                if row_len > max_len:
                    max_len = row_len
                rows_meta.append((p_seq, c_seq, p_lo, p_hi, c_lo, c_hi))

        if max_len == 0:
            return None
        # TRL calls torch.tensor([]) on an empty plain-list row 0, yielding float32 for the whole padded batch.
        r0_p, r0_c, r0_plo, r0_phi, r0_clo, r0_chi = rows_meta[0]
        if (r0_phi - r0_plo) + (r0_chi - r0_clo) == 0 and not (
            isinstance(r0_p, torch.Tensor) or isinstance(r0_c, torch.Tensor)
        ):
            return None

        width = _round_width(max_len, self.pad_to_multiple_of)
        n_rows = 2 * n_examples
        input_ids = torch.full((n_rows, width), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((n_rows, width), dtype=torch.long)
        completion_mask = torch.zeros((n_rows, width), dtype=torch.long)

        if all_plain_lists:
            # Build one contiguous flat buffer and convert to a Tensor once without forcing dtype truncation.
            flat_ids: list[int] = []
            for p_seq, c_seq, p_lo, p_hi, c_lo, c_hi in rows_meta:
                if p_hi > p_lo:
                    flat_ids.extend(p_seq[p_lo:p_hi])
                if c_hi > c_lo:
                    flat_ids.extend(c_seq[c_lo:c_hi])
            try:
                flat_t = torch.tensor(flat_ids)
            except (TypeError, ValueError, RuntimeError):
                return None
            if flat_t.ndim != 1 or flat_t.dtype != torch.long or flat_t.shape[0] != len(flat_ids):
                return None
            offset = 0
            for row_idx, (_p_seq, _c_seq, p_lo, p_hi, c_lo, c_hi) in enumerate(rows_meta):
                p_kept = p_hi - p_lo
                c_kept = c_hi - c_lo
                row_len = p_kept + c_kept
                if row_len > 0:
                    input_ids[row_idx, :row_len] = flat_t[offset : offset + row_len]
                    attention_mask[row_idx, :row_len] = 1
                    if c_kept > 0:
                        completion_mask[row_idx, p_kept:row_len] = 1
                    offset += row_len
        else:
            for row_idx, (p_seq, c_seq, p_lo, p_hi, c_lo, c_hi) in enumerate(rows_meta):
                p_kept = p_hi - p_lo
                c_kept = c_hi - c_lo
                row_len = p_kept + c_kept
                if p_kept > 0:
                    p_t = _coerce_strict_1d_long(p_seq[p_lo:p_hi], p_kept)
                    if p_t is None:
                        return None
                    input_ids[row_idx, :p_kept] = p_t
                if c_kept > 0:
                    c_t = _coerce_strict_1d_long(c_seq[c_lo:c_hi], c_kept)
                    if c_t is None:
                        return None
                    input_ids[row_idx, p_kept:row_len] = c_t
                    completion_mask[row_idx, p_kept:row_len] = 1
                if row_len > 0:
                    attention_mask[row_idx, :row_len] = 1

        output: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "completion_mask": completion_mask,
        }
        if "ref_chosen_logps" in examples[0]:
            output["ref_chosen_logps"] = torch.tensor([ex["ref_chosen_logps"] for ex in examples])
        if "ref_rejected_logps" in examples[0]:
            output["ref_rejected_logps"] = torch.tensor([ex["ref_rejected_logps"] for ex in examples])
        return output


@dataclass
class DirectDataCollatorForRewardPreference(TRLRewardDataCollatorForPreference):
    """Single-pass preallocated drop-in replacement for TRL's ``reward_trainer.DataCollatorForPreference``.

    Avoids per-row ``torch.tensor`` and ``torch.ones_like`` allocations and two ``trl.trainer.utils.pad`` passes.
    Falls back to ``super().torch_call`` on non-standard inputs or empty batches.
    """

    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        batch = self._try_collate_direct(examples)
        if batch is not None:
            return batch
        return super().torch_call(examples)

    def _try_collate_direct(self, examples: list[dict[str, Any]]) -> dict[str, Any] | None:
        if (
            self.return_tensors != "pt"
            or not examples
            or not isinstance(self.pad_token_id, int)
            or isinstance(self.pad_token_id, bool)
            or not _is_valid_pad_multiple(self.pad_to_multiple_of)
        ):
            return None

        n_examples = len(examples)
        all_plain_lists = True
        seqs: list[Any] = []
        max_len = 0

        for side_key in ("chosen_ids", "rejected_ids"):
            for ex in examples:
                if not isinstance(ex, Mapping) or side_key not in ex:
                    return None
                seq = ex[side_key]
                plain = is_plain_int_seq(seq)
                if not (plain or is_cpu_long_1d(seq)):
                    return None
                if not plain:
                    all_plain_lists = False
                row_len = len(seq)
                if row_len > max_len:
                    max_len = row_len
                seqs.append(seq)

        if max_len == 0:
            return None
        # TRL calls torch.tensor([]) on an empty plain-list row 0, yielding float32 for input_ids and attention_mask.
        if len(seqs[0]) == 0 and not isinstance(seqs[0], torch.Tensor):
            return None

        width = _round_width(max_len, self.pad_to_multiple_of)
        n_rows = 2 * n_examples
        input_ids = torch.full((n_rows, width), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((n_rows, width), dtype=torch.long)

        if all_plain_lists:
            flat_ids: list[int] = []
            for seq in seqs:
                if seq:
                    flat_ids.extend(seq)
            try:
                flat_t = torch.tensor(flat_ids)
            except (TypeError, ValueError, RuntimeError):
                return None
            if flat_t.ndim != 1 or flat_t.dtype != torch.long or flat_t.shape[0] != len(flat_ids):
                return None
            offset = 0
            for row_idx, seq in enumerate(seqs):
                row_len = len(seq)
                if row_len > 0:
                    input_ids[row_idx, :row_len] = flat_t[offset : offset + row_len]
                    attention_mask[row_idx, :row_len] = 1
                    offset += row_len
        else:
            for row_idx, seq in enumerate(seqs):
                row_len = len(seq)
                if row_len > 0:
                    row_t = _coerce_strict_1d_long(seq, row_len)
                    if row_t is None:
                        return None
                    input_ids[row_idx, :row_len] = row_t
                    attention_mask[row_idx, :row_len] = 1

        output: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "margin" in examples[0]:
            output["margin"] = torch.tensor([ex["margin"] for ex in examples], dtype=torch.float)
        return output


@dataclass
class DirectDataCollatorForUnpairedPreference(TRLDataCollatorForUnpairedPreference):
    """Single-pass preallocated drop-in replacement for TRL's ``kto_trainer.DataCollatorForUnpairedPreference``.

    Avoids per-row list concatenations, Python mask list allocations, per-row ``torch.tensor`` / ``torch.ones``
    allocations, and up to six ``trl.trainer.utils.pad`` passes when ``KL_completion_ids`` is present. Falls back
    to ``super().torch_call`` on non-standard inputs or edge configs.
    """

    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        batch = self._try_collate_direct(examples)
        if batch is not None:
            return batch
        return super().torch_call(examples)

    def _try_collate_direct(self, examples: list[dict[str, Any]]) -> dict[str, Any] | None:
        if (
            self.return_tensors != "pt"
            or not examples
            or not isinstance(self.pad_token_id, int)
            or isinstance(self.pad_token_id, bool)
            or not _is_valid_pad_multiple(self.pad_to_multiple_of)
        ):
            return None
        max_length = self.max_length
        if max_length is not None and (
            not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0
        ):
            return None
        first = examples[0]
        if not isinstance(first, Mapping):
            return None

        has_ref = "ref_logps" in first
        has_ref_kl = "ref_KL_logps" in first
        for ex in examples:
            if not isinstance(ex, Mapping) or "label" not in ex:
                return None
            if (has_ref and "ref_logps" not in ex) or (has_ref_kl and "ref_KL_logps" not in ex):
                return None

        n_examples = len(examples)
        output: dict[str, Any] = {}
        for prefix, ids_key in (("", "completion_ids"), ("KL_", "KL_completion_ids")):
            if ids_key not in first:
                continue
            all_plain_lists = True
            rows_meta: list[tuple[Any, Any, int, int]] = []
            max_len = 0
            for ex in examples:
                if "prompt_ids" not in ex or ids_key not in ex:
                    return None
                p_seq = ex["prompt_ids"]
                c_seq = ex[ids_key]
                p_plain = is_plain_int_seq(p_seq)
                c_plain = is_plain_int_seq(c_seq)
                if not (p_plain or is_cpu_long_1d(p_seq)) or not (c_plain or is_cpu_long_1d(c_seq)):
                    return None
                if not (p_plain and c_plain):
                    all_plain_lists = False
                p_len = len(p_seq)
                c_len = len(c_seq)
                if max_length is None:
                    p_kept, c_kept = p_len, c_len
                else:
                    p_kept = min(p_len, max_length)
                    c_kept = min(c_len, max_length - p_kept)
                row_len = p_kept + c_kept
                if row_len > max_len:
                    max_len = row_len
                rows_meta.append((p_seq, c_seq, p_kept, c_kept))

            if max_len == 0:
                return None

            width = _round_width(max_len, self.pad_to_multiple_of)
            input_ids = torch.full((n_examples, width), self.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((n_examples, width), dtype=torch.long)
            completion_mask = torch.zeros((n_examples, width), dtype=torch.long)

            if all_plain_lists:
                flat_ids: list[int] = []
                for p_seq, c_seq, p_kept, c_kept in rows_meta:
                    if p_kept > 0:
                        flat_ids.extend(p_seq[:p_kept])
                    if c_kept > 0:
                        flat_ids.extend(c_seq[:c_kept])
                try:
                    flat_t = torch.tensor(flat_ids)
                except (TypeError, ValueError, RuntimeError):
                    return None
                if flat_t.ndim != 1 or flat_t.dtype != torch.long or flat_t.shape[0] != len(flat_ids):
                    return None
                offset = 0
                for row_idx, (_p_seq, _c_seq, p_kept, c_kept) in enumerate(rows_meta):
                    row_len = p_kept + c_kept
                    if row_len > 0:
                        input_ids[row_idx, :row_len] = flat_t[offset : offset + row_len]
                        attention_mask[row_idx, :row_len] = 1
                        if c_kept > 0:
                            completion_mask[row_idx, p_kept:row_len] = 1
                        offset += row_len
            else:
                for row_idx, (p_seq, c_seq, p_kept, c_kept) in enumerate(rows_meta):
                    row_len = p_kept + c_kept
                    if p_kept > 0:
                        p_t = _coerce_strict_1d_long(p_seq[:p_kept], p_kept)
                        if p_t is None:
                            return None
                        input_ids[row_idx, :p_kept] = p_t
                    if c_kept > 0:
                        c_t = _coerce_strict_1d_long(c_seq[:c_kept], c_kept)
                        if c_t is None:
                            return None
                        input_ids[row_idx, p_kept:row_len] = c_t
                        completion_mask[row_idx, p_kept:row_len] = 1
                    if row_len > 0:
                        attention_mask[row_idx, :row_len] = 1

            output[f"{prefix}input_ids"] = input_ids
            output[f"{prefix}attention_mask"] = attention_mask
            output[f"{prefix}completion_mask"] = completion_mask

        if has_ref:
            output["ref_logps"] = torch.tensor([ex["ref_logps"] for ex in examples])
        if has_ref_kl:
            output["ref_KL_logps"] = torch.tensor([ex["ref_KL_logps"] for ex in examples])
        output["label"] = torch.tensor([ex["label"] for ex in examples])
        return output
