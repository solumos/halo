"""Shared flat-buffer padding primitives for direct single-pass PyTorch collators."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch


def is_plain_int_seq(value: Any) -> bool:
    """True for a Python list or tuple that is empty or starts with an exact ``int`` (excluding ``bool``)."""
    if isinstance(value, (list, tuple)):
        return not value or type(value[0]) is int
    return False


def is_plain_float_seq(value: Any) -> bool:
    """True for a Python list or tuple that is empty or starts with an exact ``float`` or ``int``."""
    if isinstance(value, (list, tuple)):
        return not value or type(value[0]) in (float, int)
    return False


def is_cpu_long_1d(value: Any) -> bool:
    """True for a 1D CPU ``torch.long`` tensor."""
    return (
        isinstance(value, torch.Tensor)
        and value.ndim == 1
        and value.device.type == "cpu"
        and value.dtype == torch.long
    )


def try_flatten_int_sequences(seqs: Sequence[Any]) -> torch.Tensor | None:
    """Concatenate plain Python integer sequences into one 1D ``torch.long`` tensor without forced truncation.

    Returns ``None`` if any row is not a plain integer sequence, total length is 0, or PyTorch does not infer
    a 1D ``torch.long`` tensor of exact concatenated length.
    """
    flat: list[int] = []
    for seq in seqs:
        if not is_plain_int_seq(seq):
            return None
        if seq:
            flat.extend(seq)
    if not flat:
        return None
    try:
        tensor = torch.tensor(flat)
    except (TypeError, ValueError, RuntimeError):
        return None
    if tensor.ndim != 1 or tensor.dtype != torch.long or tensor.shape[0] != len(flat):
        return None
    return tensor


def try_flatten_float_sequences(seqs: Sequence[Any]) -> torch.Tensor | None:
    """Concatenate plain Python numeric sequences into one 1D ``torch.float32`` tensor, or ``None``."""
    flat: list[float] = []
    for seq in seqs:
        if not is_plain_float_seq(seq):
            return None
        if seq:
            flat.extend(seq)
    if not flat:
        return None
    try:
        tensor = torch.tensor(flat, dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError):
        return None
    if tensor.ndim != 1 or tensor.shape[0] != len(flat):
        return None
    return tensor


def copy_flat_into_2d(
    flat_t: torch.Tensor,
    seqs: Sequence[Any],
    dst: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    left: bool = False,
) -> None:
    """Scatter slices of ``flat_t`` matching ``len(seq)`` for each row of ``seqs`` into 2D buffer ``dst``."""
    width = dst.shape[1]
    offset = 0
    for row_idx, seq in enumerate(seqs):
        length = len(seq)
        if length == 0:
            continue
        row_slice = flat_t[offset : offset + length]
        offset += length
        if left:
            start = width - length
            dst[row_idx, start:] = row_slice
            if mask is not None:
                mask[row_idx, start:] = 1
        else:
            dst[row_idx, :length] = row_slice
            if mask is not None:
                mask[row_idx, :length] = 1
