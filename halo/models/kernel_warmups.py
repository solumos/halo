"""The load-time kernel warm-ups a family's patches register, run once by the post-load finalization so no kernel
compiles mid-run."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import nn

from halo.runtime.ranks import get_local_rank, get_local_world_size

KernelWarmup = Callable[[nn.Module], None]
KernelWarmupUnits = Callable[[nn.Module], list[Callable[[], None]]]


@dataclass(frozen=True)
class WarmupHints:
    """Run-scoped hints that narrow load-time kernel warm-ups to variants the run can execute. ``None`` keeps every
    variant warm (unit-test and standalone default)."""

    use_peft: bool | None = None
    lora_rank: int | None = None
    has_images: bool | None = None
    needs_varlen: bool | None = None
    uses_head_ce: bool | None = None
    needs_full_logits: bool | None = None
    max_seq_len: int | None = None
    max_batch_size: int | None = None
    needs_no_grad: bool | None = None
    return_token_accuracy: bool | None = None
    is_cp_mode: bool | None = None
    compact_full_logits: bool | None = None


@dataclass(frozen=True)
class KernelWarmupScope:
    """Optional run-specific hints letting load-time kernel warmups skip variants the current run cannot execute."""

    warm_non_causal: bool = True
    warm_short_rows: bool = True
    warm_varlen: bool = True
    fsdp_bf16_params: bool = False
    batch_size: int | None = None
    min_tokens: int | None = None
    max_tokens: int | None = None
    seq_len_is_pow2: bool | None = None


_DEFAULT_WARMUP_HINTS = WarmupHints()
_DEFAULT_WARMUP_SCOPE = KernelWarmupScope()
_active_warmup_scope: ContextVar[KernelWarmupScope] = ContextVar(
    "halo_kernel_warmup_scope", default=_DEFAULT_WARMUP_SCOPE
)
_warmups: list[KernelWarmup] = []
_warmup_unit_collectors: list[KernelWarmupUnits] = []
_warmup_hints: ContextVar[WarmupHints] = ContextVar("_halo_warmup_hints", default=_DEFAULT_WARMUP_HINTS)


def current_warmup_hints() -> WarmupHints:
    """Return the active run-scoped warm-up hints."""
    return _warmup_hints.get()


@contextmanager
def warmup_hints_scope(
    *,
    use_peft: bool | None = None,
    lora_rank: int | None = None,
    has_images: bool | None = None,
    needs_varlen: bool | None = None,
    uses_head_ce: bool | None = None,
    needs_full_logits: bool | None = None,
    max_seq_len: int | None = None,
    max_batch_size: int | None = None,
    needs_no_grad: bool | None = None,
    return_token_accuracy: bool | None = None,
    is_cp_mode: bool | None = None,
    compact_full_logits: bool | None = None,
) -> Iterator[None]:
    """Scope warm-up hints around model loading so rank-rotated load-time warm-ups skip unreachable variants."""
    token = _warmup_hints.set(
        WarmupHints(
            use_peft=use_peft,
            lora_rank=lora_rank,
            has_images=has_images,
            needs_varlen=needs_varlen,
            uses_head_ce=uses_head_ce,
            needs_full_logits=needs_full_logits,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            needs_no_grad=needs_no_grad,
            return_token_accuracy=return_token_accuracy,
            is_cp_mode=is_cp_mode,
            compact_full_logits=compact_full_logits,
        )
    )
    try:
        yield
    finally:
        _warmup_hints.reset(token)


def active_kernel_warmup_scope() -> KernelWarmupScope:
    """Return the active load-time warmup scope (defaults to warming every variant)."""
    return _active_warmup_scope.get()


@contextmanager
def kernel_warmup_scope(scope: KernelWarmupScope) -> Iterator[None]:
    """Pin ``scope`` for load-time kernel warmups run inside this block, restoring the prior scope on exit."""
    token = _active_warmup_scope.set(scope)
    try:
        yield
    finally:
        _active_warmup_scope.reset(token)


def register_kernel_warmup(warmup: KernelWarmup) -> None:
    """Idempotent. ``warmup(model)`` is rank-local, takes no collective and compiles only what ``model``'s own
    modules run."""
    if warmup not in _warmups:
        _warmups.append(warmup)


def register_kernel_warmup_units(collector: KernelWarmupUnits) -> None:
    """Idempotent. Register a rank-local collector returning atomic warm-up callables so
    :func:`warm_registered_kernels` pools and rotates all warm-up units across ``LOCAL_RANK`` in one pass."""
    if collector not in _warmup_unit_collectors:
        _warmup_unit_collectors.append(collector)


def rotate_units_for_local_rank(units: list[Callable[[], None]]) -> list[Callable[[], None]]:
    """Rotate warm-up units by ``LOCAL_RANK`` so ranks sharing a JIT cache compile distinct kernels in parallel."""
    if len(units) <= 1:
        return units
    local_world = get_local_world_size()
    if local_world <= 1:
        return units
    shift = ((get_local_rank() % local_world) * len(units)) // local_world
    return units[shift:] + units[:shift]


def warm_registered_kernels(model: nn.Module) -> None:
    """Runs every registered warm-up with autograd on and inference mode off: a warm-up compiles the backward by
    running it, which a model loaded under ``no_grad`` or ``inference_mode`` would otherwise forbid."""
    with torch.inference_mode(False), torch.enable_grad():
        pooled_units: list[Callable[[], None]] = []
        for collector in _warmup_unit_collectors:
            pooled_units.extend(collector(model))
        for unit in rotate_units_for_local_rank(pooled_units):
            unit()
        for warmup in _warmups:
            warmup(model)
