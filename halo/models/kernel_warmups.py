"""The load-time kernel warm-ups a family's patches register, run once by the post-load finalization so no kernel
compiles mid-run."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

KernelWarmup = Callable[[nn.Module], None]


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


_DEFAULT_WARMUP_SCOPE = KernelWarmupScope()
_active_warmup_scope: KernelWarmupScope = _DEFAULT_WARMUP_SCOPE
_warmups: list[KernelWarmup] = []


def active_kernel_warmup_scope() -> KernelWarmupScope:
    """Return the active load-time warmup scope (defaults to warming every variant)."""
    return _active_warmup_scope


@contextmanager
def kernel_warmup_scope(scope: KernelWarmupScope) -> Iterator[None]:
    """Pin ``scope`` for load-time kernel warmups run inside this block, restoring the prior scope on exit."""
    global _active_warmup_scope
    previous = _active_warmup_scope
    _active_warmup_scope = scope
    try:
        yield
    finally:
        _active_warmup_scope = previous


def register_kernel_warmup(warmup: KernelWarmup) -> None:
    """Idempotent. ``warmup(model)`` is rank-local, takes no collective and compiles only what ``model``'s own
    modules run."""
    if warmup not in _warmups:
        _warmups.append(warmup)


def warm_registered_kernels(model: nn.Module) -> None:
    """Runs every registered warm-up with autograd on and inference mode off: a warm-up compiles the backward by
    running it, which a model loaded under ``no_grad`` or ``inference_mode`` would otherwise forbid."""
    with torch.inference_mode(False), torch.enable_grad():
        for warmup in _warmups:
            warmup(model)
