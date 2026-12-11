"""The load-time kernel warm-ups a family's patches register, run once by the post-load finalization so no kernel
compiles mid-run."""

from __future__ import annotations

import contextlib
import hashlib
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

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
    min_batch_size: int | None = None
    needs_no_grad: bool | None = None
    return_token_accuracy: bool | None = None
    is_cp_mode: bool | None = None
    compact_full_logits: bool | None = None
    input_requires_grad: bool | None = None
    reentrant_lora_no_eval: bool | None = None
    per_row_position_ids: bool | None = None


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
    cp_size: int = 1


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
    min_batch_size: int | None = None,
    needs_no_grad: bool | None = None,
    return_token_accuracy: bool | None = None,
    is_cp_mode: bool | None = None,
    compact_full_logits: bool | None = None,
    input_requires_grad: bool | None = None,
    reentrant_lora_no_eval: bool | None = None,
    per_row_position_ids: bool | None = None,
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
            min_batch_size=min_batch_size,
            needs_no_grad=needs_no_grad,
            return_token_accuracy=return_token_accuracy,
            is_cp_mode=is_cp_mode,
            compact_full_logits=compact_full_logits,
            input_requires_grad=input_requires_grad,
            reentrant_lora_no_eval=reentrant_lora_no_eval,
            per_row_position_ids=per_row_position_ids,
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
    """Order warm-up units by disjoint ``LOCAL_RANK`` stride first, then remaining units rotated by rank, so ranks
    sharing a JIT cache compile distinct kernels in parallel without colliding when ``N <= local_world`` or
    ``N > local_world``."""
    n = len(units)
    if n <= 1:
        return units
    local_world = get_local_world_size()
    if local_world <= 1:
        return units
    rank = get_local_rank() % local_world
    primary = [units[i] for i in range(rank, n, local_world)]
    secondary: list[Callable[[], None]] = []
    for offset in range(1, local_world):
        peer = (rank + offset) % local_world
        secondary.extend(units[i] for i in range(peer, n, local_world))
    return primary + secondary


def run_coordinated_warmup_units(
    units: list[Callable[[], None]] | list[tuple[str, Callable[[], None]]],
    *,
    cache_dir_env: str,
    lock_prefix: str = "warmup",
) -> None:
    """Run warm-up units in disjoint-stride rank order, coordinating sibling ranks via non-blocking per-unit
    ``fcntl.flock`` files inside ``os.environ[cache_dir_env]`` so two ranks never duplicate an in-flight JIT compile.
    Zero collectives, deadlock-free (at most one lock held at a time), and gracefully falls back to unlocked
    disjoint-stride execution on non-POSIX or unwritable cache dirs."""
    n = len(units)
    if n == 0:
        return
    keyed: list[tuple[str, Callable[[], None]]] = [
        item if isinstance(item, tuple) else (f"{lock_prefix}-{idx}", item) for idx, item in enumerate(units)
    ]
    local_world = get_local_world_size()
    if local_world <= 1:
        for _key, fn in keyed:
            fn()
        return

    rank = get_local_rank() % local_world
    ordered: list[tuple[str, Callable[[], None]]] = [keyed[i] for i in range(rank, n, local_world)]
    for offset in range(1, local_world):
        peer = (rank + offset) % local_world
        ordered.extend(keyed[i] for i in range(peer, n, local_world))

    cache_dir = os.environ.get(cache_dir_env, "").strip()
    lock_dir: str | None = None
    if fcntl is not None and cache_dir:
        candidate = os.path.join(cache_dir, ".halo_warmup_locks")
        try:
            os.makedirs(candidate, exist_ok=True)
            lock_dir = candidate
        except OSError:
            lock_dir = None
    if lock_dir is None:
        for _key, fn in ordered:
            fn()
        return

    deferred: list[tuple[str, Callable[[], None]]] = []
    # Pass 1: claim uncontested units via LOCK_EX|LOCK_NB and compile into the shared on-disk cache; skip units
    # currently being compiled by a sibling rank so every rank stays busy on distinct kernels.
    for unit_key, fn in ordered:
        digest = hashlib.sha256(unit_key.encode("utf-8")).hexdigest()[:16]
        lock_path = os.path.join(lock_dir, f"{lock_prefix}-{digest}.lock")
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        except OSError:
            fn()
            continue
        locked = False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError:
            deferred.append((lock_path, fn))
        except OSError:
            os.close(fd)
            fd = -1
            fn()
        if locked:
            try:
                fn()
            finally:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
        elif fd >= 0:
            os.close(fd)

    # Pass 2: wait via LOCK_SH (0% CPU) until the owning sibling finishes populating the shared disk cache, then
    # call fn() for a fast disk-cache hit to populate this rank's in-memory JIT cache.
    for lock_path, fn in deferred:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        except OSError:
            fn()
            continue
        try:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_SH)
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        fn()


def warm_registered_kernels(model: nn.Module) -> None:
    """Runs every registered warm-up with autograd on and inference mode off: a warm-up compiles the backward by
    running it, which a model loaded under ``no_grad`` or ``inference_mode`` would otherwise forbid."""
    with torch.inference_mode(False), torch.enable_grad():
        pooled_units: list[Callable[[], None]] = []
        for collector in _warmup_unit_collectors:
            pooled_units.extend(collector(model))
        # LPT scheduling (stable sort): claim heaviest Triton compiles first so 8 ranks never stall behind a tail unit.
        pooled_units.sort(key=lambda fn: getattr(fn, "_halo_warmup_weight", 0), reverse=True)
        run_coordinated_warmup_units(pooled_units, cache_dir_env="TRITON_CACHE_DIR", lock_prefix="triton")
        for warmup in _warmups:
            warmup(model)
