"""Frozen expert weights kept in a release's block-scaled format (NVFP4 or MXFP8) and dequantized to bf16 per GEMM.

A bank holds one projection for this rank's experts in ``F.linear`` convention (``[E, N, K]``, blocks along ``K``).
The grouped GEMM dequantizes it for the call and again in backward instead of saving the bf16 weight, and gives the
weight no gradient: a bank is the frozen base under LoRA."""

from __future__ import annotations

import contextlib
import logging
import threading
import weakref
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_flag, env_str, parse_flag
from halo.hardware import is_cuda_memory_stats_monkeypatched, is_cuda_stream_capturing, read_cuda_memory_watermarks
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.lowp.dequant_triton import (
    FUSED_DEQUANT_BLOCK,
    dequantize_bank_triton,
    ensure_dequant_dummy_offs,
    is_even_dequant_bank,
    supports_fused_dequant,
)
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor, dequantize
from halo.kernels.lowp.spec import QuantFormat
from halo.log import warn_once

if TYPE_CHECKING:
    from halo.models.moe.family_specs import FrozenExpertSlot

logger = logging.getLogger(__name__)

# ``dequantize`` holds int64 nibble indices and fp32 elements, ~15x its bf16 output, so it runs a few experts at a time.
_DEQUANT_EXPERT_CHUNK = 4
# Extra free GPU memory reserved beyond the sibling projection before holding a recomputed weight into backward:
# the first projection (gate/up) reserves its sibling + max(1 GiB, 3 * act_bytes); the final projection (down) has no
# sibling and reserves max(512 MiB, 6 * act_bytes) for expert_out + grad_out + grad_expert before popping this slot.
_RECOMPUTE_CACHE_HEADROOM_BYTES = 1 << 30
_RECOMPUTE_CACHE_FINAL_HEADROOM_BYTES = 512 << 20
# At most one layer's gate/up + down weights stay live between recompute and immediate backward.
_MAX_RECOMPUTE_CACHE_ENTRIES = 2
# Wait for four completed forward -> backward transitions per bank before budgeting spare VRAM: EP layers run two
# synthetic forward/backward kernel warm-up passes on step 1 before the real pass, so four transitions cover both
# warm-up passes plus two full training steps (registering every layer's banks and capturing steady-state activations,
# gradients, and optimizer states on the final warmup step without Step-1 warmup peak pollution).
_PERSISTENT_CACHE_MIN_COMPLETED_STEPS = 4
_PERSISTENT_CACHE_MIN_HEADROOM_BYTES = 4 << 30
_PERSISTENT_CACHE_MAX_HEADROOM_BYTES = 6 << 30
_PERSISTENT_CACHE_SMALL_ACT_HEADROOM_BYTES = 2 << 30
_PERSISTENT_CACHE_SMALL_ACT_MAX_HEADROOM_BYTES = 3 << 30
_PERSISTENT_CACHE_HEADROOM_FRACTION = 0.04
_PERSISTENT_CACHE_SMALL_ACT_HEADROOM_FRACTION = 0.02
_PERSISTENT_CACHE_SMALL_ACT_THRESHOLD_BYTES = 384 << 20
# Margin above steady-state peak allocated memory to cover Caching Allocator rounding, MoE unpermute backward spikes,
# and FLCE transient logits without locking out gigabytes of Step-1 warmup reserved segments.
_PERSISTENT_CACHE_ALLOCATOR_SLACK_BYTES = 2 << 30
_PERSISTENT_CACHE_MIN_SLACK_BYTES = 1 << 30
_PERSISTENT_CACHE_MAX_SLACK_BYTES = 4 << 30
_PERSISTENT_CACHE_EVICT_RATIO = 0.75
_PERSISTENT_MEM_POLL_FAST_RATIO = 0.90
_PERSISTENT_MEM_POLL_INTERVAL = 512
# Carve out steady-state Pass-1 replay headroom (attention + attn projections + gate_up/down outputs, ~5-35 ms/GiB)
# ahead of persistent dequantized bank pinning (~0.65 ms/GiB) only at >=160 MiB activations (2k+/4k+ batches where
# Pass-2 replay beats bank pinning; small 1024x1 batches keep full persistent pinning with zero replay carve-out).
_PERSISTENT_REPLAY_RESERVE_ACT_MULT = 2.75
_PERSISTENT_REPLAY_MIN_ACT_BYTES = 160 << 20
# Trust cached device usable total in recompute/prefetch headroom checks only with >=1 GiB cushion above required.
_HEADROOM_CACHED_USABLE_MARGIN_BYTES = 1 << 30
# Pre-allocated CUDA event ring per device to eliminate per-prefetch cudaEventCreate/Destroy churn (dual-bank uses 3).
_PREFETCH_EVENT_RING_SIZE = 32
# Leave at least 1 GiB free beyond the prefetched bank so overlapping dispatch/permute never triggers an early OOM.
_PREFETCH_HEADROOM_BYTES = 1 << 30
# Minimum token count for side-stream full-bank prefetch (below this, empty-expert skipping via offs can save more).
_PREFETCH_MIN_TOKENS = 64
# Minimum routed tokens per local expert before chaining a paired next-bank prefetch ahead of ``F.grouped_mm``:
# below this threshold the GEMM is HBM-bound rather than TensorCore-bound, so overlapping adds memory contention.
_CHAINED_PREFETCH_MIN_TOKENS_PER_EXPERT = 1024
_CHUNKED_RESCUE_MIN_EXPERTS = 8
_CHUNKED_RESCUE_DEFAULT_CHUNKS = 4
_CHUNKED_RESCUE_ULTRA_CHUNKS = 8
_CHUNKED_RESCUE_HEADROOM_FLOOR_BYTES = 512 * 1024 * 1024
_CHUNKED_RESCUE_CHUNK_FLOOR_BYTES = 256 * 1024 * 1024
# Minimum free VRAM reserved above Pass-1 stashed frozen-bank outputs (skipped cleanly when VRAM is tight).
_OUTPUT_REPLAY_MIN_FREE_BYTES = 24 << 30
# Extra cushion above the persistent bank headroom floor in auto post-budget replay so Pass-1 stashing never evicts.
_OUTPUT_REPLAY_POST_PERSIST_CUSHION_BYTES = 2 << 30

_output_replay_tls = threading.local()
_auto_replay_warned: set[str] = set()
_auto_replay_live_bytes: dict[int, int] = {}
_auto_replay_high_water_bytes: dict[int, int] = {}
_auto_replay_last_max_alloc: dict[int, int] = {}
_persistent_evicted_devices: set[int] = set()
_persistent_skip_replay_reserve: set[int] = set()
_frozen_bank_cache_pause_count = 0


@contextlib.contextmanager
def pause_frozen_bank_caches():
    """Temporarily pause persistent bank admission, backward prefetch, and output replay during memory probing."""
    global _frozen_bank_cache_pause_count
    with _persistent_cache_lock:
        _frozen_bank_cache_pause_count += 1
    clear_prefetched_frozen_bank()
    with _recompute_cache_lock:
        _recompute_cache.clear()
    try:
        yield
    finally:
        with _persistent_cache_lock:
            _frozen_bank_cache_pause_count = max(0, _frozen_bank_cache_pause_count - 1)


def clear_persistent_skip_replay_reserve() -> None:
    """Restore default persistent-bank replay carve-out state after training ends."""
    with _persistent_cache_lock:
        _persistent_skip_replay_reserve.clear()


class _AutoReplayLease:
    """Tracks live post-budget auto-stashed frozen-bank bytes per device so stashes stay strictly inside spare budget."""

    __slots__ = ("_dev", "_nbytes")

    def __init__(self, dev: int, nbytes: int):
        self._dev = dev
        self._nbytes = nbytes

    def release(self) -> None:
        nbytes = self._nbytes
        if nbytes <= 0:
            return
        self._nbytes = 0
        lock = _persistent_cache_lock
        if lock is None:
            return
        with lock:
            cur = _auto_replay_live_bytes.get(self._dev, 0) - nbytes
            if cur <= 0:
                _auto_replay_live_bytes.pop(self._dev, None)
            else:
                _auto_replay_live_bytes[self._dev] = cur

    def __del__(self) -> None:
        self.release()


# (format, K) of the CUDA banks already reported on the eager path.
_eager_cuda_banks_warned: set[tuple[QuantFormat, int]] = set()
# Bounded weight cache shared from checkpoint recompute into immediate backward (process-wide with lock so reentrant
# nested autograd tasks and CUDA worker threads share the slot; cleared on backward exit).
_recompute_cache_lock = threading.RLock()
_recompute_cache: dict[
    tuple[int, int, int, QuantFormat, tuple[int, ...]], tuple[weakref.ReferenceType, torch.Tensor]
] = {}
_recompute_callbacks_queued: set[int] = set()
_recompute_prefetch_cleanup_devices: dict[int, set[torch.device]] = {}
_recompute_fwd_depth: dict[int, int] = {}
_recompute_fwd_task_id: dict[int, int] = {}
# Pinned VRAM-budgeted cache of immutable dequantized banks across steps (suffix/late-layer admission, evicts lowest
# layer first only on low VRAM, version-checked on lookup and finalized when the source buffer is collected).
_persistent_cache_lock = threading.RLock()
_persistent_cache: dict[_PersistentKey, _PersistentEntry] = {}
_persistent_cache_bytes: dict[int, int] = {}
_persistent_device_peak_allocated: dict[int, int] = {}
_persistent_device_peak_reserved: dict[int, int] = {}
_persistent_peak_stats_reset: set[int] = set()
_persistent_peak_reset_inflight: set[int] = set()
_persistent_device_max_act_bytes: dict[int, int] = {}
_persistent_device_raw_budget: dict[int, int] = {}
_persistent_device_budget: dict[int, int] = {}
_persistent_device_usable_total: dict[int, int] = {}
_persistent_device_headroom: dict[int, int] = {}
_persistent_device_poll_count: dict[int, int] = {}
_headroom_poll_count: dict[int, int] = {}
_persistent_allowed_keys: dict[int, set[_PersistentKey]] = {}
# Maps key -> (data_id, completed_backward_steps, awaiting_backward).
_bank_step_state: dict[_PersistentKey, tuple[int, int, bool]] = {}
_bank_registered_bytes: dict[_PersistentKey, int] = {}
_bank_step_finalizers: dict[_PersistentKey, weakref.finalize] = {}
_bank_was_prefetched: dict[_PersistentKey, int] = {}
# Maps first-bank key -> (first_data_id, sibling_data_id, sibling_key) for paired 2-bank MLP prefetches.
_bank_sibling_key: dict[_PersistentKey, tuple[int, int, _PersistentKey]] = {}
# Side-stream prefetch slots per CUDA device to overlap gate_up + down dequant with preceding attention, layernorm,
# router, DeepEP dispatch, and token permute, plus an optional chained next-bank fallback.
_PersistentKey = tuple[int, int, int, int, QuantFormat, tuple[int, ...], torch.dtype]
_PrefetchEntry = tuple[int, int, int, int, torch.Tensor, torch.cuda.Event, torch.cuda.Stream]

_prefetch_lock = threading.Lock()
_prefetch_streams: dict[int, torch.cuda.Stream] = {}
_prefetch_event_rings: dict[int, list[torch.cuda.Event]] = {}
_prefetch_event_cursor: dict[int, int] = {}
_prefetch_slots: dict[int, dict[_PersistentKey, _PrefetchEntry]] = {}
_chained_prefetch_next: dict[int, tuple[_PersistentKey, int, FrozenExpertBank]] = {}


@dataclass
class _PersistentEntry:
    data_id: int
    data_ref: weakref.ReferenceType
    scales_ref: weakref.ReferenceType
    global_ref: weakref.ReferenceType | None
    data_ver: int
    scales_ver: int
    global_ver: int
    weight: torch.Tensor
    nbytes: int
    device_index: int
    finalizer: weakref.finalize


@dataclass(frozen=True)
class FrozenExpertBank:
    """``data``: ``[E, N, K/2]`` uint8 nibbles (NVFP4) or ``[E, N, K]`` e4m3 (MXFP8); ``scales``: one per block along
    ``K``; ``global_scale``: NVFP4's fp32 scale per expert, ``[E]``, or per expert and row group, ``[E, G]``, which
    splits each expert's ``N`` rows into ``G`` equal groups in order (a fused gate/up's two halves)."""

    quant_format: QuantFormat
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"frozen expert banks hold nvfp4 or mxfp8, got {self.quant_format!r}")
        expected_scales = (*self.data.shape[:-1], self.in_features // FORMAT_BLOCK_SIZE[self.quant_format])
        actual_global = None if self.global_scale is None else tuple(self.global_scale.shape)
        if self.quant_format == "mxfp8":
            global_ok, expected_global = actual_global is None, "none"
        else:
            global_ok = (
                actual_global is not None
                and actual_global[:1] == (self.num_experts,)
                and (
                    len(actual_global) == 1
                    or (len(actual_global) == 2 and actual_global[1] > 0 and self.out_features % actual_global[1] == 0)
                )
            )
            expected_global = f"[{self.num_experts}] or [{self.num_experts}, G] with G dividing {self.out_features}"
        if tuple(self.scales.shape) != expected_scales or not global_ok:
            raise ValueError(
                f"{self.quant_format} bank of data {list(self.data.shape)} needs scales {list(expected_scales)} and "
                f"global scale {expected_global}, got {list(self.scales.shape)} and {actual_global}"
            )

    @property
    def num_experts(self) -> int:
        return self.data.shape[0]

    @property
    def out_features(self) -> int:
        return self.data.shape[1]

    @property
    def in_features(self) -> int:
        return self.data.shape[2] * (2 if self.quant_format == "nvfp4" else 1)

    def dequantize_linear(
        self, start: int = 0, end: int | None = None, *, offs: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Experts ``[start, end)`` as bf16 ``[E, N, K]``; when ``offs`` is passed on the full bank, empty experts are
        skipped on GPU without a host sync."""
        end = self.num_experts if end is None else end
        # One fused kernel on CUDA, bit-identical to the eager path below.
        if supports_fused_dequant(self.data, self.in_features):
            with torch.profiler.record_function(f"frozen_bank.dequantize_fused[{self.quant_format}]"):
                full_bank = start == 0 and end == self.num_experts
                if full_bank:
                    if offs is not None:
                        return dequantize_bank_triton(
                            self.data, self.scales, self.global_scale, self.quant_format, offs=offs
                        )
                    return dequantize_bank_triton(self.data, self.scales, self.global_scale, self.quant_format)
                global_scale = None if self.global_scale is None else self.global_scale[start:end]
                return dequantize_bank_triton(
                    self.data[start:end], self.scales[start:end], global_scale, self.quant_format
                )
        if self.data.is_cuda:
            warn_once(
                logger,
                _eager_cuda_banks_warned,
                (self.quant_format, self.in_features),
                "A CUDA %s frozen expert bank of K=%d dequantizes on the eager path: the fused kernel takes K a "
                "multiple of %d.",
                self.quant_format,
                self.in_features,
                FUSED_DEQUANT_BLOCK,
            )
        packed = self.quant_format == "nvfp4"
        out = torch.empty(
            (end - start, self.out_features, self.in_features), dtype=torch.bfloat16, device=self.data.device
        )
        with torch.profiler.record_function(f"frozen_bank.dequantize[{self.quant_format}]"):
            for lo in range(start, end, _DEQUANT_EXPERT_CHUNK):
                hi = min(lo + _DEQUANT_EXPERT_CHUNK, end)
                chunk = BlockScaledTensor(
                    data=self.data[lo:hi],
                    scales=self.scales[lo:hi],
                    block_size=FORMAT_BLOCK_SIZE[self.quant_format],
                    axis=-1,
                    packed=packed,
                    pow2_scale=not packed,
                    global_scale=None if self.global_scale is None else self._row_global_scale(lo, hi),
                )
                out[lo - start : hi - start] = dequantize(chunk)
        return out

    def _row_global_scale(self, start: int, end: int) -> torch.Tensor:
        """Experts ``[start, end)``'s global scale per output row, ``[E, N, 1]``, as the eager dequant broadcasts it."""
        scale = self.global_scale[start:end].reshape(end - start, -1, 1)
        return scale.repeat_interleave(self.out_features // scale.shape[1], dim=1)


def warm_fused_dequant_kernels(banks: Iterable[FrozenExpertBank]) -> None:
    """Launch the fused dequant on one expert of each format, ``K``, tile-evenness, and global-scale mode among
    ``banks``, as a kernel's first launch compiles it. A bank on the eager path launches nothing."""
    warmed: set[tuple[QuantFormat, int, bool, int]] = set()
    for bank in banks:
        g_groups = 1 if (bank.global_scale is None or bank.global_scale.dim() < 2) else int(bank.global_scale.shape[1])
        variant = (
            bank.quant_format,
            bank.in_features,
            is_even_dequant_bank(bank.out_features, bank.in_features),
            g_groups,
        )
        if variant not in warmed and supports_fused_dequant(bank.data, bank.in_features):
            warmed.add(variant)
            bank.dequantize_linear(0, 1)


def build_frozen_banks(
    experts: nn.Module, slots: Sequence[FrozenExpertSlot], start: int, end: int, *, already_sharded: bool
) -> dict[str, FrozenExpertBank]:
    """Experts ``[start, end)`` of the container the load filled per ``slots``, one bank per projection keyed by its
    weight name; ``already_sharded`` when the container holds only this rank's experts. An NVFP4 bank's global scale
    is the stored one, divided by the slot's denominator where the release stores one."""
    rows = slice(None) if already_sharded else slice(start, end)
    banks = {}
    for slot in slots:
        data, scales = experts._buffers[slot.weight], experts._buffers[slot.scale]
        global_scale = None
        if data.dtype == torch.uint8:
            global_scale = experts._buffers[slot.global_scale][rows].float()
            if slot.global_denominator is not None:
                global_scale = global_scale / experts._buffers[slot.global_denominator].float()
            global_scale = global_scale.contiguous()
        quant_format = "nvfp4" if data.dtype == torch.uint8 else "mxfp8"
        banks[slot.weight] = FrozenExpertBank(
            quant_format, data[rows].contiguous(), scales[rows].contiguous(), global_scale
        )
    return banks


def _current_graph_task_id() -> int:
    """``-1`` outside autograd backward; matches ``torch`` FSDP2 and ``gradient_checkpointing``."""
    return torch._C._current_graph_task_id()


def _recompute_cache_key(bank: FrozenExpertBank) -> tuple[int, int, int, QuantFormat, tuple[int, ...]]:
    return (id(bank.data), bank.data.data_ptr(), bank.scales.data_ptr(), bank.quant_format, tuple(bank.data.shape))


def _clear_recompute_cache_for_task(task_id: int) -> None:
    with _recompute_cache_lock:
        _recompute_callbacks_queued.discard(task_id)
        cleanup_devices = _recompute_prefetch_cleanup_devices.pop(task_id, ())
        _recompute_cache.clear()
        _recompute_fwd_depth.clear()
        _recompute_fwd_task_id.clear()
    for dev in cleanup_devices:
        clear_prefetched_frozen_bank(dev)


def register_backward_prefetch_cleanup(device: torch.device) -> None:
    """Clear any Pass-2 backward-prefetched frozen banks when the current autograd backward task exits."""
    task_id = _current_graph_task_id()
    if task_id == -1:
        return
    need_callback = False
    with _recompute_cache_lock:
        _recompute_prefetch_cleanup_devices.setdefault(task_id, set()).add(device)
        if task_id not in _recompute_callbacks_queued:
            _recompute_callbacks_queued.add(task_id)
            need_callback = True
    if need_callback:
        torch.autograd.Variable._execution_engine.queue_callback(
            lambda tid=task_id: _clear_recompute_cache_for_task(tid)
        )


def _note_recompute_fwd_proj(device: torch.device) -> None:
    task_id = _current_graph_task_id()
    if task_id == -1:
        return
    dev = _device_key(device)
    need_callback = False
    with _recompute_cache_lock:
        if task_id not in _recompute_callbacks_queued:
            _recompute_callbacks_queued.add(task_id)
            need_callback = True
        if _recompute_fwd_task_id.get(dev) != task_id:
            _recompute_fwd_task_id[dev] = task_id
            _recompute_fwd_depth[dev] = 1
        else:
            _recompute_fwd_depth[dev] = _recompute_fwd_depth.get(dev, 0) + 1
    if need_callback:
        torch.autograd.Variable._execution_engine.queue_callback(
            lambda tid=task_id: _clear_recompute_cache_for_task(tid)
        )


def _store_recompute_weight(bank: FrozenExpertBank, weight: torch.Tensor) -> None:
    """Hold at most :data:`_MAX_RECOMPUTE_CACHE_ENTRIES` weights across checkpoint recompute into the layer's
    immediate backward (covering both reentrant nested graph tasks and non-reentrant checkpoints), clearing when
    backward exits."""
    task_id = _current_graph_task_id()
    if task_id == -1:
        return
    need_callback = False
    key = _recompute_cache_key(bank)
    with _recompute_cache_lock:
        if task_id not in _recompute_callbacks_queued:
            _recompute_callbacks_queued.add(task_id)
            need_callback = True
        _recompute_cache.pop(key, None)
        _recompute_cache[key] = (weakref.ref(bank.data), weight)
        while len(_recompute_cache) > _MAX_RECOMPUTE_CACHE_ENTRIES:
            _recompute_cache.pop(next(iter(_recompute_cache)))
    if need_callback:
        torch.autograd.Variable._execution_engine.queue_callback(
            lambda tid=task_id: _clear_recompute_cache_for_task(tid)
        )


def _pop_recompute_weight(bank: FrozenExpertBank) -> torch.Tensor | None:
    if _current_graph_task_id() == -1:
        return None
    key = _recompute_cache_key(bank)
    dev = _device_key(bank.data.device)
    with _recompute_cache_lock:
        _recompute_fwd_depth.pop(dev, None)
        _recompute_fwd_task_id.pop(dev, None)
        entry = _recompute_cache.pop(key, None)
    if entry is None:
        return None
    data_ref, weight = entry
    return weight if data_ref() is bank.data else None


def _has_cuda_headroom(device: torch.device, required: int) -> bool:
    allocated, reserved, _, _ = read_cuda_memory_watermarks(device, need_peak_alloc=False)
    cached_free = max(0, reserved - allocated)
    if cached_free >= required:
        return True
    dev = _device_key(device)
    usable = _persistent_device_usable_total.get(dev, 0)
    if usable > 0:
        poll = _headroom_poll_count.get(dev, 0) + 1
        _headroom_poll_count[dev] = poll
        if poll % _PERSISTENT_MEM_POLL_INTERVAL != 0:
            est_free = usable - allocated
            if est_free >= required + _HEADROOM_CACHED_USABLE_MARGIN_BYTES:
                return True
            if est_free + _HEADROOM_CACHED_USABLE_MARGIN_BYTES < required:
                return False
    cuda_free, _ = torch.cuda.mem_get_info(device)
    if dev in _persistent_device_usable_total:
        _persistent_device_usable_total[dev] = cuda_free + reserved
    return cached_free + cuda_free >= required


def _has_recompute_cache_headroom(weight: torch.Tensor, act_bytes: int = 0, *, sibling_cached: bool = False) -> bool:
    """Whether the device has enough additional free memory (``weight`` is already counted in ``memory_allocated``)
    to cover any remaining sibling projection and layer activations without OOM."""
    if weight.device.type != "cuda":
        return True
    dev = _device_key(weight.device)
    task_id = _current_graph_task_id()
    with _recompute_cache_lock:
        cached_count = len(_recompute_cache)
        fwd_depth = (
            _recompute_fwd_depth.get(dev, 0) if (task_id == -1 or _recompute_fwd_task_id.get(dev) == task_id) else 0
        )
    if fwd_depth > 0:
        is_final = (fwd_depth % _MAX_RECOMPUTE_CACHE_ENTRIES) == (_MAX_RECOMPUTE_CACHE_ENTRIES - 1)
    else:
        is_final = cached_count >= _MAX_RECOMPUTE_CACHE_ENTRIES - 1
    if is_final:
        # Final projection (down_proj) still allocates expert_out + grad_out + grad_expert (~5.1x act_bytes) before pop.
        required = max(_RECOMPUTE_CACHE_FINAL_HEADROOM_BYTES, 6 * act_bytes)
    else:
        if sibling_cached:
            sibling_bytes = 0
        else:
            is_square_glu = weight.ndim == 3 and weight.shape[1] == weight.shape[2]
            sibling_bytes = weight.nbytes // 2 if is_square_glu else weight.nbytes
        act_headroom = max(_RECOMPUTE_CACHE_HEADROOM_BYTES, 3 * act_bytes)
        required = sibling_bytes + act_headroom
    return _has_cuda_headroom(weight.device, required)


def _device_key(device: torch.device) -> int:
    if device.type != "cuda":
        return -1
    return device.index if device.index is not None else torch.cuda.current_device()


def _uses_persistent_bank_cache() -> bool:
    return env_flag("HALO_FROZEN_BANK_CACHE", default=True)


def _persistent_cache_key(bank: FrozenExpertBank, out_dtype: torch.dtype) -> _PersistentKey:
    return (
        _device_key(bank.data.device),
        bank.data.data_ptr(),
        bank.scales.data_ptr(),
        0 if bank.global_scale is None else bank.global_scale.data_ptr(),
        bank.quant_format,
        tuple(bank.data.shape),
        out_dtype,
    )


def _remove_persistent_entry_locked(key: _PersistentKey) -> _PersistentEntry | None:
    entry = _persistent_cache.pop(key, None)
    if entry is None:
        return None
    entry.finalizer.detach()
    dev = entry.device_index
    remaining = max(0, _persistent_cache_bytes.get(dev, 0) - entry.nbytes)
    if remaining:
        _persistent_cache_bytes[dev] = remaining
    else:
        _persistent_cache_bytes.pop(dev, None)
    return entry


def _finalize_persistent_entry(key: _PersistentKey, expected_data_id: int) -> None:
    with _persistent_cache_lock:
        entry = _persistent_cache.get(key)
        if entry is not None and entry.data_id == expected_data_id:
            _remove_persistent_entry_locked(key)


def _finalize_bank_step_state(key: _PersistentKey, expected_data_id: int) -> None:
    with _persistent_cache_lock:
        current = _bank_step_state.get(key)
        if current is not None and current[0] == expected_data_id:
            _bank_step_state.pop(key, None)
            _bank_registered_bytes.pop(key, None)
            _bank_step_finalizers.pop(key, None)
            if _bank_was_prefetched.get(key) == expected_data_id:
                _bank_was_prefetched.pop(key, None)
            sib_meta = _bank_sibling_key.get(key)
            if sib_meta is not None and sib_meta[0] == expected_data_id:
                _bank_sibling_key.pop(key, None)
            if (allowed := _persistent_allowed_keys.get(key[0])) is not None:
                allowed.discard(key)


def _bank_completed_steps(bank: FrozenExpertBank, out_dtype: torch.dtype) -> int:
    key = _persistent_cache_key(bank, out_dtype)
    data_id = id(bank.data)
    with _persistent_cache_lock:
        state = _bank_step_state.get(key)
        if state is not None and state[0] == data_id:
            return state[1]
    return 0


def _record_bank_backward_step(bank: FrozenExpertBank, out_dtype: torch.dtype) -> int:
    """Count one completed forward -> backward transition per bank (so looped passes and inference forwards never
    advance the warmup step counter) and return the bank's completed count prior to this transition."""
    key = _persistent_cache_key(bank, out_dtype)
    data_id = id(bank.data)
    with _persistent_cache_lock:
        state = _bank_step_state.get(key)
        if state is not None and state[0] == data_id and state[2]:
            _bank_step_state[key] = (data_id, state[1] + 1, False)
            return state[1]
        return state[1] if (state is not None and state[0] == data_id) else 0


def _device_min_registered_bank_bytes_locked(dev: int) -> int:
    sizes = [nbytes for k, nbytes in _bank_registered_bytes.items() if k[0] == dev]
    return min(sizes) if sizes else 0


def _persistent_bank_priority_tier(key: _PersistentKey) -> int:
    """Lower tier pins first: unprefetched banks sit on the critical path (e.g. ``down_proj``) while prefetched banks
    overlap with dispatch/permute, and MXFP8 dequantizes slower than NVFP4."""
    pref_id = _bank_was_prefetched.get(key)
    state = _bank_step_state.get(key)
    is_prefetched = pref_id is not None and (state is None or state[0] == pref_id)
    return (2 if is_prefetched else 0) + (0 if key[4] == "mxfp8" else 1)


def _select_suffix_allowed_keys_locked(dev: int, budget: int) -> set[_PersistentKey]:
    """Select registered banks that fit within ``budget`` by priority tier (unprefetched MXFP8 -> unprefetched NVFP4 ->
    prefetched MXFP8 -> prefetched NVFP4), preferring smaller banks (``down_proj`` before unprefetched ``gate_up_proj``)
    and late/suffix layers first within each tier."""
    if budget <= 0:
        return set()
    allowed: set[_PersistentKey] = set()
    remaining = budget
    candidates = [(key, nbytes) for key, nbytes in reversed(list(_bank_registered_bytes.items())) if key[0] == dev]
    candidates.sort(key=lambda item: (_persistent_bank_priority_tier(item[0]), item[1]))
    for key, nbytes in candidates:
        if nbytes <= remaining:
            allowed.add(key)
            remaining -= nbytes
    return allowed


def _resolve_persistent_budget(device: torch.device) -> tuple[int, int]:
    """``(budget_bytes, headroom_bytes)`` for ``device`` on CUDA (``(0, 0)`` off CUDA), computed once after warmup
    from usable GPU memory minus the observed steady-state peak memory and safety headroom."""
    if device.type != "cuda":
        return 0, 0
    dev = _device_key(device)
    if dev in _persistent_device_budget:
        return _persistent_device_budget[dev], _persistent_device_headroom[dev]
    cuda_free, _ = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    usable_total = cuda_free + reserved
    max_act = _persistent_device_max_act_bytes.get(dev, 0)
    if 0 < max_act < _PERSISTENT_CACHE_SMALL_ACT_THRESHOLD_BYTES:
        headroom = min(
            _PERSISTENT_CACHE_SMALL_ACT_MAX_HEADROOM_BYTES,
            max(
                _PERSISTENT_CACHE_SMALL_ACT_HEADROOM_BYTES,
                int(usable_total * _PERSISTENT_CACHE_SMALL_ACT_HEADROOM_FRACTION),
            ),
        )
    else:
        headroom = min(
            _PERSISTENT_CACHE_MAX_HEADROOM_BYTES,
            max(_PERSISTENT_CACHE_MIN_HEADROOM_BYTES, int(usable_total * _PERSISTENT_CACHE_HEADROOM_FRACTION)),
        )
    steady_peak = _persistent_device_peak_allocated.get(dev, 0)
    slack = 0
    if steady_peak > 0:
        max_slack = max(_PERSISTENT_CACHE_MAX_SLACK_BYTES, int(2.5 * max_act))
        slack = (
            max(_PERSISTENT_CACHE_MIN_SLACK_BYTES, min(max_slack, 3 * max_act))
            if max_act > 0
            else _PERSISTENT_CACHE_ALLOCATOR_SLACK_BYTES
        )
        cur_alloc = torch.cuda.memory_allocated(device)
        if dev in _persistent_peak_stats_reset:
            # Capture true steady-state peaks outside frozen_bank_grouped_mm (MoE LoRA epilogue, SwiGLU bwd, FLCE,
            # FSDP2) and account for allocator fragmentation when expandable_segments is off.
            true_peak_alloc = max(steady_peak, cur_alloc, torch.cuda.max_memory_allocated(device))
            true_peak_res = max(_persistent_device_peak_reserved.get(dev, 0), torch.cuda.max_memory_reserved(device))
            peak = max(true_peak_alloc + slack, true_peak_res)
        else:
            peak = max(steady_peak, cur_alloc) + slack
    else:
        peak = max(torch.cuda.max_memory_reserved(device), reserved)
    cached_bytes = _persistent_cache_bytes.get(dev, 0)
    raw_budget = max(0, usable_total - max(0, peak - cached_bytes) - headroom)
    n_layers = sum(1 for k in _bank_registered_bytes if k[0] == dev) // 2
    if (
        raw_budget > 0
        and dev not in _persistent_skip_replay_reserve
        and max_act >= _PERSISTENT_REPLAY_MIN_ACT_BYTES
        and n_layers > 0
        and _frozen_bank_replay_mode() == "auto"
    ):
        target_replay = int(_PERSISTENT_REPLAY_RESERVE_ACT_MULT * n_layers * max_act)
        cushion_extra = max(0, _OUTPUT_REPLAY_POST_PERSIST_CUSHION_BYTES - slack)
        replay_reserve = min(raw_budget, target_replay + cushion_extra)
    else:
        replay_reserve = 0
    budget = max(0, raw_budget - replay_reserve)
    min_bank_bytes = _device_min_registered_bank_bytes_locked(dev)
    if min_bank_bytes > 0 and budget < min_bank_bytes:
        budget = 0
    _persistent_device_usable_total[dev] = usable_total
    _persistent_device_headroom[dev] = headroom
    _persistent_device_raw_budget[dev] = raw_budget
    _persistent_device_budget[dev] = budget
    _persistent_allowed_keys[dev] = _select_suffix_allowed_keys_locked(dev, budget)
    return budget, headroom


def _has_persistent_admission_headroom(device: torch.device, headroom: int) -> bool:
    if device.type != "cuda":
        return True
    cuda_free, _ = torch.cuda.mem_get_info(device)
    cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    return cuda_free + cached_free >= headroom


def _evict_persistent_locked(dev: int, live_free: int, target_free: int, cuda_free: int) -> bool:
    """Evict lowest-priority cached banks on ``dev`` until ``live_free >= target_free``; returns whether to call
    ``torch.cuda.empty_cache()`` after releasing the lock."""
    # Evict lowest-priority (prefetched NVFP4 -> prefetched MXFP8 -> unprefetched NVFP4 -> unprefetched MXFP8),
    # earliest-inserted layers first, keeping the critical-path peak-saving suffix pinned longest.
    evict_keys = [key for key, entry in list(_persistent_cache.items()) if entry.device_index == dev]
    evict_keys.sort(key=lambda key: (-_persistent_bank_priority_tier(key), -_persistent_cache[key].nbytes))
    evicted_any = False
    allowed = _persistent_allowed_keys.get(dev)
    for key in evict_keys:
        if live_free >= target_free:
            break
        removed = _remove_persistent_entry_locked(key)
        if removed is not None:
            live_free += removed.nbytes
            evicted_any = True
            if allowed is not None:
                allowed.discard(key)
    remaining_bytes = _persistent_cache_bytes.get(dev, 0)
    _persistent_device_budget[dev] = remaining_bytes
    if evicted_any:
        _persistent_evicted_devices.add(dev)
    return evicted_any and cuda_free < target_free


def evict_persistent_for_headroom(device: torch.device, required_bytes: int) -> bool:
    """Proactively evict lowest-priority persistently cached frozen banks if free VRAM on ``device`` is below
    ``required_bytes`` (used before large transient allocations such as FLCE logits)."""
    if device.type != "cuda" or required_bytes <= 0:
        return False
    dev = _device_key(device)
    if (
        _persistent_cache_bytes.get(dev, 0) == 0
        or is_cuda_stream_capturing()
        or torch.compiler.is_compiling()
        or (torch.cuda.is_initialized() and torch.cuda.get_sync_debug_mode() != 0)
    ):
        return False
    need_empty_cache = False
    evicted = False
    with _persistent_cache_lock:
        if _persistent_cache_bytes.get(dev, 0) == 0:
            return False
        allocated, reserved, _, _ = read_cuda_memory_watermarks(device, need_peak_alloc=False)
        cached_free = max(0, reserved - allocated)
        if cached_free >= required_bytes:
            return False
        usable = _persistent_device_usable_total.get(dev, 0)
        poll_count = _persistent_device_poll_count.get(dev, 0) + 1
        _persistent_device_poll_count[dev] = poll_count
        if (
            usable > 0
            and (usable - allocated) >= required_bytes + _HEADROOM_CACHED_USABLE_MARGIN_BYTES
            and poll_count % _PERSISTENT_MEM_POLL_INTERVAL != 0
        ):
            return False
        cuda_free, _ = torch.cuda.mem_get_info(device)
        _persistent_device_usable_total[dev] = cuda_free + reserved
        live_free = cached_free + cuda_free
        if live_free >= required_bytes:
            return False
        before = _persistent_cache_bytes.get(dev, 0)
        need_empty_cache = _evict_persistent_locked(dev, live_free, required_bytes, cuda_free)
        evicted = _persistent_cache_bytes.get(dev, 0) < before
    if need_empty_cache:
        torch.cuda.empty_cache()
    return evicted


def _observe_and_evict_persistent(
    device: torch.device,
    *,
    observe_peak: bool = True,
    extra_alloc_bytes: int = 0,
    act_bytes: int = 0,
    out_bytes: int = 0,
) -> None:
    """Track steady-state non-cache peak allocated VRAM during the final warmup step, refresh usable VRAM periodically
    to detect non-PyTorch CUDA allocations, and evict lowest-priority cached banks immediately if live free VRAM dips
    below the eviction threshold."""
    if (
        device.type != "cuda"
        or torch.compiler.is_compiling()
        or (torch.cuda.is_initialized() and (is_cuda_stream_capturing() or torch.cuda.get_sync_debug_mode() != 0))
    ):
        return
    dev = _device_key(device)
    if _persistent_cache_bytes.get(dev, 0) == 0 and dev in _persistent_device_budget:
        return
    # Flush idle model-load / Step-1 warmup reserved segments once outside the lock before capturing steady-state peak.
    if observe_peak and _persistent_cache_bytes.get(dev, 0) == 0 and dev not in _persistent_peak_stats_reset:
        do_reset = False
        with _persistent_cache_lock:
            if (
                _persistent_cache_bytes.get(dev, 0) == 0
                and dev not in _persistent_peak_stats_reset
                and dev not in _persistent_peak_reset_inflight
            ):
                _persistent_peak_reset_inflight.add(dev)
                do_reset = True
        if do_reset:
            succeeded = False
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                succeeded = True
            finally:
                with _persistent_cache_lock:
                    was_inflight = dev in _persistent_peak_reset_inflight
                    _persistent_peak_reset_inflight.discard(dev)
                    if succeeded and was_inflight:
                        _persistent_peak_stats_reset.add(dev)
    need_empty_cache = False
    with _persistent_cache_lock:
        if _persistent_cache_bytes.get(dev, 0) == 0:
            if observe_peak and dev in _persistent_peak_stats_reset:
                alloc_now, _, peak_alloc_now, peak_res = read_cuda_memory_watermarks(
                    device, need_reserved=False, need_peak_reserved=True
                )
                peak = max(alloc_now + extra_alloc_bytes, peak_alloc_now)
                if peak > _persistent_device_peak_allocated.get(dev, 0):
                    _persistent_device_peak_allocated[dev] = peak
                if peak_res > _persistent_device_peak_reserved.get(dev, 0):
                    _persistent_device_peak_reserved[dev] = peak_res
                if act_bytes > _persistent_device_max_act_bytes.get(dev, 0):
                    _persistent_device_max_act_bytes[dev] = act_bytes
            return
        usable = _persistent_device_usable_total.get(dev, 0)
        headroom = _persistent_device_headroom.get(dev, _PERSISTENT_CACHE_MIN_HEADROOM_BYTES)
        eff_headroom = max(headroom, 3 * act_bytes, 3 * out_bytes)
        monkeypatched = is_cuda_memory_stats_monkeypatched()
        allocated, reserved_snap, _, _ = read_cuda_memory_watermarks(
            device, monkeypatched=monkeypatched, need_reserved=not monkeypatched, need_peak_alloc=False
        )
        poll_count = _persistent_device_poll_count.get(dev, 0) + 1
        _persistent_device_poll_count[dev] = poll_count
        if (
            usable - allocated >= int(eff_headroom * _PERSISTENT_MEM_POLL_FAST_RATIO)
            and poll_count % _PERSISTENT_MEM_POLL_INTERVAL != 0
        ):
            return
        cuda_free, _ = torch.cuda.mem_get_info(device)
        reserved = torch.cuda.memory_reserved(device) if monkeypatched else reserved_snap
        _persistent_device_usable_total[dev] = cuda_free + reserved
        live_free = cuda_free + max(0, reserved - allocated)
        if live_free >= int(eff_headroom * _PERSISTENT_CACHE_EVICT_RATIO):
            return
        need_empty_cache = _evict_persistent_locked(dev, live_free, eff_headroom, cuda_free)
    if need_empty_cache:
        torch.cuda.empty_cache()


def _lookup_persistent_weight(
    bank: FrozenExpertBank, out_dtype: torch.dtype, *, key: _PersistentKey | None = None
) -> torch.Tensor | None:
    if not _persistent_cache or not _uses_persistent_bank_cache():
        return None
    if key is None:
        key = _persistent_cache_key(bank, out_dtype)
    with _persistent_cache_lock:
        entry = _persistent_cache.get(key)
        if entry is None:
            return None
        global_ok = (entry.global_ref is None and bank.global_scale is None) or (
            entry.global_ref is not None
            and entry.global_ref() is bank.global_scale
            and bank.global_scale._version == entry.global_ver
        )
        if (
            entry.data_ref() is bank.data
            and bank.data._version == entry.data_ver
            and entry.scales_ref() is bank.scales
            and bank.scales._version == entry.scales_ver
            and global_ok
        ):
            return entry.weight
        _remove_persistent_entry_locked(key)
        return None


def _may_persist_bank(bank: FrozenExpertBank, out_dtype: torch.dtype, *, key: _PersistentKey | None = None) -> bool:
    """Whether ``bank`` has completed warmup and could be admitted to the persistent cache on this forward pass."""
    if not _uses_persistent_bank_cache():
        return False
    if key is None:
        key = _persistent_cache_key(bank, out_dtype)
    dev = _device_key(bank.data.device)
    nbytes = bank.num_experts * bank.out_features * bank.in_features * out_dtype.itemsize
    with _persistent_cache_lock:
        prev = _bank_step_state.get(key)
        if prev is None or prev[0] != id(bank.data) or prev[1] < _PERSISTENT_CACHE_MIN_COMPLETED_STEPS:
            return False
        if key in _persistent_cache:
            return False
        budget, _ = _resolve_persistent_budget(bank.data.device)
        allowed = _persistent_allowed_keys.get(dev)
        if allowed is not None and key not in allowed:
            return False
        return _persistent_cache_bytes.get(dev, 0) + nbytes <= budget


def _maybe_store_persistent_weight(
    bank: FrozenExpertBank,
    weight: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    key: _PersistentKey | None = None,
    allow_pin: bool = True,
) -> None:
    """Pin ``weight`` in the persistent bank cache once warmup transitions have completed and budget allows."""
    if _frozen_bank_cache_pause_count > 0 or not _uses_persistent_bank_cache() or torch.compiler.is_compiling():
        return
    if bank.data.is_cuda and torch.cuda.is_initialized() and is_cuda_stream_capturing():
        return
    if key is None:
        key = _persistent_cache_key(bank, out_dtype)
    data_id = id(bank.data)
    dev = _device_key(bank.data.device)
    allowed = _persistent_allowed_keys.get(dev)
    if allowed is not None and key not in allowed:
        prev = _bank_step_state.get(key)
        if prev is not None and prev[0] == data_id and prev[1] >= _PERSISTENT_CACHE_MIN_COMPLETED_STEPS:
            return
    nbytes = weight.numel() * weight.element_size()
    with _persistent_cache_lock:
        prev = _bank_step_state.get(key)
        if prev is None or prev[0] != data_id:
            old_fin = _bank_step_finalizers.pop(key, None)
            if old_fin is not None:
                old_fin.detach()
            if _bank_was_prefetched.get(key) not in (None, data_id):
                _bank_was_prefetched.pop(key, None)
            sib_meta = _bank_sibling_key.get(key)
            if sib_meta is not None and sib_meta[0] != data_id:
                _bank_sibling_key.pop(key, None)
            completed = 0
            _bank_step_state[key] = (data_id, completed, True)
            _bank_registered_bytes[key] = nbytes
            _bank_step_finalizers[key] = weakref.finalize(bank.data, _finalize_bank_step_state, key, data_id)
            if dev in _persistent_device_budget:
                _persistent_device_raw_budget.pop(dev, None)
                _persistent_device_budget.pop(dev, None)
                _persistent_allowed_keys.pop(dev, None)
        else:
            completed = prev[1]
            _bank_registered_bytes[key] = nbytes
            if not prev[2]:
                _bank_step_state[key] = (data_id, completed, True)
        if not allow_pin or completed < _PERSISTENT_CACHE_MIN_COMPLETED_STEPS or key in _persistent_cache:
            return
        budget, headroom = _resolve_persistent_budget(bank.data.device)
        allowed = _persistent_allowed_keys.get(dev)
        if allowed is not None and key not in allowed:
            return
        used = _persistent_cache_bytes.get(dev, 0)
        if used + nbytes > budget or not _has_persistent_admission_headroom(bank.data.device, headroom):
            return
        global_ref = None if bank.global_scale is None else weakref.ref(bank.global_scale)
        global_ver = 0 if bank.global_scale is None else bank.global_scale._version
        finalizer = weakref.finalize(bank.data, _finalize_persistent_entry, key, data_id)
        _persistent_cache[key] = _PersistentEntry(
            data_id=data_id,
            data_ref=weakref.ref(bank.data),
            scales_ref=weakref.ref(bank.scales),
            global_ref=global_ref,
            data_ver=bank.data._version,
            scales_ver=bank.scales._version,
            global_ver=global_ver,
            weight=weight,
            nbytes=nbytes,
            device_index=dev,
            finalizer=finalizer,
        )
        _persistent_cache_bytes[dev] = used + nbytes


def clear_persistent_bank_cache() -> None:
    """Drop every pinned dequantized frozen bank and reset per-device VRAM budget state."""
    with _persistent_cache_lock:
        for entry in list(_persistent_cache.values()):
            entry.finalizer.detach()
        for fin in list(_bank_step_finalizers.values()):
            fin.detach()
        _persistent_cache.clear()
        _persistent_cache_bytes.clear()
        _persistent_device_peak_allocated.clear()
        _persistent_device_peak_reserved.clear()
        _auto_replay_high_water_bytes.clear()
        _auto_replay_last_max_alloc.clear()
        _persistent_evicted_devices.clear()
        _persistent_skip_replay_reserve.clear()
        _persistent_peak_stats_reset.clear()
        _persistent_peak_reset_inflight.clear()
        _persistent_device_max_act_bytes.clear()
        _persistent_device_raw_budget.clear()
        _persistent_device_budget.clear()
        _persistent_device_usable_total.clear()
        _persistent_device_headroom.clear()
        _persistent_device_poll_count.clear()
        _headroom_poll_count.clear()
        _persistent_allowed_keys.clear()
        _bank_step_state.clear()
        _bank_registered_bytes.clear()
        _bank_step_finalizers.clear()
        _bank_was_prefetched.clear()
        _bank_sibling_key.clear()
    clear_prefetched_frozen_bank()
    if _current_graph_task_id() == -1:
        with _recompute_cache_lock:
            _recompute_cache.clear()
            _recompute_fwd_depth.clear()
            _recompute_fwd_task_id.clear()


def reset_persistent_bank_budget_for_replan(*, skip_replay_reserve: bool = False) -> None:
    """Drop any currently pinned dequantized banks and re-arm budget calibration for the next completed step after
    adaptive gradient-checkpointing relaxation changes the steady-state activation footprint."""
    with _persistent_cache_lock:
        if not _bank_registered_bytes and not _persistent_cache:
            return
        registered_devs = {key[0] for key in _bank_registered_bytes}
        for entry in list(_persistent_cache.values()):
            registered_devs.add(entry.device_index)
            entry.finalizer.detach()
        _persistent_cache.clear()
        _persistent_cache_bytes.clear()
        _persistent_device_peak_allocated.clear()
        _persistent_device_peak_reserved.clear()
        _auto_replay_high_water_bytes.clear()
        _auto_replay_last_max_alloc.clear()
        _persistent_evicted_devices.clear()
        _persistent_peak_stats_reset.clear()
        _persistent_peak_reset_inflight.clear()
        _persistent_device_raw_budget.clear()
        _persistent_device_budget.clear()
        _persistent_device_usable_total.clear()
        _persistent_device_headroom.clear()
        _persistent_device_poll_count.clear()
        _headroom_poll_count.clear()
        _persistent_allowed_keys.clear()
        if skip_replay_reserve:
            _persistent_skip_replay_reserve.update(registered_devs)
        else:
            _persistent_skip_replay_reserve.difference_update(registered_devs)
        rearm_step = max(0, _PERSISTENT_CACHE_MIN_COMPLETED_STEPS - 1)
        for key, (data_id, count, seen_fwd) in list(_bank_step_state.items()):
            _bank_step_state[key] = (data_id, min(count, rearm_step), seen_fwd)


def _uses_frozen_bank_prefetch() -> bool:
    return env_flag("HALO_FROZEN_BANK_PREFETCH", default=True)


def _get_prefetch_stream(device: torch.device) -> torch.cuda.Stream:
    dev = _device_key(device)
    with _prefetch_lock:
        stream = _prefetch_streams.get(dev)
        if stream is None:
            stream = torch.cuda.Stream(device=device, priority=-1)
            _prefetch_streams[dev] = stream
        return stream


def _get_prefetch_event(device: torch.device) -> torch.cuda.Event:
    dev = _device_key(device)
    with _prefetch_lock:
        ring = _prefetch_event_rings.get(dev)
        if ring is None:
            ring = [torch.cuda.Event() for _ in range(_PREFETCH_EVENT_RING_SIZE)]
            _prefetch_event_rings[dev] = ring
        idx = _prefetch_event_cursor.get(dev, 0)
        _prefetch_event_cursor[dev] = (idx + 1) % _PREFETCH_EVENT_RING_SIZE
        return ring[idx]


def _has_prefetch_headroom(device: torch.device, bank_bytes: int, extra_bytes: int = 0) -> bool:
    required = bank_bytes + extra_bytes + _PREFETCH_HEADROOM_BYTES
    return _has_cuda_headroom(device, required)


def _pop_chained_prefetch_bank(
    bank: FrozenExpertBank, out_dtype: torch.dtype, *, key: _PersistentKey | None = None
) -> FrozenExpertBank | None:
    if not _chained_prefetch_next or not bank.data.is_cuda:
        return None
    dev = _device_key(bank.data.device)
    if key is None:
        key = _persistent_cache_key(bank, out_dtype)
    with _prefetch_lock:
        entry = _chained_prefetch_next.get(dev)
        if entry is None or entry[0] != key or entry[1] != id(bank.data):
            return None
        _chained_prefetch_next.pop(dev, None)
        return entry[2]


def _can_prefetch_bank(bank: FrozenExpertBank, out_dtype: torch.dtype) -> bool:
    return (
        out_dtype == torch.bfloat16
        and bank.data.is_cuda
        and supports_fused_dequant(bank.data, bank.in_features)
        and bank.data.is_contiguous()
        and bank.scales.is_contiguous()
        and (
            bank.global_scale is None
            or (bank.global_scale.is_contiguous() and bank.global_scale.dtype == torch.float32)
        )
    )


def _launch_prefetch_banks(
    device: torch.device,
    banks: Sequence[tuple[_PersistentKey, FrozenExpertBank]],
    out_dtype: torch.dtype,
    *,
    chained_next: tuple[_PersistentKey, int, FrozenExpertBank] | None = None,
) -> None:
    dev = _device_key(device)
    compute_stream = torch.cuda.current_stream(device)
    # Allocate every output buffer and dummy offs on compute_stream BEFORE recording events or launching kernels so an
    # OOM on a second buffer leaves zero partial side-stream work and never creates a side-stream allocator pool.
    ensure_dequant_dummy_offs(device)
    raws = [
        torch.empty((b.num_experts, b.out_features, b.in_features), dtype=out_dtype, device=device) for _, b in banks
    ]
    stream = _get_prefetch_stream(device)
    for _, bank in banks:
        # Record stream ownership on caller-owned quantized buffers; raw output buffers stay strongly referenced in
        # _prefetch_slots until pop/clear synchronizes alloc_stream, avoiding deferred-free CUDACachingAllocator blocks.
        bank.data.record_stream(stream)
        bank.scales.record_stream(stream)
        if bank.global_scale is not None:
            bank.global_scale.record_stream(stream)
    ready_event = _get_prefetch_event(device)
    done_events = [_get_prefetch_event(device) for _ in banks]
    ready_event.record(compute_stream)
    stream.wait_event(ready_event)
    launched = False
    replaced: list[_PrefetchEntry] = []
    try:
        with torch.cuda.stream(stream):
            for (_, bank), raw, done_event in zip(banks, raws, done_events, strict=True):
                launched = True
                dequantize_bank_triton(
                    bank.data, bank.scales, bank.global_scale, bank.quant_format, out=raw, evict_out=True
                )
                done_event.record(stream)
        with _persistent_cache_lock:
            for key, bank in banks:
                _bank_was_prefetched[key] = id(bank.data)
        with _prefetch_lock:
            slots = _prefetch_slots.setdefault(dev, {})
            if chained_next is not None:
                _chained_prefetch_next[dev] = chained_next
            else:
                existing_chain = _chained_prefetch_next.get(dev)
                if existing_chain is not None:
                    chained_key = _persistent_cache_key(existing_chain[2], out_dtype)
                    if any(key == chained_key for key, _ in banks) or chained_key in slots:
                        _chained_prefetch_next.pop(dev, None)
            for (key, bank), raw, done_event in zip(banks, raws, done_events, strict=True):
                prev = slots.get(key)
                if prev is not None:
                    replaced.append(prev)
                global_ver = 0 if bank.global_scale is None else bank.global_scale._version
                slots[key] = (
                    id(bank.data),
                    bank.data._version,
                    bank.scales._version,
                    global_ver,
                    raw,
                    done_event,
                    compute_stream,
                )
    except BaseException:
        if launched:
            compute_stream.wait_stream(stream)
        raise
    finally:
        for entry in replaced:
            entry[6].wait_event(entry[5])


def try_prefetch_frozen_bank(
    bank: FrozenExpertBank,
    out_dtype: torch.dtype,
    *,
    n_tokens: int = _PREFETCH_MIN_TOKENS,
    next_bank: FrozenExpertBank | None = None,
    extra_headroom_bytes: int = 0,
) -> int:
    """Launch full-bank bf16 dequantization on a side CUDA stream into a compute-stream-allocated buffer.
    Returns ``1`` if prefetch started, ``0`` if already persistently cached (no retry needed), or ``-1`` if skipped."""
    if (
        _frozen_bank_cache_pause_count > 0
        or not _uses_frozen_bank_prefetch()
        or n_tokens < _PREFETCH_MIN_TOKENS
        or not _can_prefetch_bank(bank, out_dtype)
        or is_cuda_stream_capturing()
    ):
        return -1
    device = bank.data.device
    dev = _device_key(device)
    key = _persistent_cache_key(bank, out_dtype)
    # Release any stale unconsumed prefetch slot before checking headroom or allocating the new buffer.
    clear_prefetched_frozen_bank(device)
    if next_bank is not None and _lookup_persistent_weight(next_bank, out_dtype) is not None:
        next_bank = None
    if _lookup_persistent_weight(bank, out_dtype) is not None:
        if next_bank is not None:
            with _prefetch_lock:
                _chained_prefetch_next[dev] = (key, id(bank.data), next_bank)
            return 1
        return 0
    bank_bytes = bank.num_experts * bank.out_features * bank.in_features * out_dtype.itemsize
    if not _has_prefetch_headroom(device, bank_bytes, extra_headroom_bytes):
        if next_bank is not None:
            with _prefetch_lock:
                _chained_prefetch_next[dev] = (key, id(bank.data), next_bank)
            return 1
        return -1
    chained = (key, id(bank.data), next_bank) if next_bank is not None else None
    _launch_prefetch_banks(device, ((key, bank),), out_dtype, chained_next=chained)
    return 1


def try_prefetch_frozen_banks(
    banks: Sequence[FrozenExpertBank],
    out_dtype: torch.dtype,
    *,
    n_tokens: int = _PREFETCH_MIN_TOKENS,
    extra_headroom_bytes: int = 0,
    dual_extra_headroom_bytes: int = 0,
    clear_existing: bool = True,
    fallback_smaller: bool = False,
    chain_from_bank: FrozenExpertBank | None = None,
) -> tuple[int, tuple[FrozenExpertBank, ...]]:
    """Launch up to two frozen expert banks back-to-back on the side prefetch stream with independent completion
    events. When two banks are passed as ``(first_proj, sibling_proj)``, also records ``sibling_proj`` so recompute
    headroom checks for ``first_proj`` can drop the sibling dequant reserve if ``sibling_proj`` is persistently cached.
    Returns ``(launched_count, retry_banks)`` where ``retry_banks`` holds uncached banks skipped for headroom."""
    if (
        _frozen_bank_cache_pause_count > 0
        or not banks
        or not _uses_frozen_bank_prefetch()
        or n_tokens < _PREFETCH_MIN_TOKENS
        or out_dtype != torch.bfloat16
        or is_cuda_stream_capturing()
    ):
        return 0, ()
    device = banks[0].data.device
    if device.type != "cuda":
        return 0, ()
    dev = _device_key(device)
    desired_keys: set[_PersistentKey] = set()
    for bank in banks:
        if bank.data.device == device and _can_prefetch_bank(bank, out_dtype):
            desired_keys.add(_persistent_cache_key(bank, out_dtype))
    if clear_existing:
        has_matching_slot = False
        if desired_keys and _prefetch_slots:
            with _prefetch_lock:
                cur_slots = _prefetch_slots.get(dev)
                has_matching_slot = bool(cur_slots and desired_keys.intersection(cur_slots))
        if has_matching_slot:
            _clear_prefetched_frozen_bank_except(device, desired_keys)
        else:
            clear_prefetched_frozen_bank(device)
    seen_keys: set[_PersistentKey] = set()
    if _prefetch_slots:
        with _prefetch_lock:
            seen_keys = set(_prefetch_slots.get(dev, ()))
    preserved_count = len(seen_keys.intersection(desired_keys))
    has_existing_slot = bool(seen_keys)
    if len(banks) == 2 and banks[0].data.device == device and banks[1].data.device == device:
        with _persistent_cache_lock:
            _bank_sibling_key[_persistent_cache_key(banks[0], out_dtype)] = (
                id(banks[0].data),
                id(banks[1].data),
                _persistent_cache_key(banks[1], out_dtype),
            )
    pending: list[tuple[_PersistentKey, FrozenExpertBank, int]] = []
    for bank in banks:
        if bank.data.device != device or not _can_prefetch_bank(bank, out_dtype):
            continue
        key = _persistent_cache_key(bank, out_dtype)
        if key in seen_keys or _lookup_persistent_weight(bank, out_dtype) is not None:
            continue
        seen_keys.add(key)
        nbytes = bank.num_experts * bank.out_features * bank.in_features * out_dtype.itemsize
        pending.append((key, bank, nbytes))
    if not pending:
        return preserved_count, ()
    if len(pending) >= 2:
        (k0, b0, sz0), (k1, b1, sz1) = pending[0], pending[1]
        if _has_prefetch_headroom(device, sz0 + sz1, extra_headroom_bytes + dual_extra_headroom_bytes):
            _launch_prefetch_banks(device, ((k0, b0), (k1, b1)), out_dtype)
            return preserved_count + 2, ()
        if _has_prefetch_headroom(device, sz0, extra_headroom_bytes):
            chained = (k0, id(b0.data), b1) if fallback_smaller else None
            _launch_prefetch_banks(device, ((k0, b0),), out_dtype, chained_next=chained)
            return preserved_count + 1, (() if fallback_smaller else (b1,))
        if fallback_smaller:
            with _prefetch_lock:
                _chained_prefetch_next[dev] = (k0, id(b0.data), b1)
            return preserved_count, ()
        return preserved_count, (b0, b1)
    k0, b0, sz0 = pending[0]
    single_extra = extra_headroom_bytes + (dual_extra_headroom_bytes if has_existing_slot else 0)
    if _has_prefetch_headroom(device, sz0, single_extra):
        _launch_prefetch_banks(device, ((k0, b0),), out_dtype)
        return preserved_count + 1, ()
    if chain_from_bank is not None:
        with _prefetch_lock:
            _chained_prefetch_next[dev] = (
                _persistent_cache_key(chain_from_bank, out_dtype),
                id(chain_from_bank.data),
                b0,
            )
        return preserved_count, ()
    return preserved_count, (b0,)


def prefetch_frozen_bank(
    bank: FrozenExpertBank,
    out_dtype: torch.dtype,
    *,
    n_tokens: int = _PREFETCH_MIN_TOKENS,
    next_bank: FrozenExpertBank | None = None,
    extra_headroom_bytes: int = 0,
) -> bool:
    """Launch full-bank bf16 dequantization on a side CUDA stream into a compute-stream-allocated buffer so it overlaps
    with preceding layernorm, router, DeepEP dispatch, and token permute. When ``next_bank`` is given, chains its
    prefetch ahead of ``bank``'s compute-bound ``F.grouped_mm``."""
    return (
        try_prefetch_frozen_bank(
            bank,
            out_dtype,
            n_tokens=n_tokens,
            next_bank=next_bank,
            extra_headroom_bytes=extra_headroom_bytes,
        )
        == 1
    )


def _pop_prefetched_weight(
    bank: FrozenExpertBank, out_dtype: torch.dtype, *, key: _PersistentKey | None = None
) -> torch.Tensor | None:
    if not _prefetch_slots or not bank.data.is_cuda:
        return None
    dev = _device_key(bank.data.device)
    if key is None:
        key = _persistent_cache_key(bank, out_dtype)
    global_ver = 0 if bank.global_scale is None else bank.global_scale._version
    stale_entry: _PrefetchEntry | None = None
    with _prefetch_lock:
        slots = _prefetch_slots.get(dev)
        if not slots:
            return None
        entry = slots.get(key)
        if entry is None:
            return None
        slots.pop(key, None)
        if not slots:
            _prefetch_slots.pop(dev, None)
        if (
            entry[0] != id(bank.data)
            or entry[1] != bank.data._version
            or entry[2] != bank.scales._version
            or entry[3] != global_ver
        ):
            stale_entry = entry
    if stale_entry is not None:
        stale_entry[6].wait_event(stale_entry[5])
        return None
    _, _, _, _, raw, done_event, alloc_stream = entry
    cur = torch.cuda.current_stream(bank.data.device)
    cur.wait_event(done_event)
    if cur != alloc_stream:
        alloc_stream.wait_event(done_event)
        raw.record_stream(cur)
    return raw.transpose(1, 2)


def _clear_prefetched_frozen_bank_except(device: torch.device, keep_keys: set[_PersistentKey]) -> None:
    """Drop unconsumed prefetched slots on ``device`` whose keys are not in ``keep_keys``."""
    dev = _device_key(device)
    evicted: list[_PrefetchEntry | None] = []
    with _prefetch_lock:
        slots = _prefetch_slots.get(dev)
        if slots:
            for key in list(slots):
                if key not in keep_keys:
                    evicted.append(slots.pop(key, None))
            if not slots:
                _prefetch_slots.pop(dev, None)
        chained = _chained_prefetch_next.get(dev)
        if chained is not None and chained[0] not in keep_keys:
            _chained_prefetch_next.pop(dev, None)
    for entry in evicted:
        if entry is not None:
            entry[6].wait_event(entry[5])


def clear_prefetched_frozen_bank(device: torch.device | None = None) -> None:
    """Drop any unconsumed prefetched bank and paired next-bank on ``device`` (or all devices when ``None``)."""
    if not _prefetch_slots and not _chained_prefetch_next:
        return
    evicted: list[_PrefetchEntry | None] = []
    with _prefetch_lock:
        if device is None:
            for slots in _prefetch_slots.values():
                evicted.extend(slots.values())
            _prefetch_slots.clear()
            _chained_prefetch_next.clear()
        else:
            dev = _device_key(device)
            slots = _prefetch_slots.pop(dev, None)
            if slots:
                evicted.extend(slots.values())
            _chained_prefetch_next.pop(dev, None)
    for entry in evicted:
        if entry is not None:
            entry[6].wait_event(entry[5])


def _can_chunk_frozen_bank_mm(mat_a: torch.Tensor, offs: torch.Tensor | None, bank: FrozenExpertBank) -> bool:
    return (
        offs is not None
        and mat_a.ndim == 2
        and bank.num_experts >= _CHUNKED_RESCUE_MIN_EXPERTS
        and bank.data.is_cuda
        and not is_cuda_stream_capturing()
        and not torch.compiler.is_compiling()
        and torch.cuda.get_sync_debug_mode() == 0
    )


def _release_caches_for_oom(device: torch.device) -> None:
    clear_prefetched_frozen_bank(device)
    with _recompute_cache_lock:
        _recompute_cache.clear()
    evict_persistent_for_headroom(device, 1 << 60)
    torch.cuda.empty_cache()


def _chunked_frozen_bank_grouped_mm(
    mat_a: torch.Tensor,
    offs: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    transpose_weight: bool,
    num_chunks: int = _CHUNKED_RESCUE_DEFAULT_CHUNKS,
) -> torch.Tensor:
    """Tight-VRAM OOM-rescue grouped matmul: dequantizes ``bank`` in ``num_chunks`` expert slices into one reusable
    buffer (cutting transient bank VRAM by 4x-8x) with a single small D2H boundary sync."""
    out_cols = bank.out_features if transpose_weight else bank.in_features
    if mat_a.shape[0] == 0:
        return torch.empty((0, out_cols), dtype=mat_a.dtype, device=mat_a.device)
    mat_a_c = mat_a.contiguous() if (0 in mat_a.stride() or mat_a.stride(-1) != 1) else mat_a
    num_experts = bank.num_experts
    step = max(1, (num_experts + num_chunks - 1) // num_chunks)
    ranges = [(e0, min(num_experts, e0 + step)) for e0 in range(0, num_experts, step)]
    end_idx = torch.tensor([e1 - 1 for _, e1 in ranges], device=offs.device, dtype=torch.long)
    bounds = offs.index_select(0, end_idx).tolist()
    out = torch.empty((mat_a_c.shape[0], out_cols), dtype=mat_a_c.dtype, device=mat_a_c.device)
    use_fused = supports_fused_dequant(bank.data, bank.in_features)
    raw_buf = (
        torch.empty((step, bank.out_features, bank.in_features), dtype=torch.bfloat16, device=bank.data.device)
        if use_fused
        else None
    )
    tok0 = 0
    for (e0, e1), tok1 in zip(ranges, bounds, strict=True):
        if tok1 <= tok0:
            tok0 = tok1
            continue
        chunk_offs = offs[e0:e1] - tok0
        if raw_buf is not None:
            raw_slice = raw_buf[: e1 - e0]
            gs_slice = None if bank.global_scale is None else bank.global_scale[e0:e1]
            dequantize_bank_triton(
                bank.data[e0:e1],
                bank.scales[e0:e1],
                gs_slice,
                bank.quant_format,
                offs=chunk_offs,
                out=raw_slice,
            )
        else:
            raw_slice = bank.dequantize_linear(e0, e1, offs=chunk_offs)
        w_chunk = raw_slice.to(mat_a_c.dtype)
        if transpose_weight:
            w_chunk = w_chunk.transpose(1, 2)
        out[tok0:tok1] = F.grouped_mm(mat_a_c[tok0:tok1], w_chunk, offs=chunk_offs)
        tok0 = tok1
    if tok0 < mat_a_c.shape[0]:
        out[tok0:].zero_()
    return out


def _choose_rescue_chunks(device: torch.device, bank_bytes: int, out_bytes: int) -> int:
    # Account for both the pre-allocated output and F.grouped_mm's per-chunk temporary output slice.
    need_4 = (
        (bank_bytes // _CHUNKED_RESCUE_DEFAULT_CHUNKS)
        + out_bytes
        + (out_bytes // _CHUNKED_RESCUE_DEFAULT_CHUNKS)
        + _CHUNKED_RESCUE_CHUNK_FLOOR_BYTES
    )
    return _CHUNKED_RESCUE_DEFAULT_CHUNKS if _has_cuda_headroom(device, need_4) else _CHUNKED_RESCUE_ULTRA_CHUNKS


def _run_chunked_rescue_grouped_mm(
    mat_a: torch.Tensor,
    offs: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    transpose_weight: bool,
    bank_bytes: int,
    out_bytes: int,
) -> torch.Tensor:
    num_chunks = _choose_rescue_chunks(bank.data.device, bank_bytes, out_bytes)
    try:
        return _chunked_frozen_bank_grouped_mm(
            mat_a, offs, bank, transpose_weight=transpose_weight, num_chunks=num_chunks
        )
    except torch.cuda.OutOfMemoryError:
        if num_chunks >= _CHUNKED_RESCUE_ULTRA_CHUNKS:
            raise
        _release_caches_for_oom(bank.data.device)
        return _chunked_frozen_bank_grouped_mm(
            mat_a,
            offs,
            bank,
            transpose_weight=transpose_weight,
            num_chunks=_CHUNKED_RESCUE_ULTRA_CHUNKS,
        )


def _run_frozen_bank_grouped_mm_fwd(
    mat_a: torch.Tensor, offs: torch.Tensor | None, bank: FrozenExpertBank, *, need_input_grad: bool
) -> torch.Tensor:
    in_backward = _current_graph_task_id() != -1
    out_dtype = mat_a.dtype
    key = _persistent_cache_key(bank, out_dtype) if isinstance(bank, FrozenExpertBank) else None
    # Look up persistent / prefetched weight BEFORE peak observation so an already-allocated side-stream prefetch
    # buffer is never double-counted in extra_alloc_bytes.
    weight = _lookup_persistent_weight(bank, out_dtype, key=key)
    from_persistent = weight is not None
    if weight is None:
        weight = _pop_prefetched_weight(bank, out_dtype, key=key)
    observe_peak = False
    extra_alloc = 0
    bank_bytes = bank.num_experts * bank.out_features * bank.in_features * mat_a.element_size()
    out_bytes = mat_a.shape[0] * bank.out_features * mat_a.element_size()
    if bank.data.is_cuda and _persistent_cache_bytes.get(_device_key(bank.data.device), 0) == 0:
        observe_peak = _bank_completed_steps(bank, out_dtype) == _PERSISTENT_CACHE_MIN_COMPLETED_STEPS - 1
        if observe_peak and weight is None:
            extra_alloc = bank_bytes
    _observe_and_evict_persistent(
        bank.data.device,
        observe_peak=observe_peak,
        extra_alloc_bytes=extra_alloc,
        act_bytes=mat_a.nbytes,
        out_bytes=out_bytes,
    )
    can_chunk = _can_chunk_frozen_bank_mm(mat_a, offs, bank)
    dequant_offs: torch.Tensor | None = None
    if weight is None:
        if can_chunk:
            need_full = bank_bytes + out_bytes + _CHUNKED_RESCUE_HEADROOM_FLOOR_BYTES
            if not _has_cuda_headroom(bank.data.device, need_full):
                evict_persistent_for_headroom(bank.data.device, need_full)
                if not _has_cuda_headroom(bank.data.device, need_full):
                    clear_prefetched_frozen_bank(bank.data.device)
                if not _has_cuda_headroom(bank.data.device, need_full):
                    if in_backward and need_input_grad and _frozen_bank_cache_pause_count == 0:
                        _note_recompute_fwd_proj(bank.data.device)
                    _pop_chained_prefetch_bank(bank, out_dtype, key=key)
                    return _run_chunked_rescue_grouped_mm(
                        mat_a,
                        offs,
                        bank,
                        transpose_weight=True,
                        bank_bytes=bank_bytes,
                        out_bytes=out_bytes,
                    )
        can_persist = not in_backward and _may_persist_bank(bank, out_dtype, key=key)
        dequant_offs = None if (can_persist or offs is None or not bank.data.is_cuda) else offs
        raw: torch.Tensor | None = None
        try:
            raw = bank.dequantize_linear(offs=dequant_offs) if dequant_offs is not None else bank.dequantize_linear()
            weight = raw.to(out_dtype).transpose(1, 2)
            raw = None
        except torch.cuda.OutOfMemoryError:
            raw = None
            if not can_chunk:
                raise
            _release_caches_for_oom(bank.data.device)
            if in_backward and need_input_grad and _frozen_bank_cache_pause_count == 0:
                _note_recompute_fwd_proj(bank.data.device)
            _pop_chained_prefetch_bank(bank, out_dtype, key=key)
            return _run_chunked_rescue_grouped_mm(
                mat_a,
                offs,
                bank,
                transpose_weight=True,
                bank_bytes=bank_bytes,
                out_bytes=out_bytes,
            )
    if not from_persistent and not in_backward:
        _maybe_store_persistent_weight(bank, weight, out_dtype, key=key, allow_pin=dequant_offs is None)
    # During checkpoint recompute inside backward, this layer's backward runs next: hold the weight in a bounded
    # slot (covering both reentrant and non-reentrant checkpoints) so backward skips a 3rd dequantization.
    if in_backward and need_input_grad and _frozen_bank_cache_pause_count == 0:
        if not from_persistent:
            sib_cached = False
            if key is not None:
                data_id = id(bank.data)
                sib_meta = None
                with _persistent_cache_lock:
                    meta = _bank_sibling_key.get(key)
                    if meta is not None and meta[0] == data_id:
                        sib_meta = meta
                        sib_entry = _persistent_cache.get(meta[2])
                        sib_cached = sib_entry is not None and sib_entry.data_id == meta[1]
                if not sib_cached and sib_meta is not None and _prefetch_slots and bank.data.is_cuda:
                    dev = _device_key(bank.data.device)
                    with _prefetch_lock:
                        slots = _prefetch_slots.get(dev)
                        pref_entry = None if not slots else slots.get(sib_meta[2])
                        sib_cached = pref_entry is not None and pref_entry[0] == sib_meta[1]
            if _has_recompute_cache_headroom(weight, mat_a.nbytes, sibling_cached=sib_cached):
                _store_recompute_weight(bank, weight)
        _note_recompute_fwd_proj(bank.data.device)
    # Launch a paired next-bank prefetch (e.g. down_proj) BEFORE F.grouped_mm so ready_event precedes the GEMM and
    # side-stream dequantization overlaps with gate_up_proj's compute-bound TensorCore execution. Reserve 4x
    # out_bytes for the GEMM output + LoRA epilogue + SwiGLU alongside the live weight tensor.
    next_bank = _pop_chained_prefetch_bank(bank, out_dtype, key=key)
    if next_bank is not None and mat_a.shape[0] >= next_bank.num_experts * _CHAINED_PREFETCH_MIN_TOKENS_PER_EXPERT:
        out_bytes = mat_a.shape[0] * weight.shape[2] * mat_a.element_size()
        prefetch_frozen_bank(next_bank, out_dtype, n_tokens=mat_a.shape[0], extra_headroom_bytes=4 * out_bytes)
    try:
        return F.grouped_mm(mat_a, weight, offs=offs)
    except torch.cuda.OutOfMemoryError:
        if not can_chunk:
            raise
        del weight
        _release_caches_for_oom(bank.data.device)
        return _run_chunked_rescue_grouped_mm(
            mat_a,
            offs,
            bank,
            transpose_weight=True,
            bank_bytes=bank_bytes,
            out_bytes=out_bytes,
        )


class _FrozenBankGroupedMM(Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, offs: torch.Tensor | None, bank: FrozenExpertBank) -> torch.Tensor:
        offs = None if offs is None else offs.to(torch.int32)
        ctx.bank = bank
        ctx.save_for_backward(offs)
        return _run_frozen_bank_grouped_mm_fwd(mat_a, offs, bank, need_input_grad=ctx.needs_input_grad[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (offs,) = ctx.saved_tensors
        recompute_weight = _pop_recompute_weight(ctx.bank)
        if not ctx.needs_input_grad[0]:
            return None, None, None
        completed_before = _record_bank_backward_step(ctx.bank, grad_output.dtype)
        observe_peak = completed_before == _PERSISTENT_CACHE_MIN_COMPLETED_STEPS - 1
        # Look up cached/prefetched weight BEFORE peak observation so an already-allocated prefetch buffer is never
        # double-counted in extra_alloc_bytes, and drop any duplicate prefetch slot when recompute_weight hits.
        if recompute_weight is not None:
            weight: torch.Tensor | None = recompute_weight.to(grad_output.dtype)
            _pop_prefetched_weight(ctx.bank, grad_output.dtype)
        else:
            weight = _lookup_persistent_weight(ctx.bank, grad_output.dtype)
            if weight is None:
                weight = _pop_prefetched_weight(ctx.bank, grad_output.dtype)
        bank_bytes = ctx.bank.num_experts * ctx.bank.out_features * ctx.bank.in_features * grad_output.element_size()
        bwd_out_bytes = grad_output.shape[0] * ctx.bank.in_features * grad_output.element_size()
        extra_alloc = bank_bytes if (observe_peak and weight is None) else 0
        _observe_and_evict_persistent(
            ctx.bank.data.device,
            observe_peak=observe_peak,
            extra_alloc_bytes=extra_alloc,
            act_bytes=grad_output.nbytes,
            out_bytes=bwd_out_bytes,
        )
        can_chunk = _can_chunk_frozen_bank_mm(grad_output, offs, ctx.bank)
        if weight is None:
            if can_chunk:
                need_full = bank_bytes + bwd_out_bytes + _CHUNKED_RESCUE_HEADROOM_FLOOR_BYTES
                if not _has_cuda_headroom(ctx.bank.data.device, need_full):
                    evict_persistent_for_headroom(ctx.bank.data.device, need_full)
                    if not _has_cuda_headroom(ctx.bank.data.device, need_full):
                        clear_prefetched_frozen_bank(ctx.bank.data.device)
                    if not _has_cuda_headroom(ctx.bank.data.device, need_full):
                        _pop_chained_prefetch_bank(ctx.bank, grad_output.dtype)
                        grad_a = _run_chunked_rescue_grouped_mm(
                            grad_output,
                            offs,
                            ctx.bank,
                            transpose_weight=False,
                            bank_bytes=bank_bytes,
                            out_bytes=bwd_out_bytes,
                        )
                        return grad_a, None, None
            dequant_offs = offs if (offs is not None and ctx.bank.data.is_cuda) else None
            raw_bwd: torch.Tensor | None = None
            try:
                raw_bwd = (
                    ctx.bank.dequantize_linear(offs=dequant_offs)
                    if dequant_offs is not None
                    else ctx.bank.dequantize_linear()
                )
                weight = raw_bwd.to(grad_output.dtype).transpose(1, 2)
                raw_bwd = None
            except torch.cuda.OutOfMemoryError:
                raw_bwd = None
                if not can_chunk:
                    raise
                _release_caches_for_oom(ctx.bank.data.device)
                _pop_chained_prefetch_bank(ctx.bank, grad_output.dtype)
                grad_a = _run_chunked_rescue_grouped_mm(
                    grad_output,
                    offs,
                    ctx.bank,
                    transpose_weight=False,
                    bank_bytes=bank_bytes,
                    out_bytes=bwd_out_bytes,
                )
                return grad_a, None, None
        next_bank = _pop_chained_prefetch_bank(ctx.bank, grad_output.dtype)
        if (
            next_bank is not None
            and grad_output.shape[0] >= next_bank.num_experts * _CHAINED_PREFETCH_MIN_TOKENS_PER_EXPERT
            and not _has_recompute_weight(next_bank)
        ):
            prefetch_frozen_bank(
                next_bank, grad_output.dtype, n_tokens=grad_output.shape[0], extra_headroom_bytes=4 * bwd_out_bytes
            )
        try:
            grad_a, _ = grouped_mm_grads(None, weight, grad_output, offs, needs_a=True, needs_b=False)
        except torch.cuda.OutOfMemoryError:
            if not can_chunk:
                raise
            del weight, recompute_weight
            _release_caches_for_oom(ctx.bank.data.device)
            grad_a = _run_chunked_rescue_grouped_mm(
                grad_output,
                offs,
                ctx.bank,
                transpose_weight=False,
                bank_bytes=bank_bytes,
                out_bytes=bwd_out_bytes,
            )
        return grad_a, None, None


class _ReplayFrozenBankGroupedMM(Function):
    """Pass-2 recompute replay reusing Pass-1 frozen-bank output; backward reads only ``(grad_output, offs, bank)``."""

    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        offs: torch.Tensor | None,
        bank: FrozenExpertBank,
        saved_out: torch.Tensor,
    ) -> torch.Tensor:
        offs_i32 = None if offs is None else offs.to(torch.int32)
        ctx.bank = bank
        ctx.save_for_backward(offs_i32)
        out = saved_out.detach()
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_a, _, _ = _FrozenBankGroupedMM.backward(ctx, grad_output)
        return grad_a, None, None, None


def _frozen_bank_replay_mode() -> str:
    """Resolve ``HALO_FROZEN_BANK_REPLAY``: ``'on'`` (forced), ``'off'`` (disabled), or ``'auto'`` (unset: post-budget
    CUDA replay using only leftover VRAM above the persistent bank cache headroom floor)."""
    raw = env_str("HALO_FROZEN_BANK_REPLAY")
    if raw is None or not raw.strip():
        return "auto"
    norm = raw.strip().lower()
    if norm == "auto":
        return "auto"
    parsed = parse_flag(norm)
    if parsed is True:
        return "on"
    if parsed is False:
        return "off"
    warn_once(
        logger,
        _auto_replay_warned,
        norm,
        "Ignoring invalid HALO_FROZEN_BANK_REPLAY=%r (expected 1/0/auto); using 'auto'.",
        raw,
    )
    return "auto"


def uses_frozen_bank_output_replay() -> bool:
    """Whether Pass-1 frozen-bank GEMM outputs may be stashed and replayed during Pass-2 checkpoint recompute.
    Unset activates post-budget CUDA auto-mode (zero persistent-bank shrinkage); ``0`` disables; ``1`` forces eager."""
    return _frozen_bank_replay_mode() != "off"


def is_persistent_bank_budget_pending(device: torch.device) -> bool:
    """True on CUDA while frozen banks are registered on ``device`` and persistent-cache calibration or initial
    allowed-bank pinning has not yet finished, so transient Pass-1 stashes wait instead of shrinking the bank cap."""
    if device.type != "cuda" or not _uses_persistent_bank_cache():
        return False
    dev = _device_key(device)
    with _persistent_cache_lock:
        if dev not in _persistent_device_budget:
            return any(key[0] == dev for key in _bank_registered_bytes)
        allowed = _persistent_allowed_keys.get(dev)
        return bool(allowed) and not all(key in _persistent_cache for key in allowed)


def resolve_post_budget_replay_spare_bytes(device: torch.device) -> int | None:
    """Post-Step-5 safe transient Pass-1 replay headroom in bytes when frozen banks are registered on ``device``,
    computed against settled usable VRAM, calibrated post-pinning peak, persistent headroom floor, and a 2 GiB cushion.

    Returns ``None`` when no frozen banks are registered (or persistent caching is disabled), ``0`` while calibration
    or initial allowed-bank pinning is pending, once eviction has occurred, or when ``raw_budget <= 0``, and a
    non-negative byte cap once settled."""
    if device.type != "cuda" or not _uses_persistent_bank_cache():
        return None
    dev = _device_key(device)
    with _persistent_cache_lock:
        if dev not in _persistent_device_budget:
            return 0 if any(key[0] == dev for key in _bank_registered_bytes) else None
        raw_budget = _persistent_device_raw_budget.get(dev, _persistent_device_budget[dev])
        allowed = _persistent_allowed_keys.get(dev)
        if (
            raw_budget <= 0
            or dev in _persistent_evicted_devices
            or (allowed and not all(key in _persistent_cache for key in allowed))
        ):
            return 0
        usable_total = _persistent_device_usable_total.get(dev, 0)
        headroom = _persistent_device_headroom.get(dev, _PERSISTENT_CACHE_MIN_HEADROOM_BYTES)
        cached_bytes = _persistent_cache_bytes.get(dev, 0)
        steady_peak = _persistent_device_peak_allocated.get(dev, 0) + cached_bytes
    if usable_total <= 0:
        return 0
    try:
        cur_alloc, _, cur_max_alloc, _ = read_cuda_memory_watermarks(dev, need_reserved=False)
    except RuntimeError:
        return 0
    # Detect per-step reset_peak_memory_stats() (e.g. EfficiencyCallback) so stale high_water never blinds peak checks.
    with _persistent_cache_lock:
        live = _auto_replay_live_bytes.get(dev, 0)
        cur_last_max = _auto_replay_last_max_alloc.get(dev, 0)
        if cur_max_alloc < cur_last_max:
            high_water = live
            _auto_replay_high_water_bytes[dev] = live
            _auto_replay_last_max_alloc[dev] = cur_max_alloc
        else:
            high_water = _auto_replay_high_water_bytes.get(dev, 0)
            if cur_max_alloc > cur_last_max:
                _auto_replay_last_max_alloc[dev] = cur_max_alloc
    # Subtract high-water/live replay bytes already accounted for in PyTorch peak/allocated counters so active
    # stashes never double-count or ratchet the budget down across steps, while still reacting to real spikes.
    peak = max(
        steady_peak,
        max(0, cur_max_alloc - high_water),
        max(0, cur_alloc - live),
    )
    return max(0, usable_total - peak - headroom - _OUTPUT_REPLAY_POST_PERSIST_CUSHION_BYTES)


def reserve_post_budget_replay_bytes(
    device: torch.device,
    extra_bytes: int,
    *,
    reserve_margin_bytes: int = 0,
    spare_bytes: int | None = None,
) -> _AutoReplayLease | None:
    """Reserve ``extra_bytes`` from the shared post-Step-5 persistent-bank spare VRAM pool on ``device``.

    All post-pinning Pass-1 replay consumers (frozen-bank outputs, Inkling-2 factorized attention, Muse Spark NVFP4
    attention) share this single pool so cumulative live stashes never exceed the settled cushion or evict banks."""
    if device.type != "cuda" or extra_bytes <= 0:
        return None
    spare = resolve_post_budget_replay_spare_bytes(device) if spare_bytes is None else spare_bytes
    if spare is None or spare < extra_bytes + reserve_margin_bytes:
        return None
    if not _has_output_replay_headroom(device, extra_bytes, post_persist=True):
        return None
    dev = _device_key(device)
    with _persistent_cache_lock:
        live = _auto_replay_live_bytes.get(dev, 0)
        new_live = live + extra_bytes
        if new_live + reserve_margin_bytes > spare:
            return None
        _auto_replay_live_bytes[dev] = new_live
        if new_live > _auto_replay_high_water_bytes.get(dev, 0):
            _auto_replay_high_water_bytes[dev] = new_live
    return _AutoReplayLease(dev, extra_bytes)


def _reserve_post_budget_auto_replay(
    device: torch.device,
    extra_bytes: int,
    *,
    key: _PersistentKey | None = None,
    reserve_margin_bytes: int | None = None,
) -> _AutoReplayLease | None:
    """Reserve ``extra_bytes`` from the shared post-Step-5 persistent-bank spare pool for frozen-bank outputs (pinned
    or uncached — replaying pinned banks still skips Pass-2 ``F.grouped_mm``), keeping ``reserve_margin_bytes``
    reserved for higher-ROI attention and projection replay."""
    del key
    margin = _OUTPUT_REPLAY_POST_PERSIST_CUSHION_BYTES if reserve_margin_bytes is None else reserve_margin_bytes
    return reserve_post_budget_replay_bytes(device, extra_bytes, reserve_margin_bytes=margin)


def has_replayed_frozen_bank(slot: dict | None, bank: FrozenExpertBank, out_dtype: torch.dtype) -> bool:
    """True when ``slot`` holds a Pass-1 stashed output for ``bank``."""
    return bool(slot and slot.get(_persistent_cache_key(bank, out_dtype)))


def has_all_replayed_frozen_banks(
    slot: dict | None, banks: Sequence[FrozenExpertBank], out_dtype: torch.dtype
) -> bool:
    """True when ``slot`` holds a Pass-1 stashed output for every bank in ``banks``."""
    if not slot or not banks:
        return False
    return all(has_replayed_frozen_bank(slot, bank, out_dtype) for bank in banks)


def peek_replayed_frozen_bank_match(
    slot: dict | None,
    bank: FrozenExpertBank,
    expected_rows: int,
    out_dtype: torch.dtype,
    device: torch.device,
) -> bool:
    """True when the next Pass-2 entry in ``slot`` for ``bank`` will take :class:`_ReplayFrozenBankGroupedMM`."""
    if not slot or torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
        return False
    entries = slot.get(_persistent_cache_key(bank, out_dtype))
    if not entries:
        return False
    bank_id, data_ver, scales_ver, global_ver, saved_shape, saved_dtype, saved_device, _, _ = entries[0]
    cur_global_ver = 0 if bank.global_scale is None else bank.global_scale._version
    return (
        bank_id == id(bank.data)
        and data_ver == bank.data._version
        and scales_ver == bank.scales._version
        and global_ver == cur_global_ver
        and saved_shape == (expected_rows, bank.out_features)
        and saved_dtype == out_dtype
        and saved_device == device
    )


@contextlib.contextmanager
def frozen_bank_output_replay(
    slot: dict,
    *,
    is_recompute: bool,
    reserve_margin_fn: Callable[[FrozenExpertBank, int], int] | None = None,
):
    """Activate Pass-1 stash or Pass-2 replay for :func:`frozen_bank_grouped_mm` inside a reentrant checkpoint."""
    prev = getattr(_output_replay_tls, "state", None)
    _output_replay_tls.state = (slot, is_recompute, reserve_margin_fn)
    try:
        yield
    finally:
        _output_replay_tls.state = prev


def _has_recompute_weight(bank: FrozenExpertBank) -> bool:
    key = _recompute_cache_key(bank)
    with _recompute_cache_lock:
        entry = _recompute_cache.get(key)
    return entry is not None and entry[0]() is bank.data


def _has_output_replay_headroom(device: torch.device, extra_bytes: int, *, post_persist: bool = False) -> bool:
    if extra_bytes <= 0:
        return False
    if device.type != "cuda":
        return not post_persist
    dev = _device_key(device)
    if post_persist:
        floor = _persistent_device_headroom.get(dev, _PERSISTENT_CACHE_MAX_HEADROOM_BYTES)
        return _has_cuda_headroom(device, extra_bytes + floor + _OUTPUT_REPLAY_POST_PERSIST_CUSHION_BYTES)
    if _persistent_cache_bytes.get(dev, 0) == 0:
        return _has_cuda_headroom(device, extra_bytes + _OUTPUT_REPLAY_MIN_FREE_BYTES)
    # Once the persistent bank cache has budgeted spare VRAM around steady-state Pass-1 replay peaks, check against
    # its headroom floor so Pass-1 replay does not evict persistent banks down to the 24 GiB warmup floor.
    floor = _persistent_device_headroom.get(dev, _PERSISTENT_CACHE_MAX_HEADROOM_BYTES)
    return _has_cuda_headroom(device, extra_bytes + floor)


def frozen_bank_grouped_mm(mat_a: torch.Tensor, bank: FrozenExpertBank, *, offs: torch.Tensor | None) -> torch.Tensor:
    """``[total_tokens, K]`` activations stacked by expert times the bank's ``[E, K, N]`` weights."""
    replay_state = getattr(_output_replay_tls, "state", None)
    if not torch.is_grad_enabled():
        offs_i32 = None if offs is None else offs.to(torch.int32)
        out = _run_frozen_bank_grouped_mm_fwd(mat_a, offs_i32, bank, need_input_grad=False)
        if (
            _frozen_bank_cache_pause_count == 0
            and replay_state is not None
            and not replay_state[1]
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and (not bank.data.is_cuda or not is_cuda_stream_capturing())
        ):
            mode = _frozen_bank_replay_mode()
            auto_lease: _AutoReplayLease | None = None
            can_stash = False
            if mode == "on":
                can_stash = _has_output_replay_headroom(bank.data.device, out.nbytes)
            elif mode == "auto":
                margin_fn = replay_state[2]
                margin = None if margin_fn is None else margin_fn(bank, out.nbytes)
                auto_lease = _reserve_post_budget_auto_replay(
                    bank.data.device,
                    out.nbytes,
                    key=_persistent_cache_key(bank, mat_a.dtype),
                    reserve_margin_bytes=margin,
                )
                can_stash = auto_lease is not None
            if can_stash:
                key = _persistent_cache_key(bank, mat_a.dtype)
                global_ver = 0 if bank.global_scale is None else bank.global_scale._version
                replay_state[0].setdefault(key, []).append(
                    (
                        id(bank.data),
                        bank.data._version,
                        bank.scales._version,
                        global_ver,
                        out.shape,
                        out.dtype,
                        out.device,
                        out.detach(),
                        auto_lease,
                    )
                )
        return out
    if (
        replay_state is not None
        and replay_state[1]
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
    ):
        key = _persistent_cache_key(bank, mat_a.dtype)
        entries = replay_state[0].get(key)
        if entries:
            (
                bank_id,
                data_ver,
                scales_ver,
                global_ver,
                saved_shape,
                saved_dtype,
                saved_device,
                saved_out,
                auto_lease,
            ) = entries.pop(0)
            if auto_lease is not None:
                auto_lease.release()
            cur_global_ver = 0 if bank.global_scale is None else bank.global_scale._version
            if (
                bank_id == id(bank.data)
                and data_ver == bank.data._version
                and scales_ver == bank.scales._version
                and global_ver == cur_global_ver
                and saved_shape == (mat_a.shape[0], bank.out_features)
                and saved_dtype == mat_a.dtype
                and saved_device == mat_a.device
            ):
                if mat_a.requires_grad:
                    return _ReplayFrozenBankGroupedMM.apply(mat_a, offs, bank, saved_out)
                return saved_out.detach()
    return _FrozenBankGroupedMM.apply(mat_a, offs, bank)
