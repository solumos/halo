"""Materializing a planned safetensors checkpoint onto a meta shell, key by key; the expert disk layout is the EP
planner's knowledge and arrives here as plans."""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import struct
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum
from functools import partial

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import PreTrainedModel

from halo.checkpoint.reading import advise_willneed
from halo.hardware import available_cpu_count, device_total_bytes
from halo.log import KEY_PREVIEW_COUNT
from halo.model_loading.checkpoint_coverage import verify_checkpoint_coverage
from halo.model_loading.dtype import reject_fp8_tensor
from halo.model_loading.lazy_safetensors.conversion import FanIn
from halo.models.introspection.param_roles import fp32_pinned_names

logger = logging.getLogger(__name__)
_MAX_LOAD_WORKERS = 8

# Quad-buffered pinned host staging for CUDA safetensors loads: one contiguous 128 MiB cudaHostAlloc sliced into
# 4 x 32 MiB views overlaps multi-threaded preadv / memcpy with PCIe DMA while cutting cudaHostAlloc syscalls 4x.
_PINNED_CHUNK_BYTES = 32 * 2**20
_PINNED_SLOTS = 4
_STAGE_THREADS = 8
_PARALLEL_STAGE_MIN_BYTES = 8 * 2**20
_PREAD_STRIPE_ALIGN_BYTES = 64 * 2**10
_SUBSLOT_ALIGN_BYTES = 64
_READAHEAD_SHARDS = 2
_READAHEAD_COALESCE_GAP_BYTES = 256 * 2**10
_EMPTY_CACHE_MIN_UNUSED_BYTES = 512 * 2**20
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 2**20
# Direct preadv dtype map deliberately excludes FP8 so FP8 weights flow through safe_open -> reject_fp8_tensor.
_SAFETENSORS_DIRECT_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


def _stage_worker_count() -> int:
    try:
        local_world = max(1, int(os.environ.get("LOCAL_WORLD_SIZE") or "1"))
    except ValueError:
        local_world = 1
    cpus = available_cpu_count() or _STAGE_THREADS
    return max(1, min(_STAGE_THREADS, cpus // local_world))


def _copy_byte_slice(dst: torch.Tensor, src: torch.Tensor, start: int, end: int) -> None:
    dst[start:end].copy_(src[start:end])


def _pread_exact(fd: int, mv: memoryview, file_base: int, start: int, end: int) -> None:
    pos = start
    while pos < end:
        read_n = os.preadv(fd, (mv[pos:end],), file_base + pos)
        if read_n <= 0:
            raise OSError(f"Short preadv at offset {file_base + pos} (got {read_n}, remaining {end - pos})")
        pos += read_n


def _pread_into_buffer(
    fd: int, dst_bytes: torch.Tensor, file_off: int, pool: ThreadPoolExecutor | None, workers: int
) -> None:
    size = dst_bytes.numel()
    mv = memoryview(dst_bytes.numpy())
    if size < _PARALLEL_STAGE_MIN_BYTES or workers <= 1 or pool is None:
        _pread_exact(fd, mv, file_off, 0, size)
        return
    raw_stripe = (size + workers - 1) // workers
    stripe = (raw_stripe + _PREAD_STRIPE_ALIGN_BYTES - 1) & ~(_PREAD_STRIPE_ALIGN_BYTES - 1)
    futures = [
        pool.submit(_pread_exact, fd, mv, file_off, start, min(start + stripe, size))
        for start in range(0, size, stripe)
    ]
    first_err: BaseException | None = None
    for fut in futures:
        try:
            fut.result()
        except BaseException as exc:
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err


class _PinnedH2DTransfer:
    """Multi-buffered pinned-memory streamer for CUDA safetensors loads: reads directly via parallel ``os.preadv``
    into quad-buffered pinned slots (zero mmap page-fault storm) and stream-casts dtype changes through one 32 MiB
    GPU scratch buffer without allocating transient full-tensor BF16 copies."""

    def __init__(self, device: str):
        self._device = torch.device(device)
        self._backing: torch.Tensor | None = torch.empty(
            _PINNED_SLOTS * _PINNED_CHUNK_BYTES, dtype=torch.uint8, pin_memory=True
        )
        self._slots = [
            self._backing[i * _PINNED_CHUNK_BYTES : (i + 1) * _PINNED_CHUNK_BYTES] for i in range(_PINNED_SLOTS)
        ]
        self._events = [torch.cuda.Event() for _ in range(_PINNED_SLOTS)]
        self._used = [False] * _PINNED_SLOTS
        self._cursor = 0
        self._slot_offset = 0
        self._cast_scratch: torch.Tensor | None = None
        self._workers = _stage_worker_count()
        self._pool = ThreadPoolExecutor(max_workers=self._workers)

    def _advance_slot(self, stream: torch.cuda.Stream) -> None:
        if self._slot_offset > 0:
            self._events[self._cursor].record(stream)
            self._used[self._cursor] = True
            self._cursor = (self._cursor + 1) % _PINNED_SLOTS
            self._slot_offset = 0
        if self._used[self._cursor]:
            self._events[self._cursor].synchronize()
            self._used[self._cursor] = False

    def _reserve_slot(self, size: int, stream: torch.cuda.Stream) -> tuple[int, torch.Tensor]:
        if self._slot_offset + size > _PINNED_CHUNK_BYTES or self._used[self._cursor]:
            self._advance_slot(stream)
        start = self._slot_offset
        return start, self._slots[self._cursor][start : start + size]

    def _commit_slot(self, start: int, size: int, stream: torch.cuda.Stream) -> None:
        self._slot_offset = (start + size + _SUBSLOT_ALIGN_BYTES - 1) & ~(_SUBSLOT_ALIGN_BYTES - 1)
        if self._slot_offset >= _PINNED_CHUNK_BYTES:
            self._events[self._cursor].record(stream)
            self._used[self._cursor] = True
            self._cursor = (self._cursor + 1) % _PINNED_SLOTS
            self._slot_offset = 0

    def _stage_into(self, staged: torch.Tensor, src_chunk: torch.Tensor) -> None:
        size = src_chunk.numel()
        if size < _PARALLEL_STAGE_MIN_BYTES or self._workers <= 1:
            staged.copy_(src_chunk)
            return
        stripe = (size + self._workers - 1) // self._workers
        futures = [
            self._pool.submit(_copy_byte_slice, staged, src_chunk, start, min(start + stripe, size))
            for start in range(0, size, stripe)
        ]
        for fut in futures:
            fut.result()

    def copy(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type != "cpu":
            return tensor
        if tensor.numel() == 0:
            return torch.empty(tensor.shape, dtype=tensor.dtype, device=self._device)
        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        src_bytes = src.reshape(-1).view(torch.uint8)
        total = src_bytes.numel()
        dst = torch.empty(src.shape, dtype=src.dtype, device=self._device)
        dst_bytes = dst.reshape(-1).view(torch.uint8)
        stream = torch.cuda.current_stream(self._device)
        for offset in range(0, total, _PINNED_CHUNK_BYTES):
            size = min(_PINNED_CHUNK_BYTES, total - offset)
            start, staged = self._reserve_slot(size, stream)
            self._stage_into(staged, src_bytes[offset : offset + size])
            dst_bytes[offset : offset + size].copy_(staged, non_blocking=True)
            self._commit_slot(start, size, stream)
        return dst

    def pread_to_cuda(
        self,
        fd: int,
        file_off: int,
        shape: tuple[int, ...],
        src_dtype: torch.dtype,
        dst_dtype: torch.dtype,
    ) -> torch.Tensor:
        numel = math.prod(shape)
        if numel == 0:
            return torch.empty(shape, dtype=dst_dtype, device=self._device)
        elem_bytes = src_dtype.itemsize
        stream = torch.cuda.current_stream(self._device)
        dst = torch.empty(shape, dtype=dst_dtype, device=self._device)
        if dst_dtype == src_dtype:
            total_bytes = numel * elem_bytes
            dst_bytes = dst.reshape(-1).view(torch.uint8)
            for offset in range(0, total_bytes, _PINNED_CHUNK_BYTES):
                size = min(_PINNED_CHUNK_BYTES, total_bytes - offset)
                start, staged = self._reserve_slot(size, stream)
                _pread_into_buffer(fd, staged, file_off + offset, self._pool, self._workers)
                dst_bytes[offset : offset + size].copy_(staged, non_blocking=True)
                self._commit_slot(start, size, stream)
            return dst
        if self._cast_scratch is None:
            self._cast_scratch = torch.empty(_PINNED_CHUNK_BYTES, dtype=torch.uint8, device=self._device)
        dst_flat = dst.reshape(-1)
        chunk_max_elems = _PINNED_CHUNK_BYTES // elem_bytes
        for elem_off in range(0, numel, chunk_max_elems):
            chunk_elems = min(chunk_max_elems, numel - elem_off)
            chunk_bytes = chunk_elems * elem_bytes
            start, staged = self._reserve_slot(chunk_bytes, stream)
            _pread_into_buffer(fd, staged, file_off + elem_off * elem_bytes, self._pool, self._workers)
            scratch_bytes = self._cast_scratch[:chunk_bytes]
            scratch_bytes.copy_(staged, non_blocking=True)
            dst_flat[elem_off : elem_off + chunk_elems].copy_(scratch_bytes.view(src_dtype))
            self._commit_slot(start, chunk_bytes, stream)
        return dst

    def close(self) -> None:
        try:
            if self._slot_offset > 0 and self._events:
                self._events[self._cursor].record(torch.cuda.current_stream(self._device))
                self._used[self._cursor] = True
                self._slot_offset = 0
            for slot_idx, used in enumerate(self._used):
                if used:
                    self._events[slot_idx].synchronize()
        finally:
            self._pool.shutdown(wait=True)
            self._cast_scratch = None
            self._slots.clear()
            self._backing = None
            self._events.clear()
            self._used.clear()


def _shard_header_meta(
    shard_path: str, *, fd: int | None = None
) -> tuple[int, dict[str, tuple[str, tuple[int, ...], int, int]]]:
    """Read only the JSON header of a safetensors shard, returning
    ``(data_start, {key: (dtype_str, shape, start_byte, end_byte)})``."""
    try:
        if fd is not None:
            raw_len = os.pread(fd, 8, 0)
            if len(raw_len) != 8:
                return 0, {}
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                return 0, {}
            header_bytes = os.pread(fd, header_len, 8)
            if len(header_bytes) != header_len:
                return 0, {}
            header = json.loads(header_bytes)
        else:
            with open(shard_path, "rb") as fh:
                raw_len = fh.read(8)
                if len(raw_len) != 8:
                    return 0, {}
                header_len = struct.unpack("<Q", raw_len)[0]
                if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                    return 0, {}
                header = json.loads(fh.read(header_len))
        if not isinstance(header, dict):
            return 0, {}
        data_start = 8 + header_len
        meta_map = {
            key: (
                str(meta.get("dtype", "")),
                tuple(int(d) for d in meta.get("shape", ())),
                int(meta["data_offsets"][0]),
                int(meta["data_offsets"][1]),
            )
            for key, meta in header.items()
            if isinstance(meta, dict) and "data_offsets" in meta and len(meta["data_offsets"]) == 2
        }
    except (OSError, ValueError, TypeError, KeyError, struct.error):
        return 0, {}
    return data_start, meta_map


def _shard_key_spans(shard_path: str) -> tuple[int, dict[str, tuple[int, int]]]:
    """Read only the JSON header of a safetensors shard, returning ``(data_start, {key: (start, end)})``."""
    data_start, meta_map = _shard_header_meta(shard_path)
    return data_start, {key: (entry[2], entry[3]) for key, entry in meta_map.items()}


def _shard_readahead_ranges(
    data_start: int,
    spans: dict[str, tuple[int, int]],
    plans: Iterable[WeightPlan],
) -> list[tuple[int, int]] | None:
    """File byte ``(offset, length)`` slices this rank will read from a shard, coalesced across small gaps.
    Returns ``None`` when header spans are unavailable so callers fall back to whole-shard readahead."""
    if not spans:
        return None
    intervals: list[tuple[int, int]] = []
    for plan in plans:
        for disk_key in plan.disk_keys:
            span = spans.get(disk_key)
            if span is None:
                continue
            start, end = span
            total_bytes = end - start
            if total_bytes <= 0:
                continue
            if (
                plan.action == WeightAction.EXPERT_SHARD
                and plan.shard_dim == 0
                and plan.shard_total > 0
                and total_bytes % plan.shard_total == 0
            ):
                per_expert = total_bytes // plan.shard_total
                raw_start = data_start + start + plan.shard_start * per_expert
                raw_end = data_start + start + plan.shard_end * per_expert
            else:
                raw_start = data_start + start
                raw_end = data_start + end
            if raw_end > raw_start:
                intervals.append((raw_start, raw_end))
    if not intervals:
        return None
    intervals.sort()
    merged: list[tuple[int, int]] = []
    cur_start, cur_end = intervals[0]
    for nxt_start, nxt_end in intervals[1:]:
        if nxt_start <= cur_end + _READAHEAD_COALESCE_GAP_BYTES:
            if nxt_end > cur_end:
                cur_end = nxt_end
        else:
            merged.append((cur_start, cur_end - cur_start))
            cur_start, cur_end = nxt_start, nxt_end
    merged.append((cur_start, cur_end - cur_start))
    return merged


def _rotated_shard_order(shard_files: list[str]) -> list[str]:
    """Rotate sorted shard order by ``LOCAL_RANK`` (maximally spaced when ``LOCAL_WORLD_SIZE`` is set) so ranks on one
    node read different safetensors files concurrently instead of contending on the same shard's page-cache pages."""
    ordered = sorted(shard_files)
    if len(ordered) <= 1:
        return ordered
    try:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    except ValueError:
        local_rank = 0
    try:
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
    except ValueError:
        local_world = 0
    if local_world > 1 and len(ordered) >= local_world:
        shift = ((local_rank % local_world) * len(ordered)) // local_world
    else:
        shift = local_rank % len(ordered)
    return ordered[shift:] + ordered[:shift]


class WeightAction(Enum):
    EXPERT_SHARD = "expert_shard"
    REPLICATE = "replicate"
    IGNORE = "ignore"


@dataclass
class WeightPlan:
    action: WeightAction
    shard_file: str
    disk_key: str
    model_key: str
    shard_dim: int = 0
    shard_start: int = 0
    shard_end: int = 0
    # Hub-conversion ops applied after the ranged read; a leading fan-in reads its siblings the same way.
    ops: tuple = ()
    # Full extent the model expects along ``shard_dim`` (the config's expert count); 0 is unknown.
    shard_total: int = 0

    @property
    def disk_keys(self) -> tuple[str, ...]:
        """Every checkpoint key this plan reads: its own, then a fan-in's siblings."""
        return (self.disk_key, *(sibling for op in self.ops if isinstance(op, FanIn) for sibling in op.siblings))


def materialize_weight_plan(plan: WeightPlan, read: Callable[[str, WeightPlan], torch.Tensor]) -> torch.Tensor:
    """Read a plan and replay its conversion ops through the caller's whole/ranged tensor reader."""
    tensor = read(plan.disk_key, plan)
    for op in plan.ops:
        if isinstance(op, FanIn):
            tensor = op.combine(tensor, [read(sibling, plan) for sibling in op.siblings])
        else:
            tensor = op(tensor)
    return tensor


def _resolve_owner(model: nn.Module, key: str) -> tuple[nn.Module, str]:
    owner, _, attr = key.rpartition(".")
    return model.get_submodule(owner), attr


def _target_tensor(model: nn.Module, key: str):
    """The live object currently at ``key`` on ``model``, or ``None`` when the path does not resolve."""
    try:
        owner, attr = _resolve_owner(model, key)
    except AttributeError:
        return None
    return getattr(owner, attr, None)


def verify_loaded_shape(
    model: nn.Module,
    model_key: str,
    source: str,
    tensor: torch.Tensor,
    shard_dim: int | None = None,
    shard_len: int | None = None,
) -> None:
    """Refuse a tensor whose shape disagrees with the live target's, since the lazy path installs the disk tensor and
    the checkpoint's shape would win. ``shard_dim``/``shard_len`` also catch a checkpoint with fewer experts than the
    config, where a ranged read past the end returns fewer rows instead of raising."""
    live = _target_tensor(model, model_key)
    if not isinstance(live, torch.Tensor):
        raise RuntimeError(
            f"Lazy load: planned model key {model_key!r} (from {source}) resolves to no tensor on "
            f"the model shell — the plan and the model tree disagree about this key."
        )
    expected = list(live.shape)
    if shard_dim is not None and shard_len is not None:
        expected[shard_dim] = shard_len
    if list(tensor.shape) == expected:
        return
    sliced = "" if shard_dim is None else f" (dim {shard_dim} = this rank's {shard_len}-expert slice)"
    raise RuntimeError(
        f"Lazy load: tensor from {source} has shape {tuple(tensor.shape)} but model tensor "
        f"{model_key!r} expects {tuple(expected)}{sliced}. The checkpoint does not match the "
        f"config.json the model was built from (e.g. a patch_vocab-grown checkpoint paired with "
        f"the base config, or a changed intermediate_size / expert count)."
    )


def assign_tensor_to_model(model: nn.Module, key: str, tensor: torch.Tensor, *, preserve_parameter: bool = False):
    """Install a real tensor, optionally retaining a pre-wrapper plain parameter's tied aliases."""
    owner, attr = _resolve_owner(model, key)
    old = getattr(owner, attr, None)
    if isinstance(old, nn.Parameter):
        if preserve_parameter:
            if type(old) is not nn.Parameter or type(old.data) is not torch.Tensor or old.is_meta:
                raise TypeError(f"Cannot replace storage of {key!r}: expected a real, plain pre-wrapper parameter.")
            old.data = tensor
        else:
            setattr(owner, attr, nn.Parameter(tensor, requires_grad=old.requires_grad))
    elif attr in dict(owner.named_buffers(recurse=False)):
        owner.register_buffer(attr, tensor)
    else:
        setattr(owner, attr, tensor)


class SafetensorsWeightLoader:
    """Materializes weight plans from a checkpoint whose index is ``weight_map``. Plan-named shards open before any
    read, so a missing one fails first; a shard reached only through a fan-in sibling opens on first use. Plans stream
    grouped by shard file in rank-staggered order, using quad-buffered pinned DMA on CUDA."""

    def __init__(self, model_path: str, weight_map: dict[str, str], device: str = "cpu"):
        self._model_path = model_path
        self._weight_map = weight_map
        self._device = device
        self._use_pinned_h2d = device.startswith("cuda") and torch.cuda.is_available()
        self._open_device = "cpu" if self._use_pinned_h2d else device
        self._h2d: _PinnedH2DTransfer | None = None
        self._handles: dict = {}
        self._handle_lock = threading.Lock()
        self._used_safe_open = False

    def load_into_model(
        self,
        model: nn.Module,
        plans: list[WeightPlan],
        dtype: torch.dtype | None = None,
        keep_fp32: frozenset[str] = frozenset(),
    ):
        """Assign every non-``IGNORE`` plan's tensor, shape-checked. Float parameters take ``dtype`` (FSDP2 rejects
        mixed dtypes in one shard group) except the ``keep_fp32`` masters; a float buffer keeps its stored dtype unless
        the family pins it."""
        pinned = fp32_pinned_names(model, include_buffers=True)
        live = [plan for plan in plans if plan.action != WeightAction.IGNORE]
        by_shard: dict[str, list[WeightPlan]] = defaultdict(list)
        for plan in live:
            by_shard[plan.shard_file].append(plan)
        shard_order = _rotated_shard_order(list(by_shard))
        fanin_shards = {
            self._weight_map.get(sibling)
            for plan in live
            for op in plan.ops
            if isinstance(op, FanIn)
            for sibling in op.siblings
        }
        is_param_by_key = {
            plan.model_key: isinstance(_target_tensor(model, plan.model_key), nn.Parameter) for plan in live
        }

        def _install(plan: WeightPlan, tensor: torch.Tensor, *, already_cast: bool = False) -> bool:
            sharded = plan.action == WeightAction.EXPERT_SHARD
            verify_loaded_shape(
                model,
                plan.model_key,
                f"checkpoint key(s) {plan.disk_keys}",
                tensor,
                shard_dim=plan.shard_dim if sharded else None,
                shard_len=plan.shard_end - plan.shard_start if sharded else None,
            )
            if not already_cast:
                if tensor.is_floating_point() and is_param_by_key[plan.model_key]:
                    reject_fp8_tensor(plan.model_key, tensor, dtype)
                    if dtype is not None:
                        target_dtype = torch.float32 if plan.model_key in keep_fp32 else dtype
                        if tensor.dtype != target_dtype:
                            tensor = tensor.to(target_dtype)
                elif tensor.is_floating_point() and plan.model_key in pinned and tensor.dtype != torch.float32:
                    tensor = tensor.to(torch.float32)
            assign_tensor_to_model(model, plan.model_key, tensor)
            return sharded

        read_is_default = type(self)._read is SafetensorsWeightLoader._read and "_read" not in self.__dict__
        use_direct_pread = self._use_pinned_h2d and hasattr(os, "preadv") and hasattr(os, "pread") and read_is_default
        shard_fds: dict[str, int] = {}
        try:
            # Open every plan-named shard before any read so a missing shard fails immediately.
            if use_direct_pread:
                for shard_file in sorted(by_shard):
                    shard_fds[shard_file] = os.open(os.path.join(self._model_path, shard_file), os.O_RDONLY)
            else:
                for shard_file in sorted(by_shard):
                    self._handle(shard_file)
            if self._use_pinned_h2d and live:
                self._h2d = _PinnedH2DTransfer(self._device)
            shard_headers: dict[str, tuple[int, dict[str, tuple[str, tuple[int, ...], int, int]]]] = {}
            advise_pool = ThreadPoolExecutor(max_workers=1) if (hasattr(os, "posix_fadvise") and shard_order) else None
            advise_futures: dict[str, Future[None]] = {}

            def _run_advise(path: str, ranges: list[tuple[int, int]], fd: int | None) -> None:
                if fd is not None:
                    advise_willneed(path, ranges=ranges, fd=fd)
                else:
                    advise_willneed(path, ranges=ranges)

            def _advise_shard(name: str) -> None:
                path = os.path.join(self._model_path, name)
                fd = shard_fds.get(name)
                header_entry = shard_headers.get(name)
                if header_entry is None:
                    header_entry = _shard_header_meta(path, fd=fd)
                    shard_headers[name] = header_entry
                data_start, meta_map = header_entry
                spans = {k: (v[2], v[3]) for k, v in meta_map.items()}
                ranges = _shard_readahead_ranges(data_start, spans, by_shard[name])
                if advise_pool is not None:
                    advise_futures[name] = advise_pool.submit(_run_advise, path, ranges, fd)
                else:
                    _run_advise(path, ranges, fd)

            try:
                for ahead in shard_order[:_READAHEAD_SHARDS]:
                    _advise_shard(ahead)
                expert_sharded = 0
                cpu_workers = min(_MAX_LOAD_WORKERS, _stage_worker_count(), len(live))
                if torch.device(self._device).type == "cpu" and cpu_workers > 1 and read_is_default:
                    ordered: list[WeightPlan] = []
                    shard_index_by_name = {name: idx for idx, name in enumerate(shard_order)}
                    advised_up_to = min(len(shard_order), _READAHEAD_SHARDS)
                    for shard_file in shard_order:
                        shard_plans = by_shard[shard_file]
                        header_entry = shard_headers.get(shard_file)
                        if header_entry is None and len(shard_plans) > 1:
                            header_entry = _shard_header_meta(os.path.join(self._model_path, shard_file))
                            shard_headers[shard_file] = header_entry
                        meta_map = header_entry[1] if header_entry is not None else {}
                        if len(shard_plans) > 1 and meta_map:
                            shard_plans = sorted(
                                shard_plans, key=lambda p: meta_map.get(p.disk_key, ("", (), 0, 0))[2]
                            )
                        ordered.extend(shard_plans)
                    expected_shapes: dict[str, list[int] | None] = {}
                    for plan in ordered:
                        live_t = _target_tensor(model, plan.model_key)
                        if isinstance(live_t, torch.Tensor):
                            exp = list(live_t.shape)
                            if plan.action == WeightAction.EXPERT_SHARD:
                                exp[plan.shard_dim] = plan.shard_end - plan.shard_start
                            expected_shapes[plan.model_key] = exp
                        else:
                            expected_shapes[plan.model_key] = None

                    def _prepare_cpu(plan: WeightPlan) -> torch.Tensor:
                        tensor = materialize_weight_plan(plan, self._read)
                        exp = expected_shapes[plan.model_key]
                        if exp is None or list(tensor.shape) != exp:
                            return tensor
                        if tensor.is_floating_point() and is_param_by_key[plan.model_key]:
                            reject_fp8_tensor(plan.model_key, tensor, dtype)
                            if dtype is not None:
                                target_dtype = torch.float32 if plan.model_key in keep_fp32 else dtype
                                if tensor.dtype != target_dtype:
                                    tensor = tensor.to(target_dtype)
                        elif tensor.is_floating_point() and plan.model_key in pinned and tensor.dtype != torch.float32:
                            tensor = tensor.to(torch.float32)
                        return tensor

                    pool = ThreadPoolExecutor(max_workers=cpu_workers)
                    pending: deque[tuple[WeightPlan, Future[torch.Tensor]]] = deque()
                    plan_iter = iter(ordered)
                    try:
                        for _ in range(min(cpu_workers, len(ordered))):
                            p = next(plan_iter)
                            pending.append((p, pool.submit(_prepare_cpu, p)))
                        while pending:
                            p, fut = pending.popleft()
                            target_ahead = shard_index_by_name[p.shard_file] + _READAHEAD_SHARDS + 1
                            while advised_up_to < min(len(shard_order), target_ahead):
                                _advise_shard(shard_order[advised_up_to])
                                advised_up_to += 1
                            expert_sharded += _install(p, fut.result())
                            nxt = next(plan_iter, None)
                            if nxt is not None:
                                pending.append((nxt, pool.submit(_prepare_cpu, nxt)))
                    except BaseException:
                        for _, rem_fut in pending:
                            rem_fut.cancel()
                        pool.shutdown(wait=True, cancel_futures=True)
                        raise
                    else:
                        pool.shutdown(wait=True)
                else:
                    for shard_idx, shard_file in enumerate(shard_order):
                        if shard_idx + _READAHEAD_SHARDS < len(shard_order):
                            _advise_shard(shard_order[shard_idx + _READAHEAD_SHARDS])
                        shard_plans = by_shard[shard_file]
                        header_entry = shard_headers.pop(shard_file, None)
                        fd = shard_fds.get(shard_file)
                        if header_entry is None and (len(shard_plans) > 1 or fd is not None):
                            header_entry = _shard_header_meta(os.path.join(self._model_path, shard_file), fd=fd)
                        data_start, meta_map = header_entry if header_entry is not None else (0, {})
                        if len(shard_plans) > 1 and meta_map:
                            shard_plans = sorted(
                                shard_plans, key=lambda p: meta_map.get(p.disk_key, ("", (), 0, 0))[2]
                            )
                        for plan in shard_plans:
                            is_param = is_param_by_key[plan.model_key]
                            tensor = (
                                self._try_direct_pread(
                                    fd,
                                    data_start,
                                    meta_map,
                                    plan,
                                    is_param=is_param,
                                    dtype=dtype,
                                    keep_fp32=keep_fp32,
                                    pinned=pinned,
                                )
                                if fd is not None
                                else None
                            )
                            already_cast = tensor is not None
                            if tensor is None:
                                # Ops act on non-shard dims (asserted at planning), so the ranged reads stay valid.
                                tensor = materialize_weight_plan(plan, self._read)
                            expert_sharded += _install(plan, tensor, already_cast=already_cast)
                        if shard_file not in fanin_shards:
                            self._handles.pop(shard_file, None)
                        adv_fut = advise_futures.pop(shard_file, None)
                        if adv_fut is not None:
                            with suppress(Exception):
                                adv_fut.result()
                        closed_fd = shard_fds.pop(shard_file, None)
                        if closed_fd is not None:
                            with suppress(OSError):
                                os.close(closed_fd)
                logger.info(
                    f"Loaded {len(live)} parameters ({expert_sharded} expert-sharded) to device={self._device}"
                )
            finally:
                if advise_pool is not None:
                    advise_pool.shutdown(wait=True)
        finally:
            try:
                if self._h2d is not None:
                    self._h2d.close()
            finally:
                self._h2d = None
                self._handles.clear()
                for raw_fd in shard_fds.values():
                    with suppress(OSError):
                        os.close(raw_fd)
                shard_fds.clear()

    def _try_direct_pread(
        self,
        fd: int,
        data_start: int,
        meta_map: dict[str, tuple[str, tuple[int, ...], int, int]],
        plan: WeightPlan,
        *,
        is_param: bool,
        dtype: torch.dtype | None,
        keep_fp32: frozenset[str],
        pinned: frozenset[str],
    ) -> torch.Tensor | None:
        """Direct parallel ``os.preadv`` + streaming GPU cast for contiguous ``REPLICATE`` / dim-0 ``EXPERT_SHARD``
        plans without conversion ops; returns ``None`` to fall back to ``safe_open`` for anything else."""
        if self._h2d is None or plan.ops:
            return None
        if plan.action == WeightAction.EXPERT_SHARD and plan.shard_dim != 0:
            return None
        entry = meta_map.get(plan.disk_key)
        if entry is None:
            return None
        dtype_str, shape, start_byte, end_byte = entry
        src_dtype = _SAFETENSORS_DIRECT_DTYPES.get(dtype_str)
        if src_dtype is None:
            return None
        if start_byte < 0 or end_byte < start_byte or any(d < 0 for d in shape):
            return None
        total_bytes = end_byte - start_byte
        if math.prod(shape) * src_dtype.itemsize != total_bytes:
            return None
        if plan.action == WeightAction.EXPERT_SHARD:
            if not shape:
                return None
            if plan.shard_total and shape[0] != plan.shard_total:
                raise RuntimeError(
                    f"Lazy load: checkpoint key {plan.disk_key!r} holds {shape[0]} "
                    f"experts on dim 0, but the config declares {plan.shard_total}. "
                    f"The expert-parallel split covers only the config's count, so the extra experts "
                    f"would be dropped in silence. Load this checkpoint with its own config.json."
                )
            if not (0 <= plan.shard_start <= plan.shard_end <= shape[0]):
                return None
            row_bytes = (total_bytes // shape[0]) if shape[0] else 0
            file_off = data_start + start_byte + plan.shard_start * row_bytes
            out_shape = (plan.shard_end - plan.shard_start, *shape[1:])
        else:
            file_off = data_start + start_byte
            out_shape = shape
        if src_dtype.is_floating_point and is_param:
            target_dtype = (
                (torch.float32 if plan.model_key in keep_fp32 else dtype) if dtype is not None else src_dtype
            )
        elif src_dtype.is_floating_point and plan.model_key in pinned:
            target_dtype = torch.float32
        else:
            target_dtype = src_dtype
        return self._h2d.pread_to_cuda(fd, file_off, out_shape, src_dtype, target_dtype)

    def _handle(self, shard_file: str):
        handle = self._handles.get(shard_file)
        if handle is not None:
            return handle
        with self._handle_lock:
            handle = self._handles.get(shard_file)
            if handle is None:
                self._used_safe_open = True
                handle = self._handles[shard_file] = safe_open(
                    os.path.join(self._model_path, shard_file), framework="pt", device=self._open_device
                )
            return handle

    def _read(self, disk_key: str, plan: WeightPlan) -> torch.Tensor:
        """``disk_key`` read the way ``plan`` reads its own key: whole, or this rank's expert slice."""
        shard_file = self._weight_map.get(disk_key)
        if shard_file is None:
            raise RuntimeError(
                f"Lazy load: planned checkpoint key {disk_key!r} (for model tensor {plan.model_key!r}) "
                f"is absent from the safetensors index at {self._model_path}."
            )
        s = self._handle(shard_file).get_slice(disk_key)
        if plan.action != WeightAction.EXPERT_SHARD:
            tensor = s[...]
        else:
            shape = s.get_shape()
            if plan.shard_total and shape[plan.shard_dim] != plan.shard_total:
                # A longer axis satisfies the ranged reads without error and no rank would own the extra
                # experts; a shorter one returns fewer rows and is caught by the post-read shape check.
                raise RuntimeError(
                    f"Lazy load: checkpoint key {disk_key!r} holds {shape[plan.shard_dim]} "
                    f"experts on dim {plan.shard_dim}, but the config declares {plan.shard_total}. "
                    f"The expert-parallel split covers only the config's count, so the extra experts "
                    f"would be dropped in silence. Load this checkpoint with its own config.json."
                )
            idx = [slice(None)] * len(shape)
            idx[plan.shard_dim] = slice(plan.shard_start, plan.shard_end)
            tensor = s[tuple(idx)]
        if self._h2d is not None:
            return self._h2d.copy(tensor)
        return tensor


def materialize_empty_like(model: nn.Module, key: str, device: str, dtype: torch.dtype | None) -> None:
    """Give ``key`` uninitialized storage shaped like its meta tensor. A float parameter takes the run's dtype; a
    buffer keeps its own, since integer indices would be corrupted and a float one may be fp32 by design."""
    owner, attr = _resolve_owner(model, key)
    old = getattr(owner, attr)
    follows_run_dtype = dtype is not None and old.is_floating_point() and isinstance(old, nn.Parameter)
    target_dtype = dtype if follows_run_dtype else old.dtype
    assign_tensor_to_model(model, key, torch.empty_like(old, device=device, dtype=target_dtype))


def stranded_on_meta(model: nn.Module, context: str) -> str | None:
    """Why a parameter or buffer of a loaded ``model`` is still on meta, or ``None``. Equal layer shapes hide one until
    the first forward, and allocating it would train uninitialized memory."""
    stranded = sorted(name for name, tensor in model.state_dict().items() if tensor is not None and tensor.is_meta)
    if not stranded:
        return None
    return (
        f"{context}: {len(stranded)} parameter(s)/buffer(s) were never materialized and remain on the meta device, "
        f"so they would train as garbage or fail at the first forward. First few: {stranded[:KEY_PREVIEW_COUNT]}."
    )


def _nearest_init_weights(model: nn.Module, owner: str) -> Callable[[nn.Module], None]:
    """The ``_init_weights`` of the closest ``PreTrainedModel`` at or above ``owner``, as ``from_pretrained`` dispatches
    them: a composite's own knows nothing of a parameter its tower declares and leaves it uninitialized."""
    init_weights, module = model._init_weights, model
    for name in owner.split(".") if owner else ():
        module = getattr(module, name)
        if isinstance(module, PreTrainedModel):
            init_weights = module._init_weights
    return init_weights


def init_checkpoint_absent_modules(
    model: nn.Module,
    planned: set[str],
    device: str,
    context: str,
    *,
    dtype: torch.dtype | None = None,
) -> list[str]:
    """Random-init live tensors the checkpoint lacks, identically on every rank; returns their keys. A partially absent
    module raises, as ``_init_weights`` writes all its parameters; an absence in the backbone raises through the
    coverage gate."""
    # keep_vars, so a tied tensor is one object under both names: the post-load tie_weights() restores the
    # shadow, and drawing it here would allocate a second vocab-sized tensor only to discard it.
    state = model.state_dict(keep_vars=True)
    planned_tensors = {id(state[key]) for key in planned if key in state}
    absent = sorted(key for key, value in state.items() if key not in planned and id(value) not in planned_tensors)
    if not absent:
        return []

    by_owner: dict[str, set[str]] = defaultdict(set)
    for key in absent:
        by_owner[key.rpartition(".")[0]].add(key)

    # Partial absence first: every partially absent module is also an unexpected one, so the coverage gate
    # would otherwise mask the more specific diagnosis.
    for owner, keys in sorted(by_owner.items()):
        owned = {f"{owner}.{name}" if owner else name for name in model.get_submodule(owner).state_dict()}
        if owned - set(absent):
            raise RuntimeError(
                f"{context}: module {owner!r} is only PARTIALLY absent from the checkpoint "
                f"({len(keys)} of {len(owned)} tensors missing), so initializing it would overwrite "
                f"the tensors that did load, and skipping it would leave the rest on the meta "
                f"device. Missing: {sorted(keys)[:KEY_PREVIEW_COUNT]}."
            )

    verify_checkpoint_coverage(model, absent, source=context)

    if not callable(getattr(model, "_init_weights", None)):
        raise RuntimeError(
            f"{context}: {len(absent)} live tensor(s) are absent from the checkpoint and "
            f"{type(model).__name__} exposes no _init_weights to initialize them the way "
            f"from_pretrained would. First few: {absent[:KEY_PREVIEW_COUNT]}."
        )

    for owner, keys in sorted(by_owner.items()):
        module = model.get_submodule(owner)
        for key in sorted(keys):
            materialize_empty_like(model, key, device, dtype)
        module.apply(_nearest_init_weights(model, owner))

    logger.info(
        f"{context}: initialized {len(absent)} tensor(s) absent from the checkpoint: {absent[:KEY_PREVIEW_COUNT]}"
    )
    return absent


def planned_device_bytes(
    model: nn.Module,
    plans: list[WeightPlan],
    dtype: torch.dtype | None,
    keep_fp32: frozenset[str],
    fused: Iterable[tuple[str, int]] = (),
) -> int:
    """Bytes the load leaves on the device at the dtypes :meth:`SafetensorsWeightLoader.load_into_model` assigns: each
    plan's tensor (this rank's slice of an expert-sharded one) and each ``fused`` ``(model key, experts)`` tensor the
    per-expert fuser stacks on its first axis; a float parameter at ``dtype`` or fp32 as a ``keep_fp32`` master, a
    pinned float buffer at fp32, anything else at its meta dtype. Not counted: heads initialized for keys the
    checkpoint lacks, storage a pipeline stage drops, transient read copies and memory already on the device."""
    pinned = fp32_pinned_names(model, include_buffers=True)
    extents = [
        (
            plan.model_key,
            plan.shard_dim,
            plan.shard_end - plan.shard_start if plan.action == WeightAction.EXPERT_SHARD else None,
        )
        for plan in plans
        if plan.action != WeightAction.IGNORE
    ]
    extents += [(key, 0, experts) for key, experts in fused]
    total = 0
    for key, dim, rows in extents:
        target = _target_tensor(model, key)
        if not isinstance(target, torch.Tensor):
            continue
        elements = target.numel() if rows is None else target.numel() // target.shape[dim] * rows
        if target.is_floating_point() and isinstance(target, nn.Parameter) and dtype is not None:
            itemsize = torch.float32.itemsize if key in keep_fp32 else dtype.itemsize
        elif target.is_floating_point() and key in pinned:
            itemsize = torch.float32.itemsize
        else:
            itemsize = target.element_size()
        total += elements * itemsize
    return total


def reject_oversized_load(
    model: nn.Module,
    plans: list[WeightPlan],
    *,
    fused: Iterable[tuple[str, int]] = (),
    dtype: torch.dtype | None,
    keep_fp32: frozenset[str],
    device: str,
) -> None:
    """Refuse a load whose :func:`planned_device_bytes` outgrow the total memory of ``device`` (checked on CUDA only):
    each tensor sits there until the FSDP2 wrap shards the non-expert ones, so the stream could only run out of memory
    after reading most of this rank's share."""
    device_bytes = device_total_bytes(device)
    if device_bytes is None:
        return
    planned = planned_device_bytes(model, plans, dtype, keep_fp32, fused)
    if planned > device_bytes:
        raise ValueError(
            f"This rank's share of the checkpoint takes {planned / 2**30:.1f} GiB on its device, whose total memory is "
            f"{device_bytes / 2**30:.1f} GiB: the lazy load keeps every planned tensor on the device until the FSDP2 "
            f"wrap shards the non-expert ones, so it would run out of memory after streaming most of them. Raise "
            f"expert_parallel_size so each rank holds fewer experts (pipeline_parallel_size under pipeline "
            f"parallelism, so each stage holds fewer layers), or train on GPUs with more memory."
        )


def stream_planned_weights(
    model: nn.Module,
    plans: list[WeightPlan],
    planned: set[str],
    *,
    model_path: str,
    weight_map: dict[str, str],
    device: str,
    dtype: torch.dtype | None,
    keep_fp32: frozenset[str],
    run: Callable[[Callable[[], object]], object],
    label: str,
) -> None:
    """A lazy load's tail: random-init what the checkpoint lacks, then stream ``plans``. Each step goes through
    ``run``, the caller's deferred-failure guard, since both raise rank-locally between its collectives."""
    # Before the stream, with the planned set final: a task head the checkpoint lacks (``score`` on a CausalLM
    # base) is nobody else's to initialize, and the trainer's meta sweep would hand it per-rank garbage.
    run(partial(init_checkpoint_absent_modules, model, planned, device, label, dtype=dtype))
    loader = SafetensorsWeightLoader(model_path, weight_map, device=device)
    run(partial(loader.load_into_model, model, plans, dtype=dtype, keep_fp32=keep_fp32))
    if loader._used_safe_open:
        gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        cuda_dev = torch.device(device) if device.startswith("cuda") else torch.device("cuda")
        unused = max(0, torch.cuda.memory_reserved(cuda_dev) - torch.cuda.memory_allocated(cuda_dev))
        if unused >= _EMPTY_CACHE_MIN_UNUSED_BYTES:
            torch.cuda.empty_cache()
