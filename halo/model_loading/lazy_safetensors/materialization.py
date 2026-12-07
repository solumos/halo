"""Materializing a planned safetensors checkpoint onto a meta shell, key by key; the expert disk layout is the EP
planner's knowledge and arrives here as plans."""

from __future__ import annotations

import ctypes
import errno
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

# Quad-buffered pinned host staging for CUDA safetensors loads: 4 x 64 MiB overlaps multi-threaded pread/memcpy
# with PCIe DMA while packing small tensors into shared slots (256 MiB pinned host RAM/rank).
_PINNED_CHUNK_BYTES = 64 * 2**20
_PINNED_SLOTS = 4
_PINNED_SLOT_ALIGN = 64
_STAGE_THREADS = 4
_PARALLEL_STAGE_MIN_BYTES = 8 * 2**20
_FADVISE_MERGE_GAP_BYTES = 2**20

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def _resolve_libc_pread():
    """Return Linux ``libc.pread`` bound with ``use_errno=True`` (releases GIL), or ``None`` off Linux."""
    if os.name != "posix":
        return None
    try:
        fn = ctypes.CDLL(None, use_errno=True).pread
    except (AttributeError, OSError):
        return None
    fn.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64)
    fn.restype = ctypes.c_ssize_t
    return fn


_LIBC_PREAD = _resolve_libc_pread()


def _pread_into_ptr(fd: int, dst_ptr: int, size: int, offset: int) -> None:
    """Read ``size`` bytes from ``fd`` at ``offset`` straight into ``dst_ptr`` with zero intermediate copy."""
    done = 0
    while done < size:
        n = _LIBC_PREAD(fd, dst_ptr + done, size - done, offset + done)
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if n == 0:
            raise EOFError(f"Unexpected EOF reading safetensors shard at offset {offset + done}")
        done += n


def _copy_byte_slice(dst: torch.Tensor, src: torch.Tensor, start: int, end: int) -> None:
    dst[start:end].copy_(src[start:end])


@dataclass(frozen=True)
class _ShardHeader:
    """Parsed safetensors JSON header: byte start of tensor payloads plus ``key -> (dtype, shape, start, end)``."""

    data_base: int
    entries: dict[str, tuple[str, tuple[int, ...], int, int]]


def _parse_shard_header(shard_path: str) -> _ShardHeader | None:
    """Parse a safetensors shard header once; returns ``None`` on a malformed header so callers fall back."""
    try:
        with open(shard_path, "rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            header = json.loads(fh.read(header_len))
    except (OSError, ValueError, struct.error):
        return None
    if not isinstance(header, dict):
        return None
    entries: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
    for key, meta in header.items():
        if not isinstance(meta, dict):
            continue
        offsets = meta.get("data_offsets")
        dtype_name = meta.get("dtype")
        shape = meta.get("shape")
        if (
            isinstance(dtype_name, str)
            and isinstance(shape, list)
            and isinstance(offsets, list)
            and len(offsets) == 2
        ):
            entries[key] = (dtype_name, tuple(int(d) for d in shape), int(offsets[0]), int(offsets[1]))
    return _ShardHeader(data_base=8 + header_len, entries=entries)


def _plan_byte_range(header: _ShardHeader, disk_key: str, plan: WeightPlan) -> tuple[int, int] | None:
    """Contiguous file ``(abs_start, nbytes)`` for ``plan`` when representable as one range, else ``None``."""
    entry = header.entries.get(disk_key)
    if entry is None:
        return None
    dtype_name, shape, rel_start, rel_end = entry
    if plan.action != WeightAction.EXPERT_SHARD:
        return header.data_base + rel_start, rel_end - rel_start
    if plan.shard_dim != 0 or not shape or plan.shard_start < 0 or plan.shard_end < plan.shard_start:
        return None
    torch_dtype = _SAFETENSORS_DTYPES.get(dtype_name)
    if torch_dtype is None:
        return None
    start = min(plan.shard_start, shape[0])
    end = min(plan.shard_end, shape[0])
    row_bytes = math.prod(shape[1:]) * torch_dtype.itemsize
    byte_start = rel_start + start * row_bytes
    byte_end = rel_start + end * row_bytes
    if byte_end > rel_end:
        return None
    return header.data_base + byte_start, byte_end - byte_start


def _advise_plan_ranges(fd: int, header: _ShardHeader, plans: list[WeightPlan]) -> None:
    """Issue targeted ``POSIX_FADV_WILLNEED`` only for the coalesced byte ranges this rank will read."""
    if not hasattr(os, "posix_fadvise"):
        return
    ranges: list[tuple[int, int]] = []
    for plan in plans:
        rng = _plan_byte_range(header, plan.disk_key, plan)
        if rng is not None and rng[1] > 0:
            ranges.append((rng[0], rng[0] + rng[1]))
    if not ranges:
        return
    ranges.sort()
    cur_start, cur_end = ranges[0]
    for start, end in ranges[1:]:
        if start <= cur_end + _FADVISE_MERGE_GAP_BYTES:
            if end > cur_end:
                cur_end = end
        else:
            with suppress(OSError):
                os.posix_fadvise(fd, cur_start, cur_end - cur_start, os.POSIX_FADV_WILLNEED)
            cur_start, cur_end = start, end
    with suppress(OSError):
        os.posix_fadvise(fd, cur_start, cur_end - cur_start, os.POSIX_FADV_WILLNEED)


class _PinnedH2DTransfer:
    """Multi-buffered pinned-memory streamer for transferring CPU slices or direct ``libc.pread`` ranges to CUDA.
    Small tensors pack sequentially into a shared 64 MiB pinned slot to avoid per-tensor event synchronization bubbles."""

    def __init__(self, device: str):
        self._device = torch.device(device)
        self._slots = [
            torch.empty(_PINNED_CHUNK_BYTES, dtype=torch.uint8, pin_memory=True) for _ in range(_PINNED_SLOTS)
        ]
        self._events = [torch.cuda.Event() for _ in range(_PINNED_SLOTS)]
        self._used = [False] * _PINNED_SLOTS
        self._cursor = 0
        self._slot_pos = 0
        self._pool = ThreadPoolExecutor(max_workers=_STAGE_THREADS)

    def _reserve_slot_slice(self, size: int, stream: torch.cuda.Stream) -> tuple[int, int]:
        if self._slot_pos > 0 and self._slot_pos + size > _PINNED_CHUNK_BYTES:
            self._events[self._cursor].record(stream)
            self._used[self._cursor] = True
            self._cursor = (self._cursor + 1) % _PINNED_SLOTS
            self._slot_pos = 0
        if self._slot_pos == 0 and self._used[self._cursor]:
            self._events[self._cursor].synchronize()
            self._used[self._cursor] = False
        slot_idx = self._cursor
        start = self._slot_pos
        return slot_idx, start

    def _commit_slot_slice(self, slot_idx: int, size: int, stream: torch.cuda.Stream) -> None:
        self._slot_pos += (size + _PINNED_SLOT_ALIGN - 1) & ~(_PINNED_SLOT_ALIGN - 1)
        if self._slot_pos >= _PINNED_CHUNK_BYTES:
            self._events[slot_idx].record(stream)
            self._used[slot_idx] = True
            self._cursor = (slot_idx + 1) % _PINNED_SLOTS
            self._slot_pos = 0

    def _stage_into(self, staged: torch.Tensor, src_chunk: torch.Tensor) -> None:
        size = src_chunk.numel()
        if size < _PARALLEL_STAGE_MIN_BYTES or _STAGE_THREADS <= 1:
            staged.copy_(src_chunk)
            return
        stripe = (size + _STAGE_THREADS - 1) // _STAGE_THREADS
        futures = [
            self._pool.submit(_copy_byte_slice, staged, src_chunk, start, min(start + stripe, size))
            for start in range(0, size, stripe)
        ]
        for fut in futures:
            fut.result()

    def _stage_pread(self, staged: torch.Tensor, fd: int, file_offset: int, size: int) -> None:
        dst_ptr = staged.data_ptr()
        if size < _PARALLEL_STAGE_MIN_BYTES or _STAGE_THREADS <= 1:
            _pread_into_ptr(fd, dst_ptr, size, file_offset)
            return
        stripe = (size + _STAGE_THREADS - 1) // _STAGE_THREADS
        futures = [
            self._pool.submit(_pread_into_ptr, fd, dst_ptr + start, min(stripe, size - start), file_offset + start)
            for start in range(0, size, stripe)
        ]
        for fut in futures:
            fut.result()

    def read_from_fd(
        self, fd: int, file_offset: int, nbytes: int, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        """Stream ``nbytes`` straight from ``fd`` at ``file_offset`` into a CUDA tensor via pinned DMA."""
        dst = torch.empty(shape, dtype=dtype, device=self._device)
        if nbytes == 0:
            return dst
        dst_bytes = dst.reshape(-1).view(torch.uint8)
        stream = torch.cuda.current_stream(self._device)
        for offset in range(0, nbytes, _PINNED_CHUNK_BYTES):
            size = min(_PINNED_CHUNK_BYTES, nbytes - offset)
            slot_idx, start = self._reserve_slot_slice(size, stream)
            staged = self._slots[slot_idx][start : start + size]
            self._stage_pread(staged, fd, file_offset + offset, size)
            dst_bytes[offset : offset + size].copy_(staged, non_blocking=True)
            self._commit_slot_slice(slot_idx, size, stream)
        return dst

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
            slot_idx, start = self._reserve_slot_slice(size, stream)
            staged = self._slots[slot_idx][start : start + size]
            self._stage_into(staged, src_bytes[offset : offset + size])
            dst_bytes[offset : offset + size].copy_(staged, non_blocking=True)
            self._commit_slot_slice(slot_idx, size, stream)
        return dst

    def close(self) -> None:
        try:
            if self._slot_pos > 0 and self._events:
                self._events[self._cursor].record(torch.cuda.current_stream(self._device))
                self._used[self._cursor] = True
                self._slot_pos = 0
            for slot_idx, used in enumerate(self._used):
                if used:
                    self._events[slot_idx].synchronize()
        finally:
            self._pool.shutdown(wait=True)
            self._slots.clear()
            self._events.clear()
            self._used.clear()


def _shard_key_offsets(shard_path: str) -> dict[str, int]:
    """Read only the JSON header of a safetensors shard to map tensor keys to their starting file byte offset."""
    header = _parse_shard_header(shard_path)
    if header is None:
        return {}
    return {key: rel_start for key, (_, _, rel_start, _) in header.entries.items()}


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
    grouped by shard file in rank-staggered order, using direct ``pread`` + pinned DMA on CUDA."""

    def __init__(self, model_path: str, weight_map: dict[str, str], device: str = "cpu"):
        self._model_path = model_path
        self._weight_map = weight_map
        self._device = device
        self._use_pinned_h2d = device.startswith("cuda") and torch.cuda.is_available()
        self._use_pread_cuda = self._use_pinned_h2d and _LIBC_PREAD is not None
        self._open_device = "cpu" if self._use_pinned_h2d else device
        self._h2d: _PinnedH2DTransfer | None = None
        self._handles: dict = {}
        self._fds: dict[str, int] = {}
        self._headers: dict[str, _ShardHeader | None] = {}
        self._handle_lock = threading.Lock()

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

        def _install(plan: WeightPlan, tensor: torch.Tensor) -> bool:
            sharded = plan.action == WeightAction.EXPERT_SHARD
            verify_loaded_shape(
                model,
                plan.model_key,
                f"checkpoint key(s) {plan.disk_keys}",
                tensor,
                shard_dim=plan.shard_dim if sharded else None,
                shard_len=plan.shard_end - plan.shard_start if sharded else None,
            )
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

        def _advise_shard(shard_file: str, shard_plans: list[WeightPlan]) -> None:
            if self._use_pread_cuda:
                header = self._shard_header(shard_file)
                if header is not None:
                    _advise_plan_ranges(self._open_fd(shard_file), header, shard_plans)
                    return
            advise_willneed(os.path.join(self._model_path, shard_file))

        def _sort_shard_plans(shard_file: str, shard_plans: list[WeightPlan]) -> list[WeightPlan]:
            if len(shard_plans) <= 1:
                return shard_plans
            header = self._shard_header(shard_file)
            if header is None:
                return shard_plans
            return sorted(
                shard_plans, key=lambda p: header.entries[p.disk_key][2] if p.disk_key in header.entries else 0
            )

        try:
            # Open every plan-named shard before any read so a missing or corrupt shard fails immediately.
            for shard_file in sorted(by_shard):
                if self._use_pread_cuda:
                    self._open_fd(shard_file)
                    if self._shard_header(shard_file) is None:
                        self._handle(shard_file)
                else:
                    self._handle(shard_file)
            if self._use_pinned_h2d and live:
                self._h2d = _PinnedH2DTransfer(self._device)
            expert_sharded = 0
            try:
                local_world = max(1, int(os.environ.get("LOCAL_WORLD_SIZE") or "1"))
            except ValueError:
                local_world = 1
            cpu_workers = min(_MAX_LOAD_WORKERS, max(1, available_cpu_count() // local_world), len(live))
            if torch.device(self._device).type == "cpu" and cpu_workers > 1:
                ordered: list[WeightPlan] = []
                for shard_file in shard_order:
                    ordered.extend(_sort_shard_plans(shard_file, by_shard[shard_file]))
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
                    shard_plans = _sort_shard_plans(shard_file, by_shard[shard_file])
                    if shard_idx == 0:
                        _advise_shard(shard_file, shard_plans)
                    if shard_idx + 1 < len(shard_order):
                        nxt_shard = shard_order[shard_idx + 1]
                        _advise_shard(nxt_shard, by_shard[nxt_shard])
                    for plan in shard_plans:
                        # Ops act on non-shard dims (asserted at planning), so the ranged reads stay valid.
                        expert_sharded += _install(plan, materialize_weight_plan(plan, self._read))
                    if shard_file not in fanin_shards:
                        self._close_shard(shard_file)
            logger.info(f"Loaded {len(live)} parameters ({expert_sharded} expert-sharded) to device={self._device}")
        finally:
            try:
                if self._h2d is not None:
                    self._h2d.close()
            finally:
                self._h2d = None
                self._handles.clear()
                self._headers.clear()
                for fd in self._fds.values():
                    with suppress(OSError):
                        os.close(fd)
                self._fds.clear()

    def _open_fd(self, shard_file: str) -> int:
        fd = self._fds.get(shard_file)
        if fd is not None:
            return fd
        with self._handle_lock:
            fd = self._fds.get(shard_file)
            if fd is None:
                fd = self._fds[shard_file] = os.open(os.path.join(self._model_path, shard_file), os.O_RDONLY)
            return fd

    def _shard_header(self, shard_file: str) -> _ShardHeader | None:
        if shard_file in self._headers:
            return self._headers[shard_file]
        with self._handle_lock:
            if shard_file not in self._headers:
                self._headers[shard_file] = _parse_shard_header(os.path.join(self._model_path, shard_file))
            return self._headers[shard_file]

    def _close_shard(self, shard_file: str) -> None:
        self._handles.pop(shard_file, None)
        self._headers.pop(shard_file, None)
        fd = self._fds.pop(shard_file, None)
        if fd is not None:
            with suppress(OSError):
                os.close(fd)

    def _handle(self, shard_file: str):
        handle = self._handles.get(shard_file)
        if handle is not None:
            return handle
        with self._handle_lock:
            handle = self._handles.get(shard_file)
            if handle is None:
                handle = self._handles[shard_file] = safe_open(
                    os.path.join(self._model_path, shard_file), framework="pt", device=self._open_device
                )
            return handle

    def _try_pread_cuda(self, shard_file: str, disk_key: str, plan: WeightPlan) -> torch.Tensor | None:
        if self._h2d is None or not self._use_pread_cuda:
            return None
        header = self._shard_header(shard_file)
        if header is None:
            return None
        entry = header.entries.get(disk_key)
        if entry is None:
            return None
        dtype_name, shape, _, _ = entry
        if (
            plan.action == WeightAction.EXPERT_SHARD
            and plan.shard_total
            and shape[plan.shard_dim] != plan.shard_total
        ):
            raise RuntimeError(
                f"Lazy load: checkpoint key {disk_key!r} holds {shape[plan.shard_dim]} "
                f"experts on dim {plan.shard_dim}, but the config declares {plan.shard_total}. "
                f"The expert-parallel split covers only the config's count, so the extra experts "
                f"would be dropped in silence. Load this checkpoint with its own config.json."
            )
        torch_dtype = _SAFETENSORS_DTYPES.get(dtype_name)
        if torch_dtype is None:
            return None
        rng = _plan_byte_range(header, disk_key, plan)
        if rng is None:
            return None
        abs_start, nbytes = rng
        if plan.action != WeightAction.EXPERT_SHARD:
            out_shape = shape
        else:
            start = min(plan.shard_start, shape[0])
            end = min(plan.shard_end, shape[0])
            out_shape = (end - start, *shape[1:])
        if math.prod(out_shape) * torch_dtype.itemsize != nbytes:
            return None
        return self._h2d.read_from_fd(self._open_fd(shard_file), abs_start, nbytes, out_shape, torch_dtype)

    def _read(self, disk_key: str, plan: WeightPlan) -> torch.Tensor:
        """``disk_key`` read the way ``plan`` reads its own key: whole, or this rank's expert slice."""
        shard_file = self._weight_map.get(disk_key)
        if shard_file is None:
            raise RuntimeError(
                f"Lazy load: planned checkpoint key {disk_key!r} (for model tensor {plan.model_key!r}) "
                f"is absent from the safetensors index at {self._model_path}."
            )
        direct = self._try_pread_cuda(shard_file, disk_key, plan)
        if direct is not None:
            return direct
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
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
