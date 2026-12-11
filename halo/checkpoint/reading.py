"""Raw, model-free checkpoint reads: layout cascade, streaming reader, shard walks, header sizing and family sniffing.
Rank coordination around these calls belongs to the caller."""

from __future__ import annotations

import ctypes
import errno
import glob
import json
import math
import mmap
import os
import re
import struct
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import httpx
import torch
from huggingface_hub import constants as hf_constants
from huggingface_hub import get_safetensors_metadata, try_to_load_from_cache
from huggingface_hub.errors import HfHubHTTPError, NotASafetensorsRepoError, OfflineModeIsEnabled
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file as _safetensors_load_file
from transformers.utils import CONFIG_NAME

from halo.checkpoint.format import (
    EP_SHARD_KEY_RE,
    LEGACY_WEIGHTS_FILE,
    SAFETENSORS_FAMILY_GLOB,
    SAFETENSORS_INDEX_FILE,
    SAFETENSORS_WEIGHTS_FILE,
    WHOLE_MODEL_WEIGHT_FILES,
    index_declares_ep_shards,
)

SAFETENSORS_FLOAT_DTYPES = frozenset({"F64", "F32", "F16", "BF16"})
FP8_HEADER_DTYPE = "F8_E4M3"
SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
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
# Sizes feed warn-only preflights, so an unknown spelling falls back to bf16-sized rather than aborting a conversion.
_SAFETENSORS_DTYPE_BYTES = {
    **dict.fromkeys(("F64", "I64", "U64"), 8),
    **dict.fromkeys(("F32", "I32", "U32"), 4),
    **dict.fromkeys(("F16", "BF16", "I16", "U16"), 2),
    **dict.fromkeys(("F8_E4M3", "F8_E5M2", "I8", "U8", "BOOL"), 1),
}
# Each node's directory holds only the shards of the stages that node ran.
PER_NODE_PLACEMENT_REMEDY = (
    "A per-node pipeline checkpoint resumes only onto the same topology and rank placement; for "
    "anything else merge every node's directory with scripts/after_training/merge_pp_stages.py first."
)
# The cache layout a hub repo's snapshot takes: models--<org>--<name>/snapshots/<commit>.
_HF_SNAPSHOT_PATH = re.compile(r"(?:^|/)models--(?P<repo>[^/]+)/snapshots/(?P<commit>[^/]+)(?:/|$)")
_COMMIT_SHA_RE = re.compile(r"[0-9a-fA-F]{40}")
# Quad-buffered pinned host staging for CUDA safetensors loads: one contiguous 256 MiB allocation (4 x 64 MiB views)
# cuts cudaHostAlloc/unpin TLB shootdowns 4x while overlapping multi-threaded os.preadv with PCIe DMA.
_PINNED_CHUNK_BYTES = 64 * 2**20
_PINNED_SLOTS = 4
_PINNED_SLOT_ALIGN = 64
_DEFAULT_STAGE_THREADS = 4
_PARALLEL_STAGE_MIN_BYTES = 8 * 2**20
_COALESCE_ITEM_MAX_BYTES = 32 * 2**20
_COALESCE_MAX_SPAN_BYTES = _PINNED_CHUNK_BYTES
_COALESCE_MAX_GAP_BYTES = 64 * 1024
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 2**20


def _copy_byte_slice(dst: torch.Tensor, src: torch.Tensor, start: int, end: int) -> None:
    dst[start:end].copy_(src[start:end])


def _preadv_exact(fd: int, mv: memoryview, file_base: int, start: int, end: int) -> None:
    pos = start
    while pos < end:
        read_n = os.preadv(fd, (mv[pos:end],), file_base + pos)
        if read_n <= 0:
            raise OSError(f"Short preadv at offset {file_base + pos} (got {read_n}, remaining {end - pos})")
        pos += read_n


def _copy_col_slice_rows(dst_2d: torch.Tensor, src_2d: torch.Tensor, r0: int, r1: int) -> None:
    dst_2d[r0:r1].copy_(src_2d[r0:r1])


def _submit_pread_into_buffer(
    fd: int,
    dst_bytes: torch.Tensor,
    file_off: int,
    pool: ThreadPoolExecutor | None,
    workers: int,
    *,
    parallel_min_bytes: int = _PARALLEL_STAGE_MIN_BYTES,
    dst_mv: memoryview | None = None,
    force_async: bool = False,
) -> list | None:
    """Submit striped ``os.preadv`` futures into ``pool`` when parallel (or a single future when ``force_async`` is
    True), else read inline and return ``None``."""
    size = dst_bytes.numel()
    if size == 0:
        return None
    if hasattr(os, "preadv"):
        mv = dst_mv if dst_mv is not None else memoryview(dst_bytes.numpy())
        if size < parallel_min_bytes or workers <= 1 or pool is None:
            if force_async and pool is not None:
                return [pool.submit(_preadv_exact, fd, mv, file_off, 0, size)]
            _preadv_exact(fd, mv, file_off, 0, size)
            return None
        raw_stripe = (size + workers - 1) // workers
        stripe = (raw_stripe + 65535) & ~65535
        return [
            pool.submit(_preadv_exact, fd, mv, file_off, start, min(start + stripe, size))
            for start in range(0, size, stripe)
        ]
    dst_ptr = dst_bytes.data_ptr()
    if size < parallel_min_bytes or workers <= 1 or pool is None:
        if force_async and pool is not None:
            return [pool.submit(pread_into_ptr, fd, dst_ptr, size, file_off)]
        pread_into_ptr(fd, dst_ptr, size, file_off)
        return None
    raw_stripe = (size + workers - 1) // workers
    stripe = (raw_stripe + 65535) & ~65535
    return [
        pool.submit(pread_into_ptr, fd, dst_ptr + start, min(stripe, size - start), file_off + start)
        for start in range(0, size, stripe)
    ]


def _wait_pread_futures(futures: list | None) -> None:
    if not futures:
        return
    first_err: BaseException | None = None
    for fut in futures:
        try:
            fut.result()
        except BaseException as exc:
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err


def pread_into_buffer(
    fd: int,
    dst_bytes: torch.Tensor,
    file_off: int,
    pool: ThreadPoolExecutor | None,
    workers: int,
    *,
    parallel_min_bytes: int = _PARALLEL_STAGE_MIN_BYTES,
    dst_mv: memoryview | None = None,
) -> None:
    """Read ``dst_bytes.numel()`` bytes from ``fd`` at ``file_off`` via single- or striped ``os.preadv``."""
    _wait_pread_futures(
        _submit_pread_into_buffer(
            fd,
            dst_bytes,
            file_off,
            pool,
            workers,
            parallel_min_bytes=parallel_min_bytes,
            dst_mv=dst_mv,
        )
    )


class PinnedH2DTransfer:
    """Multi-buffered pinned-memory streamer for CUDA safetensors loads: reads directly via parallel ``os.preadv``
    into quad-buffered 64 MiB pinned slots (256 MiB single backing, zero mmap page-fault storm) and stream-casts dtype
    changes through one 64 MiB GPU scratch buffer without allocating transient full-tensor source copies."""

    def __init__(self, device: str | torch.device, *, stage_threads: int = _DEFAULT_STAGE_THREADS):
        self._device = torch.device(device)
        self._stage_threads = max(1, int(stage_threads))
        self._pinned_backing: torch.Tensor | None = torch.empty(
            _PINNED_CHUNK_BYTES * _PINNED_SLOTS, dtype=torch.uint8, pin_memory=True
        )
        self._slots = [
            self._pinned_backing[i * _PINNED_CHUNK_BYTES : (i + 1) * _PINNED_CHUNK_BYTES] for i in range(_PINNED_SLOTS)
        ]
        self._slot_mvs = [memoryview(slot.numpy()) for slot in self._slots]
        self._events = [torch.cuda.Event() for _ in range(_PINNED_SLOTS)]
        self._used = [False] * _PINNED_SLOTS
        self._cursor = 0
        self._slot_pos = 0
        self._cast_scratch: torch.Tensor | None = None
        self._col_cpu_bufs: list[torch.Tensor] | None = None
        self._col_cpu_mvs: list[memoryview] | None = None
        self._pool = ThreadPoolExecutor(max_workers=self._stage_threads)

    def _reserve_full_slot(self, stream: torch.cuda.Stream) -> int:
        if self._slot_pos > 0:
            self._events[self._cursor].record(stream)
            self._used[self._cursor] = True
            self._cursor = (self._cursor + 1) % _PINNED_SLOTS
            self._slot_pos = 0
        slot_idx = self._cursor
        if self._used[slot_idx]:
            self._events[slot_idx].synchronize()
            self._used[slot_idx] = False
        self._cursor = (slot_idx + 1) % _PINNED_SLOTS
        return slot_idx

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
        if size < _PARALLEL_STAGE_MIN_BYTES or self._stage_threads <= 1:
            staged.copy_(src_chunk)
            return
        stripe = (size + self._stage_threads - 1) // self._stage_threads
        futures = [
            self._pool.submit(_copy_byte_slice, staged, src_chunk, start, min(start + stripe, size))
            for start in range(0, size, stripe)
        ]
        for fut in futures:
            fut.result()

    def pread_to_cuda(
        self,
        fd: int,
        file_off: int,
        shape: tuple[int, ...],
        src_dtype: torch.dtype,
        dst_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Stream a tensor straight from ``fd`` at ``file_off`` into CUDA, stream-casting through 64 MiB scratch
        when ``dst_dtype != src_dtype``."""
        numel = math.prod(shape)
        if numel == 0:
            return torch.empty(shape, dtype=dst_dtype, device=self._device)
        elem_bytes = src_dtype.itemsize
        stream = torch.cuda.current_stream(self._device)
        dst = torch.empty(shape, dtype=dst_dtype, device=self._device)
        if dst_dtype == src_dtype:
            total_bytes = numel * elem_bytes
            dst_bytes = dst.reshape(-1).view(torch.uint8)
            if total_bytes <= _PINNED_CHUNK_BYTES:
                slot_idx, start = self._reserve_slot_slice(total_bytes, stream)
                staged = self._slots[slot_idx][start : start + total_bytes]
                pread_into_buffer(
                    fd,
                    staged,
                    file_off,
                    self._pool,
                    self._stage_threads,
                    dst_mv=self._slot_mvs[slot_idx][start : start + total_bytes],
                )
                dst_bytes.copy_(staged, non_blocking=True)
                self._commit_slot_slice(slot_idx, total_bytes, stream)
                return dst
            # Pipeline chunk k+1's striped os.preadv in the background while chunk k copies over PCIe H2D.
            cur_futs: list | None = None
            next_futs: list | None = None
            try:
                cur_slot = self._reserve_full_slot(stream)
                cur_size = min(_PINNED_CHUNK_BYTES, total_bytes)
                cur_futs = _submit_pread_into_buffer(
                    fd,
                    self._slots[cur_slot][:cur_size],
                    file_off,
                    self._pool,
                    self._stage_threads,
                    dst_mv=self._slot_mvs[cur_slot][:cur_size],
                )
                offset = 0
                while offset < total_bytes:
                    _wait_pread_futures(cur_futs)
                    cur_futs = None
                    # Kick off chunk k's H2D DMA immediately so it overlaps with next_slot reservation and preadv.
                    dst_bytes[offset : offset + cur_size].copy_(self._slots[cur_slot][:cur_size], non_blocking=True)
                    self._events[cur_slot].record(stream)
                    self._used[cur_slot] = True
                    next_off = offset + cur_size
                    if next_off < total_bytes:
                        next_slot = self._reserve_full_slot(stream)
                        next_size = min(_PINNED_CHUNK_BYTES, total_bytes - next_off)
                        next_futs = _submit_pread_into_buffer(
                            fd,
                            self._slots[next_slot][:next_size],
                            file_off + next_off,
                            self._pool,
                            self._stage_threads,
                            dst_mv=self._slot_mvs[next_slot][:next_size],
                        )
                    offset = next_off
                    if offset < total_bytes:
                        cur_slot = next_slot
                        cur_size = next_size
                        cur_futs = next_futs
                        next_futs = None
            finally:
                for pending in (cur_futs, next_futs):
                    if pending:
                        for fut in pending:
                            with suppress(BaseException):
                                fut.result()
            return dst
        if self._cast_scratch is None:
            self._cast_scratch = torch.empty(_PINNED_CHUNK_BYTES, dtype=torch.uint8, device=self._device)
        dst_flat = dst.reshape(-1)
        chunk_max_elems = _PINNED_CHUNK_BYTES // elem_bytes
        if numel <= chunk_max_elems:
            chunk_bytes = numel * elem_bytes
            slot_idx, start = self._reserve_slot_slice(chunk_bytes, stream)
            staged = self._slots[slot_idx][start : start + chunk_bytes]
            pread_into_buffer(
                fd,
                staged,
                file_off,
                self._pool,
                self._stage_threads,
                dst_mv=self._slot_mvs[slot_idx][start : start + chunk_bytes],
            )
            scratch_bytes = self._cast_scratch[:chunk_bytes]
            scratch_bytes.copy_(staged, non_blocking=True)
            dst_flat.copy_(scratch_bytes.view(src_dtype))
            self._commit_slot_slice(slot_idx, chunk_bytes, stream)
            return dst
        cur_futs: list | None = None
        next_futs: list | None = None
        try:
            cur_slot = self._reserve_full_slot(stream)
            cur_elems = min(chunk_max_elems, numel)
            cur_bytes = cur_elems * elem_bytes
            cur_futs = _submit_pread_into_buffer(
                fd,
                self._slots[cur_slot][:cur_bytes],
                file_off,
                self._pool,
                self._stage_threads,
                dst_mv=self._slot_mvs[cur_slot][:cur_bytes],
            )
            elem_off = 0
            while elem_off < numel:
                _wait_pread_futures(cur_futs)
                cur_futs = None
                scratch_bytes = self._cast_scratch[:cur_bytes]
                scratch_bytes.copy_(self._slots[cur_slot][:cur_bytes], non_blocking=True)
                dst_flat[elem_off : elem_off + cur_elems].copy_(scratch_bytes.view(src_dtype))
                self._events[cur_slot].record(stream)
                self._used[cur_slot] = True
                next_elem_off = elem_off + cur_elems
                if next_elem_off < numel:
                    next_slot = self._reserve_full_slot(stream)
                    next_elems = min(chunk_max_elems, numel - next_elem_off)
                    next_bytes = next_elems * elem_bytes
                    next_futs = _submit_pread_into_buffer(
                        fd,
                        self._slots[next_slot][:next_bytes],
                        file_off + next_elem_off * elem_bytes,
                        self._pool,
                        self._stage_threads,
                        dst_mv=self._slot_mvs[next_slot][:next_bytes],
                    )
                elem_off = next_elem_off
                if elem_off < numel:
                    cur_slot = next_slot
                    cur_elems = next_elems
                    cur_bytes = next_bytes
                    cur_futs = next_futs
                    next_futs = None
        finally:
            for pending in (cur_futs, next_futs):
                if pending:
                    for fut in pending:
                        with suppress(BaseException):
                            fut.result()
        return dst

    def pread_col_slice_to_cuda(
        self,
        fd: int,
        file_off: int,
        full_shape: tuple[int, int],
        col_start: int,
        local_cols: int,
        src_dtype: torch.dtype,
        dst_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Stream column slice ``[:, col_start : col_start + local_cols]`` of a 2D tensor straight from ``fd`` into
        CUDA: slices on CPU across worker threads into pinned memory so PCIe H2D transfers only ``1/tp_size`` bytes
        without allocating the full unsharded GPU tensor."""
        rows, cols = full_shape
        if rows == 0 or local_cols == 0:
            return torch.empty((rows, local_cols), dtype=dst_dtype, device=self._device)
        elem_bytes = src_dtype.itemsize
        row_bytes = cols * elem_bytes
        if row_bytes > _PINNED_CHUNK_BYTES:
            dst = torch.empty((rows, local_cols), dtype=dst_dtype, device=self._device)
            col_off_bytes = col_start * elem_bytes
            for row in range(rows):
                dst[row].copy_(
                    self.pread_to_cuda(
                        fd, file_off + row * row_bytes + col_off_bytes, (local_cols,), src_dtype, dst_dtype
                    )
                )
            return dst
        stream = torch.cuda.current_stream(self._device)
        dst = torch.empty((rows, local_cols), dtype=dst_dtype, device=self._device)
        if dst_dtype != src_dtype and self._cast_scratch is None:
            self._cast_scratch = torch.empty(_PINNED_CHUNK_BYTES, dtype=torch.uint8, device=self._device)
        if self._col_cpu_bufs is None:
            self._col_cpu_bufs = [torch.empty(_PINNED_CHUNK_BYTES, dtype=torch.uint8) for _ in range(2)]
            self._col_cpu_mvs = [memoryview(buf.numpy()) for buf in self._col_cpu_bufs]
        rows_per_chunk = _PINNED_CHUNK_BYTES // row_bytes
        col_end = col_start + local_cols
        local_row_bytes = local_cols * elem_bytes
        chunks = [(r0, min(rows_per_chunk, rows - r0)) for r0 in range(0, rows, rows_per_chunk)]
        cur_futs: list | None = None
        next_futs: list | None = None
        try:
            r0_init, n_init = chunks[0]
            init_bytes = n_init * row_bytes
            cur_futs = _submit_pread_into_buffer(
                fd,
                self._col_cpu_bufs[0][:init_bytes],
                file_off + r0_init * row_bytes,
                self._pool,
                self._stage_threads,
                dst_mv=self._col_cpu_mvs[0][:init_bytes],
            )
            for ci, (row0, n_rows) in enumerate(chunks):
                _wait_pread_futures(cur_futs)
                cur_futs = None
                cur_buf_idx = ci & 1
                chunk_bytes = n_rows * row_bytes
                local_bytes = n_rows * local_row_bytes
                # Pipeline chunk ci+1's preadv into the alternate CPU buffer while slicing & transferring chunk ci.
                if ci + 1 < len(chunks):
                    nxt_row0, nxt_rows = chunks[ci + 1]
                    nxt_bytes = nxt_rows * row_bytes
                    nxt_buf_idx = cur_buf_idx ^ 1
                    next_futs = _submit_pread_into_buffer(
                        fd,
                        self._col_cpu_bufs[nxt_buf_idx][:nxt_bytes],
                        file_off + nxt_row0 * row_bytes,
                        self._pool,
                        self._stage_threads,
                        dst_mv=self._col_cpu_mvs[nxt_buf_idx][:nxt_bytes],
                    )
                slot_idx, start = self._reserve_slot_slice(local_bytes, stream)
                staged = self._slots[slot_idx][start : start + local_bytes]
                src_2d = (
                    self._col_cpu_bufs[cur_buf_idx][:chunk_bytes]
                    .view(src_dtype)
                    .view(n_rows, cols)[:, col_start:col_end]
                )
                dst_pin_2d = staged.view(src_dtype).view(n_rows, local_cols)
                if (
                    local_bytes >= _PARALLEL_STAGE_MIN_BYTES
                    and self._stage_threads > 1
                    and n_rows >= self._stage_threads
                ):
                    stripe_rows = (n_rows + self._stage_threads - 1) // self._stage_threads
                    futs = [
                        self._pool.submit(_copy_col_slice_rows, dst_pin_2d, src_2d, r, min(r + stripe_rows, n_rows))
                        for r in range(0, n_rows, stripe_rows)
                    ]
                    _wait_pread_futures(futs)
                else:
                    dst_pin_2d.copy_(src_2d)
                issued = False
                try:
                    if dst_dtype == src_dtype:
                        dst[row0 : row0 + n_rows].copy_(dst_pin_2d, non_blocking=True)
                        issued = True
                    else:
                        assert self._cast_scratch is not None
                        scratch_bytes = self._cast_scratch[:local_bytes]
                        scratch_bytes.copy_(staged, non_blocking=True)
                        issued = True
                        dst[row0 : row0 + n_rows].copy_(scratch_bytes.view(src_dtype).view(n_rows, local_cols))
                finally:
                    if issued:
                        self._commit_slot_slice(slot_idx, local_bytes, stream)
                cur_futs = next_futs
                next_futs = None
        finally:
            for pending in (cur_futs, next_futs):
                if pending:
                    for fut in pending:
                        with suppress(BaseException):
                            fut.result()
        return dst

    def iter_pread_multi_fd_to_cuda(
        self,
        items: list[tuple],
    ) -> Iterator[torch.Tensor]:
        """Stream contiguous 6-tuple ``(fd, file_off, nbytes, shape, src_dtype, dst_dtype)`` and 2D TP column-slice
        8-tuple ``("col_slice", fd, file_off, full_shape, col_start, local_cols, src_dtype, dst_dtype)`` items across
        multiple open shard file descriptors into CUDA with one continuous depth-3 64 MiB ring-buffer pipeline
        (coalescing adjacent same-fd spans ``< 16 MiB`` and overlapping up to ``_PINNED_SLOTS - 1`` background
        ``os.preadv`` ops with H2D DMA, casts, column slicing, and parameter installs)."""
        # Tagged ops cover empty tensors, coalesced <16 MiB spans, >=16 MiB chunks, and 2D TP column-slice chunks.
        ops: list[tuple] = []
        idx = 0
        total = len(items)
        needs_cast = False
        has_col_chunk = False
        while idx < total:
            item = items[idx]
            if len(item) == 8 and item[0] == "col_slice":
                _, fd, file_off, full_shape, col_start, local_cols, src_dtype, dst_dtype = item
                rows, cols = full_shape
                if dst_dtype != src_dtype:
                    needs_cast = True
                if rows == 0 or local_cols == 0:
                    ops.append(("empty", (rows, local_cols), dst_dtype))
                    idx += 1
                    continue
                elem_bytes = src_dtype.itemsize
                row_bytes = cols * elem_bytes
                if row_bytes > _PINNED_CHUNK_BYTES:
                    col_off_bytes = col_start * elem_bytes
                    chunk_max_elems = _PINNED_CHUNK_BYTES // elem_bytes
                    out_shape = (rows, local_cols)
                    total_elems = rows * local_cols
                    for r in range(rows):
                        row_file_base = file_off + r * row_bytes + col_off_bytes
                        for c_off in range(0, local_cols, chunk_max_elems):
                            c_elems = min(chunk_max_elems, local_cols - c_off)
                            elem_off = r * local_cols + c_off
                            ops.append(
                                (
                                    "chunk",
                                    fd,
                                    row_file_base + c_off * elem_bytes,
                                    c_elems * elem_bytes,
                                    elem_off,
                                    c_elems,
                                    out_shape,
                                    src_dtype,
                                    dst_dtype,
                                    elem_off == 0,
                                    elem_off + c_elems >= total_elems,
                                )
                            )
                else:
                    has_col_chunk = True
                    rows_per_chunk = _PINNED_CHUNK_BYTES // row_bytes
                    for row0 in range(0, rows, rows_per_chunk):
                        n_rows = min(rows_per_chunk, rows - row0)
                        ops.append(
                            (
                                "col_chunk",
                                fd,
                                file_off + row0 * row_bytes,
                                n_rows * row_bytes,
                                row0,
                                n_rows,
                                cols,
                                col_start,
                                local_cols,
                                rows,
                                src_dtype,
                                dst_dtype,
                                row0 == 0,
                                row0 + n_rows >= rows,
                            )
                        )
                idx += 1
                continue
            fd, file_off, nbytes, shape, src_dtype, dst_dtype = item
            if dst_dtype != src_dtype:
                needs_cast = True
            numel = math.prod(shape)
            if numel == 0 or nbytes <= 0:
                ops.append(("empty", shape, dst_dtype))
                idx += 1
                continue
            if nbytes < _COALESCE_ITEM_MAX_BYTES:
                run_end_idx = idx + 1
                span_start = file_off
                span_end = file_off + nbytes
                while run_end_idx < total:
                    nxt_item = items[run_end_idx]
                    if len(nxt_item) != 6:
                        break
                    nxt_fd, nxt_off, nxt_bytes, nxt_shape, nxt_src, nxt_dst = nxt_item
                    if (
                        nxt_fd != fd
                        or nxt_bytes <= 0
                        or math.prod(nxt_shape) == 0
                        or nxt_bytes >= _COALESCE_ITEM_MAX_BYTES
                        or nxt_off < span_end
                        or nxt_off - span_end > _COALESCE_MAX_GAP_BYTES
                        or (nxt_off + nxt_bytes) - span_start > _COALESCE_MAX_SPAN_BYTES
                    ):
                        break
                    if nxt_dst != nxt_src:
                        needs_cast = True
                    span_end = nxt_off + nxt_bytes
                    run_end_idx += 1
                ops.append(("span", fd, span_start, span_end - span_start, items[idx:run_end_idx]))
                idx = run_end_idx
                continue
            elem_bytes = src_dtype.itemsize
            chunk_max_elems = _PINNED_CHUNK_BYTES // elem_bytes
            for elem_off in range(0, numel, chunk_max_elems):
                chunk_elems = min(chunk_max_elems, numel - elem_off)
                chunk_bytes = chunk_elems * elem_bytes
                ops.append(
                    (
                        "chunk",
                        fd,
                        file_off + elem_off * elem_bytes,
                        chunk_bytes,
                        elem_off,
                        chunk_elems,
                        shape,
                        src_dtype,
                        dst_dtype,
                        elem_off == 0,
                        elem_off + chunk_elems >= numel,
                    )
                )
            idx += 1

        stream = torch.cuda.current_stream(self._device)
        if needs_cast and self._cast_scratch is None:
            self._cast_scratch = torch.empty(_PINNED_CHUNK_BYTES, dtype=torch.uint8, device=self._device)
        max_prefetch = _PINNED_SLOTS - 1
        if has_col_chunk:
            if self._col_cpu_bufs is None:
                self._col_cpu_bufs = [torch.empty(_PINNED_CHUNK_BYTES, dtype=torch.uint8) for _ in range(max_prefetch)]
                self._col_cpu_mvs = [memoryview(buf.numpy()) for buf in self._col_cpu_bufs]
            elif len(self._col_cpu_bufs) < max_prefetch:
                assert self._col_cpu_mvs is not None
                for _ in range(max_prefetch - len(self._col_cpu_bufs)):
                    buf = torch.empty(_PINNED_CHUNK_BYTES, dtype=torch.uint8)
                    self._col_cpu_bufs.append(buf)
                    self._col_cpu_mvs.append(memoryview(buf.numpy()))
        free_col_bufs: deque[int] = deque(range(max_prefetch))

        n_ops = len(ops)
        next_prefetch_cursor = 0
        # Strict FIFO queue of (op_idx, slot_idx, col_buf_idx, futs). Reserving slot_idx at push time preserves
        # circular FIFO order across mixed span/chunk/col_chunk ops so _reserve_full_slot never reuses an in-flight slot.
        prefetch_q: deque[tuple[int, int, int | None, list | None]] = deque()

        def _fill_prefetch() -> None:
            nonlocal next_prefetch_cursor
            while len(prefetch_q) < max_prefetch and next_prefetch_cursor < n_ops:
                op_idx = next_prefetch_cursor
                next_prefetch_cursor += 1
                op = ops[op_idx]
                kind = op[0]
                if kind == "empty":
                    continue
                op_fd, op_off, op_bytes = op[1], op[2], op[3]
                slot_idx = self._reserve_full_slot(stream)
                if kind == "col_chunk":
                    assert self._col_cpu_bufs is not None and self._col_cpu_mvs is not None
                    col_buf_idx = free_col_bufs.popleft()
                    futs = _submit_pread_into_buffer(
                        op_fd,
                        self._col_cpu_bufs[col_buf_idx][:op_bytes],
                        op_off,
                        self._pool,
                        self._stage_threads,
                        dst_mv=self._col_cpu_mvs[col_buf_idx][:op_bytes],
                        force_async=True,
                    )
                    prefetch_q.append((op_idx, slot_idx, col_buf_idx, futs))
                else:
                    futs = _submit_pread_into_buffer(
                        op_fd,
                        self._slots[slot_idx][:op_bytes],
                        op_off,
                        self._pool,
                        self._stage_threads,
                        dst_mv=self._slot_mvs[slot_idx][:op_bytes],
                        force_async=True,
                    )
                    prefetch_q.append((op_idx, slot_idx, None, futs))

        cur_dst: torch.Tensor | None = None
        try:
            _fill_prefetch()
            for op_idx, op in enumerate(ops):
                kind = op[0]
                if kind == "empty":
                    yield torch.empty(op[1], dtype=op[2], device=self._device)
                    continue
                pf_op_idx, slot_idx, col_buf_idx, cur_futs = prefetch_q.popleft()
                assert pf_op_idx == op_idx
                _wait_pread_futures(cur_futs)
                op_off, op_bytes = op[2], op[3]
                issued = False
                if kind == "span":
                    staged = self._slots[slot_idx][:op_bytes]
                    run_items = op[4]
                    run_tensors: list[torch.Tensor] = []
                    try:
                        for _, item_off, item_bytes, item_shape, item_src, item_dst in run_items:
                            rel = item_off - op_off
                            src_slice = staged[rel : rel + item_bytes]
                            dst = torch.empty(item_shape, dtype=item_dst, device=self._device)
                            issued = True
                            if item_dst == item_src:
                                dst.reshape(-1).view(torch.uint8).copy_(src_slice, non_blocking=True)
                            else:
                                assert self._cast_scratch is not None
                                scratch_bytes = self._cast_scratch[:item_bytes]
                                scratch_bytes.copy_(src_slice, non_blocking=True)
                                dst.reshape(-1).copy_(scratch_bytes.view(item_src))
                            run_tensors.append(dst)
                    finally:
                        if issued:
                            self._events[slot_idx].record(stream)
                            self._used[slot_idx] = True
                    _fill_prefetch()
                    yield from run_tensors
                elif kind == "chunk":
                    _, _, _, chunk_bytes, elem_off, chunk_elems, shape, src_dtype, dst_dtype, is_first, is_last = op
                    staged = self._slots[slot_idx][:chunk_bytes]
                    try:
                        if is_first:
                            cur_dst = torch.empty(shape, dtype=dst_dtype, device=self._device)
                        assert cur_dst is not None
                        issued = True
                        if dst_dtype == src_dtype:
                            byte_off = elem_off * src_dtype.itemsize
                            cur_dst.reshape(-1).view(torch.uint8)[byte_off : byte_off + chunk_bytes].copy_(
                                staged, non_blocking=True
                            )
                        else:
                            assert self._cast_scratch is not None
                            scratch_bytes = self._cast_scratch[:chunk_bytes]
                            scratch_bytes.copy_(staged, non_blocking=True)
                            cur_dst.reshape(-1)[elem_off : elem_off + chunk_elems].copy_(scratch_bytes.view(src_dtype))
                    finally:
                        if issued:
                            self._events[slot_idx].record(stream)
                            self._used[slot_idx] = True
                    _fill_prefetch()
                    if is_last:
                        assert cur_dst is not None
                        done = cur_dst
                        cur_dst = None
                        yield done
                else:
                    (
                        _,
                        _,
                        _,
                        chunk_bytes,
                        row0,
                        n_rows,
                        cols,
                        col_start,
                        local_cols,
                        rows,
                        src_dtype,
                        dst_dtype,
                        is_first,
                        is_last,
                    ) = op
                    assert col_buf_idx is not None and self._col_cpu_bufs is not None
                    local_bytes = n_rows * local_cols * src_dtype.itemsize
                    staged = self._slots[slot_idx][:local_bytes]
                    dst_pin_2d = staged.view(src_dtype).view(n_rows, local_cols)
                    try:
                        src_2d = (
                            self._col_cpu_bufs[col_buf_idx][:chunk_bytes]
                            .view(src_dtype)
                            .view(n_rows, cols)[:, col_start : col_start + local_cols]
                        )
                        if (
                            local_bytes >= _PARALLEL_STAGE_MIN_BYTES
                            and self._stage_threads > 1
                            and n_rows >= self._stage_threads
                        ):
                            stripe_rows = (n_rows + self._stage_threads - 1) // self._stage_threads
                            copy_futs = [
                                self._pool.submit(
                                    _copy_col_slice_rows, dst_pin_2d, src_2d, r, min(r + stripe_rows, n_rows)
                                )
                                for r in range(0, n_rows, stripe_rows)
                            ]
                            _wait_pread_futures(copy_futs)
                        else:
                            dst_pin_2d.copy_(src_2d)
                    finally:
                        free_col_bufs.append(col_buf_idx)
                    try:
                        if is_first:
                            cur_dst = torch.empty((rows, local_cols), dtype=dst_dtype, device=self._device)
                        assert cur_dst is not None
                        issued = True
                        if dst_dtype == src_dtype:
                            cur_dst[row0 : row0 + n_rows].copy_(dst_pin_2d, non_blocking=True)
                        else:
                            assert self._cast_scratch is not None
                            scratch_bytes = self._cast_scratch[:local_bytes]
                            scratch_bytes.copy_(staged, non_blocking=True)
                            cur_dst[row0 : row0 + n_rows].copy_(scratch_bytes.view(src_dtype).view(n_rows, local_cols))
                    finally:
                        if issued:
                            self._events[slot_idx].record(stream)
                            self._used[slot_idx] = True
                    _fill_prefetch()
                    if is_last:
                        assert cur_dst is not None
                        done = cur_dst
                        cur_dst = None
                        yield done
        finally:
            while prefetch_q:
                _, _, _, pending = prefetch_q.popleft()
                if pending:
                    for fut in pending:
                        with suppress(BaseException):
                            fut.result()

    def iter_pread_to_cuda(
        self,
        fd: int,
        items: list[tuple[int, int, tuple[int, ...], torch.dtype, torch.dtype]],
    ) -> Iterator[torch.Tensor]:
        """Stream ``(file_off, nbytes, shape, src_dtype, dst_dtype)`` items from ``fd`` into CUDA through the
        continuous 64 MiB chunk pipeline."""
        yield from self.iter_pread_multi_fd_to_cuda([(fd, *it) for it in items])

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
            self._cast_scratch = None
            self._col_cpu_mvs = None
            self._col_cpu_bufs = None
            self._slot_mvs.clear()
            self._slots.clear()
            self._pinned_backing = None
            self._events.clear()
            self._used.clear()


@dataclass(frozen=True)
class CheckpointWeights:
    """Where a directory's tensors live; neither ``shard_files`` nor ``legacy_bin`` means no whole-model file."""

    directory: str
    shard_files: tuple[str, ...] = ()
    index: dict | None = None
    legacy_bin: str | None = None

    def path(self, name: str) -> str:
        return os.path.join(self.directory, name)

    @cached_property
    def weight_map(self) -> dict[str, str]:
        """``{tensor key: shard filename}``; ``{}`` for a legacy bin."""
        if self.index is not None:
            return self.index.get("weight_map") or {}
        if not self.shard_files:
            return {}
        single = self.shard_files[0]
        with safe_open(self.path(single), framework="pt") as f:
            return dict.fromkeys(f.keys(), single)

    def absent_shard_files(self, keys: Iterable[str] | None = None) -> list[str]:
        """The index-named shard files the directory lacks, sorted; with ``keys``, only those holding the keys."""
        if keys is None:
            names = set(self.shard_files)
        else:
            wanted = set(keys)
            names = {shard for key, shard in self.weight_map.items() if key in wanted}
        return sorted(name for name in names if not os.path.isfile(self.path(name)))

    def require_safetensors(self, what: str) -> CheckpointWeights:
        """This layout, refusing one with no safetensors shard (legacy-bin-only or weightless)."""
        if not self.shard_files:
            raise FileNotFoundError(
                f"No safetensors {what} found at {self.directory}. "
                f"Expected {SAFETENSORS_INDEX_FILE} or {SAFETENSORS_WEIGHTS_FILE}"
            )
        return self

    def key_set(self) -> set[str]:
        """Every tensor key, read without tensor data (a legacy bin onto the meta device)."""
        if self.legacy_bin is not None:
            return set(torch.load(self.path(self.legacy_bin), map_location="meta", weights_only=True))
        return set(self.weight_map)


class StreamingCheckpointReader:
    """One tensor at a time out of a checkpoint directory, so co-located ranks do not each hold the whole dict.
    Construction opens every shard holding a requested key, so a truncated file raises before the caller's consensus
    and any collective."""

    def __init__(self, checkpoint: str, keys: Iterable[str] | None):
        layout = resolve_checkpoint_weights(checkpoint)
        self._legacy: dict[str, torch.Tensor] | None = None
        self._handles: dict[str, Any] = {}
        self._key_to_shard: dict[str, str] = {}
        self._open_shards = ExitStack()

        if layout.legacy_bin is not None:
            state_dict = torch.load(layout.path(layout.legacy_bin), map_location="cpu", weights_only=True)
            self._legacy = state_dict if keys is None else {k: state_dict[k] for k in set(keys) & set(state_dict)}
            self.available = set(self._legacy)
            return

        weight_map = layout.weight_map
        wanted = weight_map.keys() if keys is None else set(keys) & set(weight_map)
        self._key_to_shard = {key: weight_map[key] for key in wanted}
        self.available = set(self._key_to_shard)
        try:
            for shard in sorted(set(self._key_to_shard.values())):
                handle = safe_open(layout.path(shard), framework="pt", device="cpu")
                self._handles[shard] = self._open_shards.enter_context(handle)
        except BaseException:
            self.close()
            raise

    def get(self, key: str) -> torch.Tensor:
        """The checkpoint's tensor for ``key``, read now and owned by the caller."""
        if self._legacy is not None:
            return self._legacy[key]
        return self._handles[self._key_to_shard[key]].get_tensor(key)

    def safetensors_dtype(self, key: str) -> str | None:
        """The stored header dtype, without reading the payload; ``None`` for a legacy bin."""
        if self._legacy is not None:
            return None
        return self._handles[self._key_to_shard[key]].get_slice(key).get_dtype()

    def close(self) -> None:
        """Release every open shard handle; idempotent."""
        self._open_shards.close()
        self._handles.clear()
        self._legacy = None

    def __enter__(self) -> StreamingCheckpointReader:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def read_checkpoint_index(checkpoint_dir: str, *, missing_ok: bool = False) -> dict:
    """Parse the safetensors index; ``{}`` for an absent one under ``missing_ok``, a raise for a torn one."""
    index_path = os.path.join(checkpoint_dir, SAFETENSORS_INDEX_FILE)
    if missing_ok and not os.path.isfile(index_path):
        return {}
    with open(index_path) as f:
        return json.load(f)


def is_ep_sharded_checkpoint(checkpoint_dir: str) -> bool:
    """Whether the directory holds a per-rank EP-sharded save, loadable only after a merge."""
    if not os.path.isfile(os.path.join(checkpoint_dir, SAFETENSORS_INDEX_FILE)):
        return False
    try:
        index = read_checkpoint_index(checkpoint_dir)
    except (OSError, json.JSONDecodeError):
        # Callers decide on rank 0 then broadcast, so raising on a torn index would strand peer ranks.
        return False
    return index_declares_ep_shards(index)


def ep_sharded_checkpoint_reason(checkpoint_dir: str) -> str:
    return (
        f"{checkpoint_dir} is a per-rank sharded checkpoint: EP shards under a reused index, each holding "
        f"partial per-rank tensors, so it cannot be read as a whole model. Merge it first with "
        f"scripts/after_training/merge_ep_shards.py, or re-save gathered (save_sharded_ep: false)."
    )


def resolve_checkpoint_weights(checkpoint_dir: str) -> CheckpointWeights:
    """The index (no shard opened), else a single ``model.safetensors``, else the legacy bin. Policy-free: an empty
    layout or a per-rank index is the caller's call; a torn index raises."""
    if os.path.isfile(os.path.join(checkpoint_dir, SAFETENSORS_INDEX_FILE)):
        index = read_checkpoint_index(checkpoint_dir)
        shards = tuple(sorted(set((index.get("weight_map") or {}).values())))
        return CheckpointWeights(checkpoint_dir, shards, index=index)
    if os.path.isfile(os.path.join(checkpoint_dir, SAFETENSORS_WEIGHTS_FILE)):
        return CheckpointWeights(checkpoint_dir, (SAFETENSORS_WEIGHTS_FILE,))
    if os.path.isfile(os.path.join(checkpoint_dir, LEGACY_WEIGHTS_FILE)):
        return CheckpointWeights(checkpoint_dir, legacy_bin=LEGACY_WEIGHTS_FILE)
    return CheckpointWeights(checkpoint_dir)


def checkpoint_module_paths(path: str, *, revision: str | None = None) -> frozenset[str] | None:
    """The module paths a checkpoint stores a tensor under (each key less its last segment), off its index or
    safetensors headers alone: a local directory's (the index opens no shard, so one missing does not matter; without
    an index, every ``model*.safetensors`` header, the files an engine loads), else a Hub repo's at ``revision``, from
    this host's cache where it holds the index or the single file, else through ``get_safetensors_metadata``, which
    downloads no weight. ``None`` for a checkpoint that stores no safetensors, or a Hub repo this host cannot reach
    (offline mode, no network, or an error status such as an outage or a mirror without the repo)."""
    if os.path.isdir(path):
        weights = resolve_checkpoint_weights(path)
        if weights.shard_files:
            keys = list(weights.weight_map)
        elif shards := sorted(glob.glob(os.path.join(path, SAFETENSORS_FAMILY_GLOB))):
            keys = []
            for shard in shards:
                with safe_open(shard, framework="pt") as reader:
                    keys.extend(reader.keys())  # noqa: SIM118 - safe_open has .keys() but is not a mapping
        else:
            return None
    elif isinstance(index := try_to_load_from_cache(path, SAFETENSORS_INDEX_FILE, revision=revision), str):
        with open(index, encoding="utf-8") as handle:
            keys = list(json.load(handle)["weight_map"])
    elif isinstance(single := try_to_load_from_cache(path, SAFETENSORS_WEIGHTS_FILE, revision=revision), str):
        with safe_open(single, framework="pt") as reader:
            keys = list(reader.keys())  # noqa: SIM118 - safe_open has .keys() but is not a mapping
    else:
        try:
            keys = list(get_safetensors_metadata(path, revision=revision).weight_map)
        except (NotASafetensorsRepoError, OfflineModeIsEnabled, HfHubHTTPError, httpx.TransportError):
            return None
    return frozenset(key.rpartition(".")[0] for key in keys)


def has_whole_model_weight_file(checkpoint_dir: str, *, safetensors_only: bool = False) -> bool:
    """From stats alone, since callers probe on rank 0 and broadcast and a torn index must fail in the reader after."""
    return any(
        os.path.isfile(os.path.join(checkpoint_dir, name))
        for name in WHOLE_MODEL_WEIGHT_FILES
        if not (safetensors_only and name == LEGACY_WEIGHTS_FILE)
    )


def read_checkpoint_config(
    checkpoint_dir: str, *, missing_ok: bool = False, filename: str = CONFIG_NAME
) -> dict | None:
    """Parse a checkpoint's JSON config; ``None`` only for an absent file under ``missing_ok``."""
    path = os.path.join(checkpoint_dir, filename)
    if missing_ok and not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def find_hub_snapshot(path: str) -> tuple[str, str] | None:
    """The (repo id, commit) a hub-cache snapshot directory names, or ``None`` for any other path."""
    found = _HF_SNAPSHOT_PATH.search(path)
    return None if found is None else (found["repo"].replace("--", "/"), found["commit"])


def find_checkpoint_config(path: str) -> dict | None:
    """The JSON config of the checkpoint another host names by ``path``, as this host reads it: the directory's own,
    else the same hub snapshot from this host's cache; ``None`` where neither is here."""
    if (config := read_checkpoint_config(path, missing_ok=True)) is not None:
        return config
    snapshot = find_hub_snapshot(path)
    cached = None if snapshot is None else try_to_load_from_cache(snapshot[0], CONFIG_NAME, revision=snapshot[1])
    return read_checkpoint_config(os.path.dirname(cached)) if isinstance(cached, str) else None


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


def _resolve_libc_madvise():
    if sys.platform != "linux":
        return None
    try:
        fn = ctypes.CDLL(None, use_errno=False).madvise
    except (AttributeError, OSError):
        return None
    fn.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    fn.restype = ctypes.c_int
    return fn


_LIBC_PREAD = _resolve_libc_pread()
_LIBC_MADVISE = _resolve_libc_madvise()
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", None)
_HUGEPAGE_BYTES = 2 * 2**20
_HUGEPAGE_MIN_BYTES = 4 * 2**20


def advise_hugepage(ptr: int, size: int) -> None:
    """Best-effort Linux ``MADV_HUGEPAGE`` on 2 MiB-aligned interior spans of large CPU buffers (512x fewer faults)."""
    if _LIBC_MADVISE is None or _MADV_HUGEPAGE is None or size < _HUGEPAGE_MIN_BYTES:
        return
    start = (ptr + _HUGEPAGE_BYTES - 1) & ~(_HUGEPAGE_BYTES - 1)
    end = (ptr + size) & ~(_HUGEPAGE_BYTES - 1)
    if end > start:
        _LIBC_MADVISE(start, end - start, _MADV_HUGEPAGE)


def has_libc_pread() -> bool:
    """Whether direct GIL-free ``libc.pread`` is available on this platform."""
    return _LIBC_PREAD is not None


def pread_into_ptr(fd: int, dst_ptr: int, size: int, offset: int) -> None:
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


@dataclass(frozen=True)
class SafetensorsHeader:
    """Parsed safetensors JSON header: byte start of tensor payloads plus ``key -> (dtype, shape, start, end)``."""

    data_base: int
    entries: dict[str, tuple[str, tuple[int, ...], int, int]]


def _pread_exact_bytes(fd: int, size: int, offset: int) -> bytes | None:
    if size <= 0:
        return b""
    buf = bytearray(size)
    mv = memoryview(buf)
    pos = 0
    while pos < size:
        chunk = os.pread(fd, size - pos, offset + pos)
        if not chunk:
            return None
        n = len(chunk)
        mv[pos : pos + n] = chunk
        pos += n
    return bytes(buf)


def parse_safetensors_header(shard_path: str, *, fd: int | None = None) -> SafetensorsHeader | None:
    """Parse a safetensors shard header once; returns ``None`` on a malformed header so callers fall back."""
    try:
        if fd is not None and hasattr(os, "pread"):
            raw_len = _pread_exact_bytes(fd, 8, 0)
            if raw_len is None or len(raw_len) != 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                return None
            header_bytes = _pread_exact_bytes(fd, header_len, 8)
            if header_bytes is None or len(header_bytes) != header_len:
                return None
            header = json.loads(header_bytes)
        else:
            with open(shard_path, "rb") as fh:
                raw_len = fh.read(8)
                if len(raw_len) != 8:
                    return None
                header_len = struct.unpack("<Q", raw_len)[0]
                if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                    return None
                header_bytes = fh.read(header_len)
                if len(header_bytes) != header_len:
                    return None
                header = json.loads(header_bytes)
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
        if isinstance(dtype_name, str) and isinstance(shape, list) and isinstance(offsets, list) and len(offsets) == 2:
            entries[key] = (dtype_name, tuple(int(d) for d in shape), int(offsets[0]), int(offsets[1]))
    return SafetensorsHeader(data_base=8 + header_len, entries=entries)


def resolve_cached_sharded_dir(
    model_name_or_path: str, *, revision: str | None = None, local_files_only: bool = False
) -> str | None:
    """Return the local directory holding ``model.safetensors.index.json`` (directly, or in the local HF cache when
    ``local_files_only``, offline mode, or a pinned 40-char commit SHA guarantees immutability), else ``None``."""
    if os.path.isdir(model_name_or_path):
        return model_name_or_path if os.path.isfile(os.path.join(model_name_or_path, SAFETENSORS_INDEX_FILE)) else None
    is_pinned = isinstance(revision, str) and bool(_COMMIT_SHA_RE.fullmatch(revision))
    if not (local_files_only or hf_constants.HF_HUB_OFFLINE or is_pinned):
        return None
    with suppress(Exception):
        cached = try_to_load_from_cache(model_name_or_path, SAFETENSORS_INDEX_FILE, revision=revision)
        if isinstance(cached, str) and os.path.isfile(cached):
            return os.path.dirname(cached)
    return None


def advise_willneed(path: str, ranges: Iterable[tuple[int, int]] | None = None, *, fd: int | None = None) -> None:
    """Best-effort Linux page-cache readahead hint for a shard (whole file or ``(offset, length)`` slices)."""
    if not hasattr(os, "posix_fadvise"):
        return
    with suppress(OSError):
        owned_fd = fd is None
        raw_fd = os.open(path, os.O_RDONLY) if owned_fd else fd
        try:
            if ranges is None:
                os.posix_fadvise(raw_fd, 0, 0, os.POSIX_FADV_WILLNEED)
            else:
                for offset, length in ranges:
                    if length > 0:
                        os.posix_fadvise(raw_fd, offset, length, os.POSIX_FADV_WILLNEED)
        finally:
            if owned_fd:
                os.close(raw_fd)


def load_full_state_dict(checkpoint_dir: str, device: str = "cpu") -> dict[str, torch.Tensor] | None:
    """A gathered checkpoint as one state dict, ``None`` without one; raises on a per-rank EP save or torn index."""
    index_path = os.path.join(checkpoint_dir, SAFETENSORS_INDEX_FILE)
    try:
        layout = resolve_checkpoint_weights(checkpoint_dir)
    except (OSError, json.JSONDecodeError) as e:
        raise RuntimeError(
            f"{index_path} is present but unreadable ({e}) — a torn/partial checkpoint, or a "
            f"per-node copy on a non-shared filesystem that this rank sees mid-write. Resume "
            f"from a complete checkpoint."
        ) from e

    if layout.index is not None:
        if index_declares_ep_shards(layout.index):
            raise ValueError(ep_sharded_checkpoint_reason(checkpoint_dir))
        if not layout.shard_files:
            raise RuntimeError(
                f"{index_path} parsed but carries no 'weight_map' — not a safetensors index. "
                f"Resume from a complete checkpoint."
            )
    if layout.shard_files:
        st_device = str(device) if isinstance(device, torch.device) else device
        state_dict: dict[str, torch.Tensor] = {}
        for shard_file in layout.shard_files:
            state_dict.update(_safetensors_load_file(layout.path(shard_file), device=st_device))
        return state_dict
    if layout.legacy_bin is not None:
        return torch.load(layout.path(layout.legacy_bin), map_location=device, weights_only=True)
    return None


def _reject_absent_index_shards(checkpoint_dir: str) -> None:
    """Refuse an index naming absent shards: one node's copy of a PP save on a non-shared FS, or a half copy."""
    if not os.path.isfile(os.path.join(checkpoint_dir, SAFETENSORS_INDEX_FILE)):
        return
    absent = resolve_checkpoint_weights(checkpoint_dir).absent_shard_files()
    if absent:
        raise ValueError(
            f"{checkpoint_dir}/{SAFETENSORS_INDEX_FILE} names {len(absent)} shard file(s) the directory "
            f"does not hold ({', '.join(absent[:4])}{', …' if len(absent) > 4 else ''}). A "
            f"pipeline-parallel save on a non-shared output filesystem leaves each node holding its "
            f"own stage's parts under a copy of the whole-model index — merge every node's directory "
            f"with scripts/after_training/merge_pp_stages.py first. Otherwise the checkpoint was copied "
            f"incompletely; restore the missing shards."
        )


def _reject_indexless_ep_shards(checkpoint_dir: str) -> None:
    """Refuse per-rank EP shards whose save died before their index; an unparseable header is the caller's to read."""
    if os.path.isfile(os.path.join(checkpoint_dir, SAFETENSORS_INDEX_FILE)):
        return
    shards = sorted(glob.glob(os.path.join(checkpoint_dir, SAFETENSORS_FAMILY_GLOB)))
    if not shards:
        return
    try:
        with safe_open(shards[0], framework="pt") as reader:
            partial = next((key for key in reader.keys() if EP_SHARD_KEY_RE.match(key)), None)  # noqa: SIM118
    except (SafetensorError, OSError):
        return
    if partial is not None:
        raise ValueError(
            f"{checkpoint_dir} holds per-rank EP shards ({os.path.basename(shards[0])} carries the "
            f"partial expert tensor {partial!r}) but no {SAFETENSORS_INDEX_FILE} — the sharded save "
            f"was interrupted between writing the shards and writing their index. Reading it here "
            f"would take each rank's slice for the whole expert bank. Re-run the save, or restore "
            f"the index and merge with scripts/after_training/merge_ep_shards.py."
        )


def reject_partial_checkpoint(checkpoint_dir: str) -> None:
    """Refuse a directory that reads as whole but is not, which ``from_pretrained`` would random-initialize around.
    Every tool that opens a checkpoint directory calls this first."""
    if is_ep_sharded_checkpoint(checkpoint_dir):
        raise ValueError(ep_sharded_checkpoint_reason(checkpoint_dir))
    _reject_indexless_ep_shards(checkpoint_dir)
    _reject_absent_index_shards(checkpoint_dir)


def checkpoint_shard_files(checkpoint_dir: str) -> list[str]:
    """Model shard paths from the index, else a ``model*.safetensors`` glob (safe behind
    :func:`reject_partial_checkpoint`); raises when there are none, a legacy bin included."""
    reject_partial_checkpoint(checkpoint_dir)

    layout = resolve_checkpoint_weights(checkpoint_dir)
    if layout.shard_files:
        return [layout.path(name) for name in layout.shard_files]

    shards = sorted(glob.glob(os.path.join(checkpoint_dir, SAFETENSORS_FAMILY_GLOB)))
    if shards:
        return shards

    raise FileNotFoundError(f"No '{SAFETENSORS_WEIGHTS_FILE}' or '{SAFETENSORS_INDEX_FILE}' found in {checkpoint_dir}")


def iter_checkpoint_shards(checkpoint_dir: str) -> Iterator[tuple[str, Any]]:
    """Yield ``(shard_path, open reader)`` per shard; the reader is live for its own step only."""
    for shard in checkpoint_shard_files(checkpoint_dir):
        with safe_open(shard, framework="pt") as reader:
            yield shard, reader


def iter_checkpoint_shard_entries(checkpoint_dir: str) -> Iterator[tuple[str, Any, str]]:
    """Yield ``(shard_path, open reader, key)`` per stored tensor; a header- or key-only scan reads no tensor data."""
    for shard, reader in iter_checkpoint_shards(checkpoint_dir):
        for key in reader.keys():  # noqa: SIM118 - safe_open has .keys() but is not a mapping
            yield shard, reader, key


def iter_checkpoint_tensors(
    checkpoint_dir: str, predicate: Callable[[str], bool] | None = None
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield ``(key, tensor)`` for the keys ``predicate`` accepts, judged before the tensor is read."""
    if predicate is not None:
        reject_partial_checkpoint(checkpoint_dir)
        layout = resolve_checkpoint_weights(checkpoint_dir)
        weight_map = layout.index.get("weight_map") if isinstance(layout.index, dict) else None
        if isinstance(weight_map, dict) and layout.shard_files:
            keys_by_shard: dict[str, list[str]] = {name: [] for name in layout.shard_files}
            for key, shard_name in weight_map.items():
                bucket = keys_by_shard.get(shard_name)
                if bucket is not None:
                    bucket.append(key)
            matched_shards = [
                (layout.path(shard_name), matched)
                for shard_name in layout.shard_files
                if (matched := [key for key in keys_by_shard[shard_name] if predicate(key)])
            ]
            for idx, (shard_path, matched) in enumerate(matched_shards):
                if idx + 1 < len(matched_shards):
                    advise_willneed(matched_shards[idx + 1][0])
                with safe_open(shard_path, framework="pt") as reader:
                    for key in matched:
                        yield key, reader.get_tensor(key)
            return
        for _shard, reader, key in iter_checkpoint_shard_entries(checkpoint_dir):
            if predicate(key):
                yield key, reader.get_tensor(key)
        return

    shards = checkpoint_shard_files(checkpoint_dir)
    for idx, shard in enumerate(shards):
        if idx + 1 < len(shards):
            advise_willneed(shards[idx + 1])
        with safe_open(shard, framework="pt") as reader:
            for key in reader.keys():  # noqa: SIM118 - safe_open has .keys() but is not a mapping
                yield key, reader.get_tensor(key)


def header_numel(header) -> int:
    return math.prod(header.get_shape())


def header_nbytes(header) -> int:
    return header_numel(header) * _SAFETENSORS_DTYPE_BYTES.get(header.get_dtype(), 2)


def detect_model_types(checkpoint_dir: str) -> list[str]:
    """The ``model_type`` spellings ``config.json`` declares, ``text_config``'s (which fixes the layout) first."""
    config = read_checkpoint_config(checkpoint_dir, missing_ok=True)
    if config is None:
        return []
    candidates = ((config.get("text_config") or {}).get("model_type"), config.get("model_type"))
    return [candidate for candidate in candidates if candidate]


def detect_model_type(checkpoint_dir: str) -> str:
    """The least specific of :func:`detect_model_types`, ``""`` without one."""
    model_types = detect_model_types(checkpoint_dir)
    return model_types[-1] if model_types else ""
