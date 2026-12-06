"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
import inspect
import threading
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from liger_kernel.ops.cross_entropy import MAX_FUSED_SIZE, element_mul_kernel, liger_cross_entropy_kernel
from liger_kernel.ops.utils import amp_custom_bwd, amp_custom_fwd
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers import functional as liger_functional
from liger_kernel.transformers.functional import (
    CrossEntropyOutput,
)
from liger_kernel.transformers.functional import (
    liger_fused_linear_cross_entropy as _UPSTREAM_FLCE,
)
from liger_kernel.transformers.model import loss_utils as liger_loss_utils
from liger_kernel.transformers.model.loss_utils import (
    LigerForCausalLMLoss as _UPSTREAM_CAUSAL_LM_LOSS,
)
from liger_kernel.transformers.model.loss_utils import (
    unpack_cross_entropy_result,
)
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils
from triton.language.extra.libdevice import tanh as _libdevice_tanh

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch
from halo.models.attention.backend_setup import start_async_flash_mask_check
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy
# Transient logits budget for sync-free FLCE: up to 1 GiB (2 GiB on >=220 GiB GPUs like B300) when VRAM headroom is
# ample, stepping down to 256/128 MiB under tight memory so peak-headroom runs never OOM at the loss step.
_FLCE_LOGITS_BUDGET_BYTES = 512 * 1024 * 1024
_FLCE_LOW_VRAM_BUDGET_BYTES = 256 * 1024 * 1024
_FLCE_TIGHT_VRAM_BUDGET_BYTES = 128 * 1024 * 1024
_FLCE_LOW_VRAM_MIN_FREE_BYTES = 1536 * 1024 * 1024
_FLCE_TIGHT_VRAM_MIN_FREE_BYTES = 768 * 1024 * 1024
_FLCE_LARGE_VRAM_LOGITS_BUDGET_BYTES = 1024 * 1024 * 1024
_FLCE_LARGE_VRAM_MIN_FREE_BYTES = 3 * 1024 * 1024 * 1024
_FLCE_LARGE_VRAM_THRESHOLD_BYTES = 135 * 1024**3
_FLCE_XL_VRAM_LOGITS_BUDGET_BYTES = 2048 * 1024 * 1024
_FLCE_XL_VRAM_MIN_FREE_BYTES = 6 * 1024 * 1024 * 1024
_FLCE_XL_VRAM_THRESHOLD_BYTES = 220 * 1024**3
_FLCE_COMPACT_MIN_ROWS = 256
_FLCE_COMPACT_MAX_ACTIVE_RATIO = 0.90
_FLCE_WORK_ROWS_ALIGN = 16
_FLCE_APPLICABLE_PARAMS = frozenset(inspect.signature(_UPSTREAM_FLCE).parameters)
_SCALE_BLOCK_SIZE = 4096
_SCALE_COLS_PER_CTA = 16384
# 8192 cols / 256 threads (num_warps=8) = 32 elems/thread, 0 spills on SM90/100/103 and 2x more concurrent CTAs/SM
# than 16384/16w (measured 0.55-0.79 ms faster on H100 at 4k-16k).
_CE_BLOCK_SIZE = 8192
_SOFTCAP_CE_BLOCK_SIZE = 8192
_LOG2E = tl.constexpr(1.4426950408889634)
_COMPACT_SCATTER_BLOCK = 1024
_COMPACT_RING_SIZE = 4
_LCE_LOSS_ONLY_KWARGS = (
    "num_items_in_batch",
    "return_token_accuracy",
    "return_predicted_tokens",
    "use_token_scaling",
    "ignore_index",
    "ce_weight",
    "lse_square_scale",
    "label_smoothing",
    "softcap",
    "accum_dtype",
    "chunk_mem_const",
)

_compact_lock = threading.Lock()
_compact_streams: dict[int, torch.cuda.Stream] = {}
_compact_host_rings: dict[int, list[tuple[torch.Tensor, torch.cuda.Event, bool]]] = {}
_compact_ring_cursor: dict[int, int] = {}


class _PrecompactedLabels(NamedTuple):
    target_flat: torch.Tensor
    valid_idx_buf: torch.Tensor
    row_to_compact_buf: torch.Tensor
    n_valid_host: torch.Tensor
    done_event: torch.cuda.Event
    n_rows: int
    ignore_index: int
    device: torch.device


@functools.cache
def _device_total_memory(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).total_memory


@functools.cache
def _device_sm_and_l2(device_index: int) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    return props.multi_processor_count, int(getattr(props, "L2_cache_size", 0) or 0)


@functools.cache
def _ce_persistent_grid(device_index: int, vocab_size: int, elem_size: int) -> int:
    """Cap concurrent CE rows to <=75% of L2 so Pass-1 tiles stay L2-resident for reverse-sweep Pass-2."""
    num_sms, l2_bytes = _device_sm_and_l2(device_index)
    row_bytes = max(1, vocab_size * elem_size)
    if l2_bytes > 0:
        l2_rows = (l2_bytes * 3) // (4 * row_bytes)
        return max(num_sms, min(num_sms * 2, l2_rows))
    return num_sms * 2


def _flce_logits_budget_bytes(device_index: int, *, weight_requires_grad: bool = True) -> int:
    total_mem = _device_total_memory(device_index)
    if not weight_requires_grad or total_mem >= _FLCE_XL_VRAM_THRESHOLD_BYTES:
        top_budget, top_min_free = _FLCE_XL_VRAM_LOGITS_BUDGET_BYTES, _FLCE_XL_VRAM_MIN_FREE_BYTES
    elif total_mem >= _FLCE_LARGE_VRAM_THRESHOLD_BYTES:
        top_budget, top_min_free = _FLCE_LARGE_VRAM_LOGITS_BUDGET_BYTES, _FLCE_LARGE_VRAM_MIN_FREE_BYTES
    else:
        top_budget, top_min_free = _FLCE_LOGITS_BUDGET_BYTES, _FLCE_LOW_VRAM_MIN_FREE_BYTES
    try:
        cached_free = max(0, torch.cuda.memory_reserved(device_index) - torch.cuda.memory_allocated(device_index))
    except RuntimeError:
        cached_free = 0
    # Fast lock-free path: since driver free_mem >= 0, sufficient caching-allocator free pool alone guarantees the
    # top VRAM budget on Step 2+ without a cuMemGetInfo driver ioctl on every step.
    cached_avail = (cached_free * 4) // 5
    if cached_avail >= top_min_free:
        return top_budget
    try:
        free_mem, _ = torch.cuda.mem_get_info(device_index)
    except RuntimeError:
        return top_budget
    avail_mem = free_mem + cached_avail
    if avail_mem < _FLCE_TIGHT_VRAM_MIN_FREE_BYTES:
        return _FLCE_TIGHT_VRAM_BUDGET_BYTES
    if avail_mem < _FLCE_LOW_VRAM_MIN_FREE_BYTES:
        return _FLCE_LOW_VRAM_BUDGET_BYTES
    if avail_mem >= top_min_free:
        return top_budget
    if (not weight_requires_grad or total_mem >= _FLCE_LARGE_VRAM_THRESHOLD_BYTES) and (
        avail_mem >= _FLCE_LARGE_VRAM_MIN_FREE_BYTES
    ):
        return _FLCE_LARGE_VRAM_LOGITS_BUDGET_BYTES
    return _FLCE_LOGITS_BUDGET_BYTES


@functools.cache
def _ce_num_warps(device_index: int, element_size: int) -> int:
    if getattr(torch.version, "hip", None) is not None:
        return 16
    is_blackwell = torch.cuda.get_device_capability(device_index)[0] >= 10
    return 8 if (element_size == 2 and is_blackwell) else 32


@functools.cache
def _cuda_major(device_index: int) -> int:
    return torch.cuda.get_device_capability(device_index)[0]


def _mul_num_warps(cols: int) -> int:
    if getattr(torch.version, "hip", None) is not None:
        return 16
    if cols <= 1024:
        return 4
    return 8 if cols <= 4096 else 16


@triton.jit(do_not_specialize=["ignore_index"])
def _scale_rows_skip_ignored_kernel(
    x_ptr,
    x_stride,
    target_ptr,
    target_stride,
    scale_ptr,
    n_cols,
    ignore_index,
    COLS_PER_CTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Scale each 2-D row by a 0-D fp32 scalar, skipping rows whose target is ``ignore_index`` (already zeroed by
    forward) whenever ``scale`` is finite and non-negative."""
    row = tl.program_id(0).to(tl.int64)
    scale = tl.load(scale_ptr).to(tl.float32)
    if scale == 1.0:
        return
    is_ignored = tl.load(target_ptr + row * target_stride) == ignore_index
    is_finite_nonneg = ((scale - scale) == 0.0) & (scale >= 0.0)
    if is_ignored & is_finite_nonneg:
        return
    col_base = tl.program_id(1) * COLS_PER_CTA
    col_end = tl.minimum(col_base + COLS_PER_CTA, n_cols)
    row_ptr = x_ptr + row * x_stride
    for col_start in range(col_base, col_end, BLOCK_SIZE):
        cols = col_start + tl.arange(0, BLOCK_SIZE)
        mask = cols < col_end
        val = tl.load(row_ptr + cols, mask=mask)
        tl.store(row_ptr + cols, (val.to(tl.float32) * scale).to(val.dtype), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _scale_flat_kernel(
    x_ptr,
    scale_ptr,
    n_elements,
    ELEMS_PER_CTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EVICT_STORE: tl.constexpr,
):
    """Persistent coalesced 1-D in-place scaling by a 0-D fp32 scalar with instant no-op exit when ``scale == 1.0``."""
    scale = tl.load(scale_ptr).to(tl.float32)
    if scale == 1.0:
        return
    grid_stride = tl.num_programs(0).to(tl.int64) * ELEMS_PER_CTA
    base = tl.program_id(0).to(tl.int64) * ELEMS_PER_CTA
    while base < n_elements:
        if base + ELEMS_PER_CTA <= n_elements:
            for offset in tl.static_range(0, ELEMS_PER_CTA, BLOCK_SIZE):
                offs = base + offset + tl.arange(0, BLOCK_SIZE)
                val = tl.load(x_ptr + offs, eviction_policy="evict_first")
                scaled = (val.to(tl.float32) * scale).to(val.dtype)
                if EVICT_STORE:
                    tl.store(x_ptr + offs, scaled, eviction_policy="evict_first")
                else:
                    tl.store(x_ptr + offs, scaled)
        else:
            end = tl.minimum(base + ELEMS_PER_CTA, n_elements)
            for start in range(base, end, BLOCK_SIZE):
                offs = start + tl.arange(0, BLOCK_SIZE)
                mask = offs < end
                val = tl.load(x_ptr + offs, mask=mask, eviction_policy="evict_first")
                scaled = (val.to(tl.float32) * scale).to(val.dtype)
                if EVICT_STORE:
                    tl.store(x_ptr + offs, scaled, mask=mask, eviction_policy="evict_first")
                else:
                    tl.store(x_ptr + offs, scaled, mask=mask)
        base += grid_stride


@triton.jit
def _scale_scatter_rows_kernel(
    src_ptr,
    src_stride,
    dst_ptr,
    dst_stride,
    idx_ptr,
    scale_ptr,
    n_cols,
    COLS_PER_CTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EVEN_COLS: tl.constexpr,
):
    """Read compacted active rows, scale by a 0-D fp32 scalar, and scatter into a zeroed full ``grad_input``."""
    row = tl.program_id(0).to(tl.int64)
    dst_row = tl.load(idx_ptr + row).to(tl.int64)
    scale = tl.load(scale_ptr).to(tl.float32)
    is_unit = scale == 1.0
    col_start = tl.program_id(1).to(tl.int64) * COLS_PER_CTA
    src_row_ptr = src_ptr + row * src_stride
    dst_row_ptr = dst_ptr + dst_row * dst_stride
    if is_unit:
        if EVEN_COLS:
            for offset in tl.static_range(0, COLS_PER_CTA, BLOCK_SIZE):
                cols = col_start + offset + tl.arange(0, BLOCK_SIZE)
                tl.store(dst_row_ptr + cols, tl.load(src_row_ptr + cols, eviction_policy="evict_first"))
            return
        col_end = tl.minimum(col_start + COLS_PER_CTA, n_cols)
        for start in range(col_start, col_end, BLOCK_SIZE):
            cols = start + tl.arange(0, BLOCK_SIZE)
            mask = cols < col_end
            tl.store(
                dst_row_ptr + cols, tl.load(src_row_ptr + cols, mask=mask, eviction_policy="evict_first"), mask=mask
            )
        return
    if EVEN_COLS:
        for offset in tl.static_range(0, COLS_PER_CTA, BLOCK_SIZE):
            cols = col_start + offset + tl.arange(0, BLOCK_SIZE)
            val = tl.load(src_row_ptr + cols, eviction_policy="evict_first")
            tl.store(dst_row_ptr + cols, (val.to(tl.float32) * scale).to(val.dtype))
        return
    col_end = tl.minimum(col_start + COLS_PER_CTA, n_cols)
    for start in range(col_start, col_end, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < col_end
        val = tl.load(src_row_ptr + cols, mask=mask, eviction_policy="evict_first")
        tl.store(dst_row_ptr + cols, (val.to(tl.float32) * scale).to(val.dtype), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _scatter_valid_indices_kernel(mask_ptr, pos_ptr, out_ptr, row_to_compact_ptr, n_rows, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < n_rows
    valid = tl.load(mask_ptr + offs, mask=in_bounds, other=0) != 0
    compact = tl.load(pos_ptr + offs, mask=in_bounds, other=0) - 1
    tl.store(out_ptr + compact, offs.to(out_ptr.dtype.element_ty), mask=in_bounds & valid)
    tl.store(
        row_to_compact_ptr + offs,
        tl.where(valid, compact, -1).to(row_to_compact_ptr.dtype.element_ty),
        mask=in_bounds,
    )


def _get_compact_stream(device: torch.device) -> torch.cuda.Stream:
    dev = device.index if device.index is not None else torch.cuda.current_device()
    with _compact_lock:
        side = _compact_streams.get(dev)
        if side is None:
            side = torch.cuda.Stream(device=device)
            _compact_streams[dev] = side
    return side


def _launch_async_label_compaction(shift_labels: torch.Tensor, ignore_index: int) -> _PrecompactedLabels | None:
    """Overlap active-row index compaction, reverse row map, and pinned D2H count readback on a side CUDA stream."""
    target_flat = shift_labels.reshape(-1)
    n_rows = target_flat.numel()
    if n_rows == 0:
        return None
    device = target_flat.device
    dev = device.index if device.index is not None else torch.cuda.current_device()
    use_i32 = n_rows <= 2_000_000_000
    idx_dtype = torch.int32 if use_i32 else torch.int64
    side = _get_compact_stream(device)
    with _compact_lock:
        if use_i32:
            ring = _compact_host_rings.get(dev)
            if ring is None:
                ring = [
                    (torch.empty((1,), dtype=torch.int32, pin_memory=True), torch.cuda.Event(), False)
                    for _ in range(_COMPACT_RING_SIZE)
                ]
                _compact_host_rings[dev] = ring
            cursor = _compact_ring_cursor.get(dev, 0)
            _compact_ring_cursor[dev] = (cursor + 1) % _COMPACT_RING_SIZE
            n_valid_host, done_event, was_recorded = ring[cursor]
        else:
            ring = None
            cursor = 0
            n_valid_host = torch.empty((1,), dtype=torch.int64, pin_memory=True)
            done_event = torch.cuda.Event()
            was_recorded = False
    if was_recorded:
        done_event.synchronize()
    current = torch.cuda.current_stream(device)
    side.wait_stream(current)
    target_flat.record_stream(side)
    valid_idx_buf = torch.empty((n_rows,), dtype=idx_dtype, device=device)
    row_to_compact_buf = torch.empty((n_rows,), dtype=idx_dtype, device=device)
    valid_idx_buf.record_stream(side)
    row_to_compact_buf.record_stream(side)
    with torch.cuda.stream(side):
        valid_mask = target_flat != ignore_index
        pos = valid_mask.cumsum(0, dtype=idx_dtype)
        gx = triton.cdiv(n_rows, _COMPACT_SCATTER_BLOCK)
        align_or = (
            (valid_mask.data_ptr() | pos.data_ptr() | valid_idx_buf.data_ptr() | row_to_compact_buf.data_ptr()) & 15
        ) | (n_rows >> 31)
        sc_key = (
            _scatter_valid_indices_kernel,
            dev,
            valid_mask.dtype,
            pos.dtype,
            valid_idx_buf.dtype,
            row_to_compact_buf.dtype,
        )
        sc_args = (valid_mask, pos, valid_idx_buf, row_to_compact_buf, n_rows)
        if not try_direct_launch(_scatter_valid_indices_kernel, gx, 1, 1, sc_key, dev, align_or, sc_args):
            launch_triton_kernel(
                _scatter_valid_indices_kernel,
                (gx,),
                sc_key,
                dev,
                align_or,
                sc_args,
                {"BLOCK_SIZE": _COMPACT_SCATTER_BLOCK},
            )
        n_valid_host.copy_(pos[-1:], non_blocking=True)
        done_event.record(side)
    if ring is not None:
        with _compact_lock:
            ring[cursor] = (n_valid_host, done_event, True)
    return _PrecompactedLabels(
        target_flat, valid_idx_buf, row_to_compact_buf, n_valid_host, done_event, n_rows, ignore_index, device
    )


def _consume_async_precompacted(
    pre: _PrecompactedLabels, n_rows: int, ignore_index: int, device: torch.device
) -> tuple[torch.Tensor, int, torch.Tensor] | None:
    if (
        pre.n_rows != n_rows
        or pre.ignore_index != ignore_index
        or pre.device.type != device.type
        or (device.index is not None and pre.device.index != device.index)
    ):
        return None
    pre.done_event.synchronize()
    current = torch.cuda.current_stream(device)
    pre.target_flat.record_stream(current)
    pre.valid_idx_buf.record_stream(current)
    pre.row_to_compact_buf.record_stream(current)
    n_valid = int(pre.n_valid_host[0].item())
    return pre.valid_idx_buf[:n_valid], n_valid, pre.row_to_compact_buf


@triton.jit
def _scatter_or_zero_rows_kernel(
    src_ptr,
    src_stride,
    dst_ptr,
    dst_stride,
    row_to_compact_ptr,
    scale_ptr,
    n_cols,
    COLS_PER_CTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EVEN_COLS: tl.constexpr,
):
    """Write every full destination row once in a single coalesced pass: ignored rows receive ``scale - scale``
    (0 for finite, NaN for NaN/Inf), active rows receive scaled compacted gradients."""
    row = tl.program_id(0).to(tl.int64)
    compact_idx = tl.load(row_to_compact_ptr + row).to(tl.int64)
    scale = tl.load(scale_ptr).to(tl.float32)
    col_start = tl.program_id(1).to(tl.int64) * COLS_PER_CTA
    dst_row_ptr = dst_ptr + row * dst_stride
    if compact_idx < 0:
        zeros = (tl.zeros((BLOCK_SIZE,), dtype=tl.float32) + (scale - scale)).to(dst_ptr.dtype.element_ty)
        if EVEN_COLS:
            for offset in tl.static_range(0, COLS_PER_CTA, BLOCK_SIZE):
                tl.store(dst_row_ptr + col_start + offset + tl.arange(0, BLOCK_SIZE), zeros)
            return
        col_end = tl.minimum(col_start + COLS_PER_CTA, n_cols)
        for start in range(col_start, col_end, BLOCK_SIZE):
            cols = start + tl.arange(0, BLOCK_SIZE)
            tl.store(dst_row_ptr + cols, zeros, mask=cols < col_end)
        return
    src_row_ptr = src_ptr + compact_idx * src_stride
    if scale == 1.0:
        if EVEN_COLS:
            for offset in tl.static_range(0, COLS_PER_CTA, BLOCK_SIZE):
                cols = col_start + offset + tl.arange(0, BLOCK_SIZE)
                tl.store(dst_row_ptr + cols, tl.load(src_row_ptr + cols, eviction_policy="evict_first"))
            return
        col_end = tl.minimum(col_start + COLS_PER_CTA, n_cols)
        for start in range(col_start, col_end, BLOCK_SIZE):
            cols = start + tl.arange(0, BLOCK_SIZE)
            mask = cols < col_end
            tl.store(
                dst_row_ptr + cols, tl.load(src_row_ptr + cols, mask=mask, eviction_policy="evict_first"), mask=mask
            )
        return
    if EVEN_COLS:
        for offset in tl.static_range(0, COLS_PER_CTA, BLOCK_SIZE):
            cols = col_start + offset + tl.arange(0, BLOCK_SIZE)
            val = tl.load(src_row_ptr + cols, eviction_policy="evict_first")
            tl.store(dst_row_ptr + cols, (val.to(tl.float32) * scale).to(val.dtype))
        return
    col_end = tl.minimum(col_start + COLS_PER_CTA, n_cols)
    for start in range(col_start, col_end, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < col_end
        val = tl.load(src_row_ptr + cols, mask=mask, eviction_policy="evict_first")
        tl.store(dst_row_ptr + cols, (val.to(tl.float32) * scale).to(val.dtype), mask=mask)


def _scatter_or_zero_rows(
    src: torch.Tensor, row_to_compact: torch.Tensor, scale: torch.Tensor, n_rows: int
) -> torch.Tensor:
    _, n_cols = src.shape
    full = torch.empty((n_rows, n_cols), dtype=src.dtype, device=src.device)
    if n_rows == 0 or n_cols == 0:
        return full
    block_size = min(_SCALE_BLOCK_SIZE, triton.next_power_of_2(n_cols))
    cols_per_cta = _SCALE_COLS_PER_CTA if n_cols > _SCALE_BLOCK_SIZE else block_size
    n_col_ctas = triton.cdiv(n_cols, cols_per_cta)
    even_cols = (n_cols % cols_per_cta) == 0
    num_warps = _mul_num_warps(block_size)
    src_stride = src.stride(-2)
    dst_stride = full.stride(-2)
    dev_idx = (src.device.index or 0) if src.device.type == "cuda" else -1
    align_or = (src.data_ptr() | full.data_ptr() | row_to_compact.data_ptr() | scale.data_ptr()) & 15
    cache_key = (
        _scatter_or_zero_rows_kernel,
        dev_idx,
        src.dtype,
        row_to_compact.dtype,
        scale.dtype,
        src_stride,
        dst_stride,
        n_cols,
        cols_per_cta,
        block_size,
        even_cols,
        num_warps,
    )
    runtime_args = (src, src_stride, full, dst_stride, row_to_compact, scale, n_cols)
    if not try_direct_launch(
        _scatter_or_zero_rows_kernel, n_rows, n_col_ctas, 1, cache_key, dev_idx, align_or, runtime_args
    ):
        launch_triton_kernel(
            _scatter_or_zero_rows_kernel,
            (n_rows, n_col_ctas),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "COLS_PER_CTA": cols_per_cta,
                "BLOCK_SIZE": block_size,
                "EVEN_COLS": even_cols,
                "num_warps": num_warps,
            },
        )
    return full


def _scale_and_scatter_rows(
    src: torch.Tensor, active_idx: torch.Tensor, scale: torch.Tensor, n_rows: int
) -> torch.Tensor:
    n_active, n_cols = src.shape
    full = torch.zeros((n_rows, n_cols), dtype=src.dtype, device=src.device)
    if n_active == 0 or n_cols == 0:
        return full
    block_size = min(_SCALE_BLOCK_SIZE, triton.next_power_of_2(n_cols))
    cols_per_cta = _SCALE_COLS_PER_CTA if n_cols > _SCALE_BLOCK_SIZE else block_size
    n_col_ctas = triton.cdiv(n_cols, cols_per_cta)
    even_cols = (n_cols % cols_per_cta) == 0
    num_warps = _mul_num_warps(block_size)
    src_stride = src.stride(-2)
    dst_stride = full.stride(-2)
    dev_idx = (src.device.index or 0) if src.device.type == "cuda" else -1
    align_or = (src.data_ptr() | full.data_ptr() | active_idx.data_ptr() | scale.data_ptr()) & 15
    cache_key = (
        _scale_scatter_rows_kernel,
        dev_idx,
        src.dtype,
        active_idx.dtype,
        scale.dtype,
        src_stride,
        dst_stride,
        n_cols,
        cols_per_cta,
        block_size,
        even_cols,
        num_warps,
    )
    runtime_args = (src, src_stride, full, dst_stride, active_idx, scale, n_cols)
    if not try_direct_launch(
        _scale_scatter_rows_kernel, n_active, n_col_ctas, 1, cache_key, dev_idx, align_or, runtime_args
    ):
        launch_triton_kernel(
            _scale_scatter_rows_kernel,
            (n_active, n_col_ctas),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "COLS_PER_CTA": cols_per_cta,
                "BLOCK_SIZE": block_size,
                "EVEN_COLS": even_cols,
                "num_warps": num_warps,
            },
        )
    return full


def _scale_rows_skip_ignored(
    tensor: torch.Tensor, target: torch.Tensor, scale: torch.Tensor, ignore_index: int
) -> None:
    n_rows, n_cols = tensor.shape
    if n_rows == 0 or n_cols == 0:
        return
    block_size = min(_SCALE_BLOCK_SIZE, triton.next_power_of_2(n_cols))
    cols_per_cta = _SCALE_COLS_PER_CTA if n_cols > _SCALE_BLOCK_SIZE else block_size
    n_col_ctas = triton.cdiv(n_cols, cols_per_cta)
    num_warps = _mul_num_warps(block_size)
    x_stride = tensor.stride(-2)
    t_stride = target.stride(-1)
    dev_idx = (tensor.device.index or 0) if tensor.device.type == "cuda" else -1
    align_or = (tensor.data_ptr() | target.data_ptr() | scale.data_ptr()) & 15
    cache_key = (
        _scale_rows_skip_ignored_kernel,
        dev_idx,
        tensor.dtype,
        target.dtype,
        scale.dtype,
        x_stride,
        t_stride,
        n_cols,
        cols_per_cta,
        block_size,
        num_warps,
    )
    runtime_args = (tensor, x_stride, target, t_stride, scale, n_cols, ignore_index)
    if not try_direct_launch(
        _scale_rows_skip_ignored_kernel, n_rows, n_col_ctas, 1, cache_key, dev_idx, align_or, runtime_args
    ):
        launch_triton_kernel(
            _scale_rows_skip_ignored_kernel,
            (n_rows, n_col_ctas),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {"COLS_PER_CTA": cols_per_cta, "BLOCK_SIZE": block_size, "num_warps": num_warps},
        )


def _scale_flat_or_2d(tensor: torch.Tensor, scale: torch.Tensor, *, evict_store: bool = False) -> None:
    if tensor.numel() == 0:
        return
    if tensor.is_contiguous():
        n_elements = tensor.numel()
        block_size = min(_SCALE_BLOCK_SIZE, triton.next_power_of_2(n_elements))
        elems_per_cta = _SCALE_COLS_PER_CTA if n_elements > _SCALE_BLOCK_SIZE else block_size
        n_blocks = triton.cdiv(n_elements, elems_per_cta)
        dev_idx = (tensor.device.index or 0) if tensor.device.type == "cuda" else -1
        gx = min(n_blocks, _device_sm_and_l2(dev_idx)[0] * 4) if dev_idx >= 0 else n_blocks
        num_warps = _mul_num_warps(block_size)
        align_or = ((tensor.data_ptr() | scale.data_ptr()) & 15) | (n_elements >> 31)
        cache_key = (
            _scale_flat_kernel,
            dev_idx,
            tensor.dtype,
            scale.dtype,
            elems_per_cta,
            block_size,
            evict_store,
            num_warps,
        )
        runtime_args = (tensor, scale, n_elements)
        if not try_direct_launch(_scale_flat_kernel, gx, 1, 1, cache_key, dev_idx, align_or, runtime_args):
            launch_triton_kernel(
                _scale_flat_kernel,
                (gx,),
                cache_key,
                dev_idx,
                align_or,
                runtime_args,
                {
                    "ELEMS_PER_CTA": elems_per_cta,
                    "BLOCK_SIZE": block_size,
                    "EVICT_STORE": evict_store,
                    "num_warps": num_warps,
                },
            )
        return
    rows, cols = tensor.shape
    block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(cols))
    element_mul_kernel[(rows,)](
        tensor,
        tensor.stride(-2),
        scale,
        cols,
        BLOCK_SIZE=block_size,
        num_warps=_mul_num_warps(cols),
    )


def _supports_mm_out(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if (
        x.device.type != "cuda"
        or getattr(torch.version, "hip", None) is not None
        or torch.is_grad_enabled()
        or x.dtype != weight.dtype
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return False
    if torch.is_autocast_enabled():
        return x.dtype == torch.get_autocast_dtype("cuda")
    return True


def _flce_chunk_size(
    n_rows: int, hidden: int, vocab: int, elem_size: int, budget_bytes: int = _FLCE_LOGITS_BUDGET_BYTES
) -> int:
    del hidden
    budget_rows = max(1, budget_bytes // max(1, vocab * elem_size))
    aligned_budget = (budget_rows // 128) * 128 if budget_rows >= 128 else budget_rows
    if aligned_budget >= n_rows:
        return n_rows
    n_chunks = triton.cdiv(n_rows, aligned_budget)
    balanced = triton.cdiv(n_rows, n_chunks)
    rounded = triton.cdiv(balanced, 128) * 128 if balanced >= 128 else balanced
    return min(n_rows, aligned_budget, rounded)


def _select_active_rows(target: torch.Tensor, ignore_index: int) -> tuple[torch.Tensor | None, int | None]:
    """Return ``(active_idx, n_valid)`` when active-row compaction is allowed, else ``(None, None)`` to stay
    strictly sync-free (under ``set_sync_debug_mode``, CUDA graph capture, or small batches)."""
    if target.size(0) < _FLCE_COMPACT_MIN_ROWS or torch.compiler.is_compiling():
        return None, None
    if target.is_cuda and (torch.cuda.get_sync_debug_mode() != 0 or torch.cuda.is_current_stream_capturing()):
        return None, None
    active_idx = torch.nonzero(target != ignore_index, as_tuple=False).squeeze(-1)
    return active_idx, active_idx.size(0)


class _SyncFreeLigerCrossEntropy(torch.autograd.Function):
    """Runs Liger's Triton cross-entropy kernel without the four CUDA→host syncs in upstream
    ``LigerCrossEntropyFunction`` (``target_mask.sum().item()``, min/max bounds asserts, and ``torch.equal`` in
    backward). Caller guarantees ``weight is None``, ``label_smoothing == 0.0``, and 2-D CUDA logits."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, target: torch.Tensor, ignore_index: int, reduction: str) -> torch.Tensor:
        if logits.stride(-1) != 1:
            logits = logits.contiguous()
        if target.stride(-1) != 1:
            target = target.contiguous()
        n_rows, vocab_size = logits.shape
        block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab_size))
        num_warps = _ce_num_warps(logits.device.index or 0, logits.element_size())
        loss_1d = torch.zeros(n_rows, dtype=torch.float32, device=logits.device)
        requires_grad = logits.requires_grad

        liger_cross_entropy_kernel[(n_rows,)](
            X_ptr=logits,
            X_stride=logits.stride(-2),
            Y_ptr=target,
            Y_stride=target.stride(-1),
            weight_ptr=None,
            loss_ptr=loss_1d,
            z_loss_ptr=None,
            loss_stride=loss_1d.stride(-1),
            token_accuracy_ptr=None,
            token_accuracy_stride=0,
            predicted_tokens_ptr=None,
            predicted_tokens_stride=0,
            n_cols=vocab_size,
            n_non_ignore=1,
            sum_non_ignore_weight=1,
            ignore_index=ignore_index,
            weight_sum=0.0,
            lse_square_scale=0.0,
            label_smoothing=0.0,
            reduction="sum",
            softcap=None,
            RETURN_Z_LOSS=False,
            RETURN_TOKEN_ACCURACY=False,
            RETURN_PREDICTED_TOKENS=False,
            BLOCK_SIZE=block_size,
            HAS_WEIGHT=False,
            HAS_SOFTCAPPING=False,
            HAS_GRADIENTS=requires_grad,
            num_warps=num_warps,
        )

        denom: torch.Tensor | None = None
        if reduction == "none":
            loss = loss_1d.to(logits.dtype)
        elif reduction == "sum":
            loss = torch.sum(loss_1d).to(logits.dtype)
        else:
            denom = (target != ignore_index).sum().clamp(min=1).to(torch.float32)
            loss = (torch.sum(loss_1d) / denom).to(logits.dtype)

        if requires_grad:
            ctx.save_for_backward(logits.detach(), denom, target)
        ctx.reduction = reduction
        ctx.ignore_index = ignore_index
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_logits, denom, target = ctx.saved_tensors
        if ctx.reduction == "none":
            grad_logits = grad_logits * grad_output.unsqueeze(dim=1)
        else:
            scale = grad_output.float() if denom is None else (grad_output.float() / denom)
            _scale_rows_skip_ignored(grad_logits, target, scale, ctx.ignore_index)
        return grad_logits, None, None, None


@triton.jit
def _softcap_scale_ce_row(
    row,
    X_ptr,
    X_stride,
    Y_ptr,
    Y_stride,
    loss_ptr,
    loss_stride,
    token_accuracy_ptr,
    token_accuracy_stride,
    predicted_tokens_ptr,
    predicted_tokens_stride,
    n_cols,
    valid_rows,
    ignore_index,
    softcap,
    logit_scale,
    inv_softcap,
    d_scale,
    HAS_SOFTCAP: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    NO_IGNORE: tl.constexpr,
    HAS_PAD_ROWS: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    RETURN_TOKEN_ACCURACY: tl.constexpr,
    RETURN_PREDICTED_TOKENS: tl.constexpr,
    HAS_GRADIENTS: tl.constexpr,
    HAS_DLOGITS_SCALE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_ptr = X_ptr + row * X_stride
    x_dtype = X_ptr.dtype.element_ty
    if HAS_PAD_ROWS:  # noqa: SIM102
        if row >= valid_rows:
            if HAS_GRADIENTS:
                zeros = tl.zeros((BLOCK_SIZE,), dtype=x_dtype)
                for start in range(0, n_cols, BLOCK_SIZE):
                    cols = start + tl.arange(0, BLOCK_SIZE)
                    if EVEN_COLS:
                        tl.store(row_ptr + cols, zeros, eviction_policy="evict_first")
                    else:
                        tl.store(row_ptr + cols, zeros, mask=cols < n_cols, eviction_policy="evict_first")
            return

    y = tl.load(Y_ptr + row * Y_stride).to(tl.int32)
    if not NO_IGNORE:  # noqa: SIM102
        if y == ignore_index:
            tl.store(loss_ptr + row * loss_stride, 0.0)
            if RETURN_TOKEN_ACCURACY:
                tl.store(token_accuracy_ptr + row * token_accuracy_stride, 0.0)
            if RETURN_PREDICTED_TOKENS:
                tl.store(predicted_tokens_ptr + row * predicted_tokens_stride, -1)
            if HAS_GRADIENTS:
                zeros = tl.zeros((BLOCK_SIZE,), dtype=x_dtype)
                for start in range(0, n_cols, BLOCK_SIZE):
                    cols = start + tl.arange(0, BLOCK_SIZE)
                    if EVEN_COLS:
                        tl.store(row_ptr + cols, zeros, eviction_policy="evict_first")
                    else:
                        tl.store(row_ptr + cols, zeros, mask=cols < n_cols, eviction_policy="evict_first")
            return

    x_y = tl.load(row_ptr + y).to(tl.float32)
    if HAS_SOFTCAP:
        t_y = _libdevice_tanh(x_y * inv_softcap)
        x_y_eff = softcap * t_y
    elif HAS_LOGIT_SCALE:
        x_y_eff = x_y * logit_scale
    else:
        x_y_eff = x_y

    m = -float("inf")
    d = 0.0
    if RETURN_PREDICTED_TOKENS:
        arg_best = tl.zeros((), dtype=tl.int32)
    elif RETURN_TOKEN_ACCURACY:
        # A NaN target logit cannot satisfy either comparison below; mark it beaten so accuracy stays 0.0.
        y_beaten = tl.where(x_y_eff != x_y_eff, 1, 0).to(tl.int32)
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        if EVEN_COLS:
            x = tl.load(row_ptr + cols).to(tl.float32)
            if HAS_SOFTCAP:
                x_masked = softcap * _libdevice_tanh(x * inv_softcap)
            elif HAS_LOGIT_SCALE:
                x_masked = x * logit_scale
            else:
                x_masked = x
        else:
            mask = cols < n_cols
            x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                x_eff = softcap * _libdevice_tanh(x * inv_softcap)
            elif HAS_LOGIT_SCALE:
                x_eff = x * logit_scale
            else:
                x_eff = x
            x_masked = tl.where(mask, x_eff, -float("inf"))
        blk_max = tl.max(x_masked, axis=0)
        if RETURN_PREDICTED_TOKENS:  # noqa: SIM102
            if blk_max > m:
                arg_best = start + tl.argmax(x_masked, axis=0).to(tl.int32)
        elif RETURN_TOKEN_ACCURACY:
            if (blk_max > x_y_eff) | ((blk_max == x_y_eff) & (start + BLOCK_SIZE <= y)):
                y_beaten = tl.full((), 1, dtype=tl.int32)
            elif (blk_max == x_y_eff) & (start < y):
                tie_left = tl.max(tl.where(cols < y, x_masked, -float("inf")), axis=0)
                y_beaten = tl.where(tie_left >= x_y_eff, 1, y_beaten)
        m_new = tl.maximum(m, blk_max)
        m2_new = m_new * _LOG2E
        d = d * tl.exp2((m - m_new) * _LOG2E) + tl.sum(tl.exp2(tl.fma(x_masked, _LOG2E, -m2_new)), axis=0)
        m = m_new

    lse = m + tl.log(d)
    tl.store(loss_ptr + row * loss_stride, lse - x_y_eff)
    if RETURN_TOKEN_ACCURACY:
        is_correct = (arg_best == y) if RETURN_PREDICTED_TOKENS else (y_beaten == 0)
        tl.store(token_accuracy_ptr + row * token_accuracy_stride, tl.where(is_correct, 1.0, 0.0))
    if RETURN_PREDICTED_TOKENS:
        tl.store(predicted_tokens_ptr + row * predicted_tokens_stride, arg_best.to(tl.int64))

    if HAS_GRADIENTS:
        lse2 = lse * _LOG2E
        n_tiles = (n_cols + BLOCK_SIZE - 1) // BLOCK_SIZE
        # Reverse tile sweep hits the tail of Pass 1 still warm in L2; streaming stores keep unread tiles resident.
        for tile_rev in range(0, n_tiles):
            start = (n_tiles - 1 - tile_rev) * BLOCK_SIZE
            cols = start + tl.arange(0, BLOCK_SIZE)
            if EVEN_COLS:
                x = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
            else:
                mask = cols < n_cols
                x = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if HAS_SOFTCAP:
                t = _libdevice_tanh(x * inv_softcap)
                dx = tl.exp2(tl.fma(softcap * t, _LOG2E, -lse2)) * (1.0 - t * t)
            elif HAS_LOGIT_SCALE:
                dx = tl.exp2(tl.fma(x * logit_scale, _LOG2E, -lse2))
            else:
                dx = tl.exp2(tl.fma(x, _LOG2E, -lse2))
            # Fold target subtraction inside the owning tile so each column is stored once with zero intra-CTA warp
            # race (a post-loop scalar store to row_ptr + y races with other warps still storing the tile).
            if (start <= y) & (y < start + BLOCK_SIZE):
                if HAS_SOFTCAP:  # noqa: SIM108
                    dx = tl.where(cols == y, dx - (1.0 - t * t), dx)
                else:
                    dx = tl.where(cols == y, dx - 1.0, dx)
            if HAS_DLOGITS_SCALE:
                dx = dx * d_scale
            if EVEN_COLS:
                tl.store(row_ptr + cols, dx.to(x_dtype), eviction_policy="evict_first")
            else:
                tl.store(row_ptr + cols, dx.to(x_dtype), mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["valid_rows", "n_rows", "ignore_index"])
def _softcap_scale_ce_kernel(
    X_ptr,
    X_stride,
    Y_ptr,
    Y_stride,
    loss_ptr,
    loss_stride,
    token_accuracy_ptr,
    token_accuracy_stride,
    predicted_tokens_ptr,
    predicted_tokens_stride,
    dlogits_scale_ptr,
    n_cols,
    valid_rows,
    n_rows,
    ignore_index,
    softcap,
    logit_scale,
    inv_softcap,
    HAS_SOFTCAP: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    NO_IGNORE: tl.constexpr,
    HAS_PAD_ROWS: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    RETURN_TOKEN_ACCURACY: tl.constexpr,
    RETURN_PREDICTED_TOKENS: tl.constexpr,
    HAS_GRADIENTS: tl.constexpr,
    HAS_DLOGITS_SCALE: tl.constexpr,
    PERSIST_GRID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Spill-free online-softmax cross-entropy kernel for both plain and softcapped/scaled logits
    (``c * tanh(x * s / c)``). Supports L2-budgeted persistent row loops and Pass-2 ``d_logits`` pre-scaling."""
    d_scale = tl.load(dlogits_scale_ptr).to(tl.float32) if (HAS_GRADIENTS and HAS_DLOGITS_SCALE) else 1.0
    if PERSIST_GRID:
        for row_i32 in range(tl.program_id(0), n_rows, tl.num_programs(0)):
            _softcap_scale_ce_row(
                row_i32.to(tl.int64),
                X_ptr,
                X_stride,
                Y_ptr,
                Y_stride,
                loss_ptr,
                loss_stride,
                token_accuracy_ptr,
                token_accuracy_stride,
                predicted_tokens_ptr,
                predicted_tokens_stride,
                n_cols,
                valid_rows,
                ignore_index,
                softcap,
                logit_scale,
                inv_softcap,
                d_scale,
                HAS_SOFTCAP,
                HAS_LOGIT_SCALE,
                NO_IGNORE,
                HAS_PAD_ROWS,
                EVEN_COLS,
                RETURN_TOKEN_ACCURACY,
                RETURN_PREDICTED_TOKENS,
                HAS_GRADIENTS,
                HAS_DLOGITS_SCALE,
                BLOCK_SIZE,
            )
    else:
        _softcap_scale_ce_row(
            tl.program_id(0).to(tl.int64),
            X_ptr,
            X_stride,
            Y_ptr,
            Y_stride,
            loss_ptr,
            loss_stride,
            token_accuracy_ptr,
            token_accuracy_stride,
            predicted_tokens_ptr,
            predicted_tokens_stride,
            n_cols,
            valid_rows,
            ignore_index,
            softcap,
            logit_scale,
            inv_softcap,
            d_scale,
            HAS_SOFTCAP,
            HAS_LOGIT_SCALE,
            NO_IGNORE,
            HAS_PAD_ROWS,
            EVEN_COLS,
            RETURN_TOKEN_ACCURACY,
            RETURN_PREDICTED_TOKENS,
            HAS_GRADIENTS,
            HAS_DLOGITS_SCALE,
            BLOCK_SIZE,
        )


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and type(t) in (torch.Tensor, nn.Parameter) and not hasattr(t, "_local_tensor")


def _can_use_sync_free_flce(
    input: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    ce_weight: torch.Tensor | None = None,
    lse_square_scale: float = 0.0,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    return_z_loss: bool = False,
    use_token_scaling: bool = False,
    extra_kwargs: dict | None = None,
) -> bool:
    return (
        _is_plain_cuda_tensor(input)
        and _is_plain_cuda_tensor(weight)
        and target.is_cuda
        and (bias is None or _is_plain_cuda_tensor(bias))
        and input.dim() == 2
        and weight.dim() == 2
        and target.dim() == 1
        and target.dtype in (torch.int64, torch.int32)
        and input.size(0) > 0
        and ce_weight is None
        and lse_square_scale == 0.0
        and label_smoothing == 0.0
        and reduction in ("sum", "mean")
        and not return_z_loss
        and not use_token_scaling
        and not extra_kwargs
    )


class _SyncFreeFusedLinearCrossEntropy(torch.autograd.Function):
    """Chunked linear + Liger cross-entropy with zero CUDA→host syncs (no ``target_mask.sum().item()`` in forward and
    no ``torch.equal(grad_output, 1.0)`` in backward), Blackwell ``num_warps=8`` for bf16/fp16 CE, and HBM-bounded
    512–1024-row chunks to cut ``grad_weight`` memory traffic by 4–8×."""

    @staticmethod
    @amp_custom_fwd
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        bias: torch.Tensor | None,
        ignore_index: int,
        reduction: str,
        softcap: float | None,
        accum_dtype: torch.dtype | None,
        return_token_accuracy: bool,
        return_predicted_tokens: bool,
        logit_scale: float = 1.0,
        precomputed_active: tuple[torch.Tensor | None, int | None, int] | None = None,
        loss_divisor: int | float | torch.Tensor | None = None,
    ):
        device = hidden.device
        device_idx = device.index or 0
        n_rows, hidden_size = hidden.shape
        vocab_size = weight.shape[0]
        if target.stride(-1) != 1:
            target = target.contiguous()

        input_requires_grad = hidden.requires_grad
        weight_needs_grad = weight.requires_grad
        bias_needs_grad = bias is not None and bias.requires_grad
        needs_any_grad = input_requires_grad or weight_needs_grad or bias_needs_grad

        row_to_compact: torch.Tensor | None = None
        if isinstance(precomputed_active, _PrecompactedLabels):
            consumed = _consume_async_precompacted(precomputed_active, n_rows, ignore_index, device)
            if consumed is not None:
                active_idx, n_valid, row_to_compact = consumed
            else:
                active_idx, n_valid = _select_active_rows(target, ignore_index)
        elif precomputed_active is not None and precomputed_active[2] == n_rows:
            active_idx, n_valid, _ = precomputed_active
            if active_idx is not None and active_idx.device != device:
                active_idx = active_idx.to(device, non_blocking=True)
        else:
            active_idx, n_valid = _select_active_rows(target, ignore_index)
        compacted = active_idx is not None and 0 < n_valid < int(n_rows * _FLCE_COMPACT_MAX_ACTIVE_RATIO)
        all_ignored = n_valid == 0
        all_valid = n_valid is not None and n_valid == n_rows

        if n_rows == 0 or all_ignored:
            grad_input = torch.zeros_like(hidden) if input_requires_grad else None
            grad_weight = (
                torch.zeros_like(weight, dtype=weight.dtype, device=device)
                if (weight_needs_grad and needs_any_grad)
                else None
            )
            grad_bias = (
                torch.zeros_like(bias, dtype=bias.dtype, device=device)
                if (bias_needs_grad and needs_any_grad)
                else None
            )
            if loss_divisor is not None:
                denom = (
                    loss_divisor.to(device=device, dtype=torch.float32)
                    if torch.is_tensor(loss_divisor)
                    else torch.full((), float(loss_divisor), dtype=torch.float32, device=device)
                )
            else:
                denom = torch.ones((), dtype=torch.float32, device=device) if reduction == "mean" else None
            loss = torch.zeros((), dtype=torch.float32, device=device)
            token_accuracy = torch.zeros((), dtype=torch.float32, device=device) if return_token_accuracy else None
            predicted_tokens = (
                torch.full((n_rows,), -1, dtype=torch.int64, device=device) if return_predicted_tokens else None
            )
            ctx.save_for_backward(
                grad_input.detach() if grad_input is not None else None,
                grad_weight.detach() if grad_weight is not None else None,
                grad_bias.detach() if grad_bias is not None else None,
                denom,
                target if grad_input is not None else None,
            )
            ctx.ignore_index = ignore_index
            ctx.compacted = False
            ctx.has_row_to_compact = False
            ctx.all_valid = False
            ctx.n_rows = n_rows
            ctx.logit_scale = logit_scale
            ctx.folded_pre_scale = False
            ctx.grad_out_guess = 1.0
            return loss, token_accuracy, predicted_tokens

        if compacted:
            padded_rows = triton.cdiv(n_valid, _FLCE_WORK_ROWS_ALIGN) * _FLCE_WORK_ROWS_ALIGN
            if padded_rows > n_valid:
                work_hidden = torch.empty((padded_rows, hidden_size), dtype=hidden.dtype, device=device)
                torch.index_select(hidden, 0, active_idx, out=work_hidden[:n_valid])
                work_hidden[n_valid:].zero_()
                work_rows = padded_rows
            else:
                work_hidden = hidden.index_select(0, active_idx)
                work_rows = n_valid
            work_target = target.index_select(0, active_idx)
            valid_rows_total = n_valid
        else:
            work_hidden = hidden if hidden.stride(-1) == 1 else hidden.contiguous()
            work_target = target
            work_rows = n_rows
            valid_rows_total = n_rows

        # Under CUDA autocast with fp32 master weights (fp32_non_ep_params), cast once before the chunk loop instead of
        # re-casting the full [V, H] weight twice per chunk.
        if (
            torch.is_autocast_enabled()
            and device.type == "cuda"
            and (compute_dtype := torch.get_autocast_dtype("cuda")) in (torch.float16, torch.bfloat16)
            and work_hidden.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            w_mm = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
            h_mm = work_hidden if work_hidden.dtype == compute_dtype else work_hidden.to(compute_dtype)
            b_mm = bias if (bias is None or bias.dtype == compute_dtype) else bias.to(compute_dtype)
        else:
            w_mm, h_mm, b_mm = weight, work_hidden, bias

        budget_bytes = (
            _flce_logits_budget_bytes(device_idx, weight_requires_grad=weight_needs_grad)
            if device.type == "cuda"
            else _FLCE_LOGITS_BUDGET_BYTES
        )
        chunk_size = _flce_chunk_size(work_rows, hidden_size, vocab_size, h_mm.element_size(), budget_bytes)
        use_mm_out = _supports_mm_out(h_mm, w_mm)
        # Compacted work_hidden is freshly allocated here; reuse it in-place for grad_input after grad_weight reads it.
        reuse_work_hidden = (
            input_requires_grad and compacted and h_mm is work_hidden and use_mm_out and work_hidden.dtype == w_mm.dtype
        )
        grad_input = (
            work_hidden if reuse_work_hidden else (torch.empty_like(work_hidden) if input_requires_grad else None)
        )
        grad_weight = (
            torch.empty_like(weight, dtype=accum_dtype or weight.dtype, device=device)
            if (weight_needs_grad and needs_any_grad)
            else None
        )
        grad_bias = (
            torch.empty_like(bias, dtype=accum_dtype or bias.dtype, device=device)
            if (bias_needs_grad and needs_any_grad)
            else None
        )

        loss_1d = torch.empty(valid_rows_total, dtype=torch.float32, device=device)
        token_accuracy_1d = (
            torch.empty(valid_rows_total, dtype=torch.float32, device=device) if return_token_accuracy else None
        )
        predicted_tokens_work = (
            torch.full((valid_rows_total,), -1, dtype=torch.int64, device=device) if return_predicted_tokens else None
        )
        logits_storage = (
            torch.empty((chunk_size, vocab_size), dtype=h_mm.dtype, device=device)
            if use_mm_out and (b_mm is None or b_mm.dtype == h_mm.dtype)
            else None
        )
        max_ce_block = _CE_BLOCK_SIZE if softcap is None else _SOFTCAP_CE_BLOCK_SIZE
        block_size = min(max_ce_block, triton.next_power_of_2(vocab_size))
        ce_num_warps = 8 if block_size >= 4096 else 4
        softcap_val = 0.0 if softcap is None else float(softcap)
        logit_scale_f = float(logit_scale)
        inv_softcap = (logit_scale_f / softcap_val) if softcap is not None else 0.0
        has_softcap = softcap is not None
        has_logit_scale = logit_scale_f != 1.0
        no_ignore = compacted or all_valid
        even_cols = (vocab_size % block_size) == 0
        sm_major = _cuda_major(device_idx) if device.type == "cuda" else 0
        ce_dev_idx = device_idx if device.type == "cuda" else -1
        persist_cap = _ce_persistent_grid(device_idx, vocab_size, h_mm.element_size()) if device.type == "cuda" else 0

        # Resolve normalization denominator before the chunk loop so Pass-2 can pre-scale d_logits for bf16/fp32
        # (never fp16, whose min normal 6.1e-5 can underflow scaled d_logits). When grad_output matches the
        # anticipated world_size (average_tokens_across_devices=True) or 1.0, backward's grad_weight scale becomes
        # exact 1.0 and skips the 2.15 GB HBM pass completely.
        valid_count: torch.Tensor | None = None
        valid_count_scalar: float | None = None
        if reduction == "mean":
            if n_valid is not None:
                valid_count = torch.full((), float(max(n_valid, 1)), dtype=torch.float32, device=device)
            else:
                valid_count = (target != ignore_index).sum().clamp(min=1).to(torch.float32)
        elif return_token_accuracy:
            if n_valid is not None:
                valid_count_scalar = float(max(n_valid, 1))
            else:
                valid_count = (target != ignore_index).sum().clamp(min=1).to(torch.float32)

        if loss_divisor is not None:
            denom = (
                loss_divisor.to(device=device, dtype=torch.float32)
                if torch.is_tensor(loss_divisor)
                else torch.full((), float(loss_divisor), dtype=torch.float32, device=device)
            )
        else:
            denom = valid_count if reduction == "mean" else None

        grad_out_guess = (
            float(dist.get_world_size())
            if (loss_divisor is not None and dist.is_available() and dist.is_initialized())
            else 1.0
        )
        has_dlogits_scale = (
            needs_any_grad
            and h_mm.dtype in (torch.bfloat16, torch.float32)
            and (denom is not None or grad_out_guess != 1.0 or logit_scale_f != 1.0)
        )
        if has_dlogits_scale:
            scale_num = grad_out_guess * logit_scale_f
            dlogits_scale = (
                (scale_num / denom)
                if denom is not None
                else torch.full((), scale_num, dtype=torch.float32, device=device)
            )
        else:
            dlogits_scale = None

        for start_idx in range(0, work_rows, chunk_size):
            end_idx = min(start_idx + chunk_size, work_rows)
            chunk_rows = end_idx - start_idx
            valid_end = min(end_idx, valid_rows_total)
            chunk_valid_rows = max(valid_end - start_idx, 0)
            has_pad_rows = chunk_valid_rows < chunk_rows
            hidden_chunk = h_mm[start_idx:end_idx]
            if logits_storage is not None:
                logits_chunk = logits_storage[:chunk_rows]
                if b_mm is not None:
                    torch.addmm(b_mm, hidden_chunk, w_mm.t(), out=logits_chunk)
                else:
                    torch.mm(hidden_chunk, w_mm.t(), out=logits_chunk)
            else:
                logits_chunk = hidden_chunk @ w_mm.t()
                if b_mm is not None:
                    logits_chunk = logits_chunk + b_mm
                if not logits_chunk.is_contiguous():
                    logits_chunk = logits_chunk.contiguous()

            target_chunk = work_target[start_idx:valid_end]
            loss_slice = loss_1d[start_idx:valid_end]
            acc_slice = token_accuracy_1d[start_idx:valid_end] if return_token_accuracy else loss_slice
            pred_slice = predicted_tokens_work[start_idx:valid_end] if return_predicted_tokens else target_chunk
            dscale_arg = dlogits_scale if has_dlogits_scale else loss_slice
            x_stride = logits_chunk.stride(-2)
            y_stride = target_chunk.stride(-1)
            loss_stride = loss_slice.stride(-1)
            acc_stride = acc_slice.stride(-1) if return_token_accuracy else 0
            pred_stride = pred_slice.stride(-1) if return_predicted_tokens else 0
            persist_grid = persist_cap > 0 and chunk_rows > persist_cap
            ce_gx = persist_cap if persist_grid else chunk_rows
            ce_align_or = (
                logits_chunk.data_ptr()
                | target_chunk.data_ptr()
                | loss_slice.data_ptr()
                | acc_slice.data_ptr()
                | pred_slice.data_ptr()
                | dscale_arg.data_ptr()
            ) & 15
            ce_cache_key = (
                _softcap_scale_ce_kernel,
                ce_dev_idx,
                logits_chunk.dtype,
                target_chunk.dtype,
                x_stride,
                y_stride,
                loss_stride,
                acc_stride,
                pred_stride,
                vocab_size,
                has_softcap,
                has_logit_scale,
                no_ignore,
                has_pad_rows,
                even_cols,
                return_token_accuracy,
                return_predicted_tokens,
                needs_any_grad,
                has_dlogits_scale,
                persist_grid,
                block_size,
                ce_num_warps,
            )
            ce_runtime_args = (
                logits_chunk,
                x_stride,
                target_chunk,
                y_stride,
                loss_slice,
                loss_stride,
                acc_slice,
                acc_stride,
                pred_slice,
                pred_stride,
                dscale_arg,
                vocab_size,
                chunk_valid_rows,
                chunk_rows,
                ignore_index,
                softcap_val,
                logit_scale_f,
                inv_softcap,
            )
            if not try_direct_launch(
                _softcap_scale_ce_kernel,
                ce_gx,
                1,
                1,
                ce_cache_key,
                ce_dev_idx,
                ce_align_or,
                ce_runtime_args,
            ):
                launch_triton_kernel(
                    _softcap_scale_ce_kernel,
                    (ce_gx,),
                    ce_cache_key,
                    ce_dev_idx,
                    ce_align_or,
                    ce_runtime_args,
                    {
                        "HAS_SOFTCAP": has_softcap,
                        "HAS_LOGIT_SCALE": has_logit_scale,
                        "NO_IGNORE": no_ignore,
                        "HAS_PAD_ROWS": has_pad_rows,
                        "EVEN_COLS": even_cols,
                        "RETURN_TOKEN_ACCURACY": return_token_accuracy,
                        "RETURN_PREDICTED_TOKENS": return_predicted_tokens,
                        "HAS_GRADIENTS": needs_any_grad,
                        "HAS_DLOGITS_SCALE": has_dlogits_scale,
                        "PERSIST_GRID": persist_grid,
                        "BLOCK_SIZE": block_size,
                        "num_warps": ce_num_warps,
                    },
                )

            if grad_weight is not None:
                grad_logits_t = logits_chunk.t()
                is_first = start_idx == 0
                if (
                    sm_major >= 8
                    and grad_weight.dtype == torch.float32
                    and grad_logits_t.dtype in (torch.float16, torch.bfloat16)
                ):
                    h_in = (
                        hidden_chunk
                        if hidden_chunk.dtype == grad_logits_t.dtype
                        else hidden_chunk.to(grad_logits_t.dtype)
                    )
                    if is_first:
                        torch.mm(grad_logits_t, h_in, out_dtype=torch.float32, out=grad_weight)
                    else:
                        torch.addmm(grad_weight, grad_logits_t, h_in, out_dtype=torch.float32, out=grad_weight)
                elif (
                    sm_major >= 8
                    and grad_logits_t.dtype in (torch.float16, torch.bfloat16)
                    and grad_weight.dtype == grad_logits_t.dtype
                ):
                    h_in = (
                        hidden_chunk
                        if hidden_chunk.dtype == grad_logits_t.dtype
                        else hidden_chunk.to(grad_logits_t.dtype)
                    )
                    if is_first:
                        torch.mm(grad_logits_t, h_in, out=grad_weight)
                    else:
                        torch.addmm(grad_weight, grad_logits_t, h_in, out=grad_weight)
                else:
                    prod = torch.mm(grad_logits_t, hidden_chunk).to(grad_weight.dtype)
                    if is_first:
                        grad_weight.copy_(prod)
                    else:
                        grad_weight.add_(prod)

            if input_requires_grad:
                if use_mm_out and logits_chunk.dtype == grad_input.dtype:
                    torch.mm(logits_chunk, w_mm, out=grad_input[start_idx:end_idx])
                else:
                    grad_input[start_idx:end_idx] = logits_chunk @ w_mm

            if grad_bias is not None:
                if start_idx == 0:
                    torch.sum(logits_chunk, dim=0, dtype=grad_bias.dtype, out=grad_bias)
                else:
                    torch.add(grad_bias, logits_chunk.sum(dim=0, dtype=grad_bias.dtype), out=grad_bias)

        del logits_storage, w_mm, h_mm, b_mm, work_hidden, work_target
        if grad_input is not None and valid_rows_total < work_rows:
            grad_input = grad_input[:valid_rows_total]

        loss = torch.sum(loss_1d) if denom is None else (torch.sum(loss_1d) / denom)
        if return_token_accuracy:
            token_accuracy = (
                torch.sum(token_accuracy_1d) / valid_count_scalar
                if valid_count_scalar is not None
                else (torch.sum(token_accuracy_1d) / valid_count)
            )
        else:
            token_accuracy = None
        if return_predicted_tokens:
            if compacted:
                predicted_tokens = torch.full((n_rows,), -1, dtype=torch.int64, device=device)
                copy_idx = active_idx if active_idx.dtype == torch.int64 else active_idx.long()
                predicted_tokens.index_copy_(0, copy_idx, predicted_tokens_work)
            else:
                predicted_tokens = predicted_tokens_work
        else:
            predicted_tokens = None

        if grad_weight is not None and grad_weight.dtype != weight.dtype:
            grad_weight = grad_weight.to(weight.dtype)
        if grad_bias is not None and grad_bias.dtype != bias.dtype:
            grad_bias = grad_bias.to(bias.dtype)

        has_row_to_compact = compacted and row_to_compact is not None
        saved_idx_or_target = (
            (row_to_compact if has_row_to_compact else active_idx) if compacted else target
        ) if grad_input is not None else None
        ctx.save_for_backward(
            grad_input.detach() if grad_input is not None else None,
            grad_weight.detach() if grad_weight is not None else None,
            grad_bias.detach() if grad_bias is not None else None,
            None if has_dlogits_scale else denom,
            saved_idx_or_target,
        )
        ctx.ignore_index = ignore_index
        ctx.compacted = compacted
        ctx.has_row_to_compact = has_row_to_compact
        ctx.all_valid = all_valid
        ctx.n_rows = n_rows
        ctx.logit_scale = logit_scale
        ctx.folded_pre_scale = has_dlogits_scale
        ctx.grad_out_guess = grad_out_guess if has_dlogits_scale else 1.0
        return loss, token_accuracy, predicted_tokens

    @staticmethod
    @amp_custom_bwd
    def backward(ctx, grad_output: torch.Tensor, _grad_acc, _grad_pred):
        grad_input, grad_weight, grad_bias, denom, idx_or_target = ctx.saved_tensors
        if ctx.folded_pre_scale:
            scale = grad_output.float() if ctx.grad_out_guess == 1.0 else (grad_output.float() / ctx.grad_out_guess)
        else:
            scale = grad_output.float() if denom is None else (grad_output.float() / denom)
            if ctx.logit_scale != 1.0:
                scale = scale * ctx.logit_scale
        if grad_input is not None:
            if ctx.compacted:
                if ctx.has_row_to_compact:
                    grad_input = _scatter_or_zero_rows(grad_input, idx_or_target, scale, ctx.n_rows)
                else:
                    grad_input = _scale_and_scatter_rows(grad_input, idx_or_target, scale, ctx.n_rows)
            elif ctx.all_valid:
                _scale_flat_or_2d(grad_input, scale)
            else:
                _scale_rows_skip_ignored(grad_input, idx_or_target, scale, ctx.ignore_index)
        if grad_weight is not None:
            _scale_flat_or_2d(grad_weight, scale, evict_store=True)
        if grad_bias is not None:
            grad_bias = grad_bias * scale.to(grad_bias.dtype)
        return grad_input, grad_weight, None, grad_bias, None, None, None, None, None, None, None, None, None


@functools.wraps(_UPSTREAM_FLCE)
def liger_fused_linear_cross_entropy(
    input: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    bias: torch.Tensor | None = None,
    ce_weight: torch.Tensor | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    lse_square_scale: float = 0.0,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    softcap: float | None = None,
    return_z_loss: bool = False,
    accum_dtype: torch.dtype | None = None,
    use_token_scaling: bool = False,
    return_token_accuracy: bool = False,
    return_predicted_tokens: bool = False,
    chunk_mem_const: int = 1,
    **extra_kwargs,
):
    """Drop-in ``liger_fused_linear_cross_entropy`` routed through :class:`_SyncFreeFusedLinearCrossEntropy` on plain
    CUDA tensors for the standard training path."""
    precomputed_active = extra_kwargs.pop("_precomputed_active", None)
    loss_divisor = extra_kwargs.pop("_loss_divisor", None)
    if _can_use_sync_free_flce(
        input,
        weight,
        target,
        bias,
        ce_weight=ce_weight,
        lse_square_scale=lse_square_scale,
        label_smoothing=label_smoothing,
        reduction=reduction,
        return_z_loss=return_z_loss,
        use_token_scaling=use_token_scaling,
        extra_kwargs=extra_kwargs,
    ):
        hidden = input if torch.is_grad_enabled() else input.detach()
        w = weight if torch.is_grad_enabled() else weight.detach()
        b = bias if (bias is None or torch.is_grad_enabled()) else bias.detach()
        loss, token_accuracy, predicted_tokens = _SyncFreeFusedLinearCrossEntropy.apply(
            hidden,
            w,
            target,
            b,
            ignore_index,
            reduction,
            softcap,
            accum_dtype,
            return_token_accuracy,
            return_predicted_tokens,
            1.0,
            precomputed_active,
            loss_divisor,
        )
        if return_token_accuracy or return_predicted_tokens:
            return CrossEntropyOutput(
                loss=loss, z_loss=None, token_accuracy=token_accuracy, predicted_tokens=predicted_tokens
            )
        return loss
    fallback_kwargs = dict(extra_kwargs)
    if "chunk_mem_const" in _FLCE_APPLICABLE_PARAMS:
        fallback_kwargs["chunk_mem_const"] = chunk_mem_const
    out = _UPSTREAM_FLCE(
        input,
        weight,
        target,
        bias=bias,
        ce_weight=ce_weight,
        ignore_index=ignore_index,
        lse_square_scale=lse_square_scale,
        label_smoothing=label_smoothing,
        reduction=reduction,
        softcap=softcap,
        return_z_loss=return_z_loss,
        accum_dtype=accum_dtype,
        use_token_scaling=use_token_scaling,
        return_token_accuracy=return_token_accuracy,
        return_predicted_tokens=return_predicted_tokens,
        **fallback_kwargs,
    )
    if loss_divisor is not None:
        if isinstance(out, CrossEntropyOutput):
            return CrossEntropyOutput(
                loss=out.loss / loss_divisor,
                z_loss=out.z_loss,
                token_accuracy=out.token_accuracy,
                predicted_tokens=out.predicted_tokens,
            )
        return out / loss_divisor
    return out


_DEFAULT_SYNC_FREE_FLCE = liger_fused_linear_cross_entropy


def _shift_causal_labels(labels: torch.Tensor, ignore_index: int) -> torch.Tensor:
    shift_labels = torch.empty_like(labels)
    if labels.size(-1) > 0:
        shift_labels[..., :-1].copy_(labels[..., 1:])
        shift_labels[..., -1].fill_(ignore_index)
    return shift_labels


@functools.wraps(_UPSTREAM_CAUSAL_LM_LOSS)
def LigerForCausalLMLoss(
    hidden_states,
    lm_head_weight,
    labels,
    hidden_size: int,
    num_items_in_batch: int | torch.Tensor | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    shift_labels: torch.Tensor | None = None,
    final_logit_softcapping: float | None = None,
    return_token_accuracy: bool = False,
    return_predicted_tokens: bool = False,
    **kwargs,
):
    """Sync-free ``LigerForCausalLMLoss`` routing through :func:`liger_fused_linear_cross_entropy`."""
    precomputed_active = kwargs.pop("_precomputed_active", None)
    filtered = {
        k: v
        for k, v in kwargs.items()
        if k in _FLCE_APPLICABLE_PARAMS
        and k not in ("ignore_index", "reduction", "softcap", "return_token_accuracy", "return_predicted_tokens")
    }
    if shift_labels is None:
        shift_labels = _shift_causal_labels(labels, ignore_index)
    flat_hidden = hidden_states.view(-1, hidden_size)
    flat_targets = shift_labels.view(-1).to(flat_hidden.device)
    reduction = "sum" if num_items_in_batch is not None else "mean"
    fold_divisor = (
        num_items_in_batch
        if (
            (isinstance(num_items_in_batch, (int, float)) and num_items_in_batch > 0)
            or (
                torch.is_tensor(num_items_in_batch)
                and num_items_in_batch.ndim == 0
                and not num_items_in_batch.requires_grad
            )
        )
        else None
    )
    result = liger_fused_linear_cross_entropy(
        flat_hidden,
        lm_head_weight,
        flat_targets,
        ignore_index=ignore_index,
        reduction=reduction,
        softcap=final_logit_softcapping,
        return_token_accuracy=return_token_accuracy,
        return_predicted_tokens=return_predicted_tokens,
        _precomputed_active=precomputed_active,
        _loss_divisor=fold_divisor,
        **filtered,
    )
    if num_items_in_batch is not None and fold_divisor is None:
        if isinstance(result, CrossEntropyOutput):
            return CrossEntropyOutput(
                loss=result.loss / num_items_in_batch,
                z_loss=result.z_loss,
                token_accuracy=result.token_accuracy,
                predicted_tokens=result.predicted_tokens,
            )
        return result / num_items_in_batch
    return result


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if (
        weight is None
        and label_smoothing == 0.0
        and reduction in ("sum", "mean", "none")
        and target.is_cuda
        and type(input) is torch.Tensor
        and input.dim() == 2
        and target.dim() == 1
        and target.dtype in (torch.int64, torch.int32)
        and input.size(0) > 0
    ):
        logits = input if torch.is_grad_enabled() else input.detach()
        return _SyncFreeLigerCrossEntropy.apply(logits, target, ignore_index, reduction)
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)

# Upstream Liger causal-LM forwards reach FLCE through ``liger_loss_utils.F.liger_fused_linear_cross_entropy``, so
# overriding ``F`` there routes delegating and upstream families through the sync-free FLCE without rebinding
# ``liger_kernel.transformers.functional``.
_LIGER_LOSS_UTILS_F = _AttributeOverride(
    liger_functional, liger_fused_linear_cross_entropy=liger_fused_linear_cross_entropy
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def patch_liger_fused_linear_cross_entropy() -> None:
    """Route upstream ``liger_kernel.transformers.model.loss_utils``'s FLCE through the sync-free wrapper.
    Idempotent."""
    liger_loss_utils.F = _LIGER_LOSS_UTILS_F


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    # PEFT wrappers (LoRA or modules_to_save) on lm_head cannot be bypassed through raw lm_head.weight without
    # crashing or dropping the adapter delta; fall back to the unfused head path.
    if skip_logits and (
        not isinstance(model.lm_head, nn.Linear) or type(model.lm_head).forward is not nn.Linear.forward
    ):
        skip_logits = False
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _fused_transform_causal_lm_loss(
    model: nn.Module, transform: HeadTransform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused linear cross-entropy for a head with ``softcap`` or ``vocab_size`` truncation via
    :func:`fused_head_ce_sum` on CUDA (or chunked torch logits on CPU)."""
    if transform.logit_scale is not None and getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy folds logit_scale onto the hidden states, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    ignore_index = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
    if shift_labels is None:
        shift_labels = torch.empty_like(labels)
        if labels.shape[-1] > 1:
            shift_labels[..., :-1].copy_(labels[..., 1:])
        if labels.shape[-1] > 0:
            shift_labels[..., -1].fill_(ignore_index)
    else:
        shift_labels = shift_labels.contiguous()

    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_targets = shift_labels.reshape(-1).to(flat_hidden.device)
    num_items_in_batch = kwargs.get("num_items_in_batch")
    return_token_accuracy = bool(kwargs.get("return_token_accuracy", False))
    frozen_head = (not torch.is_grad_enabled()) or (
        not model.lm_head.weight.requires_grad and (model.lm_head.bias is None or not model.lm_head.bias.requires_grad)
    )

    if flat_hidden.is_cuda and flat_targets.numel() > 0:
        reduction = "sum" if num_items_in_batch is not None else "mean"
        weight, bias = transform.kept_rows(model.lm_head.weight, model.lm_head.bias)
        if frozen_head:
            weight, bias = weight.detach(), None if bias is None else bias.detach()
        scaled_hidden = transform.scale_hidden(flat_hidden)
        if liger_fused_linear_cross_entropy is _DEFAULT_SYNC_FREE_FLCE and _can_use_sync_free_flce(
            scaled_hidden, weight, flat_targets, bias, reduction=reduction
        ):
            hidden_in = scaled_hidden if torch.is_grad_enabled() else scaled_hidden.detach()
            w_in = weight if torch.is_grad_enabled() else weight.detach()
            b_in = bias if (bias is None or torch.is_grad_enabled()) else bias.detach()
            loss, token_accuracy, _ = _SyncFreeFusedLinearCrossEntropy.apply(
                hidden_in,
                w_in,
                flat_targets,
                b_in,
                ignore_index,
                reduction,
                transform.softcap,
                torch.float32,
                return_token_accuracy,
                False,
                1.0 if transform.logit_scale is None else float(transform.logit_scale),
                None,
                None,
            )
            if num_items_in_batch is not None:
                denom = (
                    num_items_in_batch.to(device=loss.device, dtype=loss.dtype)
                    if torch.is_tensor(num_items_in_batch)
                    else float(num_items_in_batch)
                )
                loss = loss / denom
            return loss, token_accuracy
        loss_sum, predicted_tokens = fused_head_ce_sum(
            model.lm_head,
            transform,
            flat_hidden,
            flat_targets,
            frozen_head=frozen_head,
            ignore_index=ignore_index,
            return_predicted_tokens=return_token_accuracy,
        )
    else:
        weight, bias = transform.kept_rows(model.lm_head.weight, model.lm_head.bias)
        if frozen_head:
            weight, bias = weight.detach(), None if bias is None else bias.detach()
        logits = F.linear(transform.scale_hidden(flat_hidden), weight, bias)
        logits = transform.scale_logits(logits.float())
        loss_sum = F.cross_entropy(logits, flat_targets, ignore_index=ignore_index, reduction="sum")
        predicted_tokens = logits.detach().argmax(dim=-1) if return_token_accuracy else None

    valid_count: torch.Tensor | None = None
    valid_mask: torch.Tensor | None = None
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
            if torch.is_tensor(num_items_in_batch)
            else float(num_items_in_batch)
        )
        loss = loss_sum / denom
    else:
        valid_mask = flat_targets != ignore_index
        valid_count = valid_mask.sum()
        loss = torch.where(
            valid_count > 0, loss_sum / valid_count.clamp(min=1).to(dtype=loss_sum.dtype), loss_sum * 0.0
        )

    token_accuracy = None
    if return_token_accuracy and predicted_tokens is not None:
        if valid_mask is None:
            valid_mask = flat_targets != ignore_index
            valid_count = valid_mask.sum()
        correct = ((predicted_tokens == flat_targets) & valid_mask).sum()
        token_accuracy = torch.where(
            valid_count > 0,
            correct.to(torch.float32) / valid_count.clamp(min=1).to(torch.float32),
            torch.zeros((), device=loss_sum.device, dtype=torch.float32),
        )
    return loss, token_accuracy


def _fused_causal_lm_loss(
    model: nn.Module, transform: HeadTransform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, applying ``transform``."""
    if transform.softcap is not None or transform.vocab_size is not None:
        return _fused_transform_causal_lm_loss(model, transform, hidden_states, labels, shift_labels, kwargs)
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=model.lm_head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform, including softcap and vocabulary truncation via
    :func:`fused_head_ce_sum`. ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add
    that term to the objective. ``fp32_logits`` casts the logits of a forward that returns them before softcap, as the
    family's own head does."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        # Pop all loss-only kwargs before self.model() so keys like use_token_scaling do not leak into attention
        # layers and defeat direct FlashAttention dispatch.
        loss_only = {k: kwargs.pop(k) for k in _LCE_LOSS_ONLY_KWARGS if k in kwargs}

        # Overlap active-row label compaction on a side stream ahead of self.model() so it finishes behind the
        # decoder layers with zero pre-model stream drain or post-model sync stall.
        if (
            skip_logits
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
            and transform.softcap is None
            and transform.vocab_size is None
            and (labels is not None or shift_labels is not None)
        ):
            ignore_index = loss_only.get("ignore_index", LABEL_IGNORE_INDEX)
            if shift_labels is None:
                shift_labels = _shift_causal_labels(labels, ignore_index)
            if shift_labels.is_cuda and not torch.compiler.is_compiling():
                if (
                    shift_labels.numel() >= _FLCE_COMPACT_MIN_ROWS
                    and torch.cuda.get_sync_debug_mode() == 0
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    precompacted = _launch_async_label_compaction(shift_labels, ignore_index)
                    if precompacted is not None:
                        loss_only["_precomputed_active"] = precompacted
                if (
                    attention_mask is not None
                    and torch.is_tensor(attention_mask)
                    and attention_mask.device.type == "cuda"
                    and torch.cuda.get_sync_debug_mode() == 0
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    side = _get_compact_stream(attention_mask.device)
                    side.wait_stream(torch.cuda.current_stream(attention_mask.device))
                    start_async_flash_mask_check(attention_mask, side)

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        loss_kwargs = {**kwargs, **loss_only}
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, loss_kwargs
            )
        else:
            if fp32_logits:
                logits = self.lm_head(transform.scale_hidden(kept_hidden_states))
                if transform.vocab_size is not None:
                    logits = logits[..., : transform.vocab_size]
                logits = transform.scale_logits(logits.float())
            else:
                logits = transform.project(self.lm_head, kept_hidden_states)
            if labels is not None or shift_labels is not None:
                unfused_loss_kwargs = {k: v for k, v in loss_kwargs.items() if k != "return_token_accuracy"}
                loss = self.loss_function(
                    logits=logits,
                    labels=labels,
                    shift_labels=shift_labels,
                    vocab_size=logits.shape[-1],
                    **unfused_loss_kwargs,
                )

        output_kwargs = {
            "loss": loss,
            "aux_loss": None,
            "logits": logits,
            "cache": getattr(outputs, cache_name),
            "hidden_states": outputs.hidden_states,
            "attentions": outputs.attentions,
            "router_logits": getattr(outputs, "router_logits", None),
        }
        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        if not hasattr(outputs, "image_outputs"):
            return LigerMoeCausalLMOutputWithPast(token_accuracy=token_accuracy, **output_kwargs)
        result = LigerMoeCausalLMOutputWithPast(token_accuracy=token_accuracy, **output_kwargs)
        result.image_outputs = outputs.image_outputs
        return result

    return lce_forward


def build_wrapper_lce_forward(
    orig_forward: Callable,
    router_aux_loss_in_head: bool = False,
    fp32_logits: bool = False,
) -> Callable:
    """Wrap :func:`build_lce_forward` while keeping ``orig_forward``'s parameters (such as ``pixel_values`` and
    ``image_sizes``) plus ``skip_logits`` in ``inspect.signature`` and preserving this module on ``__module__``."""
    orig_sig = inspect.signature(orig_forward)
    lce_forward = build_lce_forward(router_aux_loss_in_head, fp32_logits)
    params = list(orig_sig.parameters.values())
    if "skip_logits" not in orig_sig.parameters:
        skip_param = inspect.Parameter("skip_logits", inspect.Parameter.KEYWORD_ONLY, default=None)
        if params and params[-1].kind is inspect.Parameter.VAR_KEYWORD:
            params.insert(-1, skip_param)
        else:
            params.append(skip_param)
    wrapper_sig = orig_sig.replace(parameters=params)
    has_pos_only = any(p.kind is inspect.Parameter.POSITIONAL_ONLY for p in orig_sig.parameters.values())
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in orig_sig.parameters.values())
    valid_kw_names = frozenset(
        name
        for name, p in orig_sig.parameters.items()
        if name not in ("self", "skip_logits")
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )
    required_kw_names = tuple(
        name
        for name, p in orig_sig.parameters.items()
        if name not in ("self", "skip_logits")
        and p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )
    non_none_defaults = tuple(
        (name, p.default)
        for name, p in orig_sig.parameters.items()
        if name not in ("self", "skip_logits")
        and p.default is not inspect.Parameter.empty
        and p.default is not None
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )

    @takes_legacy_cache_names
    def wrapper_lce_forward(self, *args, **kwargs):
        skip_logits = kwargs.pop("skip_logits", None)
        if (
            not args
            and not has_pos_only
            and (has_var_kw or kwargs.keys() <= valid_kw_names)
            and (not required_kw_names or all(k in kwargs for k in required_kw_names))
        ):
            for name, default in non_none_defaults:
                if name not in kwargs:
                    kwargs[name] = default
            return lce_forward(self, skip_logits=skip_logits, **kwargs)
        bound = orig_sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        call_kwargs = {}
        for name, value in bound.arguments.items():
            if name == "self":
                continue
            if orig_sig.parameters[name].kind is inspect.Parameter.VAR_KEYWORD:
                call_kwargs.update(value)
            else:
                call_kwargs[name] = value
        return lce_forward(self, skip_logits=skip_logits, **call_kwargs)

    wrapper_lce_forward.__signature__ = wrapper_sig
    return wrapper_lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_predicted_tokens: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored, or ``None`` when ``return_predicted_tokens=False``), through Liger's
    fused linear cross-entropy: a loop over row chunks, each a head GEMM and a Triton cross-entropy kernel that writes
    the gradients in the forward, so no ``[N, V]`` logits plane exists. A logit scale needs a bias-free head; the
    softcap runs in the cross-entropy kernel. ``frozen_head`` leaves the head out of the graph, as Liger keys the weight
    gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    scaled_hidden = transform.scale_hidden(hidden)
    if liger_fused_linear_cross_entropy is _DEFAULT_SYNC_FREE_FLCE and _can_use_sync_free_flce(
        scaled_hidden, weight, targets, bias, reduction="sum"
    ):
        hidden_in = scaled_hidden if torch.is_grad_enabled() else scaled_hidden.detach()
        w_in = weight if torch.is_grad_enabled() else weight.detach()
        b_in = bias if (bias is None or torch.is_grad_enabled()) else bias.detach()
        loss, _, predicted_tokens = _SyncFreeFusedLinearCrossEntropy.apply(
            hidden_in,
            w_in,
            targets,
            b_in,
            ignore_index,
            "sum",
            transform.softcap,
            torch.float32,
            False,
            return_predicted_tokens,
            1.0 if transform.logit_scale is None else float(transform.logit_scale),
            None,
            None,
        )
        return loss, predicted_tokens
    fused_hidden = scaled_hidden * transform.logit_scale if transform.logit_scale is not None else scaled_hidden
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=ignore_index,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=return_predicted_tokens,
    )
    if isinstance(result, CrossEntropyOutput):
        return result.loss, result.predicted_tokens
    return result, None


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head, return_predicted_tokens=False)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
