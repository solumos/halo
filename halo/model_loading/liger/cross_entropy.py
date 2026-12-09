"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import contextlib
import functools
import inspect
import math
import os
import threading
import weakref
from collections.abc import Callable, Iterator
from types import MethodType
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint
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
from torch.autograd.function import once_differentiable
from transformers.loss import loss_utils
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_spark import modeling_muse_spark

from halo.env import uses_ep_async_dw
from halo.hardware import is_cuda_stream_capturing, read_cuda_memory_watermarks
from halo.kernels.grouped_mm import (
    clear_tied_embed_sync_armed,
    consume_tied_embed_sync_armed,
    get_lm_head_overlap_stream,
    record_ep_async_dw_event,
    sync_ep_async_dw_events,
    sync_ep_overlap_stream_on_backward_exit,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.kernels.lowp.frozen_bank import evict_persistent_for_headroom
from halo.kernels.muse_glimmer import fused_scale_softcap, scatter_active_rows
from halo.kernels.selective_log_softmax import (
    build_compact_logits,
    build_deferred_softcap_logits,
    build_selective_log_softmax_warmup_units,
    deferred_head_linear,
    is_compact_full_logits_enabled,
    register_zero_padded_logits,
    uses_fused_selective_log_softmax,
)
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch
from halo.models.attention.backend_setup import (
    USES_UNPAD_STATS_ATTR,
    WHOLE_BACKBONE_UNPAD_MAX_KEEP_RATIO,
    WHOLE_BACKBONE_UNPAD_MIN_TOKENS,
    ensure_flash_mask_memo,
    has_only_unpad_safe_subtree_hooks,
    resolve_flash_mask_check,
    scatter_unpad_hidden,
    scoped_unpad_logits_to_keep,
    start_async_flash_mask_check,
    start_async_unpad_stats_check,
)
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    scoped_mask_probe,
    scoped_text_only_input_ids,
)
from halo.models.attention.layout import TP_OUTPUT_SHARD_SIZE_ATTR
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.families.muse_glimmer import uses_muse_glimmer_kernels
from halo.models.families.muse_spark import uses_muse_spark_kernels
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kernel_warmups import (
    current_warmup_hints,
    register_kernel_warmup_units,
    rotate_units_for_local_rank,
)
from halo.models.moe.config_fields import has_routed_experts
from halo.models.mtp.head import find_mtp_head
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_UPSTREAM_MUSE_GLIMMER_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward
_UPSTREAM_MUSE_SPARK_FORWARD = modeling_muse_spark.MuseSparkForConditionalGeneration.forward
_TORCH_CROSS_ENTROPY = F.cross_entropy
# Transient logits budget for sync-free FLCE: bounded <= 512 MiB by default (1/2/5 GiB on >=120 GiB GPUs with
# >=3/8/12 GiB free and 8 GiB on >=220 GiB GPUs with >=20 GiB free when training lm_head; 1/2/4/8 GiB with
# >=3/6/12/24 GiB free when lm_head is frozen under LoRA), stepped down to 256/128 MiB under tight memory.
_FLCE_LOGITS_BUDGET_BYTES = 512 * 1024 * 1024
_FLCE_LOW_VRAM_BUDGET_BYTES = 256 * 1024 * 1024
_FLCE_TIGHT_VRAM_BUDGET_BYTES = 128 * 1024 * 1024
_FLCE_LOW_VRAM_MIN_FREE_BYTES = 1536 * 1024 * 1024
_FLCE_TIGHT_VRAM_MIN_FREE_BYTES = 768 * 1024 * 1024
_FLCE_FROZEN_HEAD_LOGITS_BUDGET_BYTES = 1024 * 1024 * 1024
_FLCE_FROZEN_HEAD_MIN_FREE_BYTES = 3 * 1024 * 1024 * 1024
_FLCE_FROZEN_HEAD_LARGE_BUDGET_BYTES = 2 * 1024 * 1024 * 1024
_FLCE_FROZEN_HEAD_LARGE_MIN_FREE_BYTES = 6 * 1024 * 1024 * 1024
_FLCE_FROZEN_HEAD_XL_BUDGET_BYTES = 4 * 1024 * 1024 * 1024
_FLCE_FROZEN_HEAD_XL_MIN_FREE_BYTES = 12 * 1024 * 1024 * 1024
_FLCE_FROZEN_HEAD_XXL_BUDGET_BYTES = 8 * 1024 * 1024 * 1024
_FLCE_FROZEN_HEAD_XXL_MIN_FREE_BYTES = 24 * 1024 * 1024 * 1024
_FLCE_LARGE_VRAM_LOGITS_BUDGET_BYTES = 1024 * 1024 * 1024
_FLCE_XL_VRAM_LOGITS_BUDGET_BYTES = 2048 * 1024 * 1024
_FLCE_XXL_VRAM_LOGITS_BUDGET_BYTES = 5 * 1024 * 1024 * 1024
_FLCE_MAX_VRAM_LOGITS_BUDGET_BYTES = 8 * 1024 * 1024 * 1024
_FLCE_TRAINED_LARGE_VRAM_THRESHOLD_BYTES = 120 * 1024**3
_FLCE_TRAINED_MAX_VRAM_THRESHOLD_BYTES = 220 * 1024**3
_FLCE_TRAINED_LARGE_MIN_FREE_BYTES = 3 * 1024 * 1024 * 1024
_FLCE_TRAINED_XL_MIN_FREE_BYTES = 8 * 1024 * 1024 * 1024
_FLCE_TRAINED_XXL_MIN_FREE_BYTES = 12 * 1024 * 1024 * 1024
_FLCE_TRAINED_MAX_MIN_FREE_BYTES = 20 * 1024 * 1024 * 1024
_FLCE_APPLICABLE_PARAMS = frozenset(inspect.signature(_UPSTREAM_FLCE).parameters)
_SCALE_BLOCK_SIZE = 4096
_SCALE_COLS_PER_CTA = 16384
# 8192 cols / 256 threads (num_warps=8) = 32 elems/thread for 2-pass CE; single-pass writes gradients in Pass 1 and
# drops to 2048 cols / 256 threads (8 elems/thread) to maximize SM occupancy (0.90 ms vs 1.00 ms at 4096 on H200).
_SOFTCAP_CE_BLOCK_SIZE = 8192
_SOFTCAP_CE_SINGLE_PASS_BLOCK_SIZE = 2048
_VOCAB_ALIGN = 64
_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)
# Compact ignore_index rows only on large-vocab CUDA workloads where skipping >=10% of rows dwarfs 1 nonzero sync.
# Trained-head softcap models skip compaction at <=2048 rows to avoid multi-rank event-sync skew on short batches.
_COMPACT_MIN_ROWS = 256
_TRAINED_SOFTCAP_COMPACT_MIN_ROWS = 2049
_FLCE_COMPACT_MIN_ROWS = _COMPACT_MIN_ROWS
_COMPACT_MIN_LOGITS = 32_000_000
_COMPACT_MAX_KEEP_RATIO = 0.90
_FULL_LOGITS_COMPACT_MAX_KEEP_RATIO = 0.85
_TP_DIRECT_LOGITS_BUDGET_BYTES = 1024 * 1024 * 1024
_TP_CHUNK_LOGITS_BUDGET_BYTES = 256 * 1024 * 1024
_DEFAULT_TP_CHUNK_LOGITS_BUDGET_BYTES = _TP_CHUNK_LOGITS_BUDGET_BYTES
# Cap VP logits storage strictly below 2^31 elements so 32-bit cuBLAS/Triton element counts never overflow.
_VP_MAX_LOGITS_ELEMS = (1 << 31) - 1024
_FLCE_WORK_ROWS_ALIGN = 64
_COMPACT_SCATTER_BLOCK = 1024
_COMPACT_RING_SIZE = 4
_UPSTREAM_LCE_HOIST_ATTR = "_halo_upstream_lce_hoist"

# Single-step handoff from an upstream Liger ``lce_forward`` pre-forward hoist into ``liger_fused_linear_cross_entropy``,
# keyed on ``(data_ptr, numel, device)`` and cleared in ``finally`` so a stale entry can never match another tensor.
_stashed_precomputed_active: tuple[int, int, torch.device, object, int | None] | None = None
_compact_lock = threading.Lock()
_compact_streams: dict[int, torch.cuda.Stream] = {}
_compact_host_rings: dict[int, list[tuple[torch.Tensor, torch.cuda.Event, bool]]] = {}
_compact_ring_cursor: dict[int, int] = {}
_mask_probe_rings: dict[int, list[tuple[torch.Tensor, torch.cuda.Event, bool]]] = {}
_mask_probe_cursor: dict[int, int] = {}
_flce_budget_cache: dict[tuple, tuple[int, int, int]] = {}
_flce_budget_probe_count: dict[tuple, int] = {}
_async_lm_head_dw_tls = threading.local()


def _ensure_root_fsdp_lm_head_dw_sync(model: nn.Module, weight: torch.Tensor) -> bool:
    """Verify ``weight`` is owned by ``model``'s root FSDP2 group and wrap ``post_backward`` once before reduce-scatter.
    Returns ``True`` when safe to overlap ``dW_lm_head``, ``False`` under DDP, inner PeftModel, or child-sharded head."""
    get_state = getattr(model, "_get_fsdp_state", None)
    if not callable(get_state):
        return not (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        )
    state = get_state()
    group = getattr(state, "_fsdp_param_group", None)
    if group is None:
        return False
    if not any(getattr(fp, "_unsharded_param", None) is weight for fp in getattr(group, "fsdp_params", ())):
        return False
    if not getattr(group, "_halo_lm_head_dw_sync", False):
        orig_post_backward = group.post_backward

        @functools.wraps(orig_post_backward)
        def _synced_post_backward(*args, **kwargs):
            sync_ep_async_dw_events(group.device)
            return orig_post_backward(*args, **kwargs)

        group.post_backward = _synced_post_backward
        group._halo_lm_head_dw_sync = True
    return True


def _allow_model_async_lm_head_dw(model: nn.Module | None, weight: torch.Tensor) -> bool:
    if model is None or not weight.is_cuda or not uses_ep_async_dw():
        return False
    if not _ensure_root_fsdp_lm_head_dw_sync(model, weight):
        return False
    base = base_transformers_model(model)
    if find_mtp_head(model) is not None or (base is not model and find_mtp_head(base) is not None):
        return False
    get_emb = getattr(base, "get_input_embeddings", None)
    embed = get_emb() if callable(get_emb) else None
    is_tied = getattr(embed, "weight", None) is weight
    tied_armed = consume_tied_embed_sync_armed(weight.get_device(), weight)
    return (not is_tied) or tied_armed


@contextlib.contextmanager
def _async_lm_head_dw_scope(model: nn.Module) -> Iterator[None]:
    prev = getattr(_async_lm_head_dw_tls, "model_ref", None)
    _async_lm_head_dw_tls.model_ref = weakref.ref(model)
    try:
        yield
    finally:
        _async_lm_head_dw_tls.model_ref = prev
        clear_tied_embed_sync_armed()


_ASYNC_MASK_PROBE_IMPLS = frozenset({INKLING2_RELATIVE_FLEX, SDPA_FLEX_SLIDING})


def _uses_async_mask_probe(model: nn.Module) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    text_cfg = getattr(cfg, "text_config", cfg)
    return (
        getattr(text_cfg, "_attn_implementation", None) in _ASYNC_MASK_PROBE_IMPLS
        or getattr(cfg, "_attn_implementation", None) in _ASYNC_MASK_PROBE_IMPLS
    )


class _PrecompactedLabels(NamedTuple):
    target_flat: torch.Tensor
    valid_idx_buf: torch.Tensor
    row_to_compact_buf: torch.Tensor
    n_valid_host: torch.Tensor
    done_event: torch.cuda.Event
    n_rows: int
    ignore_index: int
    device: torch.device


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


def _launch_async_mask_probe(
    attention_mask: torch.Tensor | None, position_ids: torch.Tensor | None = None
) -> tuple[int, int, int, int, torch.Tensor, torch.cuda.Event] | None:
    """Overlap ``(attention_mask == 1).all()`` (and optional ``position_ids`` restart check) D2H readback on the
    compaction side stream ahead of ``embed_tokens``."""
    if (
        not isinstance(attention_mask, torch.Tensor)
        or attention_mask.ndim != 2
        or not attention_mask.is_cuda
        or attention_mask.is_inference()
        or torch.is_inference_mode_enabled()
    ):
        return None
    device = attention_mask.device
    dev = device.index if device.index is not None else torch.cuda.current_device()
    with _compact_lock:
        side = _compact_streams.get(dev)
        if side is None:
            side = torch.cuda.Stream(device=device)
            _compact_streams[dev] = side
        ring = _mask_probe_rings.get(dev)
        if ring is None:
            ring = [
                (torch.empty((2,), dtype=torch.bool, pin_memory=True), torch.cuda.Event(), False)
                for _ in range(_COMPACT_RING_SIZE)
            ]
            _mask_probe_rings[dev] = ring
        cursor = _mask_probe_cursor.get(dev, 0)
        _mask_probe_cursor[dev] = (cursor + 1) % _COMPACT_RING_SIZE
        host_slot, done_event, was_recorded = ring[cursor]
    if was_recorded:
        done_event.synchronize()
    probe_pos = (
        isinstance(position_ids, torch.Tensor)
        and position_ids.is_cuda
        and position_ids.device == device
        and position_ids.ndim >= 2
        and position_ids.shape[-1] > 1
        and not position_ids.is_inference()
    )
    current = torch.cuda.current_stream(device)
    side.wait_stream(current)
    attention_mask.record_stream(side)
    if probe_pos:
        position_ids.record_stream(side)
    with torch.cuda.stream(side):
        if probe_pos:
            packed = torch.stack(((attention_mask == 1).all(), (position_ids[..., 1:] == 0).any()))
            host_slot.copy_(packed, non_blocking=True)
        else:
            host_slot[:1].copy_((attention_mask == 1).all().unsqueeze(0), non_blocking=True)
        done_event.record(side)
    with _compact_lock:
        ring[cursor] = (host_slot, done_event, True)
    pos_id = id(position_ids) if probe_pos else 0
    pos_ver = position_ids._version if probe_pos else 0
    return id(attention_mask), attention_mask._version, pos_id, pos_ver, host_slot, done_event


def _launch_async_label_compaction(shift_labels: torch.Tensor, ignore_index: int) -> _PrecompactedLabels:
    """Overlap active-row index compaction, reverse row map, and pinned D2H count readback on a side CUDA stream."""
    target_flat = shift_labels.reshape(-1)
    n_rows = target_flat.numel()
    device = target_flat.device
    dev = device.index if device.index is not None else torch.cuda.current_device()
    use_i32 = n_rows <= 2_000_000_000
    idx_dtype = torch.int32 if use_i32 else torch.int64
    with _compact_lock:
        side = _compact_streams.get(dev)
        if side is None:
            side = torch.cuda.Stream(device=device)
            _compact_streams[dev] = side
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
    # Ensure any prior step's D2H copy into this pinned slot completed before overwriting it.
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
def _fast_tanh(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [x.to(tl.float32)], dtype=tl.float32, is_pure=True, pack=1
    )


@functools.cache
def _device_total_memory(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).total_memory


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


def _resolve_row_scale_tile(n_cols: int) -> tuple[int, int, int, bool]:
    """Return ``(cols_per_cta, block_size, num_warps, even_cols)`` with 128-bit vectorization and zero dead tail lanes
    on non-power-of-two widths like ``H=4608`` (``9 * 512``)."""
    if n_cols > _SCALE_COLS_PER_CTA:
        return (
            _SCALE_COLS_PER_CTA,
            _SCALE_BLOCK_SIZE,
            _mul_num_warps(_SCALE_BLOCK_SIZE),
            (n_cols % _SCALE_BLOCK_SIZE) == 0,
        )
    if n_cols >= 1024 and (n_cols % 1024) == 0:
        return _SCALE_COLS_PER_CTA, 1024, 4, True
    if n_cols >= 512 and (n_cols % 512) == 0:
        return _SCALE_COLS_PER_CTA, 512, 2, True
    if n_cols >= 1024 and (n_cols % 256) == 0:
        return _SCALE_COLS_PER_CTA, 1024, 4, False
    if n_cols >= 256 and (n_cols % 256) == 0:
        return _SCALE_COLS_PER_CTA, 256, 1, True
    block_size = min(1024, triton.next_power_of_2(max(n_cols, 16)))
    return _SCALE_COLS_PER_CTA, block_size, (4 if block_size >= 1024 else 2), (n_cols % block_size) == 0


@triton.jit(do_not_specialize=["target_stride", "ignore_index"])
def _scale_rows_skip_ignored_kernel(
    x_ptr,
    x_stride,
    target_ptr,
    target_stride,
    scale_ptr,
    row_scale_ptr,
    n_cols,
    ignore_index,
    HAS_ROW_SCALE: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    COLS_PER_CTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Scale each 2-D row by a 0-D fp32 scalar (and optional per-row fp32 factor), skipping rows whose target is
    ``ignore_index`` (already zeroed by forward) whenever ``scale`` is finite and non-negative."""
    row = tl.program_id(0).to(tl.int64)
    scale = tl.load(scale_ptr).to(tl.float32)
    if not HAS_ROW_SCALE and scale == 1.0:
        return
    is_ignored = tl.load(target_ptr + row * target_stride) == ignore_index
    is_finite_nonneg = ((scale - scale) == 0.0) & (scale >= 0.0)
    if is_ignored & is_finite_nonneg:
        return
    if HAS_ROW_SCALE:
        row_scale = scale * tl.load(row_scale_ptr + row, mask=~is_ignored, other=1.0).to(tl.float32)
    else:
        row_scale = scale
    col_base = tl.program_id(1) * COLS_PER_CTA
    col_end = tl.minimum(col_base + COLS_PER_CTA, n_cols)
    row_ptr = x_ptr + row * x_stride
    if EVEN_COLS:
        for col_start in range(col_base, col_end, BLOCK_SIZE):
            cols = col_start + tl.arange(0, BLOCK_SIZE)
            val = tl.load(row_ptr + cols, eviction_policy="evict_first")
            tl.store(row_ptr + cols, (val.to(tl.float32) * row_scale).to(val.dtype), eviction_policy="evict_first")
    else:
        for col_start in range(col_base, col_end, BLOCK_SIZE):
            cols = col_start + tl.arange(0, BLOCK_SIZE)
            mask = cols < col_end
            val = tl.load(row_ptr + cols, mask=mask, eviction_policy="evict_first")
            tl.store(
                row_ptr + cols,
                (val.to(tl.float32) * row_scale).to(val.dtype),
                mask=mask,
                eviction_policy="evict_first",
            )


@triton.jit(do_not_specialize=["n_elements"])
def _scale_flat_kernel(
    x_ptr,
    scale_ptr,
    n_elements,
    ELEMS_PER_CTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Coalesced 1-D in-place scaling by a 0-D fp32 scalar with zero masked tail lanes across hidden dims."""
    scale = tl.load(scale_ptr).to(tl.float32)
    if scale == 1.0:
        return
    base = tl.program_id(0).to(tl.int64) * ELEMS_PER_CTA
    if base + ELEMS_PER_CTA <= n_elements:
        for i in tl.static_range(ELEMS_PER_CTA // BLOCK_SIZE):
            offs = base + i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            val = tl.load(x_ptr + offs, eviction_policy="evict_first")
            tl.store(x_ptr + offs, (val.to(tl.float32) * scale).to(val.dtype), eviction_policy="evict_first")
        return
    end = tl.minimum(base + ELEMS_PER_CTA, n_elements)
    for start in range(base, end, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        val = tl.load(x_ptr + offs, mask=mask, eviction_policy="evict_first")
        tl.store(x_ptr + offs, (val.to(tl.float32) * scale).to(val.dtype), mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elements"])
def _fill_zero_or_nan_kernel(
    x_ptr,
    scale_ptr,
    n_elements,
    ELEMS_PER_CTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fill a contiguous buffer with ``scale - scale`` (0 for finite ``scale``, NaN for NaN/Inf) without host syncs."""
    scale = tl.load(scale_ptr).to(tl.float32)
    fill_vec = (tl.zeros((BLOCK_SIZE,), dtype=tl.float32) + (scale - scale)).to(x_ptr.dtype.element_ty)
    base = tl.program_id(0).to(tl.int64) * ELEMS_PER_CTA
    if base + ELEMS_PER_CTA <= n_elements:
        for i in tl.static_range(ELEMS_PER_CTA // BLOCK_SIZE):
            offs = base + i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            tl.store(x_ptr + offs, fill_vec, eviction_policy="evict_first")
        return
    end = tl.minimum(base + ELEMS_PER_CTA, n_elements)
    for start in range(base, end, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        tl.store(x_ptr + offs, fill_vec, mask=offs < end, eviction_policy="evict_first")


@triton.jit
def _scatter_or_zero_rows_kernel(
    src_ptr,
    src_stride,
    dst_ptr,
    dst_stride,
    row_to_compact_ptr,
    scale_ptr,
    row_scale_ptr,
    n_cols,
    HAS_ROW_SCALE: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    COLS_PER_CTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Write every full destination row once in a single coalesced pass: ignored rows (``compact_idx < 0``) receive
    ``scale - scale`` (0 for finite, NaN for NaN/Inf), active rows receive scaled compacted gradients."""
    row = tl.program_id(0).to(tl.int64)
    compact_idx = tl.load(row_to_compact_ptr + row).to(tl.int64)
    scale = tl.load(scale_ptr).to(tl.float32)
    col_base = tl.program_id(1) * COLS_PER_CTA
    col_end = tl.minimum(col_base + COLS_PER_CTA, n_cols)
    dst_row_ptr = dst_ptr + row * dst_stride

    if compact_idx < 0:
        fill_vec = (tl.zeros((BLOCK_SIZE,), dtype=tl.float32) + (scale - scale)).to(dst_ptr.dtype.element_ty)
        if EVEN_COLS:
            for col_start in range(col_base, col_end, BLOCK_SIZE):
                tl.store(dst_row_ptr + col_start + tl.arange(0, BLOCK_SIZE), fill_vec, eviction_policy="evict_first")
        else:
            for col_start in range(col_base, col_end, BLOCK_SIZE):
                cols = col_start + tl.arange(0, BLOCK_SIZE)
                tl.store(dst_row_ptr + cols, fill_vec, mask=cols < col_end, eviction_policy="evict_first")
        return

    src_row_ptr = src_ptr + compact_idx * src_stride
    if not HAS_ROW_SCALE and scale == 1.0:
        if EVEN_COLS:
            for col_start in range(col_base, col_end, BLOCK_SIZE):
                cols = col_start + tl.arange(0, BLOCK_SIZE)
                val = tl.load(src_row_ptr + cols, eviction_policy="evict_first")
                tl.store(dst_row_ptr + cols, val.to(dst_ptr.dtype.element_ty), eviction_policy="evict_first")
        else:
            for col_start in range(col_base, col_end, BLOCK_SIZE):
                cols = col_start + tl.arange(0, BLOCK_SIZE)
                mask = cols < col_end
                val = tl.load(src_row_ptr + cols, mask=mask, eviction_policy="evict_first")
                tl.store(
                    dst_row_ptr + cols, val.to(dst_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first"
                )
        return

    row_scale = scale * tl.load(row_scale_ptr + compact_idx).to(tl.float32) if HAS_ROW_SCALE else scale
    if EVEN_COLS:
        for col_start in range(col_base, col_end, BLOCK_SIZE):
            cols = col_start + tl.arange(0, BLOCK_SIZE)
            val = tl.load(src_row_ptr + cols, eviction_policy="evict_first")
            tl.store(
                dst_row_ptr + cols,
                (val.to(tl.float32) * row_scale).to(dst_ptr.dtype.element_ty),
                eviction_policy="evict_first",
            )
    else:
        for col_start in range(col_base, col_end, BLOCK_SIZE):
            cols = col_start + tl.arange(0, BLOCK_SIZE)
            mask = cols < col_end
            val = tl.load(src_row_ptr + cols, mask=mask, eviction_policy="evict_first")
            tl.store(
                dst_row_ptr + cols,
                (val.to(tl.float32) * row_scale).to(dst_ptr.dtype.element_ty),
                mask=mask,
                eviction_policy="evict_first",
            )


@triton.jit(do_not_specialize=["target_stride", "ignore_index"])
def _finish_single_pass_grad_input_kernel(
    grad_ptr,
    grad_stride,
    w_ptr,
    w_stride,
    target_ptr,
    target_stride,
    inv_d_ptr,
    dy_coeff_ptr,
    n_cols,
    ignore_index,
    NO_IGNORE: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    COLS_PER_CTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Combine ``(U @ W) * inv_d + dy_coeff * W[y]`` in FP32 per active row, eliminating BF16 quantization of ``-d``
    on column ``y`` while ``W`` is unsharded in forward."""
    row = tl.program_id(0).to(tl.int64)
    y_raw = tl.load(target_ptr + row * target_stride).to(tl.int64)
    if (not NO_IGNORE) and (y_raw == ignore_index):
        return
    inv_d = tl.load(inv_d_ptr + row).to(tl.float32)
    dy_c = tl.load(dy_coeff_ptr + row).to(tl.float32)
    col_base = tl.program_id(1) * COLS_PER_CTA
    col_end = tl.minimum(col_base + COLS_PER_CTA, n_cols)
    g_row_ptr = grad_ptr + row * grad_stride
    g_dtype = grad_ptr.dtype.element_ty
    if dy_c == 0.0:
        if EVEN_COLS:
            for col_start in range(col_base, col_end, BLOCK_SIZE):
                cols = col_start + tl.arange(0, BLOCK_SIZE)
                g = tl.load(g_row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
                tl.store(g_row_ptr + cols, (g * inv_d).to(g_dtype), eviction_policy="evict_first")
        else:
            for col_start in range(col_base, col_end, BLOCK_SIZE):
                cols = col_start + tl.arange(0, BLOCK_SIZE)
                mask = cols < col_end
                g = tl.load(g_row_ptr + cols, mask=mask, eviction_policy="evict_first").to(tl.float32)
                tl.store(g_row_ptr + cols, (g * inv_d).to(g_dtype), mask=mask, eviction_policy="evict_first")
        return
    w_row_ptr = w_ptr + y_raw * w_stride
    if EVEN_COLS:
        for col_start in range(col_base, col_end, BLOCK_SIZE):
            cols = col_start + tl.arange(0, BLOCK_SIZE)
            g = tl.load(g_row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
            w = tl.load(w_row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
            tl.store(g_row_ptr + cols, (g * inv_d + dy_c * w).to(g_dtype), eviction_policy="evict_first")
    else:
        for col_start in range(col_base, col_end, BLOCK_SIZE):
            cols = col_start + tl.arange(0, BLOCK_SIZE)
            mask = cols < col_end
            g = tl.load(g_row_ptr + cols, mask=mask, eviction_policy="evict_first").to(tl.float32)
            w = tl.load(w_row_ptr + cols, mask=mask, eviction_policy="evict_first").to(tl.float32)
            tl.store(g_row_ptr + cols, (g * inv_d + dy_c * w).to(g_dtype), mask=mask, eviction_policy="evict_first")


def _finish_single_pass_grad_input(
    grad_input: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    inv_d: torch.Tensor,
    dy_coeff: torch.Tensor,
    ignore_index: int,
    *,
    no_ignore: bool,
) -> None:
    n_rows, n_cols = grad_input.shape
    if n_rows == 0 or n_cols == 0:
        return
    cols_per_cta, block_size, num_warps, even_cols = _resolve_row_scale_tile(n_cols)
    gy = triton.cdiv(n_cols, cols_per_cta)
    g_s, w_s, t_s = grad_input.stride(-2), weight.stride(-2), target.stride(-1)
    dev_idx = grad_input.device.index if grad_input.is_cuda else -1
    align_or = (
        (
            grad_input.data_ptr()
            | weight.data_ptr()
            | target.data_ptr()
            | inv_d.data_ptr()
            | dy_coeff.data_ptr()
            | g_s
            | w_s
            | n_cols
        )
        & 15
    ) | ((g_s | w_s | t_s | n_cols) >> 31)
    if ignore_index < -(1 << 31) or ignore_index >= (1 << 31):
        align_or |= 1
    key = (
        _finish_single_pass_grad_input_kernel,
        dev_idx,
        grad_input.dtype,
        weight.dtype,
        target.dtype,
        inv_d.dtype,
        dy_coeff.dtype,
        no_ignore,
        even_cols,
        cols_per_cta,
        block_size,
        num_warps,
    )
    args = (grad_input, g_s, weight, w_s, target, t_s, inv_d, dy_coeff, n_cols, ignore_index)
    if not try_direct_launch(_finish_single_pass_grad_input_kernel, n_rows, gy, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _finish_single_pass_grad_input_kernel,
            (n_rows, gy),
            key,
            dev_idx,
            align_or,
            args,
            {
                "NO_IGNORE": no_ignore,
                "EVEN_COLS": even_cols,
                "COLS_PER_CTA": cols_per_cta,
                "BLOCK_SIZE": block_size,
                "num_warps": num_warps,
            },
        )


@triton.jit(do_not_specialize=["target_stride", "ignore_index"])
def _scale_hidden_for_single_pass_dw_kernel(
    h_ptr,
    h_stride,
    h_scaled_ptr,
    hs_stride,
    h_target_ptr,
    ht_stride,
    target_ptr,
    target_stride,
    inv_d_ptr,
    dy_coeff_ptr,
    n_cols,
    ignore_index,
    NO_IGNORE: tl.constexpr,
    WRITE_TARGET: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    COLS_PER_CTA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Scale each active hidden row by ``inv_d`` (and optionally ``dy_coeff``) in one pass; zero ignored rows so
    ``0 * NaN`` never pollutes ``U.T @ H_scaled`` or ``grad_weight.index_add_``."""
    row = tl.program_id(0).to(tl.int64)
    col_base = tl.program_id(1) * COLS_PER_CTA
    col_end = tl.minimum(col_base + COLS_PER_CTA, n_cols)
    hs_row_ptr = h_scaled_ptr + row * hs_stride
    ht_row_ptr = h_target_ptr + row * ht_stride
    hs_dtype = h_scaled_ptr.dtype.element_ty
    ht_dtype = h_target_ptr.dtype.element_ty
    if not NO_IGNORE:
        y_raw = tl.load(target_ptr + row * target_stride).to(tl.int64)
        if y_raw == ignore_index:
            z_hs = tl.zeros((BLOCK_SIZE,), dtype=hs_dtype)
            z_ht = tl.zeros((BLOCK_SIZE,), dtype=ht_dtype)
            if EVEN_COLS:
                for col_start in range(col_base, col_end, BLOCK_SIZE):
                    cols = col_start + tl.arange(0, BLOCK_SIZE)
                    tl.store(hs_row_ptr + cols, z_hs, eviction_policy="evict_first")
                    if WRITE_TARGET:
                        tl.store(ht_row_ptr + cols, z_ht, eviction_policy="evict_first")
            else:
                for col_start in range(col_base, col_end, BLOCK_SIZE):
                    cols = col_start + tl.arange(0, BLOCK_SIZE)
                    mask = cols < col_end
                    tl.store(hs_row_ptr + cols, z_hs, mask=mask, eviction_policy="evict_first")
                    if WRITE_TARGET:
                        tl.store(ht_row_ptr + cols, z_ht, mask=mask, eviction_policy="evict_first")
            return
    inv_d = tl.load(inv_d_ptr + row).to(tl.float32)
    dy_c = tl.load(dy_coeff_ptr + row).to(tl.float32) if WRITE_TARGET else 0.0
    h_row_ptr = h_ptr + row * h_stride
    if EVEN_COLS:
        for col_start in range(col_base, col_end, BLOCK_SIZE):
            cols = col_start + tl.arange(0, BLOCK_SIZE)
            h = tl.load(h_row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
            tl.store(hs_row_ptr + cols, (h * inv_d).to(hs_dtype), eviction_policy="evict_first")
            if WRITE_TARGET:
                tl.store(ht_row_ptr + cols, (h * dy_c).to(ht_dtype), eviction_policy="evict_first")
    else:
        for col_start in range(col_base, col_end, BLOCK_SIZE):
            cols = col_start + tl.arange(0, BLOCK_SIZE)
            mask = cols < col_end
            h = tl.load(h_row_ptr + cols, mask=mask, eviction_policy="evict_first").to(tl.float32)
            tl.store(hs_row_ptr + cols, (h * inv_d).to(hs_dtype), mask=mask, eviction_policy="evict_first")
            if WRITE_TARGET:
                tl.store(ht_row_ptr + cols, (h * dy_c).to(ht_dtype), mask=mask, eviction_policy="evict_first")


def _scale_hidden_for_single_pass_dw(
    hidden: torch.Tensor,
    h_scaled: torch.Tensor,
    h_target: torch.Tensor | None,
    target: torch.Tensor,
    inv_d: torch.Tensor,
    dy_coeff: torch.Tensor,
    ignore_index: int,
    *,
    no_ignore: bool,
) -> None:
    n_rows, n_cols = hidden.shape
    if n_rows == 0 or n_cols == 0:
        return
    write_target = h_target is not None
    ht_arg = h_target if write_target else h_scaled
    cols_per_cta, block_size, num_warps, even_cols = _resolve_row_scale_tile(n_cols)
    gy = triton.cdiv(n_cols, cols_per_cta)
    h_s, hs_s, ht_s, t_s = hidden.stride(-2), h_scaled.stride(-2), ht_arg.stride(-2), target.stride(-1)
    dev_idx = hidden.device.index if hidden.is_cuda else -1
    align_or = (
        (
            hidden.data_ptr()
            | h_scaled.data_ptr()
            | ht_arg.data_ptr()
            | target.data_ptr()
            | inv_d.data_ptr()
            | dy_coeff.data_ptr()
            | h_s
            | hs_s
            | ht_s
            | n_cols
        )
        & 15
    ) | ((h_s | hs_s | ht_s | t_s | n_cols) >> 31)
    if ignore_index < -(1 << 31) or ignore_index >= (1 << 31):
        align_or |= 1
    key = (
        _scale_hidden_for_single_pass_dw_kernel,
        dev_idx,
        hidden.dtype,
        h_scaled.dtype,
        ht_arg.dtype,
        target.dtype,
        inv_d.dtype,
        dy_coeff.dtype,
        no_ignore,
        write_target,
        even_cols,
        cols_per_cta,
        block_size,
        num_warps,
    )
    args = (hidden, h_s, h_scaled, hs_s, ht_arg, ht_s, target, t_s, inv_d, dy_coeff, n_cols, ignore_index)
    if not try_direct_launch(_scale_hidden_for_single_pass_dw_kernel, n_rows, gy, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _scale_hidden_for_single_pass_dw_kernel,
            (n_rows, gy),
            key,
            dev_idx,
            align_or,
            args,
            {
                "NO_IGNORE": no_ignore,
                "WRITE_TARGET": write_target,
                "EVEN_COLS": even_cols,
                "COLS_PER_CTA": cols_per_cta,
                "BLOCK_SIZE": block_size,
                "num_warps": num_warps,
            },
        )


@triton.jit(do_not_specialize=["n_rows", "ignore_index"])
def _segmented_target_add_grad_weight_kernel(
    gw_ptr,
    gw_stride,
    h_ptr,
    h_stride,
    sorted_y_ptr,
    sort_order_ptr,
    dy_coeff_ptr,
    n_rows,
    n_cols,
    ignore_index,
    NO_IGNORE: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Deterministic FP32 segmented reduction over equal-token runs in ``sorted_y``, adding each unique token's exact
    FP32 target residual once into ``grad_weight[v]`` (eliminates BF16 atomic-add swamping and FP32 ``grad_weight``)."""
    idx = tl.program_id(0)
    if idx >= n_rows:
        return
    v = tl.load(sorted_y_ptr + idx).to(tl.int64)
    if (not NO_IGNORE) and (v == ignore_index):
        return
    if idx > 0:
        prev_v = tl.load(sorted_y_ptr + idx - 1).to(tl.int64)
        if prev_v == v:
            return
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    gw_row_ptr = gw_ptr + v * gw_stride
    gw_dtype = gw_ptr.dtype.element_ty
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    j = idx
    if EVEN_COLS:
        while j < n_rows:
            cur_v = tl.load(sorted_y_ptr + j).to(tl.int64)
            if cur_v != v:
                j = n_rows
            else:
                orig_r = tl.load(sort_order_ptr + j).to(tl.int64)
                dy_c = tl.load(dy_coeff_ptr + orig_r).to(tl.float32)
                if dy_c != 0.0:
                    h_val = tl.load(h_ptr + orig_r * h_stride + cols).to(tl.float32)
                    acc += h_val * dy_c
                j += 1
        g = tl.load(gw_row_ptr + cols).to(tl.float32)
        tl.store(gw_row_ptr + cols, (g + acc).to(gw_dtype))
    else:
        mask = cols < n_cols
        while j < n_rows:
            cur_v = tl.load(sorted_y_ptr + j).to(tl.int64)
            if cur_v != v:
                j = n_rows
            else:
                orig_r = tl.load(sort_order_ptr + j).to(tl.int64)
                dy_c = tl.load(dy_coeff_ptr + orig_r).to(tl.float32)
                if dy_c != 0.0:
                    h_val = tl.load(h_ptr + orig_r * h_stride + cols, mask=mask, other=0.0).to(tl.float32)
                    acc += h_val * dy_c
                j += 1
        g = tl.load(gw_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(gw_row_ptr + cols, (g + acc).to(gw_dtype), mask=mask)


def _segmented_target_add_grad_weight(
    grad_weight: torch.Tensor,
    hidden: torch.Tensor,
    target: torch.Tensor,
    dy_coeff: torch.Tensor,
    ignore_index: int,
    *,
    no_ignore: bool,
) -> None:
    n_rows, n_cols = hidden.shape
    if n_rows == 0 or n_cols == 0:
        return
    if target.dtype != torch.int32 and grad_weight.shape[0] < (1 << 31) and -(1 << 31) <= ignore_index < (1 << 31):
        sort_in = target.to(torch.int32)
    else:
        sort_in = target
    sorted_y, sort_order = sort_in.sort()
    block_size = min(1024, triton.next_power_of_2(max(n_cols, 16)))
    num_warps = 4 if block_size >= 1024 else (2 if block_size >= 512 else 1)
    even_cols = (n_cols % block_size) == 0
    gy = triton.cdiv(n_cols, block_size)
    gw_s, h_s = grad_weight.stride(-2), hidden.stride(-2)
    dev_idx = grad_weight.device.index if grad_weight.is_cuda else -1
    align_or = (
        (
            grad_weight.data_ptr()
            | hidden.data_ptr()
            | sorted_y.data_ptr()
            | sort_order.data_ptr()
            | dy_coeff.data_ptr()
            | gw_s
            | h_s
            | n_cols
        )
        & 15
    ) | ((gw_s | h_s | n_cols | n_rows) >> 31)
    if ignore_index < -(1 << 31) or ignore_index >= (1 << 31):
        align_or |= 1
    key = (
        _segmented_target_add_grad_weight_kernel,
        dev_idx,
        grad_weight.dtype,
        hidden.dtype,
        sorted_y.dtype,
        sort_order.dtype,
        dy_coeff.dtype,
        no_ignore,
        even_cols,
        block_size,
        num_warps,
    )
    args = (grad_weight, gw_s, hidden, h_s, sorted_y, sort_order, dy_coeff, n_rows, n_cols, ignore_index)
    if not try_direct_launch(_segmented_target_add_grad_weight_kernel, n_rows, gy, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _segmented_target_add_grad_weight_kernel,
            (n_rows, gy),
            key,
            dev_idx,
            align_or,
            args,
            {"NO_IGNORE": no_ignore, "EVEN_COLS": even_cols, "BLOCK_SIZE": block_size, "num_warps": num_warps},
        )


def _fill_zero_or_nan(tensor: torch.Tensor, scale: torch.Tensor) -> None:
    n_elements = tensor.numel()
    if n_elements == 0:
        return
    block_size = min(_SCALE_BLOCK_SIZE, triton.next_power_of_2(n_elements))
    elems_per_cta = _SCALE_COLS_PER_CTA if n_elements > _SCALE_BLOCK_SIZE else block_size
    num_warps = _mul_num_warps(block_size)
    gx = triton.cdiv(n_elements, elems_per_cta)
    dev_idx = tensor.device.index if tensor.is_cuda else -1
    align_or = ((tensor.data_ptr() | scale.data_ptr()) & 15) | (n_elements >> 31)
    key = (_fill_zero_or_nan_kernel, dev_idx, tensor.dtype, scale.dtype, elems_per_cta, block_size, num_warps)
    args = (tensor, scale, n_elements)
    if not try_direct_launch(_fill_zero_or_nan_kernel, gx, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _fill_zero_or_nan_kernel,
            (gx,),
            key,
            dev_idx,
            align_or,
            args,
            {"ELEMS_PER_CTA": elems_per_cta, "BLOCK_SIZE": block_size, "num_warps": num_warps},
        )


def _scatter_or_zero_rows(
    src: torch.Tensor,
    dst: torch.Tensor,
    row_to_compact: torch.Tensor,
    scale: torch.Tensor,
    *,
    row_scale: torch.Tensor | None = None,
) -> None:
    n_rows, n_cols = dst.shape
    if n_rows == 0 or n_cols == 0:
        return
    cols_per_cta, block_size, num_warps, even_cols = _resolve_row_scale_tile(n_cols)
    gy = triton.cdiv(n_cols, cols_per_cta)
    src_s, dst_s = src.stride(-2), dst.stride(-2)
    has_row_scale = row_scale is not None
    rs_arg = row_scale if has_row_scale else scale
    dev_idx = src.device.index if src.is_cuda else -1
    align_or = (
        (
            src.data_ptr()
            | dst.data_ptr()
            | row_to_compact.data_ptr()
            | scale.data_ptr()
            | rs_arg.data_ptr()
            | src_s
            | dst_s
            | n_cols
        )
        & 15
    ) | ((src_s | dst_s | n_cols) >> 31)
    key = (
        _scatter_or_zero_rows_kernel,
        dev_idx,
        src.dtype,
        dst.dtype,
        row_to_compact.dtype,
        scale.dtype,
        rs_arg.dtype,
        has_row_scale,
        even_cols,
        cols_per_cta,
        block_size,
        num_warps,
    )
    args = (src, src_s, dst, dst_s, row_to_compact, scale, rs_arg, n_cols)
    if not try_direct_launch(_scatter_or_zero_rows_kernel, n_rows, gy, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _scatter_or_zero_rows_kernel,
            (n_rows, gy),
            key,
            dev_idx,
            align_or,
            args,
            {
                "HAS_ROW_SCALE": has_row_scale,
                "EVEN_COLS": even_cols,
                "COLS_PER_CTA": cols_per_cta,
                "BLOCK_SIZE": block_size,
                "num_warps": num_warps,
            },
        )


def _scale_rows_skip_ignored(
    tensor: torch.Tensor,
    target: torch.Tensor,
    scale: torch.Tensor,
    ignore_index: int,
    *,
    row_scale: torch.Tensor | None = None,
) -> None:
    n_rows, n_cols = tensor.shape
    if n_rows == 0 or n_cols == 0:
        return
    cols_per_cta, block_size, num_warps, even_cols = _resolve_row_scale_tile(n_cols)
    gy = triton.cdiv(n_cols, cols_per_cta)
    x_s, t_s = tensor.stride(-2), target.stride(-1)
    has_row_scale = row_scale is not None
    rs_arg = row_scale if has_row_scale else scale
    dev_idx = tensor.device.index if tensor.is_cuda else -1
    align_or = ((tensor.data_ptr() | target.data_ptr() | scale.data_ptr() | rs_arg.data_ptr() | x_s | n_cols) & 15) | (
        (x_s | t_s | n_cols) >> 31
    )
    if ignore_index < -(1 << 31) or ignore_index >= (1 << 31):
        align_or |= 1
    key = (
        _scale_rows_skip_ignored_kernel,
        dev_idx,
        tensor.dtype,
        target.dtype,
        scale.dtype,
        rs_arg.dtype,
        has_row_scale,
        even_cols,
        cols_per_cta,
        block_size,
        num_warps,
    )
    args = (tensor, x_s, target, t_s, scale, rs_arg, n_cols, ignore_index)
    if not try_direct_launch(_scale_rows_skip_ignored_kernel, n_rows, gy, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _scale_rows_skip_ignored_kernel,
            (n_rows, gy),
            key,
            dev_idx,
            align_or,
            args,
            {
                "HAS_ROW_SCALE": has_row_scale,
                "EVEN_COLS": even_cols,
                "COLS_PER_CTA": cols_per_cta,
                "BLOCK_SIZE": block_size,
                "num_warps": num_warps,
            },
        )


def _scale_flat_or_2d(tensor: torch.Tensor, scale: torch.Tensor) -> None:
    if tensor.numel() == 0:
        return
    if tensor.is_contiguous():
        n_elements = tensor.numel()
        block_size = min(_SCALE_BLOCK_SIZE, triton.next_power_of_2(n_elements))
        elems_per_cta = _SCALE_COLS_PER_CTA if n_elements > _SCALE_BLOCK_SIZE else block_size
        num_warps = _mul_num_warps(block_size)
        gx = triton.cdiv(n_elements, elems_per_cta)
        dev_idx = tensor.device.index if tensor.is_cuda else -1
        align_or = ((tensor.data_ptr() | scale.data_ptr()) & 15) | (n_elements >> 31)
        key = (_scale_flat_kernel, dev_idx, tensor.dtype, scale.dtype, elems_per_cta, block_size, num_warps)
        args = (tensor, scale, n_elements)
        if not try_direct_launch(_scale_flat_kernel, gx, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _scale_flat_kernel,
                (gx,),
                key,
                dev_idx,
                align_or,
                args,
                {"ELEMS_PER_CTA": elems_per_cta, "BLOCK_SIZE": block_size, "num_warps": num_warps},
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
    n_rows: int, hidden: int, vocab: int, elem_size: int, *, budget_bytes: int = _FLCE_LOGITS_BUDGET_BYTES
) -> int:
    del hidden
    if n_rows <= 0:
        return 1
    budget_rows = max(1, budget_bytes // max(1, vocab * elem_size))
    aligned_budget = (budget_rows // 128) * 128 if budget_rows >= 128 else budget_rows
    if aligned_budget >= n_rows:
        return n_rows
    n_chunks = triton.cdiv(n_rows, aligned_budget)
    balanced = triton.cdiv(n_rows, n_chunks)
    rounded = triton.cdiv(balanced, 128) * 128 if balanced >= 128 else balanced
    return min(n_rows, aligned_budget, rounded)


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


@triton.jit(
    do_not_specialize=[
        "Y_stride",
        "loss_stride",
        "token_accuracy_stride",
        "predicted_tokens_stride",
        "inv_d_stride",
        "n_cols",
        "valid_cols",
        "ignore_index",
        "softcap",
        "logit_scale",
        "inv_softcap",
    ]
)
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
    inv_d_ptr,
    inv_d_stride,
    dlogits_scale_ptr,
    n_cols,
    valid_cols,
    ignore_index,
    softcap,
    logit_scale,
    inv_softcap,
    HAS_SOFTCAP: tl.constexpr,
    BOUNDED_SOFTCAP: tl.constexpr,
    SINGLE_PASS_UNNORM: tl.constexpr,
    RETURN_TOKEN_ACCURACY: tl.constexpr,
    RETURN_PREDICTED_TOKENS: tl.constexpr,
    HAS_GRADIENTS: tl.constexpr,
    HAS_DLOGITS_SCALE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Spill-free online-softmax CE with fused ``logit_scale``, ``softcap`` (``c * tanh(x * s / c)``), optional
    single-pass unnormalized gradient output (for frozen ``lm_head`` under bounded softcap), and padded-tail masking."""
    row = tl.program_id(0).to(tl.int64)
    row_ptr = X_ptr + row * X_stride
    x_dtype = X_ptr.dtype.element_ty
    y_raw = tl.load(Y_ptr + row * Y_stride).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    if y_raw == ignore_index:
        tl.store(loss_ptr + row * loss_stride, 0.0)
        if RETURN_TOKEN_ACCURACY:
            tl.store(token_accuracy_ptr + row * token_accuracy_stride, 0.0)
        if RETURN_PREDICTED_TOKENS:
            tl.store(predicted_tokens_ptr + row * predicted_tokens_stride, -1)
        if SINGLE_PASS_UNNORM:
            tl.store(inv_d_ptr + row * inv_d_stride, 1.0)
        if HAS_GRADIENTS:
            zeros = tl.zeros((BLOCK_SIZE,), dtype=x_dtype)
            for start in range(0, n_cols, BLOCK_SIZE):
                tl.store(row_ptr + start + offs, zeros, mask=offs < (n_cols - start), eviction_policy="evict_first")
        return
    y = y_raw.to(tl.int32)

    softcap_log2 = softcap * _LOG2E
    logit_scale_log2 = logit_scale * _LOG2E
    x_y = tl.load(row_ptr + y).to(tl.float32)
    if HAS_SOFTCAP:
        t_y = _fast_tanh(x_y * inv_softcap)
        x_y_eff_log2 = softcap_log2 * t_y
    else:
        t_y = 0.0
        x_y_eff_log2 = x_y * logit_scale_log2

    full_end = (valid_cols // BLOCK_SIZE) * BLOCK_SIZE
    arg_best = tl.zeros((), dtype=tl.int64)
    if SINGLE_PASS_UNNORM:
        # Single-pass frozen-head mode (0 < softcap <= 45, bf16/fp32, V <= 2^20): write u_j = e_j * (1 - t_j^2)
        # in Pass 1 (skipping column y to keep the post-reduction scalar write 100% PTX race-free without a fence),
        # store inv_d = 1 / d for backward row scaling, and eliminate Pass 2 completely (-33% HBM, -50% SFU).
        d_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        if RETURN_PREDICTED_TOKENS:
            best_val_vec = tl.full((BLOCK_SIZE,), -float("inf"), dtype=tl.float32)
            best_idx_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
        elif RETURN_TOKEN_ACCURACY:
            beaten_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
        for start in range(0, full_end, BLOCK_SIZE):
            tile_ptr = row_ptr + start
            x = tl.load(tile_ptr + offs, eviction_policy="evict_first").to(tl.float32)
            t = _fast_tanh(x * inv_softcap)
            x_eff = softcap_log2 * t
            e = tl.math.exp2(x_eff)
            d_vec += e
            u = (e * (1.0 - t * t)).to(x_dtype)
            if (y >= start) & (y < start + BLOCK_SIZE):
                tl.store(tile_ptr + offs, u, mask=offs != (y - start))
            else:
                tl.store(tile_ptr + offs, u)
            if RETURN_PREDICTED_TOKENS:
                better = x_eff > best_val_vec
                best_val_vec = tl.where(better, x_eff, best_val_vec)
                best_idx_vec = tl.where(better, start + offs, best_idx_vec)
            elif RETURN_TOKEN_ACCURACY:
                if start + BLOCK_SIZE <= y:
                    tile_beaten = x_eff >= x_y_eff_log2
                elif start < y:
                    tile_beaten = (x_eff > x_y_eff_log2) | ((x_eff == x_y_eff_log2) & (offs < (y - start)))
                else:
                    tile_beaten = x_eff > x_y_eff_log2
                beaten_vec = beaten_vec | tile_beaten
        for start in range(full_end, n_cols, BLOCK_SIZE):
            tile_ptr = row_ptr + start
            store_mask = offs < (n_cols - start)
            valid_mask = offs < (valid_cols - start)
            x = tl.load(tile_ptr + offs, mask=valid_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            t = _fast_tanh(x * inv_softcap)
            x_eff = softcap_log2 * t
            e = tl.where(valid_mask, tl.math.exp2(x_eff), 0.0)
            d_vec += e
            u = (e * (1.0 - t * t)).to(x_dtype)
            if (y >= start) & (y < start + BLOCK_SIZE):
                store_mask = store_mask & (offs != (y - start))
            tl.store(tile_ptr + offs, u, mask=store_mask)
            if RETURN_PREDICTED_TOKENS:
                better = valid_mask & (x_eff > best_val_vec)
                best_val_vec = tl.where(better, x_eff, best_val_vec)
                best_idx_vec = tl.where(better, start + offs, best_idx_vec)
            elif RETURN_TOKEN_ACCURACY:
                if start + BLOCK_SIZE <= y:
                    tile_beaten = valid_mask & (x_eff >= x_y_eff_log2)
                elif start < y:
                    tile_beaten = valid_mask & (
                        (x_eff > x_y_eff_log2) | ((x_eff == x_y_eff_log2) & (offs < (y - start)))
                    )
                else:
                    tile_beaten = valid_mask & (x_eff > x_y_eff_log2)
                beaten_vec = beaten_vec | tile_beaten
        d = tl.sum(d_vec, axis=0)
        lse_log2 = tl.math.log2(d)
        if RETURN_PREDICTED_TOKENS:
            row_max = tl.max(best_val_vec, axis=0)
            min_idx = tl.min(tl.where(best_val_vec == row_max, best_idx_vec, 2147483647), axis=0)
            arg_best = tl.where(row_max > -float("inf"), min_idx, 0).to(tl.int64)
            y_beaten = tl.full((), False, dtype=tl.int1)
        else:
            y_beaten = (
                (x_y_eff_log2 != x_y_eff_log2) | (tl.max(beaten_vec.to(tl.int32), axis=0) != 0)
                if RETURN_TOKEN_ACCURACY
                else tl.full((), False, dtype=tl.int1)
            )
        e_y = tl.math.exp2(x_y_eff_log2)
        u_y = ((e_y - d) * (1.0 - t_y * t_y)).to(x_dtype)
        tl.store(row_ptr + y, u_y)
        tl.store(inv_d_ptr + row * inv_d_stride, 1.0 / d)
    elif BOUNDED_SOFTCAP:
        # |softcap_log2 * tanh(z)| <= 60 * log2(e) = 86.562; sum over <= 2^24 cols lies in [2^-86.56, 2^110.56],
        # strictly normal in fp32 (zero overflow/subnormal risk), cutting 50 cross-warp barriers down to 1 or 2.
        d_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        if RETURN_PREDICTED_TOKENS:
            best_val_vec = tl.full((BLOCK_SIZE,), -float("inf"), dtype=tl.float32)
            best_idx_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
        elif RETURN_TOKEN_ACCURACY:
            beaten_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
        for start in range(0, full_end, BLOCK_SIZE):
            tile_ptr = row_ptr + start
            x = (
                tl.load(tile_ptr + offs).to(tl.float32)
                if HAS_GRADIENTS
                else tl.load(tile_ptr + offs, eviction_policy="evict_first").to(tl.float32)
            )
            x_eff = softcap_log2 * _fast_tanh(x * inv_softcap)
            d_vec += tl.math.exp2(x_eff)
            if RETURN_PREDICTED_TOKENS:
                better = x_eff > best_val_vec
                best_val_vec = tl.where(better, x_eff, best_val_vec)
                best_idx_vec = tl.where(better, start + offs, best_idx_vec)
            elif RETURN_TOKEN_ACCURACY:
                if start + BLOCK_SIZE <= y:
                    tile_beaten = x_eff >= x_y_eff_log2
                elif start < y:
                    tile_beaten = (x_eff > x_y_eff_log2) | ((x_eff == x_y_eff_log2) & (offs < (y - start)))
                else:
                    tile_beaten = x_eff > x_y_eff_log2
                beaten_vec = beaten_vec | tile_beaten
        if full_end < valid_cols:
            tile_ptr = row_ptr + full_end
            mask = offs < (valid_cols - full_end)
            x = (
                tl.load(tile_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_GRADIENTS
                else tl.load(tile_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            )
            x_eff = softcap_log2 * _fast_tanh(x * inv_softcap)
            d_vec += tl.where(mask, tl.math.exp2(x_eff), 0.0)
            if RETURN_PREDICTED_TOKENS:
                better = mask & (x_eff > best_val_vec)
                best_val_vec = tl.where(better, x_eff, best_val_vec)
                best_idx_vec = tl.where(better, full_end + offs, best_idx_vec)
            elif RETURN_TOKEN_ACCURACY:
                if full_end + BLOCK_SIZE <= y:
                    tile_beaten = mask & (x_eff >= x_y_eff_log2)
                elif full_end < y:
                    tile_beaten = mask & ((x_eff > x_y_eff_log2) | ((x_eff == x_y_eff_log2) & (offs < (y - full_end))))
                else:
                    tile_beaten = mask & (x_eff > x_y_eff_log2)
                beaten_vec = beaten_vec | tile_beaten
        d = tl.sum(d_vec, axis=0)
        lse_log2 = tl.math.log2(d)
        if RETURN_PREDICTED_TOKENS:
            row_max = tl.max(best_val_vec, axis=0)
            min_idx = tl.min(tl.where(best_val_vec == row_max, best_idx_vec, 2147483647), axis=0)
            arg_best = tl.where(row_max > -float("inf"), min_idx, 0).to(tl.int64)
            y_beaten = tl.full((), False, dtype=tl.int1)
        else:
            y_beaten = (
                (x_y_eff_log2 != x_y_eff_log2) | (tl.max(beaten_vec.to(tl.int32), axis=0) != 0)
                if RETURN_TOKEN_ACCURACY
                else tl.full((), False, dtype=tl.int1)
            )
    else:
        m = -float("inf")
        d = 0.0
        y_beaten = x_y_eff_log2 != x_y_eff_log2
        for start in range(0, full_end, BLOCK_SIZE):
            tile_ptr = row_ptr + start
            x = (
                tl.load(tile_ptr + offs).to(tl.float32)
                if HAS_GRADIENTS
                else tl.load(tile_ptr + offs, eviction_policy="evict_first").to(tl.float32)
            )
            x_eff = softcap_log2 * _fast_tanh(x * inv_softcap) if HAS_SOFTCAP else x * logit_scale_log2
            blk_max = tl.max(x_eff, axis=0)
            if RETURN_PREDICTED_TOKENS:
                if blk_max > m:
                    arg_best = start + tl.argmax(x_eff, axis=0).to(tl.int64)
            elif RETURN_TOKEN_ACCURACY:
                if blk_max > x_y_eff_log2:
                    y_beaten = tl.full((), True, dtype=tl.int1)
                elif blk_max == x_y_eff_log2:
                    if start + BLOCK_SIZE <= y:
                        y_beaten = tl.full((), True, dtype=tl.int1)
                    elif start < y:
                        left_max = tl.max(tl.where(offs < (y - start), x_eff, -float("inf")), axis=0)
                        y_beaten = y_beaten | (left_max >= x_y_eff_log2)
            if blk_max > m:
                d = d * tl.math.exp2(m - blk_max)
                m = blk_max
            d += tl.sum(tl.math.exp2(x_eff - m), axis=0)
        if full_end < valid_cols:
            tile_ptr = row_ptr + full_end
            mask = offs < (valid_cols - full_end)
            x = (
                tl.load(tile_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_GRADIENTS
                else tl.load(tile_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            )
            x_eff = softcap_log2 * _fast_tanh(x * inv_softcap) if HAS_SOFTCAP else x * logit_scale_log2
            x_masked = tl.where(mask, x_eff, -float("inf"))
            blk_max = tl.max(x_masked, axis=0)
            if RETURN_PREDICTED_TOKENS:
                if blk_max > m:
                    arg_best = full_end + tl.argmax(x_masked, axis=0).to(tl.int64)
            elif RETURN_TOKEN_ACCURACY:
                if blk_max > x_y_eff_log2:
                    y_beaten = tl.full((), True, dtype=tl.int1)
                elif blk_max == x_y_eff_log2:
                    if full_end + BLOCK_SIZE <= y:
                        y_beaten = tl.full((), True, dtype=tl.int1)
                    elif full_end < y:
                        left_max = tl.max(tl.where(offs < (y - full_end), x_masked, -float("inf")), axis=0)
                        y_beaten = y_beaten | (left_max >= x_y_eff_log2)
            if blk_max > m:
                d = d * tl.math.exp2(m - blk_max)
                m = blk_max
            d += tl.sum(tl.math.exp2(x_masked - m), axis=0)
        lse_log2 = m + tl.math.log2(d)

    tl.store(loss_ptr + row * loss_stride, (lse_log2 - x_y_eff_log2) * _LN2)
    if RETURN_TOKEN_ACCURACY:
        acc_val = (
            tl.where((arg_best == y) & (x_y_eff_log2 == x_y_eff_log2), 1.0, 0.0)
            if RETURN_PREDICTED_TOKENS
            else tl.where(y_beaten, 0.0, 1.0)
        )
        tl.store(token_accuracy_ptr + row * token_accuracy_stride, acc_val)
    if RETURN_PREDICTED_TOKENS:
        tl.store(predicted_tokens_ptr + row * predicted_tokens_stride, arg_best)

    if HAS_GRADIENTS and not SINGLE_PASS_UNNORM:
        if HAS_DLOGITS_SCALE and not HAS_SOFTCAP:
            # Zero-FLOP Pass-2 scaling for plain/logit-scaled CE: shift lse_log2 by -log2(d_scale) once per row so
            # exp2(x * s * log2e - lse_log2_pass2) produces p * d_scale with 0 extra inner-loop FMULs. Guard non-positive
            # or infinite d_scale (e.g. loss_divisor <= 0) with a scalar fallback so log2 never produces spurious NaNs.
            d_scale = tl.load(dlogits_scale_ptr).to(tl.float32)
            use_log2_shift = (d_scale > 0.0) & (d_scale < float("inf"))
            lse_log2_pass2 = tl.where(
                use_log2_shift, lse_log2 - tl.math.log2(tl.where(use_log2_shift, d_scale, 1.0)), lse_log2
            )
            p_y = tl.math.exp2(x_y_eff_log2 - lse_log2_pass2)
            dx_y = tl.where(use_log2_shift, p_y - d_scale, (p_y - 1.0) * d_scale)
        else:
            d_scale = 1.0
            use_log2_shift = True
            lse_log2_pass2 = lse_log2
            p_y = tl.math.exp2(x_y_eff_log2 - lse_log2)
            dx_y = (p_y - 1.0) * (1.0 - t_y * t_y) if HAS_SOFTCAP else (p_y - 1.0)
        # Reverse tile sweep hits the tail of Pass 1 still warm in L2; a CTA-uniform guard injects precomputed dx_y
        # only on the single tile owning y (zero warp race, zero barrier, zero per-tile vector work on other tiles).
        for start in range(full_end, n_cols, BLOCK_SIZE):
            tile_ptr = row_ptr + start
            store_mask = offs < (n_cols - start)
            valid_mask = offs < (valid_cols - start)
            x = tl.load(tile_ptr + offs, mask=valid_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if HAS_SOFTCAP:
                t = _fast_tanh(x * inv_softcap)
                dx = tl.math.exp2(softcap_log2 * t - lse_log2) * (1.0 - t * t)
            else:
                dx = tl.math.exp2(x * logit_scale_log2 - lse_log2_pass2)
                if HAS_DLOGITS_SCALE and not use_log2_shift:
                    dx = dx * d_scale
            if (y >= start) & (y < start + BLOCK_SIZE):
                dx = tl.where(offs == (y - start), dx_y, dx)
            dx = tl.where(valid_mask, dx, 0.0)
            tl.store(tile_ptr + offs, dx.to(x_dtype), mask=store_mask, eviction_policy="evict_first")
        n_full_tiles = full_end // BLOCK_SIZE
        for tile_rev in range(0, n_full_tiles):
            start = (n_full_tiles - 1 - tile_rev) * BLOCK_SIZE
            tile_ptr = row_ptr + start
            x = tl.load(tile_ptr + offs, eviction_policy="evict_first").to(tl.float32)
            if HAS_SOFTCAP:
                t = _fast_tanh(x * inv_softcap)
                dx = tl.math.exp2(softcap_log2 * t - lse_log2) * (1.0 - t * t)
            else:
                dx = tl.math.exp2(x * logit_scale_log2 - lse_log2_pass2)
                if HAS_DLOGITS_SCALE and not use_log2_shift:
                    dx = dx * d_scale
            if (y >= start) & (y < start + BLOCK_SIZE):
                dx = tl.where(offs == (y - start), dx_y, dx)
            tl.store(tile_ptr + offs, dx.to(x_dtype), eviction_policy="evict_first")


@triton.jit(
    do_not_specialize=[
        "Y_stride",
        "loss_stride",
        "token_accuracy_stride",
        "predicted_tokens_stride",
        "n_cols",
        "valid_cols",
        "ignore_index",
        "softcap",
        "inv_softcap",
    ]
)
def _single_pass_softcap_ce_kernel(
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
    inv_d_ptr,
    dy_coeff_ptr,
    dlogits_scale_ptr,
    n_cols,
    valid_cols,
    ignore_index,
    softcap,
    inv_softcap,
    RETURN_TOKEN_ACCURACY: tl.constexpr,
    RETURN_PREDICTED_TOKENS: tl.constexpr,
    HAS_DLOGITS_SCALE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-pass softcap CE: writes unbranched ``u_j = e_j * (1 - t_j^2)`` for all columns, stores
    ``inv_d = d_scale / d`` and ``dy_coeff = -(1 - t_y^2) * d_scale`` for exact FP32 target-residual combination in
    both ``d_input`` and ``d_weight``."""
    row = tl.program_id(0).to(tl.int64)
    row_ptr = X_ptr + row * X_stride
    x_dtype = X_ptr.dtype.element_ty
    y_raw = tl.load(Y_ptr + row * Y_stride).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    if y_raw == ignore_index:
        tl.store(loss_ptr + row * loss_stride, 0.0)
        if RETURN_TOKEN_ACCURACY:
            tl.store(token_accuracy_ptr + row * token_accuracy_stride, 0.0)
        if RETURN_PREDICTED_TOKENS:
            tl.store(predicted_tokens_ptr + row * predicted_tokens_stride, -1)
        tl.store(inv_d_ptr + row, 1.0)
        tl.store(dy_coeff_ptr + row, 0.0)
        zeros = tl.zeros((BLOCK_SIZE,), dtype=x_dtype)
        for start in range(0, n_cols, BLOCK_SIZE):
            tl.store(row_ptr + start + offs, zeros, mask=offs < (n_cols - start), eviction_policy="evict_first")
        return

    y = y_raw.to(tl.int32)
    softcap_log2 = softcap * _LOG2E
    x_y = tl.load(row_ptr + y).to(tl.float32)
    t_y = _fast_tanh(x_y * inv_softcap)
    x_y_eff_log2 = softcap_log2 * t_y

    full_end = (valid_cols // BLOCK_SIZE) * BLOCK_SIZE
    d_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    if RETURN_TOKEN_ACCURACY:
        beaten_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
    if RETURN_PREDICTED_TOKENS:
        best_val_vec = tl.full((BLOCK_SIZE,), -float("inf"), dtype=tl.float32)
        best_idx_vec = tl.full((BLOCK_SIZE,), n_cols, dtype=tl.int32)
    for start in range(0, full_end, BLOCK_SIZE):
        tile_ptr = row_ptr + start
        x = tl.load(tile_ptr + offs, eviction_policy="evict_first").to(tl.float32)
        t = _fast_tanh(x * inv_softcap)
        x_eff = softcap_log2 * t
        e = tl.math.exp2(x_eff)
        d_vec += e
        tl.store(tile_ptr + offs, (e * (1.0 - t * t)).to(x_dtype))
        if RETURN_TOKEN_ACCURACY:
            if start + BLOCK_SIZE <= y:
                tile_beaten = x_eff >= x_y_eff_log2
            elif start < y:
                tile_beaten = (x_eff > x_y_eff_log2) | ((x_eff == x_y_eff_log2) & (offs < (y - start)))
            else:
                tile_beaten = x_eff > x_y_eff_log2
            beaten_vec = beaten_vec | tile_beaten
        if RETURN_PREDICTED_TOKENS:
            col_idx = start + offs
            better = x_eff > best_val_vec
            best_val_vec = tl.where(better, x_eff, best_val_vec)
            best_idx_vec = tl.where(better, col_idx, best_idx_vec)
    for start in range(full_end, n_cols, BLOCK_SIZE):
        tile_ptr = row_ptr + start
        store_mask = offs < (n_cols - start)
        valid_mask = offs < (valid_cols - start)
        x = tl.load(tile_ptr + offs, mask=valid_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        t = _fast_tanh(x * inv_softcap)
        x_eff = softcap_log2 * t
        e = tl.where(valid_mask, tl.math.exp2(x_eff), 0.0)
        d_vec += e
        tl.store(tile_ptr + offs, (e * (1.0 - t * t)).to(x_dtype), mask=store_mask)
        if RETURN_TOKEN_ACCURACY:
            if start + BLOCK_SIZE <= y:
                tile_beaten = valid_mask & (x_eff >= x_y_eff_log2)
            elif start < y:
                tile_beaten = valid_mask & ((x_eff > x_y_eff_log2) | ((x_eff == x_y_eff_log2) & (offs < (y - start))))
            else:
                tile_beaten = valid_mask & (x_eff > x_y_eff_log2)
            beaten_vec = beaten_vec | tile_beaten
        if RETURN_PREDICTED_TOKENS:
            col_idx = start + offs
            better = valid_mask & (x_eff > best_val_vec)
            best_val_vec = tl.where(better, x_eff, best_val_vec)
            best_idx_vec = tl.where(better, col_idx, best_idx_vec)
    d = tl.sum(d_vec, axis=0)
    lse_log2 = tl.math.log2(d)
    tl.store(loss_ptr + row * loss_stride, (lse_log2 - x_y_eff_log2) * _LN2)
    if RETURN_TOKEN_ACCURACY:
        y_beaten = (x_y_eff_log2 != x_y_eff_log2) | (tl.max(beaten_vec.to(tl.int32), axis=0) != 0)
        tl.store(token_accuracy_ptr + row * token_accuracy_stride, tl.where(y_beaten, 0.0, 1.0))
    if RETURN_PREDICTED_TOKENS:
        row_max = tl.max(best_val_vec, axis=0)
        pred_idx = tl.min(tl.where(best_val_vec == row_max, best_idx_vec, n_cols), axis=0)
        tl.store(
            predicted_tokens_ptr + row * predicted_tokens_stride,
            tl.where(row_max > -float("inf"), pred_idx, 0).to(tl.int64),
        )
    if HAS_DLOGITS_SCALE:
        d_scale = tl.load(dlogits_scale_ptr).to(tl.float32)
        tl.store(inv_d_ptr + row, d_scale / d)
        tl.store(dy_coeff_ptr + row, -(1.0 - t_y * t_y) * d_scale)
    else:
        tl.store(inv_d_ptr + row, 1.0 / d)
        tl.store(dy_coeff_ptr + row, -(1.0 - t_y * t_y))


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


def _expected_loss_grad_output(has_loss_divisor: bool) -> float:
    if not has_loss_divisor:
        return 1.0
    try:
        ws = int(os.environ.get("WORLD_SIZE", "1"))
    except ValueError:
        ws = 1
    return float(ws) if ws > 1 else 1.0


def _finish_lm_head_grad_weight(ctx, grad_weight: torch.Tensor, scale: torch.Tensor) -> None:
    """Scale ``grad_weight`` in-place, staying on ``get_ep_overlap_stream`` when forward overlapped ``dW_lm_head``."""
    if not getattr(ctx, "async_dw", False):
        _scale_flat_or_2d(grad_weight, scale)
        return
    dev = ctx.async_dw_device
    overlap_stream = get_lm_head_overlap_stream(dev)
    default_stream = torch.cuda.current_stream(dev)
    overlap_stream.wait_stream(default_stream)
    scale.record_stream(overlap_stream)
    with torch.cuda.stream(overlap_stream):
        _scale_flat_or_2d(grad_weight, scale)
        dw_done_ev = torch.cuda.Event()
        dw_done_ev.record(overlap_stream)
    grad_weight.record_stream(default_stream)
    w_ref = ctx.async_dw_weight_ref() if ctx.async_dw_weight_ref is not None else None
    zero_kernel_accum = (
        w_ref is not None
        and w_ref.grad is None
        and grad_weight.dtype == w_ref.dtype
        and grad_weight.is_contiguous()
        and not w_ref._backward_hooks
        and not getattr(w_ref, "_post_accumulate_grad_hooks", None)
    )
    if zero_kernel_accum:
        record_ep_async_dw_event(dev, dw_done_ev)
        sync_ep_overlap_stream_on_backward_exit(dev)
    else:
        default_stream.wait_event(dw_done_ev)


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
        valid_vocab: int | None = None,
        precomputed_active: tuple[torch.Tensor, int] | None = None,
        loss_divisor: int | float | torch.Tensor | None = None,
        allow_async_dw: bool = False,
    ):
        device = hidden.device
        device_idx = device.index or 0
        n_rows, hidden_size = hidden.shape
        vocab_size = weight.shape[0]
        valid_cols = vocab_size if valid_vocab is None else min(int(valid_vocab), vocab_size)
        if hidden.stride(-1) != 1:
            hidden = hidden.contiguous()
        if target.stride(-1) != 1:
            target = target.contiguous()

        input_requires_grad = ctx.needs_input_grad[0]
        weight_needs_grad = ctx.needs_input_grad[1]
        bias_needs_grad = bias is not None and ctx.needs_input_grad[3]
        needs_any_grad = input_requires_grad or weight_needs_grad or bias_needs_grad

        # Under train_on_completions_only (35-75% ignored rows), one nonzero sync (hoisted before backbone forward when
        # called from build_lce_forward) lets us skip forward/CE/dX GEMMs on all ignored rows.
        valid_idx: torch.Tensor | None = None
        row_to_compact: torch.Tensor | None = None
        compact_min_rows = (
            _TRAINED_SOFTCAP_COMPACT_MIN_ROWS if (softcap is not None and weight_needs_grad) else _COMPACT_MIN_ROWS
        )
        if (
            device.type == "cuda"
            and n_rows >= compact_min_rows
            and n_rows * vocab_size >= _COMPACT_MIN_LOGITS
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
            and torch.cuda.get_sync_debug_mode() == 0
        ):
            cand_row_to_compact: torch.Tensor | None = None
            if isinstance(precomputed_active, _PrecompactedLabels):
                consumed = _consume_async_precompacted(precomputed_active, n_rows, ignore_index, device)
                if consumed is not None:
                    cand_idx, n_valid, cand_row_to_compact = consumed
                else:
                    cand_idx = torch.nonzero(target != ignore_index, as_tuple=True)[0]
                    n_valid = int(cand_idx.shape[0])
            elif precomputed_active is not None:
                if len(precomputed_active) == 3:
                    p_idx, p_valid, p_rows = precomputed_active
                    if p_rows == n_rows and (p_idx is None or p_idx.device == device):
                        cand_idx, n_valid = p_idx, p_valid
                    else:
                        cand_idx = torch.nonzero(target != ignore_index, as_tuple=True)[0]
                        n_valid = int(cand_idx.shape[0])
                elif precomputed_active[0] is not None and precomputed_active[0].device == device:
                    cand_idx, n_valid = precomputed_active
                else:
                    cand_idx = torch.nonzero(target != ignore_index, as_tuple=True)[0]
                    n_valid = int(cand_idx.shape[0])
            else:
                cand_idx = torch.nonzero(target != ignore_index, as_tuple=True)[0]
                n_valid = int(cand_idx.shape[0])
            if n_valid is None:
                cand_idx = None
                cand_row_to_compact = None
            if n_valid == 0:
                loss = torch.zeros((), dtype=torch.float32, device=device)
                token_accuracy = torch.zeros((), dtype=torch.float32, device=device) if return_token_accuracy else None
                predicted_tokens = (
                    torch.full((n_rows,), -1, dtype=torch.int64, device=device) if return_predicted_tokens else None
                )
                ctx.save_for_backward(None, None, None, None, None, None)
                ctx.ignore_index = ignore_index
                ctx.logit_scale = logit_scale
                ctx.folded_pre_scale = False
                ctx.grad_out_guess = 1.0
                ctx.compact_meta = (
                    n_rows,
                    hidden_size,
                    hidden.dtype,
                    device,
                    weight.shape,
                    weight.dtype,
                    None if bias is None else bias.shape,
                    None if bias is None else bias.dtype,
                    input_requires_grad,
                    weight_needs_grad and needs_any_grad,
                    bias_needs_grad and needs_any_grad,
                    0,
                    1.0,
                )
                return loss, token_accuracy, predicted_tokens
            if n_valid is not None and n_valid <= int(n_rows * _COMPACT_MAX_KEEP_RATIO):
                valid_idx = cand_idx
                row_to_compact = cand_row_to_compact

        active_rows = int(valid_idx.shape[0]) if valid_idx is not None else n_rows
        pad_compacted_mm = valid_idx is not None and bias is None
        grad_input_rows = (
            triton.cdiv(active_rows, _FLCE_WORK_ROWS_ALIGN) * _FLCE_WORK_ROWS_ALIGN
            if (pad_compacted_mm and active_rows > 0)
            else active_rows
        )
        if (
            input_requires_grad
            and device.type == "cuda"
            and grad_input_rows > 0
            and not is_cuda_stream_capturing()
            and not torch.compiler.is_compiling()
            and torch.cuda.get_sync_debug_mode() == 0
        ):
            evict_persistent_for_headroom(device, grad_input_rows * hidden_size * hidden.element_size() + (1 << 30))
        grad_input_storage = (
            torch.empty((grad_input_rows, hidden_size), dtype=hidden.dtype, device=device)
            if input_requires_grad
            else None
        )
        grad_input = grad_input_storage[:active_rows] if grad_input_storage is not None else None
        want_grad_weight = weight_needs_grad and needs_any_grad
        gw_req_dtype = accum_dtype or weight.dtype
        grad_bias = (
            torch.empty_like(bias, dtype=accum_dtype or bias.dtype, device=device)
            if (bias_needs_grad and needs_any_grad)
            else None
        )
        if active_rows == 0 and grad_bias is not None:
            grad_bias.zero_()

        valid_count: torch.Tensor | None = None
        denom: torch.Tensor | None = None
        denom_f: float | None = None
        if valid_idx is not None:
            if loss_divisor is not None:
                denom = (
                    loss_divisor.to(device=device, dtype=torch.float32)
                    if torch.is_tensor(loss_divisor)
                    else torch.full((), float(loss_divisor), dtype=torch.float32, device=device)
                )
            elif reduction == "mean":
                denom_f = float(active_rows)
        else:
            if reduction == "mean" or return_token_accuracy:
                valid_count = (target != ignore_index).sum().clamp(min=1).to(torch.float32)
            if loss_divisor is not None:
                denom = (
                    loss_divisor.to(device=device, dtype=torch.float32)
                    if torch.is_tensor(loss_divisor)
                    else torch.full((), float(loss_divisor), dtype=torch.float32, device=device)
                )
            elif reduction == "mean":
                denom = valid_count

        # Under CUDA autocast with fp32 master weights (fp32_non_ep_params), cast once before the chunk loop instead of
        # re-casting the full [V, H] weight twice per chunk.
        if (
            torch.is_autocast_enabled()
            and device.type == "cuda"
            and (compute_dtype := torch.get_autocast_dtype("cuda")) in (torch.float16, torch.bfloat16)
            and hidden.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            w_mm = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
            h_mm = hidden if hidden.dtype == compute_dtype else hidden.to(compute_dtype)
            b_mm = bias if (bias is None or bias.dtype == compute_dtype) else bias.to(compute_dtype)
        else:
            w_mm, h_mm, b_mm = weight, hidden, bias

        grad_out_guess = _expected_loss_grad_output(loss_divisor is not None)
        has_denom = denom is not None or denom_f is not None
        has_dlogits_scale = (
            needs_any_grad
            and softcap is None
            and logit_scale > 0.0
            and h_mm.dtype in (torch.bfloat16, torch.float32)
            and (has_denom or grad_out_guess != 1.0 or logit_scale != 1.0)
        )
        if has_dlogits_scale:
            scale_num = grad_out_guess * float(logit_scale)
            if denom is not None:
                dlogits_scale = scale_num / denom
            elif denom_f is not None:
                dlogits_scale = torch.full((), scale_num / denom_f, dtype=torch.float32, device=device)
            else:
                dlogits_scale = torch.full((), scale_num, dtype=torch.float32, device=device)
        else:
            dlogits_scale = None

        use_custom_ce = softcap is not None or logit_scale != 1.0 or valid_cols < vocab_size or has_dlogits_scale
        # _softcap_scale_ce_kernel writes every row unconditionally (including ignore_index), and compacted rows have no
        # ignore_index entries, so torch.empty skips two zero-fills; uncompacted Liger kernel skips ignore_index stores.
        row_alloc = torch.empty if (use_custom_ce or valid_idx is not None) else torch.zeros
        loss_1d = row_alloc(active_rows, dtype=torch.float32, device=device)
        token_accuracy_1d = (
            row_alloc(active_rows, dtype=torch.float32, device=device) if return_token_accuracy else None
        )
        predicted_tokens_1d = (
            torch.full((active_rows,), -1, dtype=torch.int64, device=device) if return_predicted_tokens else None
        )

        logits_budget = _FLCE_LOGITS_BUDGET_BYTES
        full_logits_bytes = active_rows * vocab_size * h_mm.element_size()
        if (
            device.type == "cuda"
            and full_logits_bytes > _FLCE_TIGHT_VRAM_BUDGET_BYTES
            and not is_cuda_stream_capturing()
            and not torch.compiler.is_compiling()
            and torch.cuda.get_sync_debug_mode() == 0
        ):
            gw_reserve = weight.numel() * gw_req_dtype.itemsize if want_grad_weight else 0
            cur_alloc, cur_reserved, _, _ = read_cuda_memory_watermarks(device, need_peak_alloc=False)
            raw_cached_free = max(0, cur_reserved - cur_alloc)
            cached_free = max(0, raw_cached_free - gw_reserve)
            if not weight_needs_grad:
                can_upgrade = full_logits_bytes > _FLCE_LOGITS_BUDGET_BYTES
                up_med_budget, up_med_min = _FLCE_FROZEN_HEAD_LOGITS_BUDGET_BYTES, _FLCE_FROZEN_HEAD_MIN_FREE_BYTES
                up_large_budget, up_large_min = (
                    _FLCE_FROZEN_HEAD_LARGE_BUDGET_BYTES,
                    _FLCE_FROZEN_HEAD_LARGE_MIN_FREE_BYTES,
                )
                up_xl_budget, up_xl_min = _FLCE_FROZEN_HEAD_XL_BUDGET_BYTES, _FLCE_FROZEN_HEAD_XL_MIN_FREE_BYTES
                up_xxl_budget, up_xxl_min = _FLCE_FROZEN_HEAD_XXL_BUDGET_BYTES, _FLCE_FROZEN_HEAD_XXL_MIN_FREE_BYTES
            else:
                device_idx = device.index if device.index is not None else torch.cuda.current_device()
                total_mem = _device_total_memory(device_idx)
                can_upgrade = (
                    full_logits_bytes > _FLCE_LOGITS_BUDGET_BYTES
                    and total_mem >= _FLCE_TRAINED_LARGE_VRAM_THRESHOLD_BYTES
                )
                up_med_budget, up_med_min = _FLCE_LARGE_VRAM_LOGITS_BUDGET_BYTES, _FLCE_TRAINED_LARGE_MIN_FREE_BYTES
                up_large_budget, up_large_min = _FLCE_XL_VRAM_LOGITS_BUDGET_BYTES, _FLCE_TRAINED_XL_MIN_FREE_BYTES
                up_xl_budget, up_xl_min = _FLCE_XXL_VRAM_LOGITS_BUDGET_BYTES, _FLCE_TRAINED_XXL_MIN_FREE_BYTES
                if total_mem >= _FLCE_TRAINED_MAX_VRAM_THRESHOLD_BYTES:
                    up_xxl_budget, up_xxl_min = _FLCE_MAX_VRAM_LOGITS_BUDGET_BYTES, _FLCE_TRAINED_MAX_MIN_FREE_BYTES
                else:
                    up_xxl_budget, up_xxl_min = 0, 0
            want_large = can_upgrade and full_logits_bytes > up_med_budget
            # Restrict >=4 GiB XL/XXL tiers to custom int64-indexed CE so upstream Liger CE never hits >= 2^31 elems.
            want_xl = use_custom_ce and want_large and full_logits_bytes > up_large_budget
            want_xxl = want_xl and up_xxl_budget > 0 and full_logits_bytes > up_xl_budget
            min_cached = (
                up_xxl_min
                if want_xxl
                else (
                    up_xl_min
                    if want_xl
                    else (
                        up_large_min if want_large else (up_med_min if can_upgrade else _FLCE_LOW_VRAM_MIN_FREE_BYTES)
                    )
                )
            )
            if want_xxl and cached_free >= up_xxl_min:
                logits_budget = up_xxl_budget
            elif want_xl and not want_xxl and cached_free >= up_xl_min:
                logits_budget = up_xl_budget
            elif want_large and not want_xl and cached_free >= up_large_min:
                logits_budget = up_large_budget
            elif can_upgrade and not want_large and cached_free >= up_med_min:
                logits_budget = up_med_budget
            elif cached_free < min_cached:
                dev_idx_flce = device.index if device.index is not None else torch.cuda.current_device()
                flce_key = (
                    dev_idx_flce,
                    hidden_size,
                    vocab_size,
                    h_mm.element_size(),
                    weight_needs_grad,
                    gw_reserve,
                    use_custom_ce,
                    can_upgrade,
                    want_large,
                    want_xl,
                    want_xxl,
                )
                cached_entry = _flce_budget_cache.get(flce_key)
                if (
                    cached_entry is not None
                    and cur_alloc <= cached_entry[1] + (1 << 30)
                    and cur_reserved <= cached_entry[2] + (1 << 30)
                ):
                    logits_budget = cached_entry[0]
                else:
                    cuda_free, _ = torch.cuda.mem_get_info(device)
                    live_free = max(0, raw_cached_free + cuda_free - gw_reserve)
                    evicted = False
                    # Step FLCE down to 256 MiB before evicting a 1.9-3.8 GiB persistent frozen expert bank; only evict
                    # when free VRAM drops below _FLCE_TIGHT_VRAM_MIN_FREE_BYTES (768 MiB).
                    if live_free < _FLCE_TIGHT_VRAM_MIN_FREE_BYTES and evict_persistent_for_headroom(
                        device, _FLCE_TIGHT_VRAM_MIN_FREE_BYTES + gw_reserve
                    ):
                        evicted = True
                        cur_alloc, cur_reserved, _, _ = read_cuda_memory_watermarks(device, need_peak_alloc=False)
                        raw_cached_free = max(0, cur_reserved - cur_alloc)
                        cuda_free, _ = torch.cuda.mem_get_info(device)
                        live_free = max(0, raw_cached_free + cuda_free - gw_reserve)
                    selected_min = _FLCE_LOW_VRAM_MIN_FREE_BYTES
                    if want_xxl and not evicted and live_free >= up_xxl_min:
                        logits_budget = up_xxl_budget
                        selected_min = up_xxl_min
                    elif want_xl and not evicted and live_free >= up_xl_min:
                        logits_budget = up_xl_budget
                        selected_min = up_xl_min
                    elif want_large and not evicted and live_free >= up_large_min:
                        logits_budget = up_large_budget
                        selected_min = up_large_min
                    elif can_upgrade and not evicted and live_free >= up_med_min:
                        logits_budget = up_med_budget
                        selected_min = up_med_min
                    elif live_free < _FLCE_TIGHT_VRAM_MIN_FREE_BYTES:
                        logits_budget = _FLCE_TIGHT_VRAM_BUDGET_BYTES
                    elif live_free < _FLCE_LOW_VRAM_MIN_FREE_BYTES:
                        logits_budget = _FLCE_LOW_VRAM_BUDGET_BYTES
                    seen_flce = _flce_budget_probe_count.get(flce_key, 0) + 1
                    if len(_flce_budget_probe_count) >= _VP_BUDGET_CACHE_CAP:
                        _flce_budget_probe_count.clear()
                        _flce_budget_cache.clear()
                    _flce_budget_probe_count[flce_key] = seen_flce
                    if seen_flce >= 2 and not evicted and live_free >= selected_min + (2 << 30):
                        _flce_budget_cache[flce_key] = (logits_budget, cur_alloc, cur_reserved)

        chunk_size = _flce_chunk_size(
            active_rows, hidden_size, vocab_size, h_mm.element_size(), budget_bytes=logits_budget
        )
        use_mm_out = _supports_mm_out(h_mm, w_mm)
        storage_rows = (
            triton.cdiv(chunk_size, _FLCE_WORK_ROWS_ALIGN) * _FLCE_WORK_ROWS_ALIGN
            if (pad_compacted_mm and chunk_size > 0)
            else chunk_size
        )
        logits_storage = (
            torch.empty((storage_rows, vocab_size), dtype=h_mm.dtype, device=device)
            if use_mm_out and (b_mm is None or b_mm.dtype == h_mm.dtype)
            else None
        )
        sm_major = _cuda_major(device_idx) if device.type == "cuda" else 0
        is_single_chunk = active_rows <= chunk_size
        can_segmented_bf16_dw = (
            want_grad_weight
            and is_single_chunk
            and 0 < active_rows <= (1 << 30)
            and weight.dtype == torch.bfloat16
            and h_mm.dtype == torch.bfloat16
            and (b_mm is None or b_mm.dtype == torch.bfloat16)
            and sm_major >= 8
        )
        if use_custom_ce:
            softcap_val = 0.0 if softcap is None else float(softcap)
            inv_softcap = (logit_scale / softcap_val) if softcap is not None else 0.0
            bounded_softcap = (
                softcap is not None
                and 0.0 < softcap_val <= 60.0
                and 0 < valid_cols <= 16_777_216
                and math.isfinite(logit_scale)
            )
            single_pass_unnorm = (
                bounded_softcap
                and softcap_val <= (35.0 if weight_needs_grad else 45.0)
                and valid_cols <= (1 << 20)
                and needs_any_grad
                and (input_requires_grad or weight_needs_grad)
                and not bias_needs_grad
                and (not weight_needs_grad or not torch.are_deterministic_algorithms_enabled())
                and hidden.dtype in (torch.bfloat16, torch.float32)
                and h_mm.dtype in (torch.bfloat16, torch.float32)
                and (not want_grad_weight or gw_req_dtype == torch.float32 or can_segmented_bf16_dw)
                and (not input_requires_grad or w_mm.stride(-1) == 1)
            )
            single_pass_pre_scale = (
                single_pass_unnorm and logit_scale > 0.0 and (has_denom or grad_out_guess != 1.0 or logit_scale != 1.0)
            )
            if single_pass_pre_scale:
                scale_num = grad_out_guess * float(logit_scale)
                if denom is not None:
                    dlogits_scale = scale_num / denom
                elif denom_f is not None:
                    dlogits_scale = torch.full((), scale_num / denom_f, dtype=torch.float32, device=device)
                else:
                    dlogits_scale = torch.full((), scale_num, dtype=torch.float32, device=device)
            max_block = _SOFTCAP_CE_SINGLE_PASS_BLOCK_SIZE if single_pass_unnorm else _SOFTCAP_CE_BLOCK_SIZE
            block_size = min(max_block, triton.next_power_of_2(vocab_size))
            custom_num_warps = 8 if (block_size >= 4096 or (single_pass_unnorm and block_size >= 2048)) else 4
        else:
            block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab_size))
            bounded_softcap = False
            single_pass_unnorm = False
            single_pass_pre_scale = False
        use_segmented_bf16_dw = single_pass_unnorm and can_segmented_bf16_dw
        grad_weight = (
            torch.empty(weight.shape, dtype=(torch.bfloat16 if use_segmented_bf16_dw else gw_req_dtype), device=device)
            if want_grad_weight
            else None
        )
        if active_rows == 0 and grad_weight is not None:
            grad_weight.zero_()
        folded_pre_scale = has_dlogits_scale or single_pass_pre_scale
        inv_d_1d = torch.empty((active_rows,), dtype=torch.float32, device=device) if single_pass_unnorm else None
        dy_coeff_1d = torch.empty((active_rows,), dtype=torch.float32, device=device) if single_pass_unnorm else None
        h_scaled_storage = (
            torch.empty((chunk_size, hidden_size), dtype=h_mm.dtype, device=device)
            if (single_pass_unnorm and grad_weight is not None)
            else None
        )
        h_target_storage = (
            torch.empty((chunk_size, hidden_size), dtype=grad_weight.dtype, device=device)
            if (single_pass_unnorm and grad_weight is not None and not use_segmented_bf16_dw)
            else None
        )

        can_async_dw = (
            allow_async_dw
            and grad_weight is not None
            and grad_bias is None
            and device.type == "cuda"
            and vocab_size >= 65536
            and active_rows >= 256
            and uses_ep_async_dw()
            and weight.is_leaf
            and type(weight) is nn.Parameter
            and not hasattr(weight, "_local_tensor")
            and not weight._backward_hooks
            and not getattr(weight, "_post_accumulate_grad_hooks", None)
            and not torch.compiler.is_compiling()
            and not is_cuda_stream_capturing()
            and not torch.are_deterministic_algorithms_enabled()
            and not torch.is_anomaly_enabled()
        )
        async_dw = False

        for start_idx in range(0, active_rows, chunk_size):
            end_idx = min(start_idx + chunk_size, active_rows)
            chunk_rows = end_idx - start_idx
            pad_rows = (
                triton.cdiv(chunk_rows, _FLCE_WORK_ROWS_ALIGN) * _FLCE_WORK_ROWS_ALIGN
                if (pad_compacted_mm and logits_storage is not None and chunk_rows % _FLCE_WORK_ROWS_ALIGN != 0)
                else chunk_rows
            )
            if valid_idx is not None:
                idx_chunk = valid_idx[start_idx:end_idx]
                if pad_rows > chunk_rows:
                    hidden_chunk = torch.empty((pad_rows, hidden_size), dtype=h_mm.dtype, device=device)
                    torch.index_select(h_mm, 0, idx_chunk, out=hidden_chunk[:chunk_rows])
                    hidden_chunk[chunk_rows:].zero_()
                else:
                    hidden_chunk = h_mm.index_select(0, idx_chunk)
                target_chunk = target.index_select(0, idx_chunk)
            else:
                hidden_chunk = h_mm[start_idx:end_idx]
                target_chunk = target[start_idx:end_idx]
            if logits_storage is not None:
                logits_mm = logits_storage[:pad_rows]
                if b_mm is not None:
                    torch.addmm(b_mm, hidden_chunk, w_mm.t(), out=logits_mm)
                else:
                    torch.mm(hidden_chunk, w_mm.t(), out=logits_mm)
                logits_chunk = logits_mm[:chunk_rows]
            else:
                logits_chunk = hidden_chunk @ w_mm.t()
                if b_mm is not None:
                    logits_chunk = logits_chunk + b_mm
                if not logits_chunk.is_contiguous():
                    logits_chunk = logits_chunk.contiguous()
                logits_mm = logits_chunk

            loss_slice = loss_1d[start_idx:end_idx]
            acc_slice = token_accuracy_1d[start_idx:end_idx] if return_token_accuracy else None
            pred_slice = predicted_tokens_1d[start_idx:end_idx] if return_predicted_tokens else None
            inv_d_slice = inv_d_1d[start_idx:end_idx] if inv_d_1d is not None else None
            dy_coeff_slice = dy_coeff_1d[start_idx:end_idx] if dy_coeff_1d is not None else None

            if use_custom_ce and single_pass_unnorm:
                acc_arg = acc_slice if return_token_accuracy else loss_slice
                pred_arg = pred_slice if return_predicted_tokens else target_chunk
                dscale_arg = dlogits_scale if single_pass_pre_scale else loss_slice
                x_s = logits_chunk.stride(-2)
                y_s = target_chunk.stride(-1)
                l_s = loss_slice.stride(-1)
                a_s = acc_slice.stride(-1) if return_token_accuracy else 0
                p_s = pred_slice.stride(-1) if return_predicted_tokens else 0
                ce_gx = end_idx - start_idx
                ce_dev_idx = logits_chunk.device.index if logits_chunk.is_cuda else -1
                ce_align = (
                    (
                        logits_chunk.data_ptr()
                        | target_chunk.data_ptr()
                        | loss_slice.data_ptr()
                        | acc_arg.data_ptr()
                        | pred_arg.data_ptr()
                        | inv_d_slice.data_ptr()
                        | dy_coeff_slice.data_ptr()
                        | dscale_arg.data_ptr()
                        | x_s
                    )
                    & 15
                ) | ((x_s | y_s | l_s | a_s | p_s | vocab_size | valid_cols) >> 31)
                if ignore_index < -(1 << 31) or ignore_index >= (1 << 31):
                    ce_align |= 1
                ce_key = (
                    _single_pass_softcap_ce_kernel,
                    ce_dev_idx,
                    logits_chunk.dtype,
                    target_chunk.dtype,
                    loss_slice.dtype,
                    acc_arg.dtype,
                    pred_arg.dtype,
                    inv_d_slice.dtype,
                    dy_coeff_slice.dtype,
                    dscale_arg.dtype,
                    return_token_accuracy,
                    return_predicted_tokens,
                    single_pass_pre_scale,
                    block_size,
                    custom_num_warps,
                )
                ce_args = (
                    logits_chunk,
                    x_s,
                    target_chunk,
                    y_s,
                    loss_slice,
                    l_s,
                    acc_arg,
                    a_s,
                    pred_arg,
                    p_s,
                    inv_d_slice,
                    dy_coeff_slice,
                    dscale_arg,
                    vocab_size,
                    valid_cols,
                    ignore_index,
                    softcap_val,
                    inv_softcap,
                )
                if not try_direct_launch(
                    _single_pass_softcap_ce_kernel, ce_gx, 1, 1, ce_key, ce_dev_idx, ce_align, ce_args
                ):
                    launch_triton_kernel(
                        _single_pass_softcap_ce_kernel,
                        (ce_gx,),
                        ce_key,
                        ce_dev_idx,
                        ce_align,
                        ce_args,
                        {
                            "RETURN_TOKEN_ACCURACY": return_token_accuracy,
                            "RETURN_PREDICTED_TOKENS": return_predicted_tokens,
                            "HAS_DLOGITS_SCALE": single_pass_pre_scale,
                            "BLOCK_SIZE": block_size,
                            "num_warps": custom_num_warps,
                        },
                    )
            elif use_custom_ce:
                acc_arg = acc_slice if return_token_accuracy else loss_slice
                pred_arg = pred_slice if return_predicted_tokens else target_chunk
                inv_d_arg = inv_d_slice if inv_d_slice is not None else loss_slice
                dscale_arg = dlogits_scale if has_dlogits_scale else loss_slice
                x_s = logits_chunk.stride(-2)
                y_s = target_chunk.stride(-1)
                l_s = loss_slice.stride(-1)
                a_s = acc_slice.stride(-1) if return_token_accuracy else 0
                p_s = pred_slice.stride(-1) if return_predicted_tokens else 0
                d_s = inv_d_slice.stride(-1) if inv_d_slice is not None else 0
                ce_gx = end_idx - start_idx
                ce_dev_idx = logits_chunk.device.index if logits_chunk.is_cuda else -1
                ce_align = (
                    (
                        logits_chunk.data_ptr()
                        | target_chunk.data_ptr()
                        | loss_slice.data_ptr()
                        | acc_arg.data_ptr()
                        | pred_arg.data_ptr()
                        | inv_d_arg.data_ptr()
                        | dscale_arg.data_ptr()
                        | x_s
                    )
                    & 15
                ) | ((x_s | y_s | l_s | a_s | p_s | d_s | vocab_size | valid_cols) >> 31)
                if ignore_index < -(1 << 31) or ignore_index >= (1 << 31):
                    ce_align |= 1
                ce_key = (
                    _softcap_scale_ce_kernel,
                    ce_dev_idx,
                    logits_chunk.dtype,
                    target_chunk.dtype,
                    loss_slice.dtype,
                    acc_arg.dtype,
                    pred_arg.dtype,
                    inv_d_arg.dtype,
                    dscale_arg.dtype,
                    softcap is not None,
                    bounded_softcap,
                    single_pass_unnorm,
                    return_token_accuracy,
                    return_predicted_tokens,
                    needs_any_grad,
                    has_dlogits_scale,
                    block_size,
                    custom_num_warps,
                )
                ce_args = (
                    logits_chunk,
                    x_s,
                    target_chunk,
                    y_s,
                    loss_slice,
                    l_s,
                    acc_arg,
                    a_s,
                    pred_arg,
                    p_s,
                    inv_d_arg,
                    d_s,
                    dscale_arg,
                    vocab_size,
                    valid_cols,
                    ignore_index,
                    softcap_val,
                    float(logit_scale),
                    inv_softcap,
                )
                if not try_direct_launch(_softcap_scale_ce_kernel, ce_gx, 1, 1, ce_key, ce_dev_idx, ce_align, ce_args):
                    launch_triton_kernel(
                        _softcap_scale_ce_kernel,
                        (ce_gx,),
                        ce_key,
                        ce_dev_idx,
                        ce_align,
                        ce_args,
                        {
                            "HAS_SOFTCAP": softcap is not None,
                            "BOUNDED_SOFTCAP": bounded_softcap,
                            "SINGLE_PASS_UNNORM": single_pass_unnorm,
                            "RETURN_TOKEN_ACCURACY": return_token_accuracy,
                            "RETURN_PREDICTED_TOKENS": return_predicted_tokens,
                            "HAS_GRADIENTS": needs_any_grad,
                            "HAS_DLOGITS_SCALE": has_dlogits_scale,
                            "BLOCK_SIZE": block_size,
                            "num_warps": custom_num_warps,
                        },
                    )
            else:
                ce_num_warps = _ce_num_warps(device_idx, logits_chunk.element_size())
                liger_cross_entropy_kernel[(end_idx - start_idx,)](
                    X_ptr=logits_chunk,
                    X_stride=logits_chunk.stride(-2),
                    Y_ptr=target_chunk,
                    Y_stride=target_chunk.stride(-1),
                    weight_ptr=None,
                    loss_ptr=loss_slice,
                    z_loss_ptr=None,
                    loss_stride=loss_slice.stride(-1),
                    token_accuracy_ptr=acc_slice,
                    token_accuracy_stride=acc_slice.stride(-1) if return_token_accuracy else 0,
                    predicted_tokens_ptr=pred_slice,
                    predicted_tokens_stride=pred_slice.stride(-1) if return_predicted_tokens else 0,
                    n_cols=vocab_size,
                    n_non_ignore=1,
                    sum_non_ignore_weight=1,
                    ignore_index=ignore_index,
                    weight_sum=0.0,
                    lse_square_scale=0.0,
                    label_smoothing=0.0,
                    reduction="sum",
                    softcap=softcap,
                    RETURN_Z_LOSS=False,
                    RETURN_TOKEN_ACCURACY=return_token_accuracy,
                    RETURN_PREDICTED_TOKENS=return_predicted_tokens,
                    BLOCK_SIZE=block_size,
                    HAS_WEIGHT=False,
                    HAS_SOFTCAPPING=False,
                    HAS_GRADIENTS=needs_any_grad,
                    num_warps=ce_num_warps,
                )

            if input_requires_grad:
                if use_mm_out and logits_chunk.dtype == grad_input.dtype:
                    if pad_rows > chunk_rows and start_idx + pad_rows <= grad_input_rows:
                        torch.mm(logits_mm, w_mm, out=grad_input_storage[start_idx : start_idx + pad_rows])
                    else:
                        torch.mm(logits_chunk, w_mm, out=grad_input[start_idx:end_idx])
                else:
                    grad_input[start_idx:end_idx] = logits_chunk @ w_mm
                if single_pass_unnorm:
                    _finish_single_pass_grad_input(
                        grad_input[start_idx:end_idx],
                        w_mm,
                        target_chunk,
                        inv_d_slice,
                        dy_coeff_slice,
                        ignore_index,
                        no_ignore=(valid_idx is not None),
                    )

            if grad_weight is not None:
                use_padded_dw = pad_rows > chunk_rows and not single_pass_unnorm
                grad_logits_t = logits_mm.t() if use_padded_dw else logits_chunk.t()
                is_first = start_idx == 0
                run_dw_async = can_async_dw and (end_idx == active_rows)
                if run_dw_async:
                    overlap_stream = get_lm_head_overlap_stream(device)
                    default_stream = torch.cuda.current_stream(device)
                    overlap_stream.wait_stream(default_stream)
                    grad_logits_t.record_stream(overlap_stream)
                    hidden_chunk.record_stream(overlap_stream)
                    target_chunk.record_stream(overlap_stream)
                    if inv_d_slice is not None:
                        inv_d_slice.record_stream(overlap_stream)
                    if dy_coeff_slice is not None:
                        dy_coeff_slice.record_stream(overlap_stream)
                    if h_scaled_storage is not None:
                        h_scaled_storage.record_stream(overlap_stream)
                    if h_target_storage is not None:
                        h_target_storage.record_stream(overlap_stream)
                    grad_weight.record_stream(overlap_stream)
                    dw_ctx = torch.cuda.stream(overlap_stream)
                else:
                    dw_ctx = contextlib.nullcontext()
                with dw_ctx:
                    if single_pass_unnorm:
                        h_unpadded = hidden_chunk[:chunk_rows] if pad_rows > chunk_rows else hidden_chunk
                        h_scaled_chunk = h_scaled_storage[:chunk_rows]
                        h_target_chunk = h_target_storage[:chunk_rows] if h_target_storage is not None else None
                        _scale_hidden_for_single_pass_dw(
                            h_unpadded,
                            h_scaled_chunk,
                            h_target_chunk,
                            target_chunk,
                            inv_d_slice,
                            dy_coeff_slice,
                            ignore_index,
                            no_ignore=(valid_idx is not None),
                        )
                        h_for_mm = h_scaled_chunk
                    else:
                        h_for_mm = hidden_chunk if use_padded_dw else hidden_chunk[:chunk_rows]
                    if (
                        sm_major >= 8
                        and grad_weight.dtype == torch.float32
                        and grad_logits_t.dtype in (torch.float16, torch.bfloat16)
                    ):
                        h_in = h_for_mm if h_for_mm.dtype == grad_logits_t.dtype else h_for_mm.to(grad_logits_t.dtype)
                        if is_first:
                            torch.mm(grad_logits_t, h_in, out_dtype=torch.float32, out=grad_weight)
                        else:
                            torch.addmm(grad_weight, grad_logits_t, h_in, out_dtype=torch.float32, out=grad_weight)
                    elif (
                        sm_major >= 8
                        and grad_logits_t.dtype in (torch.float16, torch.bfloat16)
                        and grad_weight.dtype == grad_logits_t.dtype
                    ):
                        h_in = h_for_mm if h_for_mm.dtype == grad_logits_t.dtype else h_for_mm.to(grad_logits_t.dtype)
                        if is_first:
                            torch.mm(grad_logits_t, h_in, out=grad_weight)
                        else:
                            torch.addmm(grad_weight, grad_logits_t, h_in, out=grad_weight)
                    else:
                        prod = torch.mm(grad_logits_t, h_for_mm).to(grad_weight.dtype)
                        if is_first:
                            grad_weight.copy_(prod)
                        else:
                            grad_weight.add_(prod)
                    if single_pass_unnorm:
                        if use_segmented_bf16_dw:
                            _segmented_target_add_grad_weight(
                                grad_weight,
                                hidden_chunk[:chunk_rows] if pad_rows > chunk_rows else hidden_chunk,
                                target_chunk,
                                dy_coeff_slice,
                                ignore_index,
                                no_ignore=(valid_idx is not None),
                            )
                        else:
                            target_idx = (
                                target_chunk
                                if valid_idx is not None
                                else torch.where(target_chunk == ignore_index, 0, target_chunk)
                            )
                            if target_idx.dtype != torch.int64:
                                target_idx = target_idx.to(torch.int64)
                            grad_weight.index_add_(0, target_idx, h_target_chunk)
                    if run_dw_async:
                        if grad_weight.dtype != weight.dtype:
                            grad_weight = grad_weight.to(weight.dtype)
                        grad_weight.record_stream(default_stream)
                        async_dw = True

            if grad_bias is not None:
                if start_idx == 0:
                    torch.sum(logits_chunk, dim=0, dtype=grad_bias.dtype, out=grad_bias)
                else:
                    torch.add(grad_bias, logits_chunk.sum(dim=0, dtype=grad_bias.dtype), out=grad_bias)

        del logits_storage, h_scaled_storage, h_target_storage, w_mm, h_mm, b_mm, inv_d_1d, dy_coeff_1d

        if denom is not None:
            loss = torch.sum(loss_1d) / denom
        elif denom_f is not None:
            loss = torch.sum(loss_1d) / denom_f
        else:
            loss = torch.sum(loss_1d)

        if valid_idx is not None:
            active_rows_f = float(active_rows)
            token_accuracy = (torch.sum(token_accuracy_1d) / active_rows_f) if return_token_accuracy else None
            if return_predicted_tokens:
                predicted_tokens = torch.full((n_rows,), -1, dtype=torch.int64, device=device)
                idx_i64 = valid_idx if valid_idx.dtype == torch.int64 else valid_idx.to(torch.int64)
                predicted_tokens.index_copy_(0, idx_i64, predicted_tokens_1d)
            else:
                predicted_tokens = None
            if grad_input is not None:
                if row_to_compact is None:
                    idx_dtype = torch.int32 if n_rows <= 2_000_000_000 else torch.int64
                    row_to_compact = torch.full((n_rows,), -1, dtype=idx_dtype, device=device)
                    row_to_compact.scatter_(
                        0,
                        valid_idx if valid_idx.dtype == torch.int64 else valid_idx.to(torch.int64),
                        torch.arange(active_rows, dtype=idx_dtype, device=device),
                    )
                saved_idx = row_to_compact
            else:
                saved_idx = None
            ctx.compact_meta = (
                n_rows,
                hidden_size,
                hidden.dtype,
                device,
                weight.shape,
                weight.dtype,
                None if bias is None else bias.shape,
                None if bias is None else bias.dtype,
                input_requires_grad,
                weight_needs_grad and needs_any_grad,
                bias_needs_grad and needs_any_grad,
                active_rows,
                1.0 if (folded_pre_scale or denom is not None or denom_f is None) else denom_f,
            )
        else:
            token_accuracy = (torch.sum(token_accuracy_1d) / valid_count) if return_token_accuracy else None
            predicted_tokens = predicted_tokens_1d if return_predicted_tokens else None
            saved_idx = target if grad_input is not None else None
            ctx.compact_meta = None

        if grad_weight is not None and not async_dw and grad_weight.dtype != weight.dtype:
            grad_weight = grad_weight.to(weight.dtype)
        if grad_bias is not None and grad_bias.dtype != bias.dtype:
            grad_bias = grad_bias.to(bias.dtype)

        ctx.save_for_backward(
            grad_input.detach() if grad_input is not None else None,
            grad_weight.detach() if grad_weight is not None else None,
            grad_bias.detach() if grad_bias is not None else None,
            None if folded_pre_scale else denom,
            saved_idx,
            None,
        )
        ctx.ignore_index = ignore_index
        ctx.logit_scale = logit_scale
        ctx.folded_pre_scale = folded_pre_scale
        ctx.grad_out_guess = grad_out_guess if folded_pre_scale else 1.0
        ctx.async_dw = async_dw
        ctx.async_dw_weight_ref = weakref.ref(weight) if async_dw else None
        ctx.async_dw_device = device if async_dw else None
        return loss, token_accuracy, predicted_tokens

    @staticmethod
    @amp_custom_bwd
    def backward(ctx, grad_output: torch.Tensor, _grad_acc, _grad_pred):
        grad_input, grad_weight, grad_bias, denom, target_or_idx, inv_d_1d = ctx.saved_tensors
        if ctx.compact_meta is not None:
            (
                n_rows,
                hidden_size,
                hidden_dtype,
                device,
                weight_shape,
                weight_dtype,
                bias_shape,
                bias_dtype,
                need_input,
                need_weight,
                need_bias,
                n_valid,
                compact_denom,
            ) = ctx.compact_meta
            if ctx.folded_pre_scale:
                scale = (
                    grad_output.float() if ctx.grad_out_guess == 1.0 else (grad_output.float() / ctx.grad_out_guess)
                )
            else:
                if denom is not None:
                    scale = grad_output.float() / denom
                else:
                    scale = grad_output.float() if compact_denom == 1.0 else (grad_output.float() / compact_denom)
                if ctx.logit_scale != 1.0:
                    scale = scale * ctx.logit_scale
            if n_valid == 0:
                if need_input:
                    grad_input = torch.empty((n_rows, hidden_size), device=device, dtype=hidden_dtype)
                    _fill_zero_or_nan(grad_input, scale)
                if need_weight:
                    grad_weight = torch.empty(weight_shape, device=device, dtype=weight_dtype)
                    _fill_zero_or_nan(grad_weight, scale)
                if need_bias and bias_shape is not None and bias_dtype is not None:
                    grad_bias = torch.empty(bias_shape, device=device, dtype=bias_dtype)
                    _fill_zero_or_nan(grad_bias, scale)
                return (
                    grad_input,
                    grad_weight,
                    None,
                    grad_bias,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            if grad_input is not None and target_or_idx is not None:
                if (
                    device.type == "cuda"
                    and not torch.cuda.is_current_stream_capturing()
                    and not torch.compiler.is_compiling()
                    and torch.cuda.get_sync_debug_mode() == 0
                ):
                    evict_persistent_for_headroom(
                        device, n_rows * hidden_size * grad_input.element_size() + (512 << 20)
                    )
                full_grad_input = torch.empty((n_rows, hidden_size), device=device, dtype=grad_input.dtype)
                _scatter_or_zero_rows(grad_input, full_grad_input, target_or_idx, scale, row_scale=inv_d_1d)
                grad_input = full_grad_input
            if grad_weight is not None:
                _finish_lm_head_grad_weight(ctx, grad_weight, scale)
            if grad_bias is not None:
                _scale_flat_or_2d(grad_bias, scale)
            return (
                grad_input,
                grad_weight,
                None,
                grad_bias,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        if ctx.folded_pre_scale:
            scale = grad_output.float() if ctx.grad_out_guess == 1.0 else (grad_output.float() / ctx.grad_out_guess)
        else:
            scale = grad_output.float() if denom is None else (grad_output.float() / denom)
            if ctx.logit_scale != 1.0:
                scale = scale * ctx.logit_scale
        if grad_input is not None:
            _scale_rows_skip_ignored(grad_input, target_or_idx, scale, ctx.ignore_index, row_scale=inv_d_1d)
        if grad_weight is not None:
            _finish_lm_head_grad_weight(ctx, grad_weight, scale)
        if grad_bias is not None:
            _scale_flat_or_2d(grad_bias, scale)
        return (
            grad_input,
            grad_weight,
            None,
            grad_bias,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _select_active_rows(target: torch.Tensor, ignore_index: int) -> tuple[torch.Tensor | None, int | None]:
    """Select active (non-ignored) row indices for FLCE compaction, staying sync-free under ``sync_debug_mode``."""
    n_rows = target.numel()
    if n_rows < _FLCE_COMPACT_MIN_ROWS or torch.compiler.is_compiling():
        return None, None
    if target.is_cuda and (torch.cuda.get_sync_debug_mode() != 0 or torch.cuda.is_current_stream_capturing()):
        return None, None
    active_idx = torch.nonzero(target.reshape(-1) != ignore_index, as_tuple=True)[0]
    return active_idx, int(active_idx.shape[0])


def _consume_stashed_precomputed_active(
    target: torch.Tensor,
) -> _PrecompactedLabels | tuple[torch.Tensor | None, int | None, int] | None:
    global _stashed_precomputed_active
    stashed = _stashed_precomputed_active
    if stashed is None:
        return None
    ptr, numel, dev, active_or_pre, n_valid = stashed
    if target.data_ptr() == ptr and target.numel() == numel and target.device == dev:
        _stashed_precomputed_active = None
        if isinstance(active_or_pre, _PrecompactedLabels):
            return active_or_pre
        return active_or_pre, n_valid, numel
    return None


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
    if precomputed_active is None:
        precomputed_active = _consume_stashed_precomputed_active(target)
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
        scope_model_ref = getattr(_async_lm_head_dw_tls, "model_ref", None)
        scope_model = scope_model_ref() if scope_model_ref is not None else None
        allow_async_dw = torch.is_grad_enabled() and _allow_model_async_lm_head_dw(scope_model, w)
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
            None,
            precomputed_active,
            loss_divisor,
            allow_async_dw,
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
    if labels.shape[-1] > 1:
        shift_labels[..., :-1].copy_(labels[..., 1:])
    if labels.shape[-1] > 0:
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
    flat_hidden = hidden_states.reshape(-1, hidden_size)
    flat_targets = shift_labels.reshape(-1).to(flat_hidden.device)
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


def _wrap_upstream_lce_forward(orig_forward: Callable) -> Callable:
    """Wrap an upstream Liger ``lce_forward`` to hoist ``_shift_causal_labels``, ``resolve_flash_mask_check``, and
    ``_select_active_rows`` before the backbone runs, avoiding a mid-forward mask sync and end-of-forward queue drain."""
    if getattr(orig_forward, _UPSTREAM_LCE_HOIST_ATTR, False):
        return orig_forward
    sig = inspect.signature(orig_forward)
    params = sig.parameters
    has_shift_labels = "shift_labels" in params
    var_kw_name = next((n for n, p in params.items() if p.kind is inspect.Parameter.VAR_KEYWORD), None)
    if "labels" not in params or not (has_shift_labels or var_kw_name is not None):
        return orig_forward
    has_skip_logits = "skip_logits" in params
    has_logits_to_keep = "logits_to_keep" in params
    has_attention_mask = "attention_mask" in params

    # Upgrade delegated upstream Liger lce_forward's module-global LigerForCausalLMLoss to Halo's sync-free version
    # so num_items_in_batch forwards into zero-FLOP Pass-2 grad-scale folding and avoids per-step inspect.signature.
    orig_globals = getattr(orig_forward, "__globals__", None)
    if isinstance(orig_globals, dict) and orig_globals.get("LigerForCausalLMLoss") is _UPSTREAM_CAUSAL_LM_LOSS:
        orig_globals["LigerForCausalLMLoss"] = LigerForCausalLMLoss

    @functools.wraps(orig_forward)
    def hoisted_lce_forward(self, *args, **kwargs):
        global _stashed_precomputed_active
        if not self.training:
            return orig_forward(self, *args, **kwargs)
        bound = sig.bind_partial(self, *args, **kwargs)
        arguments = bound.arguments
        skip_logits = arguments.get("skip_logits") if has_skip_logits else None
        logits_to_keep = arguments.get("logits_to_keep", 0) if has_logits_to_keep else 0
        labels = arguments.get("labels")
        extra_kw = arguments.get(var_kw_name) if var_kw_name is not None else None
        shift_labels = (
            arguments.get("shift_labels")
            if has_shift_labels
            else (extra_kw.get("shift_labels") if extra_kw is not None else None)
        )
        if (
            skip_logits is False
            or not (isinstance(logits_to_keep, int) and logits_to_keep == 0)
            or (labels is None and shift_labels is None)
        ):
            return orig_forward(self, *args, **kwargs)
        ignore_index = (
            arguments.get("ignore_index")
            if "ignore_index" in arguments
            else (extra_kw.get("ignore_index", LABEL_IGNORE_INDEX) if extra_kw is not None else LABEL_IGNORE_INDEX)
        )
        target_tensor = shift_labels if shift_labels is not None else labels
        if not torch.is_tensor(target_tensor) or not target_tensor.is_cuda:
            return orig_forward(self, *args, **kwargs)
        if shift_labels is None:
            shift_labels = _shift_causal_labels(labels, ignore_index)
            if has_shift_labels:
                arguments["shift_labels"] = shift_labels
            else:
                arguments[var_kw_name] = {**(extra_kw or {}), "shift_labels": shift_labels}
        elif not shift_labels.is_contiguous():
            shift_labels = shift_labels.contiguous()
            if has_shift_labels:
                arguments["shift_labels"] = shift_labels
            else:
                arguments[var_kw_name] = {**(extra_kw or {}), "shift_labels": shift_labels}
        attention_mask = arguments.get("attention_mask") if has_attention_mask else None
        flat_targets = shift_labels.reshape(-1)
        if (
            flat_targets.device.type == "cuda"
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
            and torch.cuda.get_sync_debug_mode() == 0
        ):
            # Launch the 1-byte async flash-mask check BEFORE label compaction on the side stream so post-embed_tokens
            # never stalls behind CUB cumsum + scatter.
            if isinstance(attention_mask, torch.Tensor) and attention_mask.device == flat_targets.device:
                dev = (
                    flat_targets.device.index if flat_targets.device.index is not None else torch.cuda.current_device()
                )
                with _compact_lock:
                    side = _compact_streams.get(dev)
                    if side is None:
                        side = torch.cuda.Stream(device=flat_targets.device)
                        _compact_streams[dev] = side
                side.wait_stream(torch.cuda.current_stream(flat_targets.device))
                start_async_flash_mask_check(attention_mask, side)
            precompacted: _PrecompactedLabels | None = None
            if flat_targets.numel() >= _COMPACT_MIN_ROWS:
                precompacted = _launch_async_label_compaction(shift_labels, ignore_index)
            if precompacted is None:
                with _async_lm_head_dw_scope(self):
                    return orig_forward(*bound.args, **bound.kwargs)
            prev_stashed = _stashed_precomputed_active
            _stashed_precomputed_active = (
                flat_targets.data_ptr(),
                flat_targets.numel(),
                flat_targets.device,
                precompacted,
                None,
            )
            try:
                with _async_lm_head_dw_scope(self):
                    return orig_forward(*bound.args, **bound.kwargs)
            finally:
                _stashed_precomputed_active = prev_stashed
        flash_mask_check = resolve_flash_mask_check(attention_mask)
        active_idx, n_valid = _select_active_rows(flat_targets, ignore_index)
        if n_valid is None:
            return orig_forward(*bound.args, **bound.kwargs)
        if flash_mask_check is not None:
            ensure_flash_mask_memo(*flash_mask_check)
        prev_stashed = _stashed_precomputed_active
        _stashed_precomputed_active = (
            flat_targets.data_ptr(),
            flat_targets.numel(),
            flat_targets.device,
            active_idx,
            n_valid,
        )
        try:
            return orig_forward(*bound.args, **bound.kwargs)
        finally:
            _stashed_precomputed_active = prev_stashed

    setattr(hoisted_lce_forward, _UPSTREAM_LCE_HOIST_ATTR, True)
    hoisted_lce_forward.__signature__ = sig
    return hoisted_lce_forward


def install_upstream_lce_pre_forward_hoist(module_or_model) -> None:
    """Install the pre-forward active-row and flash-mask hoist on upstream Liger ``lce_forward`` hooks on a modeling
    module or live model. Idempotent."""
    if isinstance(module_or_model, nn.Module):
        model = module_or_model
        bound_fwd = model.forward
        func = getattr(bound_fwd, "__func__", bound_fwd)
        if getattr(func, "__module__", "").startswith("liger_kernel.") and not getattr(
            func, _UPSTREAM_LCE_HOIST_ATTR, False
        ):
            wrapped = _wrap_upstream_lce_forward(func)
            if wrapped is not func:
                if "forward" in model.__dict__:
                    model.forward = MethodType(wrapped, model)
                else:
                    patch_layer_forward(type(model), wrapped)
        return
    for attr_val in vars(module_or_model).values():
        if not isinstance(attr_val, type) or not issubclass(attr_val, nn.Module):
            continue
        fwd = attr_val.__dict__.get("forward")
        if callable(fwd) and getattr(fwd, "__module__", "").startswith("liger_kernel."):
            wrapped = _wrap_upstream_lce_forward(fwd)
            if wrapped is not fwd:
                patch_layer_forward(attr_val, wrapped)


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


@contextlib.contextmanager
def _unsharded_frozen_head(head: nn.Module, *, reshard_on_exit: bool) -> Iterator[None]:
    """Synchronously unshard a frozen FSDP2-sharded ``lm_head`` around CUDA FLCE and immediately reshard it before
    backward, since Liger FLCE computes ``grad_input`` inside forward and never reads the head weight in backward."""
    weight = getattr(head, "weight", None)
    bias = getattr(head, "bias", None)
    sharded_frozen = (
        hasattr(head, "unshard")
        and hasattr(head, "reshard")
        and isinstance(weight, torch.Tensor)
        and not weight.requires_grad
        and (bias is None or not bias.requires_grad)
    )
    if sharded_frozen:
        head.unshard()
    try:
        yield
    finally:
        if sharded_frozen and reshard_on_exit:
            head.reshard()


def _aligned_kept_rows(
    transform: HeadTransform, weight: torch.Tensor, bias: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None, int | None]:
    """Slice ``weight``/``bias`` to a 64-row-aligned prefix (128B in bf16) when ``transform.vocab_size`` truncates a
    larger padded table so cuBLAS hits TMA TensorCore fast paths; returns ``valid_vocab`` to mask tail columns."""
    if transform.vocab_size is not None and weight.shape[0] > transform.vocab_size:
        padded_vocab = min(weight.shape[0], triton.cdiv(transform.vocab_size, _VOCAB_ALIGN) * _VOCAB_ALIGN)
        return weight[:padded_vocab], None if bias is None else bias[:padded_vocab], transform.vocab_size
    kept_w, kept_b = transform.kept_rows(weight, bias)
    return kept_w, kept_b, None


def _uses_unpad_stats(model: nn.Module) -> bool:
    """True when ``model`` or its wrapped ``language_model`` (e.g. VLM) runs whole-backbone Flash unpadding."""
    if getattr(model.forward, USES_UNPAD_STATS_ATTR, False):
        return True
    lang = getattr(model, "language_model", None)
    return lang is not None and getattr(lang.forward, USES_UNPAD_STATS_ATTR, False)


class _PackedKeptSelect(torch.autograd.Function):
    """Select ``[N_kept_active, H]`` kept-tail rows directly from packed ``[1, N_real, H]`` activations in forward
    and scatter gradients directly back to ``[1, N_real, H]`` with single-write zero-fill in backward."""

    @staticmethod
    def forward(ctx, packed: torch.Tensor, packed_sel: torch.Tensor, inv_packed: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(packed_sel, inv_packed)
        ctx.n_real = packed.shape[1]
        return packed.squeeze(0).index_select(0, packed_sel)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        packed_sel, inv_packed = ctx.saved_tensors
        grad_packed = scatter_active_rows(grad_out, packed_sel, inv_packed, ctx.n_real).unsqueeze(0)
        return grad_packed, None, None


def _build_active_row_maps_sync_free(mask_flat: torch.Tensor, n_active: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(active_idx [n_active], inv_idx [n_rows])`` from a 1-D CUDA bool mask whose active count is already
    known, with zero CUDA->CPU syncs."""
    n_rows = mask_flat.numel()
    mask_u8 = mask_flat.contiguous().to(dtype=torch.uint8)
    pos = torch.cumsum(mask_u8, dim=0, dtype=torch.int32)
    active_idx = torch.empty((n_active,), dtype=torch.int64, device=mask_flat.device)
    inv_idx = torch.empty((n_rows,), dtype=torch.int32, device=mask_flat.device)
    if n_rows > 0:
        gx = triton.cdiv(n_rows, _COMPACT_SCATTER_BLOCK)
        dev_idx = (mask_u8.device.index or 0) if mask_u8.is_cuda else -1
        align_or = ((mask_u8.data_ptr() | pos.data_ptr() | active_idx.data_ptr() | inv_idx.data_ptr()) & 15) | (
            n_rows >> 31
        )
        key = (_scatter_valid_indices_kernel, dev_idx, _COMPACT_SCATTER_BLOCK)
        args = (mask_u8, pos, active_idx, inv_idx, n_rows)
        if not try_direct_launch(_scatter_valid_indices_kernel, gx, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _scatter_valid_indices_kernel,
                (gx,),
                key,
                dev_idx,
                align_or,
                args,
                {"BLOCK_SIZE": _COMPACT_SCATTER_BLOCK},
            )
    return active_idx, inv_idx


class _FusedSoftcapCEInplace(torch.autograd.Function):
    """In-place softcap+scale cross-entropy over freshly projected 2-D CUDA logits ``[N, V]`` (used on TP-sharded
    full-width heads where ``lm_head`` owns the TP all-gather and backward reduction). Overwrites ``raw_logits`` in
    place with ``d(loss_sum)/d(raw_logits) / logit_scale`` when ``raw_logits.requires_grad and compute_grad`` is True;
    runs 1-pass forward-only without mutating ``raw_logits`` otherwise."""

    @staticmethod
    def forward(
        ctx,
        raw_logits: torch.Tensor,
        target: torch.Tensor,
        logit_scale: float,
        softcap: float,
        ignore_index: int,
        return_token_accuracy: bool,
        compute_grad: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = raw_logits if raw_logits.is_contiguous() else raw_logits.contiguous()
        tgt = target if target.is_contiguous() else target.contiguous()
        n_rows, vocab_size = logits.shape
        device = logits.device
        needs_grad = logits.requires_grad
        write_grad = needs_grad and compute_grad
        alloc = torch.empty if (n_rows > 0 and vocab_size > 0) else torch.zeros
        loss_1d = alloc((n_rows,), dtype=torch.float32, device=device)
        acc_1d = alloc((n_rows,), dtype=torch.float32, device=device) if return_token_accuracy else None
        if n_rows > 0 and vocab_size > 0:
            bounded_softcap = (
                0.0 < softcap <= 60.0
                and logits.dtype in (torch.bfloat16, torch.float32)
                and vocab_size <= 16_777_216
                and math.isfinite(logit_scale)
            )
            block_size = min(_SOFTCAP_CE_BLOCK_SIZE, triton.next_power_of_2(vocab_size))
            num_warps = 8 if block_size >= 4096 else 4
            acc_arg = acc_1d if acc_1d is not None else loss_1d
            x_s = logits.stride(-2)
            y_s = tgt.stride(-1)
            l_s = loss_1d.stride(-1)
            a_s = acc_1d.stride(-1) if acc_1d is not None else 0
            dev_idx = device.index if logits.is_cuda else -1
            align_or = ((logits.data_ptr() | tgt.data_ptr() | loss_1d.data_ptr() | acc_arg.data_ptr() | x_s) & 15) | (
                (x_s | y_s | l_s | a_s | vocab_size) >> 31
            )
            if ignore_index < -(1 << 31) or ignore_index >= (1 << 31):
                align_or |= 1
            ce_key = (
                _softcap_scale_ce_kernel,
                dev_idx,
                logits.dtype,
                tgt.dtype,
                loss_1d.dtype,
                acc_arg.dtype,
                tgt.dtype,
                loss_1d.dtype,
                loss_1d.dtype,
                True,
                bounded_softcap,
                False,
                return_token_accuracy,
                False,
                write_grad,
                False,
                block_size,
                num_warps,
            )
            ce_args = (
                logits,
                x_s,
                tgt,
                y_s,
                loss_1d,
                l_s,
                acc_arg,
                a_s,
                tgt,
                0,
                loss_1d,
                0,
                loss_1d,
                vocab_size,
                vocab_size,
                ignore_index,
                float(softcap),
                float(logit_scale),
                float(logit_scale) / float(softcap),
            )
            if not try_direct_launch(_softcap_scale_ce_kernel, n_rows, 1, 1, ce_key, dev_idx, align_or, ce_args):
                launch_triton_kernel(
                    _softcap_scale_ce_kernel,
                    (n_rows,),
                    ce_key,
                    dev_idx,
                    align_or,
                    ce_args,
                    {
                        "HAS_SOFTCAP": True,
                        "BOUNDED_SOFTCAP": bounded_softcap,
                        "SINGLE_PASS_UNNORM": False,
                        "RETURN_TOKEN_ACCURACY": return_token_accuracy,
                        "RETURN_PREDICTED_TOKENS": False,
                        "HAS_GRADIENTS": write_grad,
                        "HAS_DLOGITS_SCALE": False,
                        "BLOCK_SIZE": block_size,
                        "num_warps": num_warps,
                    },
                )
        if needs_grad:
            ctx.save_for_backward(logits.detach(), tgt)
        ctx.logit_scale = float(logit_scale)
        ctx.ignore_index = ignore_index
        loss_sum = loss_1d.sum()
        acc_sum = acc_1d.sum() if acc_1d is not None else None
        if acc_sum is not None:
            ctx.mark_non_differentiable(acc_sum)
        return loss_sum, acc_sum

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        grad_logits, target = ctx.saved_tensors
        scale = grad_loss.float() * ctx.logit_scale
        _scale_rows_skip_ignored(grad_logits, target, scale, ctx.ignore_index)
        return grad_logits, None, None, None, None, None, None


def _has_no_non_fsdp_head_hooks(head: nn.Module) -> bool:
    if nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks:
        return False
    for table in (
        head._forward_hooks,
        head._forward_pre_hooks,
        head._backward_hooks,
        head._backward_pre_hooks,
    ):
        for hook in table.values():
            mod = getattr(hook, "__module__", None) or getattr(type(hook), "__module__", "")
            if not (isinstance(mod, str) and mod.startswith("torch.distributed.fsdp")):
                return False
    return True


def _is_tp_sharded_full_head(head: nn.Module | None) -> bool:
    """True when ``head`` is a TP-sharded ``nn.Linear`` with Halo's local full-width forward installed (e.g.
    ``colwise_gather_output``), outside its own FSDP2 unit, with no PEFT wrapper or custom module hooks."""
    if (
        head is None
        or not isinstance(head, nn.Linear)
        or type(head).forward is not nn.Linear.forward
        or "forward" not in vars(head)
        or hasattr(head, "base_layer")
        or hasattr(head, TP_OUTPUT_SHARD_SIZE_ATTR)
        or hasattr(head, "unshard")
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or head._forward_hooks
        or head._forward_pre_hooks
        or head._backward_hooks
        or head._backward_pre_hooks
    ):
        return False
    w = getattr(head, "weight", None)
    if w is None or not w.is_cuda or getattr(w, "_local_tensor", None) is None:
        return False
    mesh_dims = getattr(getattr(w, "device_mesh", None), "mesh_dim_names", None) or ()
    return "tp" in mesh_dims


@triton.jit(
    do_not_specialize=["y_stride", "stats_stride", "v_start", "n_cols", "ignore_index", "softcap", "inv_softcap"]
)
def _vp_single_pass_softcap_ce_kernel(
    x_ptr,
    x_stride,
    y_ptr,
    y_stride,
    stats_ptr,
    stats_stride,
    dy_coeff_ptr,
    v_start,
    n_cols,
    ignore_index,
    softcap,
    inv_softcap,
    HAS_GRADIENTS: tl.constexpr,
    RETURN_TOKEN_ACCURACY: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-pass vocab-parallel bounded-softcap CE over one TP shard ``[C, V_local]``: writes unnormalized
    ``u = exp(eff) * (1 - tanh^2)`` in place when ``HAS_GRADIENTS`` and emits per-row ``[d_local, target_eff]``
    (plus ``[local_max_log2, local_y_best]`` for exact smallest-index cross-rank accuracy) for a tiny collective."""
    row = tl.program_id(0).to(tl.int64)
    row_ptr = x_ptr + row * x_stride
    x_dtype = x_ptr.dtype.element_ty
    y = tl.load(y_ptr + row * y_stride).to(tl.int64)
    y_local = y - v_start
    owns_y = (y != ignore_index) & (y_local >= 0) & (y_local < n_cols)
    softcap_log2 = softcap * _LOG2E
    x_y = tl.load(row_ptr + tl.where(owns_y, y_local, 0), mask=owns_y, other=0.0).to(tl.float32)
    t_y = _fast_tanh(x_y * inv_softcap)
    target_eff = tl.where(owns_y, softcap * t_y, 0.0)
    x_y_eff_log2 = tl.where(owns_y, softcap_log2 * t_y, -float("inf"))
    dy_c = tl.where(owns_y, -(1.0 - t_y * t_y), 0.0)

    offs = tl.arange(0, BLOCK_SIZE)
    d_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    if RETURN_TOKEN_ACCURACY:
        max_vec = tl.full((BLOCK_SIZE,), -float("inf"), dtype=tl.float32)
        beaten_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)

    full_end = (n_cols // BLOCK_SIZE) * BLOCK_SIZE
    for start in range(0, full_end, BLOCK_SIZE):
        tile_ptr = row_ptr + start
        x = tl.load(tile_ptr + offs, eviction_policy="evict_first").to(tl.float32)
        t = _fast_tanh(x * inv_softcap)
        x_eff = softcap_log2 * t
        e = tl.math.exp2(x_eff)
        d_vec += e
        if HAS_GRADIENTS:
            u = (e * (1.0 - t * t)).to(x_dtype)
            tl.store(tile_ptr + offs, u, eviction_policy="evict_first")
        if RETURN_TOKEN_ACCURACY:
            max_vec = tl.maximum(max_vec, x_eff)
            if owns_y:
                if start + BLOCK_SIZE <= y_local:
                    tile_beaten = x_eff >= x_y_eff_log2
                elif start < y_local:
                    tile_beaten = (x_eff > x_y_eff_log2) | ((x_eff == x_y_eff_log2) & (offs < (y_local - start)))
                else:
                    tile_beaten = x_eff > x_y_eff_log2
                beaten_vec = beaten_vec | tile_beaten

    if full_end < n_cols:
        tile_ptr = row_ptr + full_end
        mask = offs < (n_cols - full_end)
        x = tl.load(tile_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        t = _fast_tanh(x * inv_softcap)
        x_eff = softcap_log2 * t
        e = tl.where(mask, tl.math.exp2(x_eff), 0.0)
        d_vec += e
        if HAS_GRADIENTS:
            u = (e * (1.0 - t * t)).to(x_dtype)
            tl.store(tile_ptr + offs, u, mask=mask, eviction_policy="evict_first")
        if RETURN_TOKEN_ACCURACY:
            max_vec = tl.maximum(max_vec, tl.where(mask, x_eff, -float("inf")))
            if owns_y:
                if full_end + BLOCK_SIZE <= y_local:
                    tile_beaten = mask & (x_eff >= x_y_eff_log2)
                elif full_end < y_local:
                    tile_beaten = mask & (
                        (x_eff > x_y_eff_log2) | ((x_eff == x_y_eff_log2) & (offs < (y_local - full_end)))
                    )
                else:
                    tile_beaten = mask & (x_eff > x_y_eff_log2)
                beaten_vec = beaten_vec | tile_beaten

    d_local = tl.sum(d_vec, axis=0)
    st_ptr = stats_ptr + row * stats_stride
    tl.store(st_ptr, d_local)
    tl.store(st_ptr + 1, target_eff)
    if RETURN_TOKEN_ACCURACY:
        local_max = tl.max(max_vec, axis=0)
        y_beaten = (x_y_eff_log2 != x_y_eff_log2) | (tl.max(beaten_vec.to(tl.int32), axis=0) != 0)
        local_y_best = tl.where(owns_y & (~y_beaten), 1.0, 0.0)
        tl.store(st_ptr + 2, local_max)
        tl.store(st_ptr + 3, local_y_best)
    if HAS_GRADIENTS:
        tl.store(dy_coeff_ptr + row, dy_c)


def _launch_vp_single_pass_softcap_ce(
    z_chunk: torch.Tensor,
    y_chunk: torch.Tensor,
    stats_chunk: torch.Tensor,
    dy_coeff: torch.Tensor | None,
    v_start: int,
    ignore_index: int,
    softcap: float,
    inv_softcap: float,
    *,
    has_gradients: bool,
    return_token_accuracy: bool,
) -> None:
    n_rows, v_local = z_chunk.shape
    if n_rows == 0 or v_local == 0:
        return
    block_size = min(_SOFTCAP_CE_SINGLE_PASS_BLOCK_SIZE, triton.next_power_of_2(v_local))
    num_warps = 8 if block_size >= 2048 else 4
    dy_arg = dy_coeff if (has_gradients and dy_coeff is not None) else stats_chunk
    x_s = z_chunk.stride(-2)
    y_s = y_chunk.stride(-1)
    st_s = stats_chunk.stride(-2)
    dev_idx = z_chunk.device.index if z_chunk.is_cuda else -1
    align_or = ((z_chunk.data_ptr() | y_chunk.data_ptr() | stats_chunk.data_ptr() | dy_arg.data_ptr() | x_s) & 15) | (
        (x_s | y_s | st_s | v_local) >> 31
    )
    if v_start < -(1 << 31) or v_start >= (1 << 31) or ignore_index < -(1 << 31) or ignore_index >= (1 << 31):
        align_or |= 1
    key = (
        _vp_single_pass_softcap_ce_kernel,
        dev_idx,
        z_chunk.dtype,
        y_chunk.dtype,
        stats_chunk.dtype,
        dy_arg.dtype,
        has_gradients,
        return_token_accuracy,
        block_size,
        num_warps,
    )
    args = (
        z_chunk,
        x_s,
        y_chunk,
        y_s,
        stats_chunk,
        st_s,
        dy_arg,
        int(v_start),
        v_local,
        ignore_index,
        float(softcap),
        float(inv_softcap),
    )
    if not try_direct_launch(_vp_single_pass_softcap_ce_kernel, n_rows, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _vp_single_pass_softcap_ce_kernel,
            (n_rows,),
            key,
            dev_idx,
            align_or,
            args,
            {
                "HAS_GRADIENTS": has_gradients,
                "RETURN_TOKEN_ACCURACY": return_token_accuracy,
                "BLOCK_SIZE": block_size,
                "num_warps": num_warps,
            },
        )


@triton.jit(do_not_specialize=["n_rows", "stride_w", "v_start", "v_local", "world", "pre_scale_val"])
def _vp_reduce_stats_and_prep_kernel(
    stats_ptr,
    y_ptr,
    dy_ptr,
    inv_d_ptr,
    y_safe_ptr,
    pre_scale_ptr,
    block_loss_ptr,
    block_acc_ptr,
    n_rows,
    stride_w,
    v_start,
    v_local,
    world,
    pre_scale_val,
    RETURN_ACC: tl.constexpr,
    NEEDS_GRAD: tl.constexpr,
    HAS_PRE_SCALE_PTR: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused per-chunk VP-CE stats reduction (loss + exact smallest-rank-tie-break accuracy) and gradient prep
    (``inv_d``, scaled ``dy``, and ``int64`` ``y_safe``) replacing 12-23 eager ops per chunk."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    mask = offs < n_rows
    offs64 = offs.to(tl.int64)

    if RETURN_ACC:
        d_global = tl.zeros([BLOCK_R], dtype=tl.float32)
        tgt_global = tl.zeros([BLOCK_R], dtype=tl.float32)
        best_max = tl.full([BLOCK_R], -float("inf"), dtype=tl.float32)
        best_acc = tl.zeros([BLOCK_R], dtype=tl.float32)
        has_valid = tl.zeros([BLOCK_R], dtype=tl.int1)
        any_nan = tl.zeros([BLOCK_R], dtype=tl.int1)
        for w in range(world):
            base = offs64 * 4 + tl.cast(w, tl.int64) * stride_w
            d_w = tl.load(stats_ptr + base, mask=mask, other=0.0)
            t_w = tl.load(stats_ptr + base + 1, mask=mask, other=0.0)
            m_w = tl.load(stats_ptr + base + 2, mask=mask, other=-float("inf"))
            a_w = tl.load(stats_ptr + base + 3, mask=mask, other=0.0)
            d_global += d_w
            tgt_global += t_w
            is_nan = m_w != m_w
            any_nan = any_nan | is_nan
            is_valid = ~is_nan
            take = is_valid & ((~has_valid) | (m_w > best_max))
            best_max = tl.where(take, m_w, best_max)
            best_acc = tl.where(take, a_w, best_acc)
            has_valid = has_valid | is_valid
        row_acc = tl.where(mask & has_valid & (~any_nan), best_acc, 0.0)
        tl.store(block_acc_ptr + pid, tl.sum(row_acc, axis=0))
    else:
        base = offs64 * 2
        d_global = tl.load(stats_ptr + base, mask=mask, other=1.0)
        tgt_global = tl.load(stats_ptr + base + 1, mask=mask, other=0.0)

    row_loss = tl.where(mask, tl.log(d_global) - tgt_global, 0.0)
    tl.store(block_loss_ptr + pid, tl.sum(row_loss, axis=0))

    if NEEDS_GRAD:
        ps = tl.load(pre_scale_ptr).to(tl.float32) if HAS_PRE_SCALE_PTR else pre_scale_val
        inv_d = (1.0 / d_global) * ps
        tl.store(inv_d_ptr + offs64, inv_d, mask=mask)
        dy = tl.load(dy_ptr + offs64, mask=mask, other=0.0) * ps
        tl.store(dy_ptr + offs64, dy, mask=mask)
        y_local = tl.load(y_ptr + offs64, mask=mask, other=0).to(tl.int64) - v_start
        owns = (y_local >= 0) & (y_local < v_local)
        y_safe = tl.where(owns, y_local, 0)
        tl.store(y_safe_ptr + offs64, y_safe, mask=mask)


_VP_REDUCE_BLOCK_R = 512


def _launch_vp_reduce_stats_and_prep(
    stats_t: torch.Tensor,
    y_c: torch.Tensor,
    dy_c: torch.Tensor | None,
    inv_d_out: torch.Tensor | None,
    y_safe_out: torch.Tensor | None,
    pre_scale: torch.Tensor | float,
    block_loss: torch.Tensor,
    block_acc: torch.Tensor | None,
    n_rows: int,
    v_start: int,
    v_local: int,
    world: int,
    *,
    return_token_accuracy: bool,
    needs_grad: bool,
) -> int:
    n_blocks = triton.cdiv(n_rows, _VP_REDUCE_BLOCK_R)
    has_ps_ptr = torch.is_tensor(pre_scale)
    ps_ptr_arg = pre_scale if has_ps_ptr else block_loss
    ps_val = 0.0 if has_ps_ptr else float(pre_scale)
    dy_arg = dy_c if (needs_grad and dy_c is not None) else block_loss
    inv_d_arg = inv_d_out if (needs_grad and inv_d_out is not None) else block_loss
    y_safe_arg = y_safe_out if (needs_grad and y_safe_out is not None) else y_c
    acc_arg = block_acc if (return_token_accuracy and block_acc is not None) else block_loss
    stride_w = n_rows * 4
    dev_idx = stats_t.device.index if stats_t.is_cuda else -1
    align_or = (
        (
            stats_t.data_ptr()
            | y_c.data_ptr()
            | dy_arg.data_ptr()
            | inv_d_arg.data_ptr()
            | y_safe_arg.data_ptr()
            | ps_ptr_arg.data_ptr()
            | block_loss.data_ptr()
            | acc_arg.data_ptr()
        )
        & 15
    ) | ((n_rows | stride_w | v_local | world) >> 31)
    if v_start < -(1 << 31) or v_start >= (1 << 31):
        align_or |= 1
    key = (
        _vp_reduce_stats_and_prep_kernel,
        dev_idx,
        stats_t.dtype,
        y_c.dtype,
        dy_arg.dtype,
        inv_d_arg.dtype,
        y_safe_arg.dtype,
        ps_ptr_arg.dtype,
        return_token_accuracy,
        needs_grad,
        has_ps_ptr,
        _VP_REDUCE_BLOCK_R,
    )
    args = (
        stats_t,
        y_c,
        dy_arg,
        inv_d_arg,
        y_safe_arg,
        ps_ptr_arg,
        block_loss,
        acc_arg,
        n_rows,
        stride_w,
        int(v_start),
        int(v_local),
        int(world),
        ps_val,
    )
    if not try_direct_launch(_vp_reduce_stats_and_prep_kernel, n_blocks, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _vp_reduce_stats_and_prep_kernel,
            (n_blocks,),
            key,
            dev_idx,
            align_or,
            args,
            {
                "RETURN_ACC": return_token_accuracy,
                "NEEDS_GRAD": needs_grad,
                "HAS_PRE_SCALE_PTR": has_ps_ptr,
                "BLOCK_R": _VP_REDUCE_BLOCK_R,
                "num_warps": 4,
            },
        )
    return n_blocks


def _extract_tp_vocab_parallel_head(head: nn.Module | None):
    """Extract ``(dist, group, rank, world, w_local)`` from a bias-free, 1-D ``Shard(0)`` ``local_linears`` TP
    ``lm_head`` without importing ``torch.distributed``; returns ``None`` if any precondition is unmet."""
    if head is None or getattr(head, "bias", None) is not None or hasattr(head, "quant_format"):
        return None
    if not _is_tp_sharded_full_head(head):
        return None
    w = head.weight
    mesh = getattr(w, "device_mesh", None)
    if mesh is None or getattr(mesh, "ndim", 0) != 1:
        return None
    world = int(mesh.size())
    if world < 2:
        return None
    placements = getattr(w, "placements", None)
    if (
        placements is None
        or len(placements) != 1
        or type(placements[0]).__name__ != "Shard"
        or getattr(placements[0], "dim", None) != 0
    ):
        return None
    fwd = vars(head).get("forward")
    fn = getattr(fwd, "__func__", None)
    if fn is None or getattr(fn, "__module__", "") != "halo.distributed.tensor_parallel.local_linears":
        return None
    globs = getattr(fn, "__globals__", None)
    dist_mod = globs.get("dist") if isinstance(globs, dict) else None
    if (
        dist_mod is None
        or not hasattr(dist_mod, "all_gather_into_tensor")
        or not hasattr(dist_mod, "all_reduce")
        or not hasattr(dist_mod, "ReduceOp")
    ):
        return None
    w_local = w.to_local()
    if (
        w_local.ndim != 2
        or w_local.shape[0] <= 0
        or w_local.shape[0] * world != int(head.out_features)
        or not w_local.is_cuda
        or w_local.dtype not in (torch.bfloat16, torch.float32)
        or w_local.stride(-1) != 1
    ):
        return None
    return dist_mod, mesh.get_group(), int(mesh.get_local_rank()), world, w_local


_vp_agreed_budget: dict[tuple[int, int, int, int, int], tuple[weakref.ReferenceType | None, int]] = {}
_vp_probe_count: dict[tuple[int, int, int, int, int], int] = {}
_VP_BUDGET_CACHE_CAP = 64


class _FusedVocabParallelSoftcapCE(torch.autograd.Function):
    """Vocab-parallel single-pass chunked bounded-softcap FLCE over a 1-D ``Shard(0)`` TP ``lm_head``: computes local
    ``[C, V_local]`` logits once (zero checkpoint recompute, zero ``[C, V]`` vocab AllGather), reduces 16–32 KiB per
    chunk across TP ranks, accumulates ``d_h`` and ``d_w_local`` in forward, and runs one coalesced ``d_h`` AllReduce."""

    @staticmethod
    def forward(
        ctx,
        h_act: torch.Tensor,
        w_local: torch.Tensor,
        y_act: torch.Tensor,
        logit_scale: float,
        softcap: float,
        ignore_index: int,
        return_token_accuracy: bool,
        dist_mod,
        group,
        rank: int,
        world: int,
        loss_divisor: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        n_active, hidden_size = h_act.shape
        v_local = w_local.shape[0]
        v_start = rank * v_local
        device = h_act.device
        h_needs_grad = ctx.needs_input_grad[0]
        w_needs_grad = ctx.needs_input_grad[1]
        needs_grad = h_needs_grad or w_needs_grad

        if n_active == 0:
            loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            acc_sum = torch.zeros((), device=device, dtype=torch.float32) if return_token_accuracy else None
            grad_input = torch.zeros((0, hidden_size), dtype=h_act.dtype, device=device) if h_needs_grad else None
            grad_weight = (
                torch.zeros((v_local, hidden_size), dtype=w_local.dtype, device=device) if w_needs_grad else None
            )
            ctx.save_for_backward(grad_input, grad_weight)
            if acc_sum is not None:
                ctx.mark_non_differentiable(acc_sum)
            return loss_sum, acc_sum

        if (
            torch.is_autocast_enabled()
            and device.type == "cuda"
            and (compute_dtype := torch.get_autocast_dtype("cuda")) in (torch.bfloat16, torch.float32)
            and h_act.dtype in (torch.bfloat16, torch.float32)
            and w_local.dtype in (torch.bfloat16, torch.float32)
        ):
            w_mm = w_local if w_local.dtype == compute_dtype else w_local.to(compute_dtype)
            h_mm = h_act if h_act.dtype == compute_dtype else h_act.to(compute_dtype)
        else:
            w_mm = w_local if w_local.dtype == h_act.dtype else w_local.to(h_act.dtype)
            h_mm = h_act
        if not h_mm.is_contiguous():
            h_mm = h_mm.contiguous()
        if not w_mm.is_contiguous():
            w_mm = w_mm.contiguous()
        y_contig = y_act if y_act.is_contiguous() else y_act.contiguous()

        vp_budget = _TP_CHUNK_LOGITS_BUDGET_BYTES
        full_vp_bytes = n_active * v_local * h_mm.element_size()
        if (
            device.type == "cuda"
            and full_vp_bytes > _TP_CHUNK_LOGITS_BUDGET_BYTES
            and _TP_CHUNK_LOGITS_BUDGET_BYTES >= _DEFAULT_TP_CHUNK_LOGITS_BUDGET_BYTES
            and hasattr(dist_mod.ReduceOp, "MIN")
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
            and torch.cuda.get_sync_debug_mode() == 0
        ):
            # TP ranks execute identical (n_active, v_local, elem_size) shapes in lockstep. Probe on Step 1 AND Step 2
            # (after AdamW optimizer states and gradient buffers reach steady state), then reuse the TP-agreed budget
            # on Step 3+ without mem_get_info + all_reduce + .item() forward-end GPU drains.
            vp_key = (id(group), _TP_CHUNK_LOGITS_BUDGET_BYTES, n_active, v_local, h_mm.element_size())
            cached_entry = _vp_agreed_budget.get(vp_key)
            cached_budget = (
                cached_entry[1]
                if cached_entry is not None and (cached_entry[0] is None or cached_entry[0]() is group)
                else None
            )
            if cached_budget is not None:
                vp_budget = cached_budget
            else:
                cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
                cuda_free, _ = torch.cuda.mem_get_info(device)
                live_free = cached_free + cuda_free
                dev_idx_mem = device.index if device.index is not None else torch.cuda.current_device()
                total_mem = _device_total_memory(dev_idx_mem)
                max_safe_bytes = _VP_MAX_LOGITS_ELEMS * h_mm.element_size()
                if (
                    total_mem >= _FLCE_TRAINED_LARGE_VRAM_THRESHOLD_BYTES
                    and full_vp_bytes > _FLCE_XL_VRAM_LOGITS_BUDGET_BYTES
                    and live_free >= _FLCE_TRAINED_XXL_MIN_FREE_BYTES
                ):
                    local_budget = min(_FLCE_XXL_VRAM_LOGITS_BUDGET_BYTES, max_safe_bytes)
                elif (
                    total_mem >= _FLCE_TRAINED_LARGE_VRAM_THRESHOLD_BYTES
                    and full_vp_bytes > _FLCE_LARGE_VRAM_LOGITS_BUDGET_BYTES
                    and live_free >= _FLCE_TRAINED_XL_MIN_FREE_BYTES
                ):
                    local_budget = min(_FLCE_XL_VRAM_LOGITS_BUDGET_BYTES, max_safe_bytes)
                elif (
                    total_mem >= _FLCE_TRAINED_LARGE_VRAM_THRESHOLD_BYTES
                    and live_free >= _FLCE_TRAINED_LARGE_MIN_FREE_BYTES
                ):
                    local_budget = min(_FLCE_LARGE_VRAM_LOGITS_BUDGET_BYTES, max_safe_bytes)
                elif live_free >= _FLCE_LOW_VRAM_MIN_FREE_BYTES:
                    local_budget = min(_FLCE_LOGITS_BUDGET_BYTES, max_safe_bytes)
                elif live_free < _FLCE_TIGHT_VRAM_MIN_FREE_BYTES:
                    local_budget = _FLCE_TIGHT_VRAM_BUDGET_BYTES
                else:
                    local_budget = _TP_CHUNK_LOGITS_BUDGET_BYTES
                # All TP ranks must run the exact same number of chunk collectives: take the TP-group minimum budget.
                budget_t = torch.tensor([local_budget], dtype=torch.int64, device=device)
                dist_mod.all_reduce(budget_t, op=dist_mod.ReduceOp.MIN, group=group)
                vp_budget = int(budget_t.item())
                seen = _vp_probe_count.get(vp_key, 0) + 1
                if len(_vp_probe_count) >= _VP_BUDGET_CACHE_CAP:
                    _vp_probe_count.clear()
                    _vp_agreed_budget.clear()
                _vp_probe_count[vp_key] = seen
                if seen >= 2:
                    try:
                        group_ref: weakref.ReferenceType | None = weakref.ref(group)
                    except TypeError:
                        group_ref = None
                    _vp_agreed_budget[vp_key] = (group_ref, vp_budget)

        chunk_rows = _flce_chunk_size(n_active, hidden_size, v_local, h_mm.element_size(), budget_bytes=vp_budget)
        z_storage = torch.empty((chunk_rows, v_local), dtype=h_mm.dtype, device=device)
        stat_cols = 4 if return_token_accuracy else 2
        stats_storage = torch.empty((chunk_rows, stat_cols), dtype=torch.float32, device=device)
        all_stats_storage = (
            torch.empty((world * chunk_rows * stat_cols,), dtype=torch.float32, device=device)
            if return_token_accuracy
            else None
        )
        max_reduce_blocks = triton.cdiv(chunk_rows, _VP_REDUCE_BLOCK_R)
        block_loss_storage = torch.empty((max_reduce_blocks,), dtype=torch.float32, device=device)
        block_acc_storage = (
            torch.empty((max_reduce_blocks,), dtype=torch.float32, device=device) if return_token_accuracy else None
        )
        dy_coeff_storage = torch.empty((chunk_rows,), dtype=torch.float32, device=device) if needs_grad else None
        inv_d_storage = torch.empty((chunk_rows,), dtype=torch.float32, device=device) if needs_grad else None
        y_safe_storage = torch.empty((chunk_rows,), dtype=torch.int64, device=device) if needs_grad else None
        grad_input = torch.empty((n_active, hidden_size), dtype=h_act.dtype, device=device) if h_needs_grad else None

        sm_major = _cuda_major(device.index if device.index is not None else torch.cuda.current_device())
        if w_needs_grad:
            gw_dtype = torch.float32 if (sm_major >= 8 or w_local.dtype == torch.float32) else w_local.dtype
            grad_weight_accum = torch.empty((v_local, hidden_size), dtype=gw_dtype, device=device)
            h_scaled_storage = torch.empty((chunk_rows, hidden_size), dtype=h_mm.dtype, device=device)
            h_target_storage = torch.empty((chunk_rows, hidden_size), dtype=gw_dtype, device=device)
        else:
            grad_weight_accum = None
            h_scaled_storage = None
            h_target_storage = None

        inv_softcap = float(logit_scale) / float(softcap)
        denom_t: torch.Tensor | None = None
        if loss_divisor is not None:
            if torch.is_tensor(loss_divisor):
                denom_t = loss_divisor.to(device=device, dtype=torch.float32)
                pre_scale: torch.Tensor | float = torch.where(
                    denom_t > 0, float(logit_scale) / denom_t.clamp(min=1), 0.0
                )
            else:
                denom_f = float(loss_divisor)
                pre_scale = (float(logit_scale) / denom_f) if denom_f > 0.0 else 0.0
        else:
            pre_scale = float(logit_scale)
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        acc_sum = torch.zeros((), device=device, dtype=torch.float32) if return_token_accuracy else None
        w_mm_t = w_mm.t()

        with torch.amp.autocast(device.type, enabled=False):
            for start in range(0, n_active, chunk_rows):
                end = min(start + chunk_rows, n_active)
                c_rows = end - start
                h_c = h_mm[start:end]
                y_c = y_contig[start:end]
                z_c = z_storage[:c_rows]
                torch.mm(h_c, w_mm_t, out=z_c)

                stats_c = stats_storage[:c_rows]
                dy_c = dy_coeff_storage[:c_rows] if dy_coeff_storage is not None else None
                _launch_vp_single_pass_softcap_ce(
                    z_c,
                    y_c,
                    stats_c,
                    dy_c,
                    v_start,
                    ignore_index,
                    softcap,
                    inv_softcap,
                    has_gradients=needs_grad,
                    return_token_accuracy=return_token_accuracy,
                )

                if return_token_accuracy:
                    all_st = all_stats_storage[: world * c_rows * stat_cols].view(world, c_rows, stat_cols)
                    dist_mod.all_gather_into_tensor(all_st, stats_c, group=group)
                    stats_for_reduce = all_st
                else:
                    dist_mod.all_reduce(stats_c, op=dist_mod.ReduceOp.SUM, group=group)
                    stats_for_reduce = stats_c

                inv_d = inv_d_storage[:c_rows] if inv_d_storage is not None else None
                y_safe = y_safe_storage[:c_rows] if y_safe_storage is not None else None
                n_red_blocks = _launch_vp_reduce_stats_and_prep(
                    stats_for_reduce,
                    y_c,
                    dy_c,
                    inv_d,
                    y_safe,
                    pre_scale,
                    block_loss_storage,
                    block_acc_storage,
                    c_rows,
                    v_start,
                    v_local,
                    world,
                    return_token_accuracy=return_token_accuracy,
                    needs_grad=needs_grad,
                )
                if n_red_blocks == 1:
                    loss_sum = loss_sum + block_loss_storage[0]
                    if acc_sum is not None:
                        assert block_acc_storage is not None
                        acc_sum = acc_sum + block_acc_storage[0]
                else:
                    loss_sum = loss_sum + block_loss_storage[:n_red_blocks].sum()
                    if acc_sum is not None:
                        assert block_acc_storage is not None
                        acc_sum = acc_sum + block_acc_storage[:n_red_blocks].sum()

                if needs_grad:
                    assert dy_c is not None and inv_d is not None and y_safe is not None
                    if grad_input is not None:
                        gi_c = grad_input[start:end]
                        if z_c.dtype == gi_c.dtype:
                            torch.mm(z_c, w_mm, out=gi_c)
                        else:
                            gi_c.copy_(torch.mm(z_c, w_mm).to(gi_c.dtype))
                        _finish_single_pass_grad_input(gi_c, w_mm, y_safe, inv_d, dy_c, ignore_index, no_ignore=True)
                    if grad_weight_accum is not None:
                        hs_c = h_scaled_storage[:c_rows]
                        ht_c = h_target_storage[:c_rows]
                        _scale_hidden_for_single_pass_dw(
                            h_c, hs_c, ht_c, y_safe, inv_d, dy_c, ignore_index, no_ignore=True
                        )
                        z_t = z_c.t()
                        is_first = start == 0
                        if sm_major >= 8 and grad_weight_accum.dtype == torch.float32 and z_t.dtype == torch.bfloat16:
                            if is_first:
                                torch.mm(z_t, hs_c, out_dtype=torch.float32, out=grad_weight_accum)
                            else:
                                torch.addmm(
                                    grad_weight_accum, z_t, hs_c, out_dtype=torch.float32, out=grad_weight_accum
                                )
                        elif grad_weight_accum.dtype == z_t.dtype:
                            if is_first:
                                torch.mm(z_t, hs_c, out=grad_weight_accum)
                            else:
                                torch.addmm(grad_weight_accum, z_t, hs_c, out=grad_weight_accum)
                        else:
                            prod = torch.mm(z_t, hs_c).to(grad_weight_accum.dtype)
                            if is_first:
                                grad_weight_accum.copy_(prod)
                            else:
                                grad_weight_accum.add_(prod)
                        grad_weight_accum.index_add_(0, y_safe, ht_c)

        del (
            z_storage,
            stats_storage,
            all_stats_storage,
            block_loss_storage,
            block_acc_storage,
            dy_coeff_storage,
            inv_d_storage,
            y_safe_storage,
            h_scaled_storage,
            h_target_storage,
            w_mm,
            h_mm,
        )
        if grad_input is not None:
            dist_mod.all_reduce(grad_input, op=dist_mod.ReduceOp.SUM, group=group)
        grad_weight = (
            None
            if grad_weight_accum is None
            else (
                grad_weight_accum if grad_weight_accum.dtype == w_local.dtype else grad_weight_accum.to(w_local.dtype)
            )
        )
        del grad_weight_accum

        if loss_divisor is not None:
            if denom_t is not None:
                loss_out = torch.where(denom_t > 0, loss_sum / denom_t.clamp(min=1), loss_sum * 0.0)
            else:
                denom_f = float(loss_divisor)
                loss_out = (loss_sum / denom_f) if denom_f > 0.0 else (loss_sum * 0.0)
        else:
            loss_out = loss_sum

        ctx.save_for_backward(grad_input, grad_weight)
        if acc_sum is not None:
            ctx.mark_non_differentiable(acc_sum)
        return loss_out, acc_sum

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        grad_input, grad_weight = ctx.saved_tensors
        scale = grad_loss.float()
        if grad_input is not None and ctx.needs_input_grad[0]:
            _scale_flat_or_2d(grad_input, scale)
        else:
            grad_input = None
        if grad_weight is not None and ctx.needs_input_grad[1]:
            _scale_flat_or_2d(grad_weight, scale)
        else:
            grad_weight = None
        return (grad_input, grad_weight, *((None,) * (len(ctx.needs_input_grad) - 2)))


def _tp_chunked_softcap_ce_loss(
    model: nn.Module,
    transform: HeadTransform,
    flat_hidden: torch.Tensor,
    flat_targets: torch.Tensor,
    ignore_index: int,
    num_items_in_batch,
    return_token_accuracy: bool,
    precomputed_active,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compacted, bounded-VRAM softcap+scale CE for a TP-sharded full-width ``lm_head`` (zero ``torch.distributed``
    imports: ``model.lm_head`` owns the TP all-gather and backward all-reduce). Uses a single direct in-place pass up
    to 1 GiB of active logits (zero recompute) and 256 MiB checkpointed chunks above that."""
    device = flat_hidden.device
    n_rows = flat_targets.numel()
    scaled_hidden = transform.scale_hidden(flat_hidden)
    active_idx: torch.Tensor | None = None
    n_active: int | None = None
    if n_rows == 0:
        n_active = 0
    else:
        if isinstance(precomputed_active, _PrecompactedLabels):
            consumed = _consume_async_precompacted(precomputed_active, n_rows, ignore_index, device)
            if consumed is not None:
                active_idx, n_active, _ = consumed
        if n_active is None:
            active_idx = torch.nonzero(flat_targets != ignore_index, as_tuple=True)[0]
            n_active = int(active_idx.shape[0])

    logit_scale = 1.0 if transform.logit_scale is None else float(transform.logit_scale)
    softcap = float(transform.softcap)
    if n_active == 0:
        # Keep TP collectives in lockstep on empty-supervised microbatches with a 1-row zero-weighted pass; guard
        # against fp16 overflow or non-finite pad hidden states producing Inf * 0 = NaN.
        if scaled_hidden.shape[0] > 0:
            dummy = model.lm_head(scaled_hidden[:1])
            loss_sum = dummy.nan_to_num(0.0, 0.0, 0.0).sum(dtype=torch.float32) * 0.0
        else:
            loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        acc_sum = torch.zeros((), device=device, dtype=torch.float32) if return_token_accuracy else None
    else:
        if n_active < n_rows:
            h_act = scaled_hidden.index_select(0, active_idx)
            y_act = flat_targets.index_select(0, active_idx)
        else:
            h_act = scaled_hidden
            y_act = flat_targets
        vocab_size = int(model.lm_head.out_features)
        elem_size = h_act.element_size()
        vp_info = (
            _extract_tp_vocab_parallel_head(model.lm_head)
            if (
                0.0 < softcap <= 35.0
                and vocab_size <= (1 << 20)
                and math.isfinite(logit_scale)
                and h_act.dtype in (torch.bfloat16, torch.float32)
                and not (
                    torch.is_autocast_enabled()
                    and torch.get_autocast_dtype("cuda") not in (torch.bfloat16, torch.float32)
                )
                and (not model.lm_head.weight.requires_grad or not torch.are_deterministic_algorithms_enabled())
            )
            else None
        )
        vp_applied_divisor = False
        if vp_info is not None:
            dist_mod, group, rank, world, w_local = vp_info
            vp_divisor: torch.Tensor | float = (
                num_items_in_batch if num_items_in_batch is not None else float(max(n_active, 1))
            )
            loss_sum, acc_sum = _FusedVocabParallelSoftcapCE.apply(
                h_act,
                w_local,
                y_act,
                logit_scale,
                softcap,
                ignore_index,
                return_token_accuracy,
                dist_mod,
                group,
                rank,
                world,
                vp_divisor,
            )
            vp_applied_divisor = True
        elif torch.is_grad_enabled() and n_active * vocab_size * elem_size <= _TP_DIRECT_LOGITS_BUDGET_BYTES:
            raw = model.lm_head(h_act)
            loss_sum, acc_sum = _FusedSoftcapCEInplace.apply(
                raw, y_act, logit_scale, softcap, ignore_index, return_token_accuracy, True
            )
        else:
            chunk_rows = _flce_chunk_size(
                n_active, h_act.shape[-1], vocab_size, elem_size, budget_bytes=_TP_CHUNK_LOGITS_BUDGET_BYTES
            )
            loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            acc_sum = torch.zeros((), device=device, dtype=torch.float32) if return_token_accuracy else None
            # Under use_reentrant=False, initial forward runs with grad enabled; skip Pass-2 CE gradient writes in
            # initial forward (keeping saved-tensor count balanced) and skip token_accuracy during recompute.
            in_recompute = [False]

            @contextlib.contextmanager
            def _fwd_ctx():
                in_recompute[0] = False
                yield

            @contextlib.contextmanager
            def _recomp_ctx():
                in_recompute[0] = True
                try:
                    yield
                finally:
                    in_recompute[0] = False

            def _tp_chunk_step(h_c: torch.Tensor, y_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                raw_c = model.lm_head(h_c)
                compute_grad = in_recompute[0]
                want_acc = return_token_accuracy and not in_recompute[0]
                lc, ac = _FusedSoftcapCEInplace.apply(
                    raw_c, y_c, logit_scale, softcap, ignore_index, want_acc, compute_grad
                )
                return lc, (ac if ac is not None else lc.detach())

            for start in range(0, n_active, chunk_rows):
                end = min(start + chunk_rows, n_active)
                h_c = h_act[start:end]
                y_c = y_act[start:end]
                if torch.is_grad_enabled():
                    lc, ac = torch_checkpoint.checkpoint(
                        _tp_chunk_step,
                        h_c,
                        y_c,
                        use_reentrant=False,
                        preserve_rng_state=False,
                        context_fn=lambda: (_fwd_ctx(), _recomp_ctx()),
                    )
                else:
                    lc, ac = _tp_chunk_step(h_c, y_c)
                loss_sum = loss_sum + lc
                if acc_sum is not None:
                    acc_sum = acc_sum + ac.detach()

    if n_active > 0 and vp_applied_divisor:
        loss = loss_sum
    elif num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
            if torch.is_tensor(num_items_in_batch)
            else torch.tensor(float(num_items_in_batch), device=loss_sum.device, dtype=loss_sum.dtype)
        )
        loss = torch.where(denom > 0, loss_sum / denom.clamp(min=1), loss_sum * 0.0)
    else:
        loss = loss_sum / float(max(n_active, 1)) if n_active > 0 else loss_sum * 0.0
    token_accuracy = None
    if return_token_accuracy and acc_sum is not None:
        token_accuracy = (
            acc_sum.detach() / float(n_active) if n_active > 0 else torch.zeros((), device=device, dtype=torch.float32)
        )
    return loss, token_accuracy


def _fused_transform_causal_lm_loss(
    model: nn.Module,
    transform: HeadTransform,
    hidden_states: torch.Tensor,
    labels,
    shift_labels,
    kwargs: dict,
    *,
    precomputed_active: tuple[torch.Tensor, int] | None = None,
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
    shift_labels = _shift_causal_labels(labels, ignore_index) if shift_labels is None else shift_labels.contiguous()

    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_targets = shift_labels.reshape(-1).to(flat_hidden.device)
    num_items_in_batch = kwargs.get("num_items_in_batch")
    return_token_accuracy = bool(kwargs.get("return_token_accuracy", False))
    frozen_head = (not torch.is_grad_enabled()) or (
        not model.lm_head.weight.requires_grad and (model.lm_head.bias is None or not model.lm_head.bias.requires_grad)
    )

    if (
        flat_hidden.is_cuda
        and transform.softcap is not None
        and transform.vocab_size is None
        and _is_tp_sharded_full_head(model.lm_head)
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
    ):
        return _tp_chunked_softcap_ce_loss(
            model,
            transform,
            flat_hidden,
            flat_targets,
            ignore_index,
            num_items_in_batch,
            return_token_accuracy,
            precomputed_active,
        )

    if flat_hidden.is_cuda and flat_targets.numel() > 0:
        reduction = "sum" if num_items_in_batch is not None else "mean"
        with _unsharded_frozen_head(model.lm_head, reshard_on_exit=True):
            weight, bias, valid_vocab = _aligned_kept_rows(transform, model.lm_head.weight, model.lm_head.bias)
            if frozen_head:
                weight, bias = weight.detach(), None if bias is None else bias.detach()
            scaled_hidden = transform.scale_hidden(flat_hidden)
            if not torch.is_autocast_enabled() and weight.dtype != scaled_hidden.dtype:
                weight = weight.to(scaled_hidden.dtype)
                if bias is not None and bias.dtype != scaled_hidden.dtype:
                    bias = bias.to(scaled_hidden.dtype)
            if liger_fused_linear_cross_entropy is _DEFAULT_SYNC_FREE_FLCE and _can_use_sync_free_flce(
                scaled_hidden, weight, flat_targets, bias, reduction=reduction
            ):
                hidden_in = scaled_hidden if torch.is_grad_enabled() else scaled_hidden.detach()
                w_in = weight if torch.is_grad_enabled() else weight.detach()
                b_in = bias if (bias is None or torch.is_grad_enabled()) else bias.detach()
                denom_t: torch.Tensor | None = None
                fold_divisor: int | float | torch.Tensor | None = None
                if isinstance(num_items_in_batch, (int, float)) and num_items_in_batch > 0:
                    fold_divisor = num_items_in_batch
                elif (
                    torch.is_tensor(num_items_in_batch)
                    and num_items_in_batch.ndim == 0
                    and not num_items_in_batch.requires_grad
                ):
                    denom_t = num_items_in_batch.to(device=flat_hidden.device, dtype=torch.float32)
                    fold_divisor = denom_t.clamp(min=1)
                allow_async_dw = torch.is_grad_enabled() and _allow_model_async_lm_head_dw(model, w_in)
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
                    valid_vocab,
                    precomputed_active,
                    fold_divisor,
                    allow_async_dw,
                )
                if denom_t is not None:
                    loss = torch.where(denom_t > 0, loss, loss * 0.0)
                elif num_items_in_batch is not None and fold_divisor is None:
                    denom = (
                        num_items_in_batch.to(device=loss.device, dtype=loss.dtype)
                        if torch.is_tensor(num_items_in_batch)
                        else torch.tensor(float(num_items_in_batch), device=loss.device, dtype=loss.dtype)
                    )
                    loss = torch.where(denom > 0, loss / denom.clamp(min=1), loss * 0.0)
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
        with _unsharded_frozen_head(model.lm_head, reshard_on_exit=not torch.is_grad_enabled()):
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
            else torch.tensor(float(num_items_in_batch), device=loss_sum.device, dtype=loss_sum.dtype)
        )
        loss = torch.where(denom > 0, loss_sum / denom.clamp(min=1), loss_sum * 0.0)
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
    model: nn.Module,
    transform: HeadTransform,
    hidden_states: torch.Tensor,
    labels,
    shift_labels,
    kwargs: dict,
    *,
    precomputed_active: tuple[torch.Tensor, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, applying ``transform``."""
    use_token_scaling = bool(kwargs.get("use_token_scaling", False))
    if transform.softcap is not None or transform.vocab_size is not None:
        if not use_token_scaling:
            return _fused_transform_causal_lm_loss(
                model, transform, hidden_states, labels, shift_labels, kwargs, precomputed_active=precomputed_active
            )
        if transform.vocab_size is not None:
            raise NotImplementedError(
                "use_token_scaling (DFT loss) is not supported with truncated-vocabulary FLCE; "
                "set fused_linear_cross_entropy: false."
            )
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
    with _unsharded_frozen_head(model.lm_head, reshard_on_exit=hidden_states.is_cuda or not torch.is_grad_enabled()):
        fused_hidden_states = transform.scale_hidden(hidden_states)
        if transform.logit_scale is not None:
            fused_hidden_states = fused_hidden_states * transform.logit_scale
        with _async_lm_head_dw_scope(model):
            result = LigerForCausalLMLoss(
                hidden_states=fused_hidden_states,
                lm_head_weight=model.lm_head.weight,
                labels=labels,
                shift_labels=shift_labels,
                # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
                hidden_size=model.lm_head.weight.shape[-1],
                final_logit_softcapping=transform.softcap,
                **kwargs,
            )
        loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
        return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform, including softcap and vocabulary truncation via
    :func:`fused_head_ce_sum`. ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add
    that term to the objective. ``fp32_logits`` casts the logits of a forward that returns them before softcap, as the
    family's own head does."""
    register_kernel_warmup_units(_collect_softcap_ce_warmup_units)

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

        loss_only = {
            k: kwargs.pop(k)
            for k in ("num_items_in_batch", "return_token_accuracy", "use_token_scaling")
            if k in kwargs
        }

        # Hoist label shifting + active-row nonzero (and async flash-mask check) BEFORE self.model(...) so neither sync
        # drains the backbone forward pipeline or stalls behind embed_tokens all-gather.
        precomputed_active: tuple[torch.Tensor, int] | None = None
        mask_probe: tuple[int, int, int, int, torch.Tensor, torch.cuda.Event] | None = None
        if (
            skip_logits
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
            and (labels is not None or shift_labels is not None)
            and not torch.compiler.is_compiling()
        ):
            ignore_idx = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
            if transform.softcap is None and transform.vocab_size is None:
                src_labels = shift_labels if shift_labels is not None else labels
                if (
                    isinstance(src_labels, torch.Tensor)
                    and src_labels.is_cuda
                    and torch.cuda.is_available()
                    and src_labels.device.type == "cuda"
                    and torch.cuda.get_sync_debug_mode() == 0
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    if isinstance(attention_mask, torch.Tensor) and attention_mask.device == src_labels.device:
                        dev = (
                            src_labels.device.index
                            if src_labels.device.index is not None
                            else torch.cuda.current_device()
                        )
                        with _compact_lock:
                            side = _compact_streams.get(dev)
                            if side is None:
                                side = torch.cuda.Stream(device=src_labels.device)
                                _compact_streams[dev] = side
                        start_async_flash_mask_check(attention_mask, side)
                    if shift_labels is None:
                        shift_labels = _shift_causal_labels(labels, ignore_idx)
                    elif not shift_labels.is_contiguous():
                        shift_labels = shift_labels.contiguous()
                    vocab_est = int(self.lm_head.weight.shape[0]) if hasattr(self, "lm_head") else 0
                    n_label_rows = shift_labels.numel()
                    if (
                        not loss_only.get("use_token_scaling")
                        and n_label_rows >= _COMPACT_MIN_ROWS
                        and n_label_rows * vocab_est >= _COMPACT_MIN_LOGITS
                    ):
                        loss_only["_precomputed_active"] = _launch_async_label_compaction(shift_labels, ignore_idx)
                else:
                    if shift_labels is None:
                        shift_labels = _shift_causal_labels(labels, ignore_idx)
                    if shift_labels.is_cuda:
                        flash_mask_check = resolve_flash_mask_check(attention_mask)
                        flat_targets = shift_labels.reshape(-1)
                        active_idx, n_valid = _select_active_rows(flat_targets, ignore_idx)
                        if n_valid is not None:
                            loss_only["_precomputed_active"] = (active_idx, n_valid, flat_targets.size(0))
                            if flash_mask_check is not None:
                                ensure_flash_mask_memo(*flash_mask_check)
            else:
                src_labels = shift_labels if shift_labels is not None else labels
                if (
                    isinstance(src_labels, torch.Tensor)
                    and src_labels.is_cuda
                    and torch.cuda.get_sync_debug_mode() == 0
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    # Launch the tiny mask/position probe AND the flash-mask memo check FIRST on the side stream so
                    # neither waits behind shift_labels + cumsum/scatter compaction when consumed right after
                    # embed_tokens.
                    if isinstance(attention_mask, torch.Tensor) and attention_mask.device == src_labels.device:
                        dev = (
                            src_labels.device.index
                            if src_labels.device.index is not None
                            else torch.cuda.current_device()
                        )
                        with _compact_lock:
                            side = _compact_streams.get(dev)
                            if side is None:
                                side = torch.cuda.Stream(device=src_labels.device)
                                _compact_streams[dev] = side
                        start_async_flash_mask_check(attention_mask, side)
                    if _uses_async_mask_probe(self):
                        mask_probe = _launch_async_mask_probe(attention_mask, position_ids)
                    vocab_est = int(self.lm_head.weight.shape[0]) if hasattr(self, "lm_head") else 0
                    lm_head_trainable = (
                        torch.is_grad_enabled() and hasattr(self, "lm_head") and self.lm_head.weight.requires_grad
                    )
                    compact_min_rows = (
                        _TRAINED_SOFTCAP_COMPACT_MIN_ROWS
                        if (transform.softcap is not None and lm_head_trainable)
                        else _COMPACT_MIN_ROWS
                    )
                    n_label_rows = src_labels.numel()
                    if n_label_rows >= compact_min_rows and n_label_rows * vocab_est >= _COMPACT_MIN_LOGITS:
                        if shift_labels is None:
                            shift_labels = _shift_causal_labels(labels, ignore_idx)
                        else:
                            shift_labels = shift_labels.contiguous()
                        precomputed_active = _launch_async_label_compaction(shift_labels, ignore_idx)
        elif (
            isinstance(attention_mask, torch.Tensor)
            and attention_mask.is_cuda
            and not attention_mask.is_inference()
            and not torch.is_inference_mode_enabled()
            and not torch.compiler.is_compiling()
            and torch.cuda.get_sync_debug_mode() == 0
            and not torch.cuda.is_current_stream_capturing()
        ):
            # Full-logits forwards (e.g. Offline GRPO with labels=None) also check attention_mask right after
            # embed_tokens; launch the side-stream probe before self.model(...) so the main stream never stalls.
            dev = (
                attention_mask.device.index if attention_mask.device.index is not None else torch.cuda.current_device()
            )
            with _compact_lock:
                side = _compact_streams.get(dev)
                if side is None:
                    side = torch.cuda.Stream(device=attention_mask.device)
                    _compact_streams[dev] = side
            if (
                self.training
                and torch.is_grad_enabled()
                and _uses_unpad_stats(self.model)
                and attention_mask.ndim == 2
                and not attention_mask.is_floating_point()
                and attention_mask.numel() >= WHOLE_BACKBONE_UNPAD_MIN_TOKENS
            ):
                unpad_keep_probe = (
                    logits_to_keep
                    if (
                        labels is None
                        and shift_labels is None
                        and isinstance(logits_to_keep, int)
                        and logits_to_keep > 0
                    )
                    else 0
                )
                start_async_unpad_stats_check(attention_mask, unpad_keep_probe, side)
            else:
                start_async_flash_mask_check(attention_mask, side)
            if _uses_async_mask_probe(self):
                mask_probe = _launch_async_mask_probe(attention_mask, position_ids)

        cache_name = resolve_cache_name(self.model.forward)
        text_only_input_ids = (
            input_ids is not None
            and inputs_embeds is None
            and kwargs.get("pixel_values") is None
            and kwargs.get("pixel_values_videos") is None
            and kwargs.get("input_features") is None
            and kwargs.get("audio_values") is None
        )
        unpad_keep = (
            logits_to_keep
            if (labels is None and shift_labels is None and isinstance(logits_to_keep, int) and logits_to_keep > 0)
            else 0
        )
        no_custom_head_hooks = _has_no_non_fsdp_head_hooks(self.lm_head)
        head_w = getattr(self.lm_head, "weight", None)
        head_returns_plain = (head_w is not None and not hasattr(head_w, "_local_tensor")) or (
            _is_tp_sharded_full_head(self.lm_head)
        )
        can_active_head_compact_static = (
            not skip_logits
            and not fp32_logits
            and transform.logit_scale is not None
            and transform.softcap is not None
            and transform.vocab_size is None
            and transform.hidden_scale is None
            and unpad_keep > 0
            and getattr(self.lm_head, "bias", None) is None
            and isinstance(self.lm_head, nn.Linear)
            and type(self.lm_head).forward is nn.Linear.forward
            and not hasattr(self.lm_head, "base_layer")
            and head_returns_plain
            and no_custom_head_hooks
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
        )
        allow_packed_tail = (
            can_active_head_compact_static
            and text_only_input_ids
            and not use_cache
            and cache is None
            and not kwargs.get("output_hidden_states", False)
            and not kwargs.get("output_attentions", False)
            and has_only_unpad_safe_subtree_hooks(self.model)
        )
        with (
            scoped_text_only_input_ids(text_only_input_ids),
            scoped_mask_probe(mask_probe),
            scoped_unpad_logits_to_keep(
                unpad_keep,
                allow_packed_tail=allow_packed_tail,
                verified_hooks_root=self.model if allow_packed_tail else None,
            ) as unpad_info,
        ):
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **{cache_name: cache},
                **kwargs,
            )

        if logits_to_keep is None:
            logits_to_keep = 0
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        unpad_hidden = unpad_info.pop("hidden", None)
        unpad_mask_bool = unpad_info.pop("mask_bool", None)
        unpad_keep_tail = unpad_info.pop("keep_tail", None)
        n_kept_active = unpad_info.pop("n_kept_active", 0)
        unpad_packed_indices = unpad_info.pop("packed_indices", None)
        unpad_orig_shape = unpad_info.pop("orig_shape", None)
        unpad_info.clear()
        packed_direct = (
            unpad_packed_indices is not None
            and unpad_orig_shape is not None
            and unpad_hidden is outputs.last_hidden_state
            and unpad_mask_bool is not None
            and isinstance(logits_to_keep, int)
            and logits_to_keep == unpad_keep_tail
            and can_active_head_compact_static
            and unpad_hidden.is_cuda
            and 0
            < n_kept_active
            <= int(
                WHOLE_BACKBONE_UNPAD_MAX_KEEP_RATIO * unpad_orig_shape[0] * min(unpad_orig_shape[1], logits_to_keep)
            )
        )
        if packed_direct:
            kept_hidden_states = unpad_hidden
        else:
            last_hidden = outputs.last_hidden_state
            if unpad_packed_indices is not None and unpad_orig_shape is not None and unpad_hidden is last_hidden:
                last_hidden = scatter_unpad_hidden(
                    last_hidden, unpad_packed_indices, unpad_orig_shape[0], unpad_orig_shape[1]
                )
                unpad_hidden = last_hidden
            kept_hidden_states = last_hidden[:, slice_indices, :]
        loss_kwargs = {**kwargs, **loss_only}
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self,
                transform,
                kept_hidden_states,
                labels,
                shift_labels,
                loss_kwargs,
                precomputed_active=precomputed_active,
            )
        else:
            if fp32_logits:
                logits = self.lm_head(transform.scale_hidden(kept_hidden_states))
                if transform.vocab_size is not None:
                    logits = logits[..., : transform.vocab_size]
                logits = transform.scale_logits(logits.float())
            elif (
                kept_hidden_states.is_cuda
                and transform.logit_scale is not None
                and transform.softcap is not None
                and transform.vocab_size is None
                and transform.hidden_scale is None
            ):
                can_use_deferred_linear = (
                    labels is None
                    and shift_labels is None
                    and not use_cache
                    and cache is None
                    and is_compact_full_logits_enabled()
                    and torch.is_grad_enabled()
                    and not torch.compiler.is_compiling()
                    and not nn.modules.module._global_forward_hooks
                    and not nn.modules.module._global_forward_pre_hooks
                    and not nn.modules.module._global_backward_hooks
                    and not nn.modules.module._global_backward_pre_hooks
                    and not self.lm_head._forward_hooks
                    and not self.lm_head._forward_pre_hooks
                    and not self.lm_head._backward_hooks
                    and not self.lm_head._backward_pre_hooks
                    and not hasattr(self.lm_head, "unshard")
                    and not hasattr(self.lm_head, "base_layer")
                    and getattr(self.lm_head, "bias", None) is None
                    and isinstance(self.lm_head, nn.Linear)
                    and "forward" not in vars(self.lm_head)
                    and type(self.lm_head).forward is nn.Linear.forward
                    and not hasattr(self.lm_head.weight, "_local_tensor")
                    and self.lm_head.weight.is_cuda
                    and self.lm_head.weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    and float(transform.softcap) > 0.0
                )
                live_bridge = None
                if packed_direct:
                    orig_bsz, orig_seq = unpad_orig_shape
                    kept_bsz = orig_bsz
                    kept_seq = min(orig_seq, logits_to_keep)
                    total_kept_rows = kept_bsz * kept_seq
                    tail_start = orig_seq - kept_seq
                    kept_mask = unpad_mask_bool[:, tail_start:]
                    active_idx, inv_idx = _build_active_row_maps_sync_free(kept_mask.reshape(-1), n_kept_active)
                    if n_kept_active == unpad_packed_indices.numel():
                        h_active = unpad_hidden.squeeze(0)
                    else:
                        in_tail = (unpad_packed_indices % orig_seq) >= tail_start
                        packed_sel, inv_packed = _build_active_row_maps_sync_free(in_tail, n_kept_active)
                        h_active = _PackedKeptSelect.apply(unpad_hidden, packed_sel, inv_packed)
                    if can_use_deferred_linear and (h_active.requires_grad or self.lm_head.weight.requires_grad):
                        raw_logits, live_bridge = deferred_head_linear(h_active, self.lm_head.weight)
                    else:
                        raw_logits = self.lm_head(h_active)
                    use_active_head_compact = True
                else:
                    kept_bsz, kept_seq = kept_hidden_states.shape[0], kept_hidden_states.shape[1]
                    total_kept_rows = kept_bsz * kept_seq
                    use_active_head_compact = (
                        unpad_hidden is last_hidden
                        and unpad_mask_bool is not None
                        and isinstance(logits_to_keep, int)
                        and logits_to_keep == unpad_keep_tail
                        and can_active_head_compact_static
                        and 0 < n_kept_active <= int(_FULL_LOGITS_COMPACT_MAX_KEEP_RATIO * total_kept_rows)
                    )
                    if use_active_head_compact:
                        kept_mask = unpad_mask_bool[:, slice_indices]
                        kept_mask_flat = kept_mask.reshape(-1)
                        active_idx, inv_idx = _build_active_row_maps_sync_free(kept_mask_flat, n_kept_active)
                        h_active = kept_hidden_states.reshape(total_kept_rows, -1).index_select(0, active_idx)
                        if can_use_deferred_linear and (h_active.requires_grad or self.lm_head.weight.requires_grad):
                            raw_logits, live_bridge = deferred_head_linear(h_active, self.lm_head.weight)
                        else:
                            raw_logits = self.lm_head(h_active)
                    elif can_use_deferred_linear and (
                        kept_hidden_states.requires_grad or self.lm_head.weight.requires_grad
                    ):
                        raw_logits, live_bridge = deferred_head_linear(kept_hidden_states, self.lm_head.weight)
                    else:
                        raw_logits = self.lm_head(kept_hidden_states)
                can_defer_softcap = (
                    labels is None
                    and shift_labels is None
                    and not use_cache
                    and cache is None
                    and is_compact_full_logits_enabled()
                    and raw_logits.is_cuda
                    and not hasattr(raw_logits, "_local_tensor")
                    and raw_logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    and transform.softcap is not None
                    and float(transform.softcap) > 0.0
                )
                if can_defer_softcap and use_active_head_compact and raw_logits.ndim == 2:
                    logits = build_compact_logits(
                        raw_logits,
                        active_idx,
                        inv_idx.view(kept_bsz, kept_seq),
                        scatter_fn=scatter_active_rows,
                        logit_scale=transform.logit_scale,
                        softcap=transform.softcap,
                        transform_fn=lambda t, _ls=transform.logit_scale, _sc=transform.softcap: fused_scale_softcap(
                            t, _ls, _sc, inplace=False
                        ),
                        consume_in_bwd=bool(
                            raw_logits.requires_grad
                            and raw_logits.is_contiguous()
                            and not raw_logits.is_leaf
                            and not raw_logits._is_view()
                        ),
                        live_bridge=live_bridge,
                    )
                elif can_defer_softcap and not use_active_head_compact and raw_logits.ndim == 3:
                    can_consume_dense = (
                        raw_logits.requires_grad
                        and raw_logits.is_contiguous()
                        and not raw_logits.is_leaf
                        and (
                            not raw_logits._is_view()
                            or (
                                raw_logits._base is not None
                                and not raw_logits._base.is_leaf
                                and raw_logits._base.numel() == raw_logits.numel()
                            )
                        )
                        and no_custom_head_hooks
                    )
                    logits = build_deferred_softcap_logits(
                        raw_logits,
                        logit_scale=transform.logit_scale,
                        softcap=transform.softcap,
                        transform_fn=lambda t, _ls=transform.logit_scale, _sc=transform.softcap: fused_scale_softcap(
                            t, _ls, _sc, inplace=False
                        ),
                        consume_in_bwd=can_consume_dense,
                        live_bridge=live_bridge,
                    )
                else:
                    if (
                        raw_logits.is_cuda
                        and not hasattr(raw_logits, "_local_tensor")
                        and raw_logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    ):
                        can_inplace = (
                            raw_logits.is_contiguous()
                            and (
                                not torch.is_grad_enabled()
                                or (
                                    not raw_logits.is_leaf
                                    and (
                                        not raw_logits._is_view()
                                        or (
                                            raw_logits._base is not None
                                            and not raw_logits._base.is_leaf
                                            and raw_logits._base.numel() == raw_logits.numel()
                                        )
                                    )
                                )
                            )
                            and no_custom_head_hooks
                        )
                        logits = fused_scale_softcap(
                            raw_logits, transform.logit_scale, transform.softcap, inplace=can_inplace
                        )
                    else:
                        logits = transform.scale_logits(raw_logits)
                    if use_active_head_compact:
                        if (
                            labels is None
                            and shift_labels is None
                            and not use_cache
                            and cache is None
                            and is_compact_full_logits_enabled()
                            and logits.is_cuda
                            and logits.ndim == 2
                        ):
                            logits = build_compact_logits(
                                logits,
                                active_idx,
                                inv_idx.view(kept_bsz, kept_seq),
                                scatter_fn=scatter_active_rows,
                            )
                        else:
                            logits = scatter_active_rows(logits, active_idx, inv_idx, total_kept_rows).view(
                                kept_bsz, kept_seq, -1
                            )
                            register_zero_padded_logits(logits, kept_mask)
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

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        output_kwargs = {
            "loss": loss,
            "aux_loss": None,
            "logits": logits,
            "cache": getattr(outputs, cache_name),
            "hidden_states": outputs.hidden_states,
            "attentions": outputs.attentions,
            "router_logits": getattr(outputs, "router_logits", None),
        }
        extra_attrs = tuple(
            attr
            for attr in ("image_outputs", "audio_outputs", "image_hidden_states", "audio_hidden_states")
            if hasattr(outputs, attr)
        )
        if not extra_attrs:
            return LigerMoeCausalLMOutputWithPast(token_accuracy=token_accuracy, **output_kwargs)
        result = LigerMoeCausalLMOutputWithPast(token_accuracy=token_accuracy, **output_kwargs)
        for attr in extra_attrs:
            setattr(result, attr, getattr(outputs, attr))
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
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in orig_sig.parameters.values())
    has_pos_only = any(
        name != "self" and p.kind is inspect.Parameter.POSITIONAL_ONLY for name, p in orig_sig.parameters.items()
    )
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


_MUSE_GLIMMER_CUDA_HEAD_PATCHED_ATTR = "_halo_muse_glimmer_cuda_head_patched"
_MUSE_SPARK_CUDA_HEAD_PATCHED_ATTR = "_halo_muse_spark_cuda_head_patched"


def build_cuda_only_wrapper_lce_forward(
    orig_forward: Callable, *, enabled_fn: Callable[[], bool] = uses_muse_glimmer_kernels
) -> Callable:
    """CUDA-only wrapper around :func:`build_wrapper_lce_forward`: runs sync-free FLCE (and fused scale+softcap when
    ``labels is None``) on CUDA even when ``use_liger_kernel: false``, including full-width TP-sharded heads via
    chunked in-place softcap CE, falling back to ``orig_forward`` on CPU, when ``enabled_fn()`` is False, or
    when ``lm_head`` is PEFT-wrapped or unsupported."""
    lce_forward = build_wrapper_lce_forward(orig_forward)

    @functools.wraps(orig_forward)
    def cuda_wrapper_lce_forward(self, *args, **kwargs):
        if not enabled_fn():
            return orig_forward(self, *args, **kwargs)
        head = getattr(self, "lm_head", None)
        w = getattr(head, "weight", None)
        is_dtensor_w = w is not None and getattr(w, "_local_tensor", None) is not None
        mesh_dims = getattr(getattr(w, "device_mesh", None), "mesh_dim_names", None) or ()
        is_non_fsdp_dtensor = is_dtensor_w and ("tp" in mesh_dims or not hasattr(head, "unshard"))
        can_use_tp_head = (
            is_dtensor_w
            and _is_tp_sharded_full_head(head)
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
            and not kwargs.get("use_token_scaling", False)
        )
        if can_use_tp_head:
            try:
                t_check = resolve_head_transform(self)
            except (TypeError, ValueError):
                can_use_tp_head = False
            else:
                if t_check.softcap is None or t_check.vocab_size is not None:
                    can_use_tp_head = False
        if (
            head is None
            or not isinstance(head, nn.Linear)
            or ("forward" in vars(head) and not can_use_tp_head)
            or hasattr(head, "base_layer")
            or w is None
            or not w.is_cuda
            or (is_non_fsdp_dtensor and not can_use_tp_head)
        ):
            return orig_forward(self, *args, **kwargs)
        return lce_forward(self, *args, **kwargs)

    cuda_wrapper_lce_forward.__signature__ = lce_forward.__signature__
    return cuda_wrapper_lce_forward


def apply_muse_glimmer_cuda_head_patch() -> None:
    """Idempotently install the CUDA-only fused head loss / scale+softcap wrapper on
    ``MuseGlimmerForConditionalGeneration``."""
    register_kernel_warmup_units(_collect_softcap_ce_warmup_units)
    cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    if (
        getattr(cls.forward, _MUSE_GLIMMER_CUDA_HEAD_PATCHED_ATTR, False)
        or getattr(cls.forward, "__module__", "") == __name__
    ):
        return
    wrapped = build_cuda_only_wrapper_lce_forward(_UPSTREAM_MUSE_GLIMMER_FORWARD, enabled_fn=uses_muse_glimmer_kernels)
    setattr(wrapped, _MUSE_GLIMMER_CUDA_HEAD_PATCHED_ATTR, True)
    patch_layer_forward(cls, wrapped)


def apply_muse_spark_cuda_head_patch() -> None:
    """Idempotently install the CUDA-only fused head loss / scale+softcap wrapper on
    ``MuseSparkForConditionalGeneration``."""
    register_kernel_warmup_units(_collect_softcap_ce_warmup_units)
    cls = modeling_muse_spark.MuseSparkForConditionalGeneration
    if (
        getattr(cls.forward, _MUSE_SPARK_CUDA_HEAD_PATCHED_ATTR, False)
        or getattr(cls.forward, "__module__", "") == __name__
    ):
        return
    wrapped = build_cuda_only_wrapper_lce_forward(_UPSTREAM_MUSE_SPARK_FORWARD, enabled_fn=uses_muse_spark_kernels)
    setattr(wrapped, _MUSE_SPARK_CUDA_HEAD_PATCHED_ATTR, True)
    patch_layer_forward(cls, wrapped)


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
    if not hidden.is_cuda and liger_fused_linear_cross_entropy is _DEFAULT_SYNC_FREE_FLCE:
        weight, bias = transform.kept_rows(head.weight, head.bias)
        if frozen_head:
            weight, bias = weight.detach(), None if bias is None else bias.detach()
        scaled_hidden = transform.scale_hidden(hidden)
        if not torch.is_autocast_enabled() and weight.dtype != scaled_hidden.dtype:
            weight = weight.to(scaled_hidden.dtype)
            if bias is not None and bias.dtype != scaled_hidden.dtype:
                bias = bias.to(scaled_hidden.dtype)
        logits = transform.scale_logits(F.linear(scaled_hidden, weight, bias).float())
        loss_sum = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="sum")
        if return_predicted_tokens:
            preds = logits.detach().argmax(dim=-1)
            preds = torch.where(targets == ignore_index, torch.full_like(preds, -1), preds)
            return loss_sum, preds
        return loss_sum, None
    weight_aligned, bias_aligned, valid_vocab = _aligned_kept_rows(transform, head.weight, head.bias)
    if frozen_head:
        weight_aligned = weight_aligned.detach()
        bias_aligned = None if bias_aligned is None else bias_aligned.detach()
    scaled_hidden = transform.scale_hidden(hidden)
    if not torch.is_autocast_enabled() and weight_aligned.dtype != scaled_hidden.dtype:
        weight_aligned = weight_aligned.to(scaled_hidden.dtype)
        if bias_aligned is not None and bias_aligned.dtype != scaled_hidden.dtype:
            bias_aligned = bias_aligned.to(scaled_hidden.dtype)
    if liger_fused_linear_cross_entropy is _DEFAULT_SYNC_FREE_FLCE and _can_use_sync_free_flce(
        scaled_hidden, weight_aligned, targets, bias_aligned, reduction="sum"
    ):
        hidden_in = scaled_hidden if torch.is_grad_enabled() else scaled_hidden.detach()
        w_in = weight_aligned if torch.is_grad_enabled() else weight_aligned.detach()
        b_in = bias_aligned if (bias_aligned is None or torch.is_grad_enabled()) else bias_aligned.detach()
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
            valid_vocab,
            None,
        )
        return loss, predicted_tokens
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    if not torch.is_autocast_enabled() and weight.dtype != scaled_hidden.dtype:
        weight = weight.to(scaled_hidden.dtype)
        if bias is not None and bias.dtype != scaled_hidden.dtype:
            bias = bias.to(scaled_hidden.dtype)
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


def _collect_softcap_ce_warmup_units(model: nn.Module) -> list[Callable[[], None]]:
    """Collect atomic load-time warm-up units for softcapped FLCE, ``selective_log_softmax``, and
    ``fused_scale_softcap`` so :func:`warm_registered_kernels` can pool and rank-rotate them across modules."""
    if not torch.cuda.is_available():
        return []
    base = base_transformers_model(model)
    get_out = getattr(base, "get_output_embeddings", None)
    head = get_out() if callable(get_out) else None
    w = getattr(head, "weight", None)
    if w is None or w.is_meta or w.ndim != 2 or w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return []
    hints = current_warmup_hints()
    allow_cpu_staged = (
        hints.use_peft is not None
        or hints.has_images is not None
        or hints.needs_varlen is not None
        or hints.uses_head_ce is not None
        or hints.needs_full_logits is not None
    )
    if not w.is_cuda and not allow_cpu_staged:
        return []
    device = w.device if w.is_cuda else torch.device(f"cuda:{torch.cuda.current_device()}")
    dtype = w.dtype
    vocab_size = int(w.shape[0])
    if vocab_size < 1:
        return []
    units: list[Callable[[], None]] = []
    warm_no_grad = (hints.needs_no_grad is not False) or has_routed_experts(getattr(base, "config", None))
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError):
        transform = None
    if hints.needs_full_logits is True and hints.uses_head_ce is False:
        units.extend(
            build_selective_log_softmax_warmup_units(
                device,
                dtype,
                vocab_size,
                warm_no_grad=warm_no_grad,
                softcap=transform.softcap if transform is not None else None,
                logit_scale=transform.logit_scale if transform is not None else None,
                compact_only=bool(hints.compact_full_logits is True),
            )
        )
    if transform is None or transform.softcap is None or not (0.0 < float(transform.softcap) <= 60.0):
        return units
    softcap = float(transform.softcap)
    logit_scale = 1.0 if transform.logit_scale is None else float(transform.logit_scale)
    can_single_pass = softcap <= 45.0 and vocab_size <= (1 << 20) and dtype in (torch.bfloat16, torch.float32)
    warm_ce = hints.uses_head_ce is not False
    is_tp_head = _is_tp_sharded_full_head(head)
    acc_choices = (hints.return_token_accuracy,) if hints.return_token_accuracy is not None else (False, True)

    if warm_ce and is_tp_head:
        v_tp = min(_SOFTCAP_CE_BLOCK_SIZE, triton.next_power_of_2(vocab_size))
        head_fn = getattr(vars(head).get("forward"), "__func__", None)
        is_local_linears_tp = (
            head_fn is not None
            and getattr(head_fn, "__module__", "") == "halo.distributed.tensor_parallel.local_linears"
        )
        can_vp_warm = (
            is_local_linears_tp
            and getattr(head, "bias", None) is None
            and not hasattr(head, "quant_format")
            and softcap <= 35.0
            and vocab_size <= (1 << 20)
            and dtype in (torch.bfloat16, torch.float32)
        )
        if can_vp_warm:
            mesh = getattr(head.weight, "device_mesh", None)
            mesh_dims = getattr(mesh, "mesh_dim_names", None) or ()
            tp_size = int(mesh.size(mesh_dims.index("tp"))) if "tp" in mesh_dims else 2
            v_local_warm = max(1, vocab_size // max(1, tp_size))
            v_vp = min(_SOFTCAP_CE_SINGLE_PASS_BLOCK_SIZE, triton.next_power_of_2(v_local_warm))
            h_warm = max(1, int(head.in_features))
            has_g_choices = (True, False) if warm_no_grad else (True,)
            for ret_acc in acc_choices:
                for has_g in has_g_choices:

                    def _warm_vp_one(
                        v=v_vp,
                        sc=softcap,
                        ls=logit_scale,
                        dev=device,
                        dt=dtype,
                        ra=ret_acc,
                        hg=has_g,
                    ):
                        y = torch.tensor([0, min(1, v - 1), min(2, v - 1), v + 1], device=dev, dtype=torch.long)
                        stats = torch.empty((4, 4 if ra else 2), device=dev, dtype=torch.float32)
                        dy_c = torch.empty((4,), device=dev, dtype=torch.float32) if hg else None
                        z = torch.zeros((4, v), device=dev, dtype=dt)
                        _launch_vp_single_pass_softcap_ce(
                            z,
                            y,
                            stats,
                            dy_c,
                            0,
                            LABEL_IGNORE_INDEX,
                            sc,
                            ls / sc,
                            has_gradients=hg,
                            return_token_accuracy=ra,
                        )

                    _warm_vp_one._halo_warmup_weight = 10
                    units.append(_warm_vp_one)

                    def _warm_vp_reduce_one(v=v_vp, dev=device, ra=ret_acc, hg=has_g, tp=tp_size):
                        st = torch.ones((tp, 4, 4) if ra else (4, 2), device=dev, dtype=torch.float32)
                        y = torch.tensor([0, 1, 2, v + 1], device=dev, dtype=torch.long)
                        dy_c = torch.full((4,), -1.0, device=dev, dtype=torch.float32) if hg else None
                        inv_d = torch.empty((4,), device=dev, dtype=torch.float32) if hg else None
                        y_safe = torch.empty((4,), device=dev, dtype=torch.int64) if hg else None
                        bl = torch.empty((1,), device=dev, dtype=torch.float32)
                        ba = torch.empty((1,), device=dev, dtype=torch.float32) if ra else None
                        _launch_vp_reduce_stats_and_prep(
                            st,
                            y,
                            dy_c,
                            inv_d,
                            y_safe,
                            torch.ones((), device=dev, dtype=torch.float32),
                            bl,
                            ba,
                            4,
                            0,
                            v,
                            tp,
                            return_token_accuracy=ra,
                            needs_grad=hg,
                        )
                        _launch_vp_reduce_stats_and_prep(
                            st,
                            y,
                            dy_c,
                            inv_d,
                            y_safe,
                            1.0,
                            bl,
                            ba,
                            4,
                            0,
                            v,
                            tp,
                            return_token_accuracy=ra,
                            needs_grad=hg,
                        )

                    _warm_vp_reduce_one._halo_warmup_weight = 5
                    units.append(_warm_vp_reduce_one)

            def _warm_vp_finish_gi(h=h_warm, dev=device, dt=dtype):
                gi = torch.zeros((4, h), device=dev, dtype=dt)
                w = torch.zeros((4, h), device=dev, dtype=dt)
                y_s = torch.zeros((4,), device=dev, dtype=torch.long)
                inv_d = torch.ones((4,), device=dev, dtype=torch.float32)
                dy_z = torch.tensor([-1.0, 0.0, -1.0, 0.0], device=dev, dtype=torch.float32)
                _finish_single_pass_grad_input(gi, w, y_s, inv_d, dy_z, LABEL_IGNORE_INDEX, no_ignore=True)

            _warm_vp_finish_gi._halo_warmup_weight = 4

            def _warm_vp_scale_dw(h=h_warm, dev=device, dt=dtype):
                gi = torch.zeros((4, h), device=dev, dtype=dt)
                y_s = torch.zeros((4,), device=dev, dtype=torch.long)
                inv_d = torch.ones((4,), device=dev, dtype=torch.float32)
                dy_z = torch.tensor([-1.0, 0.0, -1.0, 0.0], device=dev, dtype=torch.float32)
                hs = torch.empty((4, h), device=dev, dtype=dt)
                ht = torch.empty((4, h), device=dev, dtype=torch.float32)
                _scale_hidden_for_single_pass_dw(gi, hs, ht, y_s, inv_d, dy_z, LABEL_IGNORE_INDEX, no_ignore=True)

            _warm_vp_scale_dw._halo_warmup_weight = 4

            def _warm_vp_scale_flat(dev=device, dt=dtype):
                _scale_flat_or_2d(
                    torch.zeros((_SCALE_COLS_PER_CTA,), device=dev, dtype=dt),
                    torch.ones((), device=dev, dtype=torch.float32),
                )

            units.extend((_warm_vp_finish_gi, _warm_vp_scale_dw, _warm_vp_scale_flat))
        else:
            pairs = {(ra, cg) for ra in acc_choices for cg in (True, False)}
            if True in acc_choices:
                # Checkpoint recompute runs want_acc=False, compute_grad=True even when return_token_accuracy=True.
                pairs.add((False, True))
            for ret_acc, compute_grad in sorted(pairs):

                def _warm_tp_inplace_one(
                    v=v_tp, sc=softcap, ls=logit_scale, dev=device, dt=dtype, ra=ret_acc, cg=compute_grad
                ):
                    y = torch.tensor(
                        [LABEL_IGNORE_INDEX, 0, min(1, v - 1), min(2, v - 1)], device=dev, dtype=torch.long
                    )
                    z = torch.zeros((4, v), device=dev, dtype=dt, requires_grad=cg)
                    loss_sum, _ = _FusedSoftcapCEInplace.apply(z, y, ls, sc, LABEL_IGNORE_INDEX, ra, cg)
                    if cg:
                        torch.autograd.grad(loss_sum, (z,))

                _warm_tp_inplace_one._halo_warmup_weight = 10
                units.append(_warm_tp_inplace_one)
    else:
        warm_frozen = warm_ce and hints.use_peft is not False and can_single_pass
        warm_trainable = warm_ce and (hints.use_peft is not True or not can_single_pass)
        h_warm = max(1, int(head.in_features))
        if warm_frozen:
            v_sp = min(_SOFTCAP_CE_SINGLE_PASS_BLOCK_SIZE, triton.next_power_of_2(vocab_size))
            for ret_acc in acc_choices:

                def _warm_single_pass_one(
                    v=v_sp, h=h_warm, sc=softcap, ls=logit_scale, dev=device, dt=dtype, ra=ret_acc
                ):
                    x = torch.zeros((4, h), device=dev, dtype=dt, requires_grad=True)
                    wt = torch.zeros((v, h), device=dev, dtype=dt)
                    y = torch.tensor([-100, 0, min(1, v - 1), -100], device=dev, dtype=torch.long)
                    loss, _, _ = _SyncFreeFusedLinearCrossEntropy.apply(
                        x, wt, y, None, LABEL_IGNORE_INDEX, "mean", sc, torch.float32, ra, False, ls
                    )
                    torch.autograd.grad(loss, (x,))

                _warm_single_pass_one._halo_warmup_weight = 10
                units.append(_warm_single_pass_one)

            # Directly warm the compacted (no_ignore=True) single-pass finish + scatter kernels at head.in_features,
            # since 4-row synthetic batches sit below _COMPACT_MIN_LOGITS and never trigger compaction inside .apply.
            def _warm_sp_finish_gi(h=h_warm, dev=device, dt=dtype):
                gi = torch.zeros((2, h), device=dev, dtype=dt)
                w_tiny = torch.zeros((2, h), device=dev, dtype=dt)
                y_s = torch.tensor([0, 1], device=dev, dtype=torch.long)
                inv_d = torch.ones((2,), device=dev, dtype=torch.float32)
                dy_z = torch.full((2,), -1.0, device=dev, dtype=torch.float32)
                _finish_single_pass_grad_input(gi, w_tiny, y_s, inv_d, dy_z, LABEL_IGNORE_INDEX, no_ignore=True)

            _warm_sp_finish_gi._halo_warmup_weight = 4

            def _warm_sp_finish_gi_mask(h=h_warm, dev=device, dt=dtype):
                gi = torch.zeros((4, h), device=dev, dtype=dt)
                w_tiny = torch.zeros((2, h), device=dev, dtype=dt)
                y_s = torch.tensor([-100, 0, 1, -100], device=dev, dtype=torch.long)
                inv_d = torch.ones((4,), device=dev, dtype=torch.float32)
                dy_z = torch.full((4,), -1.0, device=dev, dtype=torch.float32)
                _finish_single_pass_grad_input(gi, w_tiny, y_s, inv_d, dy_z, LABEL_IGNORE_INDEX, no_ignore=False)

            _warm_sp_finish_gi_mask._halo_warmup_weight = 5

            def _warm_sp_scatter_rows(h=h_warm, dev=device, dt=dtype):
                gi = torch.zeros((2, h), device=dev, dtype=dt)
                full_gi = torch.empty((4, h), device=dev, dtype=dt)
                _scatter_or_zero_rows(
                    gi,
                    full_gi,
                    torch.tensor([-1, 0, 1, -1], device=dev, dtype=torch.int32),
                    torch.ones((), device=dev, dtype=torch.float32),
                )

            _warm_sp_scatter_rows._halo_warmup_weight = 4
            units.extend((_warm_sp_finish_gi, _warm_sp_finish_gi_mask, _warm_sp_scatter_rows))

        if warm_trainable:
            v_bd_cap = (
                _SOFTCAP_CE_SINGLE_PASS_BLOCK_SIZE
                if (
                    can_single_pass
                    and softcap <= 35.0
                    and getattr(head, "bias", None) is None
                    and not torch.are_deterministic_algorithms_enabled()
                )
                else _SOFTCAP_CE_BLOCK_SIZE
            )
            v_bd = min(v_bd_cap, triton.next_power_of_2(vocab_size))
            if hints.is_cp_mode is True:
                combos = [("sum", False, True)]
            elif hints.is_cp_mode is False:
                combos = [("mean", False, False)]
                if True in acc_choices:
                    combos.append(("mean", True, False))
            else:
                combos = [("mean", False, False), ("sum", False, True)]
                if True in acc_choices:
                    combos.append(("mean", True, False))
            for reduction, ret_acc, ret_pred in combos:

                def _warm_bounded_one(
                    v=v_bd,
                    h=h_warm,
                    sc=softcap,
                    ls=logit_scale,
                    dev=device,
                    dt=dtype,
                    red=reduction,
                    ra=ret_acc,
                    rp=ret_pred,
                ):
                    x = torch.zeros((4, h), device=dev, dtype=dt, requires_grad=True)
                    wt = torch.zeros((v, h), device=dev, dtype=dt, requires_grad=True)
                    y = torch.tensor([-100, 0, min(1, v - 1), -100], device=dev, dtype=torch.long)
                    loss, _, _ = _SyncFreeFusedLinearCrossEntropy.apply(
                        x, wt, y, None, LABEL_IGNORE_INDEX, red, sc, torch.float32, ra, rp, ls
                    )
                    torch.autograd.grad(loss, (x, wt))

                _warm_bounded_one._halo_warmup_weight = 10
                units.append(_warm_bounded_one)

            def _warm_bd_finish_gi(h=h_warm, dev=device, dt=dtype):
                gi = torch.zeros((2, h), device=dev, dtype=dt)
                w_tiny = torch.zeros((2, h), device=dev, dtype=dt)
                y_s = torch.tensor([0, 1], device=dev, dtype=torch.long)
                inv_d = torch.ones((2,), device=dev, dtype=torch.float32)
                dy_z = torch.full((2,), -1.0, device=dev, dtype=torch.float32)
                _finish_single_pass_grad_input(gi, w_tiny, y_s, inv_d, dy_z, LABEL_IGNORE_INDEX, no_ignore=True)

            _warm_bd_finish_gi._halo_warmup_weight = 4

            def _warm_bd_scale_dw(h=h_warm, dev=device, dt=dtype):
                gi = torch.zeros((2, h), device=dev, dtype=dt)
                y_s = torch.tensor([0, 1], device=dev, dtype=torch.long)
                inv_d = torch.ones((2,), device=dev, dtype=torch.float32)
                dy_z = torch.full((2,), -1.0, device=dev, dtype=torch.float32)
                hs = torch.empty((2, h), device=dev, dtype=dt)
                ht = torch.empty((2, h), device=dev, dtype=torch.float32)
                _scale_hidden_for_single_pass_dw(gi, hs, ht, y_s, inv_d, dy_z, LABEL_IGNORE_INDEX, no_ignore=True)

            _warm_bd_scale_dw._halo_warmup_weight = 4

            def _warm_bd_finish_gi_mask(h=h_warm, dev=device, dt=dtype):
                gi = torch.zeros((4, h), device=dev, dtype=dt)
                w_tiny = torch.zeros((2, h), device=dev, dtype=dt)
                y_s = torch.tensor([-100, 0, 1, -100], device=dev, dtype=torch.long)
                inv_d = torch.ones((4,), device=dev, dtype=torch.float32)
                dy_z = torch.full((4,), -1.0, device=dev, dtype=torch.float32)
                _finish_single_pass_grad_input(gi, w_tiny, y_s, inv_d, dy_z, LABEL_IGNORE_INDEX, no_ignore=False)

            _warm_bd_finish_gi_mask._halo_warmup_weight = 5

            def _warm_bd_scale_dw_mask(h=h_warm, dev=device, dt=dtype):
                gi = torch.zeros((4, h), device=dev, dtype=dt)
                y_s = torch.tensor([-100, 0, 1, -100], device=dev, dtype=torch.long)
                inv_d = torch.ones((4,), device=dev, dtype=torch.float32)
                dy_z = torch.full((4,), -1.0, device=dev, dtype=torch.float32)
                hs = torch.empty((4, h), device=dev, dtype=dt)
                ht = torch.empty((4, h), device=dev, dtype=torch.float32)
                _scale_hidden_for_single_pass_dw(gi, hs, ht, y_s, inv_d, dy_z, LABEL_IGNORE_INDEX, no_ignore=False)

            _warm_bd_scale_dw_mask._halo_warmup_weight = 5

            def _warm_bd_scatter_rows(h=h_warm, dev=device, dt=dtype):
                gi = torch.zeros((2, h), device=dev, dtype=dt)
                full_gi = torch.empty((4, h), device=dev, dtype=dt)
                _scatter_or_zero_rows(
                    gi,
                    full_gi,
                    torch.tensor([-1, 0, 1, -1], device=dev, dtype=torch.int32),
                    torch.ones((), device=dev, dtype=torch.float32),
                )

            _warm_bd_scatter_rows._halo_warmup_weight = 4
            units.extend(
                (
                    _warm_bd_finish_gi,
                    _warm_bd_finish_gi_mask,
                    _warm_bd_scale_dw,
                    _warm_bd_scale_dw_mask,
                    _warm_bd_scatter_rows,
                )
            )

    if warm_ce:

        def _warm_async_label_compact(dev=device):
            pre = _launch_async_label_compaction(
                torch.tensor([-100, 0, 1, -1], device=dev, dtype=torch.long), LABEL_IGNORE_INDEX
            )
            pre.done_event.synchronize()

        units.append(_warm_async_label_compact)

    if transform.logit_scale is not None and hints.needs_full_logits is not False:
        compact_deferred = hints.compact_full_logits is True and uses_fused_selective_log_softmax()
        if not compact_deferred:

            def _warm_scale_softcap(sc=softcap, ls=logit_scale, dev=device, dt=dtype, wng=warm_no_grad):
                z = torch.zeros((2, 64), device=dev, dtype=dt, requires_grad=True)
                out = fused_scale_softcap(z, ls, sc, inplace=False)
                torch.autograd.grad(out.sum(), (z,))
                z2 = torch.zeros((2, 64), device=dev, dtype=dt, requires_grad=True)
                out2 = fused_scale_softcap(z2 * 1.0, ls, sc, inplace=True)
                torch.autograd.grad(out2.sum(), (z2,))
                if wng:
                    with torch.no_grad():
                        fused_scale_softcap(z.detach(), ls, sc, inplace=False)

            _warm_scale_softcap._halo_warmup_weight = 6
            units.append(_warm_scale_softcap)

        def _warm_scatter_active(dev=device, dt=dtype, only_maps=compact_deferred):
            active_idx, inv_idx = _build_active_row_maps_sync_free(torch.tensor([True, False], device=dev), 1)
            src = torch.zeros((1, 64), device=dev, dtype=dt, requires_grad=not only_maps)
            if only_maps:
                with torch.no_grad():
                    scatter_active_rows(src, active_idx, inv_idx, 2)
            else:
                out_s = scatter_active_rows(src, active_idx, inv_idx, 2)
                torch.autograd.grad(out_s.sum(), (src,))

        units.append(_warm_scatter_active)

    return units


def warm_softcap_ce_kernels(model: nn.Module) -> None:
    """Rank-rotated load-time warm-up of softcapped FLCE and ``fused_scale_softcap`` Triton kernels so Step 1 does not
    cold-compile them in lockstep across ranks. Rank-local, no collective."""
    for unit in rotate_units_for_local_rank(_collect_softcap_ce_warmup_units(model)):
        unit()
