"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in one block mask per row and forward. A
KV-cache decode step runs the eager attention."""

from __future__ import annotations

import contextlib
import functools
import logging
import threading
from collections import OrderedDict
from collections.abc import Iterator
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import uses_direct_flash_replay
from halo.hardware import is_cuda_stream_capturing, read_cuda_memory_watermarks
from halo.kernels.inkling2_attention import (
    FactorizedRelativeBias,
    fused_inkling2_attention,
    fused_inkling2_attention_factorized,
    fused_inkling2_attention_factorized_with_lse,
    fused_inkling2_attention_with_lse,
    replay_inkling2_attention,
    replay_inkling2_attention_factorized,
    resolve_inkling2_attention_block_n,
    resolve_kv_q_end,
    supports_factorized_inkling2_attention,
    supports_fused_inkling2_attention,
    uses_fused_inkling2_attention,
    warm_inkling2_attention_kernels,
)
from halo.kernels.inkling2_conv import warm_inkling2_conv_kernels
from halo.kernels.inkling2_glu import warm_inkling2_glu_kernels
from halo.kernels.inkling2_norm import warm_inkling2_norm_kernels
from halo.kernels.inkling2_residual import warm_inkling2_residual_kernels
from halo.kernels.inkling2_sink import fused_sink_scale_transpose, supports_fused_sink_scale
from halo.kernels.lowp.frozen_bank import (
    reserve_post_budget_replay_bytes,
    resolve_post_budget_replay_spare_bytes,
)
from halo.models.attention.backend_setup import is_recompute_replay_paused
from halo.models.gradient_checkpointing import active_recompute_scope

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
_PACKED_BLOCK_MASK_ATTR = "_inkling2_relative_flex_packed_block_mask"
_TRITON_SCHEDULE_ATTR = "_inkling2_triton_attn_schedule"
POSITION_RESTARTS_ATTR = "_inkling2_restarts"
POSITION_IS_ARANGE_ATTR = "_inkling2_is_arange"
_MAX_STATIC_TRITON_SCHEDULES = 32
# Keep at least 8 GiB free above allocated CUDA memory; wait until persistent frozen-bank calibration settles so
# Pass-1 attention replay never inflates warmup peak or shrinks the persistent bf16 expert cache on H200/B300.
_INKLING2_REPLAY_MIN_FREE_BYTES = 8 * 1024**3
_MIN_INKLING2_ATTN_REPLAY_TOKENS = 2048
_static_triton_schedules_lock = threading.Lock()
_static_triton_schedules: OrderedDict[
    tuple[torch.device, int | None, int, int, int], tuple[torch.Tensor, torch.Tensor]
] = OrderedDict()
_text_only_input_ids_tls = threading.local()
_mask_probe_tls = threading.local()

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)


@contextlib.contextmanager
def scoped_text_only_input_ids(active: bool) -> Iterator[None]:
    """Mark an enclosing ``CausalLM``/``ConditionalGeneration`` forward as invoked with text-only ``input_ids`` (no
    user-supplied ``inputs_embeds`` and no vision/video inputs)."""
    prev = getattr(_text_only_input_ids_tls, "active", False)
    _text_only_input_ids_tls.active = bool(active)
    try:
        yield
    finally:
        _text_only_input_ids_tls.active = prev


def is_text_only_input_ids_active() -> bool:
    """Whether the current thread is inside a text-only ``input_ids`` top-level forward."""
    return bool(getattr(_text_only_input_ids_tls, "active", False))


@contextlib.contextmanager
def scoped_mask_probe(probe: tuple | None) -> Iterator[None]:
    """Scope an async side-stream ``(attention_mask == 1).all()`` (and optional position-restart) probe strictly to a
    single ``self.model(...)`` call so recycled pinned ring slots can never outlive that forward."""
    prev = getattr(_mask_probe_tls, "probe", None)
    _mask_probe_tls.probe = probe
    try:
        yield
    finally:
        _mask_probe_tls.probe = prev


def has_active_mask_probe(attention_mask: torch.Tensor | None) -> bool:
    """Whether an unconsumed async side-stream mask probe matches ``attention_mask`` and its version."""
    probe = getattr(_mask_probe_tls, "probe", None)
    if probe is None or attention_mask is None:
        return False
    return probe[0] == id(attention_mask) and probe[1] == attention_mask._version


def consume_mask_and_pos_probe(
    attention_mask: torch.Tensor, position_ids: torch.Tensor | None = None
) -> tuple[bool | None, bool | None]:
    """Consume the scoped async mask (and optional position-restart) probe if it matches ``attention_mask`` and its
    version; returns ``(all_ones, has_pos_restart)`` where either element may be ``None`` if unavailable."""
    probe = getattr(_mask_probe_tls, "probe", None)
    if probe is None:
        return None, None
    if len(probe) == 4:
        mask_id, mask_ver, host_slot, done_event = probe
        pos_id = pos_ver = 0
    else:
        mask_id, mask_ver, pos_id, pos_ver, host_slot, done_event = probe
    if mask_id != id(attention_mask) or mask_ver != attention_mask._version:
        return None, None
    _mask_probe_tls.probe = None
    done_event.synchronize()
    all_ones = bool(host_slot[0].item())
    pos_restarts: bool | None = None
    if pos_id != 0 and position_ids is not None and id(position_ids) == pos_id and position_ids._version == pos_ver:
        pos_restarts = bool(host_slot[1].item())
    return all_ones, pos_restarts


def consume_mask_probe(attention_mask: torch.Tensor) -> bool | None:
    """Consume the scoped async all-ones mask probe if it matches ``attention_mask`` and its version; else None."""
    all_ones, _ = consume_mask_and_pos_probe(attention_mask, None)
    return all_ones


# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every call is one row of more than one tile: a batch runs row by row, and a
# shorter row is padded to this length.
_MIN_ROW_LENGTH = _TILE + 1

# Every call has one shape family per attention signature (heads, widths, relative extent and scaling of the layer; all
# inputs requiring grad or none), so it compiles twice per signature, a training and a forward-only graph, both at
# warm-up. Dynamic, so each micro-batch's length reuses the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _triton_attention_schedule(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
    block_n: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Cached ``(first, valid, kv_q_end)`` on ``position_ids`` so all layers and recomputes share one index pass."""
    cache = getattr(position_ids, _TRITON_SCHEDULE_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _TRITON_SCHEDULE_ATTR, cache)
    key = (window, batch, length, block_n)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1], entry[2], entry[3]

    valid = None if padding_mask is None else padding_mask.bool().to(torch.int8).contiguous()
    no_restarts = getattr(position_ids, POSITION_RESTARTS_ATTR, None) is False
    capturing = position_ids.is_cuda and is_cuda_stream_capturing()
    if no_restarts and not capturing:
        static_key = (position_ids.device, window, batch, length, block_n)
        with _static_triton_schedules_lock:
            static_entry = _static_triton_schedules.get(static_key)
            if static_entry is not None:
                _static_triton_schedules.move_to_end(static_key)
        if static_entry is not None:
            first, kv_q_end = static_entry
        else:
            if window is None:
                first = torch.zeros((batch, length), device=position_ids.device, dtype=torch.int32)
            else:
                index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
                first = torch.clamp(index - (window - 1), min=0).unsqueeze(0).expand(batch, -1).contiguous()
            kv_q_end = resolve_kv_q_end(first, block_n)
            with _static_triton_schedules_lock:
                _static_triton_schedules[static_key] = (first, kv_q_end)
                _static_triton_schedules.move_to_end(static_key)
                while len(_static_triton_schedules) > _MAX_STATIC_TRITON_SCHEDULES:
                    _static_triton_schedules.popitem(last=False)
    else:
        first = _first_keys(position_ids, window, batch, length).contiguous()
        kv_q_end = resolve_kv_q_end(first, block_n)
    cache[key] = (padding_mask, first, valid, kv_q_end)
    return first, valid, kv_q_end


@functools.cache
def _inkling2_device_total_memory(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).total_memory


_inkling2_replay_live_lock = threading.Lock()
_inkling2_replay_live_bytes: dict[int, int] = {}


class _Inkling2ReplayLease:
    """Tracks live Pass-1 attention replay stash bytes for one layer and releases them on Pass-2 consume or GC."""

    __slots__ = ("_dev_idx", "_nbytes")

    def __init__(self, dev_idx: int, nbytes: int) -> None:
        self._dev_idx = dev_idx
        self._nbytes = nbytes

    def release(self) -> None:
        nbytes = self._nbytes
        if nbytes <= 0:
            return
        self._nbytes = 0
        with _inkling2_replay_live_lock:
            cur = _inkling2_replay_live_bytes.get(self._dev_idx, 0)
            _inkling2_replay_live_bytes[self._dev_idx] = max(0, cur - nbytes)

    def __del__(self) -> None:
        self.release()


def _reserve_inkling2_replay_bytes(device: torch.device, extra_bytes: int) -> _Inkling2ReplayLease | None:
    """Reserve ``extra_bytes`` for one layer's Pass-1 ``(out, lse)`` stash.

    When persistent frozen expert banks are active on ``device``, waits until Step-5 calibration and initial bank
    pinning finish and bounds cumulative live stashes strictly within the post-peak headroom cushion (never evicting
    pinned banks and refusing ``raw_budget <= 0`` tight-VRAM runs); otherwise enforces an 8 GiB free floor."""
    if is_recompute_replay_paused() or extra_bytes <= 0 or device.type != "cuda":
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    spare = resolve_post_budget_replay_spare_bytes(device)
    if spare is not None:
        return (
            None if spare < extra_bytes else reserve_post_budget_replay_bytes(device, extra_bytes, spare_bytes=spare)
        )
    try:
        total_mem = _inkling2_device_total_memory(dev_idx)
        allocated, _, _, _ = read_cuda_memory_watermarks(dev_idx, need_reserved=False, need_peak_alloc=False)
    except RuntimeError:
        return None
    if (total_mem - allocated - _INKLING2_REPLAY_MIN_FREE_BYTES) < extra_bytes:
        return None
    with _inkling2_replay_live_lock:
        _inkling2_replay_live_bytes[dev_idx] = _inkling2_replay_live_bytes.get(dev_idx, 0) + extra_bytes
    return _Inkling2ReplayLease(dev_idx, extra_bytes)


def run_triton_inkling2_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor | FactorizedRelativeBias,
    sinks: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    sliding_window: int | None,
    scaling: float,
    *,
    output_gate: torch.Tensor | None = None,
    overwrite_bias: bool = False,
    overwrite_gate: bool = False,
    replay_module: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Direct Triton attention dispatch for callers that already verified shapes, dtypes, and ``uses_fused_inkling2_attention``."""
    batch, heads, length, head_dim = query.shape
    block_n = resolve_inkling2_attention_block_n(query.dtype, head_dim)
    first, valid, kv_q_end = _triton_attention_schedule(
        position_ids, attention_mask, sliding_window, batch, length, block_n
    )
    is_factorized = isinstance(position_bias, FactorizedRelativeBias)
    if is_factorized:
        relative_states, proj = position_bias
        extent = proj.shape[1]
    else:
        extent = position_bias.shape[-1]
    has_far = sliding_window is None or sliding_window > extent
    kv_heads = key.shape[1]
    valid_is_none = valid is None

    scope = active_recompute_scope() if replay_module is not None else None
    if (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and query.is_cuda
        and batch * length >= _MIN_INKLING2_ATTN_REPLAY_TOKENS
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
    ):
        slot = scope.slot(replay_module, "inkling2_attn_replay")
        if not scope.is_recompute:
            extra_bytes = query.numel() * query.element_size() + batch * heads * length * 4
            lease = _reserve_inkling2_replay_bytes(query.device, extra_bytes) if not torch.is_grad_enabled() else None
            if lease is not None:
                try:
                    if is_factorized:
                        out, lse_log2, meta = fused_inkling2_attention_factorized_with_lse(
                            query,
                            key,
                            value,
                            relative_states,
                            proj,
                            sinks,
                            first,
                            valid,
                            scaling,
                            output_gate=output_gate,
                            has_far=has_far,
                        )
                    else:
                        out, lse_log2, meta = fused_inkling2_attention_with_lse(
                            query,
                            key,
                            value,
                            position_bias,
                            sinks,
                            first,
                            valid,
                            scaling,
                            output_gate=output_gate,
                            has_far=has_far,
                        )
                except BaseException:
                    lease.release()
                    raise
                slot["replay"] = (
                    is_factorized,
                    out.detach(),
                    lse_log2.detach(),
                    meta,
                    has_far,
                    float(scaling),
                    output_gate is not None,
                    extent,
                    kv_heads,
                    valid_is_none,
                    lease,
                )
                return out
        else:
            entry = slot.pop("replay", None)
            if entry is not None:
                (
                    saved_fac,
                    saved_out,
                    saved_lse,
                    saved_meta,
                    saved_has_far,
                    saved_scale,
                    saved_gated,
                    saved_extent,
                    saved_kv_heads,
                    saved_valid_is_none,
                    lease,
                ) = entry
                lease.release()
            if entry is not None and torch.is_grad_enabled():
                needs_any_grad = (
                    query.requires_grad
                    or key.requires_grad
                    or value.requires_grad
                    or sinks.requires_grad
                    or (output_gate is not None and output_gate.requires_grad)
                    or (
                        (relative_states.requires_grad or proj.requires_grad)
                        if is_factorized
                        else position_bias.requires_grad
                    )
                )
                if (
                    needs_any_grad
                    and saved_fac == is_factorized
                    and saved_has_far == has_far
                    and saved_scale == float(scaling)
                    and saved_gated == (output_gate is not None)
                    and saved_extent == extent
                    and saved_kv_heads == kv_heads
                    and saved_valid_is_none == valid_is_none
                    and saved_out.shape == (batch, length, heads, head_dim)
                    and saved_out.dtype == query.dtype
                    and saved_out.device == query.device
                    and saved_lse.shape == (batch, heads, length)
                ):
                    if is_factorized:
                        return replay_inkling2_attention_factorized(
                            query,
                            key,
                            value,
                            relative_states,
                            proj,
                            sinks,
                            first,
                            valid,
                            kv_q_end,
                            scaling,
                            saved_out,
                            saved_lse,
                            saved_meta,
                            output_gate=output_gate,
                            has_far=has_far,
                            overwrite_gate=overwrite_gate,
                        )
                    return replay_inkling2_attention(
                        query,
                        key,
                        value,
                        position_bias,
                        sinks,
                        first,
                        valid,
                        kv_q_end,
                        scaling,
                        saved_out,
                        saved_lse,
                        saved_meta,
                        output_gate=output_gate,
                        has_far=has_far,
                        overwrite_bias=overwrite_bias,
                        overwrite_gate=overwrite_gate,
                    )

    if is_factorized:
        return fused_inkling2_attention_factorized(
            query,
            key,
            value,
            relative_states,
            proj,
            sinks,
            first,
            valid,
            kv_q_end,
            scaling,
            output_gate=output_gate,
            has_far=has_far,
            overwrite_gate=overwrite_gate,
        )
    return fused_inkling2_attention(
        query,
        key,
        value,
        position_bias,
        sinks,
        first,
        valid,
        kv_q_end,
        scaling,
        output_gate=output_gate,
        has_far=has_far,
        overwrite_bias=overwrite_bias,
        overwrite_gate=overwrite_gate,
    )


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[seq]``. Analytical O(L + (L/128)^2) tile classification matching
    ``create_block_mask`` bit-for-bit without evaluating the O(L^2) grid. One mask function for every call, so the
    window and an absent padding mask are no guard of the compiled graph."""
    length = first.shape[0]
    n_tiles = (length + _TILE - 1) // _TILE
    padded = n_tiles * _TILE
    pad = padded - length
    device = first.device

    if pad:
        first_pad = torch.nn.functional.pad(first, (0, pad), value=padded)
        valid_pad = torch.nn.functional.pad(valid, (0, pad), value=0)
    else:
        first_pad, valid_pad = first, valid

    tile_first = first_pad.view(n_tiles, _TILE)
    tile_valid = valid_pad.view(n_tiles, _TILE) > 0
    tile_first_min = tile_first[:, 0]
    tile_first_max = tile_first[:, -1]

    pos_in_tile = torch.arange(padded, device=device, dtype=torch.int32).view(n_tiles, _TILE)
    last_valid = torch.where(tile_valid, pos_in_tile, -1).amax(dim=1)
    all_valid = tile_valid.all(dim=1)

    tile_ids = torch.arange(n_tiles, device=device, dtype=torch.int32)
    q_tiles = tile_ids[:, None]
    kv_tiles = tile_ids[None, :]
    kv_starts = kv_tiles * _TILE

    q_in_bounds = (tile_ids + 1) * _TILE <= length
    full = (kv_tiles < q_tiles) & q_in_bounds[:, None] & all_valid[None, :] & (tile_first_max[:, None] <= kv_starts)
    reached = ((kv_tiles < q_tiles) & (last_valid[None, :] >= tile_first_min[:, None])) | (
        (kv_tiles == q_tiles) & (last_valid[None, :] >= 0)
    )
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=_TILE, mask_mod=mask_mod, seq_lengths=(length, length)
    )


def _packed_batch_block_mask(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> BlockMask:
    """One block mask over all ``batch`` rows packed into ``[1, max(batch * length, _MIN_ROW_LENGTH)]``, with each row
    isolated by its own offset ``b * length``."""
    cache = getattr(position_ids, _PACKED_BLOCK_MASK_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _PACKED_BLOCK_MASK_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    row_offsets = torch.arange(batch, device=first.device, dtype=torch.int32) * length
    first_packed = (first + row_offsets[:, None]).reshape(batch * length)
    if padding_mask is None:
        valid_packed = torch.ones(batch * length, dtype=torch.int32, device=first.device)
    else:
        valid_packed = padding_mask.bool().to(torch.int32).reshape(batch * length)
    total = batch * length
    if total < _MIN_ROW_LENGTH:
        tail = torch.arange(total, _MIN_ROW_LENGTH, device=first.device, dtype=torch.int32)
        first_packed = torch.cat([first_packed, tail], dim=0)
        valid_packed = torch.nn.functional.pad(valid_packed, (0, _MIN_ROW_LENGTH - total), value=1)
    block_mask = _row_block_mask(first_packed.clone(), valid_packed.clone())
    cache[key] = (padding_mask, block_mask)
    return block_mask


def _row_block_masks(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> list[BlockMask]:
    """One mask per batch row, each over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past ``length``
    reaches itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    # Each row's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
    block_masks = [
        _row_block_mask(row_first.clone(), row_valid.clone())
        for row_first, row_valid in zip(first, valid, strict=True)
    ]
    cache[key] = (padding_mask, block_masks)
    return block_masks


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[1, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


inkling2_relative_flex_mask._halo_skips_packed_probe = True


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    output_gate: torch.Tensor | None = None,
    overwrite_bias: bool = False,
    overwrite_gate: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        out, weights = inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
        if output_gate is not None:
            out = (out.float() * torch.sigmoid(output_gate.float())).to(out.dtype)
        return out, weights
    batch, _, length, _ = query.shape
    factorized = isinstance(position_bias, FactorizedRelativeBias)
    if key.shape[2] != length:
        if factorized:
            position_bias = position_bias.relative_states @ position_bias.proj
        out, weights = inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
        if output_gate is not None:
            out = (out.float() * torch.sigmoid(output_gate.float())).to(out.dtype)
        return out, weights
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
        setattr(position_ids, POSITION_RESTARTS_ATTR, False)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")

    triton_mask_ok = attention_mask is None or (
        attention_mask.device == query.device and attention_mask.shape == (batch, length)
    )
    if factorized:
        relative_states, proj = position_bias
        if (
            position_ids.device == query.device
            and triton_mask_ok
            and supports_factorized_inkling2_attention(
                query, key, value, relative_states, proj, sinks, output_gate=output_gate
            )
        ):
            block_n = resolve_inkling2_attention_block_n(query.dtype, query.shape[3])
            first, valid, kv_q_end = _triton_attention_schedule(
                position_ids, attention_mask, sliding_window, batch, length, block_n
            )
            return fused_inkling2_attention_factorized(
                query,
                key,
                value,
                relative_states,
                proj,
                sinks,
                first,
                valid,
                kv_q_end,
                scaling,
                output_gate=output_gate,
                has_far=sliding_window is None or sliding_window > proj.shape[1],
                overwrite_gate=overwrite_gate,
            ), None
        position_bias = relative_states @ proj

    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )

    if (
        position_ids.device == query.device
        and triton_mask_ok
        and supports_fused_inkling2_attention(query, key, value, position_bias, sinks, output_gate=output_gate)
    ):
        block_n = resolve_inkling2_attention_block_n(query.dtype, query.shape[3])
        first, valid, kv_q_end = _triton_attention_schedule(
            position_ids, attention_mask, sliding_window, batch, length, block_n
        )
        return fused_inkling2_attention(
            query,
            key,
            value,
            position_bias,
            sinks,
            first,
            valid,
            kv_q_end,
            scaling,
            output_gate=output_gate,
            has_far=sliding_window is None or sliding_window > extent,
            overwrite_bias=overwrite_bias,
            overwrite_gate=overwrite_gate,
        ), None

    # On CUDA with batch > 1, pack all batch rows along the sequence axis so FlexAttention runs once with B=1 (reusing
    # the exact warmed graph and position_bias strides) instead of launching B sequential calls.
    pack_batch = query.is_cuda and batch > 1
    if pack_batch:
        heads, kv_heads, head_dim = query.shape[1], key.shape[1], query.shape[3]
        total = batch * length
        block_mask = _packed_batch_block_mask(position_ids, attention_mask, sliding_window, batch, length)
        query_p = query.transpose(0, 1).reshape(1, heads, total, head_dim).contiguous()
        key_p = key.transpose(0, 1).reshape(1, kv_heads, total, head_dim).contiguous()
        value_p = value.transpose(0, 1).reshape(1, kv_heads, total, head_dim).contiguous()
        bias_p = position_bias.transpose(0, 1).reshape(1, heads, total, extent).contiguous()
        padding = max(_MIN_ROW_LENGTH - total, 0)
        if padding:
            query_p, key_p, value_p = (
                torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query_p, key_p, value_p)
            )
            bias_p = torch.nn.functional.pad(bias_p, (0, 0, 0, padding))
        records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query_p, key_p, value_p, bias_p))
        if records_grad:
            query_p, key_p, value_p, bias_p = (
                t if t.requires_grad else t.detach().requires_grad_() for t in (query_p, key_p, value_p, bias_p)
            )
        with torch.set_grad_enabled(records_grad), torch.autocast(query_p.device.type, enabled=False):
            out, aux = _compiled_flex(
                query_p,
                key_p,
                value_p,
                score_mod=_relative_score_mod(bias_p),
                block_mask=block_mask,
                scale=scaling,
                enable_gqa=kv_heads != heads,
                return_aux=AuxRequest(lse=True),
                kernel_options=None if query_p.dtype == torch.float32 else _KERNEL_OPTIONS,
            )
        out = out[:, :, :total]
        lse = aux.lse[:, :, :total]
        sinks_p = sinks.transpose(0, 1).reshape(1, heads, total, 1)
        if supports_fused_sink_scale(out, lse, sinks_p):
            out = fused_sink_scale_transpose(out, lse, sinks_p).reshape(batch, length, heads, head_dim)
        else:
            sink_share = torch.sigmoid(lse - sinks_p.squeeze(-1).float())
            out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)
            out = out.transpose(1, 2).contiguous().reshape(batch, length, heads, head_dim)
        if output_gate is not None:
            out = (out.float() * torch.sigmoid(output_gate.float())).to(out.dtype)
        return out, None

    block_masks = _row_block_masks(position_ids, attention_mask, sliding_window, batch, length)
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        position_bias = torch.nn.functional.pad(position_bias.contiguous(), (0, 0, 0, padding))
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value, position_bias = (
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            position_bias.contiguous(),
        )
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    outputs, normalizers = [], []
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        for row, block_mask in enumerate(block_masks):
            out, aux = _compiled_flex(
                query[row : row + 1],
                key[row : row + 1],
                value[row : row + 1],
                score_mod=_relative_score_mod(position_bias[row : row + 1]),
                block_mask=block_mask,
                scale=scaling,
                enable_gqa=key.shape[1] != query.shape[1],
                return_aux=AuxRequest(lse=True),
                kernel_options=None if query.dtype == torch.float32 else _KERNEL_OPTIONS,
            )
            outputs.append(out)
            normalizers.append(aux.lse)
    out = outputs[0][:, :, :length] if batch == 1 else torch.cat(outputs)[:, :, :length]
    lse = normalizers[0][:, :, :length] if batch == 1 else torch.cat(normalizers)[:, :, :length]
    if supports_fused_sink_scale(out, lse, sinks):
        out = fused_sink_scale_transpose(out, lse, sinks)
    else:
        # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
        sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
        out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype).transpose(1, 2).contiguous()
    if output_gate is not None:
        out = (out.float() * torch.sigmoid(output_gate.float())).to(out.dtype)
    return out, None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def _warm_family_triton_kernels(model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device) -> None:
    """Precompile the fused Inkling 2 residual, message-gate, short-conv, GLU and norm Triton kernels at load."""
    if device.type != "cuda":
        return
    residual_classes = (
        inkling2_modeling.Inkling2BlockAttentionResidual,
        inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
        inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
    )
    conv_classes = (
        inkling2_modeling.Inkling2ShortConvolution,
        inkling2_loop_modeling.Inkling2LoopShortConvolution,
    )
    dyn_conv_classes = (
        inkling2_modeling.Inkling2DynamicShortConvolution,
        inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
    )
    scaled_clip_classes = (
        inkling2_modeling.Inkling2ScaledL2Clip,
        inkling2_modeling.Inkling2LogScaledL2Clip,
        inkling2_loop_modeling.Inkling2LoopScaledL2Clip,
        inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,
    )
    query_counts: set[int] = set()
    query_dtypes: set[torch.dtype] = set()
    hidden: int | None = None
    eps = 1e-6
    has_message_gate = False
    conv_kernels: set[int] = set()
    kv_heads_dims: set[tuple[int, int]] = set()
    norm_dims: set[int] = set()
    scale_dtypes: set[torch.dtype] = set()

    for module in model.modules():
        if isinstance(module, residual_classes):
            q = module.query
            hidden = q.shape[-1]
            query_dtypes.add(q.dtype)
            if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual):
                query_counts.add(q.shape[-2])
            else:
                query_counts.add(q.numel() // hidden)
            norm = getattr(module, "norm", None)
            if norm is not None:
                eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", eps))
        elif isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate):
            has_message_gate = True
        elif isinstance(module, conv_classes):
            conv_kernels.add(module.conv_kernel_size)
        elif isinstance(module, dyn_conv_classes):
            conv_kernels.add(module.conv_kernel_size)
            kv_heads_dims.add((module.num_heads, module.static_weight.shape[-1] // module.num_heads))
        elif isinstance(module, scaled_clip_classes):
            norm_dims.add(module.scale.shape[-1])
            scale_dtypes.add(module.scale.dtype)

    if hidden is not None and query_counts:
        for q_dtype in sorted(query_dtypes | {dtype}, key=str):
            warm_inkling2_residual_kernels(
                device, dtype, q_dtype, hidden, tuple(sorted(query_counts)), eps, with_message_gate=has_message_gate
            )
    if hidden is not None and conv_kernels:
        if kv_heads_dims:
            for kv_heads, head_dim in sorted(kv_heads_dims):
                warm_inkling2_conv_kernels(device, dtype, hidden, kv_heads, head_dim, tuple(sorted(conv_kernels)))
        else:
            warm_inkling2_conv_kernels(device, dtype, hidden, 0, 0, tuple(sorted(conv_kernels)))
    warm_inkling2_glu_kernels(device, dtype)
    if norm_dims:
        warm_inkling2_norm_kernels(device, dtype, norm_dims, scale_dtypes | {dtype})


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the block-mask graph and, per attention signature of the model, the training and forward-only graphs,
    so no rank compiles one mid-run. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if device.type == "cuda" and uses_fused_inkling2_attention():
        warm_inkling2_attention_kernels(
            device,
            dtype,
            {(c.heads, c.kv_heads, c.head_dim, c.extent, c.scaling) for c in calls},
        )
        _warm_family_triton_kernels(model, dtype=dtype, device=device)
        logger.info(f"Compiled the {INKLING2_RELATIVE_FLEX} Triton attention kernels of {len(calls)} call(s)")
        return
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        for records_grad in (True, False):

            def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

            out, _ = inkling2_relative_flex_attention(
                None,
                zeros(1, call.heads, seq, call.head_dim),
                zeros(1, call.kv_heads, seq, call.head_dim),
                zeros(1, call.kv_heads, seq, call.head_dim),
                None,
                call.scaling,
                position_bias=zeros(1, call.heads, seq, call.extent),
                sinks=zeros(1, call.heads, seq, 1),
                position_ids=position_ids,
            )
            if records_grad:
                out.sum().backward()
                # Also warm sink kernel backward with frozen sinks (attention LoRA without sink_proj).
                out_fs = torch.zeros(1, call.heads, seq, call.head_dim, device=device, dtype=dtype, requires_grad=True)
                lse_fs = torch.zeros(1, call.heads, seq, device=device, dtype=torch.float32, requires_grad=True)
                sinks_fs = torch.zeros(1, call.heads, seq, 1, device=device, dtype=dtype)
                if supports_fused_sink_scale(out_fs, lse_fs, sinks_fs):
                    torch.autograd.grad(fused_sink_scale_transpose(out_fs, lse_fs, sinks_fs).sum(), (out_fs, lse_fs))
    _warm_family_triton_kernels(model, dtype=dtype, device=device)
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (training and "
        "forward-only)"
    )
