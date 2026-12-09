"""The ``sdpa_flex_sliding`` attention: masked causal layers on compiled batched FlexAttention (with analytic O(S) block
masks on pure causal rows), wide-head global layers on matmul attention within budget and query-tiled GQA causal
attention (or per-document mem-efficient attention) past it, and the rest on ``sdpa``."""

from __future__ import annotations

import functools
import logging
import weakref

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag, uses_direct_flash_replay
from halo.hardware import is_cuda_stream_capturing, is_hopper_gpu
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.kernels.tiled_gqa_causal_attention import (
    tiled_gqa_causal_attention,
    warm_tiled_gqa_causal_kernels,
)
from halo.log import warn_once
from halo.models.attention.backend_setup import has_attention_replay_headroom, run_replayed_direct_flash
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.inkling2_relative_flex import consume_mask_probe
from halo.models.attention.layout import AttentionCall, attention_call, attention_calls, has_sliding_window_layers
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    declared_model_class,
    effective_attn_implementation,
    flash_kernel,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
)
from halo.models.gradient_checkpointing import active_recompute_scope

logger = logging.getLogger(__name__)

SDPA_FLEX_SLIDING = "sdpa_flex_sliding"

# Saved for backward per score: the fp32 softmax output and the 16-bit weights.
_SAVED_BYTES_PER_SCORE = 6
# 16 heads at 4,096 tokens per row; past it a global layer moves to mem-efficient SDPA.
MATMUL_GLOBAL_BUDGET_BYTES = 2 * 2**30

# Tuned on Gemma 4's head_dim-256 sliding layers on SM100 (compute capability 10.x). A length-dependent choice would be
# a guard the compiled kernel recompiles on.
_SM100_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 2,
}
# The 99 KiB of shared memory per block of compute capability 8.6, 8.9 and 12.x, which neither SM100's tiles nor
# FlexAttention's defaults fit at head_dim 256; these do: torch's own SM120 forward tiles and a 32-wide backward.
_COMPACT_SHARED_MEMORY_BYTES = 99 * 1024
_COMPACT_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 32,
    "BLOCK_N": 64,
    "fwd_num_warps": 4,
    "fwd_num_stages": 2,
    "BLOCK_M1": 32,
    "BLOCK_N1": 32,
    "BLOCK_M2": 32,
    "BLOCK_N2": 32,
    "bwd_num_warps": 8,
    "bwd_num_stages": 2,
}
_TUNED_HEAD_DIM = 256

# FlexAttention's block-sparsity tile.
_TILE = 128
FLEX_BLOCK_TILE = _TILE
# The narrowest query/key or value head Inductor's FlexAttention kernel takes (``tl.dot``'s minimum); a narrower
# one keeps SDPA, as a head wider than FLASH_MAX_HEAD_DIM does.
FLEX_MIN_HEAD_DIM = 16
# Query rows of a dense mask reduced to key runs per pass, to bound the temporaries.
_INTERVAL_ROWS = 256

# On the dense mask (empty for a mask SDPA serves), so every layer of a forward shares them and they are freed with it.
_BLOCK_MASKS_ATTR = "_flex_sliding_block_masks"
_DOCUMENTS_ATTR = "_flex_sliding_documents"
_DOC_IDS_ATTR = "_flex_sliding_doc_ids"
_PURE_SLIDING_WINDOW_ATTR = "_flex_sliding_pure_window"
# Minimum sequence length where tiled GQA causal attention beats the un-tiled matmul path on wide-head global layers.
_TILED_WIDE_MIN_SEQ = 512
# Past 2k tokens (or batched 1k rows with >=2k total tokens, e.g. 1024x8), lower-triangular tiled GQA cuts saved
# attention probs VRAM (3.8 GiB at 1024x8) and non-GEMM softmax/mask HBM traffic vs full-square matmul.
_TILED_PREFER_OVER_MATMUL_SEQ = 2048
_TILED_PREFER_OVER_MATMUL_BATCHED_SEQ = 1024
_TILED_PREFER_OVER_MATMUL_MIN_TOKENS = 2048
# Minimum B*S on Hopper/Blackwell where FA3/FA4 WGMMA throughput overcomes launch overhead over PyTorch flash SDPA.
# Hopper FA3 wins from >=1k tokens (avoiding BSHD transpose copies on D=256 sliding layers); keep FA4 gated at 2k.
_FA3_UNWINDOWED_MIN_TOKENS = 1024
_FA4_UNWINDOWED_MIN_TOKENS = 2048
# Bounded LRU size for analytic O(S) sliding-window ``BlockMask`` entries keyed on ``(seq, window, device)``.
_SLIDING_BLOCK_MASK_CACHE_LIMIT = 64
# Bounded cache size for causal upper-triangle masks used by small-sequence ``_matmul_global_attention``.
_CAUSAL_UPPER_MASK_CACHE_LIMIT = 32
# ``custom_mask_type`` of the mem-efficient kernel: causal from each document's first query and key.
_CAUSAL_FROM_TOP_LEFT = 1

# Every call has one shape family per attention signature (one padded row, a block mask, autocast off, all
# inputs requiring grad or none), so it compiles twice, a training and a forward-only graph, both at warm-up.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Batched sibling for ``B >= 2`` calls sharing one ``B = 1`` ``BlockMask`` (Dynamo specializes ``B == 1`` separately).
_compiled_flex_batched = torch.compile(flex_attention, dynamic=True)

# The deterministic-algorithms mode the warm-up compiled under, ``None`` in a process that ran none.
_warmed_deterministic: bool | None = None
_flex_call_cache: weakref.WeakKeyDictionary[torch.nn.Module, AttentionCall | None] = weakref.WeakKeyDictionary()

_warned_unwarmed_calls: set[tuple] = set()
_sliding_block_mask_cache: dict[tuple[int, int, torch.device], BlockMask] = {}
_causal_upper_mask_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}


def _prefers_tiled_over_matmul(batch: int, seq: int) -> bool:
    if seq >= _TILED_PREFER_OVER_MATMUL_SEQ or (
        seq >= _TILED_PREFER_OVER_MATMUL_BATCHED_SEQ and batch * seq >= _TILED_PREFER_OVER_MATMUL_MIN_TOKENS
    ):
        return True
    if seq >= _TILED_PREFER_OVER_MATMUL_BATCHED_SEQ and uses_direct_flash_replay():
        scope = active_recompute_scope()
        return scope is not None and scope.is_reentrant and scope.grad_enabled
    return False


def _pad_to_tile(length: int) -> int:
    return -length % _TILE


def key_intervals(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per query, the first and last key of a boolean ``[Q, K]`` mask as int32 ``[Q]`` tensors (an empty row gets
    ``first = K``, ``last = -1``), or ``None`` when some query's keys are not one contiguous run."""
    q_len, kv_len = allowed.shape
    first = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    contiguous = torch.ones((), dtype=torch.bool, device=allowed.device)
    for start in range(0, q_len, _INTERVAL_ROWS):
        rows = allowed[start : start + _INTERVAL_ROWS]
        count = rows.sum(dim=-1, dtype=torch.int32)
        lo = rows.view(torch.uint8).argmax(dim=-1)  # the first allowed key (0 for an empty row)
        runs = rows[:, 0].to(torch.int32) + (rows[:, 1:] & ~rows[:, :-1]).sum(dim=-1, dtype=torch.int32)
        contiguous &= (runs <= 1).all()
        empty = count == 0
        first[start : start + rows.shape[0]] = torch.where(empty, kv_len, lo)
        last[start : start + rows.shape[0]] = torch.where(empty, -1, lo + count - 1)
    if not contiguous.item():  # one host sync per mask, which every sliding layer of a forward shares
        return None
    return first, last


def interval_block_mask(first: torch.Tensor, last: torch.Tensor, kv_len: int) -> BlockMask:
    """Both sides padded to whole tiles. The mask function compares against the two ``[Q]`` bounds, as a ``[Q, K]``
    grid's flattened offset outgrows int32 past about 46k tokens."""
    q_len = first.shape[0]
    q_pad, kv_pad = q_len + _pad_to_tile(q_len), kv_len + _pad_to_tile(kv_len)
    first = torch.nn.functional.pad(first, (0, q_pad - q_len), value=kv_pad)
    last = torch.nn.functional.pad(last, (0, q_pad - q_len), value=-1)
    tile_first, tile_last = first.view(-1, _TILE), last.view(-1, _TILE)
    starts = torch.arange(0, kv_pad, _TILE, device=first.device, dtype=torch.int32)
    ends = starts + _TILE - 1
    full = (tile_first.amax(dim=1)[:, None] <= starts) & (tile_last.amin(dim=1)[:, None] >= ends)
    reached = (tile_first.amin(dim=1)[:, None] <= ends) & (tile_last.amax(dim=1)[:, None] >= starts)
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= first[q_idx]) & (kv_idx <= last[q_idx])

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=_TILE, mask_mod=mask_mod, seq_lengths=(q_pad, kv_pad)
    )


def row_block_masks(attention_mask: torch.Tensor) -> list[BlockMask] | None:
    """``None`` when a row allows some query a non-contiguous set of keys, left to SDPA. Built once per mask."""
    masks = getattr(attention_mask, _BLOCK_MASKS_ATTR, None)
    if masks is not None:
        return masks or None
    kv_len = attention_mask.shape[-1]
    masks = []
    for row in attention_mask.to(torch.bool):
        intervals = key_intervals(row[0])
        if intervals is None:
            masks = []
            break
        masks.append(interval_block_mask(*intervals, kv_len))
    setattr(attention_mask, _BLOCK_MASKS_ATTR, masks)
    return masks or None


def causal_documents(attention_mask: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """``(cu_seqlens, max_len)`` when each query attends exactly its own document, from the document's first token up
    to itself; ``None`` for any other mask, which SDPA then serves. Built once per mask tensor."""
    if hasattr(attention_mask, _DOCUMENTS_ATTR):
        return getattr(attention_mask, _DOCUMENTS_ATTR)
    batch, _, seq, _ = attention_mask.shape
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    causal = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    starts, documents = [], None
    for row in attention_mask:
        intervals = key_intervals(row[0])
        if intervals is None:
            break
        first, last = intervals
        begins = first == positions
        document_start = torch.where(begins, positions, 0).cummax(dim=0).values
        causal &= ((last == positions) & (first == document_start)).all()
        starts.append(positions[begins] + len(starts) * seq)
    else:
        if causal.item():
            cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
            documents = cu_seqlens, int(cu_seqlens.diff().max())
    setattr(attention_mask, _DOCUMENTS_ATTR, documents)
    return documents


def _document_ids(attention_mask: torch.Tensor) -> torch.Tensor | None:
    """``[B, S]`` int32 document ids derived from :func:`causal_documents`, cached on ``attention_mask``."""
    if hasattr(attention_mask, _DOC_IDS_ATTR):
        return getattr(attention_mask, _DOC_IDS_ATTR)
    documents = causal_documents(attention_mask)
    if documents is None:
        doc_ids = None
    else:
        cu_seqlens, _ = documents
        lengths = cu_seqlens.diff()
        doc_ids = torch.repeat_interleave(
            torch.arange(lengths.numel(), dtype=torch.int32, device=cu_seqlens.device),
            lengths,
        ).view(attention_mask.shape[0], attention_mask.shape[-2])
    setattr(attention_mask, _DOC_IDS_ATTR, doc_ids)
    return doc_ids


def _padded_rows(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Each batch row of ``[B, H, S, D]`` as a contiguous ``[1, H, S', D]``, ``S'`` padded to whole tiles."""
    padding = _pad_to_tile(tensor.shape[-2])
    return [
        torch.nn.functional.pad(row, (0, 0, 0, padding)) if padding else row.contiguous() for row in tensor.split(1)
    ]


def _pad_batch(tensor: torch.Tensor) -> torch.Tensor:
    """Contiguous ``[B, H, S', D]`` with ``S'`` padded to whole tiles."""
    padding = _pad_to_tile(tensor.shape[-2])
    return torch.nn.functional.pad(tensor, (0, 0, 0, padding)).contiguous() if padding else tensor.contiguous()


def _normalize_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def cached_sliding_block_mask(seq: int, window: int, device: torch.device) -> BlockMask:
    """Return the cached analytic O(S) pure causal sliding-window ``BlockMask`` for ``(seq, window, device)``."""
    return _cached_sliding_block_mask(seq, window, device)


def _cached_sliding_block_mask(seq: int, window: int, device: torch.device) -> BlockMask:
    """Analytic O(S) pure causal sliding-window ``BlockMask`` cached by ``(seq, window, device)``."""
    device = _normalize_device(device)
    key = (seq, window, device)
    cached = _sliding_block_mask_cache.pop(key, None)
    if cached is not None:
        _sliding_block_mask_cache[key] = cached
        return cached
    with torch.inference_mode(False), torch.no_grad():
        positions = torch.arange(seq, dtype=torch.int32, device=device)
        first = (positions - (window - 1)).clamp(min=0)
        block_mask = interval_block_mask(first, positions, seq)
    setattr(block_mask, _PURE_SLIDING_WINDOW_ATTR, (seq, window))
    if len(_sliding_block_mask_cache) >= _SLIDING_BLOCK_MASK_CACHE_LIMIT:
        _sliding_block_mask_cache.pop(next(iter(_sliding_block_mask_cache)))
    _sliding_block_mask_cache[key] = block_mask
    return block_mask


def _cached_causal_upper_mask(q_len: int, kv_len: int, device: torch.device) -> torch.Tensor:
    if torch.compiler.is_compiling() or (device.type == "cuda" and is_cuda_stream_capturing()):
        return torch.ones(q_len, kv_len, dtype=torch.bool, device=device).triu(diagonal=1)
    device = _normalize_device(device)
    key = (q_len, kv_len, device)
    cached = _causal_upper_mask_cache.get(key)
    if cached is None:
        if len(_causal_upper_mask_cache) >= _CAUSAL_UPPER_MASK_CACHE_LIMIT:
            _causal_upper_mask_cache.clear()
        with torch.inference_mode(False), torch.no_grad():
            cached = torch.ones(q_len, kv_len, dtype=torch.bool, device=device).triu(diagonal=1)
        _causal_upper_mask_cache[key] = cached
    return cached


def _materialize_block_mask(
    block_mask: BlockMask, batch: int, q_len: int, kv_len: int, device: torch.device
) -> torch.Tensor:
    """Dense ``[B, 1, Q, K]`` bool mask matching ``block_mask``, only when an ineligible call falls back to SDPA."""
    q_idx = torch.arange(q_len, dtype=torch.int32, device=device)[:, None]
    kv_idx = torch.arange(kv_len, dtype=torch.int32, device=device)[None, :]
    zero = torch.zeros((), dtype=torch.int32, device=device)
    dense = block_mask.mask_mod(zero, zero, q_idx, kv_idx).to(torch.bool)
    return dense[None, None].expand(batch, 1, q_len, kv_len)


def _captured_tensors(fn) -> list[tuple[object, torch.Tensor]]:
    """Every tensor captured in ``fn``'s closures, partials or wrappers, paired with its owning callable."""
    found: list[tuple[object, torch.Tensor]] = []
    seen: set[int] = set()

    def walk(obj, owner) -> None:
        obj_id = id(obj)
        if obj_id in seen:
            return
        seen.add(obj_id)
        if isinstance(obj, torch.Tensor):
            found.append((owner, obj))
            return
        if isinstance(obj, functools.partial):
            walk(obj.func, obj.func)
            for arg in obj.args:
                walk(arg, obj.func)
            if obj.keywords:
                for val in obj.keywords.values():
                    walk(val, obj.func)
            return
        if callable(obj):
            bound_self = getattr(obj, "__self__", None)
            if bound_self is not None:
                walk(bound_self, obj)
            wrapped = getattr(obj, "__wrapped__", None)
            if wrapped is not None:
                walk(wrapped, wrapped)
            closure = getattr(obj, "__closure__", None)
            if closure:
                for cell in closure:
                    try:
                        value = cell.cell_contents
                    except ValueError:
                        continue
                    walk(value, obj)
            if not isinstance(obj, type):
                obj_dict = getattr(obj, "__dict__", None)
                if obj_dict:
                    for val in obj_dict.values():
                        walk(val, obj)
            return
        if isinstance(obj, (tuple, list, set, frozenset)):
            for item in obj:
                walk(item, owner)
        elif isinstance(obj, dict):
            for val in obj.values():
                walk(val, owner)
        else:
            obj_dict = getattr(obj, "__dict__", None)
            if obj_dict:
                for val in obj_dict.values():
                    walk(val, owner)

    walk(fn, fn)
    return found


def _is_pure_or_unpadded_mask_fn(
    mask_function,
    batch_size: int,
    kv_length: int,
    device: torch.device,
    verified_padding_mask: torch.Tensor | None = None,
) -> tuple[bool, bool]:
    """``(eligible, has_tensors)``: eligible when ``mask_function`` captures no tensor, or only an all-True 2D
    padding mask inside transformers' ``padding_mask_function``."""
    captured = _captured_tensors(mask_function)
    if not captured:
        return True, False
    for owner, tensor in captured:
        owner_mod = getattr(owner, "__module__", "")
        owner_qual = getattr(owner, "__qualname__", "")
        if (
            owner_mod != "transformers.masking_utils"
            or not owner_qual.startswith("padding_mask_function.")
            or tensor.ndim != 2
            or tensor.shape != (batch_size, kv_length)
            or tensor.dtype not in (torch.bool, torch.int64, torch.int32, torch.uint8)
            or _normalize_device(tensor.device) != device
        ):
            return False, True
        if tensor is not verified_padding_mask and not bool(tensor.bool().all()):
            return False, True
    return True, True


@functools.lru_cache(maxsize=64)
def _sliding_probe_tensors(
    seq: int, window: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    coords = [
        (0, 0),
        (0, 1),
        (1, 0),
        (seq - 1, seq - 1),
        (seq - 2, seq - 1),
        (seq - 1, 0),
    ]
    if seq > window:
        coords.extend(
            [
                (window - 1, 0),
                (window, 0),
                (window, window - 1),
                (seq - 1, seq - window),
                (seq - 1, seq - window - 1),
            ]
        )
        if window > 1:
            coords.append((window, 1))
    q_idx = torch.tensor([q for q, _ in coords], dtype=torch.int64, device=device)
    kv_idx = torch.tensor([kv for _, kv in coords], dtype=torch.int64, device=device)
    zero = torch.zeros_like(q_idx)
    expected = (kv_idx <= q_idx) & ((q_idx - kv_idx) < window)
    return zero, q_idx, kv_idx, expected


def _strip_verified_padding_submask(mask_function, verified_padding_mask: torch.Tensor | None):
    """When ``mask_function`` is transformers' ``and_masks`` combining pure causal/sliding submasks with a
    ``padding_mask_function`` over ``verified_padding_mask`` (already verified all-True), return a pure CPU-runnable
    composite of the remaining submasks so the boundary probe needs no second GPU->CPU sync."""
    if verified_padding_mask is None or getattr(mask_function, "__module__", "") != "transformers.masking_utils":
        return None
    closure = getattr(mask_function, "__closure__", None)
    if not closure or len(closure) != 1:
        return None
    try:
        submasks = closure[0].cell_contents
    except ValueError:
        return None
    if not isinstance(submasks, tuple) or not submasks or not all(callable(fn) for fn in submasks):
        return None
    pure_subs = []
    removed_pad = False
    for sub in submasks:
        sub_tensors = _captured_tensors(sub)
        if not sub_tensors:
            pure_subs.append(sub)
        elif (
            len(sub_tensors) == 1
            and sub_tensors[0][1] is verified_padding_mask
            and getattr(sub_tensors[0][0], "__module__", "") == "transformers.masking_utils"
            and getattr(sub_tensors[0][0], "__qualname__", "").startswith("padding_mask_function.")
        ):
            removed_pad = True
        else:
            return None
    if not (removed_pad and pure_subs):
        return None
    if len(pure_subs) == 1:
        return pure_subs[0]

    def combined(b, h, q_idx, kv_idx):
        res = pure_subs[0](b, h, q_idx, kv_idx)
        for fn in pure_subs[1:]:
            res = res & fn(b, h, q_idx, kv_idx)
        return res

    return combined


def _is_exact_sliding_causal_fn(mask_function, seq: int, window: int, device: torch.device) -> bool:
    """Verify via cached boundary probes that ``mask_function`` evaluates ``(kv <= q) & (q - kv < window)``."""
    if seq <= 1 or window < 1:
        return False
    zero, q_idx, kv_idx, expected = _sliding_probe_tensors(seq, window, _normalize_device(device))
    try:
        got = mask_function(zero, zero, q_idx, kv_idx)
    except Exception:
        return False
    return isinstance(got, torch.Tensor) and got.shape == expected.shape and bool(torch.equal(got.bool(), expected))


def _is_zero_offset(value) -> bool:
    return value is None or (isinstance(value, int) and value == 0)


def _resolve_mask_device(device, padding_mask: torch.Tensor | None) -> torch.device | None:
    if device is not None:
        resolved = device if isinstance(device, torch.device) else torch.device(device)
        return _normalize_device(resolved)
    return _normalize_device(padding_mask.device) if isinstance(padding_mask, torch.Tensor) else None


def flex_sliding_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | BlockMask | None:
    """Return ``None`` (short causal within window) or a cached O(S) ``BlockMask`` for pure causal sliding-window
    masks on CUDA; delegate every full-attention, packed, padded, vision or KV-cache mask to :func:`sdpa_mask`."""
    padding_mask = kwargs.get("attention_mask")
    mask_device = _resolve_mask_device(kwargs.get("device"), padding_mask)
    config = kwargs.get("config")
    # Only sliding-window calls declare ``local_size``; never fall back to ``config.sliding_window`` on full layers.
    window = kwargs.get("local_size")
    mask_function = kwargs.get("mask_function")
    if (
        mask_device is not None
        and mask_device.type == "cuda"
        and not kwargs.get("allow_is_bidirectional_skip", False)
        and q_length == kv_length > 1
        and isinstance(window, int)
        and window >= 1
        and _is_zero_offset(kwargs.get("q_offset", 0))
        and _is_zero_offset(kwargs.get("kv_offset", 0))
        and kwargs.get("cache_position") is None
        and mask_function is not None
        and not getattr(config, "output_attentions", False)
        and not getattr(config, "attention_dropout", 0.0)
    ):
        verified_pad: torch.Tensor | None = None
        padding_ok = padding_mask is None
        if (
            not padding_ok
            and isinstance(padding_mask, torch.Tensor)
            and padding_mask.ndim == 2
            and padding_mask.shape == (batch_size, kv_length)
        ):
            probed_all_ones = consume_mask_probe(padding_mask)
            if probed_all_ones is True or (probed_all_ones is None and bool(padding_mask.bool().all())):
                padding_ok = True
                verified_pad = padding_mask
        if padding_ok:
            pure_or_unpadded, has_tensors = _is_pure_or_unpadded_mask_fn(
                mask_function, batch_size, kv_length, mask_device, verified_padding_mask=verified_pad
            )
            probe_fn = _strip_verified_padding_submask(mask_function, verified_pad) if has_tensors else None
            if probe_fn is not None:
                probe_device = torch.device("cpu")
            else:
                probe_fn = mask_function
                probe_device = mask_device if has_tensors else torch.device("cpu")
            if pure_or_unpadded and _is_exact_sliding_causal_fn(probe_fn, q_length, window, probe_device):
                if q_length <= window:
                    return None
                if q_length > _TILE:
                    return _cached_sliding_block_mask(q_length, window, mask_device)
    return sdpa_mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def _resolve_sliding_kernel_options(query: torch.Tensor) -> dict | None:
    """The tiles of a 16-bit head_dim-256 call on this process's GPU, ``None`` for FlexAttention's defaults, which fit
    above 99 KiB of shared memory per block (SM80, SM90). Raises ``RuntimeError`` on a GPU with less than 99 KiB."""
    if (
        query.dtype not in (torch.bfloat16, torch.float16)
        or query.shape[-1] != _TUNED_HEAD_DIM
        or not torch.cuda.is_available()
    ):
        return None
    if torch.cuda.get_device_capability()[0] == 10:
        return _SM100_SLIDING_KERNEL_OPTIONS
    shared_memory = torch.cuda.get_device_properties().shared_memory_per_block_optin
    if shared_memory > _COMPACT_SHARED_MEMORY_BYTES:
        return None
    if shared_memory < _COMPACT_SHARED_MEMORY_BYTES:
        raise RuntimeError(
            f"{SDPA_FLEX_SLIDING}: this GPU allows {shared_memory} B of shared memory per block, under the "
            f"{_COMPACT_SHARED_MEMORY_BYTES} B its smallest FlexAttention tiles at head_dim {_TUNED_HEAD_DIM} are "
            "sized for. Set HALO_FLEX_SLIDING=0 to run these layers on plain SDPA."
        )
    return _COMPACT_SLIDING_KERNEL_OPTIONS


def _block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_masks: BlockMask | list[BlockMask],
    scaling: float | None,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]``. A single ``BlockMask`` runs the whole batch in one FlexAttention call."""
    q_len = query.shape[-2]
    # fp32 rotary output beside 16-bit values would otherwise be a graph the warm-up never compiled.
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    kernel_options = _resolve_sliding_kernel_options(query)
    enable_gqa = query.shape[1] != key.shape[1]
    if isinstance(block_masks, BlockMask):
        kernel = _compiled_flex if query.shape[0] == 1 else _compiled_flex_batched
        with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
            out = kernel(
                _pad_batch(query),
                _pad_batch(key),
                _pad_batch(value),
                block_mask=block_masks,
                scale=scaling,
                enable_gqa=enable_gqa,
                kernel_options=kernel_options,
            )
        if out.shape[-2] != q_len:
            out = out[:, :, :q_len]
        return out.transpose(1, 2).contiguous()
    rows = zip(_padded_rows(query), _padded_rows(key), _padded_rows(value), block_masks, strict=True)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out = torch.cat(
            [
                _compiled_flex(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    scale=scaling,
                    enable_gqa=enable_gqa,
                    kernel_options=kernel_options,
                )
                for q, k, v, block_mask in rows
            ]
        )
    if out.shape[-2] != q_len:
        out = out[:, :, :q_len]
    return out.transpose(1, 2).contiguous()


class _Fp32ScoreMatmul(torch.autograd.Function):
    """In at least fp32 at 16-bit GEMM speed (upcast inputs would run an fp32 GEMM, ~18x slower at Gemma 4's shapes).
    :func:`bmm_fp32` has no derivative on that path, hence the explicit backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(query, key_t)
        return bmm_fp32(query, key_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query, key_t = ctx.saved_tensors
        grad = grad.to(query.dtype)
        grad_query = torch.bmm(grad, key_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_key_t = torch.bmm(query.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
        return grad_query, grad_key_t


def _matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    is_causal: bool,
) -> torch.Tensor:
    """Two matmuls and a softmax over fp32 logits, as mem-efficient SDPA keeps them. Each KV group's query heads stack
    on the sequence axis, so no KV copy is made; masked scores take the dtype minimum, so no row softmaxes to NaN."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    causal = attention_mask is None and is_causal and q_len > 1
    if causal:
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    kv_len = key.shape[-2]
    q = query.reshape(batch * kv_heads, group * q_len, dim)
    k = key.reshape(batch * kv_heads, kv_len, dim)
    q, k = to_autocast_dtype(q, k)  # bmm's out_dtype form falls through autocast
    scores = _Fp32ScoreMatmul.apply(q, k.transpose(1, 2))
    if scaling != 1.0:
        scores.mul_(scaling)
    scores = scores.view(batch, kv_heads, group, q_len, kv_len)
    if causal:
        scores = scores.masked_fill(
            _cached_causal_upper_mask(q_len, kv_len, query.device), torch.finfo(scores.dtype).min
        )
    elif attention_mask is not None:
        allowed = (
            attention_mask[:, :, None]
            if attention_mask.shape[1] == 1
            else attention_mask.view(batch, kv_heads, group, q_len, kv_len)
        )
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
    scores = torch.softmax(scores, dim=-1)
    out = torch.matmul(scores.to(query.dtype).view(batch, kv_heads, group * q_len, kv_len), value)
    return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()


class _VarlenCausalAttention(torch.autograd.Function):
    """The kernel SDPA runs these heads on, causal within each ``cu_seqlens`` document, over their own tiles."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens: torch.Tensor, max_len: int, scale: float) -> torch.Tensor:
        records_grad = any(ctx.needs_input_grad[:3])
        out, logsumexp, seed, offset, *_ = torch.ops.aten._efficient_attention_forward(
            query,
            key,
            value,
            None,
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            0.0,
            _CAUSAL_FROM_TOP_LEFT,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        if records_grad:
            ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens, seed, offset)
            ctx.max_len, ctx.scale = max_len, scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, out, logsumexp, cu_seqlens, seed, offset = ctx.saved_tensors
        grad_query, grad_key, grad_value, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(),
            query,
            key,
            value,
            None,
            out,
            cu_seqlens,
            cu_seqlens,
            ctx.max_len,
            ctx.max_len,
            logsumexp,
            0.0,
            seed,
            offset,
            _CAUSAL_FROM_TOP_LEFT,
            False,
            scale=ctx.scale,
        )
        return grad_query, grad_key, grad_value, None, None, None


def _varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float,
) -> torch.Tensor:
    """The KV heads repeat per query group as SDPA repeats them. Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)

    def tokens(tensor: torch.Tensor) -> torch.Tensor:
        tokens_first, group = tensor.transpose(1, 2), heads // tensor.shape[1]
        if group > 1:
            tokens_first = tokens_first.repeat_interleave(group, dim=2)
        return tokens_first.reshape(1, batch * seq, heads, dim)

    with torch.autocast(query.device.type, enabled=False):
        out = _VarlenCausalAttention.apply(tokens(query), tokens(key), tokens(value), *documents, scaling)
    return out.view(batch, seq, heads, dim)


def _flex_widths(head_dim: int, v_head_dim: int) -> bool:
    return min(head_dim, v_head_dim) >= FLEX_MIN_HEAD_DIM and head_dim <= FLASH_MAX_HEAD_DIM


def _flex_runs(call: AttentionCall) -> bool:
    return _flex_widths(call.head_dim, call.v_head_dim) and call.softcap is None


def _flex_call(module: torch.nn.Module) -> AttentionCall | None:
    try:
        if module in _flex_call_cache:
            return _flex_call_cache[module]
    except TypeError:
        call = attention_call(module)
        return call if call is not None and _flex_runs(call) else None
    call = attention_call(module)
    resolved = call if call is not None and _flex_runs(call) else None
    _flex_call_cache[module] = resolved
    return resolved


def _flex_serves(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | BlockMask | None,
    window: int | None,
    scaling: float | None,
) -> bool:
    """Whether FlexAttention takes a masked call: more queries than the window and one tile (a single-tile row gives
    the block mask size-1 dims, which Dynamo specializes on), and the heads, widths and scaling of the call the warm-up
    compiles for the module, so no call compiles mid-run."""
    if isinstance(attention_mask, BlockMask):
        q_len, kv_len = query.shape[-2], key.shape[-2]
        shape_ok = q_len == kv_len and attention_mask.seq_lengths == (
            q_len + _pad_to_tile(q_len),
            kv_len + _pad_to_tile(kv_len),
        )
    else:
        shape_ok = attention_mask is not None and attention_mask.shape == (
            query.shape[0],
            1,
            query.shape[-2],
            key.shape[-2],
        )
    if not (shape_ok and _flex_widths(query.shape[-1], value.shape[-1]) and query.shape[-2] > max(window or 0, _TILE)):
        return False
    call = _flex_call(module)
    expected = None if call is None else (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    if made == expected:
        return True
    warn_once(
        logger,
        _warned_unwarmed_calls,
        (type(module).__name__, made),
        "%s: a %s call (query / KV heads, query / value widths, scaling) %s is not the call the FlexAttention "
        "warm-up compiles for its module, %s, so it runs SDPA",
        SDPA_FLEX_SLIDING,
        type(module).__name__,
        made,
        expected,
    )
    return False


def _varlen_serves(query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    return (
        attention_mask is not None
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
    )


def tiled_wide_attn_enabled() -> bool:
    return env_flag("HALO_TILED_WIDE_ATTN", True)


def sliding_flash_attn_enabled() -> bool:
    return env_flag("HALO_SLIDING_FLASH_ATTN", True)


@functools.cache
def _hopper_fa3_func():
    if not is_hopper_gpu():
        return None
    try:
        return flash_kernel("flash_attention_3", varlen=False)
    except ImportError:
        return None


@functools.cache
def _blackwell_fa4_func():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        return None
    try:
        return flash_kernel("flash_attention_4", varlen=False)
    except ImportError:
        return None


@functools.cache
def _supports_wide_flash_sdpa() -> bool:
    """Whether PyTorch's flash SDPA supports ``head_dim > 192`` backward (>99 KiB shared memory per block)."""
    if not torch.cuda.is_available():
        return True
    return torch.cuda.get_device_properties().shared_memory_per_block_optin > _COMPACT_SHARED_MEMORY_BYTES


def _run_tiled_gqa_causal(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    *,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run ``tiled_gqa_causal_attention`` with Pass-2 ``(out, lse)`` replay under reentrant gradient checkpointing."""
    batch = query.shape[0]
    seq = query.shape[2] if query.ndim == 5 else query.shape[-2]
    scope = active_recompute_scope()
    if (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and query.is_cuda
        and _prefers_tiled_over_matmul(batch, seq)
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
    ):
        slot = scope.slot(module, "tiled_gqa_replay")
        headroom = False
        if not scope.is_recompute:
            heads = query.shape[1] * query.shape[3] if query.ndim == 5 else query.shape[1]
            out_bytes = query.numel() * query.element_size()
            lse_bytes = batch * heads * seq * 4
            headroom = has_attention_replay_headroom(query.device, out_bytes + lse_bytes)
        return tiled_gqa_causal_attention(
            query,
            key,
            value,
            scale,
            doc_ids=doc_ids,
            replay_slot=slot,
            is_recompute=scope.is_recompute,
            replay_headroom=headroom,
        )
    return tiled_gqa_causal_attention(query, key, value, scale, doc_ids=doc_ids)


def _flash_sliding_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    window: int | None,
    *,
    module: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Native FlashAttention for pure-causal sliding-window layers (``D <= 256``): Hopper FA3 (with ``window_size``
    when ``seq > window`` or large unwindowed batches), Blackwell FA4 for large unwindowed ``seq <= window`` batches
    (FA4's SM100 D=256 kernel supports windowless causal attention), and PyTorch flash SDPA with ``enable_gqa`` for
    short single-row calls across Hopper and Blackwell."""
    query, key, value = to_autocast_dtype(query, key, value)
    n_tokens = query.shape[0] * query.shape[-2]
    fa3_func = _hopper_fa3_func()
    fa4_func = _blackwell_fa4_func() if window is None and n_tokens >= _FA4_UNWINDOWED_MIN_TOKENS else None
    use_fa3 = fa3_func is not None and (window is not None or n_tokens >= _FA3_UNWINDOWED_MIN_TOKENS)
    if use_fa3 or fa4_func is not None:
        q = query.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        if v.stride(-1) != 1:
            v = v.contiguous()
        with torch.autocast(query.device.type, enabled=False):
            has_replay_scope = module is not None and active_recompute_scope() is not None
            if use_fa3:
                window_size = (window - 1, 0) if window is not None else (-1, -1)
                if has_replay_scope:
                    return run_replayed_direct_flash(
                        module,
                        "flash_attention_3",
                        fa3_func,
                        q,
                        k,
                        v,
                        {"softmax_scale": scale, "causal": True, "window_size": window_size},
                    )
                out = fa3_func(q, k, v, softmax_scale=scale, causal=True, window_size=window_size)
                return out[0] if isinstance(out, tuple) else out
            if has_replay_scope:
                return run_replayed_direct_flash(
                    module,
                    "flash_attention_4",
                    fa4_func,
                    q,
                    k,
                    v,
                    {"softmax_scale": scale, "causal": True, "window_size": (None, None)},
                )
            out = fa4_func(q, k, v, softmax_scale=scale, causal=True, window_size=(None, None))
            return out[0] if isinstance(out, tuple) else out

    enable_gqa = query.shape[1] != key.shape[1]
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]), torch.autocast(query.device.type, enabled=False):
        out = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scale, enable_gqa=enable_gqa)
    return out.transpose(1, 2).contiguous()


def _flash_sliding_window(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | BlockMask | None,
    sliding_window: int | None,
    causal: bool,
) -> tuple[bool, int | None]:
    """``(use_flash, active_window)`` for pure-causal ``D <= 256`` sliding layers. ``active_window`` is ``None``
    when ``seq <= sliding_window`` (no window mask needed) and ``sliding_window`` on Hopper FA3 past the window."""
    if (
        sliding_window is None
        or not causal
        or query.shape[-1] != value.shape[-1]
        or not _flex_widths(query.shape[-1], value.shape[-1])
        or query.shape[-2] != key.shape[-2]
        or query.shape[-2] != value.shape[-2]
        or query.shape[1] % key.shape[1] != 0
        or not (query.dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled(query.device.type))
        or not sliding_flash_attn_enabled()
        or torch.are_deterministic_algorithms_enabled()
    ):
        return False, None
    seq = query.shape[-2]
    if attention_mask is None and seq <= sliding_window:
        if query.shape[-1] <= 192 or _supports_wide_flash_sdpa():
            return True, None
        n_tokens = query.shape[0] * seq
        if _hopper_fa3_func() is not None and n_tokens >= _FA3_UNWINDOWED_MIN_TOKENS:
            return True, None
        if _blackwell_fa4_func() is not None and n_tokens >= _FA4_UNWINDOWED_MIN_TOKENS:
            return True, None
        return False, None
    if (
        isinstance(attention_mask, BlockMask)
        and getattr(attention_mask, _PURE_SLIDING_WINDOW_ATTR, None) == (seq, sliding_window)
        and seq > sliding_window
        and _hopper_fa3_func() is not None
    ):
        return True, sliding_window
    return False, None


def _tiled_wide_serves(query: torch.Tensor, key: torch.Tensor) -> bool:
    return (
        query.shape[-1] > FLASH_MAX_HEAD_DIM
        and query.shape[-2] == key.shape[-2]
        and query.shape[-2] >= _TILED_WIDE_MIN_SEQ
        and query.shape[1] % key.shape[1] == 0
        and (query.dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled(query.device.type))
        and tiled_wide_attn_enabled()
    )


def uses_bshd_sliding_flash(
    module: torch.nn.Module,
    batch: int,
    seq: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    attention_mask: torch.Tensor | BlockMask | None,
    sliding_window: int | None,
    dropout: float,
    kwargs: dict,
) -> bool:
    """Whether ``flex_sliding_attention`` will dispatch to BSHD-native FlashAttention (Hopper FA3, Blackwell FA4, or
    short-sequence PyTorch ``SDPBackend.FLASH_ATTENTION``)."""
    is_causal_kw = kwargs.get("is_causal")
    causal = getattr(module, "is_causal", False) if is_causal_kw is None else is_causal_kw
    if (
        device.type != "cuda"
        or sliding_window is None
        or dropout
        or not causal
        or kwargs.get("output_attentions", False)
        or (
            kwargs
            and (
                kwargs.get("s_aux") is not None
                or kwargs.get("softcap") is not None
                or kwargs.get("position_bias") is not None
            )
        )
        or not _flex_widths(head_dim, head_dim)
        or q_heads % kv_heads != 0
        or not (dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled(device.type))
        or not sliding_flash_attn_enabled()
        or torch.are_deterministic_algorithms_enabled()
    ):
        return False
    if attention_mask is None and seq <= sliding_window:
        if head_dim <= 192 or _supports_wide_flash_sdpa():
            return True
        n_tokens = batch * seq
        return (_hopper_fa3_func() is not None and n_tokens >= _FA3_UNWINDOWED_MIN_TOKENS) or (
            _blackwell_fa4_func() is not None and n_tokens >= _FA4_UNWINDOWED_MIN_TOKENS
        )
    return (
        isinstance(attention_mask, BlockMask)
        and getattr(attention_mask, _PURE_SLIDING_WINDOW_ATTR, None) == (seq, sliding_window)
        and seq > sliding_window
        and _hopper_fa3_func() is not None
    )


def uses_gh_tiled_wide(
    module: torch.nn.Module,
    batch: int,
    seq: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    attention_mask: torch.Tensor | BlockMask | None,
    sliding_window: int | None,
    dropout: float,
    kwargs: dict,
) -> bool:
    """Whether ``flex_sliding_attention`` will dispatch directly to pure-causal ``tiled_gqa_causal_attention``."""
    is_causal_kw = kwargs.get("is_causal")
    causal = getattr(module, "is_causal", False) if is_causal_kw is None else is_causal_kw
    return (
        device.type == "cuda"
        and sliding_window is None
        and attention_mask is None
        and not dropout
        and causal
        and not kwargs.get("output_attentions", False)
        and (
            not kwargs
            or (kwargs.get("s_aux") is None and kwargs.get("softcap") is None and kwargs.get("position_bias") is None)
        )
        and head_dim > FLASH_MAX_HEAD_DIM
        and q_heads % kv_heads == 0
        and (dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled(device.type))
        and tiled_wide_attn_enabled()
        and _prefers_tiled_over_matmul(batch, seq)
    )


def flex_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | BlockMask | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Wide-head causal global calls on query-tiled GQA attention (O(B*H*S) memory, zero KV repeat), short or
    non-tiled mem-efficient-only global calls within the budget on matmul attention, unmasked short sliding calls on
    dense FlashAttention, masked causal calls on compiled FlexAttention (batched for shared ``BlockMask``), else
    ``sdpa``."""
    if query.ndim == 5:
        causal = module.is_causal if is_causal is None else is_causal
        if not causal or attention_mask is not None or dropout or kwargs.get("output_attentions", False):
            query = query.transpose(2, 3).reshape(query.shape[0], -1, query.shape[2], query.shape[4]).contiguous()
        else:
            scale = query.shape[-1] ** -0.5 if scaling is None else scaling
            return _run_tiled_gqa_causal(module, query, key, value, scale), None
    is_block_mask = isinstance(attention_mask, BlockMask)
    boolean_mask = attention_mask is None or is_block_mask or attention_mask.dtype == torch.bool
    eligible = (
        query.is_cuda
        and not dropout
        and not kwargs.get("output_attentions", False)
        and boolean_mask
        and getattr(module, "is_causal", False)
        and (
            not kwargs
            or (kwargs.get("s_aux") is None and kwargs.get("softcap") is None and kwargs.get("position_bias") is None)
        )
    )
    mem_efficient_only = (
        eligible
        and not is_block_mask
        and sliding_window is None
        and query.shape[-1] == value.shape[-1]
        # SDPA would run this head on its mem-efficient kernel alone.
        and (query.shape[-1] > FLASH_MAX_HEAD_DIM or not torch.backends.cuda.flash_sdp_enabled())
    )
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    causal = module.is_causal if is_causal is None else is_causal
    if eligible:
        use_flash_sliding, active_window = _flash_sliding_window(
            query, key, value, attention_mask, sliding_window, causal
        )
        if use_flash_sliding:
            return _flash_sliding_attention(query, key, value, scale, active_window, module=module), None
    if (
        mem_efficient_only
        and attention_mask is None
        and causal
        and _prefers_tiled_over_matmul(query.shape[0], query.shape[-2])
        and _tiled_wide_serves(query, key)
    ):
        return _run_tiled_gqa_causal(module, query, key, value, scale), None
    if (
        mem_efficient_only
        and query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE <= MATMUL_GLOBAL_BUDGET_BYTES
    ):
        return _matmul_global_attention(query, key, value, attention_mask, scale, causal), None
    if mem_efficient_only and _tiled_wide_serves(query, key):
        if attention_mask is None and causal:
            return _run_tiled_gqa_causal(module, query, key, value, scale), None
        if _varlen_serves(query, key, attention_mask):
            doc_ids = _document_ids(attention_mask)
            if doc_ids is not None:
                return _run_tiled_gqa_causal(module, query, key, value, scale, doc_ids=doc_ids), None
    if eligible and _flex_serves(module, query, key, value, attention_mask, sliding_window, scaling):
        if is_block_mask:
            return _block_sparse_attention(query, key, value, attention_mask, scaling), None
        block_masks = row_block_masks(attention_mask)
        if block_masks is not None:
            return _block_sparse_attention(query, key, value, block_masks, scaling), None
    if mem_efficient_only and _varlen_serves(query, key, attention_mask):
        documents = causal_documents(attention_mask)
        if documents is not None:
            return _varlen_causal_attention(query, key, value, documents, scale), None
    if is_block_mask:
        attention_mask = _materialize_block_mask(
            attention_mask, query.shape[0], query.shape[-2], key.shape[-2], query.device
        )
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


def register_flex_sliding_attention() -> str:
    if SDPA_FLEX_SLIDING not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_mask)
        logger.info(
            f"Registered attention '{SDPA_FLEX_SLIDING}': masked causal layers (sliding windows, packed documents) on "
            "compiled block-sparse FlexAttention, wide-head global layers on matmul attention within budget or "
            "query-tiled GQA causal attention past it, else SDPA."
        )
    return SDPA_FLEX_SLIDING


def flex_sliding_enabled() -> bool:
    return env_flag("HALO_FLEX_SLIDING", True)


def resolve_flex_sliding_attn_implementation(model_config, attn_implementation: str) -> str:
    """Taken where the run resolved to ``sdpa`` on CUDA for a model with sliding-window layers or a head wider than
    flash runs. Plain SDPA stays for a model whose every call carries what these kernels are not given (GptOss's sinks,
    Gemma 2's softcap), a class transformers does not declare backend-compatible (Inkling, whose calls carry a dense
    relative bias) and remote code, whose attention need not dispatch through the registry."""
    if (
        attn_implementation != "sdpa"
        or not torch.cuda.is_available()
        or not flex_sliding_enabled()
        or uses_gpt_oss_sinks(model_config)
        or has_attention_logit_softcap(model_config)
    ):
        return attn_implementation
    model_class = declared_model_class(model_config)
    if (
        model_class is None
        or not model_class.is_backend_compatible()
        or not (has_sliding_window_layers(model_config) or has_head_dim_beyond_flash(model_config))
    ):
        return attn_implementation
    return register_flex_sliding_attention()


def flex_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The call arguments the compiled kernel's guards key on."""
    return {call for call in attention_calls(model) if _flex_runs(call)}


def warm_flex_sliding_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs of each masked call (plus batched ``B >= 2`` on CUDA), so no rank
    compiles one mid-run, and record the deterministic mode they compiled under. Rank-local; the caller fences it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    calls = flex_attention_calls(model)
    warm_wide = tiled_wide_attn_enabled() and has_head_dim_beyond_flash(model.config)
    if not calls and not warm_wide:  # no graph for a later mode to miss
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if warm_wide:
        warm_tiled_gqa_causal_kernels(dtype=dtype, device=device)
    if not calls:
        return
    for call in sorted(calls, key=str):
        span = max(call.window or 0, _TILE)
        seq = 2 * span + 3  # past the window and a tile, off the tile edge (the padded path)
        positions = torch.arange(seq, device=device)
        document = positions >= span  # two documents
        mask = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
        if call.window:
            mask &= positions[:, None] - positions[None] < call.window
        block_masks = row_block_masks(mask[None, None])
        q_shape, k_shape = (1, call.heads, seq, call.head_dim), (1, call.kv_heads, seq, call.head_dim)
        v_shape = (1, call.kv_heads, seq, call.v_head_dim)
        for records_grad in (True, False):
            q = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=records_grad)
            k = torch.zeros(k_shape, device=device, dtype=dtype, requires_grad=records_grad)
            v = torch.zeros(v_shape, device=device, dtype=dtype, requires_grad=records_grad)
            out = _block_sparse_attention(q, k, v, block_masks, call.scaling)
            if records_grad:
                out.sum().backward()
        if device.type == "cuda" and call.window is not None:
            shared_mask = _cached_sliding_block_mask(seq, call.window, device)
            for records_grad in (True, False):
                q = torch.zeros((2, *q_shape[1:]), device=device, dtype=dtype, requires_grad=records_grad)
                k = torch.zeros((2, *k_shape[1:]), device=device, dtype=dtype, requires_grad=records_grad)
                v = torch.zeros((2, *v_shape[1:]), device=device, dtype=dtype, requires_grad=records_grad)
                out = _block_sparse_attention(q, k, v, shared_mask, call.scaling)
                if records_grad:
                    out.sum().backward()
            if (
                sliding_flash_attn_enabled()
                and _blackwell_fa4_func() is not None
                and call.head_dim == call.v_head_dim
                and dtype in (torch.bfloat16, torch.float16)
            ):
                fa4_seq = min(call.window, _FA4_UNWINDOWED_MIN_TOKENS)
                fa4_batch = max(1, (_FA4_UNWINDOWED_MIN_TOKENS + fa4_seq - 1) // fa4_seq)
                q = torch.zeros(
                    (fa4_batch, call.heads, fa4_seq, call.head_dim), device=device, dtype=dtype, requires_grad=True
                )
                k = torch.zeros(
                    (fa4_batch, call.kv_heads, fa4_seq, call.head_dim), device=device, dtype=dtype, requires_grad=True
                )
                v = torch.zeros(
                    (fa4_batch, call.kv_heads, fa4_seq, call.v_head_dim),
                    device=device,
                    dtype=dtype,
                    requires_grad=True,
                )
                scale = call.head_dim**-0.5 if call.scaling is None else call.scaling
                _flash_sliding_attention(q, k, v, scale, None).sum().backward()
    _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
    logger.info(
        f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) (training and forward-only)"
    )


def reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    """Call before ``Trainer.__init__`` turns it on. Dynamo guards on the mode, so each rank would recompile at its own
    first long masked call while its peers wait in the next collective."""
    if full_determinism and _warmed_deterministic is False:
        raise ValueError(
            f"full_determinism: true cannot run with the {SDPA_FLEX_SLIDING} attention this model was built with: "
            "its FlexAttention graphs were compiled at load without deterministic mode, which full_determinism "
            "turns on afterwards, so each rank would recompile them at its own first long masked call while its "
            "peers wait in the next collective (a DeepEP dispatch times out). Set HALO_FLEX_SLIDING=0 to build "
            "the model on plain SDPA, or drop full_determinism."
        )
