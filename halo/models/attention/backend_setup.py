"""Process-wide attention backend fixes (flash varlen seqlens and unpad memo, FA4's varlen softcap refusal,
wide-head SDPA, Hopper's cuDNN SDPA backward, flex compile) and the FA4 warm-up."""

from __future__ import annotations

import functools
import inspect
import logging
import os
import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from transformers import PreTrainedModel, masking_utils
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations import sdpa_attention as _sdpa_mod
from transformers.integrations.flex_attention import WrappedFlexAttention, flex_attention

from halo.env import env_pinned, uses_direct_flash_replay
from halo.hardware import (
    is_cuda_memory_stats_monkeypatched,
    is_cuda_stream_capturing,
    is_hopper_gpu,
    is_recompute_replay_paused,
    read_cuda_memory_watermarks,
)
from halo.models.attention.fa4_entry_points import install_fa4_entry_point_wrapper
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import attention_calls, non_causal_attention_calls
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    effective_attn_implementation,
    flash_attention_deterministic,
    flash_kernel,
)
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.kernel_warmups import (
    active_kernel_warmup_scope,
    current_warmup_hints,
    run_coordinated_warmup_units,
)
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.family_specs import find_moe_family_spec_for_config
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Warm-up row lengths: the floor keeps a kernel on a realistic tile count, the margin pushes the row past a
# sliding window so the windowed variant is the one that compiles, and a row of one FA4 query tile keys its single-block
# backward, which a batch whose longest row is that short dispatches.
WARMUP_MIN_SEQ_LEN = 512
_WARMUP_WINDOW_MARGIN = 8
_FA4_QUERY_TILE_ROWS = 128

# FA4's switch for its SM100 backward's query-head packing, read at each backward: "0" or "1" pins it, unset or "auto"
# leaves it to a heuristic over the call's batch, heads, lengths and SM count.
FA4_BWD_PACK_GQA_ENV = "FLASH_ATTENTION_BWD_PACK_GQA"

_FA4_VARLEN_SOFTCAP_ATTR = "_halo_fa4_varlen_softcap_refusal"
# On the padding mask, as ``(version, set)``, ``(version, {kv_length: mask_or_none})``, and ``((version, device), bool_mask)``.
_UNPAD_MEMO_ATTR = "_halo_unpad_data"
_FLASH_MASK_MEMO_ATTR = "_halo_flash_mask"
_BOOL_MASK_MEMO_ATTR = "_halo_bool_mask"
_ALL_ONES_MASK_MEMO_ATTR = "_halo_all_ones_mask"
_RAW_MASK_REF_ATTR = "_halo_raw_mask_ref"
_ASYNC_FLASH_MASK_ATTR = "_halo_async_flash_mask"
_ASYNC_UNPAD_STATS_ATTR = "_halo_async_unpad_stats"
USES_UNPAD_STATS_ATTR = "_halo_uses_unpad_stats"
_ASYNC_MASK_POOL_CAP = 8
# On ``position_ids`` and 0-dim ``max_seqlen`` tensors, keyed on ``_version``.
_PACKED_SEQ_MEMO_ATTR = "_halo_is_packed_sequence"
_POSIDS_VARLEN_MEMO_ATTR = "_halo_posids_varlen"
_INT_SEQLEN_MEMO_ATTR = "_halo_int_seqlen_val"
CUDNN_SDPA_HOPPER_ISSUE = "pytorch/pytorch#196678"
# The cuDNN whose SM90 SDPA backward is fixed, as ``torch.backends.cudnn.version()`` spells 9.26.0.
CUDNN_SDPA_HOPPER_FIXED_VERSION = 92600
WHOLE_BACKBONE_UNPAD_MIN_TOKENS = 256
WHOLE_BACKBONE_UNPAD_MAX_KEEP_RATIO = 0.90

_async_mask_pool_lock = threading.Lock()
_async_mask_pinned_pool: dict[int, list[torch.Tensor]] = {}
_async_unpad_pinned_pool: dict[int, list[torch.Tensor]] = {}
_unpad_logits_to_keep: ContextVar[int] = ContextVar("_halo_unpad_logits_to_keep", default=0)
_unpad_allow_packed_tail: ContextVar[bool] = ContextVar("_halo_unpad_allow_packed_tail", default=False)
_unpad_verified_hooks_root: ContextVar[nn.Module | None] = ContextVar("_halo_unpad_verified_hooks_root", default=None)
_unpad_result_info: ContextVar[dict | None] = ContextVar("_halo_unpad_result_info", default=None)


@contextmanager
def scoped_unpad_logits_to_keep(
    logits_to_keep: int,
    *,
    allow_packed_tail: bool = False,
    verified_hooks_root: nn.Module | None = None,
) -> Iterator[dict]:
    """Scope ``logits_to_keep`` from the causal LM head wrapper so whole-backbone Flash unpadding can verify the first
    kept predicting position is active across every row on left-padded batches (e.g. Offline GRPO) and report the
    zero-padded or packed output metadata back to the head wrapper with zero extra syncs."""
    info: dict = {}
    t_keep = _unpad_logits_to_keep.set(int(logits_to_keep))
    t_packed = _unpad_allow_packed_tail.set(bool(allow_packed_tail))
    t_root = _unpad_verified_hooks_root.set(verified_hooks_root)
    t_info = _unpad_result_info.set(info)
    try:
        yield info
    finally:
        _unpad_result_info.reset(t_info)
        _unpad_verified_hooks_root.reset(t_root)
        _unpad_allow_packed_tail.reset(t_packed)
        _unpad_logits_to_keep.reset(t_keep)


def is_unpad_subtree_hooks_verified(module: nn.Module) -> bool:
    """True when the enclosing head wrapper already verified :func:`has_only_unpad_safe_subtree_hooks` on ``module``
    or its parent VLM wrapper (``root.language_model is module``)."""
    root = _unpad_verified_hooks_root.get()
    return root is not None and (root is module or getattr(root, "language_model", None) is module)


def get_unpad_logits_to_keep() -> int:
    """Active ``logits_to_keep`` scoped by the enclosing head wrapper, or ``0`` outside one."""
    return _unpad_logits_to_keep.get()


def is_packed_unpad_tail_allowed() -> bool:
    """True when the enclosing head wrapper can consume packed ``[1, N_real, H]`` activations directly without a
    round-trip scatter to ``[B, S, H]``."""
    return _unpad_allow_packed_tail.get()


def record_unpad_result(
    hidden: torch.Tensor,
    mask_bool: torch.Tensor,
    keep_tail: int,
    n_kept_active: int,
    *,
    packed_indices: torch.Tensor | None = None,
    orig_shape: tuple[int, int] | None = None,
) -> None:
    """Publish whole-backbone unpad metadata into the active head-wrapper scope (no-op outside one)."""
    info = _unpad_result_info.get()
    if info is not None:
        info["hidden"] = hidden
        info["mask_bool"] = mask_bool
        info["keep_tail"] = keep_tail
        info["n_kept_active"] = n_kept_active
        if packed_indices is not None and orig_shape is not None:
            info["packed_indices"] = packed_indices
            info["orig_shape"] = orig_shape
        else:
            info.pop("packed_indices", None)
            info.pop("orig_shape", None)


class _UnpadScatter(torch.autograd.Function):
    """Scatter ``[1, N_real, H]`` back into ``[B, S, H]`` with zero clone in forward and direct gather in backward."""

    @staticmethod
    def forward(ctx, packed: torch.Tensor, indices: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        ctx.save_for_backward(indices)
        hidden = packed.shape[-1]
        out = packed.new_zeros((batch_size * seq_len, hidden))
        out.index_copy_(0, indices, packed.squeeze(0))
        return out.view(batch_size, seq_len, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        (indices,) = ctx.saved_tensors
        grad_packed = grad_output.reshape(-1, grad_output.shape[-1]).index_select(0, indices).unsqueeze(0)
        return grad_packed, None, None, None


def scatter_unpad_hidden(packed: torch.Tensor, indices: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
    """Scatter unpadded ``[1, N_real, H]`` activations back into zero-padded ``[B, S, H]``."""
    return _UnpadScatter.apply(packed, indices, batch_size, seq_len)


def gather_unpad_rotary(
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    indices: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather ``(cos, sin)`` rotary embeddings onto active ``indices`` as ``[1, N_real, D]`` without materializing an
    expanded ``[B, S, D]`` buffer when ``cos``/``sin`` broadcast along batch."""
    cos, sin = position_embeddings
    col_idx: torch.Tensor | None = None
    gathered = []
    for t in (cos, sin):
        t3 = t.unsqueeze(0) if t.ndim == 2 else t
        if t3.shape[0] == 1:
            if col_idx is None:
                col_idx = indices.remainder(seq_len)
            gathered.append(t3[0].index_select(0, col_idx).unsqueeze(0))
        else:
            gathered.append(t3.reshape(batch_size * seq_len, t3.shape[-1]).index_select(0, indices).unsqueeze(0))
    return gathered[0], gathered[1]


def has_only_unpad_safe_subtree_hooks(module: nn.Module) -> bool:
    """True when ``module`` and all its submodules have no global hooks and only FSDP/distributed hooks (rejecting
    ``transformers.utils.output_capturing`` and user/profiler hooks that expect ``[B, S, H]``)."""
    if (
        nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_backward_pre_hooks
        or nn.modules.module._global_backward_hooks
    ):
        return False
    for sub in module.modules():
        if not (sub._forward_hooks or sub._forward_pre_hooks or sub._backward_hooks or sub._backward_pre_hooks):
            continue
        for table in (
            sub._forward_hooks,
            sub._forward_pre_hooks,
            sub._backward_hooks,
            sub._backward_pre_hooks,
        ):
            if not table:
                continue
            for hook in table.values():
                owner = getattr(hook, "__self__", None)
                mod = (
                    getattr(owner, "__module__", None)
                    or getattr(hook, "__module__", None)
                    or getattr(type(hook), "__module__", "")
                )
                if not (isinstance(mod, str) and mod.startswith(("torch.distributed.", "halo.distributed.fsdp"))):
                    return False
    return True


def _record_flash_mask_memo(attention_mask: torch.Tensor, version: int, seq_len: int, is_all_nonzero: bool) -> None:
    memo = getattr(attention_mask, _FLASH_MASK_MEMO_ATTR, None)
    if memo is None or memo[0] != version:
        memo = (version, {})
        setattr(attention_mask, _FLASH_MASK_MEMO_ATTR, memo)
    memo[1][seq_len] = None if is_all_nonzero else attention_mask


def has_pending_async_unpad_stats(attention_mask: torch.Tensor | None) -> bool:
    """True when ``attention_mask`` carries a version-matched pending :func:`start_async_unpad_stats_check` probe."""
    if not torch.is_tensor(attention_mask) or attention_mask.is_inference():
        return False
    probe = getattr(attention_mask, _ASYNC_UNPAD_STATS_ATTR, None)
    return probe is not None and probe[0] == attention_mask._version


def _consume_async_all_ones(attention_mask: torch.Tensor) -> bool | None:
    """Finish a pending side-stream all-ones probe on ``attention_mask`` without draining the main stream.
    Records both positive and negative flash-mask results (when all-nonzero was proved) and returns whether the mask
    is all-ones, or ``None`` when no matching probe was pending."""
    version = attention_mask._version
    async_probe = getattr(attention_mask, _ASYNC_FLASH_MASK_ATTR, None)
    if async_probe is not None and async_probe[0] == version:
        _, seq_len, dev_idx, host_flag, done_event, _ = async_probe
        setattr(attention_mask, _ASYNC_FLASH_MASK_ATTR, None)
        done_event.synchronize()
        if host_flag.numel() == 2:
            is_all_ones = bool(host_flag[0].item())
            is_all_nonzero: bool | None = bool(host_flag[1].item())
        else:
            is_all_ones = bool(host_flag.item())
            is_all_nonzero = is_all_ones if (attention_mask.dtype == torch.bool or is_all_ones) else None
        with _async_mask_pool_lock:
            pool = _async_mask_pinned_pool.setdefault(dev_idx, [])
            if host_flag.numel() == 2 and host_flag.is_pinned() and len(pool) < _ASYNC_MASK_POOL_CAP:
                pool.append(host_flag)
        if is_all_ones:
            setattr(attention_mask, _ALL_ONES_MASK_MEMO_ATTR, version)
        if is_all_nonzero is not None and attention_mask.ndim == 2 and attention_mask.shape[1] == seq_len:
            _record_flash_mask_memo(attention_mask, version, seq_len, is_all_nonzero)
        return is_all_ones

    unpad_probe = getattr(attention_mask, _ASYNC_UNPAD_STATS_ATTR, None)
    if unpad_probe is None or unpad_probe[0] != version:
        return None
    delattr(attention_mask, _ASYNC_UNPAD_STATS_ATTR)
    _, _probed_tail, dev_idx, _stored_mask_bool, _seqlens, host_stats, done_event, _stats_ref = unpad_probe
    done_event.synchronize()
    values = host_stats.tolist()
    with _async_mask_pool_lock:
        pool = _async_unpad_pinned_pool.setdefault(dev_idx, [])
        if host_stats.numel() == 6 and host_stats.is_pinned() and len(pool) < _ASYNC_MASK_POOL_CAP:
            pool.append(host_stats)
    is_all_ones = bool(values[5] == 1) if len(values) >= 6 else False
    is_all_nonzero = values[0] == attention_mask.numel()
    if is_all_ones:
        setattr(attention_mask, _ALL_ONES_MASK_MEMO_ATTR, version)
    if attention_mask.ndim == 2:
        _record_flash_mask_memo(attention_mask, version, attention_mask.shape[1], is_all_nonzero)
    return is_all_ones


def _cached_int_scalar(tensor: torch.Tensor) -> int:
    if tensor.is_inference():
        return int(tensor)
    memo = getattr(tensor, _INT_SEQLEN_MEMO_ATTR, None)
    if memo is None or memo[0] != tensor._version:
        memo = (tensor._version, int(tensor))
        setattr(tensor, _INT_SEQLEN_MEMO_ATTR, memo)
    return memo[1]


def patch_transformers_flash_varlen_int_seqlen() -> None:
    """Pass varlen ``max_seqlen_{q,k}`` as python ints, caching the host read on each 0-dim tensor's version so repeated
    layers and checkpoint recompute sync at most once per step."""
    fn = flash_utils._process_flash_attention_kwargs
    if getattr(fn, "_halo_int_seqlen", False):
        return

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        flash_kwargs = fn(*args, **kwargs)
        mq = flash_kwargs.get("max_seqlen_q")
        mk = flash_kwargs.get("max_seqlen_k")
        if torch.is_tensor(mq):
            flash_kwargs["max_seqlen_q"] = _cached_int_scalar(mq)
            # transformers aliases max_seqlen_k to the same tensor to save a sync; keep the alias.
            if mk is mq:
                flash_kwargs["max_seqlen_k"] = flash_kwargs["max_seqlen_q"]
                return flash_kwargs
        if torch.is_tensor(mk):
            flash_kwargs["max_seqlen_k"] = _cached_int_scalar(mk)
        return flash_kwargs

    wrapped._halo_int_seqlen = True
    flash_utils._process_flash_attention_kwargs = wrapped


def mark_unpacked_position_ids(position_ids: torch.Tensor) -> None:
    """Record that a freshly synthesized contiguous ``[1, S]`` ``position_ids`` tensor is not a packed sequence so
    layer 0's ``_is_packed_sequence`` check skips its CUDA-to-host sync."""
    if not position_ids.is_inference() and position_ids.ndim == 2 and position_ids.shape[0] == 1:
        setattr(position_ids, _PACKED_SEQ_MEMO_ATTR, ((position_ids._version, 1), False))


def patch_transformers_flash_posids_memo() -> None:
    """Memoize ``_is_packed_sequence`` and ``prepare_fa_kwargs_from_position_ids`` on ``position_ids`` (keyed on
    ``_version``) so every attention layer and checkpoint recompute avoid per-layer device syncs."""
    is_packed_fn = flash_utils._is_packed_sequence
    prepare_fn = flash_utils.prepare_fa_kwargs_from_position_ids
    if getattr(is_packed_fn, "_halo_posids_memo", False) and getattr(prepare_fn, "_halo_posids_memo", False):
        return
    if "_is_packed_sequence" not in flash_utils._flash_attention_forward.__code__.co_names:
        raise RuntimeError(
            "transformers' _flash_attention_forward no longer reads the module-level _is_packed_sequence, "
            "so patch_transformers_flash_posids_memo cannot reach it."
        )
    if "prepare_fa_kwargs_from_position_ids" not in flash_utils._prepare_from_posids.__code__.co_names:
        raise RuntimeError(
            "transformers' _prepare_from_posids no longer calls the module-level prepare_fa_kwargs_from_position_ids, "
            "so patch_transformers_flash_posids_memo cannot reach it."
        )

    if not getattr(is_packed_fn, "_halo_posids_memo", False):

        @torch.compiler.disable
        @functools.wraps(is_packed_fn)
        def memoized_is_packed(position_ids, batch_size):
            if position_ids is None or batch_size != 1 or position_ids.shape[-1] == 1:
                return False
            if position_ids.is_inference():
                return is_packed_fn(position_ids, batch_size)
            key = (position_ids._version, batch_size)
            memo = getattr(position_ids, _PACKED_SEQ_MEMO_ATTR, None)
            if memo is None or memo[0] != key:
                memo = (key, bool(is_packed_fn(position_ids, batch_size)))
                setattr(position_ids, _PACKED_SEQ_MEMO_ATTR, memo)
            return memo[1]

        memoized_is_packed._halo_posids_memo = True
        flash_utils._is_packed_sequence = memoized_is_packed

    if not getattr(prepare_fn, "_halo_posids_memo", False):

        @torch.compiler.disable
        @functools.wraps(prepare_fn)
        def memoized_prepare(position_ids):
            if position_ids.is_inference():
                return prepare_fn(position_ids)
            memo = getattr(position_ids, _POSIDS_VARLEN_MEMO_ATTR, None)
            if memo is None or memo[0] != position_ids._version:
                memo = (position_ids._version, prepare_fn(position_ids))
                setattr(position_ids, _POSIDS_VARLEN_MEMO_ATTR, memo)
            return memo[1]

        memoized_prepare._halo_posids_memo = True
        flash_utils.prepare_fa_kwargs_from_position_ids = memoized_prepare


def patch_transformers_flash_unpad_memo() -> None:
    """Derive a padding mask's unpad set once per mask instead of once per layer, each derivation being a ``nonzero``
    and a host read. Kept on the mask tensor, keyed on its version counter; a single-entry ``TensorMemo`` would derive
    again in every layer of a model that alternates sliding and full layers."""
    fn = flash_utils._get_unpad_data
    if getattr(fn, "_halo_unpad_memo", False):
        return
    if "_get_unpad_data" not in flash_utils._upad_input.__code__.co_names:
        raise RuntimeError(
            "transformers' _upad_input no longer derives its unpad set through the module-level _get_unpad_data, "
            "so patch_transformers_flash_unpad_memo cannot reach it; move the memo to the function _upad_input calls."
        )

    @torch.compiler.disable
    @functools.wraps(fn)
    def memoized(attention_mask):
        if attention_mask.is_inference():
            return fn(attention_mask)
        memo = getattr(attention_mask, _UNPAD_MEMO_ATTR, None)
        if memo is None or memo[0] != attention_mask._version:
            memo = (attention_mask._version, fn(attention_mask))
            setattr(attention_mask, _UNPAD_MEMO_ATTR, memo)
        return memo[1]

    memoized._halo_unpad_memo = True
    flash_utils._get_unpad_data = memoized


def patch_transformers_flash_mask_memo() -> None:
    """Memoize ``masking_utils.flash_attention_mask`` on ``attention_mask`` (keyed on ``(_version, kv_length)``) so a
    hybrid model alternating full and sliding-window layers avoids repeating the all-ones device sync and hands
    :func:`patch_transformers_flash_unpad_memo` one shared mask tensor."""
    fn = masking_utils.flash_attention_mask
    if getattr(fn, "_halo_flash_mask_memo", False):
        return
    expected = ("batch_size", "q_length", "kv_length", "q_offset", "kv_offset", "mask_function", "attention_mask")
    found = tuple(inspect.signature(fn).parameters)
    if found[: len(expected)] != expected:
        raise RuntimeError(
            f"transformers' flash_attention_mask takes ({', '.join(found)}), not the ({', '.join(expected)}, ...) "
            "patch_transformers_flash_mask_memo forwards; update its replacement."
        )

    @torch.compiler.disable
    @functools.wraps(fn)
    def memoized(
        batch_size,
        q_length,
        kv_length,
        q_offset=0,
        kv_offset=0,
        mask_function=masking_utils.causal_mask_function,
        attention_mask=None,
        **kwargs,
    ):
        if attention_mask is None or not torch.is_tensor(attention_mask) or attention_mask.is_inference():
            return fn(
                batch_size,
                q_length,
                kv_length,
                q_offset=q_offset,
                kv_offset=kv_offset,
                mask_function=mask_function,
                attention_mask=attention_mask,
                **kwargs,
            )
        version = attention_mask._version
        memo = getattr(attention_mask, _FLASH_MASK_MEMO_ATTR, None)
        if memo is None or memo[0] != version:
            memo = (version, {})
            setattr(attention_mask, _FLASH_MASK_MEMO_ATTR, memo)
        cache = memo[1]
        if kv_length not in cache:
            _consume_async_all_ones(attention_mask)
            if kv_length in cache:
                return cache[kv_length]
            cache[kv_length] = fn(
                batch_size,
                q_length,
                kv_length,
                q_offset=q_offset,
                kv_offset=kv_offset,
                mask_function=mask_function,
                attention_mask=attention_mask,
                **kwargs,
            )
        return cache[kv_length]

    memoized._halo_flash_mask_memo = True
    masking_utils.flash_attention_mask = memoized
    mapping = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS._global_mapping
    for impl, registered in list(mapping.items()):
        if registered is fn:
            mapping[impl] = memoized


def resolve_flash_mask_check(attention_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Launch an all-ones mask check asynchronously before a pre-model sync so ``ensure_flash_mask_memo`` can populate
    both the flash-mask and recurrent-mask all-ones caches without a mid-forward sync behind ``embed_tokens``."""
    if (
        attention_mask is None
        or not torch.is_tensor(attention_mask)
        or not attention_mask.is_cuda
        or attention_mask.ndim != 2
        or attention_mask.is_floating_point()
        or attention_mask.is_inference()
        or torch.cuda.get_sync_debug_mode() != 0
        or is_cuda_stream_capturing()
        or torch.compiler.is_compiling()
    ):
        return None
    if attention_mask.dtype == torch.bool:
        return attention_mask, attention_mask.all()
    raw_version = attention_mask._version
    key = (raw_version, attention_mask.device)
    memo = getattr(attention_mask, _BOOL_MASK_MEMO_ATTR, None)
    if memo is None or memo[0] != key:
        memo = (key, attention_mask.to(dtype=torch.bool))
        setattr(attention_mask, _BOOL_MASK_MEMO_ATTR, memo)
    bool_mask = memo[1]
    setattr(bool_mask, _RAW_MASK_REF_ATTR, (raw_version, weakref.ref(attention_mask)))
    return bool_mask, (attention_mask == 1).all()


def start_async_flash_mask_check(attention_mask: torch.Tensor | None, side_stream: torch.cuda.Stream) -> None:
    """Launch ``((attention_mask == 1).all(), attention_mask.all())`` + 2-byte pinned D2H on ``side_stream`` so both
    :func:`patch_transformers_flash_mask_memo` and ``create_recurrent_attention_mask`` resolve masks after
    ``embed_tokens`` with zero main-stream drain."""
    if (
        attention_mask is None
        or not torch.is_tensor(attention_mask)
        or attention_mask.device.type != "cuda"
        or attention_mask.ndim != 2
        or attention_mask.is_floating_point()
        or attention_mask.is_inference()
        or torch.cuda.get_sync_debug_mode() != 0
        or is_cuda_stream_capturing()
        or torch.compiler.is_compiling()
    ):
        return
    version = attention_mask._version
    seq_len = attention_mask.shape[1]
    if getattr(attention_mask, _ALL_ONES_MASK_MEMO_ATTR, None) == version:
        return
    memo = getattr(attention_mask, _FLASH_MASK_MEMO_ATTR, None)
    if memo is not None and memo[0] == version and seq_len in memo[1]:
        return
    existing_probe = getattr(attention_mask, _ASYNC_FLASH_MASK_ATTR, None)
    if existing_probe is not None and existing_probe[0] == version:
        return
    dev_idx = attention_mask.device.index or 0
    with _async_mask_pool_lock:
        pool = _async_mask_pinned_pool.setdefault(dev_idx, [])
        host_flags = pool.pop() if pool else torch.empty((2,), dtype=torch.bool, pin_memory=True)
    done_event = torch.cuda.Event()
    side_stream.wait_stream(torch.cuda.current_stream(attention_mask.device))
    with torch.cuda.stream(side_stream):
        attention_mask.record_stream(side_stream)
        if attention_mask.dtype == torch.bool:
            mask_all = attention_mask.all()
            dev_flags = torch.stack((mask_all, mask_all))
        else:
            dev_flags = torch.stack(((attention_mask == 1).all(), attention_mask.all()))
        host_flags.copy_(dev_flags, non_blocking=True)
        done_event.record(side_stream)
    setattr(attention_mask, _ASYNC_FLASH_MASK_ATTR, (version, seq_len, dev_idx, host_flags, done_event, dev_flags))


def _compute_unpad_stats_tensors(
    attention_mask: torch.Tensor, keep_tail: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(mask_bool, seqlens, stats_6_int32)`` for whole-backbone Flash unpadding and all-ones memoization."""
    orig_seq = attention_mask.shape[1]
    mask_bool = attention_mask.bool()
    seqlens = mask_bool.sum(dim=1, dtype=torch.int32)
    n_real_t = seqlens.sum(dtype=torch.int32)
    safe_col = (orig_seq - keep_tail) if (0 < keep_tail <= orig_seq) else 0
    safe_pad_flag = mask_bool[:, safe_col].all().to(torch.int32)
    kept_active_t = mask_bool[:, -keep_tail:].sum(dtype=torch.int32) if (0 < keep_tail <= orig_seq) else n_real_t
    all_ones_flag = (
        (n_real_t == attention_mask.numel()).to(torch.int32)
        if attention_mask.dtype == torch.bool
        else (attention_mask == 1).all().to(torch.int32)
    )
    stats = torch.stack((n_real_t, seqlens.max(), seqlens.min(), safe_pad_flag, kept_active_t, all_ones_flag))
    return mask_bool, seqlens, stats


def start_async_unpad_stats_check(
    attention_mask: torch.Tensor | None, keep_tail: int, side_stream: torch.cuda.Stream
) -> None:
    """Launch the 6-int32 whole-backbone unpad stat reduction + 24-byte pinned D2H copy on ``side_stream`` before
    ``self.model(...)`` so :func:`resolve_unpad_stats` avoids draining the main CUDA stream behind ``embed_tokens``."""
    if (
        attention_mask is None
        or not torch.is_tensor(attention_mask)
        or attention_mask.device.type != "cuda"
        or side_stream.device != attention_mask.device
        or attention_mask.ndim != 2
        or attention_mask.is_floating_point()
        or attention_mask.is_inference()
        or attention_mask.numel() < WHOLE_BACKBONE_UNPAD_MIN_TOKENS
        or torch.cuda.get_sync_debug_mode() != 0
        or is_cuda_stream_capturing()
        or torch.compiler.is_compiling()
    ):
        return
    version = attention_mask._version
    if getattr(attention_mask, _ALL_ONES_MASK_MEMO_ATTR, None) == version:
        return
    existing = getattr(attention_mask, _ASYNC_UNPAD_STATS_ATTR, None)
    if existing is not None and existing[0] == version and existing[1] == keep_tail:
        return
    dev_idx = attention_mask.device.index or 0
    with _async_mask_pool_lock:
        pool = _async_unpad_pinned_pool.setdefault(dev_idx, [])
        host_stats = pool.pop() if pool else torch.empty((6,), dtype=torch.int32, pin_memory=True)
    done_event = torch.cuda.Event()
    side_stream.wait_stream(torch.cuda.current_stream(attention_mask.device))
    with torch.cuda.stream(side_stream):
        attention_mask.record_stream(side_stream)
        mask_bool, seqlens, stats = _compute_unpad_stats_tensors(attention_mask, keep_tail)
        host_stats.copy_(stats, non_blocking=True)
        done_event.record(side_stream)
    # Avoid a self-reference cycle when attention_mask is already torch.bool (mask_bool is attention_mask).
    stored_mask_bool = None if mask_bool is attention_mask else mask_bool
    setattr(
        attention_mask,
        _ASYNC_UNPAD_STATS_ATTR,
        (version, keep_tail, dev_idx, stored_mask_bool, seqlens, host_stats, done_event, stats),
    )


def resolve_unpad_stats(
    attention_mask: torch.Tensor, keep_tail: int
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int, int]:
    """Return ``(mask_bool, seqlens, n_real, max_seqlen, min_seqlen, safe_pad, n_kept_active)``, consuming any
    side-stream probe launched by :func:`start_async_unpad_stats_check` without draining the main CUDA stream."""
    probe = getattr(attention_mask, _ASYNC_UNPAD_STATS_ATTR, None)
    if probe is not None:
        delattr(attention_mask, _ASYNC_UNPAD_STATS_ATTR)
        version, probed_tail, dev_idx, stored_mask_bool, seqlens, host_stats, done_event, _stats_ref = probe
        done_event.synchronize()
        values = host_stats.tolist()
        with _async_mask_pool_lock:
            pool = _async_unpad_pinned_pool.setdefault(dev_idx, [])
            if host_stats.numel() == 6 and host_stats.is_pinned() and len(pool) < _ASYNC_MASK_POOL_CAP:
                pool.append(host_stats)
        if not attention_mask.is_inference() and attention_mask._version == version and probed_tail == keep_tail:
            main_stream = torch.cuda.current_stream(attention_mask.device)
            main_stream.wait_event(done_event)
            mask_bool = attention_mask if stored_mask_bool is None else stored_mask_bool
            if stored_mask_bool is not None:
                mask_bool.record_stream(main_stream)
            seqlens.record_stream(main_stream)
            if len(values) >= 6 and values[5] == 1:
                mark_all_ones_mask(attention_mask)
            if attention_mask.ndim == 2:
                _record_flash_mask_memo(
                    attention_mask, version, attention_mask.shape[1], values[0] == attention_mask.numel()
                )
            return mask_bool, seqlens, values[0], values[1], values[2], values[3], values[4]
    mask_bool, seqlens, stats = _compute_unpad_stats_tensors(attention_mask, keep_tail)
    n_real, max_seqlen, min_seqlen, safe_pad, n_kept_active, all_ones_flag = stats.tolist()
    if not attention_mask.is_inference():
        if all_ones_flag == 1:
            mark_all_ones_mask(attention_mask)
        if attention_mask.ndim == 2:
            _record_flash_mask_memo(
                attention_mask, attention_mask._version, attention_mask.shape[1], n_real == attention_mask.numel()
            )
    return mask_bool, seqlens, n_real, max_seqlen, min_seqlen, safe_pad, n_kept_active


def ensure_flash_mask_memo(bool_mask: torch.Tensor, mask_all: torch.Tensor) -> None:
    """Record an all-ones 2-D mask in both flash and recurrent mask caches after ``mask_all`` has synced."""
    if bool(mask_all):
        version = bool_mask._version
        memo = getattr(bool_mask, _FLASH_MASK_MEMO_ATTR, None)
        if memo is None or memo[0] != version:
            memo = (version, {})
            setattr(bool_mask, _FLASH_MASK_MEMO_ATTR, memo)
        memo[1][bool_mask.shape[1]] = None
        setattr(bool_mask, _ALL_ONES_MASK_MEMO_ATTR, version)
        raw_entry = getattr(bool_mask, _RAW_MASK_REF_ATTR, None)
        if raw_entry is not None:
            raw_version, raw_ref = raw_entry
            raw_mask = raw_ref()
            if raw_mask is not None and not raw_mask.is_inference() and raw_mask._version == raw_version:
                setattr(raw_mask, _ALL_ONES_MASK_MEMO_ATTR, raw_version)


def is_memoized_all_ones_mask(attention_mask: torch.Tensor | None) -> bool:
    """True when a non-floating 2-D ``attention_mask`` was already proved all-ones (synchronously or via
    :func:`start_async_flash_mask_check`)."""
    if (
        attention_mask is None
        or not torch.is_tensor(attention_mask)
        or attention_mask.ndim != 2
        or attention_mask.is_floating_point()
        or attention_mask.is_inference()
    ):
        return False
    version = attention_mask._version
    if getattr(attention_mask, _ALL_ONES_MASK_MEMO_ATTR, None) == version:
        return True
    if attention_mask.dtype == torch.bool:
        seq_len = attention_mask.shape[1]
        memo = getattr(attention_mask, _FLASH_MASK_MEMO_ATTR, None)
        if memo is not None and memo[0] == version and seq_len in memo[1] and memo[1][seq_len] is None:
            return True
    return _consume_async_all_ones(attention_mask) is True


def mark_all_ones_mask(attention_mask: torch.Tensor) -> None:
    """Record that ``attention_mask`` is all-ones at its current tensor version."""
    if torch.is_tensor(attention_mask) and not attention_mask.is_inference():
        setattr(attention_mask, _ALL_ONES_MASK_MEMO_ATTR, attention_mask._version)


def _with_varlen_softcap_refusal(fn, varlen: bool):
    """The dense entry point, which trains a softcap, is returned as is."""
    if not varlen:
        return fn

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if kwargs.get("softcap"):
            raise RuntimeError(
                "A softcapped attention call reached FlashAttention-4's varlen kernels, which are not validated with "
                "attention logit softcapping. A packed, padding-free or padded batch, training or evaluation, reaches "
                "them. Leave attn_implementation unset or set flash_attention_2; FA4 trains a softcapped model only "
                "on one unpadded row per batch."
            )
        return fn(*args, **kwargs)

    return wrapped


def install_fa4_varlen_softcap_refusal() -> bool:
    return install_fa4_entry_point_wrapper(
        _FA4_VARLEN_SOFTCAP_ATTR, _with_varlen_softcap_refusal, "the softcap refusal on the varlen kernel"
    )


def patch_sdpa_for_wide_heads() -> None:
    """FA2 and cuDNN SDPA reject a head past :data:`FLASH_MAX_HEAD_DIM` and the math kernel OOMs on the full score
    matrix. GQA takes the manual KV repeat, the measured path, as native ``enable_gqa`` under mem-efficient-only is
    unverified on the narrower sliding heads. Process-wide and idempotent."""
    if is_global_main_process():
        logger.warning(
            "Wide-head SDPA patch: forcing mem-efficient SDPA and use_gqa_in_sdpa=False PROCESS-GLOBALLY — "
            "every other sdpa model in this process (e.g. a frozen teacher beside a narrower-headed policy) "
            "takes the manual-KV-repeat path too (numerics identical; perf/memory only)."
        )
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)

    if not getattr(_sdpa_mod.use_gqa_in_sdpa, "_wide_head_patched", False):

        def _no_gqa_in_sdpa(attention_mask, key, value):
            return False

        _no_gqa_in_sdpa._wide_head_patched = True
        _sdpa_mod.use_gqa_in_sdpa = _no_gqa_in_sdpa
    if is_global_main_process():
        logger.info(
            f"Forced mem-efficient SDPA + manual KV repeat for heads wider than {FLASH_MAX_HEAD_DIM} "
            "(unlocks seq>20k by avoiding the math kernel's score matrix)"
        )


def _cudnn_version_label(version: int) -> str:
    return f"{version // 10000}.{version % 10000 // 100}.{version % 100}"


def ensure_cudnn_sdpa_off_on_affected_hopper() -> bool:
    """Turn off cuDNN SDPA alone (flash and mem-efficient stay on) on Hopper under a cuDNN before 9.26, whose SM90
    backward returns NaN in dQ for a call with an explicit mask at a key length 64 mod 128 once a query row's logsumexp
    is below -ln(FLT_MAX) (:data:`CUDNN_SDPA_HOPPER_ISSUE`). PyTorch's guard (pytorch/pytorch#196861) refuses cuDNN per
    such call; this one flag takes it off every SDPA call, under any attention label, on the same device and cuDNN
    bound. Blackwell keeps cuDNN. Idempotent; returns whether this call turned it off, which global rank 0 logs."""
    if not is_hopper_gpu():
        return False
    version = torch.backends.cudnn.version()
    if version is None or version >= CUDNN_SDPA_HOPPER_FIXED_VERSION or not torch.backends.cuda.cudnn_sdp_enabled():
        return False
    torch.backends.cuda.enable_cudnn_sdp(False)
    if is_global_main_process():
        logger.warning(
            f"cuDNN SDPA is off on this SM 9.0 GPU: cuDNN {_cudnn_version_label(version)} returns NaN in the query "
            f"gradient of a masked call at a key length 64 mod 128 ({CUDNN_SDPA_HOPPER_ISSUE}), which a padded batch "
            f"hits as a skipped optimizer step. Masked SDPA calls run the mem-efficient kernel instead. cuDNN "
            f"{_cudnn_version_label(CUDNN_SDPA_HOPPER_FIXED_VERSION)} lifts this."
        )
    return True


def patch_transformers_packed_sequence_probe() -> None:
    """Skip the packed-sequence probe for a ``flash_attention_mask`` model, as it reads a device flag back at the start
    of each forward and the flash path finds the documents in ``position_ids`` itself. Other backends keep it."""
    fn = masking_utils._preprocess_mask_arguments
    if getattr(fn, "_halo_packed_probe_skip", False):
        return

    @functools.wraps(fn)
    def preprocess(config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states=None):
        interfaces = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS
        impl = config._attn_implementation
        # An implementation outside the global table exits before the probe, and indexing it would raise.
        if impl in interfaces._global_mapping and interfaces[impl] is masking_utils.flash_attention_mask:
            position_ids = None
            if (
                torch.is_tensor(attention_mask)
                and attention_mask.ndim == 2
                and not attention_mask.is_inference()
                and (attention_mask.dtype != torch.bool or attention_mask.device != inputs_embeds.device)
            ):
                all_ones = is_memoized_all_ones_mask(attention_mask)
                raw_version = attention_mask._version
                seq_len = attention_mask.shape[1]
                raw_flash_memo = getattr(attention_mask, _FLASH_MASK_MEMO_ATTR, None)
                raw_has_flash_entry = (
                    raw_flash_memo is not None and raw_flash_memo[0] == raw_version and seq_len in raw_flash_memo[1]
                )
                key = (raw_version, inputs_embeds.device)
                memo = getattr(attention_mask, _BOOL_MASK_MEMO_ATTR, None)
                if memo is None or memo[0] != key:
                    memo = (key, attention_mask.to(device=inputs_embeds.device, dtype=torch.bool))
                    setattr(attention_mask, _BOOL_MASK_MEMO_ATTR, memo)
                bool_mask = memo[1]
                if all_ones or raw_has_flash_entry:
                    b_ver = bool_mask._version
                    f_memo = getattr(bool_mask, _FLASH_MASK_MEMO_ATTR, None)
                    if f_memo is None or f_memo[0] != b_ver:
                        f_memo = (b_ver, {})
                        setattr(bool_mask, _FLASH_MASK_MEMO_ATTR, f_memo)
                    if all_ones or (raw_has_flash_entry and raw_flash_memo[1][seq_len] is None):
                        f_memo[1][seq_len] = None
                    elif raw_has_flash_entry and raw_flash_memo[1][seq_len] is attention_mask:
                        f_memo[1][seq_len] = bool_mask
                    if all_ones:
                        setattr(bool_mask, _ALL_ONES_MASK_MEMO_ATTR, b_ver)
                attention_mask = bool_mask
        return fn(config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states)

    expected, found = inspect.signature(preprocess).parameters, inspect.signature(fn).parameters
    if list(found) != list(expected) or found["encoder_hidden_states"].default is not None:
        raise RuntimeError(
            f"transformers' _preprocess_mask_arguments takes ({', '.join(found)}), not the "
            f"({', '.join(expected)}) patch_transformers_packed_sequence_probe forwards; update its replacement."
        )
    preprocess._halo_packed_probe_skip = True
    masking_utils._preprocess_mask_arguments = preprocess


def patch_flex_attention_compile(reason: str):
    """Call before the first flex forward. The compiled wrapper's seq-length recompiles deadlock EP's all-to-all, and
    its backward NaNs under FSDP2 with GptOss sinks."""
    WrappedFlexAttention._is_flex_compiled = False
    WrappedFlexAttention._compiled_flex_attention = None

    @torch.compiler.disable(recursive=False)
    def _safe_init(self, training):
        if not self._is_flex_compiled or training != self.training:
            self.training = training
            self._compiled_flex_attention = flex_attention
            self._is_flex_compiled = True

    WrappedFlexAttention.__init__ = _safe_init
    if is_global_main_process():
        logger.info(f"Patched FlexAttention: disabled torch.compile wrapper ({reason})")


_DIRECT_FLASH_IMPLS = frozenset(("flash_attention_2", "flash_attention_3", "flash_attention_4"))
_SINGLE_DOC_VARLEN_KWARGS = frozenset(("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"))
_ALLOWED_DIRECT_FLASH_KWARGS = frozenset(
    (
        "position_ids",
        "output_attentions",
        "output_hidden_states",
        "output_router_logits",
        "return_dict",
        "use_cache",
        "cache_position",
        "head_mask",
        "is_causal",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
    )
)


@functools.cache
def _direct_flash_backend(impl: str):
    """Cache resolved FlashAttention dense/varlen callables and supported kwargs per implementation name."""
    (flash_fn, varlen_fn, *_), (process_fn, _) = flash_utils.lazy_import_flash_attention(impl)
    supports = getattr(process_fn, "keywords", None)
    supports = supports.get("supports_mapping") if isinstance(supports, dict) else None
    if not isinstance(supports, dict):
        return None
    return (
        flash_fn,
        varlen_fn,
        bool(supports.get("dropout_p")),
        bool(supports.get("deterministic")),
        bool(supports.get("window_size")),
        bool(supports.get("max_seqlen_q") and supports.get("max_seqlen_k")),
    )


def _is_single_dense_varlen(kwargs: dict, batch_size: int, seq_length: int) -> bool:
    """True when ``kwargs`` carries Halo's single-row ``[0, seq_length]`` varlen markers for an unpacked B=1 batch."""
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    return (
        batch_size == 1
        and isinstance(cu_q, torch.Tensor)
        and isinstance(cu_k, torch.Tensor)
        and cu_q.ndim == 1
        and cu_q.numel() == 2
        and cu_k.ndim == 1
        and cu_k.numel() == 2
        and isinstance(max_q, int)
        and isinstance(max_k, int)
        and max_q == seq_length
        and max_k == seq_length
    )


def _extract_varlen_bounds(kwargs: dict) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    if (
        isinstance(cu_q, torch.Tensor)
        and isinstance(cu_k, torch.Tensor)
        and cu_q.ndim == 1
        and cu_k.ndim == 1
        and cu_q.numel() >= 2
        and cu_k.numel() >= 2
        and cu_q.dtype == torch.int32
        and cu_k.dtype == torch.int32
        and cu_q.is_cuda
        and cu_k.is_cuda
        and isinstance(max_q, int)
        and isinstance(max_k, int)
    ):
        return cu_q, cu_k, max_q, max_k
    return None


_FA_REPLAY_MIN_FREE_BYTES = 16 * 1024**3
_FA_REPLAY_DEFAULT_MIN_SEQ_LEN = 1024
_REPLAY_BUDGET_MIN_FREE_BYTES = 20 * 1024**3
_REPLAY_STEP2_MARGIN_BYTES = 20 * 1024**3
_REPLAY_SNAPSHOT_REFRESH_INTERVAL = 16
_REPLAY_SNAPSHOT_SAFE_HEADROOM_BYTES = 4 * 1024**3
_REPLAY_SNAPSHOT_MAX_LEASE_DELTA_BYTES = 2 * 1024**3
_REPLAY_SNAPSHOT_CAP_MARGIN_BYTES = 1 * 1024**3
_FA_REPLAY_ALLOWED_KWARGS = frozenset(
    {"causal", "softmax_scale", "deterministic", "dropout_p", "window_size", "s_aux", "learnable_sink"}
)
_FA_REPLAY_VARLEN_ALLOWED_KWARGS = _FA_REPLAY_ALLOWED_KWARGS | frozenset(
    {"cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"}
)
_replay_budget_lock = threading.Lock()


def reset_recompute_replay_watermark() -> None:
    """Re-baseline Pass-1 replay watermarks after adaptive checkpointing changes activation memory."""
    with _replay_budget_lock:
        _replay_completed_peak_bytes.clear()
        _replay_current_peak_bytes.clear()
        _replay_mem_snapshot.clear()
        for dev_idx, steps in list(_replay_completed_steps.items()):
            _replay_completed_steps[dev_idx] = min(steps, 1)


_replay_live_bytes: dict[int, int] = {}
_replay_current_peak_bytes: dict[int, int] = {}
_replay_completed_peak_bytes: dict[int, int] = {}
_replay_completed_steps: dict[int, int] = {}
_replay_optimizer_steps: dict[int, int] = {}
# Cached (allocated, reserved, peak_alloc, live_at_snap, hits) per CUDA device to avoid ~1,000 stats dicts/step.
_replay_mem_snapshot: dict[int, tuple[int, int, int, int, int]] = {}


def record_replay_optimizer_step(device: torch.device | int) -> None:
    """Record that an optimizer step completed on ``device`` so Pass-1 replay knows lazy optimizer states are live."""
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    else:
        dev_idx = device
    with _replay_budget_lock:
        _replay_optimizer_steps[dev_idx] = _replay_optimizer_steps.get(dev_idx, 0) + 1
        _replay_mem_snapshot.pop(dev_idx, None)


class _ReplayByteLease:
    """Tracks live Pass-1 replay bytes on ``dev_idx`` and latches completed step peak when live bytes drain to zero."""

    __slots__ = ("_dev_idx", "_nbytes")

    def __init__(self, dev_idx: int, nbytes: int):
        self._dev_idx = dev_idx
        self._nbytes = nbytes

    def release(self) -> None:
        lock = _replay_budget_lock
        if lock is None:
            self._nbytes = 0
            return
        with lock:
            nbytes = self._nbytes
            if nbytes <= 0:
                return
            self._nbytes = 0
            dev_idx = self._dev_idx
            cur = _replay_live_bytes.get(dev_idx, 0) - nbytes
            if cur <= 0:
                _replay_live_bytes[dev_idx] = 0
                _replay_mem_snapshot.pop(dev_idx, None)
                cur_peak = _replay_current_peak_bytes.pop(dev_idx, 0)
                if cur_peak > 0:
                    _replay_completed_peak_bytes[dev_idx] = cur_peak
                    _replay_completed_steps[dev_idx] = _replay_completed_steps.get(dev_idx, 0) + 1
            else:
                _replay_live_bytes[dev_idx] = cur

    def __del__(self) -> None:
        self.release()


@functools.cache
def _device_total_memory(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).total_memory


def has_attention_replay_headroom(device: torch.device, extra_bytes: int) -> bool:
    """True when stashing one layer's Pass-1 ``(out, lse)`` keeps at least 16 GiB above allocated CUDA memory."""
    if is_recompute_replay_paused() or extra_bytes <= 0 or device.type != "cuda":
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    monkeypatched = is_cuda_memory_stats_monkeypatched()
    try:
        total_mem = _device_total_memory(dev_idx)
        if not monkeypatched:
            with _replay_budget_lock:
                snap = _replay_mem_snapshot.get(dev_idx)
                live = _replay_live_bytes.get(dev_idx, 0)
                completed_steps = _replay_completed_steps.get(dev_idx, 0)
                if (
                    snap is not None
                    and live > 0
                    and completed_steps >= 2
                    and snap[4] < _REPLAY_SNAPSHOT_REFRESH_INTERVAL
                    and (live - snap[3]) < _REPLAY_SNAPSHOT_MAX_LEASE_DELTA_BYTES
                ):
                    est_alloc = snap[0] + max(0, live - snap[3])
                    if (total_mem - est_alloc - _FA_REPLAY_MIN_FREE_BYTES - extra_bytes) >= (
                        _REPLAY_SNAPSHOT_SAFE_HEADROOM_BYTES
                    ):
                        next_alloc = snap[0] + extra_bytes
                        _replay_mem_snapshot[dev_idx] = (
                            next_alloc,
                            snap[1],
                            max(snap[2], next_alloc),
                            snap[3],
                            snap[4] + 1,
                        )
                        return True
        allocated, _, _, _ = read_cuda_memory_watermarks(
            dev_idx, monkeypatched=monkeypatched, need_reserved=False, need_peak_alloc=False
        )
    except RuntimeError:
        return False
    return (total_mem - allocated - _FA_REPLAY_MIN_FREE_BYTES) >= extra_bytes


def _resolve_replay_cap(
    total_mem: int,
    max_cap: int,
    extra_bytes: int,
    reserved: int,
    peak_alloc: int,
    completed_steps: int,
    completed_peak: int,
    opt_steps: int,
    eff_step2_margin: int,
) -> int | None:
    if completed_steps < 2:
        if extra_bytes > total_mem // 128:
            return None
        return total_mem // 16
    effective_used = max(reserved, peak_alloc)
    if opt_steps >= 2 or reserved >= (total_mem * 3) // 5:
        unreserved_budget = completed_peak + (total_mem - effective_used) - eff_step2_margin
        return min(max_cap, max(0, unreserved_budget))
    # Before the first optimizer step (or with plain PyTorch AdamW on low-VRAM runs), keep an extra
    # ``effective_used`` buffer for lazy AdamW states while still unlocking replay when >60% VRAM is idle.
    safe_unopt_budget = completed_peak + total_mem - 2 * effective_used - eff_step2_margin
    if safe_unopt_budget > total_mem // 16:
        return min(max_cap, safe_unopt_budget)
    if extra_bytes > total_mem // 128:
        return None
    return total_mem // 16


def reserve_recompute_replay_bytes(
    device: torch.device,
    extra_bytes: int,
    *,
    reserve_margin_bytes: int = 0,
    max_cap_ratio: tuple[int, int] = (1, 4),
    min_free_bytes: int | None = None,
) -> _ReplayByteLease | None:
    """Reserve ``extra_bytes`` from a step-wide Pass-1 replay cap that accounts for backward transient peaks and
    Step-1 lazy AdamW optimizer-state creation (Steps 1–2 reject single-layer stashes above 1/128 VRAM and cap total
    replay at 1/16 VRAM until Step 2 finishes with live optimizer states; Step 3+ credits the prior completed-step
    replay peak against ``max(memory_reserved, max_memory_allocated)``), or return ``None``."""
    if is_recompute_replay_paused() or extra_bytes <= 0 or device.type != "cuda":
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        total_mem = _device_total_memory(dev_idx)
    except RuntimeError:
        return None
    eff_min_free = _REPLAY_BUDGET_MIN_FREE_BYTES if min_free_bytes is None else min_free_bytes
    eff_step2_margin = _REPLAY_STEP2_MARGIN_BYTES if min_free_bytes is None else min_free_bytes
    max_cap = (total_mem * max_cap_ratio[0]) // max_cap_ratio[1]
    monkeypatched = is_cuda_memory_stats_monkeypatched()
    with _replay_budget_lock:
        live = _replay_live_bytes.get(dev_idx, 0)
        completed_steps = _replay_completed_steps.get(dev_idx, 0)
        completed_peak = _replay_completed_peak_bytes.get(dev_idx, 0)
        opt_steps = _replay_optimizer_steps.get(dev_idx, 0)
        used_snapshot = False
        if not monkeypatched and live > 0 and completed_steps >= 2:
            snap = _replay_mem_snapshot.get(dev_idx)
            if (
                snap is not None
                and snap[4] < _REPLAY_SNAPSHOT_REFRESH_INTERVAL
                and (live - snap[3]) < _REPLAY_SNAPSHOT_MAX_LEASE_DELTA_BYTES
            ):
                s_alloc, s_res, s_peak, s_live, s_hits = snap
                est_alloc = s_alloc + max(0, live - s_live)
                if (total_mem - est_alloc - eff_min_free - extra_bytes) >= _REPLAY_SNAPSHOT_SAFE_HEADROOM_BYTES:
                    allocated = est_alloc
                    reserved = s_res
                    peak_alloc = max(s_peak, est_alloc + extra_bytes)
                    used_snapshot = True
                    _replay_mem_snapshot[dev_idx] = (s_alloc, s_res, s_peak, s_live, s_hits + 1)
        if not used_snapshot:
            try:
                allocated, reserved, peak_alloc, _ = read_cuda_memory_watermarks(dev_idx, monkeypatched=monkeypatched)
            except RuntimeError:
                return None
            if not monkeypatched and completed_steps >= 2:
                _replay_mem_snapshot[dev_idx] = (allocated, reserved, peak_alloc, live, 0)
        if (total_mem - allocated - eff_min_free) < extra_bytes:
            return None
        cap = _resolve_replay_cap(
            total_mem,
            max_cap,
            extra_bytes,
            reserved,
            peak_alloc,
            completed_steps,
            completed_peak,
            opt_steps,
            eff_step2_margin,
        )
        if cap is None:
            return None
        need_total = live + extra_bytes + reserve_margin_bytes
        if used_snapshot and (cap - need_total) < _REPLAY_SNAPSHOT_CAP_MARGIN_BYTES:
            try:
                allocated, reserved, peak_alloc, _ = read_cuda_memory_watermarks(dev_idx, monkeypatched=False)
            except RuntimeError:
                return None
            _replay_mem_snapshot[dev_idx] = (allocated, reserved, peak_alloc, live, 0)
            if (total_mem - allocated - eff_min_free) < extra_bytes:
                return None
            cap = _resolve_replay_cap(
                total_mem,
                max_cap,
                extra_bytes,
                reserved,
                peak_alloc,
                completed_steps,
                completed_peak,
                opt_steps,
                eff_step2_margin,
            )
            if cap is None:
                return None
        if need_total > cap:
            return None
        new_live = live + extra_bytes
        _replay_live_bytes[dev_idx] = new_live
        if new_live > _replay_current_peak_bytes.get(dev_idx, 0):
            _replay_current_peak_bytes[dev_idx] = new_live
        return _ReplayByteLease(dev_idx, extra_bytes)


@functools.cache
def _replay_flash_backward_fn(impl: str):
    """Return the backend backward kernel for Pass-2 FlashAttention replay, or ``None`` if unavailable."""
    if impl == "flash_attention_3":
        try:
            import flash_attn_interface  # noqa: PLC0415
        except ImportError:
            return None
        fn = getattr(flash_attn_interface, "_flash_attn_backward", None)
        return fn if callable(fn) else None
    if impl == "flash_attention_4":
        try:
            from flash_attn.cute import interface as fa4_interface  # noqa: PLC0415
        except ImportError:
            return None
        fn = getattr(fa4_interface, "_flash_attn_bwd", None)
        return fn if callable(fn) else None
    return None


@functools.cache
def _replay_fa4_varlen_params() -> tuple[bool, frozenset[str]] | None:
    """Return ``(has_var_kw, param_names)`` for FA4 ``_flash_attn_bwd`` if it supports varlen ``cu_seqlens_{q,k}``."""
    bwd_fn = _replay_flash_backward_fn("flash_attention_4")
    if bwd_fn is None:
        return None
    try:
        params = inspect.signature(bwd_fn).parameters
    except (TypeError, ValueError):
        return None
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    names = frozenset(params)
    if not has_var_kw and ("cu_seqlens_q" not in names or "cu_seqlens_k" not in names):
        return None
    return has_var_kw, names


def run_direct_flash_backward(
    impl: str,
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    softmax_scale: float,
    causal: bool,
    window_left: int | None,
    window_right: int | None,
    deterministic: bool,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run FA3 or FA4 backward directly (dense 4-D BSHD or varlen 3-D) and return ``(dq, dk, dv)``."""
    if dout.stride(-1) != 1:
        dout = dout.contiguous()
    bwd_fn = _replay_flash_backward_fn(impl)
    if impl == "flash_attention_3":
        dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        dk = torch.empty(k.shape, dtype=k.dtype, device=k.device)
        dv = torch.empty(v.shape, dtype=v.dtype, device=v.device)
        bwd_fn(
            dout,
            q,
            k,
            v,
            out,
            lse,
            cu_seqlens_q,
            cu_seqlens_k,
            None,
            None,
            max_seqlen_q,
            max_seqlen_k,
            dq,
            dk,
            dv,
            softmax_scale,
            causal,
            -1 if window_left is None else int(window_left),
            -1 if window_right is None else int(window_right),
            0.0,
            deterministic,
            0,
        )
        return dq, dk, dv
    bwd_kwargs: dict = {
        "window_size_left": window_left,
        "window_size_right": window_right,
        "deterministic": deterministic,
    }
    if cu_seqlens_q is not None:
        fa4_varlen = _replay_fa4_varlen_params()
        has_var_kw, param_names = fa4_varlen if fa4_varlen is not None else (False, frozenset())
        bwd_kwargs["cu_seqlens_q"] = cu_seqlens_q
        bwd_kwargs["cu_seqlens_k"] = cu_seqlens_k
        if has_var_kw or "seqused_q" in param_names:
            bwd_kwargs["seqused_q"] = None
        if has_var_kw or "seqused_k" in param_names:
            bwd_kwargs["seqused_k"] = None
        if max_seqlen_q is not None and (has_var_kw or "max_seqlen_q" in param_names):
            bwd_kwargs["max_seqlen_q"] = max_seqlen_q
        if max_seqlen_k is not None and (has_var_kw or "max_seqlen_k" in param_names):
            bwd_kwargs["max_seqlen_k"] = max_seqlen_k
    dq, dk, dv = bwd_fn(q, k, v, out, dout, lse, softmax_scale, causal, 0.0, **bwd_kwargs)
    return dq, dk, dv


def resolve_direct_flash_lse_backward_spec(
    impl: str,
    call_kwargs: dict,
    *,
    is_varlen: bool,
) -> tuple[str, int | None, int | None, torch.Tensor | None, torch.Tensor | None, int | None, int | None] | None:
    """Return ``(lse_key, window_left, window_right, cu_q, cu_k, max_q, max_k)`` when sink-free FA3/FA4 supports
    direct LSE forward + :func:`run_direct_flash_backward`, else ``None``."""
    if not (
        impl in ("flash_attention_3", "flash_attention_4")
        and _replay_flash_backward_fn(impl) is not None
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and call_kwargs.get("s_aux") is None
        and call_kwargs.get("learnable_sink") is None
        and call_kwargs.get("dropout_p", 0.0) == 0.0
    ):
        return None
    window = _parse_replay_window(impl, call_kwargs.get("window_size"))
    if window is None:
        return None
    cu_q = cu_k = None
    max_q = max_k = None
    if is_varlen:
        if impl == "flash_attention_4" and _replay_fa4_varlen_params() is None:
            return None
        if not set(call_kwargs).issubset(_FA_REPLAY_VARLEN_ALLOWED_KWARGS):
            return None
        raw_cu_q = call_kwargs.get("cu_seqlens_q")
        raw_cu_k = call_kwargs.get("cu_seqlens_k")
        if (
            not isinstance(raw_cu_q, torch.Tensor)
            or not isinstance(raw_cu_k, torch.Tensor)
            or raw_cu_q.ndim != 1
            or raw_cu_k.ndim != 1
            or raw_cu_q.numel() < 2
            or raw_cu_k.numel() < 2
            or raw_cu_q.dtype != torch.int32
            or raw_cu_k.dtype != torch.int32
            or not raw_cu_q.is_cuda
            or not raw_cu_k.is_cuda
        ):
            return None
        raw_mq = call_kwargs.get("max_seqlen_q")
        raw_mk = call_kwargs.get("max_seqlen_k")
        max_q = (
            _cached_int_scalar(raw_mq) if torch.is_tensor(raw_mq) else (int(raw_mq) if raw_mq is not None else None)
        )
        max_k = (
            _cached_int_scalar(raw_mk) if torch.is_tensor(raw_mk) else (int(raw_mk) if raw_mk is not None else None)
        )
        if impl == "flash_attention_3" and (max_q is None or max_k is None):
            return None
        if (max_q is not None and max_q <= 0) or (max_k is not None and max_k <= 0):
            return None
        cu_q = raw_cu_q.contiguous()
        cu_k = raw_cu_k.contiguous()
    elif not set(call_kwargs).issubset(_FA_REPLAY_ALLOWED_KWARGS):
        return None
    lse_key = "return_attn_probs" if impl == "flash_attention_3" else "return_lse"
    return lse_key, window[0], window[1], cu_q, cu_k, max_q, max_k


class _ReplayFA3Func(torch.autograd.Function):
    """Replay Pass-1 FA3 ``(out, softmax_lse)`` during Pass-2 recompute (dense 4D or varlen 3D)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        saved_out: torch.Tensor,
        saved_lse: torch.Tensor,
        softmax_scale: float,
        causal: bool,
        window_left: int,
        window_right: int,
        deterministic: bool,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_k: int | None = None,
    ) -> torch.Tensor:
        ctx.save_for_backward(q, k, v, saved_out, saved_lse, cu_seqlens_q, cu_seqlens_k)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_left = window_left
        ctx.window_right = window_right
        ctx.deterministic = deterministic
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        out = saved_out.detach()
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
        dq, dk, dv = run_direct_flash_backward(
            "flash_attention_3",
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            window_left=ctx.window_left,
            window_right=ctx.window_right,
            deterministic=ctx.deterministic,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=ctx.max_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None


class _ReplayFA4Func(torch.autograd.Function):
    """Replay Pass-1 FA4 ``(out, lse)`` during Pass-2 recompute (dense 4D or varlen 3D)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        saved_out: torch.Tensor,
        saved_lse: torch.Tensor,
        softmax_scale: float,
        causal: bool,
        window_left: int | None,
        window_right: int | None,
        deterministic: bool,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_k: int | None = None,
    ) -> torch.Tensor:
        ctx.save_for_backward(q, k, v, saved_out, saved_lse, cu_seqlens_q, cu_seqlens_k)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_left = window_left
        ctx.window_right = window_right
        ctx.deterministic = deterministic
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        out = saved_out.detach()
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
        dq, dk, dv = run_direct_flash_backward(
            "flash_attention_4",
            dout,
            q,
            k,
            v,
            out,
            lse,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            window_left=ctx.window_left,
            window_right=ctx.window_right,
            deterministic=ctx.deterministic,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=ctx.max_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None


def _parse_replay_window(impl: str, window_size) -> tuple[int | None, int | None] | None:
    if window_size is None:
        return (-1, -1) if impl == "flash_attention_3" else (None, None)
    if not isinstance(window_size, tuple) or len(window_size) != 2:
        return None
    wl, wr = window_size
    if impl == "flash_attention_3":
        return (-1 if wl is None else int(wl), -1 if wr is None else int(wr))
    return (None if wl in (None, -1) else int(wl), None if wr in (None, -1) else int(wr))


def _extract_replay_varlen(
    impl: str,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    call_kwargs: dict,
) -> tuple[bool, torch.Tensor | None, torch.Tensor | None, int | None, int | None] | None:
    if query_states.ndim == 4:
        if key_states.ndim != 4 or value_states.ndim != 4 or not set(call_kwargs).issubset(_FA_REPLAY_ALLOWED_KWARGS):
            return None
        return False, None, None, None, None
    if impl == "flash_attention_4" and _replay_fa4_varlen_params() is None:
        return None
    if query_states.ndim != 3 or key_states.ndim != 3 or value_states.ndim != 3:
        return None
    if query_states.shape[0] <= 0 or key_states.shape[0] <= 0:
        return None
    if not set(call_kwargs).issubset(_FA_REPLAY_VARLEN_ALLOWED_KWARGS):
        return None
    cu_q = call_kwargs.get("cu_seqlens_q")
    cu_k = call_kwargs.get("cu_seqlens_k")
    if (
        not isinstance(cu_q, torch.Tensor)
        or not isinstance(cu_k, torch.Tensor)
        or cu_q.ndim != 1
        or cu_k.ndim != 1
        or cu_q.numel() < 2
        or cu_k.numel() < 2
        or cu_q.dtype != torch.int32
        or cu_k.dtype != torch.int32
        or not cu_q.is_cuda
        or not cu_k.is_cuda
    ):
        return None
    raw_mq = call_kwargs.get("max_seqlen_q")
    raw_mk = call_kwargs.get("max_seqlen_k")
    max_q = _cached_int_scalar(raw_mq) if torch.is_tensor(raw_mq) else (int(raw_mq) if raw_mq is not None else None)
    max_k = _cached_int_scalar(raw_mk) if torch.is_tensor(raw_mk) else (int(raw_mk) if raw_mk is not None else None)
    if impl == "flash_attention_3" and (max_q is None or max_k is None):
        return None
    if (max_q is not None and max_q <= 0) or (max_k is not None and max_k <= 0):
        return None
    return True, cu_q.contiguous(), cu_k.contiguous(), max_q, max_k


def _can_replay_direct_flash(
    impl: str,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    call_kwargs: dict,
    min_seq_len: int,
) -> tuple[bool, torch.Tensor | None, torch.Tensor | None, int | None, int | None] | None:
    if not (
        uses_direct_flash_replay()
        and impl in ("flash_attention_3", "flash_attention_4")
        and _replay_flash_backward_fn(impl) is not None
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and query_states.is_cuda
        and query_states.shape[-1] == key_states.shape[-1] == value_states.shape[-1]
        and query_states.shape[-1] % 8 == 0
        and call_kwargs.get("dropout_p", 0.0) == 0.0
    ):
        return None
    if "s_aux" in call_kwargs:
        s_aux = call_kwargs["s_aux"]
        if impl != "flash_attention_3" or (
            s_aux is not None
            and (
                type(s_aux) not in (torch.Tensor, nn.Parameter)
                or hasattr(s_aux, "_local_tensor")
                or type(s_aux.data) is not torch.Tensor
                or s_aux.requires_grad
            )
        ):
            return None
    if "learnable_sink" in call_kwargs:
        sink = call_kwargs["learnable_sink"]
        if impl != "flash_attention_4" or (
            sink is not None
            and (
                type(sink) not in (torch.Tensor, nn.Parameter)
                or hasattr(sink, "_local_tensor")
                or type(sink.data) is not torch.Tensor
                or sink.requires_grad
            )
        ):
            return None
    varlen_info = _extract_replay_varlen(impl, query_states, key_states, value_states, call_kwargs)
    if varlen_info is None:
        return None
    is_varlen, _, _, max_q, _ = varlen_info
    seq_metric = (max_q if max_q is not None else query_states.shape[0]) if is_varlen else query_states.shape[1]
    if seq_metric < min_seq_len:
        return None
    return varlen_info


def run_replayed_direct_flash(
    module: nn.Module,
    impl: str,
    flash_fn,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    call_kwargs: dict,
    *,
    min_seq_len: int = _FA_REPLAY_DEFAULT_MIN_SEQ_LEN,
    reserve_margin_bytes: int | None = None,
    max_cap_ratio: tuple[int, int] = (1, 4),
    min_free_bytes: int | None = None,
) -> torch.Tensor:
    """Run direct dense 4D BSHD or varlen 3D FlashAttention, caching Pass-1 ``(out, lse)`` inside reentrant and
    non-reentrant checkpoint scopes when ``seq >= min_seq_len`` and VRAM headroom permits so Pass-2 skips attention
    forward."""
    scope = active_recompute_scope()
    varlen_info = (
        _can_replay_direct_flash(impl, query_states, key_states, value_states, call_kwargs, min_seq_len)
        if (scope is not None and scope.grad_enabled)
        else None
    )
    if varlen_info is not None and scope is not None:
        is_varlen, cu_q, cu_k, max_q, max_k = varlen_info
        window = _parse_replay_window(impl, call_kwargs.get("window_size"))
        if window is not None:
            slot = scope.slot(module, "fa_replay")
            lse_key = "return_attn_probs" if impl == "flash_attention_3" else "return_lse"
            replay_cls = _ReplayFA3Func if impl == "flash_attention_3" else _ReplayFA4Func
            sink_tensor = (
                call_kwargs.get("s_aux") if impl == "flash_attention_3" else call_kwargs.get("learnable_sink")
            )
            sink_meta = None if sink_tensor is None else tuple(sink_tensor.shape)
            if scope.is_reentrant:
                if not scope.is_recompute:
                    prev_entry = slot.pop("replay", None)
                    if prev_entry is not None and len(prev_entry) >= 11 and prev_entry[10] is not None:
                        prev_entry[10].release()
                    lse_bytes = (
                        query_states.shape[0] * query_states.shape[1] * 4
                        if is_varlen
                        else query_states.shape[0] * query_states.shape[1] * query_states.shape[2] * 4
                    )
                    extra_bytes = query_states.numel() * query_states.element_size() + lse_bytes
                    fa_lease = None
                    can_stash = False
                    if not torch.is_grad_enabled():
                        if reserve_margin_bytes is not None:
                            fa_lease = reserve_recompute_replay_bytes(
                                query_states.device,
                                extra_bytes,
                                reserve_margin_bytes=reserve_margin_bytes,
                                max_cap_ratio=max_cap_ratio,
                                min_free_bytes=min_free_bytes,
                            )
                            can_stash = fa_lease is not None
                        else:
                            can_stash = has_attention_replay_headroom(query_states.device, extra_bytes)
                    if can_stash:
                        lse_kwargs = dict(call_kwargs)
                        lse_kwargs[lse_key] = True
                        try:
                            res = flash_fn(query_states, key_states, value_states, **lse_kwargs)
                        except BaseException:
                            if fa_lease is not None:
                                fa_lease.release()
                            raise
                        if (
                            isinstance(res, tuple)
                            and len(res) >= 2
                            and isinstance(res[0], torch.Tensor)
                            and isinstance(res[1], torch.Tensor)
                        ):
                            attn_output, softmax_lse = res[0], res[1]
                            slot["replay"] = (
                                impl,
                                attn_output.detach(),
                                softmax_lse.detach(),
                                window,
                                is_varlen,
                                cu_q.shape if cu_q is not None else None,
                                cu_k.shape if cu_k is not None else None,
                                max_q,
                                max_k,
                                sink_meta,
                                fa_lease,
                            )
                            return attn_output
                        if fa_lease is not None:
                            fa_lease.release()
                        return res[0] if isinstance(res, tuple) else res
                else:
                    entry = slot.pop("replay", None)
                    if entry is not None and len(entry) >= 11 and entry[10] is not None:
                        entry[10].release()
                    if (
                        entry is not None
                        and torch.is_grad_enabled()
                        and (query_states.requires_grad or key_states.requires_grad or value_states.requires_grad)
                    ):
                        (
                            saved_impl,
                            saved_out,
                            saved_lse,
                            saved_window,
                            saved_varlen,
                            saved_cuq_shape,
                            saved_cuk_shape,
                            saved_max_q,
                            saved_max_k,
                            saved_sink_meta,
                            *_,
                        ) = entry
                        if (
                            saved_impl == impl
                            and saved_window == window
                            and saved_varlen == is_varlen
                            and saved_cuq_shape == (cu_q.shape if cu_q is not None else None)
                            and saved_cuk_shape == (cu_k.shape if cu_k is not None else None)
                            and saved_max_q == max_q
                            and saved_max_k == max_k
                            and saved_sink_meta == sink_meta
                            and saved_out.shape == query_states.shape
                            and saved_out.dtype == query_states.dtype
                            and saved_out.device == query_states.device
                        ):
                            return replay_cls.apply(
                                query_states,
                                key_states,
                                value_states,
                                saved_out,
                                saved_lse,
                                float(call_kwargs["softmax_scale"]),
                                bool(call_kwargs["causal"]),
                                window[0],
                                window[1],
                                bool(call_kwargs.get("deterministic", False)),
                                cu_q,
                                cu_k,
                                max_q,
                                max_k,
                            )
            elif (
                torch.is_grad_enabled()
                and not is_cuda_stream_capturing()
                and (query_states.requires_grad or key_states.requires_grad or value_states.requires_grad)
            ):
                # Non-reentrant checkpointing runs both passes with grad enabled and requires matching save_for_backward
                # arity/metadata: run flash_fn under no_grad and attach _ReplayFA{3,4}Func (7 saved tensors).
                cuq_shape = cu_q.shape if cu_q is not None else None
                cuk_shape = cu_k.shape if cu_k is not None else None
                if not scope.is_recompute:
                    lse_kwargs = dict(call_kwargs)
                    lse_kwargs[lse_key] = True
                    with torch.no_grad():
                        res = flash_fn(query_states, key_states, value_states, **lse_kwargs)
                    if (
                        isinstance(res, tuple)
                        and len(res) >= 2
                        and isinstance(res[0], torch.Tensor)
                        and isinstance(res[1], torch.Tensor)
                    ):
                        attn_output, softmax_lse = res[0], res[1]
                        prev_nr = slot.pop("nr_replay", None)
                        if prev_nr is not None and prev_nr[-1] is not None:
                            prev_nr[-1].release()
                        lse_bytes = softmax_lse.numel() * softmax_lse.element_size()
                        extra_bytes = attn_output.numel() * attn_output.element_size() + lse_bytes
                        lease = reserve_recompute_replay_bytes(
                            query_states.device,
                            extra_bytes,
                            reserve_margin_bytes=0 if reserve_margin_bytes is None else reserve_margin_bytes,
                            max_cap_ratio=max_cap_ratio,
                            min_free_bytes=min_free_bytes,
                        )
                        if lease is not None:
                            slot["nr_replay"] = (
                                impl,
                                attn_output.detach(),
                                softmax_lse.detach(),
                                window,
                                is_varlen,
                                cuq_shape,
                                cuk_shape,
                                max_q,
                                max_k,
                                sink_meta,
                                lease,
                            )
                        else:
                            slot["nr_replay"] = None
                        return replay_cls.apply(
                            query_states,
                            key_states,
                            value_states,
                            attn_output,
                            softmax_lse,
                            float(call_kwargs["softmax_scale"]),
                            bool(call_kwargs["causal"]),
                            window[0],
                            window[1],
                            bool(call_kwargs.get("deterministic", False)),
                            cu_q,
                            cu_k,
                            max_q,
                            max_k,
                        )
                elif "nr_replay" in slot:
                    entry = slot["nr_replay"]
                    slot["nr_replay"] = None
                    saved_out: torch.Tensor | None = None
                    saved_lse: torch.Tensor | None = None
                    if entry is not None:
                        (
                            saved_impl,
                            cand_out,
                            cand_lse,
                            saved_window,
                            saved_varlen,
                            saved_cuq_shape,
                            saved_cuk_shape,
                            saved_max_q,
                            saved_max_k,
                            saved_sink_meta,
                            lease,
                        ) = entry
                        lease.release()
                        if (
                            saved_impl == impl
                            and saved_window == window
                            and saved_varlen == is_varlen
                            and saved_cuq_shape == cuq_shape
                            and saved_cuk_shape == cuk_shape
                            and saved_max_q == max_q
                            and saved_max_k == max_k
                            and saved_sink_meta == sink_meta
                            and cand_out.shape == query_states.shape
                            and cand_out.dtype == query_states.dtype
                            and cand_out.device == query_states.device
                        ):
                            saved_out, saved_lse = cand_out, cand_lse
                    if saved_out is None or saved_lse is None:
                        lse_kwargs = dict(call_kwargs)
                        lse_kwargs[lse_key] = True
                        with torch.no_grad():
                            res = flash_fn(query_states, key_states, value_states, **lse_kwargs)
                        saved_out, saved_lse = res[0], res[1]
                    return replay_cls.apply(
                        query_states,
                        key_states,
                        value_states,
                        saved_out,
                        saved_lse,
                        float(call_kwargs["softmax_scale"]),
                        bool(call_kwargs["causal"]),
                        window[0],
                        window[1],
                        bool(call_kwargs.get("deterministic", False)),
                        cu_q,
                        cu_k,
                        max_q,
                        max_k,
                    )
    attn_output = flash_fn(query_states, key_states, value_states, **call_kwargs)
    return attn_output[0] if isinstance(attn_output, tuple) else attn_output


def resolve_direct_flash_call(
    module,
    attn_impl: str,
    attention_mask: torch.Tensor | None,
    batch_size: int,
    seq_length: int,
    query_states: torch.Tensor,
    kwargs: dict,
):
    """Return ``(flash_fn, call_kwargs, is_varlen)`` for direct BSHD/varlen FlashAttention dispatch on unmasked
    contiguous inputs (including single-row ``B=1`` unpacked varlen upgrade and sliding windows), or ``None``."""
    if (
        attention_mask is not None
        or not query_states.is_cuda
        or query_states.dtype not in (torch.bfloat16, torch.float16)
        or (module.training and getattr(module, "attention_dropout", 0.0) != 0.0)
        or attn_impl not in _DIRECT_FLASH_IMPLS
    ):
        return None
    has_varlen_keys = False
    if kwargs:
        if kwargs.get("output_attentions") or kwargs.get("use_cache") or kwargs.get("head_mask") is not None:
            return None
        for key in kwargs:
            if key not in _ALLOWED_DIRECT_FLASH_KWARGS:
                return None
            if key in _SINGLE_DOC_VARLEN_KWARGS:
                has_varlen_keys = True
    backend = _direct_flash_backend(attn_impl)
    if backend is None:
        return None
    flash_fn, varlen_fn, supports_dropout, supports_deterministic, supports_window_size, supports_max_seqlen = backend
    is_causal = kwargs.get("is_causal")
    is_causal = bool(is_causal) if is_causal is not None else bool(getattr(module, "is_causal", True))
    sliding_window = getattr(module, "sliding_window", None)
    call_kwargs: dict = {"softmax_scale": module.scaling}
    if supports_dropout:
        call_kwargs["dropout_p"] = 0.0
    if supports_deterministic:
        call_kwargs["deterministic"] = flash_attention_deterministic()

    def _attach_window(eff_len: int) -> bool:
        if sliding_window is not None and eff_len > sliding_window:
            if not supports_window_size:
                return False
            call_kwargs["window_size"] = (sliding_window - 1, sliding_window - 1)
        return True

    if has_varlen_keys:
        if _is_single_dense_varlen(kwargs, batch_size, seq_length):
            if not _attach_window(seq_length):
                return None
            call_kwargs["causal"] = is_causal and seq_length > 1
            return flash_fn, call_kwargs, False
        bounds = _extract_varlen_bounds(kwargs)
        if varlen_fn is None or bounds is None:
            return None
        cu_q, cu_k, max_q, max_k = bounds
        if not _attach_window(max_q):
            return None
        call_kwargs["causal"] = is_causal
        call_kwargs["cu_seqlens_q"] = cu_q
        call_kwargs["cu_seqlens_k"] = cu_k
        if supports_max_seqlen:
            call_kwargs["max_seqlen_q"] = max_q
            call_kwargs["max_seqlen_k"] = max_k
        return varlen_fn, call_kwargs, True

    position_ids = kwargs.get("position_ids")
    if position_ids is not None and flash_utils._is_packed_sequence(position_ids, batch_size):
        if varlen_fn is None:
            return None
        (cu_q, cu_k), (max_q, max_k) = flash_utils.prepare_fa_kwargs_from_position_ids(position_ids)
        if torch.is_tensor(max_q):
            max_q_int = _cached_int_scalar(max_q)
            max_k = (
                max_q_int if max_k is max_q else (_cached_int_scalar(max_k) if torch.is_tensor(max_k) else int(max_k))
            )
            max_q = max_q_int
        elif torch.is_tensor(max_k):
            max_k = _cached_int_scalar(max_k)
        if not _attach_window(max_q):
            return None
        call_kwargs["causal"] = is_causal
        call_kwargs["cu_seqlens_q"] = cu_q
        call_kwargs["cu_seqlens_k"] = cu_k
        if supports_max_seqlen:
            call_kwargs["max_seqlen_q"] = max_q
            call_kwargs["max_seqlen_k"] = max_k
        return varlen_fn, call_kwargs, True

    if not _attach_window(seq_length):
        return None
    call_kwargs["causal"] = is_causal and seq_length > 1
    return flash_fn, call_kwargs, False


def _fa4_bwd_pack_gqa_choices() -> tuple[str, ...]:
    """Both of FA4's backward packing choices, unless the run pins one."""
    pinned = os.environ.get(FA4_BWD_PACK_GQA_ENV)
    return (pinned,) if pinned in ("0", "1") else ("0", "1")


def _fa4_bwd_packable(heads: int, kv_heads: int, head_dim: int, *, has_sink: bool) -> bool:
    """Whether FA4's SM100 backward can pack query heads per KV head (128-row query tile, GQA, no sink, dim != 256)."""
    if kv_heads <= 0 or heads <= kv_heads or has_sink or head_dim == 256:
        return False
    ratio = heads // kv_heads
    return heads % kv_heads == 0 and 128 % ratio == 0


def _sample_reachable_seqlens(lo: int, hi: int) -> tuple[int, ...]:
    """Representative endpoints, powers of two, and 128-tile boundaries across ``[lo, hi]``."""
    pts: set[int] = {lo, hi}
    p = 1
    while p <= hi:
        if p >= lo:
            pts.add(p)
        p <<= 1
    step = max(_FA4_QUERY_TILE_ROWS, ((hi - lo) // 64 // _FA4_QUERY_TILE_ROWS) * _FA4_QUERY_TILE_ROWS)
    cur = ((lo + _FA4_QUERY_TILE_ROWS - 1) // _FA4_QUERY_TILE_ROWS) * _FA4_QUERY_TILE_ROWS
    while cur <= hi:
        pts.add(cur)
        cur += step
    return tuple(sorted(pts))


def _resolve_fixed_shape_pack_gqa_choices(
    pack_choices: tuple[str, ...],
    *,
    heads: int,
    kv_heads: int,
    head_dim: int,
    causal: bool,
    use_varlen: bool,
    has_ulysses_cp: bool,
    scope,
    hints=None,
    window: int | None = None,
    warmup_length: int | None = None,
    layer_uses_varlen: bool = False,
) -> tuple[str, ...]:
    """Narrow ``("0", "1")`` to FA4's single runtime ``pack_gqa`` choice on fixed-shape or bounded-domain dense causal
    runs (including Ulysses CP when ``scope.cp_size`` is known, since Ulysses gathers the full global sequence before
    calling dense FA4) when FA4's heuristic exposes verified keyword parameters and agrees across every reachable
    ``(batch_size, seq_len)`` in this ``(window, length)`` slice, else keep ``pack_choices`` unchanged."""
    cp_size = int(getattr(scope, "cp_size", 1) or 1)
    if (
        len(pack_choices) <= 1
        or use_varlen
        or (has_ulysses_cp and (cp_size <= 1 or heads % cp_size != 0 or kv_heads % cp_size != 0))
        or not causal
    ):
        return pack_choices

    is_fixed = (
        scope.batch_size is not None
        and scope.min_tokens is not None
        and scope.max_tokens is not None
        and scope.min_tokens == scope.max_tokens
        and scope.batch_size > 0
    )
    if is_fixed:
        local_seq = scope.min_tokens // scope.batch_size
        if local_seq <= 0:
            return pack_choices
        domain_pairs: list[tuple[int, int]] = [
            (int(scope.batch_size), int(local_seq) * cp_size if has_ulysses_cp else int(local_seq))
        ]
        if layer_uses_varlen and int(scope.batch_size) > 1:
            # A packed multi-row bin can also hit _is_single_dense_varlen with (1, min_tokens).
            domain_pairs.append((1, int(scope.min_tokens) * cp_size if has_ulysses_cp else int(scope.min_tokens)))
    else:
        if hints is None or hints.max_batch_size is None or hints.max_seq_len is None:
            return pack_choices
        max_bsz = int(hints.max_batch_size)
        max_seq = int(hints.max_seq_len)
        if max_bsz <= 0 or max_bsz > 32 or max_seq <= 0:
            return pack_choices
        if warmup_length == _FA4_QUERY_TILE_ROWS:
            hi = min(_FA4_QUERY_TILE_ROWS, max_seq)
            domain_seqlens = tuple(sorted({1, hi, *(x for x in (16, 32, 64, 96, 128) if 1 <= x <= hi)}))
        elif window is not None:
            lo = int(window) + 1
            if lo > max_seq:
                return pack_choices
            domain_seqlens = _sample_reachable_seqlens(lo, max_seq)
        else:
            lo = (_FA4_QUERY_TILE_ROWS + 1) if (scope.warm_short_rows and max_seq > _FA4_QUERY_TILE_ROWS) else 1
            domain_seqlens = _sample_reachable_seqlens(lo, max_seq)
        # hints.max_seq_len and window are already global sequence lengths (including under Ulysses CP).
        domain_pairs = [(bsz, eff_s) for bsz in range(1, max_bsz + 1) for eff_s in domain_seqlens]

    try:
        from flash_attn.cute import interface as fa4_iface  # noqa: PLC0415

        heuristic = getattr(fa4_iface, "_bwd_pack_gqa_heuristic", None)
        if not callable(heuristic):
            return pack_choices
        eff_heads = heads // cp_size if has_ulysses_cp else heads
        eff_kv_heads = kv_heads // cp_size if has_ulysses_cp else kv_heads
        sig = inspect.signature(heuristic)
        for param in sig.parameters.values():
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                return pack_choices
        verdict: bool | None = None
        for bsz, eff_seq in domain_pairs:
            known = {
                "batch_size": bsz,
                "seqlen_q": eff_seq,
                "seqlen_k": eff_seq,
                "seqlen": eff_seq,
                "num_heads": eff_heads,
                "nheads": eff_heads,
                "num_heads_kv": eff_kv_heads,
                "nheads_kv": eff_kv_heads,
                "head_dim": head_dim,
                "headdim": head_dim,
                "causal": causal,
            }
            call_kwargs: dict[str, object] = {}
            for pname, param in sig.parameters.items():
                if pname in known:
                    call_kwargs[pname] = known[pname]
                elif param.default is inspect.Parameter.empty:
                    return pack_choices
            choice = heuristic(**call_kwargs)
            if not isinstance(choice, bool):
                return pack_choices
            if verdict is None:
                verdict = choice
            elif verdict != choice:
                return pack_choices
        if verdict is not None:
            return ("1",) if verdict else ("0",)
    except Exception:
        return pack_choices
    return pack_choices


def warm_fa4_kernels(model: PreTrainedModel, *, dtype: torch.dtype, device: torch.device | None = None) -> None:
    """Rank-local and best-effort. A first-use JIT compile on one rank lets its peers race into the next collective, so
    the caller fences every rank around it and nothing here may gate a collective. A softcapped layer warms its dense
    call only, as a softcap stays off FA4's varlen kernels."""
    try:
        config = getattr(model, "config", None)
        if config is None:
            return
        if effective_attn_implementation(config) != "flash_attention_4":
            return

        # With and without the window, as a row no longer than it dispatches the windowless kernel. transformers' flash
        # path pads the value up to the query/key width, so the value width keys no kernel of its own.
        windows: dict[tuple[int, int, int, float | None], set[int | None]] = {}
        for call in attention_calls(model):
            windows.setdefault((call.heads, call.kv_heads, call.head_dim, call.softcap), {None}).add(call.window)
        if not windows:
            raise ValueError(f"{type(model).__name__} holds no attention module to read the kernel geometry from")
        if device is None:
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        hints = current_warmup_hints()
        max_seq_len = hints.max_seq_len
        longest_window = max(
            (w for ws in windows.values() for w in ws if w and (max_seq_len is None or max_seq_len > w)),
            default=0,
        )
        seq_len = max(WARMUP_MIN_SEQ_LEN, longest_window + _WARMUP_WINDOW_MARGIN)
        sinks = uses_gpt_oss_sinks(config)
        deterministic = flash_attention_deterministic()
        pack_choices = _fa4_bwd_pack_gqa_choices()
        scope = active_kernel_warmup_scope()
        dense_fn = flash_kernel("flash_attention_4", varlen=False)
        varlen_fn = flash_kernel("flash_attention_4") if scope.warm_varlen else None

        def _build_extra(varlen_len: int | None, kw: dict) -> dict:
            extra = dict(kw)
            if varlen_len is not None:
                cu_seqlens = torch.arange(0, 3 * varlen_len, varlen_len, device=device, dtype=torch.int32)
                extra |= {
                    "cu_seqlens_q": cu_seqlens,
                    "cu_seqlens_k": cu_seqlens,
                    "max_seqlen_q": varlen_len,
                    "max_seqlen_k": varlen_len,
                }
            return extra

        def _run_no_grad_unit(flash_fn, q_shape, kv_shape, *, causal, varlen_len, kw) -> None:
            q, k, v = (torch.zeros(*shape, device=device, dtype=dtype) for shape in (q_shape, kv_shape, kv_shape))
            # Inputs needing no gradient (no_grad, frozen layers, a reentrant checkpoint's first pass) key a forward
            # that writes no log-sum-exp; kept as its own unit so multi-rank rotation compiles it concurrently with bwd.
            with torch.no_grad():
                flash_fn(
                    q,
                    k,
                    v,
                    softmax_scale=q_shape[-1] ** -0.5,
                    causal=causal,
                    deterministic=deterministic,
                    **_build_extra(varlen_len, kw),
                )

        def _run_fwd_lse_unit(flash_fn, q_shape, kv_shape, *, causal, varlen_len, kw) -> None:
            q, k, v = (
                torch.zeros(*shape, device=device, dtype=dtype, requires_grad=True)
                for shape in (q_shape, kv_shape, kv_shape)
            )
            # Compile the unique forward-with-LSE kernel once in Phase 1 so multiple bwd units (pack_gqa=0/1,
            # length=seq_len/128) do not race to compile the same forward kernel across sibling ranks in Phase 2.
            flash_fn(
                q,
                k,
                v,
                softmax_scale=q_shape[-1] ** -0.5,
                causal=causal,
                deterministic=deterministic,
                **_build_extra(varlen_len, kw),
            )

        def _run_unit(flash_fn, q_shape, kv_shape, *, causal, varlen_len, choice, kw) -> None:
            q, k, v = (
                torch.zeros(*shape, device=device, dtype=dtype, requires_grad=True)
                for shape in (q_shape, kv_shape, kv_shape)
            )
            with env_pinned(FA4_BWD_PACK_GQA_ENV, choice):
                out = flash_fn(
                    q,
                    k,
                    v,
                    softmax_scale=q_shape[-1] ** -0.5,
                    causal=causal,
                    deterministic=deterministic,
                    **_build_extra(varlen_len, kw),
                )
                (out[0] if isinstance(out, tuple) else out).sum().backward()

        warm_no_grad_enabled = (hints.needs_no_grad is not False) or has_routed_experts(getattr(model, "config", None))
        has_ulysses_cp = (hints.is_cp_mode is True) or any(
            type(m).__name__.endswith("UlyssesAttention") for m in model.modules()
        )
        fwd_units: list[tuple[str, functools.partial]] = []
        bwd_units: list[tuple[str, functools.partial]] = []
        seen_fwd_keys: set[str] = set()

        def _add_fwd_unit(key: str, fn: functools.partial, weight: int) -> None:
            if key in seen_fwd_keys:
                return
            seen_fwd_keys.add(key)
            fn._halo_warmup_weight = weight  # type: ignore[attr-defined]
            fwd_units.append((key, fn))

        def _add_bwd_unit(key: str, fn: functools.partial, weight: int) -> None:
            fn._halo_warmup_weight = weight  # type: ignore[attr-defined]
            bwd_units.append((key, fn))

        def _enqueue_rows(heads, kv_heads, head_dim, *, varlen=True, causal=True, window=None, **kw) -> int:
            """Queue Phase-1 unique forward units and Phase-2 backward units; returns the variant count."""
            # Only a frozen learnable sink goes through FA4's sink path (which rejects pack_gqa); a trainable sink
            # calls _with_sink_grad, which strips learnable_sink and runs sink-less FA4 with pack_gqa enabled.
            sink = kw.get("learnable_sink")
            has_frozen_sink = sink is not None and not sink.requires_grad
            use_varlen = varlen and scope.warm_varlen and varlen_fn is not None
            packable = _fa4_bwd_packable(heads, kv_heads, head_dim, has_sink=has_frozen_sink)
            # Any sequence of <= 128 tokens has seq_len <= window whenever window >= 128, so FA4 strips window_size
            # and dispatches the windowless single-block kernel instead; warming length=128 with that window is dead.
            lengths = (
                (seq_len,)
                if (not scope.warm_short_rows or (window is not None and window >= _FA4_QUERY_TILE_ROWS))
                else (seq_len, _FA4_QUERY_TILE_ROWS)
            )
            softcap_key = kw.get("softcap")
            sink_key = None if sink is None else bool(sink.requires_grad)
            varlen_choices = pack_choices if packable else (pack_choices[0],)
            calls = 0
            for length in lengths:
                dense_choices = (
                    _resolve_fixed_shape_pack_gqa_choices(
                        pack_choices,
                        heads=heads,
                        kv_heads=kv_heads,
                        head_dim=head_dim,
                        causal=causal,
                        use_varlen=False,
                        has_ulysses_cp=has_ulysses_cp,
                        scope=scope,
                        hints=hints,
                        window=window,
                        warmup_length=length,
                        layer_uses_varlen=use_varlen,
                    )
                    if packable
                    else (pack_choices[0],)
                )
                # Only FA4 backward specializes on length <= 128; forward (ng and lse) compiles once at seq_len.
                if length == seq_len:
                    if warm_no_grad_enabled:
                        _add_fwd_unit(
                            f"dense:ng:{heads}:{kv_heads}:{head_dim}:{causal}:{window}:{softcap_key}:{sink_key}:{dtype}:{deterministic}",
                            functools.partial(
                                _run_no_grad_unit,
                                dense_fn,
                                (1, length, heads, head_dim),
                                (1, length, kv_heads, head_dim),
                                causal=causal,
                                varlen_len=None,
                                kw=kw,
                            ),
                            weight=6 if window is not None else 5,
                        )
                    _add_fwd_unit(
                        f"dense:fwd:{heads}:{kv_heads}:{head_dim}:{causal}:{window}:{softcap_key}:{sink_key}:{dtype}:{deterministic}",
                        functools.partial(
                            _run_fwd_lse_unit,
                            dense_fn,
                            (1, length, heads, head_dim),
                            (1, length, kv_heads, head_dim),
                            causal=causal,
                            varlen_len=None,
                            kw=kw,
                        ),
                        weight=7 if window is not None else 6,
                    )
                for choice in dense_choices:
                    _add_bwd_unit(
                        f"dense:bwd:{heads}:{kv_heads}:{head_dim}:{length}:{causal}:{window}:{softcap_key}:{sink_key}:{choice}:{dtype}:{deterministic}",
                        functools.partial(
                            _run_unit,
                            dense_fn,
                            (1, length, heads, head_dim),
                            (1, length, kv_heads, head_dim),
                            causal=causal,
                            varlen_len=None,
                            choice=choice,
                            kw=kw,
                        ),
                        weight=(9 if window is not None else 8) if length == seq_len else 6,
                    )
                calls += 1
                if use_varlen:
                    if length == seq_len:
                        if warm_no_grad_enabled:
                            _add_fwd_unit(
                                f"varlen:ng:{heads}:{kv_heads}:{head_dim}:{causal}:{window}:{softcap_key}:{sink_key}:{dtype}:{deterministic}",
                                functools.partial(
                                    _run_no_grad_unit,
                                    varlen_fn,
                                    (2 * length, heads, head_dim),
                                    (2 * length, kv_heads, head_dim),
                                    causal=causal,
                                    varlen_len=length,
                                    kw=kw,
                                ),
                                weight=8 if window is not None else 7,
                            )
                        _add_fwd_unit(
                            f"varlen:fwd:{heads}:{kv_heads}:{head_dim}:{causal}:{window}:{softcap_key}:{sink_key}:{dtype}:{deterministic}",
                            functools.partial(
                                _run_fwd_lse_unit,
                                varlen_fn,
                                (2 * length, heads, head_dim),
                                (2 * length, kv_heads, head_dim),
                                causal=causal,
                                varlen_len=length,
                                kw=kw,
                            ),
                            weight=9 if window is not None else 8,
                        )
                    for choice in varlen_choices:
                        _add_bwd_unit(
                            f"varlen:bwd:{heads}:{kv_heads}:{head_dim}:{length}:{causal}:{window}:{softcap_key}:{sink_key}:{choice}:{dtype}:{deterministic}",
                            functools.partial(
                                _run_unit,
                                varlen_fn,
                                (2 * length, heads, head_dim),
                                (2 * length, kv_heads, head_dim),
                                causal=causal,
                                varlen_len=length,
                                choice=choice,
                                kw=kw,
                            ),
                            weight=(10 if window is not None else 9) if length == seq_len else 7,
                        )
                    calls += 1
            return calls

        # Geometry x sink x full/sliding x length x dense/varlen; a missed variant compiles mid-run. A sinks model calls
        # FA4 with its frozen sink, sink-less under a trained sink's rescale (whose backward takes the LSE's gradient),
        # and sink-less under Ulysses: no sink, a frozen one and a trained one. Ulysses CP refuses packed rows and never
        # calls varlen FA4.
        allow_varlen = (hints.needs_varlen is not False) and not has_ulysses_cp
        sink_grads = (None, False, True) if sinks else (None,)
        variants = 0
        for (heads, kv_heads, head_dim, softcap), layer_windows in sorted(windows.items(), key=str):
            for sink_grad in sink_grads:
                layer_kwargs = {"softcap": softcap} if softcap else {}
                if sink_grad is not None:
                    layer_kwargs["learnable_sink"] = torch.zeros(
                        heads, device=device, dtype=dtype, requires_grad=sink_grad
                    )
                for window in sorted(layer_windows, key=lambda w: w or 0):
                    if window is not None and max_seq_len is not None and max_seq_len <= window:
                        continue
                    kwargs = {**layer_kwargs, **({"window_size": (window - 1, window - 1)} if window else {})}
                    variants += _enqueue_rows(
                        heads,
                        kv_heads,
                        head_dim,
                        varlen=(not softcap) and allow_varlen,
                        window=window,
                        **kwargs,
                    )
        # One image reaches the dense call and several the varlen one, each image alone; skip families whose image
        # rows are refused and runs scoped to text-only inputs, as their non-causal vision/audio towers never run.
        family_spec = find_moe_family_spec_for_config(config)
        if (
            scope.warm_non_causal
            and hints.has_images is not False
            and (family_spec is None or family_spec.image_rows_refusal is None)
        ):
            for heads, head_dim in sorted(non_causal_attention_calls(model, "flash_attention_4")):
                variants += _enqueue_rows(heads, heads, head_dim, causal=False)
        run_coordinated_warmup_units(fwd_units, cache_dir_env="FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", lock_prefix="fa4")
        run_coordinated_warmup_units(bwd_units, cache_dir_env="FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", lock_prefix="fa4")
        torch.cuda.synchronize()
        if is_global_main_process():
            logger.info(
                f"FA4 kernel warmup done ((heads, kv_heads, head_dim, softcap)={sorted(windows, key=str)}, dtype={dtype}, "
                f"sliding_window={longest_window or None}, sinks={sinks}, deterministic={deterministic}, "
                f"bwd_pack_gqa={pack_choices}, variants={variants})"
            )
    except Exception as e:
        # On every rank, as the skip is rank-local and a rank without the warm-up desyncs later.
        logger.warning(f"FA4 kernel warmup skipped (non-fatal): {type(e).__name__}: {e}")
