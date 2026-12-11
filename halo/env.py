"""Readers for the toolkit's env knobs (``HALO_``/``DIST_``/``VLLM_``/``SGLANG_``/``NVLINK_``); launcher, HF and OS
variables are read raw at their owner. Also the scoped pin of a variable a library reads at each call. The body is
stdlib-only, but importing it runs ``halo/__init__.py``."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import TypeGuard, overload

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

DEFAULT_NCCL_TIMEOUT_MINUTES = 30
# Past this fraction of the NCCL watchdog, a rollout straggler leaves the cancelled rank too little margin to unwind.
WATCHDOG_WARN_FRACTION = 0.8
# Hours, not minutes: store waits outlast one rank's download or packing, not a collective.
DEFAULT_STORE_TIMEOUT_HOURS = 4
# NFS's default ``acdirmax``: a cached negative lookup can hide a peer's new file this long.
DEFAULT_FS_PROBE_TIMEOUT_SECONDS = 60

# Per name, as some flags are read on every call.
_warned_flags: set[str] = set()
_orig_environ = os.environ
_environ_data = getattr(os.environ, "_data", None)
if not isinstance(_environ_data, dict):
    _environ_data = None
_encode_env_key = getattr(os.environ, "encodekey", os.fsencode)
_decode_env_val = getattr(os.environ, "decodevalue", os.fsdecode)
_flag_encoded_keys: dict[str, bytes | str] = {}
_flag_cache: dict[tuple[str, bool], tuple[bytes | str | None, bool]] = {}


def _is_set(raw: str | None) -> TypeGuard[str]:
    """Absent and blank both read as unset: compose's ``${HALO_FOO:-}`` and a blank ``--env-file`` line export the name
    empty."""
    return raw is not None and bool(raw.strip())


def parse_flag(raw: str) -> bool | None:
    """Boolean spelling, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, any other value → None."""
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return None


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean env var, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, unset → ``default``. Any other
    value warns once per name and falls back to ``default``, so a typo cannot flip a default-on knob off."""
    if _environ_data is not None and os.environ is _orig_environ:
        key_b = _flag_encoded_keys.get(name)
        if key_b is None:
            key_b = _encode_env_key(name)
            _flag_encoded_keys[name] = key_b
        raw_b = _environ_data.get(key_b)
        cache_key = (name, default)
        cached = _flag_cache.get(cache_key)
        if cached is not None and cached[0] == raw_b:
            return cached[1]
        if raw_b is None:
            val = default
        elif raw_b in (b"1", "1"):
            val = True
        elif raw_b in (b"0", "0"):
            val = False
        else:
            raw = _decode_env_val(raw_b) if isinstance(raw_b, bytes) else raw_b
            if not _is_set(raw):
                val = default
            else:
                parsed = parse_flag(raw)
                if parsed is not None:
                    val = parsed
                else:
                    if name not in _warned_flags:
                        _warned_flags.add(name)
                        logger.warning(
                            f"Ignoring invalid {name}={raw!r} (expected 1/true/yes/on or 0/false/no/off); using {default}."
                        )
                    return default
        _flag_cache[cache_key] = (raw_b, val)
        return val
    raw = os.environ.get(name)
    if raw is None:
        return default
    if raw == "1":
        return True
    if raw == "0":
        return False
    if not _is_set(raw):
        return default
    value = parse_flag(raw)
    if value is not None:
        return value
    if name not in _warned_flags:
        _warned_flags.add(name)
        logger.warning(f"Ignoring invalid {name}={raw!r} (expected 1/true/yes/on or 0/false/no/off); using {default}.")
    return default


@overload
def env_int(name: str, default: int) -> int: ...
@overload
def env_int(name: str, default: None) -> int | None: ...
def env_int(name: str, default: int | None) -> int | None:
    """Integer env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected an integer); using {default}.")
    return default


@overload
def env_float(name: str, default: float) -> float: ...
@overload
def env_float(name: str, default: None) -> float | None: ...
def env_float(name: str, default: float | None) -> float | None:
    """Float env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return float(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected a number); using {default}.")
    return default


def env_positive_int(name: str, default: int) -> int:
    """Integer env var that must be >= 1 (a ``0`` timeout would expire at once); else warns and falls back."""
    value = env_int(name, default)
    if value < 1:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive integer); using {default}.")
        return default
    return value


def env_non_negative_int(name: str, default: int) -> int:
    """Integer env var whose ``0`` means auto or off; a negative warns and falls back, as it would read as truthy."""
    value = env_int(name, default)
    if value < 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a non-negative integer); using {default}.")
        return default
    return value


def env_positive_float(name: str, default: float) -> float:
    """Float env var that must be positive; else warns and falls back."""
    value = env_float(name, default)
    if value <= 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive number); using {default}.")
        return default
    return value


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def uses_ep_bucketed_router_sync() -> bool:
    """Whether single-group EP defers router and replicated-EP gradients to the trainer's bucketed post-backward sweep."""
    return env_flag("HALO_EP_BUCKETED_ROUTER_SYNC", True)


def uses_ep_fused_wire_pad() -> bool:
    """Whether EP permute/unpermute kernels emit zero-padded DeepEP wire buffers in place to skip R-side pad copies."""
    return env_flag("HALO_EP_FUSED_WIRE_PAD", True)


def uses_ep_skip_combine_replay_cache() -> bool:
    """Whether reentrant gradient checkpointing skips retaining ``combine`` outputs on pure-residual EP families."""
    return env_flag("HALO_EP_SKIP_COMBINE_REPLAY_CACHE", False)


def uses_ep_slice_mm() -> bool:
    """Whether small-local-expert grouped GEMMs dispatch contiguous per-expert ``torch.mm`` slices when ``recv_counts``
    is known on host."""
    return env_flag("HALO_EP_SLICE_MM", True)


def uses_ep_async_dw() -> bool:
    """Whether plain bf16 leaf expert weight gradients and parallel dense MLP branches overlap with DeepEP on a shared
    side CUDA stream."""
    return env_flag("HALO_EP_ASYNC_DW", True)


def uses_fused_moe_routing() -> bool:
    """Whether single-group ``EPGroupLimitedMoELayerBase`` routing uses the fused Triton kernel on CUDA."""
    return env_flag("HALO_FUSED_MOE_ROUTING", True)


def uses_gemma4_fused_layer() -> bool:
    """Whether Gemma 4 decoder layers fuse the shared-residual RMSNorms on long batches."""
    return env_flag("HALO_FUSED_GEMMA4_LAYER", True)


def uses_gemma4_fused_gate_up() -> bool:
    """Whether Gemma 4 dense MLPs concatenate ``gate_proj`` and ``up_proj`` weights into one GEMM + packed GLU."""
    return env_flag("HALO_GEMMA4_FUSED_GATE_UP", True)


def uses_gemma4_fused_qkv_sep() -> bool:
    """Whether Gemma 4 attention fuses QKV/QK RMSNorm + RoPE over separate FSDP2 projection outputs."""
    return env_flag("HALO_GEMMA4_FUSED_QKV_SEP", True)


def uses_gptoss_fused_aux_loss() -> bool:
    """Whether GptOss Switch-Transformer aux loss uses the 1-pass multi-layer Triton kernel on CUDA."""
    return env_flag("HALO_GPTOSS_FUSED_AUX_LOSS", True)


def uses_gptoss_fused_router() -> bool:
    """Whether ``GptOssTopKRouter`` fuses ``topk`` + ``softmax`` in the 1-warp Triton kernel on CUDA."""
    return env_flag("HALO_GPTOSS_FUSED_ROUTER", True)


def uses_gptoss_residual_norm() -> bool:
    """Whether ``GptOssDecoderLayer`` fuses ``residual + attn_out`` with ``post_attention_layernorm`` on CUDA."""
    return env_flag("HALO_GPTOSS_RESIDUAL_NORM", True)


def uses_fsdp_forward_prefetch() -> bool:
    """Whether FSDP2 chains consecutive non-looped trunk shard units with depth-1 forward prefetch."""
    return env_flag("HALO_FSDP_FORWARD_PREFETCH", True)


def uses_fsdp_shard_frozen() -> bool:
    """Whether ZeRO-2 (``fsdp_reshard_after_forward=False``) shards large frozen non-EP modules (non-tied
    ``embed_tokens`` and per-layer LoRA ``base_layer`` groups) with lockstep resharding."""
    return env_flag("HALO_FSDP_SHARD_FROZEN", True)


def uses_direct_flash_replay() -> bool:
    """Whether reentrant gradient checkpointing caches Pass-1 direct FlashAttention / wide-head tiled attention
    outputs and LSE to skip Pass-2 forward recompute on long sequences."""
    return env_flag("HALO_DIRECT_FLASH_REPLAY", True)


def uses_mamba2_replay() -> bool:
    """Whether reentrant gradient checkpointing caches Pass-1 Mamba-2 core intermediates to skip Pass-2
    conv1d + 5-stage SSD + grouped gated RMSNorm forward recompute."""
    return env_flag("HALO_MAMBA2_REPLAY", True)


def uses_numa_affinity() -> bool:
    """Whether each rank binds its process CPU affinity to its bound CUDA device's local NUMA node at startup."""
    return env_flag("HALO_NUMA_AFFINITY", True)


def uses_synchronized_gc() -> bool:
    """Whether multi-rank training freezes long-lived Python objects and runs cyclic GC in lockstep across ranks."""
    return env_flag("HALO_SYNC_GC", True)


def uses_adaptive_checkpointing() -> bool:
    """Whether CUDA training runs with gradient checkpointing measure one step and relax checkpointing on layers that
    fit safely within spare device memory."""
    return env_flag("HALO_ADAPTIVE_CHECKPOINT", True)


def watchdog_bounded_seconds() -> float:
    """Longest a rank may block in one rollout call, since every peer waits at the next collective."""
    return nccl_timeout().total_seconds() * WATCHDOG_WARN_FRACTION


def store_timeout() -> timedelta:
    return timedelta(hours=env_positive_int("DIST_STORE_TIMEOUT_HOURS", DEFAULT_STORE_TIMEOUT_HOURS))


def fs_probe_timeout() -> timedelta:
    """How long a shared-storage rank polls for the filesystem probe's sentinel: at least the attribute-cache bound."""
    return timedelta(seconds=env_positive_int("DIST_FS_PROBE_TIMEOUT_SECONDS", DEFAULT_FS_PROBE_TIMEOUT_SECONDS))


@overload
def env_str(name: str, default: str) -> str: ...
@overload
def env_str(name: str, default: None = None) -> str | None: ...
def env_str(name: str, default: str | None = None) -> str | None:
    """As ``os.environ.get``: an empty value is returned; write ``env_str(name) or default`` to treat it as unset."""
    raw = os.environ.get(name)
    return default if raw is None else raw


@contextmanager
def env_pinned(name: str, value: str) -> Iterator[None]:
    """``name`` set to ``value`` for the scope, then restored, or removed if it was unset."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


# Toolkit scratch only (HF caches follow HF_HOME); ``or`` stops an exported-empty value resolving against the cwd.
HALO_DATA_ROOT = env_str("HALO_DATA_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "halo")


def data_path(*parts: str) -> str:
    return os.path.join(HALO_DATA_ROOT, *parts)


def torch_trace_dir() -> str:
    """Read at call time so a patched ``HALO_DATA_ROOT`` applies."""
    return data_path("profiling", "torch")


def is_accelerate_fsdp_launch() -> bool:
    return env_flag("ACCELERATE_USE_FSDP")


def is_accelerate_launch() -> bool:
    """``accelerate launch`` sets ``ACCELERATE_MIXED_PRECISION`` for every config; torchrun never does."""
    return env_str("ACCELERATE_MIXED_PRECISION") is not None or is_accelerate_fsdp_launch()


def has_accelerate_env() -> bool:
    """Whether any ``ACCELERATE_*`` launch variable is set in the process environment."""
    return any(key.startswith("ACCELERATE_") for key in os.environ)
