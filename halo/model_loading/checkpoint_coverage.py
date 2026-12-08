"""Checkpoint-coverage gate: refuse a load that leaves live weights randomly initialized. ``from_pretrained`` reports
re-initialized keys only through the transformers logger, which ``configure_training_run`` silences off the logging
rank."""

from __future__ import annotations

import copy
import logging
import math
import os
import re
import threading
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, contextmanager, suppress

import torch
import torch.nn as nn
from accelerate import init_empty_weights
from transformers import AutoConfig, GenerationConfig, PreTrainedModel
from transformers.distributed.parallel_utils import ALL_PARALLEL_STYLES, _get_parameter_plan
from transformers.distributed.tensor_parallel import TensorParallelLayer
from transformers.models.auto.auto_factory import _BaseAutoModelClass
from transformers.utils import CONFIG_NAME

from halo.checkpoint.format import ADAPTER_CONFIG_FILE, index_declares_ep_shards
from halo.checkpoint.reading import (
    SAFETENSORS_DTYPES,
    PinnedH2DTransfer,
    SafetensorsHeader,
    advise_hugepage,
    advise_willneed,
    has_libc_pread,
    parse_safetensors_header,
    pread_into_buffer,
    read_checkpoint_index,
    resolve_cached_sharded_dir,
)
from halo.env import env_flag, env_pinned
from halo.hardware import available_cpu_count
from halo.model_loading.dtype import DTYPE_BY_NAME
from halo.model_loading.remote_code import reject_untieable_list_ties
from halo.models.attention.selection import resolve_build_attn_implementation
from halo.models.introspection.config_access import drop_toolkit_stamps, has_quantization_config
from halo.models.introspection.param_roles import fp32_pin_matches
from halo.models.upstream.conversion_overrides import verify_conversion_overrides_intact
from halo.runtime.ranks import get_local_rank, get_local_world_size

logger = logging.getLogger(__name__)

ALLOW_MISSING_CHECKPOINT_KEYS_ENV = "HALO_ALLOW_MISSING_CHECKPOINT_KEYS"
# accelerate's switch under an FSDP launch for materializing weights on each node's local rank 0 only; transformers
# reads it inside ``from_pretrained``.
_FSDP_CPU_RAM_EFFICIENT_LOADING = "FSDP_CPU_RAM_EFFICIENT_LOADING"
_DEFAULT_ADVISE_WILLNEED = advise_willneed


def unexpected_missing_keys(
    model: nn.Module, missing_keys: Iterable[str], *, excuse_task_head: bool = True
) -> list[str]:
    """The ``missing_keys`` that cannot be legitimate. Excused, off the model: a tie, a task head outside
    ``base_model_prefix`` (unless ``excuse_task_head=False``, for a caller consuming a head it cannot train), and
    ``_keys_to_ignore_on_load_missing``."""
    missing = set(missing_keys)
    if not missing:
        return []

    # keep_vars so a tie is the same object under both names: ``state_dict()`` detaches, which would
    # hide the sharing and report a tied shadow as an absence.
    state = model.state_dict(keep_vars=True)
    loaded_tensor_ids = {id(tensor) for key, tensor in state.items() if key not in missing}
    prefix = getattr(model, "base_model_prefix", "")
    backbone_prefix = f"{prefix}." if prefix and hasattr(model, prefix) else ""
    # The instance attribute: ``post_init`` unions the children's into it, which a composite's own class never lists.
    declared_ignores = tuple(getattr(model, "_keys_to_ignore_on_load_missing", None) or ())

    unexpected: list[str] = []
    for key in sorted(missing):
        if key in state and id(state[key]) in loaded_tensor_ids:
            continue
        if any(re.search(pattern, key) for pattern in declared_ignores):
            continue
        if excuse_task_head and backbone_prefix and not key.startswith(backbone_prefix):
            continue
        unexpected.append(key)
    return unexpected


def verify_checkpoint_coverage(
    model: nn.Module, missing_keys: Iterable[str], *, source: str, excuse_task_head: bool = True
) -> None:
    """Raise when ``missing_keys`` holds an absence not legitimate; ``source`` names the checkpoint or caller."""
    unexpected = unexpected_missing_keys(model, missing_keys, excuse_task_head=excuse_task_head)
    if not unexpected:
        return

    detail = (
        f"{source}: {len(unexpected)} tensor(s) of {type(model).__name__} are absent from the "
        f"checkpoint and were randomly initialized. First few: {unexpected[:8]}"
    )
    if env_flag(ALLOW_MISSING_CHECKPOINT_KEYS_ENV):
        logger.warning(f"{ALLOW_MISSING_CHECKPOINT_KEYS_ENV} is set — accepting random weights. {detail}")
        return
    excused = (
        "A task head the architecture adds on top of a base checkpoint is excused automatically; "
        if excuse_task_head
        else "This caller consumes the task head rather than training it, so its absence is not excused; "
    )
    raise RuntimeError(
        f"{detail}. Whatever runs next would use random weights for these, with no other symptom "
        f"than results that look plausible. The usual cause is a truncated, partially uploaded or "
        f"wrong-architecture checkpoint directory. {excused}set "
        f"{ALLOW_MISSING_CHECKPOINT_KEYS_ENV}=1 to accept these absences deliberately."
    )


@contextmanager
def full_weights_on_every_rank() -> Iterator[None]:
    """Turn ``FSDP_CPU_RAM_EFFICIENT_LOADING`` off for the scope. Under an accelerate FSDP launch transformers loads
    the checkpoint's tensors on every rank, but leaves a key the checkpoint lacks (a task head on a base checkpoint) on
    the meta device off each node's local rank 0 and marks it initialized; only a broadcast from rank 0 would fill
    it."""
    with env_pinned(_FSDP_CPU_RAM_EFFICIENT_LOADING, "false"):
        yield


def reject_adapter_directory(model_name_or_path: str) -> None:
    """Refuse a local directory holding a PEFT adapter: transformers applies it to the model beside it, else to the
    base it names, and returns only the adapter load's report, so the coverage gate would pass every base tensor the
    checkpoint lacks."""
    if not os.path.isfile(os.path.join(model_name_or_path, ADAPTER_CONFIG_FILE)):
        return
    if not os.path.isfile(os.path.join(model_name_or_path, CONFIG_NAME)):
        raise ValueError(
            f"{model_name_or_path} holds a PEFT adapter and no {CONFIG_NAME}, so there is no model to load from it. "
            f"Load it onto its base with PeftModel.from_pretrained(base, path), or merge it first with "
            f"scripts/after_training/merge_peft_adapters.py."
        )
    raise ValueError(
        f"{model_name_or_path} holds a PEFT adapter ({ADAPTER_CONFIG_FILE}) beside a model's {CONFIG_NAME}: "
        f"transformers would apply the adapter to those weights and report only the adapter's loading info, so a base "
        f"tensor the checkpoint lacks would load as random init without an error. Move the adapter files to a "
        f"directory of their own, from which scripts/after_training/merge_peft_adapters.py folds them into this "
        f"checkpoint."
    )


_FAST_CPU_LOAD_ALLOWED_KWARGS = frozenset(
    {
        "config",
        "dtype",
        "torch_dtype",
        "attn_implementation",
        "trust_remote_code",
        "revision",
        "local_files_only",
        "device_map",
        "distributed_config",
        "low_cpu_mem_usage",
    }
)
# Verified HF-native TP styles whose exact Shard(0)/Shard(1)/Replicate/plain layouts can be streamed straight from
# safetensors without allocating full unsharded weights; any other style falls back to stock ``from_pretrained``.
_FAST_TP_SUPPORTED_STYLES = frozenset(
    {
        "colwise",
        "colwise_gather_output",
        "rowwise",
        "rowwise_split_input",
        "embedding_rowwise",
        "replicate",
        "replicated_with_grad_allreduce",
    }
)
_PLAIN_TP_SPEC = ("plain", None, None)
_MAX_CPU_PREAD_WORKERS = 16
_CPU_STRIPE_MIN_BYTES = 64 * 2**20
# Captured at import time so monkeypatches on PreTrainedModel / AutoModel.from_pretrained always bypass the fast path;
# compare ``__code__`` because transformers' ``auto_class_update`` clones ``_BaseAutoModelClass.from_pretrained`` via
# ``copy_func`` per concrete Auto class while keeping the same code object.
_STOCK_PRETRAINED_FROM_PRETRAINED_CODE = PreTrainedModel.from_pretrained.__func__.__code__
_STOCK_AUTO_FROM_PRETRAINED_CODE = _BaseAutoModelClass.from_pretrained.__func__.__code__


def _is_stock_from_pretrained(model_class) -> bool:
    """True when ``model_class.from_pretrained`` is stock transformers (not a test stub or custom override)."""
    fn = getattr(model_class, "from_pretrained", None)
    code = getattr(getattr(fn, "__func__", None), "__code__", None)
    if code is _STOCK_PRETRAINED_FROM_PRETRAINED_CODE:
        return True
    return (
        isinstance(model_class, type)
        and issubclass(model_class, _BaseAutoModelClass)
        and code is _STOCK_AUTO_FROM_PRETRAINED_CODE
    )


def _coerce_torch_dtype(value) -> torch.dtype | None:
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        resolved = DTYPE_BY_NAME.get(value) or getattr(torch, value, None)
        if isinstance(resolved, torch.dtype):
            return resolved
    return None


def _resolve_fast_cpu_load_dtype(raw_dtype, config) -> torch.dtype | None:
    """Match stock ``from_pretrained`` dtype semantics: unset -> default dtype, ``"auto"`` -> config dtype."""
    if raw_dtype is None:
        return torch.get_default_dtype()
    if raw_dtype == "auto":
        cfg_dt = getattr(config, "dtype", None)
        if cfg_dt is None:
            cfg_dt = getattr(config, "torch_dtype", None)
        return _coerce_torch_dtype(cfg_dt)
    return _coerce_torch_dtype(raw_dtype)


def _resolve_single_device_map(device_map) -> tuple[torch.device, dict | None] | None:
    """Resolve ``device_map`` to ``(target_device, hf_device_map)`` when it targets a single CPU or CUDA device;
    returns ``None`` for multi-device / ``"auto"`` / unsupported maps so stock ``from_pretrained`` handles them."""
    if device_map is None:
        return torch.device("cpu"), None
    if device_map == "cpu" or device_map == torch.device("cpu"):
        return torch.device("cpu"), {"": "cpu"}
    if isinstance(device_map, dict):
        if list(device_map.keys()) != [""]:
            return None
        val = device_map[""]
        if val == "cpu" or val == torch.device("cpu"):
            return torch.device("cpu"), {"": "cpu"}
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return torch.device(f"cuda:{val}"), {"": val}
        if isinstance(val, str) and val.startswith("cuda"):
            try:
                dev = torch.device(val)
            except (RuntimeError, ValueError):
                return None
            return (dev, {"": val}) if dev.type == "cuda" else None
        if isinstance(val, torch.device) and val.type == "cuda":
            return val, {"": val}
        return None
    if isinstance(device_map, str) and device_map.startswith("cuda"):
        try:
            dev = torch.device(device_map)
        except (RuntimeError, ValueError):
            return None
        return (dev, {"": device_map}) if dev.type == "cuda" else None
    if isinstance(device_map, torch.device) and device_map.type == "cuda":
        return device_map, {"": device_map}
    return None


def _lookup_tp_plan_style(name: str, tp_plan: dict[str, str], *, is_weight: bool) -> str | None:
    """Look up a module or parameter name in an expanded (concrete-index) or wildcard TP plan."""
    style = tp_plan.get(name)
    if style is not None:
        return style
    if is_weight and "." in name:
        style = tp_plan.get(name.rsplit(".", 1)[0])
        if style is not None:
            return style
    return _get_parameter_plan(name, tp_plan, is_weight=is_weight)


def _contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    stride = [1] * len(shape)
    for idx in range(len(shape) - 2, -1, -1):
        stride[idx] = stride[idx + 1] * shape[idx + 1]
    return tuple(stride)


def _resolve_tp_style_spec(
    style_name: str,
    is_embedding: bool,
    param_name: str,
    tp_mesh,
    device: torch.device,
    cache: dict[tuple[str, bool, str], tuple[str, tuple | None, type | None] | None],
) -> tuple[str, tuple | None, type | None] | None:
    """Probe ``ALL_PARALLEL_STYLES[style_name].shard_param`` once on a tiny dummy module to derive the exact DTensor
    class and placement without importing ``torch.distributed`` or hardcoding placement tables."""
    key = (style_name, is_embedding, param_name)
    if key in cache:
        return cache[key]
    style = ALL_PARALLEL_STYLES.get(style_name)
    if style is None or style_name not in _FAST_TP_SUPPORTED_STYLES:
        cache[key] = None
        return None
    if type(style).shard_param is TensorParallelLayer.shard_param:
        cache[key] = _PLAIN_TP_SPEC
        return _PLAIN_TP_SPEC
    tp_size = tp_mesh.size()
    # Construct under init_empty_weights and assign uninitialized storage so probing never perturbs global RNG.
    with init_empty_weights(include_buffers=False):
        dummy: nn.Module = nn.Embedding(tp_size, tp_size) if is_embedding else nn.Linear(tp_size, tp_size, bias=True)
    if param_name not in dummy._parameters:
        cache[key] = None
        return None
    for pname, meta_p in list(dummy._parameters.items()):
        if meta_p is not None:
            dummy._parameters[pname] = nn.Parameter(
                torch.empty(meta_p.shape, dtype=meta_p.dtype, device=device), requires_grad=meta_p.requires_grad
            )
    try:
        style.shard_param(dummy, param_name, tp_mesh)
    except Exception:
        cache[key] = None
        return None
    param = dummy._parameters[param_name]
    data = param.data
    if not (hasattr(data, "placements") and hasattr(data, "to_local")):
        cache[key] = _PLAIN_TP_SPEC
        return _PLAIN_TP_SPEC
    placements = data.placements
    dtensor_cls = type(data)
    if len(placements) != 1 or not hasattr(dtensor_cls, "from_local"):
        cache[key] = None
        return None
    p0 = placements[0]
    result: tuple[str, tuple | None, type | None] | None
    if p0.is_replicate():
        result = ("replicate", placements, dtensor_cls)
    elif type(p0).__name__ == "Shard" and p0.dim == 0:
        result = ("shard0", placements, dtensor_cls)
    elif type(p0).__name__ == "Shard" and p0.dim == 1:
        result = ("shard1", placements, dtensor_cls)
    else:
        result = None
    cache[key] = result
    return result


def _try_fast_sharded_cpu_load(model_class, model_name_or_path: str | None, kwargs: dict) -> PreTrainedModel | None:
    """Direct multi-threaded ``libc.pread`` safetensors loader for complete local sharded checkpoints on CPU, a
    single CUDA device, or HF-native TP (``distributed_config`` with ``tp_plan='auto'``). Uses quad-buffered 64 MiB
    pinned DMA + rank-rotated shards + async ``advise_willneed`` and reads only each rank's ``Shard(0)``/``Shard(1)``
    slices under TP. Returns ``None`` on any non-trivial case so :func:`from_pretrained_verified` falls back seamlessly
    to ``model_class.from_pretrained``."""
    distributed_config = kwargs.get("distributed_config")
    if distributed_config is not None:
        if (
            kwargs.get("device_map") is not None
            or getattr(distributed_config, "tp_plan", None) != "auto"
            or (getattr(distributed_config, "tp_size", None) or 1) <= 1
            or getattr(distributed_config, "ep_plan", None) is not None
            or getattr(distributed_config, "fsdp_plan", None) is not None
            or "prepare_distribute_model" not in PreTrainedModel.__dict__
        ):
            return None
        resolved_dev: tuple[torch.device, dict | None] | None = (torch.device("cpu"), None)
    else:
        resolved_dev = _resolve_single_device_map(kwargs.get("device_map"))
    if (
        resolved_dev is None
        or not has_libc_pread()
        or not isinstance(model_name_or_path, str)
        or not _is_stock_from_pretrained(model_class)
        or not (kwargs.keys() <= _FAST_CPU_LOAD_ALLOWED_KWARGS)
        or kwargs.get("low_cpu_mem_usage") is False
    ):
        return None
    target_device, hf_device_map = resolved_dev
    if distributed_config is None and target_device.type == "cuda":
        if not torch.cuda.is_available():
            return None
        if target_device.index is None:
            target_device = torch.device("cuda", torch.cuda.current_device())
    local_dir = resolve_cached_sharded_dir(
        model_name_or_path,
        revision=kwargs.get("revision"),
        local_files_only=bool(kwargs.get("local_files_only", False)),
    )
    if local_dir is None:
        return None
    try:
        index = read_checkpoint_index(local_dir)
    except (OSError, ValueError):
        return None
    if index_declares_ep_shards(index):
        return None
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return None
    shard_names = sorted(set(weight_map.values()))
    if any(not os.path.isfile(os.path.join(local_dir, s)) for s in shard_names):
        return None

    config = kwargs.get("config")
    config_was_none = config is None
    if config is None:
        try:
            config = AutoConfig.from_pretrained(
                local_dir,
                trust_remote_code=bool(kwargs.get("trust_remote_code", False)),
                local_files_only=True,
            )
        except Exception:
            return None
        drop_toolkit_stamps(config)
    if getattr(config, "auto_map", None) or has_quantization_config(config):
        return None

    concrete_cls = model_class
    mapping = getattr(model_class, "_model_mapping", None)
    if mapping is not None:
        if type(config) not in mapping:
            return None
        concrete_cls = mapping[type(config)]
    if (
        not isinstance(concrete_cls, type)
        or not issubclass(concrete_cls, PreTrainedModel)
        or not _is_stock_from_pretrained(concrete_cls)
        or getattr(concrete_cls, "_checkpoint_conversion_mapping", None)
    ):
        return None

    tp_mesh = None
    full_device_mesh = None
    tp_size = 1
    tp_rank = 0
    if distributed_config is not None:
        try:
            distributed_config, prep_device, mesh_views = concrete_cls.prepare_distribute_model(
                distributed_config, None
            )
            tp_mesh = mesh_views.get_mesh("tp")
            try:
                full_device_mesh = mesh_views.get_mesh(("pp", "fsdp", "tp"))
            except Exception:
                full_device_mesh = tp_mesh
            tp_size = tp_mesh.size()
            tp_rank = tp_mesh.get_local_rank()
        except Exception:
            return None
        if tp_size <= 1:
            return None
        target_device = torch.device(prep_device)
        if target_device.type == "cuda":
            if not torch.cuda.is_available():
                return None
            if target_device.index is None:
                target_device = torch.device("cuda", torch.cuda.current_device())
        hf_device_map = None

    raw_dtype = kwargs.get("dtype", kwargs.get("torch_dtype"))
    load_dtype = _resolve_fast_cpu_load_dtype(raw_dtype, config)
    if load_dtype is None:
        return None
    build_kwargs: dict = {"dtype": load_dtype}
    if "attn_implementation" in kwargs and kwargs["attn_implementation"] is not None:
        build_kwargs["attn_implementation"] = resolve_build_attn_implementation(config, kwargs["attn_implementation"])
    try:
        with init_empty_weights(include_buffers=False):
            model = concrete_cls._from_config(copy.deepcopy(config), **build_kwargs)
        # ``init_empty_weights`` wraps ``register_parameter`` with ``param.to("meta")``, breaking meta-tensor identity
        # between tied weights (e.g. ``lm_head.weight`` / ``embed_tokens.weight``); re-tie on meta before checking keys.
        model.tie_weights()
    except Exception:
        return None

    state = model.state_dict(keep_vars=True)
    fp32_pins = set(fp32_pin_matches(state.keys(), model._get_dtype_plan(load_dtype)))
    for name in fp32_pins:
        tensor = state[name]
        if isinstance(tensor, nn.Parameter):
            tensor.data = tensor.data.to(torch.float32)
    aliases_by_id: dict[int, list[str]] = defaultdict(list)
    for key, tensor in state.items():
        aliases_by_id[id(tensor)].append(key)
    # Transformers 5 honors distinct saved weights even when ``tie_word_embeddings=True`` if both keys exist in
    # ``weight_map``; fall back to stock ``from_pretrained`` rather than tying them to one tensor.
    if any(sum(k in weight_map for k in aliases) > 1 for aliases in aliases_by_id.values()):
        return None
    covered_ids = {id(tensor) for key, tensor in state.items() if key in weight_map}
    if any(key not in weight_map and id(tensor) not in covered_ids for key, tensor in state.items()):
        return None

    tp_plan: dict[str, str] | None = None
    if tp_mesh is not None:
        try:
            resolved_tp_plan, ep_plan, fsdp_plan = model._resolve_parallel_plans(distributed_config)
        except Exception:
            return None
        if ep_plan or fsdp_plan or not isinstance(resolved_tp_plan, dict) or not resolved_tp_plan:
            return None
        if any(
            style not in _FAST_TP_SUPPORTED_STYLES or style not in ALL_PARALLEL_STYLES
            for style in resolved_tp_plan.values()
        ):
            return None
        tp_plan = resolved_tp_plan

    max_open_fds = 64
    headers = {}
    preopened_fds: dict[str, int] = {}
    preopen_cuda_fds = target_device.type == "cuda" and hasattr(os, "pread") and len(shard_names) <= max_open_fds

    def _open_and_parse_header(shard: str) -> tuple[int | None, SafetensorsHeader | None]:
        path = os.path.join(local_dir, shard)
        if preopen_cuda_fds:
            try:
                raw_fd = os.open(path, os.O_RDONLY)
            except OSError:
                return None, None
            hdr = parse_safetensors_header(path, fd=raw_fd)
            if hdr is None:
                with suppress(OSError):
                    os.close(raw_fd)
                return None, None
            return raw_fd, hdr
        return None, parse_safetensors_header(path)

    def _close_preopened_fds() -> None:
        for raw_fd in preopened_fds.values():
            with suppress(OSError):
                os.close(raw_fd)
        preopened_fds.clear()

    try:
        hdr_failed = False
        first_err: BaseException | None = None
        if len(shard_names) > 1:
            with ThreadPoolExecutor(max_workers=min(_MAX_CPU_PREAD_WORKERS, len(shard_names))) as hdr_pool:
                hdr_futs = [(shard, hdr_pool.submit(_open_and_parse_header, shard)) for shard in shard_names]
                for shard, fut in hdr_futs:
                    try:
                        raw_fd, hdr = fut.result()
                    except BaseException as exc:
                        if first_err is None:
                            first_err = exc
                        continue
                    if raw_fd is not None:
                        preopened_fds[shard] = raw_fd
                    if hdr is None:
                        hdr_failed = True
                    else:
                        headers[shard] = hdr
        else:
            for shard in shard_names:
                raw_fd, hdr = _open_and_parse_header(shard)
                if raw_fd is not None:
                    preopened_fds[shard] = raw_fd
                if hdr is None:
                    hdr_failed = True
                else:
                    headers[shard] = hdr
        if first_err is not None:
            raise first_err
        if hdr_failed:
            _close_preopened_fds()
            return None
    except BaseException:
        _close_preopened_fds()
        raise

    by_shard: dict[
        str,
        list[
            tuple[
                list[str],
                torch.dtype,
                torch.dtype,
                tuple[int, ...],
                int,
                int,
                bool,
                bool,
                tuple[str, tuple | None, type | None],
            ]
        ],
    ] = defaultdict(list)
    tp_style_cache: dict[tuple[str, bool, str], tuple[str, tuple | None, type | None] | None] = {}
    seen_ids: set[int] = set()
    plan_ok = True
    try:
        for key, tensor in state.items():
            if key not in weight_map or id(tensor) in seen_ids:
                continue
            shard = weight_map[key]
            entry = headers[shard].entries.get(key)
            if entry is None:
                plan_ok = False
                break
            dtype_name, shape, rel_start, rel_end = entry
            src_dtype = SAFETENSORS_DTYPES.get(dtype_name)
            if src_dtype is None or shape != tuple(tensor.shape):
                plan_ok = False
                break
            nbytes = rel_end - rel_start
            if rel_start < 0 or nbytes != tensor.numel() * src_dtype.itemsize:
                plan_ok = False
                break
            seen_ids.add(id(tensor))
            is_param = isinstance(tensor, nn.Parameter)
            aliases = aliases_by_id[id(tensor)]
            if is_param:
                target_dtype = tensor.dtype
            elif src_dtype.is_floating_point and any(alias in fp32_pins for alias in aliases):
                target_dtype = torch.float32
            else:
                target_dtype = src_dtype
            tp_spec: tuple[str, tuple | None, type | None] = _PLAIN_TP_SPEC
            if tp_plan is not None and tp_mesh is not None:
                resolved_spec: tuple[str, tuple | None, type | None] | None = None
                for alias_key in aliases:
                    style_name = _lookup_tp_plan_style(alias_key, tp_plan, is_weight=True)
                    if style_name is None:
                        alias_spec: tuple[str, tuple | None, type | None] | None = _PLAIN_TP_SPEC
                    elif not is_param:
                        plan_ok = False
                        break
                    else:
                        parent_path, _, pname = alias_key.rpartition(".")
                        parent_mod = model.get_submodule(parent_path) if parent_path else model
                        style_obj = ALL_PARALLEL_STYLES.get(style_name)
                        if style_obj is None:
                            plan_ok = False
                            break
                        if type(style_obj).shard_param is TensorParallelLayer.shard_param:
                            alias_spec = _PLAIN_TP_SPEC
                        elif not isinstance(parent_mod, (nn.Linear, nn.Embedding)):
                            plan_ok = False
                            break
                        else:
                            alias_spec = _resolve_tp_style_spec(
                                style_name,
                                isinstance(parent_mod, nn.Embedding),
                                pname,
                                tp_mesh,
                                target_device,
                                tp_style_cache,
                            )
                            if alias_spec is not None and alias_spec[0] in ("shard0", "shard1"):
                                expected_ndim = 2 if pname == "weight" else (1 if pname == "bias" else -1)
                                if len(shape) != expected_ndim:
                                    plan_ok = False
                                    break
                    if alias_spec is None:
                        plan_ok = False
                        break
                    if resolved_spec is None:
                        resolved_spec = alias_spec
                    elif (resolved_spec[0], resolved_spec[1]) != (alias_spec[0], alias_spec[1]):
                        plan_ok = False
                        break
                if not plan_ok:
                    break
                assert resolved_spec is not None
                tp_spec = resolved_spec
                if tp_spec[0] == "shard0" and (not shape or shape[0] % tp_size != 0):
                    plan_ok = False
                    break
                if tp_spec[0] == "shard1" and (len(shape) != 2 or shape[1] % tp_size != 0):
                    plan_ok = False
                    break
            by_shard[shard].append(
                (
                    aliases,
                    src_dtype,
                    target_dtype,
                    shape,
                    headers[shard].data_base + rel_start,
                    nbytes,
                    is_param,
                    bool(tensor.requires_grad) if is_param else False,
                    tp_spec,
                )
            )
    except BaseException:
        _close_preopened_fds()
        raise
    if not plan_ok:
        _close_preopened_fds()
        return None

    local_world = max(1, get_local_world_size())
    local_rank = get_local_rank() % local_world
    active_shards = [s for s in shard_names if by_shard[s]]
    if local_world > 1 and len(active_shards) > 1:
        shift = (local_rank * len(active_shards)) // local_world
        active_shards = active_shards[shift:] + active_shards[:shift]
    # When more local ranks share fewer shards (e.g. 8 ranks on 2-shard Muse Glimmer 30B), rotate each shard's
    # sorted item list by sub-shard rank index so peers read distinct byte ranges concurrently.
    peers_per_shard = max(1, (local_world + max(1, len(active_shards)) - 1) // max(1, len(active_shards)))
    sub_rank = local_rank % peers_per_shard

    def _ordered_shard_items(shard: str):
        items = sorted(by_shard[shard], key=lambda it: it[4])
        if peers_per_shard > 1 and len(items) > peers_per_shard:
            item_shift = (sub_rank * len(items)) // peers_per_shard
            return items[item_shift:] + items[:item_shift]
        return items

    cpu_count = available_cpu_count()
    if target_device.type == "cuda":
        workers = min(16 if local_world == 1 else 12, max(2, cpu_count // local_world))
    elif cpu_count >= 32:
        workers = min(_MAX_CPU_PREAD_WORKERS, max(4, cpu_count // max(1, min(local_world, 2))))
    else:
        workers = min(8, max(2, cpu_count // local_world))

    def _install_loaded(
        keys: list[str],
        tensor: torch.Tensor,
        is_param: bool,
        req_grad: bool,
        full_shape: tuple[int, ...],
        tp_spec: tuple[str, tuple | None, type | None],
    ) -> None:
        if tp_spec[0] != "plain" and tp_mesh is not None:
            _kind, placements, dtensor_cls = tp_spec
            assert dtensor_cls is not None and placements is not None
            tensor = dtensor_cls.from_local(
                tensor,
                tp_mesh,
                placements,
                run_check=False,
                shape=torch.Size(full_shape),
                stride=_contiguous_stride(full_shape),
            )
        value: nn.Parameter | torch.Tensor
        if is_param:
            value = nn.Parameter(tensor, requires_grad=req_grad)
            value._is_hf_initialized = True
        else:
            value = tensor
        for key in keys:
            parent_path, _, attr = key.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            if is_param:
                parent._parameters[attr] = value
            else:
                parent._buffers[attr] = value

    def _resolve_contiguous_read(item) -> tuple[int, int, tuple[int, ...]]:
        _keys, src_dtype, _target_dtype, shape, abs_off, nbytes, _is_param, _req_grad, tp_spec = item
        if tp_spec[0] == "shard0":
            local_rows = shape[0] // tp_size
            row_bytes = math.prod(shape[1:]) * src_dtype.itemsize
            return abs_off + tp_rank * local_rows * row_bytes, local_rows * row_bytes, (local_rows, *shape[1:])
        return abs_off, nbytes, shape

    # All ranks on a node share the OS page cache: gate real whole-file posix_fadvise on local_rank 0 so 8 CUDA ranks
    # do not contend on kernel XArray page-cache locks, while preserving per-rank calls for monkeypatched test spies.
    should_advise = bool(active_shards) and (
        local_rank == 0 or (target_device.type == "cuda" and advise_willneed is not _DEFAULT_ADVISE_WILLNEED)
    )
    advise_pool = (
        ThreadPoolExecutor(max_workers=2 if advise_willneed is _DEFAULT_ADVISE_WILLNEED else 1)
        if should_advise
        else None
    )
    load_succeeded = False
    try:
        if target_device.type == "cuda":
            h2d = PinnedH2DTransfer(target_device, stage_threads=workers)
            cuda_readahead = 4 if advise_willneed is _DEFAULT_ADVISE_WILLNEED else 2

            def _flush_pending(pending_items: list, pending_specs: list, on_yield_idx=None) -> None:
                if not pending_items:
                    return
                with closing(h2d.iter_pread_multi_fd_to_cuda(pending_specs)) as stream_iter:
                    for (p_shard_idx, p_item), p_tensor in zip(pending_items, stream_iter, strict=True):
                        if on_yield_idx is not None:
                            on_yield_idx(p_shard_idx)
                        _install_loaded(p_item[0], p_tensor, p_item[6], p_item[7], p_item[3], p_item[8])
                pending_items.clear()
                pending_specs.clear()

            try:
                for win_start in range(0, len(active_shards), max_open_fds):
                    win_shards = active_shards[win_start : win_start + max_open_fds]
                    open_fds: list[int] = []
                    win_stop = threading.Event()
                    win_advise_futs: list = []

                    def _run_win_advise(
                        s_path: str,
                        raw_fd: int | None,
                        _stop: threading.Event = win_stop,
                    ) -> None:
                        if _stop.is_set():
                            return
                        if raw_fd is not None and advise_willneed is _DEFAULT_ADVISE_WILLNEED:
                            advise_willneed(s_path, fd=raw_fd)
                        else:
                            advise_willneed(s_path)

                    try:
                        for shard in win_shards:
                            reused = preopened_fds.pop(shard, None)
                            open_fds.append(
                                reused if reused is not None else os.open(os.path.join(local_dir, shard), os.O_RDONLY)
                            )
                        advised_up_to = min(len(win_shards), cuda_readahead)
                        if advise_pool is not None:
                            for a_idx in range(advised_up_to):
                                s_path = os.path.join(local_dir, win_shards[a_idx])
                                win_advise_futs.append(advise_pool.submit(_run_win_advise, s_path, open_fds[a_idx]))

                        def _advance_win_advise(
                            cur_idx: int,
                            _win_shards: list[str] = win_shards,
                            _open_fds: list[int] = open_fds,
                            _futs: list = win_advise_futs,
                            _run=_run_win_advise,
                        ) -> None:
                            nonlocal advised_up_to
                            if advise_pool is None:
                                return
                            target_ahead = min(len(_win_shards), cur_idx + cuda_readahead + 1)
                            while advised_up_to < target_ahead:
                                s_path = os.path.join(local_dir, _win_shards[advised_up_to])
                                _futs.append(advise_pool.submit(_run, s_path, _open_fds[advised_up_to]))
                                advised_up_to += 1

                        contig_items = []
                        contig_specs = []
                        for local_idx, (shard, fd) in enumerate(zip(win_shards, open_fds, strict=True)):
                            for item in _ordered_shard_items(shard):
                                if item[8][0] == "shard1":
                                    shape = item[3]
                                    local_cols = shape[1] // tp_size
                                    contig_items.append((local_idx, item))
                                    contig_specs.append(
                                        (
                                            "col_slice",
                                            fd,
                                            item[4],
                                            (shape[0], shape[1]),
                                            tp_rank * local_cols,
                                            local_cols,
                                            item[1],
                                            item[2],
                                        )
                                    )
                                else:
                                    read_off, read_bytes, read_shape = _resolve_contiguous_read(item)
                                    contig_items.append((local_idx, item))
                                    contig_specs.append((fd, read_off, read_bytes, read_shape, item[1], item[2]))
                        _flush_pending(contig_items, contig_specs, _advance_win_advise)
                    finally:
                        # Cancel any still-queued fadvise calls on this window (never block post-load advising
                        # already-read shards) while waiting for any in-flight call before closing its fd.
                        if advise_willneed is _DEFAULT_ADVISE_WILLNEED:
                            win_stop.set()
                            for fut in win_advise_futs:
                                fut.cancel()
                        if win_advise_futs:
                            wait(win_advise_futs)
                        for fd_to_close in open_fds:
                            with suppress(OSError):
                                os.close(fd_to_close)
            finally:
                h2d.close()
            moved_buffers: dict[int, torch.Tensor] = {}
            for mod in model.modules():
                for buf_name, buf in list(mod._buffers.items()):
                    if buf is not None and not buf.is_meta and buf.device != target_device:
                        moved = moved_buffers.get(id(buf))
                        if moved is None:
                            moved = buf.to(device=target_device)
                            moved_buffers[id(buf)] = moved
                        mod._buffers[buf_name] = moved
            # Second pass updates cross-module buffer aliases and plain non-buffer tensor attrs (e.g. original_inv_freq).
            for mod in model.modules():
                for attr_name, attr_val in list(mod.__dict__.items()):
                    if (
                        isinstance(attr_val, torch.Tensor)
                        and not attr_val.is_meta
                        and attr_val.device != target_device
                    ):
                        moved = moved_buffers.get(id(attr_val))
                        if moved is None:
                            moved = attr_val.to(device=target_device)
                            moved_buffers[id(attr_val)] = moved
                        mod.__dict__[attr_name] = moved
        else:
            if advise_pool is not None:
                advise_pool.submit(advise_willneed, os.path.join(local_dir, active_shards[0]))

            def _read_one(fd: int, item):
                keys, src_dtype, target_dtype, shape, abs_off, nbytes, is_param, req_grad, tp_spec = item
                if tp_spec[0] == "shard1":
                    raw = torch.empty(shape, dtype=src_dtype, device="cpu")
                    if nbytes > 0:
                        advise_hugepage(raw.data_ptr(), nbytes)
                        pread_into_buffer(fd, raw.reshape(-1).view(torch.uint8), abs_off, None, 1)
                    local_cols = shape[1] // tp_size
                    col_start = tp_rank * local_cols
                    raw = raw[:, col_start : col_start + local_cols].contiguous()
                else:
                    read_off, read_bytes, read_shape = _resolve_contiguous_read(item)
                    raw = torch.empty(read_shape, dtype=src_dtype, device="cpu")
                    if read_bytes > 0:
                        advise_hugepage(raw.data_ptr(), read_bytes)
                        pread_into_buffer(fd, raw.reshape(-1).view(torch.uint8), read_off, None, 1)
                if src_dtype != target_dtype:
                    raw = raw.to(dtype=target_dtype)
                return keys, raw, is_param, req_grad, shape, tp_spec

            def _read_slice(fd: int, dst_bytes: torch.Tensor, abs_off: int) -> None:
                pread_into_buffer(fd, dst_bytes, abs_off, None, 1)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for idx, shard in enumerate(active_shards):
                    shard_path = os.path.join(local_dir, shard)
                    if advise_pool is not None and idx + 1 < len(active_shards):
                        advise_pool.submit(advise_willneed, os.path.join(local_dir, active_shards[idx + 1]))
                    # LPT descending order + striping >=64 MiB tensors (e.g. 2.69 GB embed_tokens) eliminates tail lag.
                    items = sorted(by_shard[shard], key=lambda it: it[5], reverse=True)
                    fd = os.open(shard_path, os.O_RDONLY)
                    all_futures = []
                    striped_pending: list[
                        tuple[
                            list[str],
                            torch.Tensor,
                            torch.dtype,
                            bool,
                            bool,
                            tuple[int, ...],
                            tuple[str, tuple | None, type | None],
                            list,
                        ]
                    ] = []
                    single_futures = []
                    try:
                        for item in items:
                            keys, src_dtype, target_dtype, shape, abs_off, nbytes, is_param, req_grad, tp_spec = item
                            if tp_spec[0] != "shard1":
                                read_off, read_bytes, read_shape = _resolve_contiguous_read(item)
                            else:
                                read_off, read_bytes, read_shape = abs_off, nbytes, shape
                            if tp_spec[0] != "shard1" and read_bytes >= _CPU_STRIPE_MIN_BYTES and workers > 1:
                                raw = torch.empty(read_shape, dtype=src_dtype, device="cpu")
                                advise_hugepage(raw.data_ptr(), read_bytes)
                                flat_bytes = raw.reshape(-1).view(torch.uint8)
                                raw_stripe = (read_bytes + workers - 1) // workers
                                stripe = (raw_stripe + 65535) & ~65535
                                stripe_futs = [
                                    pool.submit(
                                        _read_slice,
                                        fd,
                                        flat_bytes[start : min(start + stripe, read_bytes)],
                                        read_off + start,
                                    )
                                    for start in range(0, read_bytes, stripe)
                                ]
                                all_futures.extend(stripe_futs)
                                striped_pending.append(
                                    (keys, raw, target_dtype, is_param, req_grad, shape, tp_spec, stripe_futs)
                                )
                            else:
                                fut = pool.submit(_read_one, fd, item)
                                all_futures.append(fut)
                                single_futures.append(fut)
                        for (
                            keys,
                            raw,
                            target_dtype,
                            is_param,
                            req_grad,
                            shape,
                            tp_spec,
                            stripe_futs,
                        ) in striped_pending:
                            for fut in stripe_futs:
                                fut.result()
                            if raw.dtype != target_dtype:
                                raw = raw.to(dtype=target_dtype)
                            _install_loaded(keys, raw, is_param, req_grad, shape, tp_spec)
                        for fut in single_futures:
                            _install_loaded(*fut.result())
                    finally:
                        if all_futures:
                            wait(all_futures)
                        os.close(fd)
        load_succeeded = True
    finally:
        try:
            if advise_pool is not None:
                cancel_pending = (advise_willneed is _DEFAULT_ADVISE_WILLNEED) or (not load_succeeded)
                advise_pool.shutdown(wait=True, cancel_futures=cancel_pending)
        finally:
            _close_preopened_fds()

    model.tie_weights()
    if any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers()):
        return None
    if tp_mesh is not None and tp_plan is not None:
        for mod_name, module in model.named_modules():
            style_name = _lookup_tp_plan_style(mod_name, tp_plan, is_weight=False)
            if style_name is not None:
                ALL_PARALLEL_STYLES[style_name].install_forward(module, tp_mesh)
        model._tp_size = tp_size
        model._device_mesh = full_device_mesh
        model._is_distributed_loading_by_transformers = True
    model.name_or_path = model_name_or_path
    if config_was_none or not getattr(model.config, "_name_or_path", None):
        model.config._name_or_path = model_name_or_path
    if model.can_generate() and os.path.isfile(os.path.join(local_dir, "generation_config.json")):
        model.generation_config = GenerationConfig.from_pretrained(local_dir, local_files_only=True)
    if hf_device_map is not None:
        model.hf_device_map = hf_device_map
    if config_was_none:
        drop_toolkit_stamps(model.config)
    model.eval()
    return model


def from_pretrained_verified(
    model_class, model_name_or_path: str | None, *, excuse_task_head: bool = True, source: str | None = None, **kwargs
) -> PreTrainedModel:
    """``from_pretrained`` with its missing-key report gated, inside :func:`full_weights_on_every_rank`. A passed
    ``config`` carries this run's stamps and is kept; one read from the checkpoint takes
    :func:`drop_toolkit_stamps`. ``model_name_or_path`` ``None`` loads the ``state_dict`` keyword in place of a
    checkpoint (a keyed random init), which ``source`` names in the coverage report. An ``attn_implementation`` a
    passed ``config``'s tower refuses is narrowed per sub-model (:func:`resolve_build_attn_implementation`)."""
    if model_name_or_path is not None:
        reject_adapter_directory(model_name_or_path)
    if "attn_implementation" in kwargs:
        kwargs["attn_implementation"] = resolve_build_attn_implementation(
            kwargs.get("config"), kwargs["attn_implementation"]
        )
    fast_model = _try_fast_sharded_cpu_load(model_class, model_name_or_path, kwargs)
    if fast_model is not None:
        model, loading_info = fast_model, {"missing_keys": []}
    else:
        with full_weights_on_every_rank():
            model, loading_info = model_class.from_pretrained(model_name_or_path, output_loading_info=True, **kwargs)
        if kwargs.get("config") is None:
            drop_toolkit_stamps(model.config)
    reject_untieable_list_ties(model)
    # Ahead of the coverage gate, which would blame the checkpoint for the keys a replaced mapping misplaced.
    verify_conversion_overrides_intact(model)
    verify_checkpoint_coverage(
        model, loading_info["missing_keys"], source=source or model_name_or_path, excuse_task_head=excuse_task_head
    )
    return model
