"""The meta-device model shell the lazy loaders plan against: zero RAM, real buffers."""

from __future__ import annotations

import copy
import inspect
import logging
import os
import traceback

import torch
import torch.nn as nn
from accelerate import init_empty_weights
from transformers import PreTrainedModel
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from halo.checkpoint.reading import resolve_cached_sharded_dir
from halo.model_loading.buffer_repair import repair_meta_nonpersistent_buffers
from halo.model_loading.dtype import resolve_load_dtype
from halo.model_loading.model_preparation import find_generation_config
from halo.models.attention.selection import resolve_build_attn_implementation
from halo.models.introspection.config_access import config_sources
from halo.models.introspection.model_classes import mapped_model_class
from halo.models.introspection.param_roles import fp32_pin_matches

logger = logging.getLogger(__name__)

# The transformers model-build step that refuses an attention implementation the class does not
# support, on every load path; a ValueError raised under it is a config choice, not a lazy-load limit.
_ATTN_IMPLEMENTATION_CHECK = "_check_and_adjust_attn_implementation"


class MetaShellBuildError(RuntimeError):
    """A model class that cannot be built from its config on the meta device; each caller states what that blocks."""


def _resolve_remote_code_class(model_class, config, trust_remote_code: bool, revision: str | None):
    """The concrete remote-code class at the run's ``revision``. Auto dispatch against a local snapshot hits a
    transformers HF-cache-symlink bug, and unpinned the modeling file would come from ``main`` while the weights come
    from the revision."""
    auto_map = getattr(config, "auto_map", None)
    class_name = getattr(model_class, "__name__", "")
    if not (trust_remote_code and auto_map and class_name in auto_map):
        return model_class
    ref = getattr(config, "_name_or_path", None)
    if not ref or os.path.isdir(ref):
        return model_class
    try:
        return get_class_from_dynamic_module(auto_map[class_name], ref, revision=revision)
    except Exception as exc:  # best-effort; fall back to the Auto class on any failure
        logger.warning(f"Could not pre-resolve remote-code class {auto_map[class_name]!r} from {ref!r}: {exc}")
        return model_class


def _restore_checkpoint_generation_config(model: nn.Module, model_name_or_path: str, revision=None) -> None:
    """Re-read ``generation_config.json`` onto a config-only shell, whose derived one a save would write without the
    checkpoint's eos set and sampling defaults."""
    generation_config = find_generation_config(model_name_or_path, revision=revision)
    if generation_config is not None:
        model.generation_config = generation_config


def _apply_fp32_dtype_plan(model: nn.Module, dtype: torch.dtype) -> None:
    """Give a config-built shell the fp32 pins ``from_pretrained``'s dtype plan applies, which the lazy loaders read
    off the shell. Matched on meta parameters, so nothing is allocated."""
    if not isinstance(model, PreTrainedModel):
        return
    for name in fp32_pin_matches((name for name, _ in model.named_parameters()), model._get_dtype_plan(dtype)):
        param = model.get_parameter(name)
        param.data = param.data.to(torch.float32)


def _instantiate_from_config_on_meta(model_class, config, dtype, trust_remote_code: bool, **model_kwargs) -> nn.Module:
    """The shell built from the config: parameters on meta, buffers real, as not every non-persistent one can be
    recomputed later (a config-less rotary's ``inv_freq``). Only ``dtype`` and ``attn_implementation`` are forwarded,
    since ``from_config`` hands anything else to ``__init__``."""
    kwargs: dict = {"dtype": dtype}
    if "attn_implementation" in model_kwargs:
        kwargs["attn_implementation"] = resolve_build_attn_implementation(config, model_kwargs["attn_implementation"])
    dropped = sorted(set(model_kwargs) - set(kwargs))
    if dropped:
        logger.info(f"Config-only meta shell for {model_class.__name__} ignores load-only kwargs: {dropped}")
    # Auto classes take trust_remote_code and resolve the concrete class; a concrete one (already
    # resolved by _resolve_remote_code_class) would forward it to __init__ and raise.
    factory = getattr(model_class, "from_config", None)
    if factory is not None:
        kwargs["trust_remote_code"] = trust_remote_code
    else:
        factory = model_class._from_config
    try:
        with init_empty_weights(include_buffers=False):
            model = factory(copy.deepcopy(config), **kwargs)
    except Exception as e:
        if isinstance(e, ValueError) and any(
            frame.name == _ATTN_IMPLEMENTATION_CHECK for frame in traceback.extract_tb(e.__traceback__)
        ):
            raise ValueError(
                f"{model_class.__name__} refuses attn_implementation={kwargs.get('attn_implementation')!r} "
                f"at model build ({type(e).__name__}: {e}), on every load path, lazy or not. Set "
                f"attn_implementation to one the architecture supports: sdpa, or eager where sdpa is the "
                f"one refused."
            ) from e
        raise MetaShellBuildError(
            f"Could not build a config-only meta-device shell for {model_class.__name__} ({type(e).__name__}: {e})."
        ) from e
    # init_empty_weights intercepts register_parameter and breaks weight tying performed inside __init__/post_init;
    # re-tie outside the context so tied shells share one meta Parameter just like from_pretrained(device_map="meta").
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    _apply_fp32_dtype_plan(model, dtype)
    # Persistent buffers come from the checkpoint; move them back to meta so stranded_on_meta still catches a missed
    # buffer and large persistent tables allocate no CPU RAM, while non-persistent buffers stay real.
    for module in model.modules():
        non_persistent = module._non_persistent_buffers_set
        for attr, buf in list(module._buffers.items()):
            if buf is not None and not buf.is_meta and attr not in non_persistent:
                module._buffers[attr] = buf.to("meta")
    return model


def build_config_meta_shell(
    model_class,
    config,
    dtype: torch.dtype,
    *,
    trust_remote_code: bool,
    revision: str | None = None,
    attn_implementation: str | None = None,
) -> nn.Module:
    """``model_class`` built from ``config`` alone on meta at ``dtype``, remote code resolved, buffers real and the fp32
    pins applied. Raises :class:`MetaShellBuildError` for a class the meta device cannot build."""
    model_class = _resolve_remote_code_class(model_class, config, trust_remote_code, revision)
    kwargs = {} if attn_implementation is None else {"attn_implementation": attn_implementation}
    return _instantiate_from_config_on_meta(
        model_class, config, resolve_load_dtype(dtype, config), trust_remote_code, **kwargs
    )


def config_only_parameter_bytes(
    model_class, config, dtype: torch.dtype, *, trust_remote_code: bool, revision: str | None = None
) -> int:
    """Bytes of the parameters ``model_class`` builds from ``config`` alone at ``dtype``, fp32 pins included: no weight
    is read. Raises :class:`MetaShellBuildError` for a class the meta device cannot build."""
    shell = build_config_meta_shell(model_class, config, dtype, trust_remote_code=trust_remote_code, revision=revision)
    return sum(p.numel() * p.element_size() for p in shell.parameters())


def _is_config_only_leaf_ctor(cls: type[nn.Module]) -> bool:
    """True when ``cls.__init__`` takes only ``(self, config)`` plus an optional ``device`` kwarg."""
    try:
        params = list(inspect.signature(cls.__init__).parameters.values())[1:]
    except (TypeError, ValueError):
        return False
    if not params:
        return False
    allowed_extra = {"device"}
    for i, param in enumerate(params):
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            return False
        if i == 0:
            if param.name != "config":
                return False
        elif param.name not in allowed_extra or param.default is inspect.Parameter.empty:
            return False
    return True


def _scalar_attrs_match(existing: nn.Module, rebuilt: nn.Module) -> bool:
    """Verify non-tensor scalar attributes on ``existing`` match ``rebuilt`` so defaulted ctor args cannot drift."""
    for key, val in existing.__dict__.items():
        if key.startswith("_") or not isinstance(val, (int, float, bool, str, type(None))):
            continue
        if key not in rebuilt.__dict__ or rebuilt.__dict__[key] != val:
            return False
    return True


def _try_graft_from_leaf_module(model: nn.Module, module_name: str, attrs: list[str]) -> list[str]:
    """Rebuild a parameterless config-backed leaf module (e.g. a rotary embedding) on CPU to materialize its
    non-persistent buffers without constructing a second model shell; returns any ``attrs`` still stranded."""
    module = model.get_submodule(module_name)
    if (
        isinstance(module, PreTrainedModel)
        or next(module.parameters(), None) is not None
        or next(module.children(), None) is not None
        or getattr(module, "layer_idx", None) is not None
    ):
        return attrs
    sub_config = getattr(module, "config", None)
    used_parent_config = False
    if sub_config is None and module_name and "." in module_name and _is_config_only_leaf_ctor(type(module)):
        # Some leaf rotary modules (e.g. PixtralRotaryEmbedding) take their immediate owning PreTrainedModel's
        # config in __init__(self, config) without storing self.config.
        parent = model.get_submodule(module_name.rsplit(".", 1)[0])
        if isinstance(parent, PreTrainedModel) and getattr(parent, "config", None) is not None:
            sub_config = parent.config
            used_parent_config = True
    if sub_config is None:
        return attrs
    try:
        rebuilt = type(module)(sub_config)
    except Exception:
        return attrs
    if used_parent_config and not _scalar_attrs_match(module, rebuilt):
        return attrs
    remaining: list[str] = []
    for attr in attrs:
        expected = module._buffers.get(attr)
        source = rebuilt._buffers.get(attr)
        if (
            source is None
            or source.is_meta
            or (expected is not None and (source.shape != expected.shape or source.dtype != expected.dtype))
        ):
            remaining.append(attr)
        else:
            module._buffers[attr] = source.detach().clone()
    return remaining


def _materialize_nonpersistent_buffers_from_config_twin(
    model: nn.Module, model_class, config, dtype, trust_remote_code: bool, **model_kwargs
) -> None:
    """Materialize non-persistent meta buffers without a full model twin whenever possible:
    (1) local rotary buffer repair, (2) parameterless config-backed leaf rebuild, (3) sub-``PreTrainedModel`` tower
    twin (e.g. VLM ``vision_tower``), and only as a last resort (4) a full config-only root twin."""
    repaired_locally = repair_meta_nonpersistent_buffers(model, device="cpu")
    stranded_by_module: dict[str, list[str]] = {}
    for module_name, module in model.named_modules():
        for attr, buf in module._buffers.items():
            if buf is not None and buf.is_meta and attr in module._non_persistent_buffers_set:
                stranded_by_module.setdefault(module_name, []).append(attr)
    if not stranded_by_module:
        if repaired_locally:
            logger.info(
                f"Materialized {repaired_locally} non-persistent buffer(s) locally on {type(model).__name__} "
                f"(skipped full config twin)"
            )
        return
    total_stranded = sum(len(attrs) for attrs in stranded_by_module.values())
    grafted = 0
    remaining: list[tuple[str, str]] = []
    for module_name, attrs in stranded_by_module.items():
        still = _try_graft_from_leaf_module(model, module_name, attrs)
        grafted += len(attrs) - len(still)
        remaining.extend((module_name, attr) for attr in still)
    # Try rebuilding a small sub-PreTrainedModel (e.g. vision_tower) before constructing a full 100B+ root twin.
    if remaining:
        still_remaining: list[tuple[str, str]] = []
        sub_twins: dict[str, nn.Module | None] = {}
        for module_name, attr in remaining:
            parts = module_name.split(".") if module_name else []
            tower_name: str | None = None
            for depth in range(len(parts), 0, -1):
                cand_name = ".".join(parts[:depth])
                cand = model.get_submodule(cand_name)
                if isinstance(cand, PreTrainedModel) and getattr(cand, "config", None) is not None:
                    tower_name = cand_name
                    break
            if tower_name is None:
                still_remaining.append((module_name, attr))
                continue
            if tower_name not in sub_twins:
                tower = model.get_submodule(tower_name)
                try:
                    sub_twins[tower_name] = _instantiate_from_config_on_meta(
                        type(tower), tower.config, dtype, trust_remote_code
                    )
                except Exception:
                    sub_twins[tower_name] = None
            sub_twin = sub_twins[tower_name]
            rel_name = module_name[len(tower_name) + 1 :] if module_name != tower_name else ""
            source = None
            if sub_twin is not None:
                try:
                    source = sub_twin.get_submodule(rel_name)._buffers.get(attr)
                except AttributeError:
                    source = None
            target_mod = model.get_submodule(module_name)
            expected = target_mod._buffers.get(attr)
            if (
                source is None
                or source.is_meta
                or (expected is not None and (source.shape != expected.shape or source.dtype != expected.dtype))
            ):
                still_remaining.append((module_name, attr))
            else:
                target_mod._buffers[attr] = source.detach().clone()
                grafted += 1
        remaining = still_remaining
    if remaining:
        twin = _instantiate_from_config_on_meta(model_class, config, dtype, trust_remote_code, **model_kwargs)
        for module_name, attr in remaining:
            source = twin.get_submodule(module_name)._buffers.get(attr)
            if source is None or source.is_meta:
                continue
            model.get_submodule(module_name)._buffers[attr] = source.detach().clone()
            grafted += 1
    logger.info(
        f"Materialized {grafted}/{total_stranded} remaining non-persistent buffer(s) the meta dispatch stranded "
        f"for {type(model).__name__}"
    )


def _has_quantization_config(config) -> bool:
    """True when ``config`` or any nested sub-config (text, vision, audio, etc.) declares ``quantization_config``."""
    stack = list(config_sources(config))
    seen: set[int] = set()
    while stack:
        level = stack.pop()
        if level is None or id(level) in seen:
            continue
        seen.add(id(level))
        if getattr(level, "quantization_config", None) is not None:
            return True
        for name in getattr(level, "sub_configs", None) or ():
            sub = getattr(level, name, None)
            if sub is not None:
                stack.append(sub)
    return False


def _supports_config_only_meta_shell(
    model_name_or_path: str,
    model_class,
    config,
    trust_remote_code: bool,
    model_kwargs: dict,
) -> bool:
    """True for a local or cached sharded unquantized safetensors checkpoint whose concrete class uses standard HF
    loading, so building the meta shell from ``config`` skips opening every shard and stranding non-persistent
    buffers."""
    if (
        (trust_remote_code and bool(getattr(config, "auto_map", None)))
        or _has_quantization_config(config)
        or not isinstance(model_name_or_path, str)
        or resolve_cached_sharded_dir(
            model_name_or_path,
            revision=model_kwargs.get("revision"),
            local_files_only=bool(model_kwargs.get("local_files_only", False)),
        )
        is None
        or (set(model_kwargs) - {"attn_implementation", "revision", "local_files_only"})
    ):
        return False
    if getattr(model_class, "from_config", None) is not None:
        if not getattr(model_class, "__module__", "").startswith("transformers."):
            return False
        concrete = mapped_model_class(config, model_class)
    else:
        concrete = model_class
    return (
        isinstance(concrete, type)
        and issubclass(concrete, PreTrainedModel)
        and getattr(concrete.from_pretrained, "__func__", None) is PreTrainedModel.from_pretrained.__func__
        and not getattr(concrete, "_checkpoint_conversion_mapping", None)
    )


def _apply_shell_path_metadata(model: nn.Module, model_name_or_path: str, *, allow_repo_id: bool = False) -> None:
    """Match ``from_pretrained``'s ``name_or_path`` attributes on a config-built shell."""
    if os.path.isdir(model_name_or_path) or (
        allow_repo_id and isinstance(model_name_or_path, str) and model_name_or_path
    ):
        model.name_or_path = model_name_or_path
        cfg = getattr(model, "config", None)
        if cfg is not None and not getattr(cfg, "_name_or_path", ""):
            cfg._name_or_path = model_name_or_path


def instantiate_on_meta(
    model_name_or_path: str,
    model_class,
    config,
    dtype: torch.dtype | None = None,
    *,
    trust_remote_code: bool,
    config_only: bool = False,
    **model_kwargs,
) -> nn.Module:
    """Instantiate on meta at the run's ``dtype``. Local or cached sharded unquantized checkpoints with standard HF
    classes build directly from ``config`` (skipping shard opens and buffer grafting); other checkpoints try
    ``from_pretrained(device_map="meta")`` first and fall back to ``config`` on failure."""
    revision = model_kwargs.get("revision")
    model_class = _resolve_remote_code_class(model_class, config, trust_remote_code, revision)
    dtype = resolve_load_dtype(dtype, config)
    if "attn_implementation" in model_kwargs:
        model_kwargs["attn_implementation"] = resolve_build_attn_implementation(
            config, model_kwargs["attn_implementation"]
        )
    if not config_only and _supports_config_only_meta_shell(
        model_name_or_path, model_class, config, trust_remote_code, model_kwargs
    ):
        config_kwargs = {k: v for k, v in model_kwargs.items() if k not in ("revision", "local_files_only")}
        try:
            model = _instantiate_from_config_on_meta(model_class, config, dtype, trust_remote_code, **config_kwargs)
        except MetaShellBuildError as e:
            logger.warning(
                f"Config-only meta shell fast path failed for {model_class.__name__} ({e}); "
                f"falling back to from_pretrained(device_map='meta')."
            )
        else:
            model.eval()
            _apply_shell_path_metadata(model, model_name_or_path, allow_repo_id=True)
            _restore_checkpoint_generation_config(model, model_name_or_path, revision)
            return model
    if not config_only:
        try:
            model = model_class.from_pretrained(
                model_name_or_path,
                device_map="meta",
                config=config,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
                **model_kwargs,
            )
        except (AttributeError, ValueError) as e:
            logger.warning(
                f"from_pretrained(device_map='meta') failed for {model_class.__name__} "
                f"({type(e).__name__}: {e}); building the shell from the config alone instead."
            )
        else:
            _materialize_nonpersistent_buffers_from_config_twin(
                model, model_class, config, dtype, trust_remote_code, **model_kwargs
            )
            return model
    config_kwargs = {k: v for k, v in model_kwargs.items() if k not in ("revision", "local_files_only")}
    model = _instantiate_from_config_on_meta(model_class, config, dtype, trust_remote_code, **config_kwargs)
    _apply_shell_path_metadata(model, model_name_or_path)
    _restore_checkpoint_generation_config(model, model_name_or_path, revision)
    return model
