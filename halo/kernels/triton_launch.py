"""Bit-exact Triton direct C-launcher cache bypassing per-call Python JITFunction binding and cache lookup.

Calls the exact ``CompiledKernel.run`` C launcher and ``CUfunction`` handle produced by Triton's normal compilation,
falling back transparently when ``TRITON_INTERPRET=1``, runtime hooks/debug are active, or an unsupported Triton ABI
is encountered."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any, NamedTuple

import torch
import triton
from triton.runtime.jit import JITFunction

from halo.env import uses_triton_direct_launch

_MAX_CACHE_ENTRIES = 1024
_ALIGN_MASK = 15

_get_current_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_get_current_device = getattr(torch._C, "_cuda_getDevice", None)
_TORCH_CURRENT_DEVICE = torch.cuda.current_device
_triton_knobs_runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
_launch_enter_hook = getattr(_triton_knobs_runtime, "launch_enter_hook", None)
_launch_exit_hook = getattr(_triton_knobs_runtime, "launch_exit_hook", None)
_enter_is_empty = getattr(_launch_enter_hook, "is_empty", None)
_exit_is_empty = getattr(_launch_exit_hook, "is_empty", None)
_TENSOR_TYPE = torch.Tensor


class _KernelMeta(NamedTuple):
    kernel_ref: weakref.ReferenceType[Any]
    pos_names: tuple[str, ...]
    skip_val_spec: tuple[bool, ...]
    skip_align_spec: tuple[bool, ...]


class _CompiledEntry(NamedTuple):
    c_run: Callable[..., Any]
    function: Any
    packed_metadata: Any


_kernel_meta_cache: dict[int, _KernelMeta] = {}
_direct_cache: dict[tuple[Any, ...], _CompiledEntry | None] = {}
_direct_launch_stats: dict[str, int] = {"hits": 0, "misses": 0, "fallbacks": 0}


def reset_direct_launch_cache() -> None:
    """Clear cached compiled entries and launch counters."""
    _direct_cache.clear()
    _kernel_meta_cache.clear()
    _direct_launch_stats["hits"] = 0
    _direct_launch_stats["misses"] = 0
    _direct_launch_stats["fallbacks"] = 0


def get_direct_launch_stats() -> dict[str, int]:
    """Copy of ``{"hits", "misses", "fallbacks"}`` counters for telemetry and tests."""
    return dict(_direct_launch_stats)


def _evict_kernel(kid: int) -> None:
    _kernel_meta_cache.pop(kid, None)
    stale = [k for k in _direct_cache if k[0] == kid]
    for k in stale:
        _direct_cache.pop(k, None)


def _get_kernel_meta(kernel: JITFunction, n_pos: int) -> _KernelMeta:
    kid = id(kernel)
    meta = _kernel_meta_cache.get(kid)
    if meta is not None and meta.kernel_ref() is kernel and len(meta.pos_names) == n_pos:
        return meta
    arg_names = tuple(kernel.arg_names[:n_pos])
    raw_dns = getattr(kernel, "do_not_specialize", ()) or ()
    dns_names = {arg_names[x] if isinstance(x, int) and x < n_pos else x for x in raw_dns}
    raw_dns_align = getattr(kernel, "do_not_specialize_on_alignment", ()) or ()
    dns_align_names = {arg_names[x] if isinstance(x, int) and x < n_pos else x for x in raw_dns_align}
    need_finalize = meta is None or meta.kernel_ref() is not kernel
    meta = _KernelMeta(
        kernel_ref=weakref.ref(kernel),
        pos_names=arg_names,
        skip_val_spec=tuple(name in dns_names for name in arg_names),
        skip_align_spec=tuple(name in dns_align_names for name in arg_names),
    )
    _kernel_meta_cache[kid] = meta
    if need_finalize:
        weakref.finalize(kernel, _evict_kernel, kid)
    return meta


def _hook_active(hook: Any) -> bool:
    if hook is None:
        return False
    is_empty = getattr(hook, "is_empty", None)
    if callable(is_empty):
        return not is_empty()
    for attr in ("calls", "hooks", "_hooks", "_calls"):
        items = getattr(hook, attr, None)
        if items is not None:
            return bool(items)
    return True


def _hooks_or_debug_active(kernel: JITFunction) -> bool:
    if kernel.pre_run_hooks:
        return True
    rt = _triton_knobs_runtime
    if rt is None:
        return False
    if _enter_is_empty is not None and _exit_is_empty is not None:
        return (not _enter_is_empty()) or (not _exit_is_empty()) or bool(rt.debug)
    return bool(
        _hook_active(getattr(rt, "launch_enter_hook", None))
        or _hook_active(getattr(rt, "launch_exit_hook", None))
        or getattr(rt, "debug", False)
    )


def _build_cache_key(
    kernel: JITFunction,
    device_idx: int,
    args: tuple[Any, ...],
    meta: _KernelMeta,
    constexprs: tuple[tuple[str, Any], ...],
    num_warps: int | None,
    num_stages: int | None,
    maxnreg: int | None,
    num_ctas: int | None,
) -> tuple[Any, ...]:
    skip_val = meta.skip_val_spec
    skip_align = meta.skip_align_spec
    tensor_cls = _TENSOR_TYPE
    align_mask = _ALIGN_MASK
    specs: list[Any] = [id(kernel), device_idx]
    append = specs.append
    for i, arg in enumerate(args):
        arg_type = type(arg)
        if arg_type is tensor_cls:
            if skip_align[i]:
                append(arg.dtype)
            else:
                append((arg.dtype, (arg.data_ptr() & align_mask) == 0))
        elif arg_type is int:
            if skip_val[i]:
                append(int)
            else:
                append((int, arg == 1, (arg & align_mask) == 0))
        elif arg is None:
            append(None)
        elif arg_type is float:
            append(float)
        elif arg_type is bool:
            append(bool if skip_val[i] else (bool, arg))
        elif isinstance(arg, tensor_cls):
            if skip_align[i]:
                append(arg.dtype)
            else:
                append((arg.dtype, (arg.data_ptr() & align_mask) == 0))
        else:
            append(arg_type)
    append(constexprs)
    append((num_warps, num_stages, maxnreg, num_ctas))
    return tuple(specs)


def _extract_entry(compiled: Any) -> _CompiledEntry | None:
    if compiled is None:
        return None
    try:
        c_run = compiled.run
        fn = compiled.function
        packed_meta = compiled.packed_metadata
        tmaps = getattr(getattr(compiled, "metadata", None), "tensormaps_info", None)
    except Exception:
        return None
    if not callable(c_run) or fn is None or packed_meta is None or tmaps:
        return None
    return _CompiledEntry(c_run=c_run, function=fn, packed_metadata=packed_meta)


def _fallback_launch(
    kernel: Any,
    grid: tuple[int, ...],
    args: tuple[Any, ...],
    constexprs: tuple[tuple[str, Any], ...],
    num_warps: int | None,
    num_stages: int | None,
    maxnreg: int | None,
    num_ctas: int | None,
):
    kw: dict[str, Any] = dict(constexprs)
    if num_warps is not None:
        kw["num_warps"] = num_warps
    if num_stages is not None:
        kw["num_stages"] = num_stages
    if maxnreg is not None:
        kw["maxnreg"] = maxnreg
    if num_ctas is not None:
        kw["num_ctas"] = num_ctas
    return kernel[grid](*args, **kw)


def launch_triton_kernel(
    kernel: Any,
    grid: tuple[int, ...],
    args: tuple[Any, ...],
    *,
    constexprs: tuple[tuple[str, Any], ...] = (),
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    num_ctas: int | None = None,
):
    """Launch ``kernel`` with ``grid`` and positional ``args``, hitting a cached ``CompiledKernel.run`` when safe."""
    cached_meta = _kernel_meta_cache.get(id(kernel))
    is_known_jit = cached_meta is not None and cached_meta.kernel_ref() is kernel
    if (
        _get_current_raw_stream is None
        or (not is_known_jit and not isinstance(kernel, JITFunction))
        or not uses_triton_direct_launch()
        or _hooks_or_debug_active(kernel)
    ):
        _direct_launch_stats["fallbacks"] += 1
        return _fallback_launch(kernel, grid, args, constexprs, num_warps, num_stages, maxnreg, num_ctas)

    device_idx: int | None = None
    if args:
        arg0 = args[0]
        if (type(arg0) is _TENSOR_TYPE or isinstance(arg0, _TENSOR_TYPE)) and arg0.is_cuda:
            device_idx = arg0.device.index
        else:
            for arg in args[1:]:
                if isinstance(arg, _TENSOR_TYPE) and arg.is_cuda:
                    device_idx = arg.device.index
                    break
    if device_idx is None:
        _direct_launch_stats["fallbacks"] += 1
        return _fallback_launch(kernel, grid, args, constexprs, num_warps, num_stages, maxnreg, num_ctas)

    meta = _get_kernel_meta(kernel, len(args))
    key = _build_cache_key(kernel, device_idx, args, meta, constexprs, num_warps, num_stages, maxnreg, num_ctas)
    entry = _direct_cache.get(key)
    if entry is not None:
        cur_dev = (
            _get_current_device()
            if (
                _get_current_device is not None
                and torch.cuda.is_initialized()
                and torch.cuda.current_device is _TORCH_CURRENT_DEVICE
            )
            else torch.cuda.current_device()
        )
        if cur_dev != device_idx:
            _direct_launch_stats["fallbacks"] += 1
            return _fallback_launch(kernel, grid, args, constexprs, num_warps, num_stages, maxnreg, num_ctas)
        g0 = grid[0]
        g1 = grid[1] if len(grid) > 1 else 1
        g2 = grid[2] if len(grid) > 2 else 1
        stream = _get_current_raw_stream(device_idx)
        _direct_launch_stats["hits"] += 1
        entry.c_run(g0, g1, g2, stream, entry.function, entry.packed_metadata, None, None, None, *args)
        return None

    _direct_launch_stats["misses"] += 1
    compiled = _fallback_launch(kernel, grid, args, constexprs, num_warps, num_stages, maxnreg, num_ctas)
    if key not in _direct_cache and len(_direct_cache) < _MAX_CACHE_ENTRIES:
        _direct_cache[key] = _extract_entry(compiled)
    return compiled
