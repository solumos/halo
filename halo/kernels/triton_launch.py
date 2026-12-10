"""Direct ``CompiledKernel`` launch cache for hot Triton kernels, bypassing ``JITFunction.run``'s per-call binder
and cache-key construction on steady-state 16-byte-aligned CUDA dispatches while falling back automatically when
pointers are unaligned, ``TRITON_INTERPRET`` is active, or any Triton runtime/compilation hook is installed."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.compiler import CompiledKernel
from triton.runtime.jit import JITFunction

from halo.env import env_flag

_compiled_launches: dict[tuple, tuple] = {}
_c_launches: dict[tuple, tuple] = {}
_device_cc: dict[int, tuple[int, int]] = {}
_NONEMPTY_SENTINEL = (True,)
_RT_KNOBS = triton.knobs.runtime
_COMP_KNOBS = triton.knobs.compilation
_IS_COMPILING = torch.compiler.is_compiling
_ORIG_CURRENT_DEVICE = torch.cuda.current_device
_ORIG_CURRENT_STREAM = torch.cuda.current_stream
_C_GET_DEVICE = getattr(torch._C, "_cuda_getDevice", None)
_C_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_ORIG_ENTER_HOOK = getattr(_RT_KNOBS, "launch_enter_hook", None)
_ORIG_EXIT_HOOK = getattr(_RT_KNOBS, "launch_exit_hook", None)
_ORIG_STAGES_HOOK = getattr(_RT_KNOBS, "add_stages_inspection_hook", None)
_enter_calls = (
    ()
    if _ORIG_ENTER_HOOK is None
    else (
        getattr(_ORIG_ENTER_HOOK, "calls", None)
        if hasattr(_ORIG_ENTER_HOOK, "calls") and _ORIG_ENTER_HOOK.calls is not None
        else True
    )
)
_exit_calls = (
    ()
    if _ORIG_EXIT_HOOK is None
    else (
        getattr(_ORIG_EXIT_HOOK, "calls", None)
        if hasattr(_ORIG_EXIT_HOOK, "calls") and _ORIG_EXIT_HOOK.calls is not None
        else True
    )
)
_stages_calls = (
    ()
    if _ORIG_STAGES_HOOK is None
    else (
        getattr(_ORIG_STAGES_HOOK, "calls", None)
        if hasattr(_ORIG_STAGES_HOOK, "calls") and _ORIG_STAGES_HOOK.calls is not None
        else True
    )
)


def _current_cuda_device() -> int:
    if _C_GET_DEVICE is not None and torch.cuda.current_device is _ORIG_CURRENT_DEVICE:
        return _C_GET_DEVICE()
    return torch.cuda.current_device()


def device_compute_capability(dev_idx: int) -> tuple[int, int]:
    """Cached ``(major, minor)`` CUDA compute capability for ``dev_idx``, or ``(0, 0)`` off-CUDA."""
    cc = _device_cc.get(dev_idx)
    if cc is not None:
        return cc
    if dev_idx < 0 or not torch.cuda.is_available():
        return (0, 0)
    cc = torch.cuda.get_device_capability(dev_idx)
    _device_cc[dev_idx] = cc
    return cc


def supports_pdl(dev_idx: int) -> bool:
    """True when ``dev_idx`` supports Programmatic Dependent Launch (SM90+) outside Triton interpret mode."""
    return env_flag("HALO_TRITON_PDL", True) and not _RT_KNOBS.interpret and device_compute_capability(dev_idx)[0] >= 9


def _hook_is_active(hook) -> bool:
    if hook is None:
        return False
    calls = getattr(hook, "calls", None)
    return bool(calls) if calls is not None else True


def _direct_launch_allowed(jit_fn: JITFunction) -> bool:
    rt = _RT_KNOBS
    return not (
        rt.interpret
        or rt.debug
        or _IS_COMPILING()
        or _hook_is_active(rt.launch_enter_hook)
        or _hook_is_active(rt.launch_exit_hook)
        or _hook_is_active(rt.add_stages_inspection_hook)
        or _COMP_KNOBS.instrumentation_mode
        or jit_fn.pre_run_hooks
    )


def _globals_are_immutable(jit_fn: JITFunction) -> bool:
    if not jit_fn.used_global_vals:
        return True
    return all(
        isinstance(val, (JITFunction, tl.constexpr))
        or bool(getattr(val, "__triton_builtin__", False))
        or bool(getattr(val, "_triton_builtin", False))
        or bool(getattr(val, "is_builtin", False))
        for val, _ in jit_fn.used_global_vals.values()
    )


def _bound_prefix_matches(bound_vals: tuple, runtime_args: tuple) -> bool:
    if len(bound_vals) < len(runtime_args):
        return False
    for bound, raw in zip(bound_vals, runtime_args, strict=False):
        if isinstance(raw, torch.Tensor) or raw is None:
            if bound is not raw:
                return False
        elif type(bound) is not type(raw) or bound != raw:
            return False
    return True


def _evict_stale_device_cache(cached_dev_cache) -> None:
    stale = [k for k, v in _compiled_launches.items() if v[-1] is cached_dev_cache]
    for k in stale:
        _compiled_launches.pop(k, None)
        _c_launches.pop(k, None)


def clear_triton_launch_cache() -> None:
    """Drop all cached direct-launch handles (for tests)."""
    _compiled_launches.clear()
    _c_launches.clear()


def try_direct_launch(
    jit_fn: JITFunction,
    gx: int,
    gy: int,
    gz: int,
    cache_key: tuple,
    device_index: int,
    ptr_align_or: int,
    runtime_args: tuple,
    *,
    _c_get=_c_launches.get,
    _all_get=_compiled_launches.get,
    _rt=_RT_KNOBS,
    _comp=_COMP_KNOBS,
    _is_compiling=_IS_COMPILING,
    _cuda_mod=torch.cuda,
    _c_get_dev=_C_GET_DEVICE,
    _c_get_stream=_C_GET_RAW_STREAM,
    _orig_dev=_ORIG_CURRENT_DEVICE,
    _orig_stream=_ORIG_CURRENT_STREAM,
    _orig_enter=_ORIG_ENTER_HOOK,
    _orig_exit=_ORIG_EXIT_HOOK,
    _orig_stages=_ORIG_STAGES_HOOK,
    _ec=_enter_calls,
    _xc=_exit_calls,
    _sc=_stages_calls,
) -> bool:
    """Execute ``jit_fn`` directly via its cached ``CompiledKernel`` C launcher without building ``constexpr_kwargs``
    or a grid tuple; returns ``True`` on cache hit (or empty grid) and ``False`` when the caller must fall back."""
    if device_index < 0 or ptr_align_or != 0:
        return False
    c_entry = _c_get(cache_key)
    if c_entry is not None:
        c_launch, fn_handle, coop, pdl, packed_meta, arg_ann, k_sig, tail, hooks, dev_caches, bins, cached_dev = (
            c_entry
        )
        if hooks or _rt.interpret or _rt.debug or _is_compiling() or _comp.instrumentation_mode:
            return False
        if (
            _rt.launch_enter_hook is not _orig_enter
            or _ec
            or _rt.launch_exit_hook is not _orig_exit
            or _xc
            or _rt.add_stages_inspection_hook is not _orig_stages
            or _sc
        ) and (
            _hook_is_active(_rt.launch_enter_hook)
            or _hook_is_active(_rt.launch_exit_hook)
            or _hook_is_active(_rt.add_stages_inspection_hook)
        ):
            return False
        cur_dev = (
            _c_get_dev()
            if (_c_get_dev is not None and _cuda_mod.current_device is _orig_dev)
            else _cuda_mod.current_device()
        )
        if device_index != cur_dev:
            return False
        if dev_caches.get(device_index) is not cached_dev or not bins:
            _evict_stale_device_cache(cached_dev)
            return False
        if gx <= 0 or gy <= 0 or gz <= 0:
            return True
        stream = (
            _c_get_stream(device_index)
            if (_c_get_stream is not None and _cuda_mod.current_stream is _orig_stream)
            else _cuda_mod.current_stream(device_index).cuda_stream
        )
        c_launch(
            gx,
            gy,
            gz,
            stream,
            fn_handle,
            coop,
            pdl,
            packed_meta,
            None,
            None,
            None,
            None,
            None,
            arg_ann,
            k_sig,
            runtime_args + tail if tail else runtime_args,
        )
        return True
    entry = _all_get(cache_key)
    if entry is None:
        return False
    if (
        _rt.interpret
        or _rt.debug
        or _is_compiling()
        or _comp.instrumentation_mode
        or getattr(jit_fn, "pre_run_hooks", True)
    ):
        return False
    if (
        _rt.launch_enter_hook is not _orig_enter
        or _ec
        or _rt.launch_exit_hook is not _orig_exit
        or _xc
        or _rt.add_stages_inspection_hook is not _orig_stages
        or _sc
    ) and (
        _hook_is_active(_rt.launch_enter_hook)
        or _hook_is_active(_rt.launch_exit_hook)
        or _hook_is_active(_rt.add_stages_inspection_hook)
    ):
        return False
    cur_dev = (
        _c_get_dev()
        if (_c_get_dev is not None and _cuda_mod.current_device is _orig_dev)
        else _cuda_mod.current_device()
    )
    if device_index != cur_dev:
        return False
    bins = entry[-2]
    cached_dev = entry[-1]
    if jit_fn.device_caches.get(device_index) is not cached_dev or (bins is not None and not bins):
        _evict_stale_device_cache(cached_dev)
        return False
    if gx <= 0 or gy <= 0 or gz <= 0:
        return True
    stream = (
        _c_get_stream(device_index)
        if (_c_get_stream is not None and _cuda_mod.current_stream is _orig_stream)
        else _cuda_mod.current_stream(device_index).cuda_stream
    )
    if entry[0]:
        _, c_launch, fn_handle, coop, pdl, packed_meta, arg_ann, k_sig, tail, _, _, _ = entry
        c_launch(
            gx,
            gy,
            gz,
            stream,
            fn_handle,
            coop,
            pdl,
            packed_meta,
            None,
            None,
            None,
            None,
            None,
            arg_ann,
            k_sig,
            runtime_args + tail if tail else runtime_args,
        )
        return True
    _, run, fn_handle, packed_meta, tail, _, _, _ = entry
    run(gx, gy, gz, stream, fn_handle, packed_meta, None, None, None, *runtime_args, *tail)
    return True


def try_launch_triton_cached(
    jit_fn: JITFunction,
    grid: tuple[int, ...],
    cache_key: tuple,
    device_index: int,
    ptr_align_or: int,
    runtime_args: tuple,
) -> bool:
    """Attempt the cached direct ``CompiledKernel`` C-launcher fast path without allocating ``constexpr_kwargs``;
    returns ``True`` if launched (or empty grid), ``False`` when the caller must invoke ``launch_triton_kernel``."""
    n_grid = len(grid)
    return try_direct_launch(
        jit_fn,
        grid[0],
        grid[1] if n_grid > 1 else 1,
        grid[2] if n_grid > 2 else 1,
        cache_key,
        device_index,
        ptr_align_or,
        runtime_args,
    )


def launch_triton_kernel(
    jit_fn: JITFunction,
    grid: tuple[int, ...],
    cache_key: tuple,
    device_index: int,
    ptr_align_or: int,
    runtime_args: tuple,
    constexpr_kwargs: dict,
) -> None:
    """Launch ``jit_fn`` directly via its cached ``CompiledKernel`` C launcher when ``ptr_align_or == 0`` and no
    Triton runtime hooks are active; otherwise delegate to ``jit_fn[grid](*runtime_args, **constexpr_kwargs)``."""
    n_grid = len(grid)
    if try_direct_launch(
        jit_fn,
        grid[0],
        grid[1] if n_grid > 1 else 1,
        grid[2] if n_grid > 2 else 1,
        cache_key,
        device_index,
        ptr_align_or,
        runtime_args,
    ):
        return

    kernel = jit_fn[grid](*runtime_args, **constexpr_kwargs)
    if (
        device_index >= 0
        and ptr_align_or == 0
        and isinstance(kernel, CompiledKernel)
        and _direct_launch_allowed(jit_fn)
        and _globals_are_immutable(jit_fn)
        and torch.cuda.is_available()
        and device_index == _current_cuda_device()
    ):
        device_cache = jit_fn.device_caches.get(device_index)
        if device_cache is None or len(device_cache) <= 4 or device_cache[4] is None:
            return
        bins = device_cache[0] if isinstance(device_cache, (tuple, list)) and device_cache else None
        binder = device_cache[4]
        bound_args, _, _ = binder(*runtime_args, **constexpr_kwargs)
        bound_vals = tuple(bound_args.values())
        if not _bound_prefix_matches(bound_vals, runtime_args):
            return
        tail = bound_vals[len(runtime_args) :]
        run = kernel.run
        if (
            hasattr(run, "launch")
            and hasattr(run, "launch_cooperative_grid")
            and hasattr(run, "launch_pdl")
            and hasattr(run, "arg_annotations")
            and hasattr(run, "kernel_signature")
            and getattr(run, "global_scratch_size", 1) == 0
            and getattr(run, "profile_scratch_size", 1) == 0
        ):
            _compiled_launches[cache_key] = (
                True,
                run.launch,
                kernel.function,
                run.launch_cooperative_grid,
                run.launch_pdl,
                kernel.packed_metadata,
                run.arg_annotations,
                run.kernel_signature,
                tail,
                kernel,
                bins,
                device_cache,
            )
            _c_launches[cache_key] = (
                run.launch,
                kernel.function,
                run.launch_cooperative_grid,
                run.launch_pdl,
                kernel.packed_metadata,
                run.arg_annotations,
                run.kernel_signature,
                tail,
                jit_fn.pre_run_hooks,
                jit_fn.device_caches,
                bins if bins is not None else _NONEMPTY_SENTINEL,
                device_cache,
            )
        else:
            _c_launches.pop(cache_key, None)
            _compiled_launches[cache_key] = (
                False,
                run,
                kernel.function,
                kernel.packed_metadata,
                tail,
                kernel,
                bins,
                device_cache,
            )
