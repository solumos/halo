"""Direct ``CompiledKernel`` launch cache for hot Triton kernels, bypassing ``JITFunction.run``'s per-call binder
and cache-key construction on steady-state 16-byte-aligned CUDA dispatches while falling back automatically when
pointers are unaligned, ``TRITON_INTERPRET`` is active, or any Triton runtime/compilation hook is installed."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.compiler import CompiledKernel
from triton.runtime.jit import JITFunction

_compiled_launches: dict[tuple, tuple] = {}
_RT_KNOBS = triton.knobs.runtime
_COMP_KNOBS = triton.knobs.compilation
_IS_COMPILING = torch.compiler.is_compiling
_ORIG_CURRENT_DEVICE = torch.cuda.current_device
_ORIG_CURRENT_STREAM = torch.cuda.current_stream
_C_GET_DEVICE = getattr(torch._C, "_cuda_getDevice", None)
_C_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _current_cuda_device() -> int:
    if _C_GET_DEVICE is not None and torch.cuda.current_device is _ORIG_CURRENT_DEVICE:
        return _C_GET_DEVICE()
    return torch.cuda.current_device()


def _current_raw_stream(device_index: int) -> int:
    if _C_GET_RAW_STREAM is not None and torch.cuda.current_stream is _ORIG_CURRENT_STREAM:
        return _C_GET_RAW_STREAM(device_index)
    return torch.cuda.current_stream(device_index).cuda_stream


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


def _device_cache_live(jit_fn: JITFunction, device_index: int, cached_dev_cache) -> bool:
    cur = jit_fn.device_caches.get(device_index)
    if cur is not cached_dev_cache:
        return False
    bins = cached_dev_cache[0]
    if bins is not None and len(bins) == 0:
        stale = [k for k, v in _compiled_launches.items() if v[-1] is cached_dev_cache]
        for k in stale:
            _compiled_launches.pop(k, None)
        return False
    return True


def clear_triton_launch_cache() -> None:
    """Drop all cached direct-launch handles (for tests)."""
    _compiled_launches.clear()


def try_direct_launch(
    jit_fn: JITFunction,
    gx: int,
    gy: int,
    gz: int,
    cache_key: tuple,
    device_index: int,
    ptr_align_or: int,
    runtime_args: tuple,
) -> bool:
    """Execute ``jit_fn`` directly via its cached ``CompiledKernel`` C launcher without building ``constexpr_kwargs``
    or a grid tuple; returns ``True`` on cache hit (or empty grid) and ``False`` when the caller must fall back."""
    if device_index < 0 or ptr_align_or != 0:
        return False
    entry = _compiled_launches.get(cache_key)
    if entry is None:
        return False
    rt = _RT_KNOBS
    if rt.interpret or rt.debug or _IS_COMPILING() or _COMP_KNOBS.instrumentation_mode or jit_fn.pre_run_hooks:
        return False
    for hook in (rt.launch_enter_hook, rt.launch_exit_hook, rt.add_stages_inspection_hook):
        if hook is not None:
            calls = getattr(hook, "calls", None)
            if calls is None or calls:
                return False
    cur_dev = (
        _C_GET_DEVICE()
        if (_C_GET_DEVICE is not None and torch.cuda.current_device is _ORIG_CURRENT_DEVICE)
        else torch.cuda.current_device()
    )
    if device_index != cur_dev or not _device_cache_live(jit_fn, device_index, entry[-1]):
        return False
    if gx <= 0 or gy <= 0 or gz <= 0:
        return True
    stream = (
        _C_GET_RAW_STREAM(device_index)
        if (_C_GET_RAW_STREAM is not None and torch.cuda.current_stream is _ORIG_CURRENT_STREAM)
        else torch.cuda.current_stream(device_index).cuda_stream
    )
    if entry[0]:
        _, c_launch, fn_handle, coop, pdl, packed_meta, arg_ann, k_sig, tail, _, _ = entry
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
    _, run, fn_handle, packed_meta, tail, _, _ = entry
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
                device_cache,
            )
        else:
            _compiled_launches[cache_key] = (
                False,
                run,
                kernel.function,
                kernel.packed_metadata,
                tail,
                kernel,
                device_cache,
            )
