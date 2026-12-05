#!/usr/bin/env python
"""CPU tests for the bit-exact Triton direct C-launcher cache (specialization keys, alignment isolation, constexpr
filtering, hook/kill-switch fallbacks)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from halo.kernels import triton_launch


class _FakeTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, ptr: int, dtype: torch.dtype = torch.bfloat16, device_index: int = 0):
        t = torch.empty(1, dtype=dtype).as_subclass(cls)
        t._fake_ptr = ptr
        t._fake_device_index = device_index
        return t

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self._fake_device_index)

    def data_ptr(self) -> int:
        return self._fake_ptr


class _FakeJITKernel(triton_launch.JITFunction):
    def __init__(self, arg_names: tuple[str, ...], do_not_specialize: tuple[str, ...] = ()):
        self.arg_names = list(arg_names)
        self.do_not_specialize = list(do_not_specialize)
        self.do_not_specialize_on_alignment = []
        self.pre_run_hooks = []
        self.jit_calls: list[tuple] = []
        self.c_run_calls: list[tuple] = []

    def __getitem__(self, grid):
        def _invoke(*args, **kwargs):
            self.jit_calls.append((grid, args, kwargs))
            sig = {}
            for name, arg in zip(self.arg_names, args, strict=False):
                if arg is None:
                    continue  # Triton may omit None args from src.signature entirely
                if isinstance(arg, int) and not isinstance(arg, bool) and name not in self.do_not_specialize and arg == 1:
                    sig[name] = "constexpr"
                else:
                    sig[name] = "runtime"
            fn_token = f"cu_fn_{len(self.jit_calls)}"
            meta_token = f"meta_{len(self.jit_calls)}"

            def _c_run(*c_args):
                self.c_run_calls.append(c_args)

            return SimpleNamespace(
                run=_c_run,
                function=fn_token,
                packed_metadata=meta_token,
                src=SimpleNamespace(signature=sig),
                metadata=SimpleNamespace(tensormaps_info=()),
            )

        return _invoke


def test_direct_launch_hits_cache_and_filters_none_constexpr(monkeypatch):
    triton_launch.reset_direct_launch_cache()
    monkeypatch.setattr(triton_launch, "_get_current_raw_stream", lambda dev: 0x1000 + dev)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.delenv("HALO_TRITON_DIRECT_LAUNCH", raising=False)

    kernel = _FakeJITKernel(("x_ptr", "opt_ptr", "n_rows"), do_not_specialize=("n_rows",))
    x = _FakeTensor(0x100, torch.bfloat16)

    # First call: miss -> JIT compiles & populates direct cache.
    triton_launch.launch_triton_kernel(kernel, (8, 2), (x, None, 128), constexprs=(("BLOCK", 64),), num_warps=4)
    assert len(kernel.jit_calls) == 1
    assert len(kernel.c_run_calls) == 0

    # Second call with same specialization & different n_rows: cache hit -> c_run passes all non-constexpr args verbatim.
    triton_launch.launch_triton_kernel(kernel, (16, 3), (x, None, 256), constexprs=(("BLOCK", 64),), num_warps=4)
    assert len(kernel.jit_calls) == 1
    assert len(kernel.c_run_calls) == 1
    g0, g1, g2, stream, fn, packed, lmeta, enter_h, exit_h, *rargs = kernel.c_run_calls[0]
    assert (g0, g1, g2, stream, fn, packed) == (16, 3, 1, 0x1000, "cu_fn_1", "meta_1")
    assert (lmeta, enter_h, exit_h) == (None, None, None)
    assert rargs == [x, None, 256]

    stats = triton_launch.get_direct_launch_stats()
    assert stats["misses"] == 1 and stats["hits"] == 1


def test_direct_launch_isolates_tensor_alignment(monkeypatch):
    triton_launch.reset_direct_launch_cache()
    monkeypatch.setattr(triton_launch, "_get_current_raw_stream", lambda dev: 0x2000)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    kernel = _FakeJITKernel(("x_ptr", "n_rows"), do_not_specialize=("n_rows",))
    aligned = _FakeTensor(0x100, torch.bfloat16)
    unaligned = _FakeTensor(0x102, torch.bfloat16)

    triton_launch.launch_triton_kernel(kernel, (4,), (aligned, 64))
    triton_launch.launch_triton_kernel(kernel, (4,), (unaligned, 64))
    assert len(kernel.jit_calls) == 2  # distinct compilation for misaligned pointer

    triton_launch.launch_triton_kernel(kernel, (4,), (aligned, 128))
    triton_launch.launch_triton_kernel(kernel, (4,), (unaligned, 128))
    assert len(kernel.jit_calls) == 2
    assert kernel.c_run_calls[0][4] == "cu_fn_1"
    assert kernel.c_run_calls[1][4] == "cu_fn_2"


def test_direct_launch_respects_kill_switch_and_hooks(monkeypatch):
    triton_launch.reset_direct_launch_cache()
    monkeypatch.setattr(triton_launch, "_get_current_raw_stream", lambda dev: 0x3000)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    kernel = _FakeJITKernel(("x_ptr",), do_not_specialize=())
    x = _FakeTensor(0x100, torch.bfloat16)

    # Populate cache first.
    triton_launch.launch_triton_kernel(kernel, (4,), (x,))
    assert len(kernel.jit_calls) == 1

    # Kill switch bypasses cache.
    monkeypatch.setenv("HALO_TRITON_DIRECT_LAUNCH", "0")
    triton_launch.launch_triton_kernel(kernel, (4,), (x,))
    assert len(kernel.jit_calls) == 2
    assert len(kernel.c_run_calls) == 0

    # Active pre_run_hooks bypasses cache even when enabled.
    monkeypatch.setenv("HALO_TRITON_DIRECT_LAUNCH", "1")
    kernel.pre_run_hooks.append(lambda *a, **k: None)
    triton_launch.launch_triton_kernel(kernel, (4,), (x,))
    assert len(kernel.jit_calls) == 3
    assert len(kernel.c_run_calls) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
