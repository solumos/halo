"""CPU unit tests for ``halo/kernels/triton_launch.py`` direct ``CompiledKernel`` caching and safety fallbacks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import triton
from triton.compiler import CompiledKernel

from halo.kernels import triton_launch


class _FakeCudaLauncher:
    global_scratch_size = 0
    profile_scratch_size = 0
    launch_cooperative_grid = False
    launch_pdl = True
    arg_annotations = ("*bf16", "i32")
    kernel_signature = "fake_sig"

    def __init__(self, calls: list) -> None:
        self._calls = calls

    def launch(self, *args) -> None:
        self._calls.append(("c_launch", args))


class _FakeCompiledKernel(CompiledKernel):
    """Subclass of ``CompiledKernel`` so ``isinstance`` passes without CUDA driver initialization."""

    def __init__(self, run_obj) -> None:
        self.function = 0xDEADBEEF
        self.packed_metadata = ("meta",)
        self._run_obj = run_obj

    @property
    def run(self):
        return self._run_obj


class _FakeJit:
    def __init__(self, compiled: _FakeCompiledKernel, calls: list, *, constexpr_tail: tuple = (128, True)) -> None:
        self.pre_run_hooks: list = []
        self.used_global_vals: dict = {}
        self._compiled = compiled
        self._calls = calls
        self._tail = constexpr_tail
        self.device_caches = {0: ({"k": compiled}, None, None, None, self._binder)}

    def _binder(self, *args, **kwargs):
        bound = {f"a{i}": v for i, v in enumerate(args)}
        for j, v in enumerate(self._tail):
            bound[f"c{j}"] = v
        return bound, [], {}

    def __getitem__(self, grid):
        def _invoke(*args, **kwargs):
            self._calls.append(("jit_fallback", grid, args, kwargs))
            return self._compiled

        return _invoke


def test_direct_launch_caches_on_aligned_hit_and_bypasses_on_unaligned_or_hooks(monkeypatch):
    triton_launch.clear_triton_launch_cache()
    calls: list = []
    fake_launcher = _FakeCudaLauncher(calls)
    fake_kernel = _FakeCompiledKernel(fake_launcher)
    fake_jit = _FakeJit(fake_kernel, calls, constexpr_tail=(4096, True))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: SimpleNamespace(cuda_stream=777))

    t0 = torch.zeros(16, dtype=torch.bfloat16)
    key = (fake_jit, 0, torch.bfloat16, 4096)

    # Call 1 (miss): runs standard JIT path and populates direct C launcher cache.
    triton_launch.launch_triton_kernel(fake_jit, (8, 2), key, 0, 0, (t0, 4096), {"BLOCK_H": 4096, "EVEN_H": True})
    assert len(calls) == 1 and calls[0][0] == "jit_fallback"

    # Call 2 (hit): bypasses JIT binder and calls C launcher directly with trailing constexprs.
    triton_launch.launch_triton_kernel(fake_jit, (16, 3), key, 0, 0, (t0, 4096), {"BLOCK_H": 4096, "EVEN_H": True})
    assert len(calls) == 2 and calls[1][0] == "c_launch"
    c_args = calls[1][1]
    assert c_args[:6] == (16, 3, 1, 777, 0xDEADBEEF, False)
    assert c_args[-1] == (t0, 4096, 4096, True)

    # Unaligned pointers must bypass cache and run full JIT path.
    triton_launch.launch_triton_kernel(fake_jit, (16,), key, 0, 4, (t0, 4096), {"BLOCK_H": 4096, "EVEN_H": True})
    assert len(calls) == 3 and calls[2][0] == "jit_fallback"

    # Adding a hook to Triton's HookChain OR replacing the hook attribute must bypass cache cleanly.
    hook = lambda *a: None  # noqa: E731
    if hasattr(triton.knobs.runtime.launch_enter_hook, "add"):
        triton.knobs.runtime.launch_enter_hook.add(hook)
        try:
            triton_launch.launch_triton_kernel(
                fake_jit, (16,), key, 0, 0, (t0, 4096), {"BLOCK_H": 4096, "EVEN_H": True}
            )
            assert len(calls) == 4 and calls[3][0] == "jit_fallback"
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(hook)
    else:
        monkeypatch.setattr(triton.knobs.runtime, "launch_enter_hook", hook)
        triton_launch.launch_triton_kernel(fake_jit, (16,), key, 0, 0, (t0, 4096), {"BLOCK_H": 4096, "EVEN_H": True})
        assert len(calls) == 4 and calls[3][0] == "jit_fallback"

    # Removing the hook restores the direct C launcher fast path, including zero-dict try_direct_launch.
    triton_launch.launch_triton_kernel(fake_jit, (32,), key, 0, 0, (t0, 4096), {"BLOCK_H": 4096, "EVEN_H": True})
    assert len(calls) == 5 and calls[4][0] == "c_launch"
    assert triton_launch.try_direct_launch(fake_jit, 64, 2, 1, key, 0, 0, (t0, 4096)) is True
    assert len(calls) == 6 and calls[5][0] == "c_launch" and calls[5][1][:3] == (64, 2, 1)
    assert triton_launch.try_direct_launch(fake_jit, 64, 1, 1, key, 0, 4, (t0, 4096)) is False

    # Clearing the Triton ``bins`` dict in place invalidates and evicts the cached direct launch entry.
    fake_jit.device_caches[0][0].clear()
    assert triton_launch.try_direct_launch(fake_jit, 64, 1, 1, key, 0, 0, (t0, 4096)) is False
    assert key not in triton_launch._compiled_launches

    # A mock launcher lacking ``pre_run_hooks`` (e.g. optimizer unit-test recorder) falls back cleanly.
    mock_calls: list = []

    class _MockRecorder:
        def __getitem__(self, grid):
            def _invoke(*args, **kwargs):
                mock_calls.append((grid, args, kwargs))

            return _invoke

    recorder = _MockRecorder()
    assert triton_launch.try_direct_launch(recorder, 4, 1, 1, (recorder, 0), 0, 0, (t0,)) is False
    triton_launch.launch_triton_kernel(recorder, (4,), (recorder, 0), 0, 0, (t0,), {"FLAG": True})
    assert mock_calls == [((4,), (t0,), {"FLAG": True})]

    triton_launch.clear_triton_launch_cache()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
