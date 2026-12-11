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
        self.device_caches = {0: ({"bin": compiled}, None, None, None, self._binder)}

    def _binder(self, *args, **kwargs):
        bound = {f"a{i}": v for i, v in enumerate(args)}
        for j, v in enumerate(self._tail):
            bound[f"c{j}"] = v
        return bound, [], {}

    def __getitem__(self, grid):
        def _invoke(*args, **kwargs):
            self._calls.append(("jit_fallback", grid, args, kwargs))
            if 0 not in self.device_caches:
                self.device_caches[0] = ({"bin": self._compiled}, None, None, None, self._binder)
            elif not self.device_caches[0][0]:
                self.device_caches[0][0]["bin"] = self._compiled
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

    # Removing the hook restores the direct C launcher fast path.
    triton_launch.launch_triton_kernel(fake_jit, (32,), key, 0, 0, (t0, 4096), {"BLOCK_H": 4096, "EVEN_H": True})
    assert len(calls) == 5 and calls[4][0] == "c_launch"

    # Zero grid dimension returns early without calling C launcher.
    triton_launch.launch_triton_kernel(fake_jit, (0, 2), key, 0, 0, (t0, 4096), {"BLOCK_H": 4096, "EVEN_H": True})
    assert len(calls) == 5

    # try_launch_triton_cached hits directly without constexpr_kwargs.
    assert triton_launch.try_launch_triton_cached(fake_jit, (16,), key, 0, 0, (t0, 4096))
    assert len(calls) == 6 and calls[5][0] == "c_launch"

    # Clearing Triton's device_caches or its binary dict invalidates the cached direct launcher cleanly.
    fake_jit.device_caches.clear()
    assert not triton_launch.try_launch_triton_cached(fake_jit, (16,), key, 0, 0, (t0, 4096))
    triton_launch.launch_triton_kernel(fake_jit, (16,), key, 0, 0, (t0, 4096), {"BLOCK_H": 4096, "EVEN_H": True})
    assert len(calls) == 7 and calls[6][0] == "jit_fallback"
    assert triton_launch.try_launch_triton_cached(fake_jit, (16,), key, 0, 0, (t0, 4096))
    assert len(calls) == 8 and calls[7][0] == "c_launch"

    fake_jit.device_caches[0][0].clear()
    assert not triton_launch.try_launch_triton_cached(fake_jit, (16,), key, 0, 0, (t0, 4096))
    triton_launch.launch_triton_kernel(fake_jit, (16,), key, 0, 0, (t0, 4096), {"BLOCK_H": 4096, "EVEN_H": True})
    assert len(calls) == 9 and calls[8][0] == "jit_fallback"

    # Clearing the cache forces a JIT miss again.
    triton_launch.clear_triton_launch_cache()
    triton_launch.launch_triton_kernel(fake_jit, (32,), key, 0, 0, (t0, 4096), {"BLOCK_H": 4096, "EVEN_H": True})
    assert len(calls) == 10 and calls[9][0] == "jit_fallback"
    triton_launch.clear_triton_launch_cache()


def test_direct_launch_fallback_paths_and_safety_guards(monkeypatch):
    triton_launch.clear_triton_launch_cache()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: SimpleNamespace(cuda_stream=777))
    t0 = torch.zeros(16, dtype=torch.bfloat16)

    # Scratch-using launcher falls back to the generic `run(...)` cached path (entry[0] == False).
    calls: list = []

    class _ScratchRun:
        global_scratch_size = 64
        profile_scratch_size = 0

        def launch(self, *args) -> None:
            calls.append(("c_launch", args))

        def __call__(self, *args) -> None:
            calls.append(("run_call", args))

    scratch_jit = _FakeJit(_FakeCompiledKernel(_ScratchRun()), calls, constexpr_tail=(128,))
    key_scratch = (scratch_jit, 0)
    triton_launch.launch_triton_kernel(scratch_jit, (4,), key_scratch, 0, 0, (t0, 16), {"BLOCK": 128})
    triton_launch.launch_triton_kernel(scratch_jit, (8,), key_scratch, 0, 0, (t0, 16), {"BLOCK": 128})
    assert [c[0] for c in calls] == ["jit_fallback", "run_call"]

    # Wrong device index / CPU (-1) / interpret / pre_run_hooks / mutable globals all refuse caching or bypass.
    calls2: list = []
    jit2 = _FakeJit(_FakeCompiledKernel(_FakeCudaLauncher(calls2)), calls2, constexpr_tail=(128,))
    triton_launch.launch_triton_kernel(jit2, (4,), (jit2, -1), -1, 0, (t0, 16), {"BLOCK": 128})
    triton_launch.launch_triton_kernel(jit2, (4,), (jit2, 1), 1, 0, (t0, 16), {"BLOCK": 128})
    assert all(c[0] == "jit_fallback" for c in calls2)
    assert (jit2, -1) not in triton_launch._compiled_launches and (jit2, 1) not in triton_launch._compiled_launches

    jit2.used_global_vals = {"MUTABLE": (42, None)}
    triton_launch.launch_triton_kernel(jit2, (4,), (jit2, 0), 0, 0, (t0, 16), {"BLOCK": 128})
    assert (jit2, 0) not in triton_launch._compiled_launches

    jit2.used_global_vals = {"BUILTIN": (SimpleNamespace(__triton_builtin__=True), None)}
    triton_launch.launch_triton_kernel(jit2, (4,), (jit2, 0), 0, 0, (t0, 16), {"BLOCK": 128})
    assert (jit2, 0) in triton_launch._compiled_launches

    jit2.pre_run_hooks.append(lambda *a, **k: None)
    triton_launch.launch_triton_kernel(jit2, (4,), (jit2, 0), 0, 0, (t0, 16), {"BLOCK": 128})
    assert calls2[-1][0] == "jit_fallback"
    jit2.pre_run_hooks.clear()

    monkeypatch.setattr(triton.knobs.runtime, "interpret", True)
    triton_launch.launch_triton_kernel(jit2, (4,), (jit2, 0), 0, 0, (t0, 16), {"BLOCK": 128})
    assert calls2[-1][0] == "jit_fallback"
    monkeypatch.setattr(triton.knobs.runtime, "interpret", False)

    assert not triton_launch._bound_prefix_matches((t0, 1.0), (t0, 1))
    assert triton_launch._bound_prefix_matches((t0, 1, 128), (t0, 1))
    triton_launch.clear_triton_launch_cache()


def test_supports_pdl_gates_on_env_interpret_and_sm90(monkeypatch):
    monkeypatch.setattr(triton_launch, "device_compute_capability", lambda dev: (9, 0) if dev == 0 else (8, 0))
    monkeypatch.setattr(triton.knobs.runtime, "interpret", False)
    monkeypatch.setenv("HALO_TRITON_PDL", "1")
    assert triton_launch.supports_pdl(0) is True
    assert triton_launch.supports_pdl(1) is False

    monkeypatch.setenv("HALO_TRITON_PDL", "0")
    assert triton_launch.supports_pdl(0) is False

    monkeypatch.setenv("HALO_TRITON_PDL", "1")
    monkeypatch.setattr(triton.knobs.runtime, "interpret", True)
    assert triton_launch.supports_pdl(0) is False
    monkeypatch.setattr(triton.knobs.runtime, "interpret", False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
