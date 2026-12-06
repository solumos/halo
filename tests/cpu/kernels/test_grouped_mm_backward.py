"""The ``halo/kernels/grouped_mm.py`` autograd wrapper, with a CPU reference for the CUDA-only ``F.grouped_mm``.
The reference enforces the kernel's matching-dtype and int32-offsets contracts, so a leak fails as on device."""

import pytest
import torch
import torch.nn.functional

from halo.kernels.grouped_mm import grouped_mm


def _reference_grouped_mm(mat_a, mat_b, offs=None):
    """Mimics the kernel's contracts."""
    if mat_a.dtype != mat_b.dtype:
        raise RuntimeError(f"grouped_mm requires matching operand dtypes, got {mat_a.dtype} vs {mat_b.dtype}")
    assert offs is not None and offs.dtype == torch.int32
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    spans = list(zip(starts, ends, strict=True))
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(spans)], dim=0)
    if mat_a.dim() == 2 and mat_b.dim() == 2:
        # Offsets segment the shared dim (a's dim-1, b's dim-0) → stacked per-group [M, N].
        return torch.stack([mat_a[:, s:e] @ mat_b[s:e] for s, e in spans], dim=0)
    raise AssertionError(f"unexpected reference shapes: {mat_a.shape} x {mat_b.shape}")


@pytest.fixture(autouse=True)
def _patch_grouped_mm(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)


def _inputs():
    torch.manual_seed(0)
    mat_a = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    mat_b = torch.randn(2, 8, 4, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([3, 6], dtype=torch.int64)  # int64 on purpose: forward must normalize to int32.
    return mat_a, mat_b, offs


def test_int64_offsets_are_normalized_and_grads_keep_input_dtype():
    mat_a, mat_b, offs = _inputs()
    out = grouped_mm(mat_a, mat_b, offs=offs)
    assert out.dtype == torch.bfloat16
    out.float().sum().backward()
    assert mat_a.grad is not None and mat_a.grad.dtype == torch.bfloat16
    assert mat_b.grad is not None and mat_b.grad.dtype == torch.bfloat16


def test_frozen_operand_is_not_saved_for_backward():
    mat_a, mat_b, offs = _inputs()
    ref_a = mat_a.detach().clone().requires_grad_(True)
    ref_b = mat_b.detach().clone().requires_grad_(True)
    grouped_mm(ref_a, ref_b, offs=offs).float().sum().backward()

    # Frozen weights (LoRA): mat_a is never read in backward and must not be pinned.
    frozen_b = mat_b.detach().clone().requires_grad_(False)
    live_a = mat_a.detach().clone().requires_grad_(True)
    saved: list[int] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(t.data_ptr()), t)[1], lambda t: t):
        out = grouped_mm(live_a, frozen_b, offs=offs)
    assert live_a.data_ptr() not in saved, "mat_a was saved even though mat_b is frozen"
    assert frozen_b.data_ptr() in saved
    out.float().sum().backward()
    assert torch.equal(live_a.grad, ref_a.grad)

    # Frozen activations: mat_b is never read in backward and must not be pinned.
    frozen_a = mat_a.detach().clone().requires_grad_(False)
    live_b = mat_b.detach().clone().requires_grad_(True)
    saved.clear()
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(t.data_ptr()), t)[1], lambda t: t):
        out = grouped_mm(frozen_a, live_b, offs=offs)
    assert live_b.data_ptr() not in saved, "mat_b was saved even though mat_a is frozen"
    assert frozen_a.data_ptr() in saved
    out.float().sum().backward()
    assert torch.equal(live_b.grad, ref_b.grad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
