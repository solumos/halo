#!/usr/bin/env python
"""CPU tests for ``halo.kernels.indexed_scale``."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.indexed_scale import indexed_scale, supports_indexed_scale

pytestmark = pytest.mark.cpu


def test_indexed_scale_matches_eager_forward_and_backward():
    torch.manual_seed(0)
    values = torch.randn(64, 8, dtype=torch.float64, requires_grad=True)
    scale = torch.randn(32, dtype=torch.float64, requires_grad=True)
    indices = torch.randint(0, 32, (64, 8), dtype=torch.long)
    grad = torch.randn(64, 8, dtype=torch.float64)

    out = indexed_scale(values, scale, indices)
    out.backward(grad)
    dv, ds = values.grad.clone(), scale.grad.clone()

    v_ref = values.detach().clone().requires_grad_(True)
    s_ref = scale.detach().clone().requires_grad_(True)
    ref = v_ref * s_ref[indices]
    ref.backward(grad)

    torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(dv, v_ref.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ds, s_ref.grad, rtol=1e-12, atol=1e-12)


def test_supports_indexed_scale_rejects_cpu_and_mismatched_shapes():
    values = torch.randn(8, 4)
    scale = torch.randn(16)
    indices = torch.randint(0, 16, (8, 4))
    assert not supports_indexed_scale(values, scale, indices)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
