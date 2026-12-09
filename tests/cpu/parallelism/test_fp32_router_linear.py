"""FP32 router linear drops saving an FP32 ``[T, H]`` copy while matching ``F.linear(x.float(), w.float(), b)``."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.routing import (
    _router_chunk_rows,
    fp32_router_linear,
)
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPSharedExpertsMoELayerBase


def _collect_saved_tensors(fn) -> tuple[list[torch.Tensor], torch.Tensor]:
    saved: list[torch.Tensor] = []

    def _pack(t: torch.Tensor) -> torch.Tensor:
        saved.append(t)
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        out = fn()
    return saved, out


@pytest.mark.parametrize("n_rows", (32, 1152), ids=("single_chunk", "multi_chunk"))
@pytest.mark.parametrize("in_dtype", (torch.bfloat16, torch.float16), ids=("bf16", "fp16"))
@pytest.mark.parametrize("with_bias", (False, True), ids=("no_bias", "with_bias"))
@pytest.mark.parametrize("force_fp32", (False, True), ids=("fp32_w", "bf16_w_force_fp32"))
def test_fp32_router_linear_drops_saved_fp32_input_and_matches_eager(n_rows, in_dtype, with_bias, force_fp32):
    """Both single-chunk and multi-chunk paths drop the FP32 ``[T, H]`` saved tensor and match eager FP32 linear."""
    torch.manual_seed(0)
    # Pick H large enough that 1152 > _router_chunk_rows(H) (at H=16384, chunk=1024), and small for 32.
    hidden = 16384 if n_rows > 1024 else 64
    if n_rows > 1024:
        assert n_rows > _router_chunk_rows(hidden)
    n_experts = 8
    w_dtype = in_dtype if force_fp32 else torch.float32

    x0 = torch.randn(n_rows, hidden, dtype=in_dtype)
    w0 = torch.randn(n_experts, hidden, dtype=w_dtype) * (hidden**-0.5)
    b0 = torch.randn(n_experts, dtype=torch.float32) if with_bias else None
    go = torch.randn(n_rows, n_experts, dtype=torch.float32)

    x_ref = x0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True) if b0 is not None else None
    saved_ref, out_ref = _collect_saved_tensors(lambda: F.linear(x_ref.float(), w_ref.float(), b_ref))
    (out_ref * go).sum().backward()
    assert any(t.dtype == torch.float32 and tuple(t.shape) == (n_rows, hidden) for t in saved_ref)

    x_opt = x0.clone().requires_grad_(True)
    w_opt = w0.clone().requires_grad_(True)
    b_opt = b0.clone().requires_grad_(True) if b0 is not None else None
    saved_opt, out_opt = _collect_saved_tensors(lambda: fp32_router_linear(x_opt, w_opt, b_opt, force_fp32=force_fp32))
    (out_opt * go).sum().backward()

    assert not any(t.dtype == torch.float32 and tuple(t.shape) == (n_rows, hidden) for t in saved_opt), (
        "fp32_router_linear must not save an FP32 [T, H] activation"
    )

    if n_rows <= _router_chunk_rows(hidden):
        assert torch.equal(out_opt, out_ref)
        assert torch.equal(x_opt.grad, x_ref.grad)
        assert torch.equal(w_opt.grad, w_ref.grad)
        if b_opt is not None and b_ref is not None:
            assert torch.equal(b_opt.grad, b_ref.grad)
    else:
        torch.testing.assert_close(out_opt, out_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=1e-2, atol=1e-2)
        if w_dtype == torch.float32:
            torch.testing.assert_close(w_opt.grad, w_ref.grad, rtol=1e-4, atol=1e-4)
        else:
            torch.testing.assert_close(w_opt.grad, w_ref.grad, rtol=2e-2, atol=2e-2)
        if b_opt is not None and b_ref is not None:
            torch.testing.assert_close(b_opt.grad, b_ref.grad, rtol=1e-4, atol=1e-4)


def test_fp32_router_linear_edge_cases():
    """Handles N=0, no_grad, frozen weight/input, and already-fp32 passthrough cleanly."""
    w = nn.Parameter(torch.randn(4, 16, dtype=torch.float32))
    b = nn.Parameter(torch.randn(4, dtype=torch.bfloat16))

    x_empty = torch.empty(0, 16, dtype=torch.bfloat16, requires_grad=True)
    out_empty = fp32_router_linear(x_empty, w, b)
    assert out_empty.shape == (0, 4) and out_empty.dtype == torch.float32
    out_empty.sum().backward()
    assert x_empty.grad.shape == (0, 16) and w.grad.shape == (4, 16) and b.grad.shape == (4,)

    w.grad = None
    b.grad = None
    x_nograd = torch.randn(8, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        out_ng = fp32_router_linear(x_nograd, w, b)
    assert out_ng.dtype == torch.float32 and not out_ng.requires_grad
    torch.testing.assert_close(out_ng, F.linear(x_nograd.float(), w, b.float()))

    x_f32 = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    out_f32 = fp32_router_linear(x_f32, w)
    torch.testing.assert_close(out_f32, F.linear(x_f32, w))


def test_router_bypass_respects_forward_hooks():
    """Attaching a forward hook (e.g. output_router_logits) disables the linear bypass so the hook still fires."""

    class _DummyRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4, 16, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight)

    class _StubEP(EPSharedExpertsMoELayerBase):
        _ROUTER_ATTR = "gate"

        def __init__(self):
            nn.Module.__init__(self)
            self.fp32_router = True
            self.gate = _DummyRouter()

    layer = _StubEP()
    assert layer._can_bypass_linear_router()

    fired: list[torch.Size] = []
    handle = layer.gate.register_forward_hook(lambda _m, _inp, out: fired.append(out.shape))
    try:
        assert not layer._can_bypass_linear_router()
        x = torch.randn(6, 16, dtype=torch.bfloat16)
        out = layer._router_logits(x)
        assert fired == [out.shape]
    finally:
        handle.remove()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
