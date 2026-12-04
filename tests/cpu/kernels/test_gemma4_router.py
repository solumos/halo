"""CPU tests for :mod:`halo.kernels.gemma4_router` guards and :func:`apply_gemma4_patches` router fallback."""

from __future__ import annotations

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.gemma4_router import fused_gemma4_router_enabled, supports_fused_gemma4_router
from halo.models.families.gemma4 import UPSTREAM_ROUTER_FORWARD, apply_gemma4_patches


@pytest.mark.cpu
def test_supports_fused_gemma4_router_guards(monkeypatch):
    scores = torch.randn(4, 128)
    scale = torch.ones(128)
    assert not supports_fused_gemma4_router(scores, scale, 8), "CPU tensors must not enter the CUDA Triton path"

    monkeypatch.setenv("HALO_FUSED_GEMMA4_ROUTER", "0")
    assert not fused_gemma4_router_enabled()
    assert not supports_fused_gemma4_router(scores, scale, 8)


@pytest.mark.cpu
def test_patched_gemma4_router_cpu_fallback_matches_upstream():
    apply_gemma4_patches()
    cfg = modeling_gemma4.Gemma4TextConfig(
        hidden_size=64,
        num_experts=16,
        top_k_experts=4,
        enable_moe_block=True,
        rms_norm_eps=1e-6,
    )
    torch.manual_seed(0)
    router = modeling_gemma4.Gemma4TextRouter(cfg)
    x = torch.randn(12, 64, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()

    probs_ref, w_ref, idx_ref = UPSTREAM_ROUTER_FORWARD(router, x_ref)
    grad_w = torch.randn_like(w_ref)
    w_ref.backward(grad_w)
    ref_grads = (x_ref.grad.clone(), router.scale.grad.clone(), router.per_expert_scale.grad.clone())

    router.zero_grad(set_to_none=True)
    probs, w, idx = router(x)
    w.backward(grad_w)

    torch.testing.assert_close(probs, probs_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(w, w_ref, rtol=0.0, atol=0.0)
    assert torch.equal(idx, idx_ref)
    for got, want in zip((x.grad, router.scale.grad, router.per_expert_scale.grad), ref_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)
