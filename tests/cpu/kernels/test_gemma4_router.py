"""CPU tests for :func:`apply_gemma4_patches` router/decoder-layer patches and env-flag guards."""

from __future__ import annotations

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.gemma4_norms import (
    fused_gemma4_layer_enabled,
    supports_fused_residual_add_scale,
    supports_triple_rmsnorm,
)
from halo.models.families.gemma4 import (
    UPSTREAM_DECODER_LAYER_FORWARD,
    UPSTREAM_ROUTER_FORWARD,
    _can_fuse_triple_rmsnorm,
    apply_gemma4_patches,
    fused_gemma4_router_enabled,
)


@pytest.mark.cpu
def test_fused_gemma4_env_toggles_and_cpu_guards(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_GEMMA4_ROUTER", raising=False)
    monkeypatch.delenv("HALO_FUSED_GEMMA4_LAYER", raising=False)
    assert fused_gemma4_router_enabled()
    assert fused_gemma4_layer_enabled()
    x = torch.randn(4, 64)
    w = torch.ones(64)
    s = torch.ones(1)
    assert not supports_triple_rmsnorm(x, w, w, w)
    assert not supports_fused_residual_add_scale(x, x, s)
    monkeypatch.setenv("HALO_FUSED_GEMMA4_ROUTER", "0")
    monkeypatch.setenv("HALO_FUSED_GEMMA4_LAYER", "0")
    assert not fused_gemma4_router_enabled()
    assert not fused_gemma4_layer_enabled()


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


@pytest.mark.cpu
def test_triple_rmsnorm_guard_respects_module_hooks(monkeypatch):
    cfg = modeling_gemma4.Gemma4TextConfig(
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        hidden_size_per_layer_input=0,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        num_global_key_value_heads=1,
        num_experts=8,
        top_k_experts=2,
        enable_moe_block=True,
        rms_norm_eps=1e-6,
        sliding_window=32,
        layer_types=["sliding_attention", "full_attention"],
    )
    layer = modeling_gemma4.Gemma4TextDecoderLayer(cfg, layer_idx=0)
    residual = torch.randn(2, 8, 64)
    monkeypatch.setattr("halo.models.families.gemma4.supports_triple_rmsnorm", lambda *a: True)

    can_fuse, w_router = _can_fuse_triple_rmsnorm(layer, residual)
    assert can_fuse and w_router is not None

    for target in (layer.pre_feedforward_layernorm, layer.router, layer.pre_feedforward_layernorm_2):
        handle = target.register_forward_pre_hook(lambda m, inp: None)
        try:
            assert _can_fuse_triple_rmsnorm(layer, residual) == (False, None)
        finally:
            handle.remove()
        handle = target.register_forward_hook(lambda m, inp, out: None)
        try:
            assert _can_fuse_triple_rmsnorm(layer, residual) == (False, None)
        finally:
            handle.remove()


@pytest.mark.cpu
def test_patched_gemma4_decoder_layer_cpu_fallback_matches_upstream():
    apply_gemma4_patches()
    cfg = modeling_gemma4.Gemma4TextConfig(
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        hidden_size_per_layer_input=0,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        num_global_key_value_heads=1,
        num_experts=8,
        top_k_experts=2,
        enable_moe_block=True,
        rms_norm_eps=1e-6,
        sliding_window=32,
        layer_types=["sliding_attention", "full_attention"],
    )
    torch.manual_seed(1)
    layer = modeling_gemma4.Gemma4TextDecoderLayer(cfg, layer_idx=0)
    x = torch.randn(1, 8, 64, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    cos = torch.ones(1, 8, 16)
    sin = torch.zeros(1, 8, 16)
    grad = torch.randn(1, 8, 64)

    ref_out = UPSTREAM_DECODER_LAYER_FORWARD(
        layer, x_ref, position_embeddings=(cos, sin), attention_mask=None, shared_kv_states={}
    )
    ref_out.backward(grad)
    ref_dx = x_ref.grad.clone()

    layer.zero_grad(set_to_none=True)
    got_out = layer(x, position_embeddings=(cos, sin), attention_mask=None, shared_kv_states={})
    got_out.backward(grad)

    torch.testing.assert_close(got_out, ref_out, rtol=0.0, atol=0.0)
    torch.testing.assert_close(x.grad, ref_dx, rtol=0.0, atol=0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
