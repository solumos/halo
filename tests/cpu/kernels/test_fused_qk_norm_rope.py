#!/usr/bin/env python
"""CPU tests for fused Gemma 4 QK-norm + RoPE and ``apply_gemma4_patches``."""

from __future__ import annotations

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.fused_qk_norm_rope import fused_qk_norm_rope, supports_fused_qk_norm_rope
from halo.models.families.gemma4 import UPSTREAM_ATTENTION_FORWARD, UPSTREAM_ROUTER_FORWARD, apply_gemma4_patches

pytestmark = pytest.mark.cpu


def test_fused_qk_norm_rope_matches_eager_full_and_proportional():
    torch.manual_seed(0)
    for head_dim, cos_b, proportional in ((64, 2, False), (128, 1, True)):
        x = torch.randn(2, 16, 4, head_dim, dtype=torch.float64, requires_grad=True)
        w = torch.randn(head_dim, dtype=torch.float64, requires_grad=True)
        angles = torch.randn(cos_b, 16, head_dim // 2, dtype=torch.float64)
        cos = torch.cat((angles.cos(), angles.cos()), dim=-1)
        sin = torch.cat((angles.sin(), angles.sin()), dim=-1)
        if proportional:
            rot = head_dim // 8
            cos[..., rot : head_dim // 2] = 1.0
            cos[..., head_dim // 2 + rot :] = 1.0
            sin[..., rot : head_dim // 2] = 0.0
            sin[..., head_dim // 2 + rot :] = 0.0

        out = fused_qk_norm_rope(x, w, cos, sin, 1e-6)
        grad = torch.randn_like(out)
        out.backward(grad)
        dx, dw = x.grad.clone(), w.grad.clone()

        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        norm = modeling_gemma4.Gemma4RMSNorm(head_dim, eps=1e-6).to(torch.float64)
        with torch.no_grad():
            norm.weight.copy_(w_ref)
        ref = modeling_gemma4.apply_rotary_pos_emb(norm(x_ref), cos, sin, unsqueeze_dim=2)
        ref.backward(grad)

        torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(dx, x_ref.grad, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(dw, norm.weight.grad, rtol=1e-12, atol=1e-12)


def test_supports_fused_qk_norm_rope_guards():
    x = torch.randn(2, 8, 4, 64)
    w = torch.ones(64)
    c = torch.ones(2, 8, 64)
    s = torch.zeros(2, 8, 64)
    assert not supports_fused_qk_norm_rope(x, w, c, s)  # CPU rejected


def test_apply_gemma4_patches_is_idempotent_and_matches_upstream():
    cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        num_global_key_value_heads=2,
        attention_k_eq_v=True,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=16,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        attn_implementation="eager",
    )
    torch.manual_seed(7)
    ids = torch.randint(3, 128, (2, 12))

    # Restore upstream forwards if another test already ran apply_gemma4_patches.
    modeling_gemma4.Gemma4TextAttention.forward = UPSTREAM_ATTENTION_FORWARD
    modeling_gemma4.Gemma4TextRouter.forward = UPSTREAM_ROUTER_FORWARD
    ref = Gemma4ForCausalLM(cfg).to(torch.float64)
    sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    out_ref = ref(input_ids=ids, labels=ids, use_cache=False)
    out_ref.loss.backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in ref.named_parameters() if p.grad is not None}

    apply_gemma4_patches()
    apply_gemma4_patches()  # idempotent
    patched = Gemma4ForCausalLM(cfg).to(torch.float64)
    patched.load_state_dict(sd)
    out_pat = patched(input_ids=ids, labels=ids, use_cache=False)
    out_pat.loss.backward()

    torch.testing.assert_close(out_pat.loss, out_ref.loss, rtol=1e-12, atol=1e-12)
    for name, param in patched.named_parameters():
        if name in ref_grads:
            torch.testing.assert_close(param.grad, ref_grads[name], rtol=1e-11, atol=1e-11)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
