"""CPU tests for exact-IEEE fused rotary, QK-norm+RoPE, V-norm+transpose and ``apply_gemma4_patches``."""

from __future__ import annotations

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.fused_rotary import (
    fused_qk_norm_rotary_bshd_to_bhsd,
    fused_rms_norm_bshd_to_bhsd,
    fused_rotary_bshd_to_bhsd,
    supports_fused_qk_norm_rotary,
    supports_fused_rms_norm_transpose,
    supports_fused_rotary,
)
from halo.models.families.gemma4 import UPSTREAM_ATTENTION_FORWARD, apply_gemma4_patches


def test_fused_rotary_and_norm_cpu_fallbacks_match_eager():
    torch.manual_seed(0)
    for head_dim in (16, 64):
        for cos_b in (1, 2):
            for scale in (0.01, 1.0, 50.0):
                x = (torch.randn(2, 13, 4, head_dim, dtype=torch.bfloat16) * scale).detach().requires_grad_(True)
                w = torch.randn(head_dim, dtype=torch.bfloat16, requires_grad=True)
                cos = torch.randn(cos_b, 13, head_dim, dtype=torch.bfloat16)
                sin = torch.randn(cos_b, 13, head_dim, dtype=torch.bfloat16)
                cos[..., head_dim // 4 : head_dim // 2] = 1.0
                cos[..., 3 * head_dim // 4 :] = 1.0
                sin[..., head_dim // 4 : head_dim // 2] = 0.0
                sin[..., 3 * head_dim // 4 :] = 0.0
                grad = torch.randn(2, 4, 13, head_dim, dtype=torch.bfloat16)

                out_r = fused_rotary_bshd_to_bhsd(x, cos, sin)
                out_r.backward(grad)
                x_ref = x.detach().clone().requires_grad_(True)
                ref_r = modeling_gemma4.apply_rotary_pos_emb(x_ref, cos, sin, unsqueeze_dim=2).transpose(1, 2)
                ref_r.backward(grad)
                assert torch.equal(out_r, ref_r)
                assert torch.equal(x.grad, x_ref.grad)

                x.grad = None
                out_qk = fused_qk_norm_rotary_bshd_to_bhsd(x, w, cos, sin, 1e-6)
                out_qk.backward(grad)
                x_ref2 = x.detach().clone().requires_grad_(True)
                w_ref2 = w.detach().clone().requires_grad_(True)
                ref_qk = modeling_gemma4.apply_rotary_pos_emb(
                    torch.nn.functional.rms_norm(x_ref2, (head_dim,), w_ref2, 1e-6), cos, sin, unsqueeze_dim=2
                ).transpose(1, 2)
                ref_qk.backward(grad)
                assert torch.equal(out_qk, ref_qk)
                assert torch.equal(x.grad, x_ref2.grad)
                assert torch.equal(w.grad, w_ref2.grad)

                x.grad = None
                out_v = fused_rms_norm_bshd_to_bhsd(x, 1e-6)
                out_v.backward(grad)
                x_ref3 = x.detach().clone().requires_grad_(True)
                ref_v = torch.nn.functional.rms_norm(x_ref3, (head_dim,), None, 1e-6).transpose(1, 2)
                ref_v.backward(grad)
                assert torch.equal(out_v, ref_v)
                assert torch.equal(x.grad, x_ref3.grad)


def test_supports_guards_reject_cpu():
    x = torch.randn(2, 8, 4, 64, dtype=torch.bfloat16)
    w = torch.randn(64, dtype=torch.bfloat16)
    c = torch.randn(1, 8, 64, dtype=torch.bfloat16)
    s = torch.randn(1, 8, 64, dtype=torch.bfloat16)
    assert not supports_fused_rotary(x, c, s)
    assert not supports_fused_qk_norm_rotary(x, w, c, s)
    assert not supports_fused_rms_norm_transpose(x)


def test_apply_gemma4_patches_is_idempotent_and_matches_upstream():
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=False,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        enable_moe_block=False,
        use_cache=False,
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    ids = torch.randint(3, 256, (2, 12))

    modeling_gemma4.Gemma4TextAttention.forward = UPSTREAM_ATTENTION_FORWARD
    ref_model = Gemma4ForCausalLM(cfg).to(torch.bfloat16)
    cand_model = Gemma4ForCausalLM(cfg).to(torch.bfloat16)
    cand_model.load_state_dict(ref_model.state_dict())

    ref_loss = ref_model(input_ids=ids, labels=ids, use_cache=False).loss
    ref_loss.backward()

    apply_gemma4_patches()
    apply_gemma4_patches()
    cand_loss = cand_model(input_ids=ids, labels=ids, use_cache=False).loss
    cand_loss.backward()

    assert torch.equal(cand_loss, ref_loss)
    for (n, p_ref), (_, p_cand) in zip(ref_model.named_parameters(), cand_model.named_parameters(), strict=True):
        if p_ref.grad is not None:
            assert torch.equal(p_cand.grad, p_ref.grad), f"grad mismatch on {n}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
