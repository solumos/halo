"""CPU tests for bit-exact fused rotary embedding and ``apply_gemma4_patches``."""

from __future__ import annotations

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.fused_rotary import (
    fused_rotary_bshd_to_bhsd,
    fused_rotary_qk_bshd_to_bhsd,
    fused_rotary_qk_bshd_to_gh_bhsd,
    supports_fused_rotary,
)
from halo.models.families.gemma4 import (
    UPSTREAM_ATTENTION_FORWARD,
    UPSTREAM_DECODER_LAYER_FORWARD,
    apply_gemma4_patches,
)


def test_fused_rotary_cpu_fallback_matches_eager_bitwise():
    torch.manual_seed(0)
    for head_dim in (16, 64):
        for cos_b in (1, 2):
            x = torch.randn(2, 13, 4, head_dim, dtype=torch.bfloat16, requires_grad=True)
            cos = torch.randn(cos_b, 13, head_dim, dtype=torch.bfloat16)
            sin = torch.randn(cos_b, 13, head_dim, dtype=torch.bfloat16)
            # Proportional RoPE (identity on upper half).
            cos[..., head_dim // 4 : head_dim // 2] = 1.0
            cos[..., 3 * head_dim // 4 :] = 1.0
            sin[..., head_dim // 4 : head_dim // 2] = 0.0
            sin[..., 3 * head_dim // 4 :] = 0.0
            grad = torch.randn(2, 4, 13, head_dim, dtype=torch.bfloat16)

            out = fused_rotary_bshd_to_bhsd(x, cos, sin)
            out.backward(grad)

            x_ref = x.detach().clone().requires_grad_(True)
            ref = modeling_gemma4.apply_rotary_pos_emb(x_ref, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            ref.backward(grad)

            assert torch.equal(out, ref)
            assert torch.equal(x.grad, x_ref.grad)


def test_fused_rotary_qk_cpu_fallback_matches_eager_bitwise():
    torch.manual_seed(1)
    q = torch.randn(2, 11, 8, 32, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 11, 2, 32, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.randn(1, 11, 32, dtype=torch.bfloat16)
    sin = torch.randn(1, 11, 32, dtype=torch.bfloat16)
    gq = torch.randn(2, 8, 11, 32, dtype=torch.bfloat16)
    gk = torch.randn(2, 2, 11, 32, dtype=torch.bfloat16)

    oq, ok = fused_rotary_qk_bshd_to_bhsd(q, k, cos, sin)
    (oq * gq).sum().add((ok * gk).sum()).backward()

    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    rq = modeling_gemma4.apply_rotary_pos_emb(q_ref, cos, sin, unsqueeze_dim=2).transpose(1, 2)
    rk = modeling_gemma4.apply_rotary_pos_emb(k_ref, cos, sin, unsqueeze_dim=2).transpose(1, 2)
    (rq * gq).sum().add((rk * gk).sum()).backward()

    assert torch.equal(oq, rq)
    assert torch.equal(ok, rk)
    assert torch.equal(q.grad, q_ref.grad)
    assert torch.equal(k.grad, k_ref.grad)

    q_gh = q.detach().clone().requires_grad_(True)
    k_gh = k.detach().clone().requires_grad_(True)
    oq_gh, ok_gh = fused_rotary_qk_bshd_to_gh_bhsd(q_gh, k_gh, cos, sin)
    assert oq_gh.shape == (2, 2, 11, 4, 32)
    gq_gh = gq.view(2, 2, 4, 11, 32).transpose(2, 3).contiguous()
    (oq_gh * gq_gh).sum().add((ok_gh * gk).sum()).backward()
    assert torch.equal(oq_gh.transpose(2, 3).reshape(2, 8, 11, 32), rq)
    assert torch.equal(ok_gh, rk)
    assert torch.equal(q_gh.grad, q_ref.grad)
    assert torch.equal(k_gh.grad, k_ref.grad)


def test_supports_fused_rotary_guards():
    x = torch.randn(2, 8, 4, 64, dtype=torch.bfloat16)
    c = torch.randn(1, 8, 64, dtype=torch.bfloat16)
    s = torch.randn(1, 8, 64, dtype=torch.bfloat16)
    assert not supports_fused_rotary(x, c, s)  # CPU rejected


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

    # Restore upstream forwards if another test already ran apply_gemma4_patches.
    modeling_gemma4.Gemma4TextAttention.forward = UPSTREAM_ATTENTION_FORWARD
    modeling_gemma4.Gemma4TextDecoderLayer.forward = UPSTREAM_DECODER_LAYER_FORWARD
    ref_model = Gemma4ForCausalLM(cfg).to(torch.bfloat16)
    cand_model = Gemma4ForCausalLM(cfg).to(torch.bfloat16)
    cand_model.load_state_dict(ref_model.state_dict())

    ref_loss = ref_model(input_ids=ids, labels=ids, use_cache=False).loss
    ref_loss.backward()

    apply_gemma4_patches()
    apply_gemma4_patches()  # idempotent
    cand_loss = cand_model(input_ids=ids, labels=ids, use_cache=False).loss
    cand_loss.backward()

    assert torch.equal(cand_loss, ref_loss)
    for (n, p_ref), (_, p_cand) in zip(ref_model.named_parameters(), cand_model.named_parameters(), strict=True):
        if p_ref.grad is not None:
            assert torch.equal(p_cand.grad, p_ref.grad), f"grad mismatch on {n}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
