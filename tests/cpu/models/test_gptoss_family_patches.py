#!/usr/bin/env python
"""GptOss family patches: FA3/FA4 sink-less fast path under neutralized sinks, and batched load-balancing loss for
both transformers and Liger."""

from __future__ import annotations

import liger_kernel.transformers.model.gpt_oss as liger_gpt_oss_modeling
import pytest
import torch
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling
from transformers import GptOssConfig, GptOssForCausalLM

from halo.env import env_pinned
from halo.models.attention.gpt_oss_sinks import SKIP_FLASH_SINKS_ATTR, SinksPolicy, apply_sinks_policy
from halo.models.families.gpt_oss import (
    UPSTREAM_LIGER_LOAD_BALANCING_LOSS_FUNC,
    UPSTREAM_LOAD_BALANCING_LOSS_FUNC,
    _batched_load_balancing_loss_func,
    _can_fuse_qkv,
    apply_gpt_oss_patches,
)


def _tiny_gpt_oss(attn_implementation: str = "eager"):
    config = GptOssConfig(
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=8,
        num_experts_per_tok=2,
        vocab_size=64,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
        output_router_logits=True,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = GptOssForCausalLM(config)
    config._attn_implementation = attn_implementation
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.sinks.normal_()
    return model, config


def _run_layer0_attn_capturing_s_aux(model, monkeypatch):
    seen: list[torch.Tensor | None] = []

    def fake_interface(module, query, key, value, attention_mask, *, s_aux=None, **kwargs):
        seen.append(s_aux)
        batch, heads, seq_len, head_dim = query.shape
        return torch.zeros((batch, seq_len, heads, head_dim), dtype=query.dtype, device=query.device), None

    monkeypatch.setattr(
        gpt_oss_modeling.ALL_ATTENTION_FUNCTIONS,
        "get_interface",
        lambda impl, default: fake_interface,
    )
    attn = model.model.layers[0].self_attn
    x = torch.randn(1, 4, model.config.hidden_size)
    cos = torch.ones(1, 4, model.config.head_dim // 2)
    sin = torch.zeros(1, 4, model.config.head_dim // 2)
    attn(x, (cos, sin), attention_mask=None)
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("attn_impl", ["flash_attention_3", "flash_attention_4"])
def test_neutralized_fa3_fa4_drops_s_aux_while_keeping_frozen_sink_parameter(attn_impl, monkeypatch):
    apply_gpt_oss_patches()
    model, config = _tiny_gpt_oss(attn_impl)
    apply_sinks_policy(model, config, policy=SinksPolicy.NEUTRALIZED, attn_implementation=attn_impl)

    attn = model.model.layers[0].self_attn
    assert attn.sinks is not None
    assert isinstance(attn.sinks, torch.nn.Parameter)
    assert not attn.sinks.requires_grad
    assert torch.all(attn.sinks == torch.finfo(attn.sinks.dtype).min)
    assert getattr(attn, SKIP_FLASH_SINKS_ATTR) is True

    passed = _run_layer0_attn_capturing_s_aux(model, monkeypatch)
    assert passed is None, f"{attn_impl} under NEUTRALIZED must pass s_aux=None onto the sink-less kernel"

    # Re-applying LIVE must clear the flag and pass attn.sinks again.
    apply_sinks_policy(model, config, policy=SinksPolicy.LIVE, attn_implementation=attn_impl)
    assert getattr(attn, SKIP_FLASH_SINKS_ATTR) is False
    passed_live = _run_layer0_attn_capturing_s_aux(model, monkeypatch)
    assert passed_live is attn.sinks


@pytest.mark.parametrize(
    ("policy", "attn_impl"),
    [
        (SinksPolicy.NEUTRALIZED, "eager"),
        (SinksPolicy.NEUTRALIZED, "flex_attention"),
        (SinksPolicy.LIVE, "flash_attention_3"),
        (SinksPolicy.LIVE, "flash_attention_4"),
        (SinksPolicy.TRAINABLE, "eager"),
    ],
)
def test_non_neutralized_or_non_flash_keeps_s_aux_tensor(policy, attn_impl, monkeypatch):
    apply_gpt_oss_patches()
    model, config = _tiny_gpt_oss(attn_impl)
    apply_sinks_policy(model, config, policy=policy, attn_implementation=attn_impl)

    attn = model.model.layers[0].self_attn
    passed = _run_layer0_attn_capturing_s_aux(model, monkeypatch)
    assert passed is attn.sinks


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mask_kind", ["none", "all_ones_long", "padded_long", "padded_bool", "padded_float"])
def test_batched_load_balancing_loss_matches_upstream_forward_and_backward(dtype, mask_kind):
    num_layers, batch, seq_len, num_experts, top_k = 4, 2, 13, 16, 4
    num_tokens = batch * seq_len
    gen = torch.Generator().manual_seed(123)
    raw = tuple(torch.randn(num_tokens, num_experts, generator=gen, dtype=dtype) for _ in range(num_layers))

    if mask_kind == "none":
        mask = None
    elif mask_kind == "all_ones_long":
        mask = torch.ones(batch, seq_len, dtype=torch.long)
    elif mask_kind == "padded_long":
        mask = torch.tensor([[1] * 9 + [0] * 4, [1] * 11 + [0] * 2], dtype=torch.long)
    elif mask_kind == "padded_bool":
        mask = torch.tensor([[True] * 9 + [False] * 4, [True] * 11 + [False] * 2], dtype=torch.bool)
    else:
        mask = torch.linspace(0.0, 1.0, num_tokens, dtype=torch.float32).reshape(batch, seq_len)

    ref_inputs = tuple(t.clone().detach().requires_grad_(True) for t in raw)
    fast_inputs = tuple(t.clone().detach().requires_grad_(True) for t in raw)

    ref_loss = UPSTREAM_LOAD_BALANCING_LOSS_FUNC(ref_inputs, num_experts, top_k, mask)
    fast_loss = _batched_load_balancing_loss_func(fast_inputs, num_experts, top_k, mask)

    rtol, atol = (1e-5, 1e-6) if dtype is torch.float32 else (1e-3, 1e-4)
    assert fast_loss.dtype == ref_loss.dtype
    assert fast_loss.shape == ref_loss.shape
    torch.testing.assert_close(fast_loss, ref_loss, rtol=rtol, atol=atol)

    ref_loss.backward()
    fast_loss.backward()
    for fast_t, ref_t in zip(fast_inputs, ref_inputs, strict=True):
        torch.testing.assert_close(fast_t.grad, ref_t.grad, rtol=rtol, atol=atol)

    # Also verify against Liger's upstream copy for binary/None masks (Liger's copy assumes 0/1 mask).
    if mask_kind in ("none", "all_ones_long", "padded_long"):
        liger_inputs = tuple(t.clone().detach().requires_grad_(True) for t in raw)
        liger_loss = UPSTREAM_LIGER_LOAD_BALANCING_LOSS_FUNC(liger_inputs, num_experts, top_k, mask)
        torch.testing.assert_close(fast_loss.detach(), liger_loss.detach(), rtol=rtol, atol=atol)


def test_batched_load_balancing_loss_edge_cases_and_validation():
    assert _batched_load_balancing_loss_func(None, 8, 2, None) == 0
    assert _batched_load_balancing_loss_func(torch.randn(4, 8), 8, 2, None) == 0
    bad_logits = (torch.randn(6, 8), torch.randn(6, 8))
    with pytest.raises(ValueError, match="attention_mask has 5 tokens"):
        _batched_load_balancing_loss_func(bad_logits, 8, 2, torch.ones(1, 5, dtype=torch.long))


def test_apply_gpt_oss_patches_is_idempotent_and_patches_both_modules():
    apply_gpt_oss_patches()
    apply_gpt_oss_patches()
    assert gpt_oss_modeling.load_balancing_loss_func is _batched_load_balancing_loss_func
    assert liger_gpt_oss_modeling.load_balancing_loss_func is _batched_load_balancing_loss_func

    model, _ = _tiny_gpt_oss("eager")
    input_ids = torch.randint(0, 64, (2, 6))
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, output_router_logits=True)
    assert isinstance(out.aux_loss, torch.Tensor)
    assert torch.isfinite(out.aux_loss)
    out.loss.backward()


def test_fused_qkv_matches_unfused_forward_and_backward_and_respects_guards():
    apply_gpt_oss_patches()
    model_fused, _ = _tiny_gpt_oss("eager")
    model_unfused, _ = _tiny_gpt_oss("eager")
    model_unfused.load_state_dict(model_fused.state_dict())

    attn_fused = model_fused.model.layers[0].self_attn
    attn_unfused = model_unfused.model.layers[0].self_attn
    assert _can_fuse_qkv(attn_fused) is True

    # Guard rejects hooks and env override.
    handle = attn_fused.q_proj.register_forward_hook(lambda m, i, o: o)
    try:
        assert _can_fuse_qkv(attn_fused) is False
    finally:
        handle.remove()
    with env_pinned("HALO_GPTOSS_FUSED_QKV", "0"):
        assert _can_fuse_qkv(attn_fused) is False

    torch.manual_seed(7)
    x0 = torch.randn(2, 6, model_fused.config.hidden_size)
    angles = torch.randn(2, 6, model_fused.config.head_dim // 2)
    cos, sin = angles.cos(), angles.sin()
    go = torch.randn_like(x0)

    x_f = x0.clone().requires_grad_(True)
    x_u = x0.clone().requires_grad_(True)
    with env_pinned("HALO_GPTOSS_FUSED_QKV", "1"):
        out_f, _ = attn_fused(x_f, (cos, sin), attention_mask=None)
    with env_pinned("HALO_GPTOSS_FUSED_QKV", "0"):
        out_u, _ = attn_unfused(x_u, (cos, sin), attention_mask=None)

    torch.testing.assert_close(out_f, out_u, rtol=1e-5, atol=1e-5)
    (out_f * go).sum().backward()
    (out_u * go).sum().backward()
    torch.testing.assert_close(x_f.grad, x_u.grad, rtol=1e-5, atol=1e-5)
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        pf = getattr(attn_fused, name)
        pu = getattr(attn_unfused, name)
        torch.testing.assert_close(pf.weight.grad, pu.weight.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(pf.bias.grad, pu.bias.grad, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
