#!/usr/bin/env python
"""CPU contract for Muse Glimmer's kernel dispatch: patch installation, ``HALO_MUSE_GLIMMER_KERNELS`` knob toggle,
CPU fallbacks, fused multi/single LoRA parity, CUDA head wrapper signature, and warmup registration."""

from __future__ import annotations

import copy
import inspect

import pytest
import torch
from peft import LoraConfig, inject_adapter_in_model
from torch import nn
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextAttention,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextMLP,
)

from halo.model_loading.liger.cross_entropy import (
    HeadTransform,
    apply_muse_glimmer_cuda_head_patch,
    fused_head_ce_sum,
)
from halo.models import kernel_warmups
from halo.models.families import muse_glimmer as family
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

KNOB = "HALO_MUSE_GLIMMER_KERNELS"


def test_apply_patches_is_idempotent_and_registers_warmup():
    family.apply_muse_glimmer_patches()
    first_layer_fwd = MuseGlimmerTextDecoderLayer.forward
    family.apply_muse_glimmer_patches()
    assert MuseGlimmerTextDecoderLayer.forward is first_layer_fwd
    assert family.warm_muse_glimmer in kernel_warmups._warmups

    apply_muse_glimmer_cuda_head_patch()
    first_head_fwd = MuseGlimmerForConditionalGeneration.forward
    apply_muse_glimmer_cuda_head_patch()
    assert MuseGlimmerForConditionalGeneration.forward is first_head_fwd
    params = inspect.signature(MuseGlimmerForConditionalGeneration.forward).parameters
    assert "skip_logits" in params and "pixel_values" in params


def test_knob_toggles_and_cpu_falls_back_exact(monkeypatch):
    family.apply_muse_glimmer_patches()
    apply_muse_glimmer_cuda_head_patch()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float().train()
    ref = copy.deepcopy(model)
    vocab = model.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (2, 10))
    labels = ids.clone()
    labels[:, :3] = -100

    monkeypatch.setenv(KNOB, "0")
    assert family.uses_muse_glimmer_kernels() is False
    out_off = ref(input_ids=ids, labels=labels, use_cache=False)
    out_off.loss.backward()

    monkeypatch.setenv(KNOB, "1")
    assert family.uses_muse_glimmer_kernels() is True
    out_on = model(input_ids=ids, labels=labels, use_cache=False)
    out_on.loss.backward()

    assert out_on.logits is not None
    assert torch.equal(out_on.logits, out_off.logits)
    assert torch.equal(out_on.loss, out_off.loss)
    ref_grads = dict(ref.named_parameters())
    for name, param in model.named_parameters():
        if ref_grads[name].grad is None:
            assert param.grad is None, name
        else:
            assert torch.equal(param.grad, ref_grads[name].grad), name


def test_fused_attn_and_mlp_lora_matches_peft_with_frozen_attn_gate():
    """Verify 3-way Attn (q, k, v) with frozen gate_proj, 2-way MLP (gate, up), and single (o_proj, down_proj) LoRA
    match PEFT forward and backward."""
    torch.manual_seed(5)
    cfg = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    attn = MuseGlimmerTextAttention(cfg, layer_idx=0).float()
    mlp = MuseGlimmerTextMLP(cfg).float()

    attn_lora_cfg = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    mlp_lora_cfg = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["gate_proj", "up_proj", "down_proj"]
    )
    peft_attn = inject_adapter_in_model(attn_lora_cfg, attn)
    peft_mlp = inject_adapter_in_model(mlp_lora_cfg, mlp)
    for mod in (peft_attn, peft_mlp):
        for name, param in mod.named_parameters():
            param.requires_grad_("lora_" in name)
    for proj in (
        peft_attn.q_proj,
        peft_attn.k_proj,
        peft_attn.v_proj,
        peft_attn.o_proj,
        peft_mlp.gate_proj,
        peft_mlp.up_proj,
        peft_mlp.down_proj,
    ):
        with torch.no_grad():
            proj.lora_B["default"].weight.normal_(std=0.2)

    # 3-way attention (q, k, v) with folded frozen gate_proj (exact release LoRA recipe layout).
    assert type(peft_attn.gate_proj) is nn.Linear
    assert family._extract_fusable_frozen_linear(peft_attn.gate_proj) is peft_attn.gate_proj.weight
    for req_x in (True, False):
        x_ref = torch.randn(2, 6, cfg.hidden_size, requires_grad=req_x)
        x_fus = x_ref.detach().clone().requires_grad_(req_x)
        q_r, k_r, v_r, g_r = (
            peft_attn.q_proj(x_ref),
            peft_attn.k_proj(x_ref),
            peft_attn.v_proj(x_ref),
            peft_attn.gate_proj(x_ref),
        )
        cots = tuple(torch.randn_like(t) for t in (q_r, k_r, v_r, g_r))
        peft_attn.zero_grad()
        sum((o * c).sum() for o, c in zip((q_r, k_r, v_r, g_r), cots, strict=True)).backward()
        ref_grads = {n: p.grad.clone() for n, p in peft_attn.named_parameters() if p.grad is not None}
        ref_dx = x_ref.grad.clone() if req_x else None

        peft_attn.zero_grad()
        infos = [family._extract_fusable_lora_proj(p) for p in (peft_attn.q_proj, peft_attn.k_proj, peft_attn.v_proj)]
        assert all(info is not None for info in infos)
        q_f, k_f, v_f, g_f = family._FusedMultiProjLoRA.apply(
            x_fus,
            tuple(info[4] for info in infos),
            1,
            *(info[0] for info in infos),
            *(info[2] for info in infos),
            *(info[3] for info in infos),
            peft_attn.gate_proj.weight,
        )
        sum((o * c).sum() for o, c in zip((q_f, k_f, v_f, g_f), cots, strict=True)).backward()
        for out_f, out_r in zip((q_f, k_f, v_f, g_f), (q_r, k_r, v_r, g_r), strict=True):
            torch.testing.assert_close(out_f, out_r, rtol=1e-5, atol=1e-5)
        if req_x:
            torch.testing.assert_close(x_fus.grad, ref_dx, rtol=1e-5, atol=1e-5)
        for name, ref_g in ref_grads.items():
            torch.testing.assert_close(dict(peft_attn.named_parameters())[name].grad, ref_g, rtol=1e-5, atol=1e-5)

        # 2-way MLP (gate, up) + single down_proj.
        mx_ref = torch.randn(2, 6, cfg.hidden_size, requires_grad=req_x)
        mx_fus = mx_ref.detach().clone().requires_grad_(req_x)
        g_r, u_r = peft_mlp.gate_proj(mx_ref), peft_mlp.up_proj(mx_ref)
        d_r = peft_mlp.down_proj(torch.nn.functional.silu(g_r) * u_r)
        d_cot = torch.randn_like(d_r)
        peft_mlp.zero_grad()
        (d_r * d_cot).sum().backward()
        ref_m_grads = {n: p.grad.clone() for n, p in peft_mlp.named_parameters() if p.grad is not None}
        ref_m_dx = mx_ref.grad.clone() if req_x else None

        peft_mlp.zero_grad()
        m_infos = [family._extract_fusable_lora_proj(p) for p in (peft_mlp.gate_proj, peft_mlp.up_proj)]
        d_info = family._extract_fusable_lora_proj(peft_mlp.down_proj)
        assert all(info is not None for info in (*m_infos, d_info))
        g_f, u_f = family._FusedMultiProjLoRA.apply(
            mx_fus,
            tuple(info[4] for info in m_infos),
            0,
            *(info[0] for info in m_infos),
            *(info[2] for info in m_infos),
            *(info[3] for info in m_infos),
        )
        d_f = family._FusedSingleProjLoRA.apply(
            torch.nn.functional.silu(g_f) * u_f, d_info[0], d_info[2], d_info[3], d_info[4]
        )
        (d_f * d_cot).sum().backward()
        torch.testing.assert_close(d_f, d_r, rtol=1e-5, atol=1e-5)
        if req_x:
            torch.testing.assert_close(mx_fus.grad, ref_m_dx, rtol=1e-5, atol=1e-5)
        for name, ref_g in ref_m_grads.items():
            torch.testing.assert_close(dict(peft_mlp.named_parameters())[name].grad, ref_g, rtol=1e-5, atol=1e-5)

    # Hooked or trainable frozen siblings must decline folding into _FusedMultiProjLoRA.
    handle = peft_attn.gate_proj.register_forward_hook(lambda _m, _inp, out: out)
    try:
        assert family._extract_fusable_frozen_linear(peft_attn.gate_proj) is None
    finally:
        handle.remove()
    assert family._extract_fusable_frozen_linear(peft_attn.gate_proj) is peft_attn.gate_proj.weight
    peft_attn.gate_proj.weight.requires_grad_(True)
    assert family._extract_fusable_frozen_linear(peft_attn.gate_proj) is None

    # Dropout > 0 and unfrozen base weights must decline fusion.
    peft_mlp.gate_proj.lora_dropout["default"] = nn.Dropout(0.1)
    assert family._extract_fusable_lora_proj(peft_mlp.gate_proj) is None
    peft_mlp.gate_proj.lora_dropout["default"] = nn.Identity()
    assert family._extract_fusable_lora_proj(peft_mlp.gate_proj) is not None
    peft_mlp.gate_proj.base_layer.weight.requires_grad_(True)
    assert family._extract_fusable_lora_proj(peft_mlp.gate_proj) is None


def test_fused_head_ce_sum_falls_back_cleanly_on_cpu():
    """Calling fused_head_ce_sum on CPU tensors without monkeypatching Liger runs exact eager fp32 CE + argmax."""
    torch.manual_seed(9)
    head = nn.Linear(16, 32, bias=False)
    hidden = torch.randn(10, 16, requires_grad=True)
    targets = torch.randint(0, 32, (10,))
    targets[::3] = -100
    transform = HeadTransform(logit_scale=0.2, softcap=20.0)

    loss, preds = fused_head_ce_sum(head, transform, hidden, targets)
    loss.backward()
    got_dx, got_dw = hidden.grad.clone(), head.weight.grad.clone()

    hidden_r = hidden.detach().clone().requires_grad_(True)
    head_r = copy.deepcopy(head)
    head_r.zero_grad()
    logits_r = transform.project(head_r, hidden_r).float()
    loss_r = torch.nn.functional.cross_entropy(logits_r, targets, ignore_index=-100, reduction="sum")
    loss_r.backward()

    torch.testing.assert_close(loss, loss_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_dx, hidden_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_dw, head_r.weight.grad, rtol=1e-5, atol=1e-5)
    expected_preds = torch.where(targets == -100, torch.full_like(targets, -1), logits_r.argmax(dim=-1))
    assert torch.equal(preds, expected_preds)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
