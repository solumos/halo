#!/usr/bin/env python
"""CPU contract for Muse Spark's kernel dispatch: patch installation, ``HALO_MUSE_SPARK_KERNELS`` knob toggle,
non-CUDA/hook/DTensor fallbacks, and load-time warmup registration."""

from __future__ import annotations

from functools import partial

import pytest
import torch
from peft import LoraConfig, inject_adapter_in_model
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_spark.configuration_muse_spark import MuseSparkTextConfig
from transformers.models.muse_spark.modeling_muse_spark import (
    MuseSparkResidualGate,
    MuseSparkTextAttention,
    MuseSparkTextCenteredRMSNorm,
    MuseSparkTextDecoderLayer,
    MuseSparkTextInputScaledRMSNorm,
)

from halo.kernels import muse_spark as ms_kernels
from halo.model_loading.liger import cross_entropy as liger_ce
from halo.models import kernel_warmups
from halo.models.families import muse_spark as family
from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func
from tests.common.models import TINY_MUSE_SPARK_TEXT_CONFIG

KNOB = "HALO_MUSE_SPARK_KERNELS"


def test_apply_patches_is_idempotent_and_registers_warmup():
    family.apply_muse_spark_patches()
    family.apply_muse_spark_patches()
    assert family.warm_muse_spark in kernel_warmups._warmups


def test_knob_toggles_dispatch_and_cpu_preserves_fp32_residual_gate(monkeypatch):
    family.apply_muse_spark_patches()
    config = MuseSparkTextConfig(**TINY_MUSE_SPARK_TEXT_CONFIG)
    torch.manual_seed(0)
    gate_fp32 = MuseSparkResidualGate(config).float()
    gate_bf16 = MuseSparkResidualGate(config).to(torch.bfloat16)
    with torch.no_grad():
        gate_fp32.gate.normal_(std=0.5)
        gate_bf16.gate.copy_(gate_fp32.gate.to(torch.bfloat16))
        gate_fp32.gate.copy_(gate_bf16.gate.float())
    residual = torch.randn(2, 8, config.hidden_size, dtype=torch.bfloat16)
    hidden = torch.randn(2, 8, config.hidden_size, dtype=torch.bfloat16)

    monkeypatch.setenv(KNOB, "0")
    assert family.uses_muse_spark_kernels() is False
    out_off = gate_bf16(residual, hidden)

    monkeypatch.setenv(KNOB, "1")
    assert family.uses_muse_spark_kernels() is True
    out_on_cpu = gate_bf16(residual, hidden)

    ref = family.UPSTREAM_RESIDUAL_GATE_FORWARD(gate_fp32, residual, hidden)
    assert torch.equal(out_off, ref)
    assert torch.equal(out_on_cpu, ref)


def test_centered_and_input_scaled_norms_fall_back_exact_on_cpu(monkeypatch):
    family.apply_muse_spark_patches()
    monkeypatch.setenv(KNOB, "1")
    torch.manual_seed(1)
    x = torch.randn(2, 8, 64, dtype=torch.bfloat16)

    centered = MuseSparkTextCenteredRMSNorm(64, eps=1e-5).to(torch.bfloat16)
    input_scaled = MuseSparkTextInputScaledRMSNorm(64, eps=1e-8).to(torch.bfloat16)
    with torch.no_grad():
        centered.weight.normal_(std=0.2)
        input_scaled.weight.normal_(std=0.2)

    assert torch.equal(centered(x), family.UPSTREAM_CENTERED_RMS_NORM_FORWARD(centered, x))
    assert torch.equal(input_scaled(x), family.UPSTREAM_INPUT_SCALED_RMS_NORM_FORWARD(input_scaled, x))


def test_hooked_and_dtensor_like_modules_are_marked_unfusable():
    norm = MuseSparkTextCenteredRMSNorm(16, eps=1e-5)
    x = torch.randn(2, 16)
    handle = norm.register_forward_hook(lambda _m, _inp, out: out)
    try:
        assert family._norm_unfusable_reason(norm, x) == "forward or backward hooks on a norm module"
    finally:
        handle.remove()

    class _FakeDTensor(nn.Parameter):
        _local_tensor = True

    norm.weight = _FakeDTensor(torch.zeros(16))
    assert "DTensor" in (family._norm_unfusable_reason(norm, x) or "")


def test_fused_attn_lora_matches_peft_and_rejects_unsupported_variants():
    torch.manual_seed(3)
    cfg = MuseSparkTextConfig(**TINY_MUSE_SPARK_TEXT_CONFIG)
    attn = MuseSparkTextAttention(cfg, layer_idx=0).float()
    lora_cfg = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"]
    )
    peft_attn = inject_adapter_in_model(lora_cfg, attn)
    for name, param in peft_attn.named_parameters():
        param.requires_grad_("lora_" in name)
    for proj in (peft_attn.q_proj, peft_attn.k_proj, peft_attn.v_proj, peft_attn.gate_proj, peft_attn.o_proj):
        with torch.no_grad():
            proj.lora_B["default"].weight.normal_(std=0.2)

    for req_x in (True, False):
        x_ref = torch.randn(2, 7, cfg.hidden_size, requires_grad=req_x)
        x_fus = x_ref.detach().clone().requires_grad_(req_x)
        q_r, k_r, v_r, g_r = (
            peft_attn.q_proj(x_ref),
            peft_attn.k_proj(x_ref),
            peft_attn.v_proj(x_ref),
            peft_attn.gate_proj(x_ref),
        )
        cotangents = tuple(torch.randn_like(t) for t in (q_r, k_r, v_r, g_r))
        peft_attn.zero_grad()
        sum((o * c).sum() for o, c in zip((q_r, k_r, v_r, g_r), cotangents, strict=True)).backward()
        ref_grads = {n: p.grad.clone() for n, p in peft_attn.named_parameters() if p.grad is not None}
        ref_dx = x_ref.grad.clone() if req_x else None

        peft_attn.zero_grad()
        q_f, k_f, v_f, g_f = family._project_qkv_gate(peft_attn, x_fus)
        sum((o * c).sum() for o, c in zip((q_f, k_f, v_f, g_f), cotangents, strict=True)).backward()
        for out_f, out_r in zip((q_f, k_f, v_f, g_f), (q_r, k_r, v_r, g_r), strict=True):
            torch.testing.assert_close(out_f, out_r, rtol=1e-5, atol=1e-5)
        if req_x:
            torch.testing.assert_close(x_fus.grad, ref_dx, rtol=1e-5, atol=1e-5)
        for name, ref_g in ref_grads.items():
            param = dict(peft_attn.named_parameters())[name]
            torch.testing.assert_close(param.grad, ref_g, rtol=1e-5, atol=1e-5)

        o_in_ref = torch.randn(2, 7, peft_attn.o_proj.in_features, requires_grad=req_x)
        o_in_fus = o_in_ref.detach().clone().requires_grad_(req_x)
        o_r = peft_attn.o_proj(o_in_ref)
        o_cot = torch.randn_like(o_r)
        peft_attn.zero_grad()
        (o_r * o_cot).sum().backward()
        ref_o_grads = {n: p.grad.clone() for n, p in peft_attn.o_proj.named_parameters() if p.grad is not None}
        ref_o_dx = o_in_ref.grad.clone() if req_x else None

        peft_attn.zero_grad()
        o_f = family._project_single_lora(peft_attn.o_proj, o_in_fus)
        (o_f * o_cot).sum().backward()
        torch.testing.assert_close(o_f, o_r, rtol=1e-5, atol=1e-5)
        if req_x:
            torch.testing.assert_close(o_in_fus.grad, ref_o_dx, rtol=1e-5, atol=1e-5)
        for name, ref_g in ref_o_grads.items():
            param = dict(peft_attn.o_proj.named_parameters())[name]
            torch.testing.assert_close(param.grad, ref_g, rtol=1e-5, atol=1e-5)

    # Dropout > 0 and unfrozen base weights must decline fusion.
    peft_attn.q_proj.lora_dropout["default"] = nn.Dropout(0.1)
    assert family._extract_fusable_lora_proj(peft_attn.q_proj) is None
    peft_attn.q_proj.lora_dropout["default"] = nn.Identity()
    assert family._extract_fusable_lora_proj(peft_attn.q_proj) is not None
    peft_attn.q_proj.base_layer.weight.requires_grad_(True)
    assert family._extract_fusable_lora_proj(peft_attn.q_proj) is None


def test_recompute_scope_records_reentrant_mode_and_frozen_head_unshards():
    seen = []

    def _fn(x):
        scope = active_recompute_scope()
        seen.append((scope.is_recompute, scope.is_reentrant))
        return (x * x).sin()

    for reentrant in (True, False):
        seen.clear()
        ckpt = scoped_checkpoint_func(partial(checkpoint, use_reentrant=reentrant))
        x = torch.randn(2, 4, requires_grad=True)
        ckpt(_fn, x).sum().backward()
        assert seen == [(False, reentrant), (True, reentrant)]

    class _MockFSDPHead(nn.Module):
        def __init__(self, requires_grad: bool):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4, 4), requires_grad=requires_grad)
            self.events: list[str] = []

        def unshard(self):
            self.events.append("unshard")

        def reshard(self):
            self.events.append("reshard")

    frozen = _MockFSDPHead(requires_grad=False)
    with liger_ce._unsharded_frozen_head(frozen, reshard_on_exit=True):
        assert frozen.events == ["unshard"]
    assert frozen.events == ["unshard", "reshard"]

    trainable = _MockFSDPHead(requires_grad=True)
    with liger_ce._unsharded_frozen_head(trainable, reshard_on_exit=True):
        pass
    assert trainable.events == []


def test_apply_muse_spark_patches_is_idempotent_on_decoder_layer():
    """Calling apply_muse_spark_patches() twice must not re-wrap MuseSparkTextDecoderLayer.forward."""
    family.apply_muse_spark_patches()
    first_forward = MuseSparkTextDecoderLayer.forward
    family.apply_muse_spark_patches()
    assert MuseSparkTextDecoderLayer.forward is first_forward


def test_select_o_lora_split_h_policy():
    assert ms_kernels._select_o_lora_split_h(1024, 128) == 4
    assert ms_kernels._select_o_lora_split_h(2048, 128) == 4
    assert ms_kernels._select_o_lora_split_h(4096, 128) == 4
    assert ms_kernels._select_o_lora_split_h(8192, 128) == 2
    assert ms_kernels._select_o_lora_split_h(1024, 24) == 1
    assert ms_kernels._select_o_lora_split_h(1024, 48) == 2


def test_fused_attn_proj_lora_cat_cast_out(monkeypatch):
    monkeypatch.setattr(family, "_resolve_lora_dtype", lambda _x, _d: torch.bfloat16)
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    wq = torch.randn(16, 16, dtype=torch.bfloat16)
    wk = torch.randn(8, 16, dtype=torch.bfloat16)
    wv = torch.randn(8, 16, dtype=torch.bfloat16)
    wg = torch.randn(16, 16, dtype=torch.bfloat16)
    qa, ka, va, ga = (torch.randn(4, 16, dtype=torch.float32) for _ in range(4))
    qb = torch.randn(16, 4, dtype=torch.float32)
    kb = torch.randn(8, 4, dtype=torch.float32)
    vb = torch.randn(8, 4, dtype=torch.float32)
    gb = torch.randn(16, 4, dtype=torch.float32)
    outs, _, _, a_cat, _, _, _, _, _ = family._fused_attn_proj_lora_fwd_impl(
        x, wq, wk, wv, wg, None, None, None, None, qa, ka, va, ga, qb, kb, vb, gb, (2.0, 2.0, 2.0, 2.0)
    )
    assert a_cat.dtype == torch.bfloat16
    assert torch.equal(a_cat, torch.cat((qa, ka, va, ga), dim=0).to(torch.bfloat16))
    assert len(outs) == 4 and outs[0].shape == (2, 4, 16)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
