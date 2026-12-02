#!/usr/bin/env python
"""CPU contract for Muse Spark's kernel dispatch: patch installation, ``HALO_MUSE_SPARK_KERNELS`` knob toggle,
non-CUDA/hook/DTensor fallbacks, and load-time warmup registration."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from transformers.models.muse_spark.configuration_muse_spark import MuseSparkTextConfig
from transformers.models.muse_spark.modeling_muse_spark import (
    MuseSparkResidualGate,
    MuseSparkTextCenteredRMSNorm,
    MuseSparkTextInputScaledRMSNorm,
)

from halo.models import kernel_warmups
from halo.models.families import muse_spark as family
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
