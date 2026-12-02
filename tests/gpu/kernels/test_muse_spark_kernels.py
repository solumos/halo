#!/usr/bin/env python
"""Muse Spark's Triton kernels and softcapped FLCE against eager PyTorch and fp64 references on CUDA: forward,
backward (trained and frozen weights), variable row counts, bit-for-bit determinism, and peak-memory reduction."""

from __future__ import annotations

import contextlib
import copy
import os

import torch
from transformers import MuseSparkConfig, MuseSparkForConditionalGeneration
from transformers.models.muse_spark.configuration_muse_spark import MuseSparkTextConfig
from transformers.models.muse_spark.modeling_muse_spark import (
    MuseSparkResidualGate,
    MuseSparkTextCenteredRMSNorm,
    MuseSparkTextInputScaledRMSNorm,
)

from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.muse_spark import apply_muse_spark_patches, warm_muse_spark
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_MUSE_SPARK_TEXT_CONFIG
from tests.common.numerics import fro_rel_err

KNOB = "HALO_MUSE_SPARK_KERNELS"
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 3e-3}
STOCK_ERROR_RATIO = 1.5
SHAPES = ((1, 64), (137, 300), (256, 4096), (64, 8192))


@contextlib.contextmanager
def _knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB)
        else:
            os.environ[KNOB] = previous


def _assert_within_stock(name: str, kernel_t: torch.Tensor, eager_t: torch.Tensor, fp64_t: torch.Tensor, dtype):
    k_err = fro_rel_err(kernel_t, fp64_t)
    e_err = fro_rel_err(eager_t, fp64_t)
    bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * e_err)
    assert k_err <= bound, f"{name} ({dtype}): kernel rel err {k_err:.3e} > bound {bound:.3e} (eager {e_err:.3e})"


def _check_norm_parity(cls, eps: float, label: str):
    for dtype in (torch.float32, torch.bfloat16):
        for trained in (True, False):
            for n_rows, hidden in SHAPES:
                torch.manual_seed(n_rows * 31 + hidden)
                base = cls(hidden, eps=eps).cuda().to(dtype)
                with torch.no_grad():
                    base.weight.normal_(std=0.25)
                base.weight.requires_grad_(trained)
                x0 = torch.randn(n_rows, hidden, device="cuda", dtype=dtype)
                dy0 = torch.randn(n_rows, hidden, device="cuda", dtype=dtype)

                ref_mod = copy.deepcopy(base).double()
                ref_x = x0.double().detach().requires_grad_(True)
                ref_out = ref_mod(ref_x)
                ref_out.backward(dy0.double())

                results = {}
                for mode in ("0", "1"):
                    mod = copy.deepcopy(base)
                    x = x0.detach().clone().requires_grad_(True)
                    with _knob(mode):
                        out = mod(x)
                        out.backward(dy0)
                    results[mode] = (out.detach(), x.grad.detach(), mod.weight.grad.detach() if trained else None)

                _assert_within_stock(f"{label} out", results["1"][0], results["0"][0], ref_out.detach(), dtype)
                _assert_within_stock(f"{label} dx", results["1"][1], results["0"][1], ref_x.grad.detach(), dtype)
                if trained:
                    _assert_within_stock(
                        f"{label} dw", results["1"][2], results["0"][2], ref_mod.weight.grad.detach(), dtype
                    )


def _check_residual_gate_parity():
    for dtype in (torch.float32, torch.bfloat16):
        for trained in (True, False):
            for n_rows, hidden in SHAPES:
                torch.manual_seed(n_rows * 17 + hidden)
                cfg = MuseSparkTextConfig(**{**TINY_MUSE_SPARK_TEXT_CONFIG, "hidden_size": hidden})
                base = MuseSparkResidualGate(cfg).cuda().to(dtype)
                with torch.no_grad():
                    base.gate.normal_(std=0.5)
                base.gate.requires_grad_(trained)
                res0 = torch.randn(n_rows, hidden, device="cuda", dtype=dtype)
                hid0 = torch.randn(n_rows, hidden, device="cuda", dtype=dtype)
                dy0 = torch.randn(n_rows, hidden, device="cuda", dtype=dtype)

                ref_mod = copy.deepcopy(base).double()
                ref_res = res0.double().detach().requires_grad_(True)
                ref_hid = hid0.double().detach().requires_grad_(True)
                with _knob("0"):
                    ref_out = ref_mod(ref_res, ref_hid)
                ref_out.backward(dy0.double())

                results = {}
                for mode in ("0", "1"):
                    mod = copy.deepcopy(base)
                    res = res0.detach().clone().requires_grad_(True)
                    hid = hid0.detach().clone().requires_grad_(True)
                    with _knob(mode):
                        out = mod(res, hid)
                        out.backward(dy0)
                    results[mode] = (
                        out.detach(),
                        res.grad.detach(),
                        hid.grad.detach(),
                        mod.gate.grad.detach() if trained else None,
                    )

                _assert_within_stock("residual_gate out", results["1"][0], results["0"][0], ref_out.detach(), dtype)
                _assert_within_stock("residual_gate dres", results["1"][1], results["0"][1], ref_res.grad, dtype)
                _assert_within_stock("residual_gate dhid", results["1"][2], results["0"][2], ref_hid.grad, dtype)
                if trained:
                    _assert_within_stock(
                        "residual_gate dg", results["1"][3], results["0"][3], ref_mod.gate.grad, dtype
                    )


def _check_determinism():
    torch.manual_seed(7)
    mod = MuseSparkTextInputScaledRMSNorm(4096, eps=1e-8).cuda().to(torch.bfloat16)
    with torch.no_grad():
        mod.weight.normal_(std=0.2)
    x0 = torch.randn(2048, 4096, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x0)

    def _run():
        m = copy.deepcopy(mod)
        x = x0.detach().clone().requires_grad_(True)
        with _knob("1"):
            out = m(x)
            out.backward(dy)
        return out.detach(), x.grad.detach(), m.weight.grad.detach()

    out1, dx1, dw1 = _run()
    out2, dx2, dw2 = _run()
    assert torch.equal(out1, out2) and torch.equal(dx1, dx2) and torch.equal(dw1, dw2)


def _check_input_scaled_memory_savings():
    """At Muse Spark's 4k packed post_expert_norm shape ([32768, 4096] bf16), the fused kernel must avoid the eager
    fp32 intermediates and cut peak extra memory by more than half."""
    torch.manual_seed(9)
    mod = MuseSparkTextInputScaledRMSNorm(4096, eps=1e-8).cuda().to(torch.bfloat16)
    mod.weight.requires_grad_(False)
    x = torch.randn(32768, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)

    def _measure(mode: str) -> int:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        with _knob(mode):
            out = mod(x)
            out.backward(dy)
        x.grad = None
        return torch.cuda.max_memory_allocated() - base_mem

    eager_peak = _measure("0")
    fused_peak = _measure("1")
    assert fused_peak < 0.5 * eager_peak, (
        f"fused post_expert_norm peak ({fused_peak / 1e6:.1f} MB) did not halve eager ({eager_peak / 1e6:.1f} MB)"
    )


def _check_muse_spark_flce_cuda():
    torch.manual_seed(11)
    cfg = MuseSparkConfig(text_config=TINY_MUSE_SPARK_TEXT_CONFIG)
    ref_model = MuseSparkForConditionalGeneration(cfg).cuda().to(torch.bfloat16).train()
    fused_model = copy.deepcopy(ref_model)
    spec = next(spec for spec in LIGER_FAMILY_SPECS if "muse_spark" in spec.model_types)
    apply_fused_modules_to_model(fused_model, spec, {"fused_linear_cross_entropy": True})
    warm_muse_spark(fused_model)

    input_ids = torch.randint(0, cfg.text_config.vocab_size, (2, 24), device="cuda")
    labels = input_ids.clone()
    labels[:, :4] = -100

    with _knob("1"):
        ref_out = ref_model(input_ids=input_ids, labels=labels)
        ref_out.loss.backward()
        fused_out = fused_model(input_ids=input_ids, labels=labels, return_token_accuracy=True)
        fused_out.loss.backward()

    assert fused_out.logits is None, "Muse Spark FLCE materialized logits"
    assert fused_out.token_accuracy is not None
    torch.testing.assert_close(fused_out.loss.float(), ref_out.loss.float(), rtol=5e-3, atol=5e-3)


def main():
    apply_muse_spark_patches()
    checks: dict[str, bool] = {}
    record_check(
        checks, "centered_rms_norm_parity", lambda: _check_norm_parity(MuseSparkTextCenteredRMSNorm, 1e-5, "centered")
    )
    record_check(
        checks,
        "input_scaled_rms_norm_parity",
        lambda: _check_norm_parity(MuseSparkTextInputScaledRMSNorm, 1e-8, "input_scaled"),
    )
    record_check(checks, "residual_gate_parity", _check_residual_gate_parity)
    record_check(checks, "determinism", _check_determinism)
    record_check(checks, "input_scaled_memory_savings", _check_input_scaled_memory_savings)
    record_check(checks, "muse_spark_flce_cuda", _check_muse_spark_flce_cuda)
    return checks


if __name__ == "__main__":
    gpu_test_main(main)
