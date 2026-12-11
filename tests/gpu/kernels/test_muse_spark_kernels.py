#!/usr/bin/env python
"""Muse Spark's Triton kernels and softcapped FLCE against eager PyTorch and fp64 references on CUDA: forward,
backward (trained and frozen weights), variable row counts, bit-for-bit determinism, and peak-memory reduction."""

from __future__ import annotations

import contextlib
import copy
import os
import tempfile
from functools import partial

import torch
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoModelForCausalLM,
    MuseSparkConfig,
    MuseSparkForConditionalGeneration,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.models.muse_spark.configuration_muse_spark import MuseSparkTextConfig
from transformers.models.muse_spark.modeling_muse_spark import (
    MuseSparkMoE,
    MuseSparkResidualGate,
    MuseSparkRMSNorm,
    MuseSparkTextAttention,
    MuseSparkTextCenteredRMSNorm,
    MuseSparkTextInputScaledRMSNorm,
    apply_rotary_pos_emb,
)

from halo.checkpoint import reading as checkpoint_reading
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.muse_spark import EPMuseSparkMoELayer
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map
from halo.kernels.moe_route_sort import (
    replay_sorted_weights,
    sort_routing_by_expert,
    sort_routing_by_expert_with_replay,
)
from halo.kernels.muse_spark import (
    centered_rms_norm,
    input_scaled_rms_norm,
    input_scaled_rms_norm_residual_gate,
    input_scaled_rms_norm_weighted_unpermute,
    qk_rms_norm_rope_bthd,
    replay_frozen_sigmoid_router,
    replay_input_scaled_rms_norm_residual_gate,
    replay_input_scaled_rms_norm_weighted_unpermute,
    rms_norm_residual_gate,
    rms_norm_residual_gate_centered_norm,
    rms_norm_sigmoid_gate,
    rms_norm_sigmoid_gate_lora_a,
    split3_bf16_weight,
    split3_fp32_linear,
)
from halo.model_loading import checkpoint_coverage
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader, WeightAction, WeightPlan
from halo.model_loading.liger import cross_entropy as liger_ce
from halo.model_loading.liger.cross_entropy import _SyncFreeFusedLinearCrossEntropy, apply_muse_spark_cuda_head_patch
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.attention import backend_setup
from halo.models.families import muse_spark as ms_family
from halo.models.families.muse_spark import apply_muse_spark_patches, warm_muse_spark
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import (
    TINY_MUSE_SPARK_AUDIO_CONFIG,
    TINY_MUSE_SPARK_PROJECTOR,
    TINY_MUSE_SPARK_TEXT_CONFIG,
    TINY_MUSE_SPARK_VISION_CONFIG,
)
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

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
    cfg = MuseSparkConfig(
        text_config=TINY_MUSE_SPARK_TEXT_CONFIG,
        vision_config=dict(TINY_MUSE_SPARK_VISION_CONFIG),
        audio_config={**TINY_MUSE_SPARK_AUDIO_CONFIG, "out_hidden_size": TINY_MUSE_SPARK_TEXT_CONFIG["hidden_size"]},
        **TINY_MUSE_SPARK_PROJECTOR,
    )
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


def _check_fused_decoder_and_attention_kernels():
    """Fused post-norm+residual-gate and attention QK-norm/O-norm-sigmoid-gate kernels match eager PyTorch."""
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(13)
        res0 = torch.randn(64, 4096, device="cuda", dtype=dtype)
        x0 = torch.randn(64, 4096, device="cuda", dtype=dtype)
        w0 = torch.randn(4096, device="cuda", dtype=dtype) * 0.2
        g0 = torch.randn(4096, device="cuda", dtype=dtype) * 0.5
        dy0 = torch.randn(64, 4096, device="cuda", dtype=dtype)

        # 1. rms_norm_residual_gate (weightless post_attention_layernorm + post_attention_residual_gate)
        for trained in (False, True):
            r_ref, x_ref = res0.double().requires_grad_(True), x0.double().requires_grad_(True)
            g_ref = g0.double().requires_grad_(trained)
            w_tmp = g_ref / 0.3
            b_ref = torch.sigmoid(w_tmp)
            a_ref = torch.sqrt(torch.clamp(torch.sigmoid(-w_tmp) * (1.0 + b_ref), min=1e-3))
            n_ref = x_ref * torch.rsqrt(x_ref.pow(2).mean(-1, keepdim=True) + 1e-8)
            y_ref = a_ref * r_ref + b_ref * n_ref
            y_ref.backward(dy0.double())

            r_e, x_e, g_e = (
                res0.clone().requires_grad_(True),
                x0.clone().requires_grad_(True),
                g0.clone().requires_grad_(trained),
            )
            n_e = (x_e.float() * torch.rsqrt(x_e.float().pow(2).mean(-1, keepdim=True) + 1e-8)).to(dtype)
            we = g_e.float() / 0.3
            be = torch.sigmoid(we)
            ae = torch.sqrt(torch.clamp(torch.sigmoid(-we) * (1.0 + be), min=1e-3))
            y_e = (ae * r_e + be * n_e).to(dtype)
            y_e.backward(dy0)

            r_k, x_k, g_k = (
                res0.clone().requires_grad_(True),
                x0.clone().requires_grad_(True),
                g0.clone().requires_grad_(trained),
            )
            y_k = rms_norm_residual_gate(r_k, x_k, g_k, 0.3, 1e-3, 1e-8)
            y_k.backward(dy0)

            _assert_within_stock("attn_res out", y_k.detach(), y_e.detach(), y_ref.detach(), dtype)
            _assert_within_stock("attn_res dres", r_k.grad, r_e.grad, r_ref.grad, dtype)
            _assert_within_stock("attn_res dx", x_k.grad, x_e.grad, x_ref.grad, dtype)
            if trained:
                _assert_within_stock("attn_res dg", g_k.grad, g_e.grad, g_ref.grad, dtype)

        # 2. input_scaled_rms_norm_residual_gate (post_feedforward_layernorm + post_feedforward_residual_gate)
        for trained in (False, True):
            r_ref, x_ref = res0.double().requires_grad_(True), x0.double().requires_grad_(True)
            w_ref, g_ref = w0.double().requires_grad_(trained), g0.double().requires_grad_(trained)
            z_ref = x_ref * (1.0 + w_ref)
            n_ref = z_ref * torch.rsqrt(z_ref.pow(2).mean(-1, keepdim=True) + 1e-8)
            w_tmp = g_ref / 0.3
            b_ref = torch.sigmoid(w_tmp)
            a_ref = torch.sqrt(torch.clamp(torch.sigmoid(-w_tmp) * (1.0 + b_ref), min=1e-3))
            y_ref = a_ref * r_ref + b_ref * n_ref
            y_ref.backward(dy0.double())

            r_e, x_e = res0.clone().requires_grad_(True), x0.clone().requires_grad_(True)
            w_e, g_e = w0.clone().requires_grad_(trained), g0.clone().requires_grad_(trained)
            z_e = (x_e.float() * (1.0 + w_e).float()).to(dtype).float()
            n_e = (z_e * torch.rsqrt(z_e.pow(2).mean(-1, keepdim=True) + 1e-8)).to(dtype)
            we = g_e.float() / 0.3
            be = torch.sigmoid(we)
            ae = torch.sqrt(torch.clamp(torch.sigmoid(-we) * (1.0 + be), min=1e-3))
            y_e = (ae * r_e + be * n_e).to(dtype)
            y_e.backward(dy0)

            r_k, x_k = res0.clone().requires_grad_(True), x0.clone().requires_grad_(True)
            w_k, g_k = w0.clone().requires_grad_(trained), g0.clone().requires_grad_(trained)
            y_k = input_scaled_rms_norm_residual_gate(r_k, x_k, w_k, g_k, 0.3, 1e-3, 1e-8)
            y_k.backward(dy0)

            _assert_within_stock("ffn_res out", y_k.detach(), y_e.detach(), y_ref.detach(), dtype)
            _assert_within_stock("ffn_res dres", r_k.grad, r_e.grad, r_ref.grad, dtype)
            _assert_within_stock("ffn_res dx", x_k.grad, x_e.grad, x_ref.grad, dtype)
            if trained:
                _assert_within_stock("ffn_res dw", w_k.grad, w_e.grad, w_ref.grad, dtype)
                _assert_within_stock("ffn_res dg", g_k.grad, g_e.grad, g_ref.grad, dtype)

        # 3. qk_rms_norm_rope_bthd (RoPE, orthogonal_rope=True, and NoPE contiguous BTHD) + rms_norm_sigmoid_gate
        q0 = torch.randn(2, 37, 16, 64, device="cuda", dtype=dtype)
        k0 = torch.randn(2, 37, 4, 64, device="cuda", dtype=dtype)
        dq0 = torch.randn_like(q0)
        dk0 = torch.randn_like(k0)
        half_angles = torch.randn(2, 37, 32, device="cuda", dtype=torch.float32)
        sym_angles = torch.cat((half_angles, half_angles), dim=-1)
        arb_angles = torch.randn(2, 37, 64, device="cuda", dtype=torch.float32)
        cos_sym, sin_sym = torch.cos(sym_angles).to(dtype), torch.sin(sym_angles).to(dtype)
        cos_arb, sin_arb = torch.cos(arb_angles).to(dtype), torch.sin(arb_angles).to(dtype)

        for use_rope, cos_b, ortho in (
            (True, 2, False),
            (True, 1, False),
            (True, 2, True),
            (True, 1, True),
            (False, 0, True),
        ):
            c_in = (cos_sym if ortho else cos_arb)[:cos_b] if use_rope else None
            s_in = (sin_sym if ortho else sin_arb)[:cos_b] if use_rope else None

            q_ref = q0.double().requires_grad_(True)
            k_ref = k0.double().requires_grad_(True)
            qn_ref = (q_ref * torch.rsqrt(q_ref.pow(2).mean(-1, keepdim=True) + 1e-5)) * 5.473
            kn_ref = k_ref * torch.rsqrt(k_ref.pow(2).mean(-1, keepdim=True) + 1e-5)
            if use_rope:
                qo_ref, ko_ref = apply_rotary_pos_emb(
                    qn_ref.transpose(1, 2), kn_ref.transpose(1, 2), c_in.double(), s_in.double()
                )
                qo_ref, ko_ref = qo_ref.transpose(1, 2), ko_ref.transpose(1, 2)
            else:
                qo_ref, ko_ref = qn_ref, kn_ref
            torch.autograd.backward((qo_ref, ko_ref), (dq0.double(), dk0.double()))

            q_e = q0.clone().requires_grad_(True)
            k_e = k0.clone().requires_grad_(True)
            qn_e = (q_e.float() * torch.rsqrt(q_e.float().pow(2).mean(-1, keepdim=True) + 1e-5)).to(dtype) * 5.473
            kn_e = (k_e.float() * torch.rsqrt(k_e.float().pow(2).mean(-1, keepdim=True) + 1e-5)).to(dtype)
            if use_rope:
                qo_e, ko_e = apply_rotary_pos_emb(qn_e.transpose(1, 2), kn_e.transpose(1, 2), c_in, s_in)
                qo_e, ko_e = qo_e.transpose(1, 2), ko_e.transpose(1, 2)
            else:
                qo_e, ko_e = qn_e, kn_e
            torch.autograd.backward((qo_e, ko_e), (dq0, dk0))

            q_k = q0.clone().requires_grad_(True)
            k_k = k0.clone().requires_grad_(True)
            qo_k, ko_k = qk_rms_norm_rope_bthd(q_k, k_k, c_in, s_in, 1e-5, 5.473, orthogonal_rope=ortho)
            torch.autograd.backward((qo_k, ko_k), (dq0, dk0))
            assert qo_k.is_contiguous() and ko_k.is_contiguous()
            tag = f"qk_bthd[rope={use_rope},cb={cos_b},ortho={ortho}]"
            _assert_within_stock(f"{tag} q_out", qo_k.detach(), qo_e.detach(), qo_ref.detach(), dtype)
            _assert_within_stock(f"{tag} k_out", ko_k.detach(), ko_e.detach(), ko_ref.detach(), dtype)
            _assert_within_stock(f"{tag} dq", q_k.grad, q_e.grad, q_ref.grad, dtype)
            _assert_within_stock(f"{tag} dk", k_k.grad, k_e.grad, k_ref.grad, dtype)

        # 3b. Release-head-count 2-token K-head packing (128Q/16KV, H_TILE=32 -> K_TOKS_PER_CTA=2) with odd T=37.
        qr0 = torch.randn(1, 37, 128, 64, device="cuda", dtype=dtype)
        kr0 = torch.randn(1, 37, 16, 64, device="cuda", dtype=dtype)
        dqr0 = torch.randn_like(qr0)
        dkr0 = torch.randn_like(kr0)
        c_odd, s_odd = cos_sym[:1], sin_sym[:1]
        qr_ref = qr0.double().requires_grad_(True)
        kr_ref = kr0.double().requires_grad_(True)
        qnr_ref = (qr_ref * torch.rsqrt(qr_ref.pow(2).mean(-1, keepdim=True) + 1e-5)) * 5.473
        knr_ref = kr_ref * torch.rsqrt(kr_ref.pow(2).mean(-1, keepdim=True) + 1e-5)
        qor_ref, kor_ref = apply_rotary_pos_emb(
            qnr_ref.transpose(1, 2), knr_ref.transpose(1, 2), c_odd.double(), s_odd.double()
        )
        qor_ref, kor_ref = qor_ref.transpose(1, 2), kor_ref.transpose(1, 2)
        torch.autograd.backward((qor_ref, kor_ref), (dqr0.double(), dkr0.double()))

        qr_e = qr0.clone().requires_grad_(True)
        kr_e = kr0.clone().requires_grad_(True)
        qnr_e = (qr_e.float() * torch.rsqrt(qr_e.float().pow(2).mean(-1, keepdim=True) + 1e-5)).to(dtype) * 5.473
        knr_e = (kr_e.float() * torch.rsqrt(kr_e.float().pow(2).mean(-1, keepdim=True) + 1e-5)).to(dtype)
        qor_e, kor_e = apply_rotary_pos_emb(qnr_e.transpose(1, 2), knr_e.transpose(1, 2), c_odd, s_odd)
        qor_e, kor_e = qor_e.transpose(1, 2), kor_e.transpose(1, 2)
        torch.autograd.backward((qor_e, kor_e), (dqr0, dkr0))

        qr_k = qr0.clone().requires_grad_(True)
        kr_k = kr0.clone().requires_grad_(True)
        qor_k, kor_k = qk_rms_norm_rope_bthd(qr_k, kr_k, c_odd, s_odd, 1e-5, 5.473, orthogonal_rope=True)
        torch.autograd.backward((qor_k, kor_k), (dqr0, dkr0))
        _assert_within_stock("qk_bthd_128x16_odd q_out", qor_k.detach(), qor_e.detach(), qor_ref.detach(), dtype)
        _assert_within_stock("qk_bthd_128x16_odd k_out", kor_k.detach(), kor_e.detach(), kor_ref.detach(), dtype)
        _assert_within_stock("qk_bthd_128x16_odd dq", qr_k.grad, qr_e.grad, qr_ref.grad, dtype)
        _assert_within_stock("qk_bthd_128x16_odd dk", kr_k.grad, kr_e.grad, kr_ref.grad, dtype)

        a0 = torch.randn(2, 37, 16, 64, device="cuda", dtype=dtype)
        gl0 = torch.randn(2, 37, 16 * 64, device="cuda", dtype=dtype)
        da0 = torch.randn_like(a0)
        a_ref, gl_ref = a0.double().requires_grad_(True), gl0.double().requires_grad_(True)
        o_ref = (a_ref * torch.rsqrt(a_ref.pow(2).mean(-1, keepdim=True) + 1e-5)) * torch.sigmoid(
            gl_ref.view_as(a_ref)
        )
        o_ref.backward(da0.double())

        a_e, gl_e = a0.clone().requires_grad_(True), gl0.clone().requires_grad_(True)
        o_e = (a_e.float() * torch.rsqrt(a_e.float().pow(2).mean(-1, keepdim=True) + 1e-5)).to(dtype) * torch.sigmoid(
            gl_e.view_as(a_e)
        )
        o_e.backward(da0)

        a_k, gl_k = a0.clone().requires_grad_(True), gl0.clone().requires_grad_(True)
        o_k = rms_norm_sigmoid_gate(a_k, gl_k, 1e-5)
        o_k.backward(da0)
        _assert_within_stock("o_norm_sigmoid out", o_k.detach(), o_e.detach(), o_ref.detach(), dtype)
        _assert_within_stock("o_norm_sigmoid da", a_k.grad, a_e.grad, a_ref.grad, dtype)
        _assert_within_stock("o_norm_sigmoid dg", gl_k.grad, gl_e.grad, gl_ref.grad, dtype)


def _check_fused_attention_lora_and_bthd_flash():
    """End-to-end ``MuseSparkTextAttention`` with single-adapter LoRA matches eager on both flash (BTHD) and sdpa,
    including Layer-0 frozen input (``requires_grad=False``) and trainable input (``requires_grad=True``)."""
    for dtype in (torch.bfloat16, torch.float32):
        torch.manual_seed(23)
        cfg = MuseSparkTextConfig(
            **{
                **TINY_MUSE_SPARK_TEXT_CONFIG,
                "hidden_size": 256,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 32,
            }
        )
        cfg._attn_implementation = "flash_attention_2" if dtype == torch.bfloat16 else "sdpa"
        base_attn = MuseSparkTextAttention(cfg, layer_idx=0).cuda().to(dtype)
        lora_cfg = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"]
        )
        peft_attn = inject_adapter_in_model(lora_cfg, base_attn).cuda().to(dtype)
        for name, param in peft_attn.named_parameters():
            param.requires_grad_("lora_" in name)
            if "lora_B" in name:
                with torch.no_grad():
                    param.normal_(std=0.1)
        warm_muse_spark(peft_attn)

        x0 = torch.randn(2, 33, cfg.hidden_size, device="cuda", dtype=dtype)
        dy0 = torch.randn_like(x0)
        half_angles = torch.randn(2, 33, cfg.head_dim // 2, device="cuda", dtype=torch.float32)
        angles = torch.cat((half_angles, half_angles), dim=-1)
        pos_emb = (torch.cos(angles).to(dtype), torch.sin(angles).to(dtype))

        for use_rope in (True, False):
            for req_x in (True, False):
                results = {}
                for mode in ("0", "1"):
                    mod = copy.deepcopy(peft_attn)
                    x = x0.detach().clone().requires_grad_(req_x)
                    with _knob(mode):
                        out, _ = mod(x, position_embeddings=pos_emb if use_rope else None)
                        out.backward(dy0)
                    grads = {n: p.grad.detach() for n, p in mod.named_parameters() if p.grad is not None}
                    results[mode] = (out.detach(), x.grad.detach() if req_x else None, grads)

                tol = 3e-2 if dtype == torch.bfloat16 else 2e-5
                assert fro_rel_err(results["1"][0], results["0"][0]) < tol
                if req_x:
                    assert fro_rel_err(results["1"][1], results["0"][1]) < tol
                assert results["1"][2].keys() == results["0"][2].keys()
                for name, g_ref in results["0"][2].items():
                    if g_ref.norm() > 0:
                        assert fro_rel_err(results["1"][2][name], g_ref) < tol, f"{name} ({dtype}, rope={use_rope})"

    # Release LoRA regime: bf16 frozen base + fp32 trainable LoRA params under CUDA bf16 autocast
    # (exercises fused cat+cast lora_A and out_dtype=torch.float32 backward GEMMs).
    torch.manual_seed(29)
    cfg = MuseSparkTextConfig(
        **{
            **TINY_MUSE_SPARK_TEXT_CONFIG,
            "hidden_size": 256,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 32,
        }
    )
    cfg._attn_implementation = "flash_attention_2"
    base_attn = MuseSparkTextAttention(cfg, layer_idx=0).cuda().to(torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"]
    )
    peft_attn = inject_adapter_in_model(lora_cfg, base_attn).cuda()
    for name, param in peft_attn.named_parameters():
        is_lora = "lora_" in name
        param.requires_grad_(is_lora)
        with torch.no_grad():
            if is_lora:
                param.data = param.data.float()
                if "lora_B" in name:
                    param.normal_(std=0.1)
            else:
                param.data = param.data.to(torch.bfloat16)
    x0 = torch.randn(2, 33, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    dy0 = torch.randn_like(x0)
    half_angles = torch.randn(2, 33, cfg.head_dim // 2, device="cuda", dtype=torch.float32)
    angles = torch.cat((half_angles, half_angles), dim=-1)
    pos_emb = (torch.cos(angles).to(torch.bfloat16), torch.sin(angles).to(torch.bfloat16))
    results_ac = {}
    for mode in ("0", "1"):
        mod = copy.deepcopy(peft_attn)
        x = x0.detach().clone().requires_grad_(True)
        with _knob(mode), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out, _ = mod(x, position_embeddings=pos_emb)
            out.backward(dy0)
        grads = {n: p.grad.detach() for n, p in mod.named_parameters() if p.grad is not None}
        results_ac[mode] = (out.detach(), x.grad.detach(), grads)
    assert fro_rel_err(results_ac["1"][0], results_ac["0"][0]) < 3e-2
    assert fro_rel_err(results_ac["1"][1], results_ac["0"][1]) < 3e-2
    for name, g_ref in results_ac["0"][2].items():
        assert results_ac["1"][2][name].dtype == torch.float32
        if g_ref.norm() > 0:
            assert fro_rel_err(results_ac["1"][2][name], g_ref) < 3e-2, f"autocast fp32 lora {name}"


def _check_fused_post_expert_unpermute():
    """Fused ``input_scaled_rms_norm_weighted_unpermute`` matches unfused ``input_scaled_rms_norm`` +
    ``MoEWeightedUnpermute`` (and fp64) across trained/frozen norm weights, sparse inv_map sentinels, and cuts peak
    memory by avoiding the ``[8T, 4096]`` ``expert_out`` tensor."""
    for dtype in (torch.float32, torch.bfloat16):
        for trained_nw in (False, True):
            torch.manual_seed(37)
            n_out, top_k, hidden = 64, 8, 4096
            n_src = n_out * top_k - 13  # partial slots exercise inv_map sentinel == n_src
            tok_idx = torch.randint(0, n_out, (n_src,), device="cuda", dtype=torch.long)
            # Cap per-token slot count to top_k so build_inv_map fits width=top_k.
            counts = torch.bincount(tok_idx, minlength=n_out)
            keep = []
            seen = [0] * n_out
            for idx_val in tok_idx.tolist():
                if seen[idx_val] < top_k:
                    seen[idx_val] += 1
                    keep.append(idx_val)
            tok_idx = torch.tensor(keep, device="cuda", dtype=torch.long)
            n_src = tok_idx.numel()
            inv_map = build_inv_map(tok_idx, n_out, top_k)

            y0 = torch.randn(n_src, hidden, device="cuda", dtype=dtype)
            nw0 = torch.randn(hidden, device="cuda", dtype=dtype) * 0.2
            sw0 = torch.randn(n_src, device="cuda", dtype=dtype) * 0.5
            dy0 = torch.randn(n_out, hidden, device="cuda", dtype=dtype)

            # fp64 reference
            y_ref = y0.double().requires_grad_(True)
            nw_ref = nw0.double().requires_grad_(trained_nw)
            sw_ref = sw0.double().requires_grad_(True)
            z_ref = y_ref * (1.0 + nw_ref)
            exp_ref = z_ref * torch.rsqrt(z_ref.pow(2).mean(-1, keepdim=True) + 1e-8)
            pad = torch.zeros(1, hidden, device="cuda", dtype=torch.float64)
            out_ref = (torch.cat([exp_ref * sw_ref.unsqueeze(-1), pad], dim=0)[inv_map]).sum(dim=1)
            out_ref.backward(dy0.double())

            # Unfused baseline (Phase 1 input_scaled_rms_norm + MoEWeightedUnpermute)
            y_u = y0.clone().requires_grad_(True)
            nw_u = nw0.clone().requires_grad_(trained_nw)
            sw_u = sw0.clone().requires_grad_(True)
            out_u = MoEWeightedUnpermute.apply(input_scaled_rms_norm(y_u, nw_u, 1e-8), sw_u, tok_idx, inv_map)
            out_u.backward(dy0)

            # Fused P2-C kernel
            y_f = y0.clone().requires_grad_(True)
            nw_f = nw0.clone().requires_grad_(trained_nw)
            sw_f = sw0.clone().requires_grad_(True)
            out_f = input_scaled_rms_norm_weighted_unpermute(y_f, nw_f, sw_f, tok_idx, inv_map, 1e-8)
            out_f.backward(dy0)

            _assert_within_stock("post_exp_unperm out", out_f.detach(), out_u.detach(), out_ref.detach(), dtype)
            _assert_within_stock("post_exp_unperm dy", y_f.grad, y_u.grad, y_ref.grad, dtype)
            _assert_within_stock("post_exp_unperm dsw", sw_f.grad, sw_u.grad, sw_ref.grad, dtype)
            if trained_nw:
                _assert_within_stock("post_exp_unperm dnw", nw_f.grad, nw_u.grad, nw_ref.grad, dtype)
            assert counts.numel() == n_out

    # Verify WRITE_Y=False does not corrupt y_raw in place and rstd._halo_n_out fallback sets replay shape.
    torch.manual_seed(41)
    n_out, top_k, hidden = 16, 4, 256
    tok_idx = torch.arange(n_out, device="cuda", dtype=torch.long).repeat_interleave(top_k)
    inv_map = build_inv_map(tok_idx, n_out, top_k)
    y_frozen = torch.randn(n_out * top_k, hidden, device="cuda", dtype=torch.bfloat16)
    y_snap = y_frozen.clone()
    nw = torch.randn(hidden, device="cuda", dtype=torch.bfloat16) * 0.2
    sw = torch.randn(n_out * top_k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    slot: dict = {}
    out_p1 = input_scaled_rms_norm_weighted_unpermute(y_frozen, nw, sw, tok_idx, inv_map, 1e-8, rstd_slot=slot)
    out_p1.backward(torch.randn_like(out_p1))
    assert torch.equal(y_frozen, y_snap), "WRITE_Y=False backward corrupted frozen y_raw in place"
    out_p2 = replay_input_scaled_rms_norm_weighted_unpermute(y_frozen, nw, sw, tok_idx, slot["rstd"])
    assert out_p2.shape == (n_out, hidden), f"expected {(n_out, hidden)} replay shape, got {out_p2.shape}"


def _check_fused_attn_res_pre_ffn_and_replay_router_bwd():
    """Fused post_attn+residual_gate+pre_ffn matches sequential kernels (trainable, frozen, and Layer-0 frozen res),
    and fused sparse Triton replay_frozen_sigmoid_router backward matches FP32 reference including duplicate indices."""
    for dtype in (torch.float32, torch.bfloat16):
        for trained_params in (False, True):
            for req_res in (True, False):
                torch.manual_seed(61)
                n_rows, hidden = 128, 4096 if dtype == torch.bfloat16 else 256
                res0 = torch.randn(n_rows, hidden, device="cuda", dtype=dtype)
                x0 = torch.randn(n_rows, hidden, device="cuda", dtype=dtype)
                gate0 = torch.randn(hidden, device="cuda", dtype=dtype) * 0.3
                pw0 = torch.randn(hidden, device="cuda", dtype=dtype) * 0.2
                gr0 = torch.randn_like(res0)
                gn0 = torch.randn_like(res0)

                r_ref = res0.double().requires_grad_(req_res)
                x_ref = x0.double().requires_grad_(True)
                g_ref = gate0.double().requires_grad_(trained_params)
                p_ref = pw0.double().requires_grad_(trained_params)
                w_ref = g_ref / 1.0
                beta_ref = torch.sigmoid(w_ref)
                alpha_ref = torch.sqrt(torch.clamp(torch.sigmoid(-w_ref) * (1.0 + beta_ref), min=1e-6))
                nx_ref = x_ref * torch.rsqrt(x_ref.pow(2).mean(-1, keepdim=True) + 1e-8)
                res_out_ref = alpha_ref * r_ref + beta_ref * nx_ref
                norm_out_ref = (
                    res_out_ref * torch.rsqrt(res_out_ref.pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + p_ref)
                )
                torch.autograd.backward((res_out_ref, norm_out_ref), (gr0.double(), gn0.double()))

                r_s = res0.clone().requires_grad_(req_res)
                x_s = x0.clone().requires_grad_(True)
                g_s = gate0.clone().requires_grad_(trained_params)
                p_s = pw0.clone().requires_grad_(trained_params)
                res_out_s = rms_norm_residual_gate(r_s, x_s, g_s, 1.0, 1e-6, 1e-8)
                norm_out_s = (
                    res_out_s.float()
                    * torch.rsqrt(res_out_s.float().pow(2).mean(-1, keepdim=True) + 1e-5)
                    * (1.0 + p_s).float()
                ).to(dtype)
                torch.autograd.backward((res_out_s, norm_out_s), (gr0, gn0))

                r_f = res0.clone().requires_grad_(req_res)
                x_f = x0.clone().requires_grad_(True)
                g_f = gate0.clone().requires_grad_(trained_params)
                p_f = pw0.clone().requires_grad_(trained_params)
                res_out_f, norm_out_f = rms_norm_residual_gate_centered_norm(r_f, x_f, g_f, p_f, 1.0, 1e-6, 1e-8, 1e-5)
                torch.autograd.backward((res_out_f, norm_out_f), (gr0, gn0))

                _assert_within_stock(
                    "fused3 res_out", res_out_f.detach(), res_out_s.detach(), res_out_ref.detach(), dtype
                )
                _assert_within_stock(
                    "fused3 norm_out", norm_out_f.detach(), norm_out_s.detach(), norm_out_ref.detach(), dtype
                )
                _assert_within_stock("fused3 dx", x_f.grad, x_s.grad, x_ref.grad, dtype)
                if req_res:
                    _assert_within_stock("fused3 dres", r_f.grad, r_s.grad, r_ref.grad, dtype)
                if trained_params:
                    _assert_within_stock("fused3 dgate", g_f.grad, g_s.grad, g_ref.grad, dtype)
                    _assert_within_stock("fused3 dpw", p_f.grad, p_s.grad, p_ref.grad, dtype)

    # Sparse Triton replay_frozen_sigmoid_router backward vs FP32 reference (including duplicate expert indices).
    torch.manual_seed(67)
    n_rows, hidden, n_experts, top_k = 128, 8192, 256, 8
    flat0 = torch.randn(n_rows, hidden, device="cuda", dtype=torch.bfloat16)
    w_fp32 = torch.randn(n_experts, hidden, device="cuda", dtype=torch.float32) * 0.05
    w_cat3 = split3_bf16_weight(w_fp32)
    topk_idx = torch.randint(0, n_experts, (n_rows, top_k), device="cuda", dtype=torch.long)
    topk_idx[0, 1] = topk_idx[0, 0]  # duplicate index exercises scatter_add equivalence
    mult, rsf, eps = 0.25, 2.5, 1e-6
    g_tw = torch.randn(n_rows, top_k, device="cuda", dtype=torch.float32)

    flat_ref = flat0.clone().requires_grad_(True)
    logits_ref = F.linear(flat_ref.float(), w_fp32) * mult
    scores_all = torch.sigmoid(logits_ref)
    raw_topk_ref = scores_all.gather(1, topk_idx)
    tw_ref = (raw_topk_ref / (raw_topk_ref.sum(dim=-1, keepdim=True) + eps)) * rsf
    tw_ref.backward(g_tw)

    flat_tri = flat0.clone().requires_grad_(True)
    tw_tri = replay_frozen_sigmoid_router(flat_tri, w_cat3, topk_idx, raw_topk_ref.detach(), mult, rsf, eps)
    tw_tri.backward(g_tw)
    assert fro_rel_err(tw_tri.detach(), tw_ref.detach()) < 1e-6
    assert fro_rel_err(flat_tri.grad, flat_ref.grad) < 2e-3


def _check_split3_router_and_replay():
    """Exact 3-split BF16 Tensor-Core FP32 router matches FP32 SGEMM with zero top-8 flips and exact backward, and
    Pass-2 replay inside ``RecomputeScope`` skips the router GEMM while preserving exact gradients."""
    torch.manual_seed(43)
    x0 = torch.randn(512, 8192, device="cuda", dtype=torch.bfloat16)
    w_fp32 = torch.randn(256, 8192, device="cuda", dtype=torch.float32) * 0.05
    mult = 0.25
    w_cat3 = split3_bf16_weight(w_fp32)
    # 3-split decomposition must reconstruct every normal FP32 entry bit-exactly.
    reconstructed = w_cat3[:256].float() + w_cat3[256:512].float() + w_cat3[512:].float()
    assert torch.equal(reconstructed, w_fp32), "split3_bf16_weight failed bit-exact FP32 reconstruction"

    x_ref = x0.clone().requires_grad_(True)
    logits_ref = F.linear(x_ref.float(), w_fp32) * mult
    x_s3 = x0.clone().requires_grad_(True)
    logits_s3 = split3_fp32_linear(x_s3, w_cat3, mult)
    assert fro_rel_err(logits_s3.detach(), logits_ref.detach()) < 1e-5
    top_ref = torch.topk(logits_ref.detach(), 8, dim=-1).indices.sort(dim=-1).values
    top_s3 = torch.topk(logits_s3.detach(), 8, dim=-1).indices.sort(dim=-1).values
    assert torch.equal(top_s3, top_ref), "split3 router flipped top-8 expert selection"

    g_logits = torch.randn_like(logits_ref)
    logits_ref.backward(g_logits)
    logits_s3.backward(g_logits)
    assert fro_rel_err(x_s3.grad, x_ref.grad) < 2e-3

    # End-to-end EPMuseSparkMoELayer with frozen router inside RecomputeScope.
    cfg = MuseSparkTextConfig(
        **{
            **TINY_MUSE_SPARK_TEXT_CONFIG,
            "hidden_size": 256,
            "moe_hidden_size": 128,
            "moe_intermediate_size": 128,
            "num_local_experts": 16,
            "num_experts_per_tok": 4,
        }
    )
    orig = MuseSparkMoE(cfg).cuda().to(torch.bfloat16)
    ep_cfg = EPConfig(
        ep_size=1,
        stage_world_size=1,
        nvlink_domain_size=1,
        experts_fsdp_managed=False,
        fp32_router=True,
    )
    ep_cfg.finalize_expert_assignment(16)
    base_layer = EPMuseSparkMoELayer(orig, ep_cfg).cuda().train()
    with torch.no_grad():
        for p in base_layer.parameters():
            p.normal_(std=0.05)
    base_layer.gate.weight.requires_grad_(False)
    base_layer.gate_up_proj.requires_grad_(False)
    base_layer.down_proj.requires_grad_(False)

    hx = torch.randn(2, 16, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    dhx = torch.randn_like(hx)
    scoped_ckpt = scoped_checkpoint_func(partial(checkpoint, use_reentrant=True))

    results = {}
    for mode in ("0", "1"):
        layer = copy.deepcopy(base_layer)
        x = hx.detach().clone().requires_grad_(True)
        with _knob(mode):
            out = scoped_ckpt(layer, x)
            out.backward(dhx)
        results[mode] = (out.detach(), x.grad.detach())
    fwd_err = fro_rel_err(results["1"][0], results["0"][0])
    bwd_err = fro_rel_err(results["1"][1], results["0"][1])
    assert fwd_err < 1.5e-2, f"split3_router e2e fwd_err={fwd_err:.3e}"
    assert bwd_err < 1.5e-2, f"split3_router e2e bwd_err={bwd_err:.3e}"


def _check_route_sort_replay_and_chunked_moe():
    """Wave S6-1 route-sort Pass-2 replay matches full counting sort bit-for-bit (fwd & bwd),
    and expert-group chunked Pass-1 MoE compute (when present) matches unchunked output bit-for-bit."""
    torch.manual_seed(51)
    n_rows, top_k, n_local = 64, 8, 16
    experts = torch.randint(-1, n_local, (n_rows, top_k), device="cuda", dtype=torch.long)
    weights0 = torch.randn(n_rows, top_k, device="cuda", dtype=torch.float32)
    counts = tuple(int((experts == e).sum().item()) for e in range(n_local))

    w_ref = weights0.clone().requires_grad_(True)
    tok_r, sw_r, eids_r, offs_r, inv_r = sort_routing_by_expert(experts, w_ref, n_local, counts)
    g_sw = torch.randn_like(sw_r)
    sw_r.backward(g_sw)

    w_p1 = weights0.clone().requires_grad_(True)
    tok_1, sw_1, eids_1, offs_1, inv_1, dest = sort_routing_by_expert_with_replay(experts, w_p1, n_local, counts)
    assert (
        torch.equal(tok_1, tok_r)
        and torch.equal(sw_1, sw_r)
        and torch.equal(eids_1, eids_r)
        and torch.equal(offs_1, offs_r)
        and torch.equal(inv_1, inv_r)
    )

    w_p2 = weights0.clone().requires_grad_(True)
    sw_2 = replay_sorted_weights(w_p2, dest, sw_1.shape[0])
    sw_2.backward(g_sw)
    assert torch.equal(sw_2, sw_r)
    assert torch.equal(w_p2.grad, w_ref.grad)

    if not hasattr(EPMuseSparkMoELayer, "_chunked_no_grad_grouped_ffn"):
        return

    # Chunked Pass-1 no_grad MoE compute parity vs unchunked.
    cfg = MuseSparkTextConfig(
        **{
            **TINY_MUSE_SPARK_TEXT_CONFIG,
            "hidden_size": 256,
            "moe_hidden_size": 128,
            "moe_intermediate_size": 128,
            "num_local_experts": 16,
            "num_experts_per_tok": 4,
        }
    )
    orig = MuseSparkMoE(cfg).cuda().to(torch.bfloat16)
    ep_cfg = EPConfig(
        ep_size=1,
        stage_world_size=1,
        nvlink_domain_size=1,
        experts_fsdp_managed=False,
        fp32_router=True,
    )
    ep_cfg.finalize_expert_assignment(16)
    layer = EPMuseSparkMoELayer(orig, ep_cfg).cuda().eval()
    tokens = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
    exp_local = torch.randint(0, 16, (32, 4), device="cuda", dtype=torch.long)
    w_local = torch.rand(32, 4, device="cuda", dtype=torch.float32)
    c_local = tuple(int((exp_local == e).sum().item()) for e in range(16))
    with torch.no_grad():
        s_tok, offs, _, _, _, _ = layer._sort_tokens_for_grouped_mm(tokens, exp_local, w_local, recv_counts=None)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_y = layer._expert_proj(
                layer._glu_combine_packed(layer._expert_proj(s_tok, "gate_up_proj", offs, torch.bfloat16)),
                "down_proj",
                offs,
                torch.bfloat16,
            )
            chk_y = layer._chunked_no_grad_grouped_ffn(s_tok, offs, c_local, torch.bfloat16)
    assert torch.equal(chk_y, ref_y), "chunked Pass-1 MoE compute diverged from unchunked"


def _check_pinned_lazy_safetensors_loader():
    """Direct ``libc.pread`` + bump-pointer packed quad-buffered pinned H2D ``SafetensorsWeightLoader`` matches exact
    tensor values across large >64 MiB tensors, packed small tensors, dim-0 ``EXPERT_SHARD`` slicing (zero mmap
    fallback), and dim-1 ``EXPERT_SHARD`` fallback."""
    torch.manual_seed(59)
    with tempfile.TemporaryDirectory() as tmpdir:
        # 36M bf16 elements = 72 MiB (> 64 MiB quad-buffered pinned chunk) to exercise multi-threaded pread staging.
        big_bf16 = torch.randn(4096, 9216, dtype=torch.bfloat16)
        experts_bf16 = torch.randn(8, 64, 128, dtype=torch.bfloat16)
        router_fp32 = torch.randn(8, 128, dtype=torch.float32)
        smalls = {f"small_{i}": torch.randn(37 + i, dtype=torch.bfloat16) for i in range(64)}
        save_file({"big": big_bf16, "router": router_fp32, **smalls}, os.path.join(tmpdir, "shard_a.safetensors"))
        save_file({"experts": experts_bf16}, os.path.join(tmpdir, "shard_b.safetensors"))

        class _Shell(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.big = torch.nn.Parameter(torch.empty((4096, 9216), device="meta", dtype=torch.bfloat16))
                self.experts = torch.nn.Parameter(torch.empty((8, 64, 128), device="meta", dtype=torch.bfloat16))
                self.router = torch.nn.Parameter(torch.empty((8, 128), device="meta", dtype=torch.float32))
                for k, t in smalls.items():
                    setattr(self, k, torch.nn.Parameter(torch.empty(t.shape, device="meta", dtype=torch.bfloat16)))

        shell = _Shell()
        weight_map = {
            "big": "shard_a.safetensors",
            "router": "shard_a.safetensors",
            "experts": "shard_b.safetensors",
            **{k: "shard_a.safetensors" for k in smalls},
        }
        plans = [
            WeightPlan(WeightAction.REPLICATE, "shard_a.safetensors", "big", "big"),
            WeightPlan(WeightAction.REPLICATE, "shard_a.safetensors", "router", "router"),
            *[WeightPlan(WeightAction.REPLICATE, "shard_a.safetensors", k, k) for k in smalls],
            WeightPlan(
                WeightAction.EXPERT_SHARD,
                "shard_b.safetensors",
                "experts",
                "experts",
                shard_dim=0,
                shard_start=2,
                shard_end=6,
                shard_total=8,
            ),
        ]
        loader = SafetensorsWeightLoader(tmpdir, weight_map, device="cuda:0")
        opened_mmap: list[str] = []
        orig_handle = loader._handle

        def _spy_handle(shard_file: str):
            opened_mmap.append(shard_file)
            return orig_handle(shard_file)

        loader._handle = _spy_handle
        loader.load_into_model(shell, plans, dtype=torch.bfloat16, keep_fp32=frozenset({"router"}))

        assert not opened_mmap, f"direct pread path unexpectedly fell back to mmap safe_open: {opened_mmap}"
        assert shell.big.is_cuda and shell.experts.is_cuda and shell.router.is_cuda
        assert shell.router.dtype == torch.float32 and shell.big.dtype == torch.bfloat16
        assert torch.equal(shell.big.cpu(), big_bf16)
        assert torch.equal(shell.router.cpu(), router_fp32)
        assert torch.equal(shell.experts.cpu(), experts_bf16[2:6])
        for k, ref in smalls.items():
            got = getattr(shell, k)
            assert got.is_cuda and torch.equal(got.cpu(), ref), k

        # Also verify dim-1 EXPERT_SHARD falls back cleanly to safe_open + pinned H2D.
        class _Dim1Shell(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.experts = torch.nn.Parameter(torch.empty((8, 64, 128), device="meta", dtype=torch.bfloat16))

        dim1_shell = _Dim1Shell()
        dim1_plans = [
            WeightPlan(
                WeightAction.EXPERT_SHARD,
                "shard_b.safetensors",
                "experts",
                "experts",
                shard_dim=1,
                shard_start=16,
                shard_end=48,
                shard_total=64,
            )
        ]
        SafetensorsWeightLoader(tmpdir, {"experts": "shard_b.safetensors"}, device="cuda:0").load_into_model(
            dim1_shell, dim1_plans, dtype=torch.bfloat16
        )
        assert dim1_shell.experts.is_cuda and torch.equal(dim1_shell.experts.cpu(), experts_bf16[:, 16:48, :])


def _check_flce_ignored_row_compaction():
    """Sync-free F.grouped_mm(G=1) ignored-row compaction in ``_SyncFreeFusedLinearCrossEntropy`` matches eager
    softcapped+scaled and plain CE across multi-chunk boundaries (0, 1, 13, 1023, 1024, 1025, 1300, 1536 valid rows)."""
    torch.manual_seed(71)
    n_rows, hidden, vocab = 1536, 256, 65536
    scale = 0.17677669529663687
    softcap = 20.0
    w = (torch.randn(vocab, hidden, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(False)
    h0 = torch.randn(n_rows, hidden, device="cuda", dtype=torch.bfloat16)
    all_targets = torch.randint(0, vocab, (n_rows,), device="cuda", dtype=torch.long)

    cases = [
        (0, softcap, scale, "mean"),
        (1, softcap, scale, "mean"),
        (13, softcap, scale, "mean"),
        (1023, softcap, scale, "mean"),
        (1024, softcap, scale, "mean"),
        (1025, softcap, scale, "mean"),
        (1300, softcap, scale, "mean"),
        (1536, softcap, scale, "mean"),
        (777, None, 1.0, "sum"),
    ]
    for n_valid, sc, ls, reduction in cases:
        targets = torch.full((n_rows,), -100, device="cuda", dtype=torch.long)
        if n_valid > 0:
            perm = torch.randperm(n_rows, device="cuda")[:n_valid]
            targets[perm] = all_targets[perm]

        h_ref = h0.clone().requires_grad_(True)
        logits_ref = F.linear(h_ref, w).float() * ls
        if sc is not None:
            logits_ref = torch.tanh(logits_ref / sc) * sc
        if n_valid > 0:
            loss_ref = F.cross_entropy(logits_ref, targets, ignore_index=-100, reduction=reduction)
            valid_mask = targets != -100
            acc_ref = ((logits_ref.detach().argmax(dim=-1) == targets) & valid_mask).sum().float() / valid_mask.sum()
            loss_ref.backward()
            grad_ref = h_ref.grad.detach()
        else:
            loss_ref = torch.zeros((), device="cuda", dtype=torch.float32)
            acc_ref = torch.zeros((), device="cuda", dtype=torch.float32)
            grad_ref = torch.zeros_like(h0)

        h_fus = h0.clone().requires_grad_(True)
        loss_fus, acc_fus, _ = _SyncFreeFusedLinearCrossEntropy.apply(
            h_fus, w, targets, None, -100, reduction, sc, torch.float32, True, False, ls
        )
        loss_fus.backward()

        torch.testing.assert_close(loss_fus.detach(), loss_ref.detach(), rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(acc_fus.detach(), acc_ref.detach(), rtol=1e-4, atol=1e-4)
        if n_valid == 0:
            assert torch.equal(h_fus.grad, grad_ref), "all-ignored batch must yield exact zero grad_input"
        else:
            assert fro_rel_err(h_fus.grad, grad_ref) < 5e-3, f"n_valid={n_valid} ({reduction}) grad mismatch"
            assert torch.equal(h_fus.grad[targets == -100], torch.zeros_like(h_fus.grad[targets == -100]))

    # Trainable lm_head with non-16-aligned compacted rows (1025 -> padded to 1040, crosses chunk boundary):
    # proves HAS_PAD_ROWS + reuse_work_hidden preserve both grad_input and grad_weight.
    targets_odd = torch.full((n_rows,), -100, device="cuda", dtype=torch.long)
    perm_odd = torch.randperm(n_rows, device="cuda")[:1025]
    targets_odd[perm_odd] = all_targets[perm_odd]
    h_ref_t = h0.clone().requires_grad_(True)
    w_ref_t = w.detach().clone().requires_grad_(True)
    logits_ref_t = torch.tanh((F.linear(h_ref_t, w_ref_t).float() * scale) / softcap) * softcap
    loss_ref_t = F.cross_entropy(logits_ref_t, targets_odd, ignore_index=-100, reduction="mean")
    loss_ref_t.backward()

    h_fus_t = h0.clone().requires_grad_(True)
    w_fus_t = w.detach().clone().requires_grad_(True)
    loss_fus_t, _, _ = _SyncFreeFusedLinearCrossEntropy.apply(
        h_fus_t, w_fus_t, targets_odd, None, -100, "mean", softcap, torch.float32, False, False, scale
    )
    loss_fus_t.backward()
    torch.testing.assert_close(loss_fus_t.detach(), loss_ref_t.detach(), rtol=2e-3, atol=2e-3)
    assert fro_rel_err(h_fus_t.grad, h_ref_t.grad) < 5e-3, "trainable head padded-compaction grad_input mismatch"
    assert fro_rel_err(w_fus_t.grad, w_ref_t.grad) < 5e-3, "trainable head padded-compaction grad_weight mismatch"

    # SINGLE_PASS_UNNORM with padded vocab tail (valid_vocab < vocab_size) + non-unit grad_output (compacted + uncompacted).
    valid_vocab = 65000
    for n_valid_v in (777, n_rows):
        targets_v = torch.full((n_rows,), -100, device="cuda", dtype=torch.long)
        perm_v = torch.randperm(n_rows, device="cuda")[:n_valid_v]
        targets_v[perm_v] = torch.randint(0, valid_vocab, (n_valid_v,), device="cuda", dtype=torch.long)
        h_ref_v = h0.clone().requires_grad_(True)
        logits_ref_v = torch.tanh((F.linear(h_ref_v, w[:valid_vocab]).float() * scale) / softcap) * softcap
        loss_ref_v = F.cross_entropy(logits_ref_v, targets_v, ignore_index=-100, reduction="mean")
        loss_ref_v.backward(torch.tensor(2.5, device="cuda", dtype=torch.float32))

        h_fus_v = h0.clone().requires_grad_(True)
        loss_fus_v, acc_fus_v, _ = _SyncFreeFusedLinearCrossEntropy.apply(
            h_fus_v, w, targets_v, None, -100, "mean", softcap, torch.float32, True, False, scale, valid_vocab
        )
        loss_fus_v.backward(torch.tensor(2.5, device="cuda", dtype=torch.float32))
        acc_ref_v = ((logits_ref_v.detach().argmax(dim=-1) == targets_v) & (targets_v != -100)).sum().float() / (
            targets_v != -100
        ).sum()
        torch.testing.assert_close(loss_fus_v.detach(), loss_ref_v.detach(), rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(acc_fus_v.detach(), acc_ref_v.detach(), rtol=1e-4, atol=1e-4)
        assert fro_rel_err(h_fus_v.grad, h_ref_v.grad) < 5e-3, (
            f"SINGLE_PASS_UNNORM padded-vocab (n_valid={n_valid_v}) grad_input mismatch"
        )

    # Non-finite grad_output must propagate NaN to ignored rows in _scatter_or_zero_rows.
    h_nan = h0.clone().requires_grad_(True)
    loss_nan, _, _ = _SyncFreeFusedLinearCrossEntropy.apply(
        h_nan, w, targets_odd, None, -100, "mean", softcap, torch.float32, False, False, scale
    )
    loss_nan.backward(torch.tensor(float("nan"), device="cuda", dtype=torch.float32))
    assert torch.isnan(h_nan.grad).all(), "NaN grad_output must yield all-NaN grad_input including ignored rows"


def _check_pass1_and_replay_ffn_residual():
    """Pass-1 ``no_grad`` fast paths match grad-enabled outputs bit-exactly (and skip autograd/rstd work), while
    Pass-2 ``replay_input_scaled_rms_norm_residual_gate`` returns a 2-byte expanded view with exact backward parity."""
    torch.manual_seed(97)
    rows, hidden = 128, 8192
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(hidden, device="cuda", dtype=torch.bfloat16) * 0.1
    pw = torch.randn(hidden, device="cuda", dtype=torch.bfloat16) * 0.1
    gate = torch.randn(hidden, device="cuda", dtype=torch.bfloat16) * 0.2

    # 1. Pass-1 no_grad exact parity on all hot Muse Spark ops.
    y_grad = centered_rms_norm(x.clone().requires_grad_(True), w, 1e-5).detach()
    with torch.no_grad():
        y_ng = centered_rms_norm(x, w, 1e-5)
    assert torch.equal(y_ng, y_grad), "centered_rms_norm no_grad mismatch"

    r_g, n_g = rms_norm_residual_gate_centered_norm(
        res.clone().requires_grad_(True), x.clone().requires_grad_(True), gate, pw, 0.3, 1e-3, 1e-5, 1e-5
    )
    with torch.no_grad():
        r_ng, n_ng = rms_norm_residual_gate_centered_norm(res, x, gate, pw, 0.3, 1e-3, 1e-5, 1e-5)
    assert torch.equal(r_ng, r_g.detach()) and torch.equal(n_ng, n_g.detach()), "3-op fused no_grad mismatch"

    q = torch.randn(1, 32, 128, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 32, 16, 64, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(1, 32, 64, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(1, 32, 64, device="cuda", dtype=torch.bfloat16)
    qo_g, ko_g = qk_rms_norm_rope_bthd(
        q.clone().requires_grad_(True), k.clone().requires_grad_(True), cos, sin, 1e-5, 1.0, orthogonal_rope=True
    )
    with torch.no_grad():
        qo_ng, ko_ng = qk_rms_norm_rope_bthd(q, k, cos, sin, 1e-5, 1.0, orthogonal_rope=True)
    assert torch.equal(qo_ng, qo_g.detach()) and torch.equal(ko_ng, ko_g.detach()), "qk_rope no_grad mismatch"
    qno_g, kno_g = qk_rms_norm_rope_bthd(
        q.clone().requires_grad_(True), k.clone().requires_grad_(True), None, None, 1e-5, 1.0
    )
    with torch.no_grad():
        qno_ng, kno_ng = qk_rms_norm_rope_bthd(q, k, None, None, 1e-5, 1.0)
    assert torch.equal(qno_ng, qno_g.detach()) and torch.equal(kno_ng, kno_g.detach()), "qk_nope no_grad mismatch"

    g_attn = torch.randn(1, 37, 128, 64, device="cuda", dtype=torch.bfloat16)
    q_odd = torch.randn(1, 37, 128, 64, device="cuda", dtype=torch.bfloat16)
    a_w = torch.randn(32, 8192, device="cuda", dtype=torch.bfloat16) * 0.02
    og_ref, h_ref = rms_norm_sigmoid_gate_lora_a(
        q_odd.clone().requires_grad_(True), g_attn.clone().requires_grad_(True), a_w, 1e-5, split_h=1
    )
    for split_h in (1, 2, 4, 8):
        q_s = q_odd.clone().requires_grad_(True)
        g_s = g_attn.clone().requires_grad_(True)
        og_g, h_g = rms_norm_sigmoid_gate_lora_a(q_s, g_s, a_w, 1e-5, split_h=split_h)
        with torch.no_grad():
            og_ng, h_ng = rms_norm_sigmoid_gate_lora_a(q_odd, g_attn, a_w, 1e-5, split_h=split_h)
        assert torch.equal(og_ng, og_g.detach()), f"o_norm_lora_a split_h={split_h} no_grad out mismatch"
        assert torch.equal(h_ng, h_g.detach()), f"o_norm_lora_a split_h={split_h} no_grad h mismatch"
        assert torch.equal(og_g.detach(), og_ref.detach()), (
            f"o_norm_lora_a split_h={split_h} out diverged from split_h=1"
        )
        assert fro_rel_err(h_g.detach(), h_ref.detach()) < 5e-3, f"o_norm_lora_a split_h={split_h} h diverged"

    w_cat3 = split3_bf16_weight(torch.randn(256, 8192, device="cuda", dtype=torch.float32) * 0.02)
    s3_g = split3_fp32_linear(x.clone().requires_grad_(True), w_cat3, 0.1767767).detach()
    with torch.no_grad():
        s3_ng = split3_fp32_linear(x, w_cat3, 0.1767767)
    assert torch.equal(s3_ng, s3_g), "split3_fp32_linear no_grad mismatch"

    # 2. Pass-1 rstd_slot + Pass-2 zero-launch replay_input_scaled_rms_norm_residual_gate exact backward parity.
    dy = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    r_ref = res.clone().requires_grad_(True)
    x_ref = x.clone().requires_grad_(True)
    y_ref = input_scaled_rms_norm_residual_gate(r_ref, x_ref, w, gate, 0.3, 1e-3, 1e-8)
    y_ref.backward(dy)

    slot: dict = {}
    with torch.no_grad():
        y_p1 = input_scaled_rms_norm_residual_gate(res, x, w, gate, 0.3, 1e-3, 1e-8, rstd_slot=slot)
    assert torch.equal(y_p1, y_ref.detach()), "post_ffn_res Pass-1 no_grad mismatch"
    assert "rstd" in slot and slot["rstd"].shape == (rows,)

    r_rep = res.clone().requires_grad_(True)
    x_rep = x.clone().requires_grad_(True)
    y_rep = replay_input_scaled_rms_norm_residual_gate(r_rep, x_rep, w, gate, slot["rstd"], 0.3, 1e-3)
    assert y_rep.shape == (rows, hidden) and y_rep.untyped_storage().nbytes() == y_rep.element_size()
    y_rep.backward(dy)
    assert torch.equal(r_rep.grad, r_ref.grad), "post_ffn_res replay d_res mismatch"
    assert torch.equal(x_rep.grad, x_ref.grad), "post_ffn_res replay d_x mismatch"


def _check_wave13a_rms_norm_cuda_head_and_direct_cuda_load():
    """Verify Wave 13A: native ``F.rms_norm`` on ``MuseSparkRMSNorm`` (weighted & weightless), CUDA-only
    ``apply_muse_spark_cuda_head_patch()`` (SFT labels + GRPO labels=None), and direct-to-CUDA
    ``from_pretrained_verified(..., device_map={"": 0})`` bit-exact parity vs stock HF."""
    # 1. MuseSparkRMSNorm (with_scale=False and with_scale=True) fwd & bwd parity on CUDA.
    torch.manual_seed(91)
    for with_scale in (False, True):
        for dtype in (torch.bfloat16, torch.float32):
            norm = MuseSparkRMSNorm(8192 if with_scale else None, eps=1e-6, with_scale=with_scale).cuda().to(dtype)
            if with_scale:
                with torch.no_grad():
                    norm.weight.normal_(std=0.2)
            x0 = torch.randn(4, 16, 8192, device="cuda", dtype=dtype)
            dy = torch.randn_like(x0)

            x_r = x0.clone().requires_grad_(True)
            with _knob("0"):
                y_r = norm(x_r)
                y_r.backward(dy)
            dw_r = norm.weight.grad.clone() if with_scale else None
            norm.zero_grad(set_to_none=True)

            x_f = x0.clone().requires_grad_(True)
            with _knob("1"):
                y_f = norm(x_f)
                y_f.backward(dy)
            dw_f = norm.weight.grad.clone() if with_scale else None

            tol = 2e-3 if dtype == torch.bfloat16 else 1e-5
            assert fro_rel_err(y_f.detach(), y_r.detach()) < tol, (
                f"MuseSparkRMSNorm fwd mismatch ({with_scale}, {dtype})"
            )
            assert fro_rel_err(x_f.grad, x_r.grad) < tol, f"MuseSparkRMSNorm dx mismatch ({with_scale}, {dtype})"
            if with_scale:
                assert fro_rel_err(dw_f, dw_r) < tol, f"MuseSparkRMSNorm dw mismatch ({dtype})"

    # 2. apply_muse_spark_cuda_head_patch(): SFT (labels) + GRPO (labels=None) parity on CUDA.
    # Run in FP32 so random-init MoE routing cannot flip between eager/fused backbones, plus verify BF16 SFT skips logits.
    apply_muse_spark_cuda_head_patch()
    torch.manual_seed(92)
    m_base = tiny_family_model(TINY_MOE_FAMILIES["muse_spark"]).cuda().float().train()
    m_ref = copy.deepcopy(m_base)
    vocab = m_base.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (2, 16), device="cuda")
    labels = ids.clone()
    labels[:, :4] = -100

    with _knob("0"):
        out_r = m_ref(input_ids=ids, labels=labels, use_cache=False)
        out_r.loss.backward()
    with _knob("1"):
        out_f = m_base(input_ids=ids, labels=labels, use_cache=False)
        out_f.loss.backward()
    assert out_f.logits is None, "apply_muse_spark_cuda_head_patch should skip full logits on CUDA SFT"
    rel_loss = abs(out_f.loss.item() - out_r.loss.item()) / max(abs(out_r.loss.item()), 1e-6)
    assert rel_loss < 1e-4, f"MuseSpark CUDA head patch fp32 loss drift: {rel_loss:.4e}"
    with torch.no_grad():
        with _knob("0"):
            lg_r = m_ref(input_ids=ids, use_cache=False).logits
        with _knob("1"):
            lg_f = m_base(input_ids=ids, use_cache=False).logits
    assert lg_f is not None and fro_rel_err(lg_f, lg_r) < 1e-4, "MuseSpark CUDA head fp32 logits drift"

    m_bf16 = tiny_family_model(TINY_MOE_FAMILIES["muse_spark"]).cuda().to(torch.bfloat16).train()
    with _knob("1"):
        out_bf16 = m_bf16(input_ids=ids, labels=labels, use_cache=False)
        out_bf16.loss.backward()
    assert out_bf16.logits is None and torch.isfinite(out_bf16.loss)

    # 3. Direct-to-CUDA fast sharded loader matches stock HF from_pretrained bit-for-bit on device_map={"": 0}.
    torch.manual_seed(93)
    qcfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    src = Qwen3ForCausalLM(qcfg).to(torch.bfloat16)
    with tempfile.TemporaryDirectory() as tmpdir:
        src.save_pretrained(tmpdir, max_shard_size="16KB")
        for load_dt in (torch.bfloat16, torch.float32):
            m_stock = AutoModelForCausalLM.from_pretrained(
                tmpdir, dtype=load_dt, device_map={"": 0}, local_files_only=True
            )
            fast_hits = 0
            orig_fast = checkpoint_coverage._try_fast_sharded_cpu_load

            def _spy_fast(*a, _orig=orig_fast, **kw):
                nonlocal fast_hits
                out = _orig(*a, **kw)
                if out is not None:
                    fast_hits += 1
                return out

            pread_calls = 0
            orig_pread = checkpoint_reading._submit_pread_into_buffer

            def _counting_pread(*a, _orig=orig_pread, **kw):
                nonlocal pread_calls
                pread_calls += 1
                return _orig(*a, **kw)

            checkpoint_coverage._try_fast_sharded_cpu_load = _spy_fast
            checkpoint_reading._submit_pread_into_buffer = _counting_pread
            try:
                m_fast = from_pretrained_verified(
                    AutoModelForCausalLM, tmpdir, dtype=load_dt, device_map={"": 0}, local_files_only=True
                )
            finally:
                checkpoint_reading._submit_pread_into_buffer = orig_pread
                checkpoint_coverage._try_fast_sharded_cpu_load = orig_fast
            assert fast_hits == 1, "from_pretrained_verified fell back to stock from_pretrained on tied-weight shards"
            assert getattr(m_fast, "hf_device_map", None) == {"": 0}
            assert 0 < pread_calls < len(m_fast.state_dict()), (
                f"expected span coalescing to cut pread calls ({pread_calls}) below tensor count "
                f"({len(m_fast.state_dict())})"
            )
            assert m_fast.lm_head.weight.data_ptr() == m_fast.model.embed_tokens.weight.data_ptr()
            stock_sd = m_stock.state_dict()
            for k, v in m_fast.state_dict().items():
                assert v.device.type == "cuda" and v.device.index == 0, f"{k} stranded on {v.device}"
                assert torch.equal(v, stock_sd[k]), f"direct CUDA load mismatch ({load_dt}) on {k}"
            for name, buf in m_fast.named_buffers():
                assert buf.device.type == "cuda" and buf.device.index == 0, f"buffer {name} on {buf.device}"
    assert ms_family.UPSTREAM_RMS_NORM_FORWARD is not None


def _check_whole_backbone_unpad():
    """Verify Wave 13B whole-backbone Flash unpadding on ``MuseSparkTextModel`` matches unpadded forward + backward
    bit-for-bit on right-padded SFT batches and left-padded Offline GRPO ``logits_to_keep`` batches."""
    apply_muse_spark_patches()
    apply_muse_spark_cuda_head_patch()
    torch.manual_seed(97)
    m_ref = tiny_family_model(TINY_MOE_FAMILIES["muse_spark"]).cuda().to(torch.bfloat16).train()
    m_ref.config._attn_implementation = "flash_attention_2"
    m_ref.model.language_model.config._attn_implementation = "flash_attention_2"
    m_fus = copy.deepcopy(m_ref)
    vocab = m_ref.config.text_config.vocab_size
    bsz, seq = 4, 96  # 384 >= WHOLE_BACKBONE_UNPAD_MIN_TOKENS (256)
    ids = torch.randint(0, vocab, (bsz, seq), device="cuda")
    # Right-padded SFT batch (~50% padding).
    mask = torch.zeros(bsz, seq, device="cuda", dtype=torch.long)
    for row_i, length in enumerate((40, 56, 32, 64)):
        mask[row_i, :length] = 1
    labels = ids.masked_fill(mask == 0, -100)

    unpad_hits = 0
    orig_scatter = backend_setup._UnpadScatter.apply

    def _counting_scatter(*args, **kwargs):
        nonlocal unpad_hits
        unpad_hits += 1
        return orig_scatter(*args, **kwargs)

    prev_min = ms_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS
    backend_setup._UnpadScatter.apply = staticmethod(_counting_scatter)
    try:
        with _knob("1"):
            ms_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS = 10**9
            out_no = m_ref(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
            out_no.loss.backward()

            ms_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS = prev_min
            out_up = m_fus(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
            out_up.loss.backward()
        assert unpad_hits == 1, f"expected MuseSpark whole-backbone unpad to fire once, got {unpad_hits}"
    finally:
        ms_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS = prev_min
        delattr(backend_setup._UnpadScatter, "apply")

    rel_loss = abs(out_up.loss.item() - out_no.loss.item()) / max(abs(out_no.loss.item()), 1e-6)
    assert rel_loss < 1e-3, f"MuseSpark unpad SFT loss mismatch: {rel_loss:.4e}"
    ref_params = dict(m_ref.named_parameters())
    checked = 0
    for name, p_f in m_fus.named_parameters():
        p_r = ref_params[name]
        if p_r.grad is not None and p_r.grad.float().norm() > 1e-4:
            err = fro_rel_err(p_f.grad, p_r.grad)
            assert err < 5e-3, f"MuseSpark unpad grad mismatch on {name}: {err:.4e}"
            checked += 1
    assert checked > 0

    # Left-padded Offline GRPO (logits_to_keep=49) must unpad via direct packed-tail selection (skipping
    # _UnpadScatter), while unsafe left-padded SFT and routing-replay armed layers must decline unpadding cleanly.
    lp_mask = torch.zeros(bsz, seq, device="cuda", dtype=torch.long)
    for row_i, (lo, hi) in enumerate(((16, 72), (8, 84), (24, 68), (12, 92))):
        lp_mask[row_i, lo:hi] = 1
    unpad_hits = 0
    packed_tail_hits = 0
    orig_packed_select = liger_ce._PackedKeptSelect.apply

    def _counting_packed_select(*args, **kwargs):
        nonlocal packed_tail_hits
        packed_tail_hits += 1
        return orig_packed_select(*args, **kwargs)

    assert liger_ce._uses_unpad_stats(m_fus.model), "VLM wrapper model must report USES_UNPAD_STATS_ATTR"
    backend_setup._UnpadScatter.apply = staticmethod(_counting_scatter)
    liger_ce._PackedKeptSelect.apply = staticmethod(_counting_packed_select)
    try:
        with _knob("1"):
            m_fus.zero_grad(set_to_none=True)
            lg_lp = m_fus(input_ids=ids, attention_mask=lp_mask, logits_to_keep=49, use_cache=False).logits
            lg_lp[:, :-1, :].float().sum().backward()
            assert unpad_hits == 0, f"packed tail path should skip _UnpadScatter, got {unpad_hits}"
            assert packed_tail_hits == 1, f"expected left-padded GRPO packed-tail select once, got {packed_tail_hits}"

            # Unsafe left-padded SFT (logits_to_keep=0) must decline unpadding.
            m_fus.zero_grad(set_to_none=True)
            m_fus(
                input_ids=ids,
                attention_mask=lp_mask,
                labels=ids.masked_fill(lp_mask == 0, -100),
                use_cache=False,
            ).loss.backward()
            assert unpad_hits == 0 and packed_tail_hits == 1, (
                f"unsafe left-padded SFT must not unpad, got scatter={unpad_hits}, packed={packed_tail_hits}"
            )

            # Routing-replay armed layer must decline unpadding.
            l0_mlp = m_fus.model.language_model.layers[0].mlp
            l0_mlp._capture_routing = True
            try:
                m_fus.zero_grad(set_to_none=True)
                m_fus(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss.backward()
                assert unpad_hits == 0 and packed_tail_hits == 1, (
                    f"routing-replay capture must decline unpad, got scatter={unpad_hits}, packed={packed_tail_hits}"
                )
            finally:
                delattr(l0_mlp, "_capture_routing")
    finally:
        delattr(backend_setup._UnpadScatter, "apply")
        delattr(liger_ce._PackedKeptSelect, "apply")


@gpu_test_main(exact_world_size=1, prefix="muse_spark_kernels", partial_state=False)
def run(ctx) -> dict:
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
    record_check(checks, "fused_decoder_and_attention_kernels", _check_fused_decoder_and_attention_kernels)
    record_check(checks, "fused_attention_lora_and_bthd_flash", _check_fused_attention_lora_and_bthd_flash)
    record_check(checks, "fused_post_expert_unpermute", _check_fused_post_expert_unpermute)
    record_check(
        checks, "fused_attn_res_pre_ffn_and_replay_router_bwd", _check_fused_attn_res_pre_ffn_and_replay_router_bwd
    )
    record_check(checks, "split3_router_and_replay", _check_split3_router_and_replay)
    record_check(checks, "route_sort_replay_and_chunked_moe", _check_route_sort_replay_and_chunked_moe)
    record_check(checks, "pinned_lazy_safetensors_loader", _check_pinned_lazy_safetensors_loader)
    record_check(checks, "determinism", _check_determinism)
    record_check(checks, "input_scaled_memory_savings", _check_input_scaled_memory_savings)
    record_check(checks, "muse_spark_flce_cuda", _check_muse_spark_flce_cuda)
    record_check(checks, "flce_ignored_row_compaction", _check_flce_ignored_row_compaction)
    record_check(checks, "pass1_and_replay_ffn_residual", _check_pass1_and_replay_ffn_residual)
    record_check(
        checks,
        "wave13a_rms_norm_cuda_head_and_direct_cuda_load",
        _check_wave13a_rms_norm_cuda_head_and_direct_cuda_load,
    )
    record_check(checks, "whole_backbone_unpad", _check_whole_backbone_unpad)
    return {"checks": checks}


if __name__ == "__main__":
    run()
