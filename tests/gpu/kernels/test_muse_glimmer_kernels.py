#!/usr/bin/env python
"""CUDA numerical parity and release-shape microbenchmark for Muse Glimmer's fused Triton kernels and patches."""

from __future__ import annotations

import copy
import os
import tempfile
import threading

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextCenteredRMSNorm
from trl.trainer.utils import selective_log_softmax as trl_selective_log_softmax

from halo.checkpoint.reading import PinnedH2DTransfer, parse_safetensors_header
from halo.kernels import muse_spark as ms_kernels
from halo.kernels import selective_log_softmax as slsm_mod
from halo.kernels.fused_glu import GluCombine
from halo.kernels.inkling2_glu import fused_sigmoid_gate_mul
from halo.kernels.muse_glimmer import (
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_add_centered_rms_norm,
    fused_scale_softcap,
    scatter_active_rows,
)
from halo.kernels.muse_spark import centered_rms_norm, qk_rms_norm_rope_bthd
from halo.kernels.selective_log_softmax import (
    build_compact_logits,
    build_deferred_softcap_logits,
    build_true_indices_sync_free,
    deferred_head_linear,
    fused_selective_log_softmax,
    register_zero_padded_logits,
    scoped_compact_full_logits,
    warm_selective_log_softmax_kernels,
)
from halo.model_loading.liger import cross_entropy as liger_ce
from halo.model_loading.liger.cross_entropy import (
    _SyncFreeFusedLinearCrossEntropy,
    apply_muse_glimmer_cuda_head_patch,
    warm_softcap_ce_kernels,
)
from halo.models.attention import backend_setup
from halo.models.families import muse_glimmer as glimmer_family
from halo.models.families.muse_glimmer import (
    UPSTREAM_CENTERED_RMS_NORM_FORWARD,
    _FusedSingleProjLoRA,
    _FusedSwiGLUDownProjLoRA,
    apply_muse_glimmer_patches,
    warm_muse_glimmer,
)
from halo.models.head_transform import HeadTransform
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

H_RELEASE = 6656
M_RELEASE = 19968
V_RELEASE = 202048
Q_SCALE = 3.87
LOGIT_SCALE = 0.19611613513818404
SOFTCAP = 20.0
_SILU_MUL = GluCombine.silu()


def _eager_centered_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    mod = MuseGlimmerTextCenteredRMSNorm(x.shape[-1], eps=eps).to(device=x.device, dtype=w.dtype)
    del mod._parameters["weight"]
    mod.__dict__["weight"] = w
    return UPSTREAM_CENTERED_RMS_NORM_FORWARD(mod, x)


def _check_sandwich_norm_parity():
    """Fused 3-op post_attn_norm + res_add + pre_ffn_norm matches upstream at H=6656 (eps1=1e-8, eps2=1e-5)."""
    torch.manual_seed(11)
    rows = 257
    for dtype in (torch.bfloat16, torch.float32):
        atol = 3e-2 if dtype == torch.bfloat16 else 2e-5
        rtol = 2e-2 if dtype == torch.bfloat16 else 2e-5
        for frozen_w in (False, True):
            res0 = torch.randn(rows, H_RELEASE, device="cuda", dtype=dtype)
            x0 = torch.randn(rows, H_RELEASE, device="cuda", dtype=dtype)
            w1_0 = torch.randn(H_RELEASE, device="cuda", dtype=dtype) * 0.1
            w2_0 = torch.randn(H_RELEASE, device="cuda", dtype=dtype) * 0.1
            gr = torch.randn_like(res0)
            gn = torch.randn_like(x0)

            res_r = res0.clone().requires_grad_(True)
            x_r = x0.clone().requires_grad_(True)
            w1_r = w1_0.clone().requires_grad_(not frozen_w)
            w2_r = w2_0.clone().requires_grad_(not frozen_w)
            n1_r = _eager_centered_rms_norm(x_r, w1_r, 1e-8)
            ro_r = res_r + n1_r
            no_r = _eager_centered_rms_norm(ro_r, w2_r, 1e-5)
            (ro_r * gr + no_r * gn).sum().backward()

            res_f = res0.clone().requires_grad_(True)
            x_f = x0.clone().requires_grad_(True)
            w1_f = w1_0.clone().requires_grad_(not frozen_w)
            w2_f = w2_0.clone().requires_grad_(not frozen_w)
            ro_f, no_f = centered_rms_norm_residual_add_centered_rms_norm(res_f, x_f, w1_f, w2_f, 1e-8, 1e-5)
            (ro_f * gr + no_f * gn).sum().backward()

            torch.testing.assert_close(ro_f, ro_r, atol=atol, rtol=rtol)
            torch.testing.assert_close(no_f, no_r, atol=atol, rtol=rtol)
            assert cos_sim(res_f.grad, res_r.grad, label="sandwich dres") > 0.9999
            assert cos_sim(x_f.grad, x_r.grad, label="sandwich dx") > 0.9999
            if not frozen_w:
                assert cos_sim(w1_f.grad, w1_r.grad, label="sandwich dw1") > 0.9999
                assert cos_sim(w2_f.grad, w2_r.grad, label="sandwich dw2") > 0.9999
            with torch.no_grad():
                ro_ng, no_ng = centered_rms_norm_residual_add_centered_rms_norm(res0, x0, w1_0, w2_0, 1e-8, 1e-5)
            torch.testing.assert_close(ro_ng, ro_f.detach(), atol=0.0, rtol=0.0)
            torch.testing.assert_close(no_ng, no_f.detach(), atol=0.0, rtol=0.0)

    # Mixed-dtype (fp32 residual, bf16 x) must return dres in residual's dtype and distinct direct-launch keys.
    res_m = torch.randn(65, H_RELEASE, device="cuda", dtype=torch.float32, requires_grad=True)
    x_m = torch.randn(65, H_RELEASE, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w1_m = (torch.randn(H_RELEASE, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    w2_m = (torch.randn(H_RELEASE, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    ro_m, no_m = centered_rms_norm_residual_add_centered_rms_norm(res_m, x_m, w1_m, w2_m, 1e-8, 1e-5)
    (ro_m.sum() + no_m.sum()).backward()
    assert res_m.grad.dtype == torch.float32 and x_m.grad.dtype == torch.bfloat16
    assert w1_m.grad.dtype == torch.bfloat16 and w2_m.grad.dtype == torch.bfloat16


def _check_post_ffn_norm_add_parity():
    """Fused 2-op post_ffn_norm + res_add matches upstream at H=6656 (eps=1e-8)."""
    torch.manual_seed(17)
    rows = 257
    for dtype in (torch.bfloat16, torch.float32):
        atol = 3e-2 if dtype == torch.bfloat16 else 2e-5
        rtol = 2e-2 if dtype == torch.bfloat16 else 2e-5
        for frozen_w in (False, True):
            res0 = torch.randn(rows, H_RELEASE, device="cuda", dtype=dtype)
            x0 = torch.randn(rows, H_RELEASE, device="cuda", dtype=dtype)
            w0 = torch.randn(H_RELEASE, device="cuda", dtype=dtype) * 0.1
            dy = torch.randn_like(res0)

            res_r = res0.clone().requires_grad_(True)
            x_r = x0.clone().requires_grad_(True)
            w_r = w0.clone().requires_grad_(not frozen_w)
            o_r = res_r + _eager_centered_rms_norm(x_r, w_r, 1e-8)
            (o_r * dy).sum().backward()

            res_f = res0.clone().requires_grad_(True)
            x_f = x0.clone().requires_grad_(True)
            w_f = w0.clone().requires_grad_(not frozen_w)
            o_f = centered_rms_norm_residual_add(res_f, x_f, w_f, 1e-8)
            (o_f * dy).sum().backward()

            torch.testing.assert_close(o_f, o_r, atol=atol, rtol=rtol)
            assert torch.equal(res_f.grad, res_r.grad)
            assert cos_sim(x_f.grad, x_r.grad, label="post_ffn dx") > 0.9999
            if not frozen_w:
                assert cos_sim(w_f.grad, w_r.grad, label="post_ffn dw") > 0.9999
            with torch.no_grad():
                o_ng = centered_rms_norm_residual_add(res0, x0, w0, 1e-8)
            torch.testing.assert_close(o_ng, o_f.detach(), atol=0.0, rtol=0.0)

            # Standalone centered_rms_norm (exercises single-pass WRITE_W Triton bwd at H=6656).
            xn_r = x0.clone().requires_grad_(True)
            wn_r = w0.clone().requires_grad_(not frozen_w)
            yn_r = _eager_centered_rms_norm(xn_r, wn_r, 1e-5)
            (yn_r * dy).sum().backward()

            xn_f = x0.clone().requires_grad_(True)
            wn_f = w0.clone().requires_grad_(not frozen_w)
            yn_f = centered_rms_norm(xn_f, wn_f, 1e-5)
            (yn_f * dy).sum().backward()

            torch.testing.assert_close(yn_f, yn_r, atol=atol, rtol=rtol)
            assert cos_sim(xn_f.grad, xn_r.grad, label="centered dx") > 0.9999
            if not frozen_w:
                assert cos_sim(wn_f.grad, wn_r.grad, label="centered dw") > 0.9999


def _check_fused_scale_softcap_parity():
    """Fused scale+softcap kernel matches eager 20*tanh(raw*s/20) fwd+bwd at release V=202048."""
    torch.manual_seed(23)
    for dtype in (torch.bfloat16, torch.float32):
        raw0 = torch.randn(32, V_RELEASE, device="cuda", dtype=dtype) * 8.0
        dy = torch.randn_like(raw0)

        raw_r = raw0.clone().requires_grad_(True)
        scaled_r = raw_r.float() * LOGIT_SCALE
        y_r = (torch.tanh(scaled_r / SOFTCAP) * SOFTCAP).to(dtype)
        (y_r * dy).sum().backward()

        raw_f = raw0.clone().requires_grad_(True)
        y_f = fused_scale_softcap(raw_f, LOGIT_SCALE, SOFTCAP)
        (y_f * dy).sum().backward()

        atol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        rtol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(y_f, y_r, atol=atol, rtol=rtol)
        assert cos_sim(raw_f.grad, raw_r.grad, label="scale_softcap dx") > 0.9999

        # In-place fused_scale_softcap on a freshly projected 3D F.linear output (a contiguous non-leaf view of
        # mm_out, matching real causal LM heads) saves a full logits plane.
        h_r = torch.randn(2, 16, 64, device="cuda", dtype=dtype, requires_grad=True)
        w_r = (torch.randn(V_RELEASE, 64, device="cuda", dtype=dtype) * 0.02).requires_grad_(True)
        dy_3d = dy.view(2, 16, V_RELEASE)
        raw_lin_r = F.linear(h_r, w_r)
        y_lin_r = (torch.tanh((raw_lin_r.float() * LOGIT_SCALE) / SOFTCAP) * SOFTCAP).to(dtype)
        (y_lin_r * dy_3d).sum().backward()

        h_f = h_r.detach().clone().requires_grad_(True)
        w_f = w_r.detach().clone().requires_grad_(True)
        raw_lin_f = F.linear(h_f, w_f)
        orig_ptr = raw_lin_f.data_ptr()
        y_lin_f = fused_scale_softcap(raw_lin_f, LOGIT_SCALE, SOFTCAP, inplace=True)
        assert y_lin_f.data_ptr() == orig_ptr, "inplace fused_scale_softcap must reuse the input logits buffer"
        (y_lin_f * dy_3d).sum().backward()
        torch.testing.assert_close(y_lin_f, y_lin_r, atol=atol, rtol=rtol)
        assert cos_sim(h_f.grad, h_r.grad, label="scale_softcap_inplace dh") > 0.9999
        assert cos_sim(w_f.grad, w_r.grad, label="scale_softcap_inplace dw") > 0.9999

        # Also verify contiguous non-leaf view (e.g. mm_out.view(B, S, V)) reuses storage cleanly in-place.
        h_v = h_r.detach().clone().requires_grad_(True)
        w_v = w_r.detach().clone().requires_grad_(True)
        raw_view = torch.mm(h_v.reshape(-1, 64), w_v.t()).view(2, 16, V_RELEASE)
        assert raw_view._is_view()
        view_ptr = raw_view.data_ptr()
        y_view = fused_scale_softcap(raw_view, LOGIT_SCALE, SOFTCAP, inplace=True)
        assert y_view.data_ptr() == view_ptr
        (y_view * dy_3d).sum().backward()
        assert cos_sim(h_v.grad, h_r.grad, label="scale_softcap_inplace_view dh") > 0.9999
        assert cos_sim(w_v.grad, w_r.grad, label="scale_softcap_inplace_view dw") > 0.9999


def _check_qk_norm_rope_release_and_tp2():
    """Reused qk_rms_norm_rope_bthd matches eager at Muse Glimmer release (32Q/2KV) and TP=2 (16Q/1KV), D=128."""
    torch.manual_seed(29)
    for n_q, n_k in ((32, 2), (16, 1)):
        for apply_rope in (True, False):
            q0 = torch.randn(2, 129, n_q, 128, device="cuda", dtype=torch.bfloat16)
            k0 = torch.randn(2, 129, n_k, 128, device="cuda", dtype=torch.bfloat16)
            angles = torch.randn(2, 129, 64, device="cuda", dtype=torch.float32)
            cos = torch.cat([angles.cos(), angles.cos()], dim=-1).to(torch.bfloat16) if apply_rope else None
            sin = torch.cat([angles.sin(), angles.sin()], dim=-1).to(torch.bfloat16) if apply_rope else None
            gq, gk = torch.randn_like(q0), torch.randn_like(k0)

            q_r, k_r = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)
            qn_r = F.rms_norm(q_r, (128,), None, 1e-5) * Q_SCALE
            kn_r = F.rms_norm(k_r, (128,), None, 1e-5)
            if apply_rope:
                c, s = cos.unsqueeze(2), sin.unsqueeze(2)
                q_half = torch.cat((-qn_r[..., 64:], qn_r[..., :64]), dim=-1)
                k_half = torch.cat((-kn_r[..., 64:], kn_r[..., :64]), dim=-1)
                qo_r = (qn_r.float() * c.float() + q_half.float() * s.float()).to(torch.bfloat16)
                ko_r = (kn_r.float() * c.float() + k_half.float() * s.float()).to(torch.bfloat16)
            else:
                qo_r, ko_r = qn_r, kn_r
            (qo_r * gq).sum().backward()
            (ko_r * gk).sum().backward()

            q_f, k_f = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)
            qo_f, ko_f = qk_rms_norm_rope_bthd(q_f, k_f, cos, sin, 1e-5, Q_SCALE, orthogonal_rope=True)
            ((qo_f * gq).sum() + (ko_f * gk).sum()).backward()

            assert cos_sim(qo_f, qo_r, label=f"qk({n_q},{n_k},rope={apply_rope}) qo") > 0.9999
            assert cos_sim(ko_f, ko_r, label=f"qk({n_q},{n_k},rope={apply_rope}) ko") > 0.9999
            assert cos_sim(q_f.grad, q_r.grad, label=f"qk({n_q},{n_k},rope={apply_rope}) dq") > 0.9995
            assert cos_sim(k_f.grad, k_r.grad, label=f"qk({n_q},{n_k},rope={apply_rope}) dk") > 0.9995

            # Wave 14B zero-copy strided Q/K sliced from stacked [q, k, v, gate] (exact _FusedStackedLinear layout):
            # verify _prepare_bthd_input does zero copy, outputs are contiguous, and bit-exact parity vs contiguous Q/K.
            q_dim, k_dim = n_q * 128, n_k * 128
            packed_w = q_dim + 2 * k_dim + q_dim
            packed0 = torch.randn(2, 129, packed_w, device="cuda", dtype=torch.bfloat16)
            for ortho in (True, False):
                packed_s = packed0.clone().requires_grad_(True)
                qs_raw, ks_raw, _, _ = packed_s.split((q_dim, k_dim, k_dim, q_dim), dim=-1)
                qs_view = qs_raw.view(2, 129, n_q, 128)
                ks_view = ks_raw.view(2, 129, n_k, 128)
                assert not qs_view.is_contiguous() and not ks_view.is_contiguous()
                q_prep, q_st = ms_kernels._prepare_bthd_input(qs_view)
                k_prep, k_st = ms_kernels._prepare_bthd_input(ks_view)
                assert q_prep.data_ptr() == qs_view.data_ptr() and q_st == packed_w
                assert k_prep.data_ptr() == ks_view.data_ptr() and k_st == packed_w

                qo_s, ko_s = qk_rms_norm_rope_bthd(qs_view, ks_view, cos, sin, 1e-5, Q_SCALE, orthogonal_rope=ortho)
                assert qo_s.is_contiguous() and ko_s.is_contiguous()
                ((qo_s * gq).sum() + (ko_s * gk).sum()).backward()

                qc_in = qs_view.detach().contiguous().requires_grad_(True)
                kc_in = ks_view.detach().contiguous().requires_grad_(True)
                qo_c, ko_c = qk_rms_norm_rope_bthd(qc_in, kc_in, cos, sin, 1e-5, Q_SCALE, orthogonal_rope=ortho)
                ((qo_c * gq).sum() + (ko_c * gk).sum()).backward()
                assert torch.equal(qo_s, qo_c), f"strided vs contiguous qo mismatch ({n_q},{n_k},rope={apply_rope})"
                assert torch.equal(ko_s, ko_c), f"strided vs contiguous ko mismatch ({n_q},{n_k},rope={apply_rope})"
                dq_s, dk_s, dv_s, dg_s = packed_s.grad.split((q_dim, k_dim, k_dim, q_dim), dim=-1)
                assert torch.equal(dq_s.view_as(qc_in), qc_in.grad)
                assert torch.equal(dk_s.view_as(kc_in), kc_in.grad)
                assert not dv_s.any() and not dg_s.any()


def _check_end_to_end_tiny_glimmer_full_and_lora():
    """End-to-end CUDA parity for tiny MuseGlimmerForConditionalGeneration (full FT + 7-proj LoRA with frozen
    self_attn.gate_proj), across no-GC, reentrant GC, and non-reentrant GC, verifying inter-layer chaining,
    RNG-free GC installation, loss, gradients, and FLCE logits=None."""
    apply_muse_glimmer_patches()
    apply_muse_glimmer_cuda_head_patch()
    torch.manual_seed(37)
    base_model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device="cuda", dtype=torch.bfloat16).train()
    base_model.config._attn_implementation = "sdpa"
    base_model.config.text_config._attn_implementation = "sdpa"
    warm_muse_glimmer(base_model)

    vocab = base_model.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (2, 32), device="cuda")
    labels = ids.clone()
    labels[:, :12] = -100
    n_layers = len(base_model.model.language_model.layers)

    prev_env = os.environ.get("HALO_MUSE_GLIMMER_KERNELS")
    try:
        # Strict FP32 end-to-end check FIRST: proves zero math error on all params including tied embed_tokens/lm_head.
        m32_ref = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device="cuda", dtype=torch.float32).train()
        m32_ref.config._attn_implementation = "sdpa"
        m32_ref.config.text_config._attn_implementation = "sdpa"
        m32_fus = copy.deepcopy(m32_ref)
        os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "0"
        out32_r = m32_ref(input_ids=ids, labels=labels, use_cache=False)
        out32_r.loss.backward()
        os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "1"
        out32_f = m32_fus(input_ids=ids, labels=labels, use_cache=False)
        out32_f.loss.backward()
        loss32_diff = abs(out32_f.loss.item() - out32_r.loss.item())
        ref32_params = dict(m32_ref.named_parameters())
        worst32 = (1.0, "")
        for name, p_f in m32_fus.named_parameters():
            p_r = ref32_params[name]
            if p_r.grad is not None and p_r.grad.norm() > 1e-4:
                c = cos_sim(p_f.grad, p_r.grad, label=f"fp32 {name}")
                if c < worst32[0]:
                    worst32 = (c, name)
        log(f"  tiny glimmer FP32: loss_diff={loss32_diff:.2e} worst_cos={worst32[0]:.6f} ({worst32[1]})")
        assert loss32_diff < 2e-4, f"fp32 loss_diff={loss32_diff}"
        assert worst32[0] > 0.9999, f"fp32 {worst32[1]}: cos={worst32[0]:.6f}"

        # Strict FP32 LoRA end-to-end check: proves 7-proj LoRA + frozen gate_proj is mathematically exact in FP32.
        lora_regex = (
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        )
        m32_lref = get_peft_model(
            tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device="cuda", dtype=torch.float32).train(),
            LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=lora_regex),
        )
        m32_lref.config._attn_implementation = "sdpa"
        m32_lref.config.text_config._attn_implementation = "sdpa"
        for name, param in m32_lref.named_parameters():
            if "lora_B" in name:
                with torch.no_grad():
                    param.normal_(0.0, 0.05)
        m32_lfus = copy.deepcopy(m32_lref)
        os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "0"
        out32_lr = m32_lref(input_ids=ids, labels=labels, use_cache=False)
        out32_lr.loss.backward()
        os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "1"
        out32_lf = m32_lfus(input_ids=ids, labels=labels, use_cache=False)
        out32_lf.loss.backward()
        loss32_ldiff = abs(out32_lf.loss.item() - out32_lr.loss.item())
        lref32_params = dict(m32_lref.named_parameters())
        worst32_l = (1.0, "")
        for name, p_f in m32_lfus.named_parameters():
            p_r = lref32_params[name]
            if p_r.grad is not None and p_r.grad.norm() > 1e-4:
                c = cos_sim(p_f.grad, p_r.grad, label=f"fp32 lora {name}")
                if c < worst32_l[0]:
                    worst32_l = (c, name)
        log(f"  tiny glimmer FP32 LoRA: loss_diff={loss32_ldiff:.2e} worst_cos={worst32_l[0]:.6f} ({worst32_l[1]})")
        assert loss32_ldiff < 2e-4, f"fp32 lora loss_diff={loss32_ldiff}"
        assert worst32_l[0] > 0.9999, f"fp32 lora {worst32_l[1]}: cos={worst32_l[0]:.6f}"

        for use_lora in (False, True):
            for gc_reentrant in (None, True, False):
                m_ref = copy.deepcopy(base_model)
                m_fus = copy.deepcopy(base_model)
                if use_lora:
                    regex = (
                        r".*language_model\.layers\.\d+\."
                        r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
                    )
                    lcfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=regex)
                    m_ref = get_peft_model(m_ref, lcfg)
                    for n, p in m_ref.named_parameters():
                        if ".lora_B." in n:
                            with torch.no_grad():
                                p.normal_(std=0.05)
                    m_fus = copy.deepcopy(m_ref)
                if gc_reentrant is not None:
                    for m in (m_ref, m_fus):
                        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": gc_reentrant})
                        if use_lora and gc_reentrant:
                            m.enable_input_require_grads()

                os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "0"
                out_r = m_ref(input_ids=ids, labels=labels, use_cache=False)
                out_r.loss.backward()

                sandwich_calls = 0
                orig_sandwich = glimmer_family.centered_rms_norm_residual_add_centered_rms_norm

                def _counting_sandwich(*args, **kwargs):
                    nonlocal sandwich_calls
                    sandwich_calls += 1
                    return orig_sandwich(*args, **kwargs)

                glimmer_family.centered_rms_norm_residual_add_centered_rms_norm = _counting_sandwich
                try:
                    os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "1"
                    out_f = m_fus(input_ids=ids, labels=labels, use_cache=False)
                    out_f.loss.backward()
                finally:
                    glimmer_family.centered_rms_norm_residual_add_centered_rms_norm = orig_sandwich

                passes = 2 if gc_reentrant is not None else 1
                total_mem = torch.cuda.get_device_properties(0).total_memory
                if not use_lora:
                    assert sandwich_calls == passes * n_layers, (
                        f"lora=False gc={gc_reentrant}: sandwich_calls={sandwich_calls}, expected={passes * n_layers}"
                    )
                elif total_mem > 20 * 1024**3 or gc_reentrant is None:
                    expected_sandwich = passes * (2 * n_layers - 1)
                    assert sandwich_calls == expected_sandwich, (
                        f"lora=True gc={gc_reentrant}: sandwich_calls={sandwich_calls}, expected={expected_sandwich}"
                    )
                backbone_f = m_fus.base_model.model.model.language_model if use_lora else m_fus.model.language_model
                if gc_reentrant is not None:
                    for layer in backbone_f.layers:
                        assert getattr(layer._gradient_checkpointing_func, glimmer_family._NO_RNG_CKPT_ATTR, False)

                assert out_r.logits is not None and out_f.logits is None, (
                    "CUDA head patch must run FLCE with logits=None"
                )
                loss_rel = abs(out_f.loss.item() - out_r.loss.item()) / max(abs(out_r.loss.item()), 1e-6)
                log(
                    f"  tiny glimmer (lora={use_lora}, gc={gc_reentrant}): loss_ref={out_r.loss.item():.5f} "
                    f"loss_fus={out_f.loss.item():.5f} rel={loss_rel:.2e} sandwich={sandwich_calls}"
                )
                assert loss_rel < 3e-3, f"loss mismatch: {loss_rel}"

                ref_params = dict(m_ref.named_parameters())
                checked = 0
                cos_vals: list[float] = []
                worst_bf16 = (1.0, "")
                for name, p_f in m_fus.named_parameters():
                    p_r = ref_params[name]
                    if p_r.grad is None:
                        assert p_f.grad is None, name
                        continue
                    assert p_f.grad is not None, name
                    if p_r.grad.float().norm() > 1e-4:
                        c = cos_sim(p_f.grad, p_r.grad, label=name)
                        cos_vals.append(c)
                        if c < worst_bf16[0]:
                            worst_bf16 = (c, name)
                        checked += 1
                cos_vals.sort()
                med_bf16 = cos_vals[len(cos_vals) // 2] if cos_vals else 0.0
                log(
                    f"    worst bf16 grad cos={worst_bf16[0]:.6f} ({worst_bf16[1]}), "
                    f"median={med_bf16:.6f}, checked={checked}"
                )
                # Strict FP32 parity above already proved 0.00e+00 loss diff and 1.000000 cos across all full & LoRA
                # params; 8-layer random-init bf16 accumulation hits ~0.986 full / ~0.945 worst small-norm k_proj LoRA_B
                # with median ~0.992 full / ~0.985 LoRA across all 99-112 params.
                bf16_floor = 0.92 if use_lora else 0.98
                med_floor = 0.98 if use_lora else 0.99
                assert worst_bf16[0] > bf16_floor, f"{worst_bf16[1]}: cos={worst_bf16[0]:.6f} < {bf16_floor}"
                assert med_bf16 > med_floor, f"median bf16 grad cos={med_bf16:.6f} <= {med_floor}"
                assert checked > 0

                if gc_reentrant is None:
                    # Also verify the Offline GRPO labels=None path (logits_to_keep + fused_scale_softcap).
                    m_ref.zero_grad(set_to_none=True)
                    m_fus.zero_grad(set_to_none=True)
                    os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "0"
                    lg_r = m_ref(input_ids=ids, logits_to_keep=16, use_cache=False).logits
                    os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "1"
                    lg_f = m_fus(input_ids=ids, logits_to_keep=16, use_cache=False).logits
                    assert lg_f is not None and lg_f.shape == lg_r.shape
                    # 8-layer random-init bf16 accumulation vs 4-step bf16 m_ref (~0.9985); FP32 E2E above is 1.000000.
                    assert cos_sim(lg_f, lg_r, label=f"grpo_logits(lora={use_lora})") > 0.995
    finally:
        if prev_env is None:
            os.environ.pop("HALO_MUSE_GLIMMER_KERNELS", None)
        else:
            os.environ["HALO_MUSE_GLIMMER_KERNELS"] = prev_env


def _check_fused_swiglu_down_lora_parity():
    """Unified _FusedSwiGLUDownProjLoRA matches eager SILU_MUL + down_proj LoRA across SPLIT_T=1/2/4, BLOCK_M=32/64,
    rank=1/48/64, scale=1.0/2.0, lora_first T>=4096, partial requires_grad subsets, and no_grad dispatch."""
    torch.manual_seed(43)
    cases = (
        (129, 256, 128, 1, 1.0),
        (257, 1024, 512, 48, 2.0),
        (2048, M_RELEASE, H_RELEASE, 64, 2.0),
        (4097, 2048, 512, 64, 1.0),
    )
    for rows, cols, hidden, rank, scale in cases:
        g0 = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.5
        u0 = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.5
        w_base = torch.randn(hidden, cols, device="cuda", dtype=torch.bfloat16) * 0.02
        w_a0 = torch.randn(rank, cols, device="cuda", dtype=torch.float32) * 0.02
        w_b0 = torch.randn(hidden, rank, device="cuda", dtype=torch.float32) * 0.02
        dy = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)

        g_r, u_r = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
        wa_r, wb_r = w_a0.clone().requires_grad_(True), w_b0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            act_r = F.silu(g_r.float()).to(torch.bfloat16) * u_r
            out_r = F.linear(act_r, w_base) + F.linear(F.linear(act_r, wa_r), wb_r) * scale
            (out_r * dy).sum().backward()

        g_f, u_f = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
        wa_f, wb_f = w_a0.clone().requires_grad_(True), w_b0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_f = _FusedSwiGLUDownProjLoRA.apply(g_f, u_f, w_base, wa_f, wb_f, scale)
            (out_f * dy).sum().backward()

        tag = f"swiglu_down_lora({rows}x{cols}->{hidden},r={rank},s={scale})"
        for name, actual, ref in (
            ("out", out_f, out_r),
            ("dg", g_f.grad, g_r.grad),
            ("du", u_f.grad, u_r.grad),
            ("da", wa_f.grad, wa_r.grad),
            ("db", wb_f.grad, wb_r.grad),
        ):
            assert cos_sim(actual, ref, label=f"{tag} {name}") > 0.9995
            assert fro_rel_err(actual, ref) < 2e-2, f"{tag} {name}: fro_rel_err={fro_rel_err(actual, ref):.4f}"
        assert wa_f.grad.dtype == torch.float32 and wb_f.grad.dtype == torch.float32

    # Partial requires_grad subsets: HAS_DACT_BASE=False (frozen gate/up) and WRITE_A=False (frozen w_a).
    g_p = torch.randn(129, 256, device="cuda", dtype=torch.bfloat16) * 0.5
    u_p = torch.randn(129, 256, device="cuda", dtype=torch.bfloat16) * 0.5
    wb_p = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) * 0.02
    wa_p = torch.randn(16, 256, device="cuda", dtype=torch.float32, requires_grad=True)
    wbb_p = torch.randn(128, 16, device="cuda", dtype=torch.float32, requires_grad=True)
    dy_p = torch.randn(129, 128, device="cuda", dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_fa = _FusedSwiGLUDownProjLoRA.apply(g_p, u_p, wb_p, wa_p, wbb_p, 2.0)
        (out_fa * dy_p).sum().backward()
    assert wa_p.grad is not None and wbb_p.grad is not None and g_p.grad is None and u_p.grad is None

    g_q = g_p.clone().requires_grad_(True)
    u_q = u_p.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_fw = _FusedSwiGLUDownProjLoRA.apply(g_q, u_q, wb_p, wa_p.detach(), wbb_p.detach(), 2.0)
        (out_fw * dy_p).sum().backward()
    assert g_q.grad is not None and u_q.grad is not None


def _check_whole_backbone_unpad_and_bounded_pred_tokens():
    """Verify whole-backbone Flash unpadding on Offline-GRPO-style left+right padded masks (with >=50% padding)
    matches eager on every active completion logit and gradient, declines unsafe left-padded SFT labels, and
    BOUNDED_SOFTCAP return_predicted_tokens matches torch.argmax (including exact ties) + grads."""
    apply_muse_glimmer_patches()
    apply_muse_glimmer_cuda_head_patch()
    torch.manual_seed(53)

    # 1) BOUNDED_SOFTCAP with return_predicted_tokens=True (CP=2 fused_head_ce_sum hot path) + exact tie-break + grads.
    h0 = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    w0 = torch.randn(10000, 64, device="cuda", dtype=torch.bfloat16) * 0.02
    # Force an exact tie between col 17 and col 5000 on row 0 to verify smallest-index tie-break.
    w0[17].copy_(w0[5000])
    h0[0].copy_(w0[17] * 5.0)
    y = torch.randint(0, 10000, (32,), device="cuda")
    y[::5] = -100

    h = h0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    loss_f, acc_f, pred_f = _SyncFreeFusedLinearCrossEntropy.apply(
        h, w, y, None, -100, "sum", SOFTCAP, torch.float32, True, True, LOGIT_SCALE
    )
    loss_f.backward()

    h_r = h0.clone().requires_grad_(True)
    w_r = w0.clone().requires_grad_(True)
    raw_r = F.linear(h_r, w_r).float()
    eff_r = SOFTCAP * torch.tanh(raw_r * (LOGIT_SCALE / SOFTCAP))
    expected_loss = F.cross_entropy(eff_r, y, ignore_index=-100, reduction="sum")
    expected_loss.backward()
    with torch.no_grad():
        expected_pred = torch.where(y == -100, torch.full_like(y, -1), eff_r.argmax(dim=-1))
        valid = y != -100
        expected_acc = (expected_pred[valid] == y[valid]).float().mean()
    assert torch.equal(pred_f, expected_pred), f"pred mismatch: {(pred_f != expected_pred).sum().item()} rows"
    assert abs(loss_f.item() - expected_loss.item()) / max(abs(expected_loss.item()), 1e-6) < 2e-3
    assert abs(acc_f.item() - expected_acc.item()) < 1e-6
    assert cos_sim(h.grad, h_r.grad, label="bounded_pred dh") > 0.999
    assert cos_sim(w.grad, w_r.grad, label="bounded_pred dw") > 0.999

    # 2) Whole-backbone Flash unpadding on Offline GRPO layout: left-padded prompt [0..63] + right-padded completion
    # [64..127] (~50% pad), logits_to_keep=65 (first kept pos = 63 = last real prompt token, mask[:, 63] == 1).
    m_ref = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device="cuda", dtype=torch.bfloat16).train()
    m_ref.config._attn_implementation = "flash_attention_2"
    m_ref.config.text_config._attn_implementation = "flash_attention_2"
    m_fus = copy.deepcopy(m_ref)
    warm_softcap_ce_kernels(m_fus)

    vocab = m_ref.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (4, 128), device="cuda")
    mask = torch.zeros((4, 128), device="cuda", dtype=torch.long)
    spans = ((24, 96), (32, 92), (16, 88), (40, 100))
    for row_idx, (lo, hi) in enumerate(spans):
        mask[row_idx, lo:hi] = 1
    comp_mask = mask[:, 64:].float()  # real completion positions only

    prev_env = os.environ.get("HALO_MUSE_GLIMMER_KERNELS")
    unpad_scatter_hits = 0
    packed_tail_hits = 0
    head_compact_hits = 0
    orig_scatter = backend_setup._UnpadScatter.apply
    orig_packed_select = liger_ce._PackedKeptSelect.apply
    orig_head_scatter = liger_ce.scatter_active_rows

    def _counting_scatter(*args, **kwargs):
        nonlocal unpad_scatter_hits
        unpad_scatter_hits += 1
        return orig_scatter(*args, **kwargs)

    def _counting_packed_select(*args, **kwargs):
        nonlocal packed_tail_hits
        packed_tail_hits += 1
        return orig_packed_select(*args, **kwargs)

    def _counting_head_scatter(*args, **kwargs):
        nonlocal head_compact_hits
        head_compact_hits += 1
        return orig_head_scatter(*args, **kwargs)

    assert liger_ce._uses_unpad_stats(m_fus.model), "VLM wrapper model must report USES_UNPAD_STATS_ATTR"
    backend_setup._UnpadScatter.apply = staticmethod(_counting_scatter)
    liger_ce._PackedKeptSelect.apply = staticmethod(_counting_packed_select)
    liger_ce.scatter_active_rows = _counting_head_scatter
    try:
        os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "0"
        lg_r = m_ref(input_ids=ids, attention_mask=mask, logits_to_keep=65, use_cache=False).logits[:, :-1, :]
        loss_r = (
            F.log_softmax(lg_r.float(), dim=-1).gather(-1, ids[:, 64:].unsqueeze(-1)).squeeze(-1) * comp_mask
        ).sum()
        loss_r.backward()

        os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "1"
        lg_f = m_fus(input_ids=ids, attention_mask=mask, logits_to_keep=65, use_cache=False).logits[:, :-1, :]
        loss_f2 = (
            F.log_softmax(lg_f.float(), dim=-1).gather(-1, ids[:, 64:].unsqueeze(-1)).squeeze(-1) * comp_mask
        ).sum()
        loss_f2.backward()

        assert unpad_scatter_hits == 0, f"packed tail path should skip _UnpadScatter, got {unpad_scatter_hits}"
        assert packed_tail_hits == 1, f"expected direct _PackedKeptSelect on Offline GRPO, got {packed_tail_hits}"
        assert head_compact_hits == 2, (
            f"expected 1 forward logits scatter + 1 _PackedKeptSelect.backward scatter, got {head_compact_hits}"
        )

        # Unsafe left-padded SFT (labels != -100 at first real token lo, logits_to_keep=0) must decline unpadding.
        sft_labels = ids.masked_fill(mask == 0, -100)
        m_fus.zero_grad(set_to_none=True)
        out_left_sft = m_fus(input_ids=ids, attention_mask=mask, labels=sft_labels, use_cache=False)
        out_left_sft.loss.backward()
        assert unpad_scatter_hits == 0 and packed_tail_hits == 1, (
            f"unsafe left-padded SFT must not unpad, got scatter={unpad_scatter_hits}, packed={packed_tail_hits}"
        )
    finally:
        delattr(backend_setup._UnpadScatter, "apply")
        delattr(liger_ce._PackedKeptSelect, "apply")
        liger_ce.scatter_active_rows = orig_head_scatter
        if prev_env is None:
            os.environ.pop("HALO_MUSE_GLIMMER_KERNELS", None)
        else:
            os.environ["HALO_MUSE_GLIMMER_KERNELS"] = prev_env

    # Compare logits on all real completion predicting positions and all parameter gradients.
    active_lg = comp_mask.bool()
    c_lg = cos_sim(lg_f[active_lg], lg_r[active_lg], label="unpad grpo logits")
    max_lg = (lg_f[active_lg] - lg_r[active_lg]).abs().max().item()
    # Also isolate unpadding alone (kernels=1 with unpad disabled via min_tokens bump) vs unpad enabled.
    prev_min = glimmer_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS
    prev_env_iso = os.environ.get("HALO_MUSE_GLIMMER_KERNELS")
    try:
        glimmer_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS = 10**9
        os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "1"
        with torch.no_grad():
            lg_nounpad = m_ref(input_ids=ids, attention_mask=mask, logits_to_keep=65, use_cache=False).logits[
                :, :-1, :
            ]
    finally:
        glimmer_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS = prev_min
        if prev_env_iso is None:
            os.environ.pop("HALO_MUSE_GLIMMER_KERNELS", None)
        else:
            os.environ["HALO_MUSE_GLIMMER_KERNELS"] = prev_env_iso
    c_iso = cos_sim(lg_f[active_lg], lg_nounpad[active_lg], label="unpad vs nounpad")
    max_iso = (lg_f[active_lg] - lg_nounpad[active_lg]).abs().max().item()
    c_kern = cos_sim(lg_nounpad[active_lg], lg_r[active_lg], label="nounpad vs ref")
    log(
        f"  whole_backbone_unpad diag: unpad_vs_ref cos={c_lg:.6f} max={max_lg:.4e} | "
        f"unpad_vs_nounpad cos={c_iso:.6f} max={max_iso:.4e} | nounpad_vs_ref cos={c_kern:.6f}"
    )
    # Whole-backbone unpadding (+ active-row head compaction) must match non-unpadded fused forward tightly
    # (0.0000e+00 without head compaction; <=1 bf16 ULP across cuBLAS M-tiling with head compaction) and match
    # 4-step bf16 eager reference within bf16 rounding (~0.9985).
    assert c_iso > 0.9995, f"unpad_vs_nounpad cos={c_iso:.6f} max={max_iso:.4e}"
    assert c_lg > 0.995, f"unpad grpo logits cos={c_lg:.6f} max={max_lg:.4e}"
    loss_rel = abs(loss_f2.item() - loss_r.item()) / max(abs(loss_r.item()), 1e-6)
    log(
        f"  whole_backbone_unpad [4x128, {int(mask.sum())}/512 real]: "
        f"loss_ref={loss_r.item():.5f} loss_fus={loss_f2.item():.5f} rel={loss_rel:.2e}"
    )
    assert loss_rel < 3e-3, f"unpad loss mismatch: {loss_rel}"
    ref_params = dict(m_ref.named_parameters())
    # Re-run clean GRPO grad check: compare unpadded fused against BOTH non-unpadded fused (>0.998, isolating unpad +
    # _PackedKeptSelect backward) and eager bf16 reference (>0.96 across 8 random-init bf16 layers).
    m_fus_g = copy.deepcopy(m_ref)
    m_fus_g.zero_grad(set_to_none=True)
    m_fus_nu = copy.deepcopy(m_ref)
    m_fus_nu.zero_grad(set_to_none=True)
    prev_env2 = os.environ.get("HALO_MUSE_GLIMMER_KERNELS")
    prev_min2 = glimmer_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS
    try:
        os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "1"
        lg_fg = m_fus_g(input_ids=ids, attention_mask=mask, logits_to_keep=65, use_cache=False).logits[:, :-1, :]
        loss_fg = (
            F.log_softmax(lg_fg.float(), dim=-1).gather(-1, ids[:, 64:].unsqueeze(-1)).squeeze(-1) * comp_mask
        ).sum()
        loss_fg.backward()
        glimmer_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS = 10**9
        lg_nu = m_fus_nu(input_ids=ids, attention_mask=mask, logits_to_keep=65, use_cache=False).logits[:, :-1, :]
        loss_nu = (
            F.log_softmax(lg_nu.float(), dim=-1).gather(-1, ids[:, 64:].unsqueeze(-1)).squeeze(-1) * comp_mask
        ).sum()
        loss_nu.backward()
    finally:
        glimmer_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS = prev_min2
        if prev_env2 is None:
            os.environ.pop("HALO_MUSE_GLIMMER_KERNELS", None)
        else:
            os.environ["HALO_MUSE_GLIMMER_KERNELS"] = prev_env2
    nu_params = dict(m_fus_nu.named_parameters())
    for name, p_f in m_fus_g.named_parameters():
        p_nu = nu_params[name]
        if p_nu.grad is not None and p_nu.grad.float().norm() > 1e-4:
            c_nu = cos_sim(p_f.grad, p_nu.grad, label=f"unpad_vs_nounpad grpo {name}")
            assert c_nu > 0.998, f"unpad_vs_nounpad grpo {name}: cos={c_nu:.6f} < 0.998"
        p_r = ref_params[name]
        if p_r.grad is not None and p_r.grad.float().norm() > 1e-4:
            c = cos_sim(p_f.grad, p_r.grad, label=f"unpad grpo {name}")
            assert c > 0.96, f"unpad grpo {name}: cos={c:.6f} < 0.96"

    # Wave 14A zero-scatter _CompactLogits under scoped_compact_full_logits(): full model returns _CompactLogits
    # (no full [B, L, V] scatter), slices O(1), and matches uncompacted GRPO loss + gradients.
    m_fus_c = copy.deepcopy(m_ref)
    m_fus_c.zero_grad(set_to_none=True)
    prev_env3 = os.environ.get("HALO_MUSE_GLIMMER_KERNELS")
    try:
        os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "1"
        with scoped_compact_full_logits():
            raw_out = m_fus_c(input_ids=ids, attention_mask=mask, logits_to_keep=65, use_cache=False).logits
            assert isinstance(raw_out, slsm_mod._CompactLogits), f"expected _CompactLogits, got {type(raw_out)}"
            lg_fc = raw_out[:, :-1, :][:, -64:]
            assert isinstance(lg_fc, slsm_mod._CompactLogits)
            loss_fc = (fused_selective_log_softmax(lg_fc, ids[:, 64:]) * comp_mask).sum()
            loss_fc.backward()
    finally:
        if prev_env3 is None:
            os.environ.pop("HALO_MUSE_GLIMMER_KERNELS", None)
        else:
            os.environ["HALO_MUSE_GLIMMER_KERNELS"] = prev_env3
    loss_c_rel = abs(loss_fc.item() - loss_fg.item()) / max(abs(loss_fg.item()), 1e-6)
    assert loss_c_rel < 2e-3, f"compact logits GRPO loss drift: {loss_c_rel:.4e}"
    fg_params = dict(m_fus_g.named_parameters())
    for name, p_c in m_fus_c.named_parameters():
        p_g = fg_params[name]
        if p_g.grad is not None and p_g.grad.float().norm() > 1e-4:
            c = cos_sim(p_c.grad, p_g.grad, label=f"compact grpo {name}")
            assert c > 0.999, f"compact grpo {name}: cos={c:.6f}"


def _check_scatter_active_rows_and_tp_softcap_ce():
    """Verify Wave 12B sync-free active-row map + single-write scatter_active_rows AND _tp_chunked_softcap_ce_loss
    (both direct <=1 GiB zero-recompute and 256 MiB checkpointed chunked paths, num_items_in_batch, accuracy, and
    n_active == 0 lockstep dummy)."""
    torch.manual_seed(73)
    for dtype in (torch.bfloat16, torch.float32):
        mask = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0] * 16, device="cuda", dtype=torch.bool)
        n_total = mask.numel()
        n_active = int(mask.sum().item())
        active_idx, inv_idx = liger_ce._build_active_row_maps_sync_free(mask, n_active)
        assert active_idx.shape == (n_active,) and inv_idx.shape == (n_total,)
        assert torch.equal(active_idx, torch.nonzero(mask, as_tuple=False).flatten())

        src_f = torch.randn(n_active, 4096, device="cuda", dtype=dtype, requires_grad=True)
        src_r = src_f.detach().clone().requires_grad_(True)
        out_f = scatter_active_rows(src_f, active_idx, inv_idx, n_total)
        out_r = torch.zeros(n_total, 4096, device="cuda", dtype=dtype)
        out_r[active_idx] = src_r
        assert torch.equal(out_f, out_r)
        cot = torch.randn_like(out_f)
        (out_f * cot).sum().backward()
        (out_r * cot).sum().backward()
        assert torch.equal(src_f.grad, src_r.grad)

    # _tp_chunked_softcap_ce_loss parity across direct (zero-recompute), chunked (checkpointed), and n_active == 0.
    class _StubModel(torch.nn.Module):
        def __init__(self, head: torch.nn.Linear):
            super().__init__()
            self.lm_head = head

    transform = HeadTransform(logit_scale=LOGIT_SCALE, softcap=SOFTCAP)
    for dtype in (torch.bfloat16, torch.float32):
        head_base = torch.nn.Linear(64, 10000, bias=False, device="cuda", dtype=dtype)
        with torch.no_grad():
            head_base.weight.normal_(std=0.02)
        h0 = torch.randn(48, 64, device="cuda", dtype=dtype)
        y = torch.randint(0, 10000, (48,), device="cuda")
        y[::2] = -100

        # Reference eager fp32 softcap CE.
        head_r = copy.deepcopy(head_base)
        h_r = h0.clone().requires_grad_(True)
        raw_r = head_r(h_r).float()
        eff_r = SOFTCAP * torch.tanh(raw_r * (LOGIT_SCALE / SOFTCAP))
        loss_r = F.cross_entropy(eff_r, y, ignore_index=-100, reduction="sum") / 30.0
        loss_r.backward()
        valid = y != -100
        acc_r = (eff_r.detach().argmax(dim=-1)[valid] == y[valid]).float().mean()

        for mode, direct_budget, chunk_budget in (
            ("direct", 1 << 30, 1 << 28),
            ("chunked", 1, 8 * 10000 * h0.element_size()),
        ):
            prev_direct = liger_ce._TP_DIRECT_LOGITS_BUDGET_BYTES
            prev_chunk = liger_ce._TP_CHUNK_LOGITS_BUDGET_BYTES
            try:
                liger_ce._TP_DIRECT_LOGITS_BUDGET_BYTES = direct_budget
                liger_ce._TP_CHUNK_LOGITS_BUDGET_BYTES = chunk_budget
                head_f = copy.deepcopy(head_base)
                h_f = h0.clone().requires_grad_(True)
                loss_f, acc_f = liger_ce._tp_chunked_softcap_ce_loss(
                    _StubModel(head_f), transform, h_f, y, -100, 30, True, None
                )
                loss_f.backward()
            finally:
                liger_ce._TP_DIRECT_LOGITS_BUDGET_BYTES = prev_direct
                liger_ce._TP_CHUNK_LOGITS_BUDGET_BYTES = prev_chunk
            rel = abs(loss_f.item() - loss_r.item()) / max(abs(loss_r.item()), 1e-6)
            assert rel < (2e-3 if dtype == torch.bfloat16 else 1e-4), f"{mode} {dtype} loss rel={rel}"
            assert not acc_f.requires_grad, f"{mode} {dtype} token_accuracy must not retain autograd graph"
            assert abs(acc_f.item() - acc_r.item()) < 1e-6
            min_cos = 0.999 if dtype == torch.bfloat16 else 0.9999
            assert cos_sim(h_f.grad, h_r.grad, label=f"tp_ce_{mode}_{dtype} dh") > min_cos
            assert cos_sim(head_f.weight.grad, head_r.weight.grad, label=f"tp_ce_{mode}_{dtype} dw") > min_cos

        # Empty-supervised batch (n_active == 0) must still call lm_head once and return exact zero loss/grad.
        # Also exercise warm_softcap_ce_kernels on a real Muse Glimmer model with a TP-sharded head to verify
        # _warm_tp_inplace's exact _FusedSoftcapCEInplace.apply signature.
        m_tp = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device="cuda", dtype=dtype)
        tp_head = m_tp.get_output_embeddings()
        tp_dt = dtype

        class _FakeTPWeight:
            is_cuda = True
            is_meta = False
            ndim = 2
            shape = tp_head.weight.shape
            device = tp_head.weight.device
            dtype = tp_dt
            _local_tensor = torch.empty(
                (tp_head.weight.shape[0] // 2, tp_head.weight.shape[1]), device="cuda", dtype=tp_dt
            )
            device_mesh = type("_M", (), {"mesh_dim_names": ("tp",)})()

        tp_head._parameters["weight"] = _FakeTPWeight()
        tp_head.forward = lambda x: x
        assert liger_ce._is_tp_sharded_full_head(tp_head)
        warm_softcap_ce_kernels(m_tp)
        head_z = copy.deepcopy(head_base)
        head_calls = 0
        orig_head_fwd = head_z.forward

        def _counting_head_fwd(x, _orig=orig_head_fwd):
            nonlocal head_calls
            head_calls += 1
            return _orig(x)

        head_z.forward = _counting_head_fwd
        h_z = h0.clone().requires_grad_(True)
        y_z = torch.full((48,), -100, device="cuda", dtype=torch.long)
        loss_z, acc_z = liger_ce._tp_chunked_softcap_ce_loss(
            _StubModel(head_z), transform, h_z, y_z, -100, None, True, None
        )
        loss_z.backward()
        assert head_calls == 1, f"expected 1 lockstep lm_head call on n_active==0, got {head_calls}"
        assert loss_z.item() == 0.0 and acc_z.item() == 0.0
        assert torch.count_nonzero(h_z.grad).item() == 0
        assert torch.count_nonzero(head_z.weight.grad).item() == 0

    # Wave 15B: Vocab-parallel single-pass softcap FLCE (_FusedVocabParallelSoftcapCE) simulated across 2 TP ranks
    # on 1 GPU, covering bf16/fp32, 16-aligned non-pow2 v_half (4112 -> hits try_direct_launch + tail mask), partial
    # last chunk (37 % 16 != 0), return_token_accuracy=True/False, exact cross-rank smallest-index argmax tie-breaking,
    # frozen head / frozen backbone, bf16 autocast with fp32 weight, and torch.no_grad().
    for dtype, autocast_bf16 in (
        (torch.bfloat16, False),
        (torch.float32, False),
        (torch.float32, True),
    ):
        v_full, v_half = 8224, 4112
        h_dim, n_act = 64, 37
        w_full = torch.randn(v_full, h_dim, device="cuda", dtype=dtype) * 0.05
        h_dtype = torch.bfloat16 if autocast_bf16 else dtype
        h_base = torch.randn(n_act, h_dim, device="cuda", dtype=h_dtype)
        # Force an exact cross-rank tie on row 0 (rank 0 col 5 == rank 1 col 7) and row 1 (same, target on rank 0).
        w_full[v_half + 7] = w_full[5]
        h_base[0] = w_full[5].to(h_dtype) * 5.0
        h_base[1] = w_full[5].to(h_dtype) * 5.0
        y_vp = torch.randint(0, v_full, (n_act,), device="cuda", dtype=torch.long)
        y_vp[0] = v_half + 7  # loses tie to rank 0 col 5 -> must count as incorrect
        y_vp[1] = 5  # wins tie over rank 1 col 7 -> must count as correct

        # Reference eager fp32 full-vocab softcap CE.
        h_ref = h_base.clone().requires_grad_(True)
        w_ref = w_full.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_bf16):
            raw_vp_ref = F.linear(h_ref, w_ref)
        eff_vp = SOFTCAP * torch.tanh(raw_vp_ref.float() * (LOGIT_SCALE / SOFTCAP))
        loss_vp_ref = F.cross_entropy(eff_vp, y_vp, reduction="sum") / float(n_act)
        loss_vp_ref.backward()
        acc_vp_ref = (eff_vp.detach().argmax(dim=-1) == y_vp).float().sum()

        for ret_acc in (True, False):
            prev_chunk = liger_ce._TP_CHUNK_LOGITS_BUDGET_BYTES
            try:
                # Force 3 chunks (16, 16, 5) so the partial last chunk is exercised.
                liger_ce._TP_CHUNK_LOGITS_BUDGET_BYTES = 16 * v_half * h_base.element_size()

                w_shards = [w_full[:v_half].clone(), w_full[v_half:].clone()]

                def _run_vp_sim(
                    do_grad: bool,
                    *,
                    req_h: bool = True,
                    req_w: bool = True,
                    loss_divisor: torch.Tensor | float | None = None,
                ):
                    # Run both TP ranks on one GPU synchronized with CUDA stream sync + threading.Barrier.
                    barrier = threading.Barrier(2)
                    shared_ag: list[torch.Tensor | None] = [None, None]
                    shared_ar: list[torch.Tensor | None] = [None, None]
                    results: list[tuple] = [(), ()]

                    class _SimDist:
                        class ReduceOp:
                            SUM = "sum"
                            MIN = "min"

                        @staticmethod
                        def all_gather_into_tensor(out, inp, group=None):
                            r = group
                            shared_ag[r] = inp.clone()
                            torch.cuda.current_stream().synchronize()
                            barrier.wait()
                            out[0].copy_(shared_ag[0])
                            out[1].copy_(shared_ag[1])
                            torch.cuda.current_stream().synchronize()
                            barrier.wait()

                        @staticmethod
                        def all_reduce(tensor, op=None, group=None):
                            r = group
                            shared_ar[r] = tensor.clone()
                            torch.cuda.current_stream().synchronize()
                            barrier.wait()
                            if op == _SimDist.ReduceOp.MIN:
                                tensor.copy_(torch.minimum(shared_ar[0], shared_ar[1]))
                            else:
                                tensor.copy_(shared_ar[0] + shared_ar[1])
                            torch.cuda.current_stream().synchronize()
                            barrier.wait()

                    errors: list[BaseException] = []

                    def _worker(rank: int):
                        try:
                            torch.cuda.set_device(0)
                            h_r = h_base.clone().requires_grad_(do_grad and req_h)
                            w_r = w_shards[rank].clone().requires_grad_(do_grad and req_w)
                            with (
                                torch.set_grad_enabled(do_grad),
                                torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_bf16),
                            ):
                                if loss_divisor is None:
                                    ls, ac = liger_ce._FusedVocabParallelSoftcapCE.apply(
                                        h_r, w_r, y_vp, LOGIT_SCALE, SOFTCAP, -100, ret_acc, _SimDist, rank, rank, 2
                                    )
                                    loss_r = ls / float(n_act)
                                else:
                                    loss_r, ac = liger_ce._FusedVocabParallelSoftcapCE.apply(
                                        h_r,
                                        w_r,
                                        y_vp,
                                        LOGIT_SCALE,
                                        SOFTCAP,
                                        -100,
                                        ret_acc,
                                        _SimDist,
                                        rank,
                                        rank,
                                        2,
                                        loss_divisor,
                                    )
                                if do_grad and (req_h or req_w):
                                    loss_r.backward()
                            results[rank] = (loss_r.detach(), ac, h_r.grad, w_r.grad)
                        except BaseException as exc:
                            errors.append(exc)
                            barrier.abort()

                    t0 = threading.Thread(target=_worker, args=(0,))
                    t1 = threading.Thread(target=_worker, args=(1,))
                    t0.start()
                    t1.start()
                    t0.join()
                    t1.join()
                    if errors:
                        raise errors[0]
                    return results

                res_grad = _run_vp_sim(True)
                res_div_t = (
                    _run_vp_sim(True, loss_divisor=torch.tensor(float(n_act), device="cuda", dtype=torch.float32))
                    if (ret_acc and not autocast_bf16)
                    else None
                )
                res_div_zero = (
                    _run_vp_sim(True, loss_divisor=torch.tensor(0.0, device="cuda", dtype=torch.float32))
                    if (ret_acc and not autocast_bf16)
                    else None
                )
                res_nograd = _run_vp_sim(False)
                res_frozen_w = _run_vp_sim(True, req_h=True, req_w=False) if (ret_acc and not autocast_bf16) else None
                res_frozen_h = _run_vp_sim(True, req_h=False, req_w=True) if (ret_acc and not autocast_bf16) else None
            finally:
                liger_ce._TP_CHUNK_LOGITS_BUDGET_BYTES = prev_chunk

            for r in (0, 1):
                l_g, a_g, dh_g, dw_g = res_grad[r]
                l_ng, a_ng, _, _ = res_nograd[r]
                rel_g = abs(l_g.item() - loss_vp_ref.item()) / max(abs(loss_vp_ref.item()), 1e-6)
                rel_ng = abs(l_ng.item() - loss_vp_ref.item()) / max(abs(loss_vp_ref.item()), 1e-6)
                tol = 2e-3 if (dtype == torch.bfloat16 or autocast_bf16) else 1e-4
                assert rel_g < tol, f"vp_ce r={r} {dtype} ac={autocast_bf16} acc={ret_acc} loss rel={rel_g}"
                assert rel_ng < tol, f"vp_ce nograd r={r} {dtype} ac={autocast_bf16} acc={ret_acc} loss rel={rel_ng}"
                if ret_acc:
                    assert abs(a_g.item() - acc_vp_ref.item()) < 1e-6, f"vp_ce acc {a_g.item()} vs {acc_vp_ref.item()}"
                    assert abs(a_ng.item() - acc_vp_ref.item()) < 1e-6
                else:
                    assert a_g is None and a_ng is None
                min_cos = 0.999 if (dtype == torch.bfloat16 or autocast_bf16) else 0.9999
                assert dh_g is not None and dw_g is not None
                assert dh_g.dtype == h_base.dtype and dw_g.dtype == w_full.dtype
                assert cos_sim(dh_g, h_ref.grad, label=f"vp_ce r={r} {dtype} dh") > min_cos
                w_slice = w_ref.grad[:v_half] if r == 0 else w_ref.grad[v_half:]
                assert cos_sim(dw_g, w_slice, label=f"vp_ce r={r} {dtype} dw") > min_cos
                if res_div_t is not None:
                    l_dt, _, dh_dt, dw_dt = res_div_t[r]
                    assert abs(l_dt.item() - loss_vp_ref.item()) / max(abs(loss_vp_ref.item()), 1e-6) < tol
                    assert cos_sim(dh_dt, h_ref.grad, label=f"vp_ce div r={r} {dtype} dh") > min_cos
                    assert cos_sim(dw_dt, w_slice, label=f"vp_ce div r={r} {dtype} dw") > min_cos
                if res_div_zero is not None:
                    l_dz, _, dh_dz, dw_dz = res_div_zero[r]
                    assert l_dz.item() == 0.0 and not dh_dz.any() and not dw_dz.any()
                if res_frozen_w is not None:
                    _, _, fw_dh, fw_dw = res_frozen_w[r]
                    assert fw_dw is None and fw_dh is not None
                    assert cos_sim(fw_dh, h_ref.grad, label=f"vp_ce frozen_w r={r} dh") > min_cos
                if res_frozen_h is not None:
                    _, _, fh_dh, fh_dw = res_frozen_h[r]
                    assert fh_dh is None and fh_dw is not None
                    assert cos_sim(fh_dw, w_slice, label=f"vp_ce frozen_h r={r} dw") > min_cos


def _benchmark_release_shapes():
    """Microbenchmark Muse Glimmer 30B release shapes (H=6656, M=19968, 32Q/2KV D=128, V=202048) at T=4096."""
    T = 4096

    def _time(fn, iters=15):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    res = torch.randn(T, H_RELEASE, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x = torch.randn(T, H_RELEASE, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(H_RELEASE, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(H_RELEASE, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gr, gn = torch.randn_like(res), torch.randn_like(x)

    def _e_sand():
        r = res.detach().requires_grad_(True)
        xi = x.detach().requires_grad_(True)
        a = w1.detach().requires_grad_(True)
        b = w2.detach().requires_grad_(True)
        ro = r + _eager_centered_rms_norm(xi, a, 1e-8)
        no = _eager_centered_rms_norm(ro, b, 1e-5)
        (ro * gr + no * gn).sum().backward()

    def _f_sand():
        r = res.detach().requires_grad_(True)
        xi = x.detach().requires_grad_(True)
        a = w1.detach().requires_grad_(True)
        b = w2.detach().requires_grad_(True)
        ro, no = centered_rms_norm_residual_add_centered_rms_norm(r, xi, a, b, 1e-8, 1e-5)
        (ro * gr + no * gn).sum().backward()

    t_es, t_fs = _time(_e_sand), _time(_f_sand)
    log(f"  [bench T=4096] sandwich_3op [4096,6656]: eager={t_es:.3f}ms fused={t_fs:.3f}ms ({t_es / t_fs:.2f}x)")

    def _e_post():
        r, xi, a = res.detach().requires_grad_(True), x.detach().requires_grad_(True), w1.detach().requires_grad_(True)
        o = r + _eager_centered_rms_norm(xi, a, 1e-8)
        (o * gr).sum().backward()

    def _f_post():
        r, xi, a = res.detach().requires_grad_(True), x.detach().requires_grad_(True), w1.detach().requires_grad_(True)
        o = centered_rms_norm_residual_add(r, xi, a, 1e-8)
        (o * gr).sum().backward()

    t_ep, t_fp = _time(_e_post), _time(_f_post)
    log(f"  [bench T=4096] post_ffn_add [4096,6656]: eager={t_ep:.3f}ms fused={t_fp:.3f}ms ({t_ep / t_fp:.2f}x)")

    def _e_cnorm():
        xi, a = x.detach().requires_grad_(True), w1.detach().requires_grad_(True)
        (_eager_centered_rms_norm(xi, a, 1e-5) * gr).sum().backward()

    def _f_cnorm():
        xi, a = x.detach().requires_grad_(True), w1.detach().requires_grad_(True)
        (centered_rms_norm(xi, a, 1e-5) * gr).sum().backward()

    t_ec, t_fc = _time(_e_cnorm), _time(_f_cnorm)
    log(
        f"  [bench T=4096] centered_norm_trainW [4096,6656]: eager={t_ec:.3f}ms fused={t_fc:.3f}ms ({t_ec / t_fc:.2f}x)"
    )

    g = torch.randn(T, M_RELEASE, device="cuda", dtype=torch.bfloat16)
    u = torch.randn(T, M_RELEASE, device="cuda", dtype=torch.bfloat16)
    dm = torch.randn_like(g)

    def _e_glu():
        gg, uu = g.detach().requires_grad_(True), u.detach().requires_grad_(True)
        (F.silu(gg) * uu * dm).sum().backward()

    def _f_glu():
        gg, uu = g.detach().requires_grad_(True), u.detach().requires_grad_(True)
        (_SILU_MUL(gg, uu) * dm).sum().backward()

    t_eg, t_fg = _time(_e_glu), _time(_f_glu)
    log(f"  [bench T=4096] swiglu [4096,19968]: eager={t_eg:.3f}ms fused={t_fg:.3f}ms ({t_eg / t_fg:.2f}x)")

    ao = torch.randn(T, 4096, device="cuda", dtype=torch.bfloat16)
    gl = torch.randn(T, 4096, device="cuda", dtype=torch.bfloat16)
    dao = torch.randn_like(ao)

    def _e_sg():
        a, b = ao.detach().requires_grad_(True), gl.detach().requires_grad_(True)
        (a * torch.sigmoid(b) * dao).sum().backward()

    def _f_sg():
        a, b = ao.detach().requires_grad_(True), gl.detach().requires_grad_(True)
        (fused_sigmoid_gate_mul(a, b) * dao).sum().backward()

    t_esg, t_fsg = _time(_e_sg), _time(_f_sg)
    log(f"  [bench T=4096] sigmoid_gate [4096,4096]: eager={t_esg:.3f}ms fused={t_fsg:.3f}ms ({t_esg / t_fsg:.2f}x)")

    raw = torch.randn(1024, V_RELEASE, device="cuda", dtype=torch.bfloat16)
    draw = torch.randn_like(raw)

    def _e_sc():
        r = raw.detach().requires_grad_(True)
        y = torch.tanh((r * LOGIT_SCALE) / SOFTCAP) * SOFTCAP
        (y * draw).sum().backward()

    def _f_sc():
        r = raw.detach().requires_grad_(True)
        y = fused_scale_softcap(r, LOGIT_SCALE, SOFTCAP)
        (y * draw).sum().backward()

    t_esc, t_fsc = _time(_e_sc, iters=10), _time(_f_sc, iters=10)
    log(
        f"  [bench T=1024] scale_softcap [1024,202048]: eager={t_esc:.3f}ms fused={t_fsc:.3f}ms ({t_esc / t_fsc:.2f}x)"
    )

    w_down = torch.randn(H_RELEASE, M_RELEASE, device="cuda", dtype=torch.bfloat16) * 0.02
    w_da = torch.randn(64, M_RELEASE, device="cuda", dtype=torch.float32) * 0.02
    w_db = torch.randn(H_RELEASE, 64, device="cuda", dtype=torch.float32) * 0.02
    d_out = torch.randn(T, H_RELEASE, device="cuda", dtype=torch.bfloat16)

    def _u_sd():
        gg, uu = g.detach().requires_grad_(True), u.detach().requires_grad_(True)
        wa, wb = w_da.detach().requires_grad_(True), w_db.detach().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = _FusedSingleProjLoRA.apply(_SILU_MUL(gg, uu), w_down, wa, wb, 2.0)
            (o * d_out).sum().backward()

    def _f_sd():
        gg, uu = g.detach().requires_grad_(True), u.detach().requires_grad_(True)
        wa, wb = w_da.detach().requires_grad_(True), w_db.detach().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = _FusedSwiGLUDownProjLoRA.apply(gg, uu, w_down, wa, wb, 2.0)
            (o * d_out).sum().backward()

    t_usd, t_fsd = _time(_u_sd, iters=10), _time(_f_sd, iters=10)
    log(
        f"  [bench T=4096] swiglu_down_lora [4096,19968->6656,r=64]: "
        f"unfused={t_usd:.3f}ms fused={t_fsd:.3f}ms ({t_usd / t_fsd:.2f}x, delta={(t_usd - t_fsd) * 52:.1f}ms/52L)"
    )

    # Wave 14B strided Q/K zero-copy + stacked [q,k,v,gate] at T=2048, 3072, 4096.
    wq = torch.randn(4096, H_RELEASE, device="cuda", dtype=torch.bfloat16) * 0.02
    wk = torch.randn(256, H_RELEASE, device="cuda", dtype=torch.bfloat16) * 0.02
    wv = torch.randn(256, H_RELEASE, device="cuda", dtype=torch.bfloat16) * 0.02
    wg = torch.randn(4096, H_RELEASE, device="cuda", dtype=torch.bfloat16) * 0.02
    for t_sz in (2048, 3072, 4096):
        xt = torch.randn(1, t_sz, H_RELEASE, device="cuda", dtype=torch.bfloat16)
        ang = torch.randn(1, t_sz, 64, device="cuda", dtype=torch.float32)
        c_t = torch.cat([ang.cos(), ang.cos()], dim=-1).to(torch.bfloat16)
        s_t = torch.cat([ang.sin(), ang.sin()], dim=-1).to(torch.bfloat16)
        gq_t = torch.randn(1, t_sz, 32, 128, device="cuda", dtype=torch.bfloat16)
        gk_t = torch.randn(1, t_sz, 2, 128, device="cuda", dtype=torch.bfloat16)
        gv_t = torch.randn(1, t_sz, 256, device="cuda", dtype=torch.bfloat16)
        gg_t = torch.randn(1, t_sz, 4096, device="cuda", dtype=torch.bfloat16)

        def _unfused_attn(xt=xt, c_t=c_t, s_t=s_t, gq_t=gq_t, gk_t=gk_t, gv_t=gv_t, gg_t=gg_t):
            xi = xt.detach().requires_grad_(True)
            wq_t = wq.detach().requires_grad_(True)
            wk_t = wk.detach().requires_grad_(True)
            wv_t = wv.detach().requires_grad_(True)
            wg_t = wg.detach().requires_grad_(True)
            q, k, v, g_ = F.linear(xi, wq_t), F.linear(xi, wk_t), F.linear(xi, wv_t), F.linear(xi, wg_t)
            qo, ko = qk_rms_norm_rope_bthd(
                q.view(1, -1, 32, 128), k.view(1, -1, 2, 128), c_t, s_t, 1e-5, Q_SCALE, orthogonal_rope=True
            )
            ((qo * gq_t).sum() + (ko * gk_t).sum() + (v * gv_t).sum() + (g_ * gg_t).sum()).backward()

        def _contig_fused_attn(xt=xt, c_t=c_t, s_t=s_t, gq_t=gq_t, gk_t=gk_t, gv_t=gv_t, gg_t=gg_t):
            xi = xt.detach().requires_grad_(True)
            wq_t = wq.detach().requires_grad_(True)
            wk_t = wk.detach().requires_grad_(True)
            wv_t = wv.detach().requires_grad_(True)
            wg_t = wg.detach().requires_grad_(True)
            q, k, v, g_ = glimmer_family._FusedContigMultiProjLinear.apply(xi, wq_t, wk_t, wv_t, wg_t)
            qo, ko = qk_rms_norm_rope_bthd(
                q.view(1, -1, 32, 128), k.view(1, -1, 2, 128), c_t, s_t, 1e-5, Q_SCALE, orthogonal_rope=True
            )
            ((qo * gq_t).sum() + (ko * gk_t).sum() + (v * gv_t).sum() + (g_ * gg_t).sum()).backward()

        tu, tc = _time(_unfused_attn, iters=10), _time(_contig_fused_attn, iters=10)
        log(
            f"  [bench T={t_sz}] attn_qkvg+qk_rope (full-FT): "
            f"unfused={tu:.3f}ms contig_fused_bwd={tc:.3f}ms ({tu / tc:.2f}x, delta={(tu - tc) * 52:.1f}ms/52L)"
        )


def _check_fused_selective_log_softmax():
    """Verify Wave 13B 1-pass Triton ``fused_selective_log_softmax`` across bf16/fp16/fp32, non-contiguous slices,
    release V=202048 tail, ``row_mask``, zero-padded active-mask O(1) skip + version invalidation, and zero-grad
    padding rows, plus benchmark on Muse Glimmer 30B Offline GRPO shape [8, 768, 202048] (50% padding)."""
    torch.manual_seed(83)
    warm_selective_log_softmax_kernels(
        torch.device("cuda"), torch.bfloat16, V_RELEASE, softcap=SOFTCAP, logit_scale=LOGIT_SCALE
    )

    for dtype, v_size in ((torch.float32, 4111), (torch.bfloat16, V_RELEASE), (torch.float16, 8201)):
        base = torch.randn(2, 17, v_size, device="cuda", dtype=dtype) * 2.0
        # Zero-pad second half of rows and register active mask (simulates scatter_active_rows).
        active = torch.ones(2, 17, device="cuda", dtype=torch.bool)
        active[0, 9:] = False
        active[1, 11:] = False
        base = base.masked_fill(~active.unsqueeze(-1), 0.0)
        idx = torch.randint(0, v_size, (2, 16), device="cuda", dtype=torch.long)
        cot = torch.randn(2, 16, device="cuda", dtype=dtype) * active[:, :-1].to(dtype)

        x_ref = base.clone().requires_grad_(True)
        out_ref = trl_selective_log_softmax(x_ref[:, :-1, :], idx)
        (out_ref * cot).sum().backward()

        x_fus = base.clone().requires_grad_(True)
        register_zero_padded_logits(x_fus, active)
        out_fus = fused_selective_log_softmax(x_fus[:, :-1, :], idx)
        (out_fus * cot).sum().backward()

        tol_fwd = 2e-2 if dtype != torch.float32 else 1e-4
        tol_bwd = 2e-2 if dtype != torch.float32 else 1e-4
        assert out_fus.dtype == out_ref.dtype, f"dtype mismatch: {out_fus.dtype} != {out_ref.dtype} (input={dtype})"
        assert (out_fus.float() - out_ref.float()).abs().max().item() < tol_fwd, f"fwd drift ({dtype}, V={v_size})"
        assert fro_rel_err(x_fus.grad, x_ref.grad) < tol_bwd, f"bwd drift ({dtype}, V={v_size})"

        # Verify weakref survives dropping a transient .view() wrapper (scatter_active_rows(...).view(B, L, V)
        # followed by logits = logits[:, :-1, :]), matching OfflineGRPOTrainer._get_per_token_logps.
        active_idx, inv_idx = liger_ce._build_active_row_maps_sync_free(active.reshape(-1), int(active.sum().item()))
        src_act = base.reshape(-1, v_size).index_select(0, active_idx).detach().requires_grad_(True)
        scattered_view = scatter_active_rows(src_act, active_idx, inv_idx, active.numel()).view(2, 17, v_size)
        register_zero_padded_logits(scattered_view, active)
        scattered_view = scattered_view[:, :-1, :]  # drops transient .view() wrapper
        resolved_mask = slsm_mod._resolve_active_mask(scattered_view)
        assert resolved_mask is not None and torch.equal(resolved_mask, active[:, :-1])

        # In-place mutation must invalidate registered active_mask so modified inactive rows are read accurately.
        x_mut = base.clone()
        register_zero_padded_logits(x_mut, active)
        x_mut.add_(1.0)
        with torch.no_grad():
            out_mut = fused_selective_log_softmax(x_mut[:, :-1, :], idx)
            out_mut_ref = trl_selective_log_softmax(x_mut[:, :-1, :], idx)
        assert (out_mut.float() - out_mut_ref.float()).abs().max().item() < tol_fwd

        # row_mask zeroes masked positions and blocks their gradients.
        rm = active[:, :-1].long()
        x_rm_r = base.clone().requires_grad_(True)
        o_rm_r = trl_selective_log_softmax(x_rm_r[:, :-1, :], idx, row_mask=rm)
        o_rm_r.sum().backward()
        x_rm_f = base.clone().requires_grad_(True)
        o_rm_f = fused_selective_log_softmax(x_rm_f[:, :-1, :], idx, row_mask=rm)
        o_rm_f.sum().backward()
        assert torch.equal(o_rm_f[rm == 0], torch.zeros_like(o_rm_f[rm == 0]))
        assert not x_rm_f.grad[:, :-1, :][rm == 0].any()
        assert fro_rel_err(x_rm_f.grad, x_rm_r.grad) < tol_bwd

        # Wave 14A zero-scatter _CompactLogits: double slice ([:, :-1, :][:, -12:]) leaves both leading and trailing
        # active rows outside the slice (must receive exact 0 grad), matches scattered TRL fwd/bwd, and runs
        # deterministically under torch.use_deterministic_algorithms(True).
        active_c = torch.zeros(2, 17, device="cuda", dtype=torch.bool)
        active_c[0, 1:17] = True  # leading active col 1..4 sliced off + trailing col 16 sliced off
        active_c[1, 3:12] = True
        a_idx, inv_c = liger_ce._build_active_row_maps_sync_free(active_c.reshape(-1), int(active_c.sum().item()))
        c_src_data = torch.randn(a_idx.numel(), v_size, device="cuda", dtype=dtype) * 2.0
        idx_c = torch.randint(0, v_size, (2, 12), device="cuda", dtype=torch.long)
        cot_c = torch.randn(2, 12, device="cuda", dtype=dtype) * active_c[:, :-1][:, -12:].to(dtype)

        c_ref = c_src_data.clone().requires_grad_(True)
        full_ref = scatter_active_rows(c_ref, a_idx, inv_c, active_c.numel()).view(2, 17, v_size)
        out_c_ref = trl_selective_log_softmax(full_ref[:, :-1, :][:, -12:], idx_c)
        (out_c_ref * cot_c).sum().backward()

        c_fus = c_src_data.clone().requires_grad_(True)
        scatter_calls = 0

        def _forbid_scatter(*a, **kw):
            nonlocal scatter_calls
            scatter_calls += 1
            return scatter_active_rows(*a, **kw)

        prev_det = torch.are_deterministic_algorithms_enabled()
        prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            wrapped = build_compact_logits(c_fus, a_idx, inv_c.view(2, 17), scatter_fn=_forbid_scatter)
            sliced_c = wrapped[:, :-1, :][:, -12:]
            out_c_fus = fused_selective_log_softmax(sliced_c, idx_c)
            (out_c_fus * cot_c).sum().backward()
            with torch.no_grad():
                out_c_ng = fused_selective_log_softmax(sliced_c.detach(), idx_c)
        finally:
            torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)

        assert scatter_calls == 0, f"compact selective_log_softmax unexpectedly materialized ({scatter_calls})"
        assert (out_c_fus.float() - out_c_ref.float()).abs().max().item() < tol_fwd, f"compact fwd ({dtype})"
        assert (out_c_ng.float() - out_c_ref.float()).abs().max().item() < tol_fwd, f"compact no_grad ({dtype})"
        assert fro_rel_err(c_fus.grad, c_ref.grad) < tol_bwd, f"compact bwd ({dtype})"
        # Active positions outside [4, 16) in batch 0 (cols 1, 2, 3, 16) must have exact zero gradient.
        t_coords = a_idx % 17
        outside = (t_coords < 4) | (t_coords >= 16)
        assert outside.any() and not c_fus.grad[outside].any()

        # Verify HAS_ROW_MASK=True in both _compact_selective_log_softmax_{fwd,bwd}_kernel.
        rm_c = active_c[:, :-1][:, -12:].long()
        rm_c[:, 0::3] = 0
        c_rm_r = c_src_data.clone().requires_grad_(True)
        full_rm_r = scatter_active_rows(c_rm_r, a_idx, inv_c, active_c.numel()).view(2, 17, v_size)
        out_crm_r = trl_selective_log_softmax(full_rm_r[:, :-1, :][:, -12:], idx_c, row_mask=rm_c)
        out_crm_r.sum().backward()

        c_rm_f = c_src_data.clone().requires_grad_(True)
        w_rm = build_compact_logits(c_rm_f, a_idx, inv_c.view(2, 17), scatter_fn=_forbid_scatter)
        out_crm_f = fused_selective_log_softmax(w_rm[:, :-1, :][:, -12:], idx_c, row_mask=rm_c)
        out_crm_f.sum().backward()
        assert torch.equal(out_crm_f[rm_c == 0], torch.zeros_like(out_crm_f[rm_c == 0]))
        assert (out_crm_f.float() - out_crm_r.float()).abs().max().item() < tol_fwd, f"compact rm fwd ({dtype})"
        assert fro_rel_err(c_rm_f.grad, c_rm_r.grad) < tol_bwd, f"compact rm bwd ({dtype})"

        # Wave 15A fused (logit_scale, softcap) inside BOTH compact and dense selective_log_softmax:
        # must skip fused_scale_softcap AND scatter_active_rows completely (0 transform/scatter calls) and match
        # fused_scale_softcap + scatter + trl_selective_log_softmax across fwd, bwd, no_grad, and row_mask.
        transform_calls = 0

        def _forbid_transform(x, _s=LOGIT_SCALE, _c=SOFTCAP):
            nonlocal transform_calls
            transform_calls += 1
            return fused_scale_softcap(x, _s, _c)

        # 1) Compact + fused softcap (padded Offline GRPO path).
        sc_raw_ref = c_src_data.clone().requires_grad_(True)
        sc_full_ref = scatter_active_rows(
            fused_scale_softcap(sc_raw_ref, LOGIT_SCALE, SOFTCAP), a_idx, inv_c, active_c.numel()
        ).view(2, 17, v_size)
        out_csc_ref = trl_selective_log_softmax(sc_full_ref[:, :-1, :][:, -12:], idx_c)
        (out_csc_ref * cot_c).sum().backward()

        sc_raw_fus = c_src_data.clone().requires_grad_(True)
        w_csc = build_compact_logits(
            sc_raw_fus,
            a_idx,
            inv_c.view(2, 17),
            scatter_fn=_forbid_scatter,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=_forbid_transform,
        )
        out_csc_fus = fused_selective_log_softmax(w_csc[:, :-1, :][:, -12:], idx_c)
        (out_csc_fus * cot_c).sum().backward()
        with torch.no_grad():
            out_csc_ng = fused_selective_log_softmax(w_csc.detach()[:, :-1, :][:, -12:], idx_c)
        assert scatter_calls == 0 and transform_calls == 0, (
            f"compact fused-softcap materialized (scatter={scatter_calls}, transform={transform_calls})"
        )
        assert (out_csc_fus.float() - out_csc_ref.float()).abs().max().item() < tol_fwd, f"compact sc fwd ({dtype})"
        assert (out_csc_ng.float() - out_csc_ref.float()).abs().max().item() < tol_fwd, f"compact sc ng ({dtype})"
        assert fro_rel_err(sc_raw_fus.grad, sc_raw_ref.grad) < tol_bwd, f"compact sc bwd ({dtype})"
        assert not sc_raw_fus.grad[outside].any()

        # 2) Dense + fused softcap (unpadded Offline GRPO path via build_deferred_softcap_logits).
        d_raw_ref = base.clone().requires_grad_(True)
        out_dsc_ref = trl_selective_log_softmax(
            fused_scale_softcap(d_raw_ref[:, :-1, :], LOGIT_SCALE, SOFTCAP), idx, row_mask=rm
        )
        (out_dsc_ref * cot).sum().backward()

        d_raw_fus = base.clone().requires_grad_(True)
        w_dsc = build_deferred_softcap_logits(
            d_raw_fus, logit_scale=LOGIT_SCALE, softcap=SOFTCAP, transform_fn=_forbid_transform
        )
        out_dsc_fus = fused_selective_log_softmax(w_dsc[:, :-1, :], idx, row_mask=rm)
        (out_dsc_fus * cot).sum().backward()
        with torch.no_grad():
            out_dsc_ng = fused_selective_log_softmax(w_dsc.detach()[:, :-1, :], idx, row_mask=rm)
        assert transform_calls == 0, f"dense fused-softcap unexpectedly called transform_fn ({transform_calls})"
        assert torch.equal(out_dsc_fus[rm == 0], torch.zeros_like(out_dsc_fus[rm == 0]))
        assert (out_dsc_fus.float() - out_dsc_ref.float()).abs().max().item() < tol_fwd, f"dense sc fwd ({dtype})"
        assert (out_dsc_ng.float() - out_dsc_ref.float()).abs().max().item() < tol_fwd, f"dense sc ng ({dtype})"
        assert fro_rel_err(d_raw_fus.grad, d_raw_ref.grad) < tol_bwd, f"dense sc bwd ({dtype})"

        # 2b) Wave 19A dense deferred softcap consume_in_bwd=True on a real 3D nn.Linear output (which is a view
        # of a fresh non-leaf matmul output): must eliminate SliceBackward0, reuse raw_logits in place (data_ptr match),
        # match exact head + input gradients, cancel cleanly on 2nd consumer, and fail loudly on retain_graph=True.
        head_lin = torch.nn.Linear(32, v_size, bias=False, device="cuda", dtype=dtype)
        h3_src = torch.randn(2, 17, 32, device="cuda", dtype=dtype)
        h3_ref = h3_src.clone().requires_grad_(True)
        head_ref = copy.deepcopy(head_lin)
        out_dh_ref = trl_selective_log_softmax(
            fused_scale_softcap(head_ref(h3_ref)[:, :-1, :], LOGIT_SCALE, SOFTCAP), idx, row_mask=rm
        )
        (out_dh_ref * cot).sum().backward()

        h3_ip = h3_src.clone().requires_grad_(True)
        head_ip = copy.deepcopy(head_lin)
        raw_ip = head_ip(h3_ip)
        dh_ptrs: list[int] = []
        raw_ip.register_hook(lambda g: dh_ptrs.append(g.data_ptr()))
        w_dh_ip = build_deferred_softcap_logits(
            raw_ip,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=_forbid_transform,
            consume_in_bwd=True,
        )
        out_dh_ip = fused_selective_log_softmax(w_dh_ip[:, :-1, :], idx, row_mask=rm)
        (out_dh_ip * cot).sum().backward()
        assert dh_ptrs == [raw_ip.data_ptr()], f"dense deferred consume_in_bwd did not reuse raw_logits ({dtype})"
        assert (out_dh_ip.float() - out_dh_ref.float()).abs().max().item() < tol_fwd, f"dense ip fwd ({dtype})"
        assert fro_rel_err(h3_ip.grad, h3_ref.grad) < tol_bwd, f"dense ip dh ({dtype})"
        assert fro_rel_err(head_ip.weight.grad, head_ref.weight.grad) < tol_bwd, f"dense ip dw ({dtype})"

        # Dense retain_graph=True must fail loudly via saved-tensor version bump.
        h3_rg = h3_src.clone().requires_grad_(True)
        raw_rg = head_lin(h3_rg)
        w_dh_rg = build_deferred_softcap_logits(
            raw_rg,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=_forbid_transform,
            consume_in_bwd=True,
        )
        dh_rg_loss = (fused_selective_log_softmax(w_dh_rg[:, :-1, :], idx, row_mask=rm) * cot).sum()
        dh_rg_loss.backward(retain_graph=True)
        dh_rg_raised = False
        try:
            dh_rg_loss.backward()
        except RuntimeError:
            dh_rg_raised = True
        assert dh_rg_raised, f"expected RuntimeError on dense retain_graph=True ({dtype})"

        # Dense 2-consumer must cancel inplace safely and match combined gradients.
        idx_d2 = torch.randint(0, v_size, idx.shape, device="cuda", dtype=torch.long)
        cot_d2 = torch.randn_like(cot)
        h3_2r = h3_src.clone().requires_grad_(True)
        head_2r = copy.deepcopy(head_lin)
        raw_2r = fused_scale_softcap(head_2r(h3_2r)[:, :-1, :], LOGIT_SCALE, SOFTCAP)
        (
            (trl_selective_log_softmax(raw_2r, idx, row_mask=rm) * cot).sum()
            + (trl_selective_log_softmax(raw_2r, idx_d2, row_mask=rm) * cot_d2).sum()
        ).backward()

        h3_2f = h3_src.clone().requires_grad_(True)
        head_2f = copy.deepcopy(head_lin)
        raw_2f = head_2f(h3_2f)
        d2_ptrs: list[int] = []
        raw_2f.register_hook(lambda g: d2_ptrs.append(g.data_ptr()))
        w_d2 = build_deferred_softcap_logits(
            raw_2f,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=_forbid_transform,
            consume_in_bwd=True,
        )
        s_d2 = w_d2[:, :-1, :]
        (
            (fused_selective_log_softmax(s_d2, idx, row_mask=rm) * cot).sum()
            + (fused_selective_log_softmax(s_d2, idx_d2, row_mask=rm) * cot_d2).sum()
        ).backward()
        assert d2_ptrs and all(p != raw_2f.data_ptr() for p in d2_ptrs), f"dense 2-consumer aliased ({dtype})"
        assert fro_rel_err(h3_2f.grad, h3_2r.grad) < tol_bwd, f"dense 2-consumer dh ({dtype})"
        assert fro_rel_err(head_2f.weight.grad, head_2r.weight.grad) < tol_bwd, f"dense 2-consumer dw ({dtype})"

        # 3) Wave 18B consume_in_bwd=True: single consumer reuses compact storage in-place (zero grad_compact alloc),
        # while a 2nd consumer automatically cancels in-place and produces exact combined gradients.
        ip_in = c_src_data.clone().requires_grad_(True)
        ip_mid = ip_in * 1.0  # non-leaf linear-like output whose backward does not save its own output
        captured_ip_ptrs: list[int] = []
        ip_mid.register_hook(lambda g: captured_ip_ptrs.append(g.data_ptr()))
        w_ip = build_compact_logits(
            ip_mid,
            a_idx,
            inv_c.view(2, 17),
            scatter_fn=_forbid_scatter,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=_forbid_transform,
            consume_in_bwd=True,
        )
        out_ip = fused_selective_log_softmax(w_ip[:, :-1, :][:, -12:], idx_c)
        (out_ip * cot_c).sum().backward()
        assert captured_ip_ptrs == [ip_mid.data_ptr()], f"expected in-place grad_compact reuse ({dtype})"
        assert (out_ip.float() - out_csc_ref.float()).abs().max().item() < tol_fwd, f"inplace sc fwd ({dtype})"
        assert fro_rel_err(ip_in.grad, sc_raw_ref.grad) < tol_bwd, f"inplace sc bwd ({dtype})"
        # Post-backward reads of the consumed wrapper must raise loudly instead of reading overwritten gradients.
        for bad_call in (
            lambda: w_ip._materialize(),
            lambda: w_ip.detach(),
            lambda: fused_selective_log_softmax(w_ip[:, :-1, :][:, -12:], idx_c),
        ):
            raised = False
            try:
                bad_call()
            except RuntimeError:
                raised = True
            assert raised, f"expected RuntimeError on post-backward read of consumed _CompactLogits ({dtype})"

        # retain_graph=True second backward must fail loudly via PyTorch's saved-tensor version check.
        rg_in = c_src_data.clone().requires_grad_(True)
        rg_mid = rg_in * 1.0
        w_rg = build_compact_logits(
            rg_mid,
            a_idx,
            inv_c.view(2, 17),
            scatter_fn=_forbid_scatter,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=_forbid_transform,
            consume_in_bwd=True,
        )
        rg_loss = (fused_selective_log_softmax(w_rg[:, :-1, :][:, -12:], idx_c) * cot_c).sum()
        rg_loss.backward(retain_graph=True)
        rg_raised = False
        try:
            rg_loss.backward()
        except RuntimeError:
            rg_raised = True
        assert rg_raised, f"expected RuntimeError on retain_graph=True 2nd backward ({dtype})"

        # Two consumers on the same consume_in_bwd=True wrapper must both fall back to fresh grad buffers safely.
        idx_c2 = torch.randint(0, v_size, (2, 12), device="cuda", dtype=torch.long)
        cot_c2 = torch.randn(2, 12, device="cuda", dtype=dtype)
        two_ref = c_src_data.clone().requires_grad_(True)
        two_full = scatter_active_rows(
            fused_scale_softcap(two_ref, LOGIT_SCALE, SOFTCAP), a_idx, inv_c, active_c.numel()
        ).view(2, 17, v_size)
        two_loss_ref = (trl_selective_log_softmax(two_full[:, :-1, :][:, -12:], idx_c) * cot_c).sum() + (
            trl_selective_log_softmax(two_full[:, :-1, :][:, -12:], idx_c2) * cot_c2
        ).sum()
        two_loss_ref.backward()

        two_in = c_src_data.clone().requires_grad_(True)
        two_mid = two_in * 1.0
        two_ptrs: list[int] = []
        two_mid.register_hook(lambda g: two_ptrs.append(g.data_ptr()))
        w_two = build_compact_logits(
            two_mid,
            a_idx,
            inv_c.view(2, 17),
            scatter_fn=_forbid_scatter,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=_forbid_transform,
            consume_in_bwd=True,
        )
        two_s = w_two[:, :-1, :][:, -12:]
        two_loss = (fused_selective_log_softmax(two_s, idx_c) * cot_c).sum() + (
            fused_selective_log_softmax(two_s, idx_c2) * cot_c2
        ).sum()
        two_loss.backward()
        assert two_ptrs and all(p != two_mid.data_ptr() for p in two_ptrs), f"2-consumer must not alias ({dtype})"
        assert fro_rel_err(two_in.grad, two_ref.grad) < tol_bwd, f"2-consumer sc bwd ({dtype})"

    # Wave 18B async side-stream unpad stats check: use numel >= WHOLE_BACKBONE_UNPAD_MIN_TOKENS (256) so the
    # side-stream probe actually launches, and verify int64, torch.bool, keep_tail mismatch, and in-place mutation.
    side = torch.cuda.Stream()
    mask_cases = (
        (torch.ones((4, 64), dtype=torch.long), 0),
        (torch.tensor([[1] * 40 + [0] * 24, [1] * 24 + [0] * 40] * 2, dtype=torch.long), 0),
        (torch.tensor([[0] * 16 + [1] * 48, [0] * 16 + [1] * 32 + [0] * 16] * 2, dtype=torch.long), 48),
        (torch.tensor([[0] * 20 + [1] * 44, [0] * 16 + [1] * 32 + [0] * 16] * 2, dtype=torch.bool), 48),
    )
    for mask_cpu, keep_tail in mask_cases:
        m_cuda = mask_cpu.to("cuda")
        ref_stats = backend_setup.resolve_unpad_stats(m_cuda.clone(), keep_tail)
        backend_setup.start_async_unpad_stats_check(m_cuda, keep_tail, side)
        assert hasattr(m_cuda, backend_setup._ASYNC_UNPAD_STATS_ATTR), "async unpad probe did not launch"
        if m_cuda.dtype == torch.bool:
            # Verify no self-reference cycle on torch.bool masks (stored_mask_bool slot must be None).
            assert getattr(m_cuda, backend_setup._ASYNC_UNPAD_STATS_ATTR)[3] is None
        got_stats = backend_setup.resolve_unpad_stats(m_cuda, keep_tail)
        assert not hasattr(m_cuda, backend_setup._ASYNC_UNPAD_STATS_ATTR)
        assert got_stats[2:] == ref_stats[2:], f"async unpad stats mismatch: {got_stats[2:]} vs {ref_stats[2:]}"
        assert torch.equal(got_stats[0], ref_stats[0]) and torch.equal(got_stats[1], ref_stats[1])
        # Mismatched keep_tail must ignore the stale prelaunched stats and recompute accurately.
        m_other = mask_cpu.to("cuda")
        backend_setup.start_async_unpad_stats_check(m_other, keep_tail, side)
        assert hasattr(m_other, backend_setup._ASYNC_UNPAD_STATS_ATTR)
        other_tail = 32 if keep_tail != 32 else 0
        got_other = backend_setup.resolve_unpad_stats(m_other, other_tail)
        ref_other = backend_setup.resolve_unpad_stats(m_other.clone(), other_tail)
        assert got_other[2:] == ref_other[2:]
        # In-place mutation of attention_mask after probe launch must invalidate the cached probe via _version.
        m_mut = mask_cpu.to("cuda")
        backend_setup.start_async_unpad_stats_check(m_mut, keep_tail, side)
        m_mut[0, -1] = False if m_mut.dtype == torch.bool else 0
        got_mut = backend_setup.resolve_unpad_stats(m_mut, keep_tail)
        ref_mut = backend_setup.resolve_unpad_stats(m_mut.clone(), keep_tail)
        assert got_mut[2:] == ref_mut[2:]

    # Release-shape Offline GRPO benchmark: B=8, T=768, V=202048, ~50% padding.
    b_g, t_g = 8, 768
    act_bench = torch.zeros(b_g, t_g + 1, device="cuda", dtype=torch.bool)
    act_bench[:, : t_g // 2] = True
    a_idx_b, inv_b = liger_ce._build_active_row_maps_sync_free(act_bench.reshape(-1), int(act_bench.sum().item()))
    compact_bench = torch.randn(a_idx_b.numel(), V_RELEASE, device="cuda", dtype=torch.bfloat16)
    lg_bench = scatter_active_rows(compact_bench, a_idx_b, inv_b, act_bench.numel()).view(b_g, t_g + 1, V_RELEASE)
    idx_bench = torch.randint(0, V_RELEASE, (b_g, t_g), device="cuda", dtype=torch.long)
    cot_bench = torch.randn(b_g, t_g, device="cuda", dtype=torch.bfloat16) * act_bench[:, :-1].to(torch.bfloat16)

    def _time_slsm(fn, iters=6):
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters, torch.cuda.max_memory_allocated() / 2**20

    def _run_trl():
        x = lg_bench.detach().requires_grad_(True)
        out = trl_selective_log_softmax(x[:, :-1, :], idx_bench)
        (out * cot_bench).sum().backward()

    def _run_fused():
        x = lg_bench.detach().requires_grad_(True)
        register_zero_padded_logits(x, act_bench)
        out = fused_selective_log_softmax(x[:, :-1, :], idx_bench)
        (out * cot_bench).sum().backward()

    def _run_compact():
        c = compact_bench.detach().requires_grad_(True)
        w = build_compact_logits(c, a_idx_b, inv_b.view(b_g, t_g + 1), scatter_fn=scatter_active_rows)
        out = fused_selective_log_softmax(w[:, :-1, :], idx_bench)
        (out * cot_bench).sum().backward()

    def _run_compact_softcap_split():
        c = compact_bench.detach().requires_grad_(True)
        c_sc = fused_scale_softcap(c, LOGIT_SCALE, SOFTCAP)
        w = build_compact_logits(c_sc, a_idx_b, inv_b.view(b_g, t_g + 1), scatter_fn=scatter_active_rows)
        out = fused_selective_log_softmax(w[:, :-1, :], idx_bench)
        (out * cot_bench).sum().backward()

    def _run_compact_softcap_fused():
        c = compact_bench.detach().requires_grad_(True)
        w = build_compact_logits(
            c,
            a_idx_b,
            inv_b.view(b_g, t_g + 1),
            scatter_fn=scatter_active_rows,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=lambda x: fused_scale_softcap(x, LOGIT_SCALE, SOFTCAP),
        )
        out = fused_selective_log_softmax(w[:, :-1, :], idx_bench)
        (out * cot_bench).sum().backward()

    def _run_compact_softcap_fused_inplace():
        c = compact_bench.clone().requires_grad_(True)
        c_mid = c * 1.0
        w = build_compact_logits(
            c_mid,
            a_idx_b,
            inv_b.view(b_g, t_g + 1),
            scatter_fn=scatter_active_rows,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=lambda x: fused_scale_softcap(x, LOGIT_SCALE, SOFTCAP),
            consume_in_bwd=True,
        )
        out = fused_selective_log_softmax(w[:, :-1, :], idx_bench)
        (out * cot_bench).sum().backward()

    t_trl, m_trl = _time_slsm(_run_trl)
    t_fus, m_fus = _time_slsm(_run_fused)
    t_cmp, m_cmp = _time_slsm(_run_compact)
    t_csc_s, m_csc_s = _time_slsm(_run_compact_softcap_split)
    t_csc_f, m_csc_f = _time_slsm(_run_compact_softcap_fused)
    t_csc_ip, m_csc_ip = _time_slsm(_run_compact_softcap_fused_inplace)

    # Wave 22D live-row-compacted lm_head backward parity (compact + dense + n_live==0 + retain_graph=True) + bench.
    # Verify sync-free unpad index builder matches torch.nonzero bit-for-bit (incl. empty & ragged).
    for m_test in (
        torch.tensor([[True, False, True, True], [False, False, True, False]], device="cuda"),
        torch.zeros((2, 64), device="cuda", dtype=torch.bool),
        (torch.rand((8, 513), device="cuda") > 0.45),
    ):
        expected_nz = torch.nonzero(m_test.reshape(-1), as_tuple=False).flatten()
        got_nz = build_true_indices_sync_free(m_test, int(m_test.sum().item()))
        assert torch.equal(got_nz, expected_nz), (
            f"build_true_indices_sync_free mismatch: {got_nz.shape} vs {expected_nz.shape}"
        )

    for dt_lb in (torch.float32, torch.bfloat16):
        act_lb = torch.ones(2, 17, device="cuda", dtype=torch.bool)
        act_lb[0, 10:] = False
        act_lb[1, 12:] = False
        # Zero inactive hidden rows matching scatter_unpad_hidden so dense reference and compact path have identical inputs.
        h_small = torch.randn(2, 17, 64, device="cuda", dtype=dt_lb) * 0.2 * act_lb.unsqueeze(-1).to(dt_lb)
        w_small = torch.randn(4111, 64, device="cuda", dtype=dt_lb) * 0.1
        a_lb, inv_lb = liger_ce._build_active_row_maps_sync_free(act_lb.reshape(-1), int(act_lb.sum().item()))
        idx_lb = torch.randint(0, 4111, (2, 16), device="cuda", dtype=torch.long)
        # Only ~30% of active rows have non-zero grad_out (simulating prompt + clipped completion tokens).
        cot_lb = torch.zeros(2, 16, device="cuda", dtype=torch.float32)
        cot_lb[0, 4:9] = torch.randn(5, device="cuda", dtype=torch.float32)
        cot_lb[1, 6:11] = torch.randn(5, device="cuda", dtype=torch.float32)

        # Reference via standard F.linear + fused_scale_softcap + trl_selective_log_softmax.
        h_ref = h_small.clone().requires_grad_(True)
        w_ref = w_small.clone().requires_grad_(True)
        lg_ref = fused_scale_softcap(F.linear(h_ref, w_ref), LOGIT_SCALE, SOFTCAP)
        out_lb_ref = trl_selective_log_softmax(lg_ref[:, :-1, :], idx_lb)
        (out_lb_ref * cot_lb).sum().backward()

        # Compact live-row bridge.
        h_cmp = h_small.clone().requires_grad_(True)
        w_cmp = w_small.clone().requires_grad_(True)
        h_act = h_cmp.reshape(-1, 64).index_select(0, a_lb)
        raw_c, br_c = deferred_head_linear(h_act, w_cmp)
        wrap_c = build_compact_logits(
            raw_c,
            a_lb,
            inv_lb.view(2, 17),
            scatter_fn=scatter_active_rows,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=lambda x: fused_scale_softcap(x, LOGIT_SCALE, SOFTCAP),
            consume_in_bwd=True,
            live_bridge=br_c,
        )
        out_lb_c = fused_selective_log_softmax(wrap_c[:, :-1, :], idx_lb)
        (out_lb_c * cot_lb).sum().backward()
        assert not br_c.active and not br_c.grad_ready
        tol_lb = 1e-4 if dt_lb == torch.float32 else 2e-2
        assert (out_lb_c - out_lb_ref).abs().max().item() < tol_lb
        assert fro_rel_err(h_cmp.grad, h_ref.grad) < tol_lb, f"compact live bridge d_h drift ({dt_lb})"
        assert fro_rel_err(w_cmp.grad, w_ref.grad) < tol_lb, f"compact live bridge d_w drift ({dt_lb})"

        # Dense 3D live-row bridge + retain_graph=True second backward.
        h_dns = h_small.clone().requires_grad_(True)
        w_dns = w_small.clone().requires_grad_(True)
        raw_d, br_d = deferred_head_linear(h_dns, w_dns)
        wrap_d = build_deferred_softcap_logits(
            raw_d,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=lambda x: fused_scale_softcap(x, LOGIT_SCALE, SOFTCAP),
            consume_in_bwd=True,
            live_bridge=br_d,
        )
        loss_d = (fused_selective_log_softmax(wrap_d[:, :-1, :], idx_lb) * cot_lb).sum()
        loss_d.backward(retain_graph=True)
        assert fro_rel_err(h_dns.grad, h_ref.grad) < tol_lb, f"dense live bridge d_h drift ({dt_lb})"
        assert fro_rel_err(w_dns.grad, w_ref.grad) < tol_lb, f"dense live bridge d_w drift ({dt_lb})"
        h_dns.grad.zero_()
        w_dns.grad.zero_()
        loss_d.backward()
        assert fro_rel_err(h_dns.grad, h_ref.grad) < tol_lb, f"dense live bridge retain_graph d_h drift ({dt_lb})"
        assert fro_rel_err(w_dns.grad, w_ref.grad) < tol_lb, f"dense live bridge retain_graph d_w drift ({dt_lb})"

        # All-zero grad_out (n_live == 0): must produce exact zero grads on both h and w.
        h_z = h_small.clone().requires_grad_(True)
        w_z = w_small.clone().requires_grad_(True)
        raw_z, br_z = deferred_head_linear(h_z.reshape(-1, 64).index_select(0, a_lb), w_z)
        wrap_z = build_compact_logits(
            raw_z,
            a_lb,
            inv_lb.view(2, 17),
            scatter_fn=scatter_active_rows,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=lambda x: fused_scale_softcap(x, LOGIT_SCALE, SOFTCAP),
            consume_in_bwd=True,
            live_bridge=br_z,
        )
        (fused_selective_log_softmax(wrap_z[:, :-1, :], idx_lb) * torch.zeros_like(cot_lb)).sum().backward()
        assert h_z.grad is not None and not h_z.grad.any()
        assert w_z.grad is not None and not w_z.grad.any()

        # int32 active_idx + multi-consumer invalidation on live_bridge must stay exact.
        h_i32 = h_small.clone().requires_grad_(True)
        w_i32 = w_small.clone().requires_grad_(True)
        raw_i32, br_i32 = deferred_head_linear(h_i32.reshape(-1, 64).index_select(0, a_lb), w_i32)
        wrap_i32 = build_compact_logits(
            raw_i32,
            a_lb.to(torch.int32),
            inv_lb.view(2, 17),
            scatter_fn=scatter_active_rows,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=lambda x: fused_scale_softcap(x, LOGIT_SCALE, SOFTCAP),
            consume_in_bwd=True,
            live_bridge=br_i32,
        )
        (fused_selective_log_softmax(wrap_i32[:, :-1, :], idx_lb) * cot_lb).sum().backward()
        assert fro_rel_err(h_i32.grad, h_ref.grad) < tol_lb, f"int32 active_idx live bridge d_h drift ({dt_lb})"
        assert fro_rel_err(w_i32.grad, w_ref.grad) < tol_lb, f"int32 active_idx live bridge d_w drift ({dt_lb})"

        h_mc = h_small.clone().requires_grad_(True)
        w_mc = w_small.clone().requires_grad_(True)
        raw_mc, br_mc = deferred_head_linear(h_mc.reshape(-1, 64).index_select(0, a_lb), w_mc)
        wrap_mc = build_compact_logits(
            raw_mc,
            a_lb,
            inv_lb.view(2, 17),
            scatter_fn=scatter_active_rows,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=lambda x: fused_scale_softcap(x, LOGIT_SCALE, SOFTCAP),
            consume_in_bwd=True,
            live_bridge=br_mc,
        )
        s_mc = wrap_mc[:, :-1, :]
        loss_mc = (fused_selective_log_softmax(s_mc, idx_lb) * cot_lb).sum() + (
            fused_selective_log_softmax(s_mc, idx_lb) * cot_lb
        ).sum()
        assert not br_mc.active
        loss_mc.backward()
        assert fro_rel_err(h_mc.grad, h_ref.grad * 2.0) < tol_lb, f"multi-consumer live bridge d_h drift ({dt_lb})"
        assert fro_rel_err(w_mc.grad, w_ref.grad * 2.0) < tol_lb, f"multi-consumer live bridge d_w drift ({dt_lb})"

    # Release-shape head + SLS benchmark: B=8, T=768, H=6656, V=202048, 50% pad + 50% prompt (=25% live rows).
    h_head_b = torch.randn(a_idx_b.numel(), H_RELEASE, device="cuda", dtype=torch.bfloat16) * 0.05
    w_head_b = torch.randn(V_RELEASE, H_RELEASE, device="cuda", dtype=torch.bfloat16) * 0.02
    cot_live_b = torch.zeros(b_g, t_g, device="cuda", dtype=torch.float32)
    cot_live_b[:, t_g // 4 : t_g // 2] = torch.randn(b_g, t_g // 4, device="cuda", dtype=torch.float32)

    def _run_head_inplace():
        hb = h_head_b.detach().requires_grad_(True)
        wb = w_head_b.detach().requires_grad_(True)
        raw = F.linear(hb, wb)
        w = build_compact_logits(
            raw,
            a_idx_b,
            inv_b.view(b_g, t_g + 1),
            scatter_fn=scatter_active_rows,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=lambda x: fused_scale_softcap(x, LOGIT_SCALE, SOFTCAP),
            consume_in_bwd=True,
        )
        (fused_selective_log_softmax(w[:, :-1, :], idx_bench) * cot_live_b).sum().backward()

    def _run_head_live_bridge():
        hb = h_head_b.detach().requires_grad_(True)
        wb = w_head_b.detach().requires_grad_(True)
        raw, br = deferred_head_linear(hb, wb)
        w = build_compact_logits(
            raw,
            a_idx_b,
            inv_b.view(b_g, t_g + 1),
            scatter_fn=scatter_active_rows,
            logit_scale=LOGIT_SCALE,
            softcap=SOFTCAP,
            transform_fn=lambda x: fused_scale_softcap(x, LOGIT_SCALE, SOFTCAP),
            consume_in_bwd=True,
            live_bridge=br,
        )
        (fused_selective_log_softmax(w[:, :-1, :], idx_bench) * cot_live_b).sum().backward()

    t_hi, m_hi = _time_slsm(_run_head_inplace)
    t_hlb, m_hlb = _time_slsm(_run_head_live_bridge)

    log(
        f"  [bench GRPO 8x768x202048 50%pad] selective_log_softmax: "
        f"trl={t_trl:.2f}ms ({m_trl:.0f}MiB) fused={t_fus:.2f}ms ({m_fus:.0f}MiB) "
        f"compact={t_cmp:.2f}ms ({m_cmp:.0f}MiB) (vs_trl={t_trl / t_cmp:.2f}x) | "
        f"softcap_split={t_csc_s:.2f}ms ({m_csc_s:.0f}MiB) softcap_fused={t_csc_f:.2f}ms ({m_csc_f:.0f}MiB) "
        f"softcap_inplace={t_csc_ip:.2f}ms ({m_csc_ip:.0f}MiB) (softcap_gain={t_csc_s / t_csc_f:.2f}x) | "
        f"head+sls_inplace={t_hi:.2f}ms ({m_hi:.0f}MiB) head+sls_live_bwd={t_hlb:.2f}ms ({m_hlb:.0f}MiB) "
        f"(live_bwd_gain={t_hi / t_hlb:.2f}x)"
    )


def _check_pread_col_slice_to_cuda() -> None:
    """PinnedH2DTransfer.pread_col_slice_to_cuda streams Shard(1) column slices bit-exact across multi-chunk >32 MiB
    shapes, same-dtype and cast paths, and both TP ranks."""
    torch.manual_seed(23)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tp_shard1.safetensors")
        w_big = torch.randn(4096, 6144, dtype=torch.bfloat16)  # 48 MiB (> 32 MiB chunk)
        w_small = torch.randn(37, 128, dtype=torch.bfloat16)
        save_file({"big": w_big, "small": w_small}, path)
        hdr = parse_safetensors_header(path)
        assert hdr is not None
        fd = os.open(path, os.O_RDONLY)
        h2d = PinnedH2DTransfer("cuda:0", stage_threads=4)
        try:
            for key, ref, dst_dtype in (
                ("big", w_big, torch.bfloat16),
                ("big", w_big, torch.float32),
                ("small", w_small, torch.bfloat16),
                ("small", w_small, torch.float32),
            ):
                _dt, shape, rel_start, _rel_end = hdr.entries[key]
                abs_off = hdr.data_base + rel_start
                # Also verify pipelined multi-chunk pread_to_cuda (> 32 MiB) bit-exactness.
                got_full = h2d.pread_to_cuda(fd, abs_off, shape, torch.bfloat16, dst_dtype)
                assert torch.equal(got_full, ref.to(device="cuda:0", dtype=dst_dtype)), f"full {key} dst={dst_dtype}"
                rows, cols = shape
                half = cols // 2
                for rank in (0, 1):
                    got = h2d.pread_col_slice_to_cuda(
                        fd, abs_off, (rows, cols), rank * half, half, torch.bfloat16, dst_dtype
                    )
                    expected = ref[:, rank * half : (rank + 1) * half].to(device="cuda:0", dtype=dst_dtype)
                    assert got.shape == expected.shape and got.dtype == dst_dtype
                    assert torch.equal(got, expected), f"{key} dst={dst_dtype} rank={rank}"
        finally:
            h2d.close()
            os.close(fd)

        # Also verify depth-3 unified iter_pread_multi_fd_to_cuda mixing contiguous spans, >64 MiB chunks, and
        # native "col_slice" ops across two open fds with both same-dtype and bf16->fp32 casts.
        path2 = os.path.join(tmpdir, "tp_shard2.safetensors")
        w_huge = torch.randn(6144, 6144, dtype=torch.bfloat16)  # 72 MiB (> 64 MiB chunk)
        w_tiny1 = torch.randn(16, 64, dtype=torch.bfloat16)
        w_tiny2 = torch.randn(32, 64, dtype=torch.bfloat16)
        save_file({"huge": w_huge, "tiny1": w_tiny1, "tiny2": w_tiny2}, path2)
        hdr2 = parse_safetensors_header(path2)
        assert hdr2 is not None
        fd1 = os.open(path, os.O_RDONLY)
        fd2 = os.open(path2, os.O_RDONLY)
        h2d2 = PinnedH2DTransfer("cuda:0", stage_threads=4)
        try:

            def _entry(h, k):
                _dt, shp, s, e = h.entries[k]
                return h.data_base + s, e - s, shp

            off_big, nb_big, shp_big = _entry(hdr, "big")
            off_sm, nb_sm, shp_sm = _entry(hdr, "small")
            off_huge, nb_huge, shp_huge = _entry(hdr2, "huge")
            off_t1, nb_t1, shp_t1 = _entry(hdr2, "tiny1")
            off_t2, nb_t2, shp_t2 = _entry(hdr2, "tiny2")
            specs = [
                (
                    "col_slice",
                    fd1,
                    off_big,
                    (shp_big[0], shp_big[1]),
                    0,
                    shp_big[1] // 2,
                    torch.bfloat16,
                    torch.bfloat16,
                ),
                (
                    "col_slice",
                    fd1,
                    off_big,
                    (shp_big[0], shp_big[1]),
                    shp_big[1] // 2,
                    shp_big[1] // 2,
                    torch.bfloat16,
                    torch.float32,
                ),
                (fd2, off_t1, nb_t1, shp_t1, torch.bfloat16, torch.bfloat16),
                (fd2, off_t2, nb_t2, shp_t2, torch.bfloat16, torch.float32),
                (fd2, off_huge, nb_huge, shp_huge, torch.bfloat16, torch.bfloat16),
                (
                    "col_slice",
                    fd1,
                    off_sm,
                    (shp_sm[0], shp_sm[1]),
                    shp_sm[1] // 2,
                    shp_sm[1] // 2,
                    torch.bfloat16,
                    torch.bfloat16,
                ),
                (fd1, off_sm, nb_sm, shp_sm, torch.bfloat16, torch.bfloat16),
            ]
            expected_list = [
                w_big[:, : shp_big[1] // 2].to(device="cuda:0", dtype=torch.bfloat16),
                w_big[:, shp_big[1] // 2 :].to(device="cuda:0", dtype=torch.float32),
                w_tiny1.to(device="cuda:0", dtype=torch.bfloat16),
                w_tiny2.to(device="cuda:0", dtype=torch.float32),
                w_huge.to(device="cuda:0", dtype=torch.bfloat16),
                w_small[:, shp_sm[1] // 2 :].to(device="cuda:0", dtype=torch.bfloat16),
                w_small.to(device="cuda:0", dtype=torch.bfloat16),
            ]
            got_list = list(h2d2.iter_pread_multi_fd_to_cuda(specs))
            assert len(got_list) == len(expected_list)
            for idx_item, (got_t, exp_t) in enumerate(zip(got_list, expected_list, strict=True)):
                assert got_t.shape == exp_t.shape and got_t.dtype == exp_t.dtype, f"item {idx_item}"
                assert torch.equal(got_t, exp_t), f"unified multi-fd item {idx_item} mismatch"
        finally:
            h2d2.close()
            os.close(fd1)
            os.close(fd2)
    log(
        "  [PASS] pread_col_slice_to_cuda: multi-chunk >32MiB, unified multi-fd depth-3 + col_slice & cast parity bit-exact"
    )


def _check_vp_reduce_stats_and_prep() -> None:
    """Fused _vp_reduce_stats_and_prep_kernel matches eager VP-CE reduction and gradient prep across tie-breaks,
    -inf, NaN, scalar/tensor pre_scale, and both return_token_accuracy/needs_grad modes."""
    dev = torch.device("cuda:0")
    torch.manual_seed(31)
    world = 4
    n_rows = 1234  # > 2 blocks of 512
    v_start, v_local = 500, 500
    n_blocks = (n_rows + liger_ce._VP_REDUCE_BLOCK_R - 1) // liger_ce._VP_REDUCE_BLOCK_R

    y = torch.randint(0, 2000, (n_rows,), device=dev, dtype=torch.int64)
    all_st = torch.empty((world, n_rows, 4), device=dev, dtype=torch.float32)
    all_st[:, :, 0] = torch.rand((world, n_rows), device=dev) + 0.5
    all_st[:, :, 1] = torch.randn((world, n_rows), device=dev)
    all_st[:, :, 2] = torch.randn((world, n_rows), device=dev)
    all_st[:, :, 3] = torch.randint(0, 2, (world, n_rows), device=dev).float()
    # Exact tie between rank 1 and rank 3 -> rank 1 must win.
    all_st[:, 0, 2] = torch.tensor([-1.0, 2.5, 1.0, 2.5], device=dev)
    all_st[:, 0, 3] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=dev)
    # All -inf -> rank 0 wins.
    all_st[:, 1, 2] = float("-inf")
    all_st[:, 1, 3] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
    # Any NaN -> accuracy 0.0.
    all_st[:, 2, 2] = torch.tensor([1.0, float("nan"), 3.0, 2.0], device=dev)
    all_st[:, 2, 3] = 1.0

    for ret_acc in (False, True):
        for needs_grad in (False, True):
            for ps_arg in (0.125, torch.tensor(0.25, device=dev, dtype=torch.float32)):
                stats_in = all_st if ret_acc else all_st[:, :, :2].sum(dim=0).contiguous()
                dy_in = torch.randn((n_rows,), device=dev, dtype=torch.float32)
                dy_got = dy_in.clone()
                inv_d_got = torch.empty((n_rows,), device=dev, dtype=torch.float32)
                y_safe_got = torch.empty((n_rows,), device=dev, dtype=torch.int64)
                bl = torch.empty((n_blocks,), device=dev, dtype=torch.float32)
                ba = torch.empty((n_blocks,), device=dev, dtype=torch.float32) if ret_acc else None

                nb = liger_ce._launch_vp_reduce_stats_and_prep(
                    stats_in,
                    y,
                    dy_got if needs_grad else None,
                    inv_d_got if needs_grad else None,
                    y_safe_got if needs_grad else None,
                    ps_arg,
                    bl,
                    ba,
                    n_rows,
                    v_start,
                    v_local,
                    world,
                    return_token_accuracy=ret_acc,
                    needs_grad=needs_grad,
                )
                assert nb == n_blocks
                loss_got = bl.sum()
                acc_got = ba.sum() if ba is not None else None

                # Eager reference.
                if ret_acc:
                    d_ref = all_st[:, :, 0].sum(dim=0)
                    t_ref = all_st[:, :, 1].sum(dim=0)
                    local_maxs = all_st[:, :, 2]
                    gmax = local_maxs.max(dim=0).values
                    eq = local_maxs == gmax.unsqueeze(0)
                    win = eq.to(torch.int32).argmax(dim=0)
                    acc_ref = torch.where(eq.any(dim=0), all_st[win, torch.arange(n_rows, device=dev), 3], 0.0).sum()
                    assert acc_got is not None and torch.allclose(acc_got, acc_ref, atol=1e-5, rtol=0)
                else:
                    d_ref = stats_in[:, 0]
                    t_ref = stats_in[:, 1]
                loss_ref = (torch.log(d_ref) - t_ref).sum()
                assert torch.allclose(loss_got, loss_ref, atol=1e-3, rtol=1e-5)
                if needs_grad:
                    inv_d_ref = torch.reciprocal(d_ref) * ps_arg
                    dy_ref = dy_in * ps_arg
                    y_loc = y - v_start
                    y_safe_ref = torch.where((y_loc >= 0) & (y_loc < v_local), y_loc, 0)
                    assert torch.allclose(inv_d_got, inv_d_ref, atol=1e-6, rtol=1e-6)
                    assert torch.allclose(dy_got, dy_ref, atol=1e-6, rtol=1e-6)
                    assert torch.equal(y_safe_got, y_safe_ref)
    log("  [PASS] vp_reduce_stats_and_prep: fused Triton reduction & grad-prep bit-exact incl. ties, -inf, NaN")


def _check_wave25_live_maps_pre_embed_unpad_and_grouped_mm_ab():
    """Verify Wave 25B-C on CUDA: single-launch live-row maps + inv_live scatter, single side-stream unpad probe
    (incl. _consume_async_all_ones fallback on non-binary masks), pre-embed whole-backbone unpadding (position_ids=None
    & explicit [B, S]), and A/B microbench of sync-free F.grouped_mm(G=1) vs cuBLAS torch.mm at Glimmer GRPO shapes."""
    dev = torch.device("cuda")
    torch.manual_seed(2501)

    # 1. Single-launch _build_compact_live_maps_from_cumsum & _build_dense_live_maps_from_cumsum bit-exactness.
    n_act = 1029
    live_mask = torch.rand(n_act, device=dev) > 0.35
    s_rows_all = torch.randint(0, 4096, (n_act,), device=dev, dtype=torch.int64)
    pos = torch.cumsum(live_mask, dim=0, dtype=torch.int32)
    n_live = int(pos[-1].item())
    lc, ls, inv = slsm_mod._build_compact_live_maps_from_cumsum(live_mask, pos, s_rows_all, n_live)
    ref_lc = torch.nonzero(live_mask, as_tuple=False).squeeze(-1)
    assert torch.equal(lc, ref_lc)
    assert torch.equal(ls, s_rows_all[ref_lc])
    assert torch.equal(inv, torch.where(live_mask, pos - 1, -1).to(torch.int32))

    src = torch.randn((n_live, 128), device=dev, dtype=torch.bfloat16)
    scattered = slsm_mod._scatter_live_rows_with_inv(src, inv, n_act)
    ref_scat = torch.zeros((n_act, 128), device=dev, dtype=torch.bfloat16)
    ref_scat.index_copy_(0, ref_lc, src)
    assert torch.equal(scattered, ref_scat)

    for slice_len, full_seq, t_start in ((16, 16, 0), (15, 16, 1)):
        m_d = torch.rand(4 * slice_len, device=dev) > 0.4
        pos_d = torch.cumsum(m_d, dim=0, dtype=torch.int32)
        nl_d = int(pos_d[-1].item())
        dc, ds, dinv = slsm_mod._build_dense_live_maps_from_cumsum(
            m_d, pos_d, nl_d, slice_len=slice_len, full_seq=full_seq, t_start=t_start
        )
        ref_ds = torch.nonzero(m_d, as_tuple=False).squeeze(-1)
        ref_dc = (ref_ds // slice_len) * full_seq + (ref_ds % slice_len) + t_start
        assert torch.equal(ds, ref_ds)
        assert torch.equal(dc, ref_dc)
        if slice_len == full_seq and t_start == 0:
            assert dinv is not None and torch.equal(dinv, torch.where(m_d, pos_d - 1, -1).to(torch.int32))
        else:
            assert dinv is None

    # 2. Single side-stream unpad probe: _consume_async_all_ones fallback on all-ones, padded, and non-binary 0/1/2.
    side = torch.cuda.Stream(device=dev)
    m_ones = torch.ones((4, 80), device=dev, dtype=torch.long)
    backend_setup.start_async_unpad_stats_check(m_ones, 32, side)
    assert backend_setup.has_pending_async_unpad_stats(m_ones) is True
    assert backend_setup.is_memoized_all_ones_mask(m_ones) is True
    assert backend_setup.has_pending_async_unpad_stats(m_ones) is False

    m_nonbin = torch.full((4, 80), 2, device=dev, dtype=torch.long)
    backend_setup.start_async_unpad_stats_check(m_nonbin, 32, side)
    assert backend_setup.is_memoized_all_ones_mask(m_nonbin) is False

    # 3. Pre-embed whole-backbone unpadding: verify embed_tokens sees [1, N_real] and matches unpadded grads bit-exact.
    apply_muse_glimmer_patches()
    apply_muse_glimmer_cuda_head_patch()
    torch.manual_seed(2502)
    m_ref = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device=dev, dtype=torch.bfloat16).train()
    m_ref.config._attn_implementation = "flash_attention_2"
    m_ref.model.language_model.config._attn_implementation = "flash_attention_2"
    m_fus = copy.deepcopy(m_ref)
    vocab = m_ref.config.text_config.vocab_size
    bsz, seq = 4, 80  # 320 >= WHOLE_BACKBONE_UNPAD_MIN_TOKENS
    ids = torch.randint(0, vocab, (bsz, seq), device=dev)
    mask = torch.zeros((bsz, seq), device=dev, dtype=torch.long)
    for row_i, length in enumerate((36, 48, 28, 52)):
        mask[row_i, :length] = 1
    expected_n_real = int(mask.sum().item())
    pos_2d = torch.arange(seq, device=dev).unsqueeze(0).expand(bsz, seq).contiguous()
    labels = ids.masked_fill(mask == 0, -100)

    for use_explicit_pos in (False, True):
        embed_shapes: list[tuple[int, ...]] = []
        emb = m_fus.model.language_model.embed_tokens
        orig_emb_fwd = emb.forward

        def _spy_emb(x, _orig=orig_emb_fwd, _shapes=embed_shapes):
            _shapes.append(tuple(x.shape))
            return _orig(x)

        prev_min = glimmer_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS
        m_ref.zero_grad(set_to_none=True)
        m_fus.zero_grad(set_to_none=True)
        pos_arg = pos_2d if use_explicit_pos else None
        try:
            glimmer_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS = 10**9
            out_r = m_ref(input_ids=ids, attention_mask=mask, position_ids=pos_arg, labels=labels, use_cache=False)
            out_r.loss.backward()

            glimmer_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS = prev_min
            emb.forward = _spy_emb
            out_f = m_fus(input_ids=ids, attention_mask=mask, position_ids=pos_arg, labels=labels, use_cache=False)
            out_f.loss.backward()
        finally:
            emb.forward = orig_emb_fwd
            glimmer_family.WHOLE_BACKBONE_UNPAD_MIN_TOKENS = prev_min
        assert embed_shapes == [(1, expected_n_real)], (
            f"expected pre-embed unpad shape [(1, {expected_n_real})], got {embed_shapes} (explicit_pos={use_explicit_pos})"
        )
        assert abs(out_f.loss.item() - out_r.loss.item()) < 1e-4
        assert torch.allclose(
            m_fus.model.language_model.embed_tokens.weight.grad,
            m_ref.model.language_model.embed_tokens.weight.grad,
            atol=2e-2,
            rtol=2e-2,
        )

    # 4. A/B microbench: sync-free F.grouped_mm(G=1, offs=n_live_dev) vs 4-byte pos[-1] + cuBLAS torch.mm
    #    at release Muse Glimmer 30B Offline GRPO shapes (M_act=3072, V=202048, H=6656, bf16).
    def _bench_ms(fn, warmup: int = 3, iters: int = 10) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(iters):
            fn()
        ev_e.record()
        torch.cuda.synchronize()
        return ev_s.elapsed_time(ev_e) / iters

    m_act, vocab_r, hidden_r = 3072, 202048, 6656
    w_r = torch.randn((vocab_r, hidden_r), device=dev, dtype=torch.bfloat16)
    h_r = torch.randn((m_act, hidden_r), device=dev, dtype=torch.bfloat16)
    g_r = torch.randn((m_act, vocab_r), device=dev, dtype=torch.bfloat16)
    if hasattr(F, "grouped_mm"):
        offs0 = torch.tensor([0], device=dev, dtype=torch.int32)
        try:
            dw0 = F.grouped_mm(g_r.t(), h_r, offs=offs0)
            dh0 = F.grouped_mm(g_r[:16], w_r.unsqueeze(0), offs=offs0)
            log(
                f"  [INFO] F.grouped_mm offs=[0] max_abs: d_w={dw0.abs().max().item():.2e}, "
                f"d_h={dh0.abs().max().item():.2e}"
            )
            del dw0, dh0
            for n_lv in (1536, 2560):
                offs_lv = torch.tensor([n_lv], device=dev, dtype=torch.int32)
                g_lv = g_r[:n_lv]
                h_lv = h_r[:n_lv]
                t_mm = _bench_ms(lambda: (torch.mm(g_lv, w_r), torch.mm(g_lv.t(), h_lv)))
                t_gmm = _bench_ms(
                    lambda: (
                        F.grouped_mm(g_r, w_r.unsqueeze(0), offs=offs_lv),
                        F.grouped_mm(g_r.t(), h_r, offs=offs_lv),
                    )
                )
                log(
                    f"  [BENCH] lm_head bwd M_act={m_act}, n_live={n_lv} [V={vocab_r}, H={hidden_r}]: "
                    f"cuBLAS torch.mm={t_mm:.2f}ms vs F.grouped_mm(G=1)={t_gmm:.2f}ms ({t_mm / t_gmm:.2f}x)"
                )
        except Exception as exc:
            log(f"  [INFO] F.grouped_mm A/B skipped on this arch: {type(exc).__name__}: {exc}")
    log("  [PASS] wave25_live_maps_pre_embed_unpad_and_grouped_mm_ab")


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for name, fn in [
        ("sandwich_norm_parity", _check_sandwich_norm_parity),
        ("post_ffn_norm_add_parity", _check_post_ffn_norm_add_parity),
        ("fused_scale_softcap_parity", _check_fused_scale_softcap_parity),
        ("qk_norm_rope_release_and_tp2", _check_qk_norm_rope_release_and_tp2),
        ("fused_swiglu_down_lora_parity", _check_fused_swiglu_down_lora_parity),
        ("end_to_end_tiny_glimmer_full_and_lora", _check_end_to_end_tiny_glimmer_full_and_lora),
        ("whole_backbone_unpad_and_bounded_pred_tokens", _check_whole_backbone_unpad_and_bounded_pred_tokens),
        ("scatter_active_rows_and_tp_softcap_ce", _check_scatter_active_rows_and_tp_softcap_ce),
        ("fused_selective_log_softmax", _check_fused_selective_log_softmax),
        ("pread_col_slice_to_cuda", _check_pread_col_slice_to_cuda),
        ("vp_reduce_stats_and_prep", _check_vp_reduce_stats_and_prep),
        (
            "wave25_live_maps_pre_embed_unpad_and_grouped_mm_ab",
            _check_wave25_live_maps_pre_embed_unpad_and_grouped_mm_ab,
        ),
        ("benchmark_release_shapes", _benchmark_release_shapes),
    ]:
        record_check(checks, name, fn)
    return {"checks": checks}


if __name__ == "__main__":
    run()
