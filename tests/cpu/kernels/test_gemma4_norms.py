#!/usr/bin/env python
"""CPU tests for Gemma 4 hybrid 0-ULP triple-RMSNorm (unweighted router norm) and decoder-layer patch guards."""

from __future__ import annotations

import pytest
import torch
import triton
from transformers import Gemma4Config, Gemma4ForCausalLM, Gemma4ForConditionalGeneration, Gemma4TextConfig
from transformers.models.gemma4 import modeling_gemma4
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import halo.hardware as hw
from halo.hardware import begin_cuda_capture_scope, end_cuda_capture_scope, is_cuda_stream_capturing
from halo.kernels.gemma4_norms import (
    _geglu_launch_shape,
    _post_attn_triple_rmsnorm_bwd_split_kernel,
    _post_ffn_norm_res_scale_bwd_split_kernel,
    _post_ffn_norm_res_scale_split_fwd_kernel,
    _qkv_norm_rotary_bwd_kernel,
    _qkv_norm_rotary_fwd_kernel,
    _qkv_rotary_bwd_num_warps,
    _qkv_rotary_num_warps,
    fused_geglu,
    fused_geglu_packed,
    fused_kv_packed_rmsnorm,
    fused_kv_shared_rmsnorm_bhsd,
    fused_post_attn_triple_rmsnorm,
    fused_post_attn_triple_rmsnorm_with_rstd,
    fused_post_ffn_norm_res_scale_with_next_rstd,
    fused_qk_shared_rmsnorm_rotary,
    fused_qkv_rmsnorm_rotary,
    fused_residual_add_scale,
    fused_router_norm_scale,
    fused_router_renorm_scale,
    post_attn_norm_res_add_with_rstd,
    supports_triple_rmsnorm,
    triple_rmsnorm,
    triple_rmsnorm_with_rstd,
)
from halo.models.families.gemma4 import (
    _ROTARY_CACHE_ATTR,
    UPSTREAM_ATTENTION_FORWARD,
    UPSTREAM_DECODER_LAYER_FORWARD,
    UPSTREAM_MODEL_FORWARD,
    UPSTREAM_TEXT_MODEL_FORWARD,
    _can_alias_cat_dim0,
    _FusedMultiProjLinear,
    _FusedQAndStackedKVLinear,
    _FusedStackedLinear,
    _try_alias_cat_dim0_no_grad,
    _try_bypass_gemma4_masks,
    apply_gemma4_patches,
)
from halo.models.recompute_terminal import has_only_chaining_safe_hooks


def test_triple_rmsnorm_cpu_fallback_matches_three_native_norms():
    torch.manual_seed(0)
    x = torch.randn(2, 7, 64, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(64, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(64, dtype=torch.bfloat16, requires_grad=True)
    eps = 1e-6

    y1, y2, y3 = triple_rmsnorm(x, w1, w2, eps)
    g1, g2, g3 = torch.randn_like(y1), torch.randn_like(y2), torch.randn_like(y3)
    (y1 * g1 + y2 * g2 + y3 * g3).sum().backward()

    x_ref = x.detach().clone().requires_grad_(True)
    w1_ref = w1.detach().clone().requires_grad_(True)
    w2_ref = w2.detach().clone().requires_grad_(True)
    r1 = torch.nn.functional.rms_norm(x_ref, (64,), w1_ref, eps)
    r2 = torch.nn.functional.rms_norm(x_ref, (64,), w2_ref, eps)
    r3 = torch.nn.functional.rms_norm(x_ref, (64,), None, eps)
    (r1 * g1 + r2 * g2 + r3 * g3).sum().backward()

    assert torch.equal(y1, r1)
    assert torch.equal(y2, r2)
    assert torch.equal(y3, r3)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(w1.grad, w1_ref.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(w2.grad, w2_ref.grad, rtol=1e-3, atol=1e-3)


def test_triple_rmsnorm_router_scale_and_residual_add_scale_and_stacked_linear():
    torch.manual_seed(1)
    x = torch.randn(2, 7, 64, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(64, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(64, dtype=torch.bfloat16, requires_grad=True)
    r_scale = torch.randn(64, dtype=torch.bfloat16, requires_grad=True)
    r_root = torch.tensor([64**-0.5], dtype=torch.bfloat16)
    y1, y2, y3, res_skip = triple_rmsnorm(
        x, w1, w2, 1e-6, router_scale=r_scale, router_root_size=r_root, return_residual=True
    )
    r3_ref = torch.nn.functional.rms_norm(x.detach(), (64,), None, 1e-6) * r_scale.detach() * r_root
    assert torch.equal(y3, r3_ref)
    assert torch.equal(res_skip, x)
    assert y1.shape == y2.shape == x.shape
    dy_r = torch.randn_like(x)
    (y1.sum() + y2.sum() + y3.sum() + (res_skip * dy_r).sum()).backward()
    assert x.grad is not None and r_scale.grad is not None

    res = torch.randn(2, 7, 64, dtype=torch.bfloat16, requires_grad=True)
    hid = torch.randn(2, 7, 64, dtype=torch.bfloat16, requires_grad=True)
    scale = torch.tensor([0.75], dtype=torch.bfloat16)
    out = fused_residual_add_scale(res, hid, scale)
    ref_out = (res.detach() + hid.detach()) * scale
    assert torch.equal(out, ref_out)

    for dtype, rtol, atol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 5e-2)):
        x_s = torch.randn(3, 5, 32, dtype=dtype, requires_grad=True)
        wa = torch.randn(16, 32, dtype=dtype, requires_grad=True)
        wb = torch.randn(24, 32, dtype=dtype, requires_grad=True)
        out_s = _FusedStackedLinear.apply(x_s, wa, wb)
        g = torch.randn_like(out_s)
        out_s.backward(g)

        x_r = x_s.detach().clone().requires_grad_(True)
        wa_r = wa.detach().clone().requires_grad_(True)
        wb_r = wb.detach().clone().requires_grad_(True)
        ref_s = torch.cat((torch.nn.functional.linear(x_r, wa_r), torch.nn.functional.linear(x_r, wb_r)), dim=-1)
        ref_s.backward(g)
        torch.testing.assert_close(out_s, ref_s, rtol=rtol, atol=atol)
        torch.testing.assert_close(x_s.grad, x_r.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(wa.grad, wa_r.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(wb.grad, wb_r.grad, rtol=rtol, atol=atol)

    g_in = torch.randn(3, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    u_in = torch.randn(3, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    dy_g = torch.randn_like(g_in)
    y_sep = fused_geglu(g_in, u_in)
    y_sep.backward(dy_g)
    g_ref = g_in.detach().clone().requires_grad_(True)
    u_ref = u_in.detach().clone().requires_grad_(True)
    y_sep_ref = torch.nn.functional.gelu(g_ref, approximate="tanh") * u_ref
    y_sep_ref.backward(dy_g)
    assert torch.equal(y_sep, y_sep_ref)
    assert torch.equal(g_in.grad, g_ref.grad)
    assert torch.equal(u_in.grad, u_ref.grad)
    gu_in = torch.cat((g_in.detach(), u_in.detach()), dim=-1).requires_grad_(True)
    y_pack = fused_geglu_packed(gu_in)
    y_pack.backward(dy_g)
    assert torch.equal(y_pack, y_sep_ref)
    assert torch.equal(gu_in.grad, torch.cat((g_ref.grad, u_ref.grad), dim=-1))

    # Fused post-topk router renorm + per-expert scale CPU fallback parity
    rw = torch.softmax(torch.randn(16, 8, dtype=torch.float32), dim=-1).requires_grad_(True)
    ri = torch.randint(0, 32, (16, 8), dtype=torch.long)
    rscale = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    drw = torch.randn(16, 8, dtype=torch.float32)
    ry = fused_router_renorm_scale(rw, ri, rscale)
    ry.backward(drw)
    rw_r = rw.detach().clone().requires_grad_(True)
    rscale_r = rscale.detach().clone().requires_grad_(True)
    ry_r = (rw_r / rw_r.sum(dim=-1, keepdim=True)) * rscale_r[ri]
    ry_r.backward(drw)
    assert torch.equal(ry, ry_r)
    assert torch.equal(rw.grad, rw_r.grad)
    assert torch.equal(rscale.grad, rscale_r.grad)

    # Shared k_norm + v_norm->BHSD CPU fallback parity
    k_in = torch.randn(2, 7, 2, 32, dtype=torch.bfloat16, requires_grad=True)
    wk_in = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    kn_o, vn_o = fused_kv_shared_rmsnorm_bhsd(k_in, wk_in, 1e-6)
    dkn_o, dvn_o = torch.randn_like(kn_o), torch.randn_like(vn_o)
    torch.autograd.backward((kn_o, vn_o), (dkn_o, dvn_o))
    k_r = k_in.detach().clone().requires_grad_(True)
    wk_r = wk_in.detach().clone().requires_grad_(True)
    kn_r = torch.nn.functional.rms_norm(k_r, (32,), wk_r, 1e-6)
    vn_r = torch.nn.functional.rms_norm(k_r, (32,), None, 1e-6).transpose(1, 2).contiguous()
    torch.autograd.backward((kn_r, vn_r), (dkn_o, dvn_o))
    assert torch.equal(kn_o, kn_r)
    assert torch.equal(vn_o, vn_r)
    assert torch.equal(k_in.grad, k_r.grad)
    assert torch.equal(wk_in.grad, wk_r.grad)

    # Mixed-dtype fallback (bf16 input + fp32 weight) and empty batch must not raise
    wk_fp32 = torch.randn(32, dtype=torch.float32, requires_grad=True)
    kn_mix, vn_mix = fused_kv_shared_rmsnorm_bhsd(k_in.detach(), wk_fp32, 1e-6)
    assert kn_mix.dtype == torch.bfloat16 and vn_mix.dtype == torch.bfloat16
    assert fused_router_renorm_scale(torch.empty(0, 8), torch.empty(0, 8, dtype=torch.long), rscale).shape == (0, 8)


def test_supports_triple_rmsnorm_rejects_cpu_and_kill_switch(monkeypatch):
    x = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    w1 = torch.ones(64, dtype=torch.bfloat16)
    w2 = torch.ones(64, dtype=torch.bfloat16)
    assert not supports_triple_rmsnorm(x, w1, w2)
    monkeypatch.setenv("HALO_FUSED_GEMMA4_LAYER", "0")
    assert not supports_triple_rmsnorm(x, w1, w2)


def test_gemma4_decoder_layer_patch_matches_upstream_with_moe_enabled():
    cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=32,
        use_cache=False,
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(42)
    ids = torch.randint(3, 128, (2, 10))

    modeling_gemma4.Gemma4TextAttention.forward = UPSTREAM_ATTENTION_FORWARD
    modeling_gemma4.Gemma4TextDecoderLayer.forward = UPSTREAM_DECODER_LAYER_FORWARD
    modeling_gemma4.Gemma4TextModel.forward = UPSTREAM_TEXT_MODEL_FORWARD
    modeling_gemma4.Gemma4Model.forward = UPSTREAM_MODEL_FORWARD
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

    # Second call with same seq_len must hit the 1-entry synthesized rotary cache and stay bit-exact.
    cached_before = getattr(cand_model.model, _ROTARY_CACHE_ATTR, None)
    assert cached_before is not None
    cached_pos = cached_before[3]
    cand_model.zero_grad(set_to_none=True)
    cand_loss_2 = cand_model(input_ids=ids, labels=ids, use_cache=False).loss
    assert torch.equal(cand_loss_2, ref_loss)
    assert getattr(cand_model.model, _ROTARY_CACHE_ATTR)[3] is cached_pos

    # Mutating an inv_freq buffer in place must invalidate the rotary cache cleanly.
    cand_model.model.rotary_emb.sliding_attention_inv_freq.mul_(1.0)
    cand_model(input_ids=ids, use_cache=False)
    assert getattr(cand_model.model, _ROTARY_CACHE_ATTR)[3] is not cached_pos


def test_fused_stacked_linear_zero_copy_alias_and_fallback():
    torch.manual_seed(7)
    buf = torch.randn(40, 24, dtype=torch.float32)
    # Non-zero storage_offset slice mimicking an FSDP2 flat all-gather buffer.
    w1_alias = buf[8:24].detach().requires_grad_(True)
    w2_alias = buf[24:40].detach().requires_grad_(True)
    assert _can_alias_cat_dim0(w1_alias, w2_alias)
    with torch.no_grad():
        view = _try_alias_cat_dim0_no_grad(w1_alias, w2_alias)
    assert view is not None and view.data_ptr() == w1_alias.data_ptr()
    assert torch.equal(view, torch.cat((w1_alias.detach(), w2_alias.detach()), dim=0))
    assert _try_alias_cat_dim0_no_grad(w1_alias, w2_alias) is None  # refuses under grad_enabled

    class _FakeDTensor(torch.Tensor):
        def untyped_storage(self):
            raise RuntimeError("Cannot access storage of DTensor")

    w1_dt = w1_alias.detach().as_subclass(_FakeDTensor)
    w2_dt = w2_alias.detach().as_subclass(_FakeDTensor)
    assert not _can_alias_cat_dim0(w1_dt, w2_dt)

    w1_sep = w1_alias.detach().clone().requires_grad_(True)
    w2_sep = w2_alias.detach().clone().requires_grad_(True)
    assert not _can_alias_cat_dim0(w1_sep, w2_sep)

    x1 = torch.randn(2, 5, 24, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    go = torch.randn(2, 5, 32, dtype=torch.float32)

    out_alias = _FusedStackedLinear.apply(x1, w1_alias, w2_alias)
    out_sep = _FusedStackedLinear.apply(x2, w1_sep, w2_sep)
    assert torch.equal(out_alias, out_sep)
    out_alias.backward(go)
    out_sep.backward(go)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w1_alias.grad, w1_sep.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w2_alias.grad, w2_sep.grad, rtol=1e-5, atol=1e-5)


def test_fused_multi_proj_linear_qkv_and_qk_parity():
    torch.manual_seed(11)
    for out_dims in ((16, 8, 8), (16, 8)):
        x_ref = torch.randn(2, 6, 24, dtype=torch.float32, requires_grad=True)
        x_got = x_ref.detach().clone().requires_grad_(True)
        ws_ref = [torch.randn(d, 24, dtype=torch.float32, requires_grad=True) for d in out_dims]
        ws_got = [w.detach().clone().requires_grad_(True) for w in ws_ref]

        outs_ref = tuple(torch.nn.functional.linear(x_ref, w) for w in ws_ref)
        outs_got = _FusedMultiProjLinear.apply(x_got, *ws_got)
        for o_ref, o_got in zip(outs_ref, outs_got, strict=True):
            assert torch.equal(o_ref, o_got)

        gs = [torch.randn_like(o) for o in outs_ref]
        torch.autograd.backward(outs_ref, gs)
        torch.autograd.backward(outs_got, gs)
        torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
        for w_ref, w_got in zip(ws_ref, ws_got, strict=True):
            torch.testing.assert_close(w_got.grad, w_ref.grad, rtol=1e-5, atol=1e-5)

    # Partial None grad (only first output receives grad) and frozen weight.
    x_p = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)
    w_a = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
    w_b = torch.randn(8, 16, dtype=torch.float32, requires_grad=False)
    oa, _ = _FusedMultiProjLinear.apply(x_p, w_a, w_b)
    oa.sum().backward()
    assert x_p.grad is not None and w_a.grad is not None and w_b.grad is None


def test_fused_q_and_stacked_kv_linear_and_packed_kv_rmsnorm_and_router_norm_scale():
    torch.manual_seed(17)
    # Adjacent FSDP2-style [k_proj; v_proj] storage plus separate q_proj.
    kv_buf = torch.randn(32, 24, dtype=torch.float32)
    wq_a = torch.randn(32, 24, dtype=torch.float32, requires_grad=True)
    wk_a = kv_buf[:16].detach().requires_grad_(True)
    wv_a = kv_buf[16:].detach().requires_grad_(True)
    assert _can_alias_cat_dim0(wk_a, wv_a)

    wq_r = wq_a.detach().clone().requires_grad_(True)
    wk_r = wk_a.detach().clone().requires_grad_(True)
    wv_r = wv_a.detach().clone().requires_grad_(True)
    x_a = torch.randn(2, 5, 24, dtype=torch.float32, requires_grad=True)
    x_r = x_a.detach().clone().requires_grad_(True)

    q_a, kv_a = _FusedQAndStackedKVLinear.apply(x_a, wq_a, wk_a, wv_a)
    q_r = torch.nn.functional.linear(x_r, wq_r)
    k_r = torch.nn.functional.linear(x_r, wk_r)
    v_r = torch.nn.functional.linear(x_r, wv_r)
    assert torch.equal(q_a, q_r)
    assert torch.equal(kv_a, torch.cat((k_r, v_r), dim=-1))

    gq = torch.randn_like(q_a)
    gkv = torch.randn_like(kv_a)
    torch.autograd.backward((q_a, kv_a), (gq, gkv))
    torch.autograd.backward((q_r, k_r, v_r), (gq, gkv[..., :16], gkv[..., 16:]))
    torch.testing.assert_close(x_a.grad, x_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wq_a.grad, wq_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wk_a.grad, wk_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wv_a.grad, wv_r.grad, rtol=1e-5, atol=1e-5)

    # Packed KV rmsnorm CPU fallback bit-exact parity.
    kv_p = torch.randn(2, 5, 2 * 2 * 16, dtype=torch.bfloat16, requires_grad=True)
    wk_norm = torch.randn(16, dtype=torch.bfloat16, requires_grad=True)
    kn_p, vn_p = fused_kv_packed_rmsnorm(kv_p, wk_norm, 1e-6, 2, 16)
    gkn, gvn = torch.randn_like(kn_p), torch.randn_like(vn_p)
    torch.autograd.backward((kn_p, vn_p), (gkn, gvn))

    kv_pr = kv_p.detach().clone().requires_grad_(True)
    wk_nr = wk_norm.detach().clone().requires_grad_(True)
    k_pr, v_pr = kv_pr.split(32, dim=-1)
    kn_r = torch.nn.functional.rms_norm(k_pr.reshape(2, 5, 2, 16), (16,), wk_nr, 1e-6)
    vn_r = torch.nn.functional.rms_norm(v_pr.reshape(2, 5, 2, 16), (16,), None, 1e-6)
    torch.autograd.backward((kn_r, vn_r), (gkn, gvn))
    assert torch.equal(kn_p, kn_r)
    assert torch.equal(vn_p, vn_r)
    assert torch.equal(kv_p.grad, kv_pr.grad)
    assert torch.equal(wk_norm.grad, wk_nr.grad)

    # Fused router norm + scale CPU fallback bit-exact parity.
    rx = torch.randn(6, 32, dtype=torch.bfloat16, requires_grad=True)
    rscale = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    rroot = torch.tensor([32**-0.5], dtype=torch.bfloat16)
    ry = fused_router_norm_scale(rx, rscale, rroot, 1e-6)
    gry = torch.randn_like(ry)
    ry.backward(gry)
    rx_r = rx.detach().clone().requires_grad_(True)
    rs_r = rscale.detach().clone().requires_grad_(True)
    ry_r = torch.nn.functional.rms_norm(rx_r, (32,), None, 1e-6) * rs_r * rroot
    ry_r.backward(gry)
    assert torch.equal(ry, ry_r)
    assert torch.equal(rx.grad, rx_r.grad)
    assert torch.equal(rscale.grad, rs_r.grad)

    # Mask bypass refuses CPU tensors cleanly.
    cfg = Gemma4TextConfig(num_hidden_layers=2, sliding_window=8, layer_types=["sliding_attention", "full_attention"])
    cfg._attn_implementation = "sdpa_flex_sliding"
    assert _try_bypass_gemma4_masks(cfg, torch.zeros(1, 16, 8), None, None, {}) is None


def test_gemma4_conditional_generation_model_patch_parity_and_kv_shared_guard():
    text_cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        num_kv_shared_layers=2,
        hidden_size_per_layer_input=16,
        enable_moe_block=False,
        use_cache=False,
    )
    cfg = Gemma4Config(text_config=text_cfg)
    cfg.text_config._attn_implementation = "sdpa"
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(19)
    ids = torch.randint(3, 64, (2, 10))

    modeling_gemma4.Gemma4TextAttention.forward = UPSTREAM_ATTENTION_FORWARD
    modeling_gemma4.Gemma4TextDecoderLayer.forward = UPSTREAM_DECODER_LAYER_FORWARD
    modeling_gemma4.Gemma4TextModel.forward = UPSTREAM_TEXT_MODEL_FORWARD
    modeling_gemma4.Gemma4Model.forward = UPSTREAM_MODEL_FORWARD
    ref_vlm = Gemma4ForConditionalGeneration(cfg).to(torch.bfloat16)
    cand_vlm = Gemma4ForConditionalGeneration(cfg).to(torch.bfloat16)
    cand_vlm.load_state_dict(ref_vlm.state_dict())

    ref_loss = ref_vlm(input_ids=ids, labels=ids, use_cache=False).loss
    ref_tuple = ref_vlm.model(input_ids=ids, use_cache=False, return_dict=False)
    ref_kv = ref_vlm(input_ids=ids, use_cache=True, logits_to_keep=1).logits

    apply_gemma4_patches()
    cand_loss = cand_vlm(input_ids=ids, labels=ids, use_cache=False).loss
    cand_tuple = cand_vlm.model(input_ids=ids, use_cache=False, return_dict=False)
    cand_kv = cand_vlm(input_ids=ids, use_cache=True, logits_to_keep=1).logits

    assert torch.equal(cand_loss, ref_loss)
    assert isinstance(cand_tuple, tuple) and torch.equal(cand_tuple[0], ref_tuple[0])
    assert torch.equal(cand_kv, ref_kv)
    # Rotary cache must have populated on language_model through Gemma4Model.forward.
    assert getattr(cand_vlm.model.language_model, _ROTARY_CACHE_ATTR, None) is not None


@pytest.mark.parametrize("layout", ("bhsd", "bshd", "gh_bhsd"))
@pytest.mark.parametrize("shared_kv", (False, True))
def test_fused_qkv_and_qk_shared_rmsnorm_rotary_cpu_fallback_parity(layout: str, shared_kv: bool):
    torch.manual_seed(31)
    batch, seq_len, q_heads, kv_heads, head_dim = 2, 7, 4, 2, 16
    eps = 1e-6
    total_heads = (q_heads + kv_heads) if shared_kv else (q_heads + 2 * kv_heads)
    packed = torch.randn(batch, seq_len, total_heads * head_dim, dtype=torch.bfloat16, requires_grad=True)
    wq = torch.randn(head_dim, dtype=torch.bfloat16, requires_grad=True)
    wk = torch.randn(head_dim, dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(1, seq_len, head_dim, dtype=torch.float32)
    cos = angles.cos().to(torch.bfloat16)
    sin = angles.sin().to(torch.bfloat16)

    packed_ref = packed.detach().clone().requires_grad_(True)
    wq_ref = wq.detach().clone().requires_grad_(True)
    wk_ref = wk.detach().clone().requires_grad_(True)

    fn = fused_qk_shared_rmsnorm_rotary if shared_kv else fused_qkv_rmsnorm_rotary
    qo, ko, vo = fn(packed, wq, wk, cos, sin, eps, q_heads, kv_heads, head_dim, layout=layout)

    q_w, kv_w = q_heads * head_dim, kv_heads * head_dim
    if shared_kv:
        qr, kr = packed_ref.split((q_w, kv_w), dim=-1)
        vr = kr
    else:
        qr, kr, vr = packed_ref.split((q_w, kv_w, kv_w), dim=-1)
    qn = torch.nn.functional.rms_norm(qr.view(batch, seq_len, q_heads, head_dim), (head_dim,), wq_ref, eps)
    kn = torch.nn.functional.rms_norm(kr.view(batch, seq_len, kv_heads, head_dim), (head_dim,), wk_ref, eps)
    vn = torch.nn.functional.rms_norm(vr.view(batch, seq_len, kv_heads, head_dim), (head_dim,), None, eps)
    qr_ref = modeling_gemma4.apply_rotary_pos_emb(qn, cos, sin, unsqueeze_dim=2)
    kr_ref = modeling_gemma4.apply_rotary_pos_emb(kn, cos, sin, unsqueeze_dim=2)
    if layout == "gh_bhsd":
        qr_ref = qr_ref.view(batch, seq_len, kv_heads, q_heads // kv_heads, head_dim).transpose(1, 2).contiguous()
        kr_ref = kr_ref.transpose(1, 2).contiguous()
        vn_ref = vn.transpose(1, 2).contiguous()
    else:
        qr_ref = qr_ref.transpose(1, 2)
        kr_ref = kr_ref.transpose(1, 2)
        vn_ref = vn.transpose(1, 2)

    assert torch.equal(qo, qr_ref)
    assert torch.equal(ko, kr_ref)
    assert torch.equal(vo, vn_ref)
    if layout == "bshd":
        assert qo.transpose(1, 2).is_contiguous()
        assert ko.transpose(1, 2).is_contiguous()
        assert vo.transpose(1, 2).is_contiguous()
    else:
        assert qo.is_contiguous() and ko.is_contiguous() and vo.is_contiguous()

    gq, gk, gv = torch.randn_like(qo), torch.randn_like(ko), torch.randn_like(vo)
    (qo * gq).sum().add((ko * gk).sum()).add((vo * gv).sum()).backward()
    (qr_ref * gq).sum().add((kr_ref * gk).sum()).add((vn_ref * gv).sum()).backward()
    assert torch.equal(packed.grad, packed_ref.grad)
    assert torch.equal(wq.grad, wq_ref.grad)
    assert torch.equal(wk.grad, wk_ref.grad)


def test_cuda_capture_scope_snapshot_nesting_and_monkeypatch(monkeypatch):
    """Per-layer capture scope snapshots once, nests safely, restores on exit, and yields to monkeypatches."""
    calls = 0

    def _fake_orig():
        nonlocal calls
        calls += 1
        return False

    monkeypatch.setattr(hw, "_ORIG_CUDA_IS_CAPTURING", _fake_orig)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _fake_orig)

    owned = begin_cuda_capture_scope(True)
    assert owned is True and calls == 1
    try:
        assert is_cuda_stream_capturing() is False
        assert is_cuda_stream_capturing() is False
        assert calls == 1
        # Nested call does not own or re-query.
        inner = begin_cuda_capture_scope(True)
        assert inner is False and calls == 1
        end_cuda_capture_scope(inner)
        assert is_cuda_stream_capturing() is False and calls == 1
        # Mid-scope monkeypatch must bypass the snapshot immediately.
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert is_cuda_stream_capturing() is True
    finally:
        end_cuda_capture_scope(owned)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _fake_orig)
    assert is_cuda_stream_capturing() is False and calls == 2


def test_has_only_chaining_safe_hooks_dynamic_invalidation():
    """Zero-alloc hook cache hits cleanly and invalidates when non-chaining hooks are added or removed."""
    mod = torch.nn.Linear(8, 8)
    assert has_only_chaining_safe_hooks(mod) is True

    def _user_hook(_m, _inp, _out):
        return None

    h = mod.register_forward_hook(_user_hook)
    try:
        assert has_only_chaining_safe_hooks(mod) is False
        assert has_only_chaining_safe_hooks(mod) is False
    finally:
        h.remove()
    assert has_only_chaining_safe_hooks(mod) is True


def test_fused_post_attn_triple_rmsnorm_cpu_fallback_parity():
    """Pass-1 fused post-attn + triple-RMSNorm matches sequential post_attn + triple_rmsnorm bit-for-bit on CPU."""
    torch.manual_seed(17)
    o = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    res = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    w_post = torch.randn(64, dtype=torch.bfloat16)
    w_pre1 = torch.randn(64, dtype=torch.bfloat16)
    w_pre2 = torch.randn(64, dtype=torch.bfloat16)
    r_scale = torch.randn(64, dtype=torch.bfloat16)
    r_root = torch.tensor([64**-0.5], dtype=torch.bfloat16)

    r_mid, y1, y2, y3, rstd_p, rstd_t = fused_post_attn_triple_rmsnorm_with_rstd(
        o, res, w_post, 1e-6, w_pre1, w_pre2, 1e-6, router_scale=r_scale, router_root_size=r_root
    )
    r_mid_ref, rstd_p_ref = post_attn_norm_res_add_with_rstd(o, res, w_post, 1e-6)
    y1_ref, y2_ref, y3_ref, rstd_t_ref = triple_rmsnorm_with_rstd(
        r_mid_ref, w_pre1, w_pre2, 1e-6, router_scale=r_scale, router_root_size=r_root
    )
    assert torch.equal(r_mid, r_mid_ref)
    assert torch.equal(y1, y1_ref)
    assert torch.equal(y2, y2_ref)
    assert torch.equal(y3, y3_ref)
    assert torch.equal(rstd_p, rstd_p_ref)
    assert torch.equal(rstd_t, rstd_t_ref)


def test_gemma4_launch_shapes_and_offline_ptx_zero_spills():
    """Verify Gemma 4 launch selectors and zero-spill PTX across SM90/100/103."""
    assert _geglu_launch_shape(1024, 2112) == (64, 16, True)
    assert _geglu_launch_shape(32, 2112) == (512, 1, False)
    assert _geglu_launch_shape(128, 2048) == (512, 1, True)
    assert _geglu_launch_shape(1024, 2048) == (512, 4, True)
    assert _geglu_launch_shape(4096, 2048) == (512, 4, True)
    assert _qkv_rotary_num_warps(128) == 1
    assert _qkv_rotary_num_warps(256) == 2
    assert _qkv_rotary_bwd_num_warps(128) == 1
    assert _qkv_rotary_bwd_num_warps(256) == 2

    for cc in (90, 100, 103):
        target = GPUTarget("cuda", cc, 32)
        pffn_src = ASTSource(
            fn=_post_ffn_norm_res_scale_bwd_split_kernel,
            signature={
                "m1_ptr": "*bf16",
                "m2_ptr": "*bf16",
                "dout_ptr": "*bf16",
                "rstd1_ptr": "*fp32",
                "rstd2_ptr": "*fp32",
                "rstd3_ptr": "*fp32",
                "w1_ptr": "*bf16",
                "w2_ptr": "*bf16",
                "w3_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "dm1_ptr": "*bf16",
                "dm2_ptr": "*bf16",
                "dres_ptr": "*bf16",
                "dw1_part_ptr": "*fp32",
                "dw2_part_ptr": "*fp32",
                "dw3_part_ptr": "*fp32",
                "n_rows": "i32",
                "hidden": "i32",
                "rows_per_cta": "i32",
            },
            constexprs={
                "NEEDS_DM1": True,
                "NEEDS_DM2": True,
                "NEEDS_DRES": True,
                "NEEDS_DW1": True,
                "NEEDS_DW2": True,
                "NEEDS_DW3": True,
                "ALIGNED_H": True,
                "EVEN_1": False,
                "BLOCK_0": 2048,
                "BLOCK_1": 1024,
            },
        )
        for bwd_warps in (8, 16):
            compiled_pffn = triton.compile(pffn_src, target=target, options={"num_warps": bwd_warps})
            assert getattr(compiled_pffn, "n_spills", 0) == 0, f"SM{cc} post_ffn {bwd_warps}w spilled CUBIN"
            assert ".local" not in compiled_pffn.asm["ptx"], f"SM{cc} post_ffn {bwd_warps}w spilled to .local"

        pffn_fwd_src = ASTSource(
            fn=_post_ffn_norm_res_scale_split_fwd_kernel,
            signature={
                "m1_ptr": "*bf16",
                "m2_ptr": "*bf16",
                "res_ptr": "*bf16",
                "w1_ptr": "*bf16",
                "w2_ptr": "*bf16",
                "w3_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "out_ptr": "*bf16",
                "rstd1_ptr": "*fp32",
                "rstd2_ptr": "*fp32",
                "rstd3_ptr": "*fp32",
                "next_rstd_ptr": "*fp32",
                "n_rows": "i32",
                "hidden": "i32",
                "rows_per_cta": "i32",
                "eps1": "fp32",
                "eps2": "fp32",
                "eps3": "fp32",
                "next_eps": "fp32",
            },
            constexprs={
                "SAVE_RSTD": True,
                "SKIP_TERMINAL": False,
                "COMPUTE_NEXT_RSTD": True,
                "ALIGNED_H": True,
                "EVEN_1": False,
                "BLOCK_0": 2048,
                "BLOCK_1": 1024,
            },
        )
        compiled_pffn_fwd = triton.compile(pffn_fwd_src, target=target, options={"num_warps": 8})
        assert getattr(compiled_pffn_fwd, "n_spills", 0) == 0, f"SM{cc} post_ffn fwd next_rstd spilled CUBIN"
        assert ".local" not in compiled_pffn_fwd.asm["ptx"], f"SM{cc} post_ffn fwd next_rstd spilled to .local"

        for half_dim, shared_kv in ((128, False), (256, True)):
            fwd_warps = _qkv_rotary_num_warps(half_dim)
            qkv_fwd_src = ASTSource(
                fn=_qkv_norm_rotary_fwd_kernel,
                signature={
                    "q_ptr": "*bf16",
                    "k_ptr": "*bf16",
                    "v_ptr": "*bf16",
                    "rstd_ptr": "*fp32",
                    "wq_ptr": "*bf16",
                    "wk_ptr": "*bf16",
                    "cos_ptr": "*bf16",
                    "sin_ptr": "*bf16",
                    "oq_ptr": "*bf16",
                    "ok_ptr": "*bf16",
                    "ov_ptr": "*bf16",
                    "seq_len": "i32",
                    "seq_shift": "i32",
                    "q_heads": "i32",
                    "kv_heads": "i32",
                    "group": "i32",
                    "q_tiles": "i32",
                    "k_tiles": "i32",
                    "oq_sb": "i32",
                    "oq_ss": "i32",
                    "oq_skv": "i32",
                    "oq_sg": "i32",
                    "ok_sb": "i32",
                    "ok_ss": "i32",
                    "ok_sh": "i32",
                    "ov_sb": "i32",
                    "ov_ss": "i32",
                    "ov_sh": "i32",
                    "cs_sb": "i32",
                    "cs_ss": "i32",
                    "q_in_st": "i32",
                    "k_in_st": "i32",
                    "v_in_st": "i32",
                    "k_in_off": "i32",
                    "v_in_off": "i32",
                    "eps": "fp32",
                },
                constexprs={
                    "HALF_DIM": half_dim,
                    "HEADS_PER_CTA": 4,
                    "IS_GH": False,
                    "IS_SHARED_KV": shared_kv,
                    "COS_B_IS_ONE": True,
                    "ALIGNED": True,
                    "SAVE_RSTD": True,
                    "SINGLE_BATCH": True,
                    "POW2_SEQ": False,
                },
            )
            compiled_qkv_fwd = triton.compile(qkv_fwd_src, target=target, options={"num_warps": fwd_warps})
            ptx_qkv_fwd = compiled_qkv_fwd.asm["ptx"]
            assert getattr(compiled_qkv_fwd, "n_spills", 0) == 0, f"SM{cc} qkv fwd hd={half_dim} spilled CUBIN"
            assert ".local" not in ptx_qkv_fwd, f"SM{cc} qkv fwd hd={half_dim} spilled to .local"
            if fwd_warps == 1:
                assert ptx_qkv_fwd.count("bar.sync") == 0, f"SM{cc} qkv fwd hd={half_dim} w=1 emitted bar.sync"

            warps = _qkv_rotary_bwd_num_warps(half_dim)
            qkv_src = ASTSource(
                fn=_qkv_norm_rotary_bwd_kernel,
                signature={
                    "q_ptr": "*bf16",
                    "k_ptr": "*bf16",
                    "v_ptr": "*bf16",
                    "rstd_ptr": "*fp32",
                    "wq_ptr": "*bf16",
                    "wk_ptr": "*bf16",
                    "cos_ptr": "*bf16",
                    "sin_ptr": "*bf16",
                    "dq_in_ptr": "*bf16",
                    "dk_in_ptr": "*bf16",
                    "dv_in_ptr": "*bf16",
                    "dq_out_ptr": "*bf16",
                    "dk_out_ptr": "*bf16",
                    "dv_out_ptr": "*bf16",
                    "dwq_part_ptr": "*fp32",
                    "dwk_part_ptr": "*fp32",
                    "n_tokens": "i32",
                    "seq_len": "i32",
                    "seq_shift": "i32",
                    "q_heads": "i32",
                    "kv_heads": "i32",
                    "group": "i32",
                    "toks_per_cta": "i32",
                    "q_heads_per_split": "i32",
                    "dq_sb": "i32",
                    "dq_ss": "i32",
                    "dq_skv": "i32",
                    "dq_sg": "i32",
                    "dk_sb": "i32",
                    "dk_ss": "i32",
                    "dk_sh": "i32",
                    "dv_sb": "i32",
                    "dv_ss": "i32",
                    "dv_sh": "i32",
                    "cs_sb": "i32",
                    "cs_ss": "i32",
                    "q_in_st": "i32",
                    "k_in_st": "i32",
                    "v_in_st": "i32",
                    "k_in_off": "i32",
                    "v_in_off": "i32",
                },
                constexprs={
                    "HALF_DIM": half_dim,
                    "IS_GH": False,
                    "IS_SHARED_KV": shared_kv,
                    "COS_B_IS_ONE": True,
                    "HAS_DQ": True,
                    "HAS_DK": True,
                    "HAS_DV": True,
                    "NEEDS_DQ": True,
                    "NEEDS_DK": True,
                    "NEEDS_DV": True,
                    "NEEDS_DWQ": True,
                    "NEEDS_DWK": True,
                    "ALIGNED": True,
                    "Q_SPLITS": 2,
                    "SINGLE_BATCH": True,
                    "POW2_SEQ": False,
                },
            )
            compiled_qkv = triton.compile(qkv_src, target=target, options={"num_warps": warps})
            ptx_qkv = compiled_qkv.asm["ptx"]
            assert getattr(compiled_qkv, "n_spills", 0) == 0, f"SM{cc} qkv bwd hd={half_dim} spilled CUBIN"
            assert ".local" not in ptx_qkv, f"SM{cc} qkv bwd hd={half_dim} spilled to .local"
            if warps == 1:
                assert ptx_qkv.count("bar.sync") == 0, f"SM{cc} qkv bwd hd={half_dim} w=1 emitted bar.sync"


def test_fused_post_attn_triple_rmsnorm_autograd_cpu_fallback_parity():
    torch.manual_seed(41)
    o = torch.randn(2, 6, 32, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(2, 6, 32, dtype=torch.bfloat16, requires_grad=True)
    w_post = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    r_scale = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    r_root = torch.tensor([32**-0.5], dtype=torch.bfloat16)

    r_mid, y1, y2, y3 = fused_post_attn_triple_rmsnorm(
        o, res, w_post, 1e-6, w1, w2, 1e-6, router_scale=r_scale, router_root_size=r_root
    )
    g0, g1, g2, g3 = torch.randn_like(r_mid), torch.randn_like(y1), torch.randn_like(y2), torch.randn_like(y3)
    torch.autograd.backward((r_mid, y1, y2, y3), (g0, g1, g2, g3))

    o_r = o.detach().clone().requires_grad_(True)
    res_r = res.detach().clone().requires_grad_(True)
    wp_r = w_post.detach().clone().requires_grad_(True)
    w1_r = w1.detach().clone().requires_grad_(True)
    w2_r = w2.detach().clone().requires_grad_(True)
    rs_r = r_scale.detach().clone().requires_grad_(True)
    rm_r = res_r + torch.nn.functional.rms_norm(o_r, (32,), wp_r, 1e-6)
    y1_r = torch.nn.functional.rms_norm(rm_r, (32,), w1_r, 1e-6)
    y2_r = torch.nn.functional.rms_norm(rm_r, (32,), w2_r, 1e-6)
    y3_r = torch.nn.functional.rms_norm(rm_r, (32,), None, 1e-6) * rs_r * r_root
    torch.autograd.backward((rm_r, y1_r, y2_r, y3_r), (g0, g1, g2, g3))

    assert torch.equal(r_mid, rm_r)
    assert torch.equal(y1, y1_r)
    assert torch.equal(y2, y2_r)
    assert torch.equal(y3, y3_r)
    for got, ref in (
        (o.grad, o_r.grad),
        (res.grad, res_r.grad),
        (w_post.grad, wp_r.grad),
        (w1.grad, w1_r.grad),
        (w2.grad, w2_r.grad),
        (r_scale.grad, rs_r.grad),
    ):
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("cc", [90, 100, 103])
def test_post_attn_triple_bwd_split_zero_spill_ptx(cc: int):
    target = GPUTarget("cuda", cc, 32)
    src = ASTSource(
        fn=_post_attn_triple_rmsnorm_bwd_split_kernel,
        signature={
            "o_ptr": "*bf16",
            "r_mid_ptr": "*bf16",
            "rstd_post_ptr": "*fp32",
            "rstd_triple_ptr": "*fp32",
            "w_post_ptr": "*bf16",
            "w1_ptr": "*bf16",
            "w2_ptr": "*bf16",
            "r_scale_ptr": "*bf16",
            "r_root_ptr": "*bf16",
            "dy_rmid_ptr": "*bf16",
            "dy1_ptr": "*bf16",
            "dy2_ptr": "*bf16",
            "dy3_ptr": "*bf16",
            "do_ptr": "*bf16",
            "dres_ptr": "*bf16",
            "dwp_part_ptr": "*fp32",
            "dw1_part_ptr": "*fp32",
            "dw2_part_ptr": "*fp32",
            "dr_part_ptr": "*fp32",
            "n_rows": "i32",
            "hidden": "i32",
            "rows_per_cta": "i32",
        },
        constexprs={
            "HAS_DY_RMID": True,
            "HAS_DY1": True,
            "HAS_DY2": True,
            "HAS_DY3": True,
            "NEEDS_DO": True,
            "NEEDS_DRES": True,
            "NEEDS_DWP": True,
            "NEEDS_DW1": True,
            "NEEDS_DW2": True,
            "NEEDS_DR": True,
            "ALIGNED_H": True,
            "EVEN_1": False,
            "BLOCK_0": 2048,
            "BLOCK_1": 1024,
        },
    )
    compiled = triton.compile(src, target=target, options={"num_warps": 8})
    ptx = compiled.asm["ptx"]
    assert getattr(compiled, "n_spills", 0) == 0, f"SM{cc} post_attn_triple bwd split spilled CUBIN"
    assert ".local" not in ptx, f"SM{cc} post_attn_triple bwd split spilled to .local"


def test_fused_post_ffn_norm_res_scale_with_next_rstd_cpu_fallback_parity():
    torch.manual_seed(43)
    m1 = torch.randn(2, 6, 32, dtype=torch.bfloat16, requires_grad=True)
    m2 = torch.randn(2, 6, 32, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(2, 6, 32, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    w3 = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    scale = torch.tensor([0.5], dtype=torch.bfloat16)

    out, next_rstd = fused_post_ffn_norm_res_scale_with_next_rstd(
        m1, m2, res, w1, w2, w3, scale, 1e-6, 1e-6, 1e-6, 1e-6
    )
    assert next_rstd is None
    g = torch.randn_like(out)
    out.backward(g)

    m1_r = m1.detach().clone().requires_grad_(True)
    m2_r = m2.detach().clone().requires_grad_(True)
    res_r = res.detach().clone().requires_grad_(True)
    w1_r = w1.detach().clone().requires_grad_(True)
    w2_r = w2.detach().clone().requires_grad_(True)
    w3_r = w3.detach().clone().requires_grad_(True)
    h1 = torch.nn.functional.rms_norm(m1_r, (32,), w1_r, 1e-6)
    h2 = torch.nn.functional.rms_norm(m2_r, (32,), w2_r, 1e-6)
    y3 = torch.nn.functional.rms_norm(h1 + h2, (32,), w3_r, 1e-6)
    out_r = (res_r + y3) * scale
    out_r.backward(g)
    assert torch.equal(out, out_r)
    for got, ref in (
        (m1.grad, m1_r.grad),
        (m2.grad, m2_r.grad),
        (res.grad, res_r.grad),
        (w1.grad, w1_r.grad),
        (w2.grad, w2_r.grad),
        (w3.grad, w3_r.grad),
    ):
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
