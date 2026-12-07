#!/usr/bin/env python
"""CPU tests for Gemma 4 hybrid 0-ULP triple-RMSNorm (unweighted router norm) and decoder-layer patch guards."""

from __future__ import annotations

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.gemma4_norms import (
    fused_geglu,
    fused_geglu_packed,
    fused_kv_shared_rmsnorm_bhsd,
    fused_residual_add_scale,
    fused_router_renorm_scale,
    supports_triple_rmsnorm,
    triple_rmsnorm,
)
from halo.models.families.gemma4 import (
    UPSTREAM_ATTENTION_FORWARD,
    UPSTREAM_DECODER_LAYER_FORWARD,
    _can_alias_cat2_dim0,
    _FusedMultiProjLinear,
    _FusedStackedLinear,
    _try_alias_cat2_dim0_no_grad,
    apply_gemma4_patches,
)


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


def test_fused_stacked_linear_zero_copy_alias_and_fallback():
    torch.manual_seed(7)
    buf = torch.randn(40, 24, dtype=torch.float32)
    # Non-zero storage_offset slice mimicking an FSDP2 flat all-gather buffer.
    w1_alias = buf[8:24].detach().requires_grad_(True)
    w2_alias = buf[24:40].detach().requires_grad_(True)
    assert _can_alias_cat2_dim0(w1_alias, w2_alias)
    with torch.no_grad():
        view = _try_alias_cat2_dim0_no_grad(w1_alias, w2_alias)
    assert view is not None and view.data_ptr() == w1_alias.data_ptr()
    assert torch.equal(view, torch.cat((w1_alias.detach(), w2_alias.detach()), dim=0))
    assert _try_alias_cat2_dim0_no_grad(w1_alias, w2_alias) is None  # refuses under grad_enabled

    class _FakeDTensor(torch.Tensor):
        def untyped_storage(self):
            raise RuntimeError("Cannot access storage of DTensor")

    w1_dt = w1_alias.detach().as_subclass(_FakeDTensor)
    w2_dt = w2_alias.detach().as_subclass(_FakeDTensor)
    assert not _can_alias_cat2_dim0(w1_dt, w2_dt)

    w1_sep = w1_alias.detach().clone().requires_grad_(True)
    w2_sep = w2_alias.detach().clone().requires_grad_(True)
    assert not _can_alias_cat2_dim0(w1_sep, w2_sep)

    x1 = torch.randn(2, 5, 24, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    go = torch.randn(2, 5, 32, dtype=torch.float32)

    out_alias = _FusedStackedLinear.apply(x1, w1_alias, w2_alias)
    out_sep = _FusedStackedLinear.apply(x2, w1_sep, w2_sep)
    assert torch.equal(out_alias, out_sep)
    out_alias.backward(go)
    out_sep.backward(go)
    assert torch.equal(x1.grad, x2.grad)
    assert torch.equal(w1_alias.grad, w1_sep.grad)
    assert torch.equal(w2_alias.grad, w2_sep.grad)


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
