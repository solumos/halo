#!/usr/bin/env python
"""Fused MLA Q-RoPE + llama-4 scale and KV-RoPE + expand kernels against Mistral4's eager upstream ops, forward and
backward, under Triton's interpreter in a fresh process."""

from __future__ import annotations

import pytest
import torch
import triton
from transformers.models.mistral4.modeling_mistral4 import Mistral4Attention
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.mla_rotary import (
    _mla_qkv_rope_scale_expand_bwd_kernel,
    _mla_qkv_rope_scale_expand_fwd_kernel,
    _pack_dw_kv_b,
    _pack_dw_kv_b_kernel,
    _split_w_kv_b_kernel,
)
from halo.models.attention import backend_setup as backend_setup_mod
from halo.models.families import mistral4 as mistral4_family
from halo.models.families.mistral4 import patch_mistral4_attention
from tests.common.repo import probe_findings

_MARKER = "MLA_ROTARY_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from transformers.models.mistral4.modeling_mistral4 import (
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_interleave,
    get_llama_4_attn_scale,
)
from halo.kernels.mla_rotary import mla_kv_rope_expand, mla_q_rope_scale, mla_qkv_rope_scale_expand


def eager_q_rope_scale(q, cos, sin, pos, d_nope, d_rope, beta, orig_max_pe, interleave):
    q_bhsd = q.transpose(1, 2)
    q_pass, q_rot = torch.split(q_bhsd, [d_nope, d_rope], dim=-1)
    dummy_k = torch.zeros_like(q_rot[:, :1])
    if interleave:
        q_rot, _ = apply_rotary_pos_emb_interleave(q_rot, dummy_k, cos, sin)
    else:
        q_rot, _ = apply_rotary_pos_emb(q_rot, dummy_k, cos, sin)
    out = torch.cat((q_pass, q_rot), dim=-1)
    out = out * get_llama_4_attn_scale(pos, beta, orig_max_pe).to(out.dtype)
    return out.transpose(1, 2)


def eager_kv_rope_expand(kv_b, k_rot, cos, sin, d_nope, d_rope, d_v, interleave):
    bsz, seq, heads, _ = kv_b.shape
    k_rot_4d = k_rot.view(bsz, 1, seq, d_rope)
    dummy_q = torch.zeros_like(k_rot_4d)
    if interleave:
        _, k_rot_emb = apply_rotary_pos_emb_interleave(dummy_q, k_rot_4d, cos, sin)
    else:
        _, k_rot_emb = apply_rotary_pos_emb(dummy_q, k_rot_4d, cos, sin)
    kv_bhsd = kv_b.transpose(1, 2)
    k_nope, v = torch.split(kv_bhsd, [d_nope, d_v], dim=-1)
    k = torch.cat((k_nope, k_rot_emb.expand(-1, heads, -1, -1)), dim=-1)
    return k.transpose(1, 2), v.transpose(1, 2)


findings = []
torch.manual_seed(0)
beta, orig_max_pe = 0.1, 8
# Cover ragged (EVEN_DIMS=False), 8-head (HEAD_TILE=8), and 16-head (HEAD_TILE=16) paths.
for heads, d_nope, d_rope, d_v in ((10, 16, 16, 24), (8, 16, 32, 16), (16, 16, 32, 16)):
    for interleave in (True, False):
        for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
            bsz, seq = 2, 11
            q0 = torch.randn(bsz, seq, heads, d_nope + d_rope, dtype=dtype)
            kv0 = torch.randn(bsz, seq, heads, d_nope + d_v, dtype=dtype)
            # Non-contiguous slice mirroring `torch.split(compressed_kv, ...)` in Mistral4Attention.
            compressed = torch.randn(bsz, seq, 32 + d_rope, dtype=dtype)
            kr0 = compressed[..., 32:]
            assert not kr0.is_contiguous()
            angles = torch.randn(1, seq, d_rope // 2, dtype=torch.float32)
            emb = torch.cat((angles, angles), dim=-1)
            cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)
            # Span both inside and past orig_max_pe so llama-4 scale != 1.0 is exercised.
            pos = torch.arange(seq, dtype=torch.long).unsqueeze(0).expand(bsz, seq).contiguous()
            pos[1] += orig_max_pe

            qf, qe = q0.clone().requires_grad_(True), q0.clone().requires_grad_(True)
            out_f = mla_q_rope_scale(
                qf,
                cos,
                sin,
                pos,
                d_nope=d_nope,
                d_rope=d_rope,
                beta=beta,
                orig_max_pe=orig_max_pe,
                interleave=interleave,
            )
            out_e = eager_q_rope_scale(qe, cos, sin, pos, d_nope, d_rope, beta, orig_max_pe, interleave)
            dy = torch.randn_like(out_e)
            out_f.backward(dy)
            out_e.backward(dy)
            if not torch.allclose(out_f.detach(), out_e.detach(), atol=atol, rtol=rtol):
                findings.append(f"q fwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(qf.grad, qe.grad, atol=atol, rtol=rtol):
                findings.append(f"q bwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")

            kvf, kve = kv0.clone().requires_grad_(True), kv0.clone().requires_grad_(True)
            cf, ce = compressed.clone().requires_grad_(True), compressed.clone().requires_grad_(True)
            krf, kre = cf[..., 32:], ce[..., 32:]
            kf, vf = mla_kv_rope_expand(
                kvf, krf, cos, sin, d_nope=d_nope, d_rope=d_rope, d_v=d_v, interleave=interleave
            )
            ke, ve = eager_kv_rope_expand(kve, kre, cos, sin, d_nope, d_rope, d_v, interleave)
            dk, dv = torch.randn_like(ke), torch.randn_like(ve)
            (kf * dk).sum().add((vf * dv).sum()).backward()
            (ke * dk).sum().add((ve * dv).sum()).backward()
            if not torch.allclose(kf.detach(), ke.detach(), atol=atol, rtol=rtol):
                findings.append(f"k fwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(vf.detach(), ve.detach(), atol=0, rtol=0):
                findings.append(f"v fwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(kvf.grad, kve.grad, atol=atol, rtol=rtol):
                findings.append(f"kv_b bwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            # Summing >=16 bf16 heads into k_rot differs from eager's bf16-accumulated sum by ~1-2 ULPs (fp32 stays 1e-5).
            krot_atol = 5e-2 if (dtype == torch.bfloat16 and heads >= 16) else atol
            if not torch.allclose(cf.grad[..., 32:], ce.grad[..., 32:], atol=krot_atol, rtol=rtol):
                findings.append(f"k_rot bwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")

            q3 = q0.clone().requires_grad_(True)
            kv3 = kv0.clone().requires_grad_(True)
            c3 = compressed.clone().requires_grad_(True)
            q3_o, k3_o, v3_o = mla_qkv_rope_scale_expand(
                q3,
                kv3,
                c3[..., 32:],
                cos,
                sin,
                pos,
                d_nope=d_nope,
                d_rope=d_rope,
                d_v=d_v,
                beta=beta,
                orig_max_pe=orig_max_pe,
                interleave=interleave,
            )
            ((q3_o * dy).sum() + (k3_o * dk).sum() + (v3_o * dv).sum()).backward()
            if not torch.allclose(q3_o.detach(), out_e.detach(), atol=atol, rtol=rtol):
                findings.append(f"qkv q fwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(k3_o.detach(), ke.detach(), atol=atol, rtol=rtol):
                findings.append(f"qkv k fwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(v3_o.detach(), ve.detach(), atol=0, rtol=0):
                findings.append(f"qkv v fwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(q3.grad, qe.grad, atol=atol, rtol=rtol):
                findings.append(f"qkv q bwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(kv3.grad, kve.grad, atol=atol, rtol=rtol):
                findings.append(f"qkv kv_b bwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(c3.grad[..., 32:], ce.grad[..., 32:], atol=krot_atol, rtol=rtol):
                findings.append(f"qkv k_rot bwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")

            # in_place_q + zero_copy_v + in_place_dq + no_grad mirror Mistral4Attention's direct BSHD flash path.
            with torch.no_grad():
                q_ng, k_ng, v_ng = mla_qkv_rope_scale_expand(
                    q0.clone(),
                    kv0.clone(),
                    compressed[..., 32:],
                    cos,
                    sin,
                    pos,
                    d_nope=d_nope,
                    d_rope=d_rope,
                    d_v=d_v,
                    beta=beta,
                    orig_max_pe=orig_max_pe,
                    interleave=interleave,
                    in_place_q=True,
                    zero_copy_v=True,
                )
            if not (
                torch.allclose(q_ng, out_e.detach(), atol=atol, rtol=rtol)
                and torch.allclose(k_ng, ke.detach(), atol=atol, rtol=rtol)
                and torch.allclose(v_ng, ve.detach(), atol=0, rtol=0)
            ):
                findings.append(f"qkv no_grad mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")

            q_in_base = q0.clone().requires_grad_(True)
            kv_in_base = kv0.clone().requires_grad_(True)
            c_ip = compressed.clone().requires_grad_(True)
            q_ip_out, k_ip_out, v_ip_out = mla_qkv_rope_scale_expand(
                q_in_base + 0,
                kv_in_base + 0,
                c_ip[..., 32:],
                cos,
                sin,
                pos,
                d_nope=d_nope,
                d_rope=d_rope,
                d_v=d_v,
                beta=beta,
                orig_max_pe=orig_max_pe,
                interleave=interleave,
                in_place_q=True,
                zero_copy_v=True,
            )
            if v_ip_out.is_contiguous():
                findings.append(f"zero_copy_v unexpectedly copied V heads={{heads}}")
            dy_ip = dy.clone()
            torch.autograd.backward((q_ip_out, k_ip_out, v_ip_out), (dy_ip, dk, dv))
            if not torch.allclose(q_ip_out.detach(), out_e.detach(), atol=atol, rtol=rtol):
                findings.append(f"ip q fwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(k_ip_out.detach(), ke.detach(), atol=atol, rtol=rtol):
                findings.append(f"ip k fwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(v_ip_out.detach(), ve.detach(), atol=0, rtol=0):
                findings.append(f"ip v fwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(q_in_base.grad, qe.grad, atol=atol, rtol=rtol):
                findings.append(f"ip q bwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(kv_in_base.grad, kve.grad, atol=atol, rtol=rtol):
                findings.append(f"ip kv_b bwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")
            if not torch.allclose(c_ip.grad[..., 32:], ce.grad[..., 32:], atol=krot_atol, rtol=rtol):
                findings.append(f"ip k_rot bwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}")

            # Partial-grad backward (q only) exercises the fallback branch without materializing unused KV grads.
            q_only = q0.clone().requires_grad_(True)
            kv_only = kv0.clone().requires_grad_(True)
            c_only = compressed.clone().requires_grad_(True)
            qo_out, _, _ = mla_qkv_rope_scale_expand(
                q_only,
                kv_only,
                c_only[..., 32:],
                cos,
                sin,
                pos,
                d_nope=d_nope,
                d_rope=d_rope,
                d_v=d_v,
                beta=beta,
                orig_max_pe=orig_max_pe,
                interleave=interleave,
            )
            qo_out.backward(dy)
            if not torch.allclose(q_only.grad, qe.grad, atol=atol, rtol=rtol):
                findings.append(
                    f"qkv partial-q bwd mismatch heads={{heads}} interleave={{interleave}} dtype={{dtype}}"
                )
            if kv_only.grad is not None or c_only.grad is not None:
                findings.append(f"qkv partial-q populated unused KV grads heads={{heads}} interleave={{interleave}}")

print({_MARKER!r} + "|".join(findings))
"""


def test_mla_rotary_kernels_match_mistral4_eager_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


def test_patch_mistral4_attention_is_idempotent():
    original_forward = Mistral4Attention.forward
    try:
        patch_mistral4_attention()
        patched = Mistral4Attention.forward
        assert patched is not original_forward
        assert getattr(patched, "_halo_mistral4_mla_kernels", False)
        patch_mistral4_attention()
        assert Mistral4Attention.forward is patched
    finally:
        Mistral4Attention.forward = original_forward


def test_resolve_direct_flash_accepts_inert_and_single_doc_varlen_kwargs(monkeypatch):
    dummy_flash = object()
    dummy_varlen = object()
    monkeypatch.setattr(
        backend_setup_mod,
        "_direct_flash_backend",
        lambda impl: (dummy_flash, dummy_varlen, True, True, True, True),
    )
    monkeypatch.setattr(
        mistral4_family.mistral4_modeling.ALL_ATTENTION_FUNCTIONS,
        "get_interface",
        lambda impl, default=None: mistral4_family.flash_attention_forward,
    )
    packed_checks = []
    monkeypatch.setattr(
        backend_setup_mod.flash_utils,
        "_is_packed_sequence",
        lambda pos, bs: packed_checks.append((pos, bs)) or False,
    )

    mod = type(
        "Mod",
        (),
        {
            "training": True,
            "attention_dropout": 0.0,
            "qk_head_dim": 128,
            "v_head_dim": 128,
            "is_causal": True,
            "scaling": 0.088,
            "config": type("Cfg", (), {"_attn_implementation": "flash_attention_4"})(),
        },
    )()
    fake_q = type("FakeCudaQ", (), {"is_cuda": True, "dtype": torch.bfloat16})()
    pos = torch.arange(16).unsqueeze(0)
    cu = torch.tensor([0, 16], dtype=torch.int32)

    # Decoder-layer inert kwargs + Halo B=1 single-doc varlen markers resolve directly without _is_packed_sequence.
    res = mistral4_family._resolve_direct_flash(
        mod,
        None,
        pos,
        1,
        16,
        fake_q,
        {
            "use_cache": False,
            "cache_position": torch.arange(16),
            "output_attentions": False,
            "cu_seq_lens_q": cu,
            "cu_seq_lens_k": cu,
            "max_length_q": 16,
            "max_length_k": 16,
        },
    )
    assert res is not None and res[0] is dummy_flash and res[2] is False and packed_checks == []

    # CPU multi-doc packed cu_seq_lens falls back safely; CUDA bounds resolve directly to 3-D varlen FlashAttention.
    cu_packed = torch.tensor([0, 8, 16], dtype=torch.int32)
    packed_kw = {"cu_seq_lens_q": cu_packed, "cu_seq_lens_k": cu_packed, "max_length_q": 8, "max_length_k": 8}
    assert mistral4_family._resolve_direct_flash(mod, None, pos, 1, 16, fake_q, packed_kw) is None
    monkeypatch.setattr(backend_setup_mod, "_extract_varlen_bounds", lambda _kw: (cu_packed, cu_packed, 8, 8))
    res_varlen = mistral4_family._resolve_direct_flash(mod, None, pos, 1, 16, fake_q, packed_kw)
    assert res_varlen is not None and res_varlen[0] is dummy_varlen and res_varlen[2] is True

    # output_attentions=True or unsupported kwargs fall back safely to None.
    assert mistral4_family._resolve_direct_flash(mod, None, pos, 1, 16, fake_q, {"output_attentions": True}) is None
    assert mistral4_family._resolve_direct_flash(mod, None, pos, 1, 16, fake_q, {"sliding_window": 128}) is None


def test_mla_kv_proj_fused_backward_matches_eager_for_single_and_multi_batch():
    """Fused ``mla_kv_proj_qkv_rope_scale_expand`` matches eager ``F.linear`` + ``mla_qkv_rope_scale_expand``
    for both ``B=1`` (``SINGLE_BATCH=True``) and ``B=2`` (``SINGLE_BATCH=False``) without copying ``dv``."""
    probe = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.kernels.mla_rotary import mla_kv_proj_qkv_rope_scale_expand, mla_qkv_rope_scale_expand

torch.manual_seed(11)
H, d_nope, d_rope, d_v, kv_rank = 8, 16, 16, 32, 24
for bsz in (1, 2):
    S = 5
    q_ref = torch.randn(bsz, S, H, d_nope + d_rope, dtype=torch.bfloat16, requires_grad=True)
    kv_ref = torch.randn(bsz, S, kv_rank, dtype=torch.bfloat16, requires_grad=True)
    w_ref = torch.randn(H * (d_nope + d_v), kv_rank, dtype=torch.bfloat16, requires_grad=True)
    kr_ref = torch.randn(bsz, S, d_rope, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.randn(bsz, S, d_rope, dtype=torch.bfloat16)
    sin = torch.randn(bsz, S, d_rope, dtype=torch.bfloat16)
    pos = torch.arange(S, dtype=torch.long).unsqueeze(0).expand(bsz, S).contiguous()

    kv_b_ref = F.linear(kv_ref, w_ref).view(bsz, S, H, d_nope + d_v)
    oq_r, ok_r, ov_r = mla_qkv_rope_scale_expand(
        q_ref, kv_b_ref, kr_ref, cos, sin, pos,
        d_nope=d_nope, d_rope=d_rope, d_v=d_v, beta=0.1, orig_max_pe=16384, interleave=True,
    )
    gq, gk, gv = torch.randn_like(oq_r), torch.randn_like(ok_r), torch.randn_like(ov_r)
    ((oq_r * gq).sum() + (ok_r * gk).sum() + (ov_r * gv).sum()).backward()

    q_f = q_ref.detach().clone().requires_grad_(True)
    kv_f = kv_ref.detach().clone().requires_grad_(True)
    w_f = w_ref.detach().clone().requires_grad_(True)
    kr_f = kr_ref.detach().clone().requires_grad_(True)
    oq_f, ok_f, ov_f = mla_kv_proj_qkv_rope_scale_expand(
        q_f + 0, kv_f, w_f, kr_f, cos, sin, pos,
        d_nope=d_nope, d_rope=d_rope, d_v=d_v, beta=0.1, orig_max_pe=16384, interleave=True,
        in_place_q=True, zero_copy_v=True,
    )
    ((oq_f * gq).sum() + (ok_f * gk).sum() + (ov_f * gv).sum()).backward()

    assert torch.equal(oq_f, oq_r) and torch.equal(ok_f, ok_r) and torch.equal(ov_f, ov_r)
    assert torch.allclose(q_f.grad, q_ref.grad, atol=1e-2, rtol=1e-2)
    assert torch.allclose(kv_f.grad, kv_ref.grad, atol=2e-2, rtol=2e-2)
    assert torch.allclose(w_f.grad, w_ref.grad, atol=2e-2, rtol=2e-2)
    assert torch.allclose(kr_f.grad, kr_ref.grad, atol=1e-2, rtol=1e-2)
print("MLA_KV_PROJ_FUSED_PASS")
"""
    assert probe_findings(probe, "MLA_KV_PROJ_FUSED_PASS") == []


def test_mla_unified_fwd_bwd_matches_role_split_interpreted():
    """Unified 1-CTA/token forward and backward (``N_HEAD_TILES=1``, ``UNIFIED=True``, coalesced rotary stores)
    match the multi-tile path bit-for-bit across single/multi batch, interleaved/split RoPE, llama-4 scaling, and
    ``skip_dv_copy``."""
    probe = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import halo.kernels.mla_rotary as mla

torch.manual_seed(17)
H, d_nope, d_rope, d_v, d_kv = 16, 16, 32, 32, 24
assert mla._mla_qkv_launch_shape(H, d_nope, d_rope, d_v)[3] is True, "even_dims must be True to engage unified path"
for bsz, S in ((1, 6), (2, 6), (2, 8)):
    for interleave in (True, False):
        q = torch.randn(bsz, S, H, d_nope + d_rope, dtype=torch.bfloat16)
        kv_b = torch.randn(bsz, S, H, d_nope + d_v, dtype=torch.bfloat16)
        kv_pass = torch.randn(bsz, S, d_kv, dtype=torch.bfloat16)
        w_kv_b = torch.randn(H * (d_nope + d_v), d_kv, dtype=torch.bfloat16) * 0.1
        kr = torch.randn(bsz, S, d_rope, dtype=torch.bfloat16)
        cos = torch.randn(bsz, S, d_rope, dtype=torch.bfloat16)
        sin = torch.randn(bsz, S, d_rope, dtype=torch.bfloat16)
        # Include positions >= orig_max_pe so non-unit llama-4 scaling is exercised.
        pos = torch.arange(S, dtype=torch.long).unsqueeze(0).expand(bsz, S).contiguous()
        gq = torch.randn(bsz, S, H, d_nope + d_rope, dtype=torch.bfloat16)
        gk = torch.randn(bsz, S, H, d_nope + d_rope, dtype=torch.bfloat16)
        gv = torch.randn(bsz, S, H, d_v, dtype=torch.bfloat16)
        grads = {}
        outs = {}
        for unified in (False, True):
            mla._use_unified_fwd = unified
            mla._use_unified_bwd = unified
            qi = q.clone().requires_grad_(True)
            kvi = kv_b.clone().requires_grad_(True)
            kri = kr.clone().requires_grad_(True)
            oq, ok, ov = mla.mla_qkv_rope_scale_expand(
                qi, kvi, kri, cos, sin, pos,
                d_nope=d_nope, d_rope=d_rope, d_v=d_v, beta=0.1, orig_max_pe=4, interleave=interleave,
            )
            outs[unified] = (oq.detach(), ok.detach(), ov.detach())
            torch.autograd.backward((oq, ok, ov), (gq, gk, gv))
            grads[unified] = (qi.grad, kvi.grad, kri.grad)
        for a, b in zip(outs[False], outs[True], strict=True):
            assert torch.equal(a, b), f"unified fwd mismatch bsz={bsz} interleave={interleave}"
        for a, b in zip(grads[False], grads[True], strict=True):
            assert torch.equal(a, b), f"unified bwd mismatch bsz={bsz} interleave={interleave}"

        # Also exercise skip_dv_copy=True, in_place_q=True, zero_copy_v=True via mla_kv_proj_qkv_rope_scale_expand.
        outs_f, grads_f = {}, {}
        for unified in (False, True):
            mla._use_unified_fwd = unified
            mla._use_unified_bwd = unified
            qi = q.clone().requires_grad_(True)
            kvpi = kv_pass.clone().requires_grad_(True)
            wi = w_kv_b.clone().requires_grad_(True)
            kri = kr.clone().requires_grad_(True)
            oq, ok, ov = mla.mla_kv_proj_qkv_rope_scale_expand(
                qi + 0, kvpi, wi, kri, cos, sin, pos,
                d_nope=d_nope, d_rope=d_rope, d_v=d_v, beta=0.1, orig_max_pe=4,
                interleave=interleave, in_place_q=True, zero_copy_v=True,
            )
            outs_f[unified] = (oq.detach(), ok.detach(), ov.detach())
            torch.autograd.backward((oq, ok, ov), (gq, gk, gv))
            grads_f[unified] = (qi.grad, kvpi.grad, wi.grad, kri.grad)
        for a, b in zip(outs_f[False], outs_f[True], strict=True):
            assert torch.equal(a, b), f"fused unified fwd mismatch bsz={bsz} interleave={interleave}"
        for a, b in zip(grads_f[False], grads_f[True], strict=True):
            assert torch.equal(a, b), f"fused unified bwd mismatch bsz={bsz} interleave={interleave}"
print("MLA_UNIFIED_BWD_PASS")
"""
    assert probe_findings(probe, "MLA_UNIFIED_BWD_PASS") == []


@pytest.mark.parametrize("capability", [90, 100, 103])
@pytest.mark.parametrize("skip_dv_copy", [True, False], ids=["skip_dv", "copy_dv"])
@pytest.mark.parametrize("in_place_dq", [False, True], ids=["oop_dq", "ip_dq"])
@pytest.mark.parametrize("unit_scale", [False, True], ids=["dyn_scale", "unit_scale"])
def test_mla_unified_bwd_sm90_sm100_sm103_zero_spills(capability, skip_dv_copy, in_place_dq, unit_scale):
    """Mistral 4 unified 1-CTA/token backward compiles with 0 ``.local`` spills on SM90/100/103 across dynamic and
    ``UNIT_SCALE=True`` (4-warp in-place) specializations."""
    src = ASTSource(
        fn=_mla_qkv_rope_scale_expand_bwd_kernel,
        signature={
            "dq_out_ptr": "*bf16",
            "dk_out_ptr": "*bf16",
            "dv_out_ptr": "*bf16",
            "cos_ptr": "*bf16",
            "sin_ptr": "*bf16",
            "pos_ptr": "*i64",
            "dq_ptr": "*bf16",
            "dkv_b_ptr": "*bf16",
            "dk_rot_ptr": "*bf16",
            "seq_len": "i32",
            "seq_shift": "i32",
            "cos_b_stride": "i32",
            "cos_s_stride": "i32",
            "sin_b_stride": "i32",
            "sin_s_stride": "i32",
            "pos_b_stride": "i32",
            "pos_s_stride": "i32",
            "beta": "fp32",
            "orig_max_pe": "fp32",
        },
        constexprs={
            "NUM_HEADS": 32,
            "D_NOPE": 64,
            "D_ROPE": 64,
            "D_V": 128,
            "INTERLEAVE": True,
            "SINGLE_BATCH": True,
            "SKIP_DV_COPY": skip_dv_copy,
            "EVEN_DIMS": True,
            "EVEN_REDUCE": True,
            "HEAD_TILE": 32,
            "N_HEAD_TILES": 1,
            "REDUCE_TILE": 32,
            "BLOCK_NOPE": 64,
            "BLOCK_ROPE_HALF": 32,
            "BLOCK_V": 128,
            "UNIFIED": True,
            "POW2_SEQ": False,
            "IN_PLACE_DQ": in_place_dq,
            "UNIT_SCALE": unit_scale,
        },
    )
    num_warps = 4 if (unit_scale and in_place_dq) else 8
    compiled = triton.compile(src, target=GPUTarget("cuda", capability, 32), options={"num_warps": num_warps})
    assert ".local" not in compiled.asm["ptx"], (
        f"SM{capability} unified MLA bwd (in_place_dq={in_place_dq}, unit_scale={unit_scale}) spilled to .local"
    )


@pytest.mark.parametrize("capability", [90, 100, 103])
@pytest.mark.parametrize("zero_copy_v", [True, False], ids=["zero_v", "copy_v"])
@pytest.mark.parametrize("skip_q", [False, True], ids=["full_qkv", "skip_q"])
@pytest.mark.parametrize("unit_scale", [False, True], ids=["dyn_scale", "unit_scale"])
def test_mla_unified_fwd_sm90_sm100_sm103_zero_spills(capability, zero_copy_v, skip_q, unit_scale):
    """Mistral 4 unified 1-CTA/token forward compiles with 0 ``.local`` spills on SM90/100/103 for both dynamic and
    ``UNIT_SCALE=True`` (4-warp in-place) specializations."""
    eff_unit_scale = unit_scale and not skip_q
    in_place_q = not skip_q
    src = ASTSource(
        fn=_mla_qkv_rope_scale_expand_fwd_kernel,
        signature={
            "q_ptr": "*bf16",
            "kv_b_ptr": "*bf16",
            "k_rot_ptr": "*bf16",
            "cos_ptr": "*bf16",
            "sin_ptr": "*bf16",
            "pos_ptr": "*i64",
            "q_out_ptr": "*bf16",
            "k_out_ptr": "*bf16",
            "v_out_ptr": "*bf16",
            "seq_len": "i32",
            "seq_shift": "i32",
            "kr_b_stride": "i32",
            "kr_s_stride": "i32",
            "cos_b_stride": "i32",
            "cos_s_stride": "i32",
            "sin_b_stride": "i32",
            "sin_s_stride": "i32",
            "pos_b_stride": "i32",
            "pos_s_stride": "i32",
            "beta": "fp32",
            "orig_max_pe": "fp32",
        },
        constexprs={
            "NUM_HEADS": 32,
            "D_NOPE": 64,
            "D_ROPE": 64,
            "D_V": 128,
            "INTERLEAVE": True,
            "IN_PLACE_Q": in_place_q,
            "ZERO_COPY_V": zero_copy_v,
            "SINGLE_BATCH": True,
            "EVEN_DIMS": True,
            "HEAD_TILE": 32,
            "N_HEAD_TILES": 1,
            "BLOCK_NOPE": 64,
            "BLOCK_ROPE_HALF": 32,
            "BLOCK_V": 128,
            "POW2_SEQ": False,
            "SKIP_Q": skip_q,
            "UNIT_SCALE": eff_unit_scale,
        },
    )
    num_warps = 4 if (eff_unit_scale and in_place_q) else 8
    compiled = triton.compile(src, target=GPUTarget("cuda", capability, 32), options={"num_warps": num_warps})
    assert ".local" not in compiled.asm["ptx"], (
        f"SM{capability} unified MLA fwd (skip_q={skip_q}, unit_scale={eff_unit_scale}) spilled to .local"
    )


def test_pack_dw_kv_b_cpu_fallback_parity():
    """CPU fallback of _pack_dw_kv_b matches torch.cat((dw_k, dw_v), dim=1).view_as(w_kv_b)."""
    torch.manual_seed(11)
    num_heads, d_nope, d_v, kv_rank = 4, 16, 32, 64
    dw_k = torch.randn(num_heads, d_nope, kv_rank, dtype=torch.bfloat16)
    dw_v = torch.randn(num_heads, d_v, kv_rank, dtype=torch.bfloat16)
    out = _pack_dw_kv_b(dw_k, dw_v, num_heads, d_nope, d_v, (num_heads * (d_nope + d_v), kv_rank))
    ref = torch.cat((dw_k, dw_v), dim=1).view(num_heads * (d_nope + d_v), kv_rank)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("capability", [90, 100, 103])
def test_wave_s8_57_mla_coalesced_bwd_and_split_pack_zero_ptx_spills(capability: int):
    """Coalesced 256B dk_out bwd and BLOCK_R=16 split/pack kernels compile with zero .local spills on SM90/100/103."""
    target = GPUTarget("cuda", capability, 32)
    bwd_src = ASTSource(
        fn=_mla_qkv_rope_scale_expand_bwd_kernel,
        signature={
            "dq_out_ptr": "*bf16",
            "dk_out_ptr": "*bf16",
            "dv_out_ptr": "*bf16",
            "cos_ptr": "*bf16",
            "sin_ptr": "*bf16",
            "pos_ptr": "*i64",
            "dq_ptr": "*bf16",
            "dkv_b_ptr": "*bf16",
            "dk_rot_ptr": "*bf16",
            "seq_len": "i32",
            "seq_shift": "i32",
            "cos_b_stride": "i64",
            "cos_s_stride": "i64",
            "sin_b_stride": "i64",
            "sin_s_stride": "i64",
            "pos_b_stride": "i64",
            "pos_s_stride": "i64",
            "beta": "fp32",
            "orig_max_pe": "fp32",
        },
        constexprs={
            "NUM_HEADS": 32,
            "D_NOPE": 64,
            "D_ROPE": 64,
            "D_V": 128,
            "INTERLEAVE": True,
            "SINGLE_BATCH": True,
            "SKIP_DV_COPY": True,
            "EVEN_DIMS": True,
            "EVEN_REDUCE": True,
            "HEAD_TILE": 32,
            "N_HEAD_TILES": 1,
            "REDUCE_TILE": 32,
            "BLOCK_NOPE": 64,
            "BLOCK_ROPE_HALF": 32,
            "BLOCK_V": 128,
            "UNIFIED": True,
            "POW2_SEQ": False,
            "IN_PLACE_DQ": True,
            "UNIT_SCALE": True,
        },
    )
    compiled_bwd = triton.compile(bwd_src, target=target, options={"num_warps": 4})
    assert ".local" not in compiled_bwd.asm["ptx"], f"SM{capability} coalesced MLA bwd spilled to .local"

    for fn, sig in (
        (
            _split_w_kv_b_kernel,
            {"w_ptr": "*bf16", "wk_ptr": "*bf16", "wv_ptr": "*bf16", "d_nope": "i32", "d_v": "i32", "kv_rank": "i32"},
        ),
        (
            _pack_dw_kv_b_kernel,
            {
                "dwk_ptr": "*bf16",
                "dwv_ptr": "*bf16",
                "dw_ptr": "*bf16",
                "d_nope": "i32",
                "d_v": "i32",
                "kv_rank": "i32",
            },
        ),
    ):
        src = ASTSource(fn=fn, signature=sig, constexprs={"BLOCK_R": 16, "BLOCK_K": 512, "EVEN_K": True})
        comp = triton.compile(src, target=target, options={"num_warps": 4})
        assert ".local" not in comp.asm["ptx"], f"SM{capability} {fn.__name__} spilled to .local"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
