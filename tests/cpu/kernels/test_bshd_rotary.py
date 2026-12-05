#!/usr/bin/env python
"""In-place BSHD half-width rotary embedding kernel (packed QKV and separate Q/K) against GptOss upstream
``apply_rotary_pos_emb`` and native-bf16 Liger arithmetic under Triton's interpreter, plus guard checks."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.bshd_rotary import supports_bshd_qk_rotary, supports_bshd_qkv_rotary
from tests.common.repo import probe_findings

_MARKER = "BSHD_ROTARY_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from transformers.models.gpt_oss.modeling_gpt_oss import apply_rotary_pos_emb
from halo.kernels.bshd_rotary import bshd_qk_half_rotary_inplace, bshd_qkv_half_rotary_inplace


def native_dtype_rotary(x_bshd, cos, sin):
    # Matches LigerRopeFunction's native cos.dtype rounding (bf16 * bf16 - bf16 * bf16).
    c = cos.unsqueeze(2) if cos.ndim == 3 else cos.unsqueeze(0).unsqueeze(2)
    s = sin.unsqueeze(2) if sin.ndim == 3 else sin.unsqueeze(0).unsqueeze(2)
    half = x_bshd.shape[-1] // 2
    c = c[..., :half]
    s = s[..., :half]
    x1, x2 = x_bshd[..., :half].to(c.dtype), x_bshd[..., half:].to(c.dtype)
    y1 = (x1 * c - x2 * s).to(x_bshd.dtype)
    y2 = (x2 * c + x1 * s).to(x_bshd.dtype)
    return torch.cat((y1, y2), dim=-1)


findings = []
torch.manual_seed(0)

cases = [
    ("gpt_oss_even", 2, 7, 20, 4, 64, "3d_full"),
    ("odd_half_dim", 2, 5, 18, 6, 24, "3d_bcast"),
    ("2d_cos_sin", 2, 5, 16, 8, 32, "2d"),
    ("full_width_cos", 1, 6, 16, 4, 32, "3d_wide"),
]

for name, bsz, seq, h_q, h_k, d_head, cos_mode in cases:
    half = d_head // 2
    for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
        q0 = torch.randn(bsz, seq, h_q, d_head, dtype=dtype)
        k0 = torch.randn(bsz, seq, h_k, d_head, dtype=dtype)
        v0 = torch.randn(bsz, seq, h_k, d_head, dtype=dtype)
        if cos_mode == "3d_full":
            angles = torch.randn(bsz, seq, half, dtype=torch.float32)
            cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
            ref_cos, ref_sin = cos, sin
        elif cos_mode == "3d_bcast":
            angles = torch.randn(1, seq, half, dtype=torch.float32)
            cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
            ref_cos, ref_sin = cos.expand(bsz, seq, half), sin.expand(bsz, seq, half)
        elif cos_mode == "2d":
            angles = torch.randn(seq, half, dtype=torch.float32)
            cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
            ref_cos = cos.unsqueeze(0).expand(bsz, seq, half)
            ref_sin = sin.unsqueeze(0).expand(bsz, seq, half)
        else:
            angles = torch.randn(bsz, seq, half, dtype=torch.float32)
            c_half, s_half = angles.cos().to(dtype), angles.sin().to(dtype)
            cos = torch.cat((c_half, c_half), dim=-1)
            sin = torch.cat((s_half, s_half), dim=-1)
            ref_cos, ref_sin = c_half, s_half

        # Reference 1: upstream transformers apply_rotary_pos_emb.
        q_ref = q0.clone().requires_grad_(True)
        k_ref = k0.clone().requires_grad_(True)
        q_ref_out, k_ref_out = apply_rotary_pos_emb(q_ref.transpose(1, 2), k_ref.transpose(1, 2), ref_cos, ref_sin)
        q_ref_bshd, k_ref_bshd = q_ref_out.transpose(1, 2), k_ref_out.transpose(1, 2)

        # Reference 2: native cos.dtype rounding (LigerRopeFunction exact semantics).
        q_nat = native_dtype_rotary(q0, cos, sin)
        k_nat = native_dtype_rotary(k0, cos, sin)

        gq = torch.randn_like(q_ref_bshd)
        gk = torch.randn_like(k_ref_bshd)
        gv = torch.randn_like(v0)
        ((q_ref_bshd * gq).sum() + (k_ref_bshd * gk).sum()).backward()

        # Path A: packed QKV in-place (before split).
        q_size, k_size, v_size = h_q * d_head, h_k * d_head, h_k * d_head
        qkv_leaf = torch.cat((q0.reshape(bsz, seq, q_size), k0.reshape(bsz, seq, k_size), v0.reshape(bsz, seq, v_size)), dim=-1).requires_grad_(True)
        qkv_in = qkv_leaf * 1.0  # non-leaf simulating F.linear output
        qkv_rot = bshd_qkv_half_rotary_inplace(qkv_in, cos, sin, h_q, h_k, d_head)
        qf_flat, kf_flat, vf_flat = qkv_rot.split((q_size, k_size, v_size), dim=-1)
        q_p, k_p, v_p = qf_flat.view(bsz, seq, h_q, d_head), kf_flat.view(bsz, seq, h_k, d_head), vf_flat.view(bsz, seq, h_k, d_head)

        if not torch.equal(v_p.detach(), v0):
            findings.append(f"{{name}} {{dtype}} packed_qkv: V slice was mutated")
        if dtype is torch.bfloat16 and (
            not torch.allclose(q_p.detach(), q_nat, atol=2e-2, rtol=2e-2)
            or not torch.allclose(k_p.detach(), k_nat, atol=2e-2, rtol=2e-2)
        ):
            findings.append(f"{{name}} {{dtype}} packed_qkv: bf16 output diverged from native-bf16 reference")

        ((q_p * gq).sum() + (k_p * gk).sum() + (v_p * gv).sum()).backward()
        dq_p, dk_p, dv_p = qkv_leaf.grad.split((q_size, k_size, v_size), dim=-1)
        if not torch.equal(dv_p.view(bsz, seq, h_k, d_head), gv):
            findings.append(f"{{name}} {{dtype}} packed_qkv: V grad corrupted")

        # Path B: separate Q and K in-place.
        q_leaf = q0.clone().requires_grad_(True)
        k_leaf = k0.clone().requires_grad_(True)
        q_s, k_s = bshd_qk_half_rotary_inplace(q_leaf * 1.0, k_leaf * 1.0, cos, sin)
        if not q_s.is_contiguous() or not k_s.is_contiguous():
            findings.append(f"{{name}} {{dtype}} sep_qk: output not contiguous BSHD")
        if torch.allclose(q_s.detach(), q0):
            findings.append(f"{{name}} {{dtype}} sep_qk: output unexpectedly equals unrotated input")
        if dtype is torch.bfloat16 and (
            not torch.allclose(q_s.detach(), q_nat, atol=2e-2, rtol=2e-2)
            or not torch.allclose(k_s.detach(), k_nat, atol=2e-2, rtol=2e-2)
        ):
            findings.append(f"{{name}} {{dtype}} sep_qk: bf16 output diverged from native-bf16 reference")
        ((q_s * gq).sum() + (k_s * gk).sum()).backward()

        for label, actual, expected in (
            ("qkv_q_fwd", q_p.detach(), q_ref_bshd.detach()),
            ("qkv_k_fwd", k_p.detach(), k_ref_bshd.detach()),
            ("qkv_q_bwd", dq_p.view(bsz, seq, h_q, d_head), q_ref.grad),
            ("qkv_k_bwd", dk_p.view(bsz, seq, h_k, d_head), k_ref.grad),
            ("qk_q_fwd", q_s.detach(), q_ref_bshd.detach()),
            ("qk_k_fwd", k_s.detach(), k_ref_bshd.detach()),
            ("qk_q_bwd", q_leaf.grad, q_ref.grad),
            ("qk_k_bwd", k_leaf.grad, k_ref.grad),
        ):
            if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
                diff = (actual.float() - expected.float()).abs().max().item()
                findings.append(f"{{name}} {{dtype}} {{label}}: max_abs={{diff:.3e}}")

# Partial grad + zero-stride broadcast grad + no-grad bypass + empty seq.
q0 = torch.randn(1, 4, 18, 32, dtype=torch.float32)
k0 = torch.randn(1, 4, 4, 32, dtype=torch.float32)
angles = torch.randn(1, 4, 16, dtype=torch.float32)
cos, sin = angles.cos(), angles.sin()

q_only = q0.clone().requires_grad_(True)
q_out, _ = bshd_qk_half_rotary_inplace(q_only * 1.0, k0.clone(), cos, sin)
q_out.sum().backward()
q_ref = q0.clone().requires_grad_(True)
q_ref_out, _ = apply_rotary_pos_emb(q_ref.transpose(1, 2), k0.transpose(1, 2), cos, sin)
q_ref_out.sum().backward()
if not torch.allclose(q_only.grad, q_ref.grad, atol=1e-5, rtol=1e-5):
    findings.append("partial_q_only: grad mismatch")

with torch.no_grad():
    qn, kn = bshd_qk_half_rotary_inplace(q0.clone(), k0.clone(), cos, sin)
    if qn.requires_grad or kn.requires_grad:
        findings.append("no_grad: output unexpectedly requires grad")

qe = torch.empty(1, 0, 16, 32, dtype=torch.float32)
ke = torch.empty(1, 0, 4, 32, dtype=torch.float32)
ce = torch.empty(1, 0, 16, dtype=torch.float32)
qo_e, ko_e = bshd_qk_half_rotary_inplace(qe, ke, ce, ce)
if qo_e.shape != qe.shape or ko_e.shape != ke.shape:
    findings.append("empty_seq: output shape mismatch")

print({_MARKER!r} + "|".join(findings))
"""


def test_supports_bshd_rotary_guards():
    q = torch.randn(2, 8, 64, 64, dtype=torch.bfloat16)
    k = torch.randn(2, 8, 8, 64, dtype=torch.bfloat16)
    qkv = torch.randn(2, 8, (64 + 8 + 8) * 64, dtype=torch.bfloat16)
    cos = torch.randn(2, 8, 32, dtype=torch.bfloat16)
    sin = torch.randn(2, 8, 32, dtype=torch.bfloat16)

    assert supports_bshd_qk_rotary(q, k, cos, sin) is True
    assert supports_bshd_qk_rotary(q, k, cos[:1], sin[:1]) is True
    assert supports_bshd_qk_rotary(q, k, cos[0], sin[0]) is True
    assert supports_bshd_qkv_rotary(qkv, cos, sin, 64, 8, 64) is True

    # Reject mismatched dtypes, odd head_dim, wrong cos width, grad-requiring cos, or packed QKV too narrow.
    assert supports_bshd_qk_rotary(q, k.float(), cos, sin) is False
    assert supports_bshd_qk_rotary(q[..., :63], k[..., :63], cos[..., :31], sin[..., :31]) is False
    assert supports_bshd_qk_rotary(q, k, cos[..., :16], sin[..., :16]) is False
    assert supports_bshd_qk_rotary(q, k, cos.clone().requires_grad_(True), sin) is False
    assert supports_bshd_qkv_rotary(qkv[..., :4096], cos, sin, 64, 8, 64) is False


def test_bshd_rotary_inplace_matches_upstream_and_native_bf16_interpreted():
    findings = probe_findings(_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
