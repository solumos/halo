#!/usr/bin/env python
"""Fused BSHD half-width rotary embedding kernel against GptOss upstream ``apply_rotary_pos_emb``, forward and
backward, under Triton's interpreter in a fresh process, plus contract/guard checks."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.bshd_rotary import supports_bshd_half_rotary
from tests.common.repo import probe_findings

_MARKER = "BSHD_ROTARY_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from transformers.models.gpt_oss.modeling_gpt_oss import apply_rotary_pos_emb
from halo.kernels.bshd_rotary import bshd_half_rotary_pos_emb

findings = []
torch.manual_seed(0)

# Exercise both EVEN_HALF=True (d_head=64, H_q=20 > HEAD_TILE=16, H_k=4 < HEAD_TILE) and EVEN_HALF=False (d_head=24).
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

        q_ref = q0.clone().requires_grad_(True)
        k_ref = k0.clone().requires_grad_(True)
        q_ref_out, k_ref_out = apply_rotary_pos_emb(q_ref.transpose(1, 2), k_ref.transpose(1, 2), ref_cos, ref_sin)
        q_ref_bshd = q_ref_out.transpose(1, 2)
        k_ref_bshd = k_ref_out.transpose(1, 2)

        q_fast = q0.clone().requires_grad_(True)
        k_fast = k0.clone().requires_grad_(True)
        q_fast_out, k_fast_out = bshd_half_rotary_pos_emb(q_fast, k_fast, cos, sin)

        if not q_fast_out.is_contiguous() or not k_fast_out.is_contiguous():
            findings.append(f"{{name}} {{dtype}}: output is not contiguous BSHD")
        if not q_fast_out.transpose(1, 2).transpose(1, 2).is_contiguous():
            findings.append(f"{{name}} {{dtype}}: BHSD->BSHD round-trip is not zero-copy contiguous")

        # Anti-vacuity: verify rotation actually changed the inputs.
        if torch.allclose(q_fast_out.detach(), q0):
            findings.append(f"{{name}} {{dtype}}: q output unexpectedly equals unrotated input")

        gq = torch.randn_like(q_ref_bshd)
        gk = torch.randn_like(k_ref_bshd)
        (q_ref_bshd * gq).sum().add((k_ref_bshd * gk).sum()).backward()
        (q_fast_out * gq).sum().add((k_fast_out * gk).sum()).backward()

        for label, actual, expected in (
            ("q_fwd", q_fast_out.detach(), q_ref_bshd.detach()),
            ("k_fwd", k_fast_out.detach(), k_ref_bshd.detach()),
            ("q_bwd", q_fast.grad, q_ref.grad),
            ("k_bwd", k_fast.grad, k_ref.grad),
        ):
            if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
                diff = (actual.float() - expected.float()).abs().max().item()
                findings.append(f"{{name}} {{dtype}} {{label}}: max_abs={{diff:.3e}}")

# Partial-grad (only Q or only K requires_grad), zero-stride broadcast grad, and no-grad bypass.
q0 = torch.randn(1, 4, 18, 32, dtype=torch.float32)
k0 = torch.randn(1, 4, 4, 32, dtype=torch.float32)
angles = torch.randn(1, 4, 16, dtype=torch.float32)
cos, sin = angles.cos(), angles.sin()

q_only = q0.clone().requires_grad_(True)
k_frozen = k0.clone().requires_grad_(False)
q_out, k_out = bshd_half_rotary_pos_emb(q_only, k_frozen, cos, sin)
q_out.sum().backward()
q_ref = q0.clone().requires_grad_(True)
q_ref_out, _ = apply_rotary_pos_emb(q_ref.transpose(1, 2), k0.transpose(1, 2), cos, sin)
q_ref_out.sum().backward()
if not torch.allclose(q_only.grad, q_ref.grad, atol=1e-5, rtol=1e-5):
    findings.append("partial_q_only: grad mismatch")

q_frozen = q0.clone().requires_grad_(False)
k_only = k0.clone().requires_grad_(True)
_, k_out2 = bshd_half_rotary_pos_emb(q_frozen, k_only, cos, sin)
k_out2.sum().backward()
k_ref = k0.clone().requires_grad_(True)
_, k_ref_out2 = apply_rotary_pos_emb(q0.transpose(1, 2), k_ref.transpose(1, 2), cos, sin)
k_ref_out2.sum().backward()
if not torch.allclose(k_only.grad, k_ref.grad, atol=1e-5, rtol=1e-5):
    findings.append("partial_k_only: grad mismatch")

with torch.no_grad():
    qn, kn = bshd_half_rotary_pos_emb(q0, k0, cos, sin)
    if qn.requires_grad or kn.requires_grad:
        findings.append("no_grad: output unexpectedly requires grad")

# Zero-length sequence guard.
qe = torch.empty(1, 0, 16, 32, dtype=torch.float32)
ke = torch.empty(1, 0, 4, 32, dtype=torch.float32)
ce = torch.empty(1, 0, 16, dtype=torch.float32)
qo_e, ko_e = bshd_half_rotary_pos_emb(qe, ke, ce, ce)
if qo_e.shape != qe.shape or ko_e.shape != ke.shape:
    findings.append("empty_seq: output shape mismatch")

print({_MARKER!r}, findings)
"""


def test_supports_bshd_half_rotary_guards():
    q = torch.randn(2, 8, 64, 64, dtype=torch.bfloat16)
    k = torch.randn(2, 8, 8, 64, dtype=torch.bfloat16)
    cos = torch.randn(2, 8, 32, dtype=torch.bfloat16)
    sin = torch.randn(2, 8, 32, dtype=torch.bfloat16)

    assert supports_bshd_half_rotary(q, k, cos, sin) is True
    assert supports_bshd_half_rotary(q, k, cos[:1], sin[:1]) is True
    assert supports_bshd_half_rotary(q, k, cos[0], sin[0]) is True
    assert supports_bshd_half_rotary(q, k, torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)) is True

    # Reject mismatched dtypes, odd head_dim, wrong cos width, mismatched seq, grad-requiring cos, or >512 head_dim.
    assert supports_bshd_half_rotary(q, k.float(), cos, sin) is False
    assert supports_bshd_half_rotary(q[..., :63], k[..., :63], cos[..., :31], sin[..., :31]) is False
    assert supports_bshd_half_rotary(q, k, cos[..., :16], sin[..., :16]) is False
    assert supports_bshd_half_rotary(q, k, cos[:, :4], sin[:, :4]) is False
    assert supports_bshd_half_rotary(q, k, cos.clone().requires_grad_(True), sin) is False
    q_huge = torch.empty(1, 2, 2, 514, dtype=torch.bfloat16)
    k_huge = torch.empty(1, 2, 2, 514, dtype=torch.bfloat16)
    c_huge = torch.empty(1, 2, 257, dtype=torch.bfloat16)
    assert supports_bshd_half_rotary(q_huge, k_huge, c_huge, c_huge) is False


def test_bshd_half_rotary_matches_gpt_oss_upstream_interpreted():
    findings = probe_findings(_PROBE, _MARKER, timeout=180)
    assert not findings, "\n".join(findings)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
