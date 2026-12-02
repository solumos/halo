#!/usr/bin/env python
"""Single-launch Triton rotary embeddings: TRITON_INTERPRET forward/backward parity against upstream transformers
``apply_rotary_pos_emb`` for Gemma 4 (single-tensor) and Qwen3.5 / Zaya / Laguna (leading-partial Q/K), including
non-contiguous transposed inputs, asymmetric ``cos``/``sin``, ``unsqueeze_dim=2``, and batch-1 broadcast."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.rotary import fused_rotary_pos_emb, fused_rotary_pos_emb_single, supports_fused_rotary
from tests.common.repo import probe_findings

_MARKER = "ROTARY_TRITON_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb as gemma4_rope
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import apply_rotary_pos_emb as qwen35_rope

from halo.kernels.rotary import _FusedRotaryQK, _FusedRotarySingle

findings = []
torch.manual_seed(0)

# 1. Single-tensor (Gemma 4): full width, non-contiguous transpose, asymmetric cos/sin, unsqueeze_dim=1 and 2.
for name, b, h, s, d, unsqueeze_dim, transposed, cos_b in (
    ("gemma4_bf16_transposed", 2, 6, 9, 64, 1, True, 2),
    ("gemma4_fp32_full", 2, 5, 7, 48, 1, False, 1),
    ("gemma4_bf16_u2", 2, 4, 7, 32, 2, False, 2),
):
    dtype = torch.float32 if "fp32" in name else torch.bfloat16
    if unsqueeze_dim == 1:
        base = torch.randn(b, s, h, d, dtype=dtype).transpose(1, 2) if transposed else torch.randn(b, h, s, d, dtype=dtype)
    else:
        base = torch.randn(b, s, h, d, dtype=dtype)
    cos = torch.randn(cos_b, s, d, dtype=dtype)
    sin = torch.randn(cos_b, s, d, dtype=dtype)
    x_ref = base.detach().clone().requires_grad_()
    x_got = base.detach().clone().requires_grad_()
    y_ref = gemma4_rope(x_ref, cos, sin, unsqueeze_dim=unsqueeze_dim)
    y_got = _FusedRotarySingle.apply(x_got, cos, sin, unsqueeze_dim)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_got.backward(dy)
    tol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    for tag, a, b_t in (("y", y_got, y_ref), ("dx", x_got.grad, x_ref.grad)):
        if not torch.allclose(a, b_t, rtol=tol[0], atol=tol[1]):
            findings.append(f"{{name}} {{tag}}: max={{(a.float()-b_t.float()).abs().max().item():.3e}}")

# 2. Fused Q/K leading-partial & full (Qwen3.5 / Zaya / Laguna): GQA H_q != H_k, partial R < D, frozen k grad mask.
for name, b, hq, hk, s, d, r, dtype, k_grad in (
    ("qwen35_partial_bf16_transposed", 2, 8, 2, 9, 96, 32, torch.bfloat16, True),
    ("qwen35_partial_fp32_frozen_k", 2, 5, 3, 7, 64, 24, torch.float32, False),
    ("laguna_full_bf16", 2, 6, 2, 7, 64, 64, torch.bfloat16, True),
):
    q0 = torch.randn(b, s, hq, d, dtype=dtype).transpose(1, 2)
    k0 = torch.randn(b, s, hk, d, dtype=dtype).transpose(1, 2)
    cos = torch.randn(b, s, r, dtype=dtype)
    sin = torch.randn(b, s, r, dtype=dtype)
    q_ref = q0.detach().clone().requires_grad_()
    k_ref = k0.detach().clone().requires_grad_(k_grad)
    q_got = q0.detach().clone().requires_grad_()
    k_got = k0.detach().clone().requires_grad_(k_grad)
    oq_ref, ok_ref = qwen35_rope(q_ref, k_ref, cos, sin)
    oq_got, ok_got = _FusedRotaryQK.apply(q_got, k_got, cos, sin, 1)
    dq_out, dk_out = torch.randn_like(oq_ref), torch.randn_like(ok_ref)
    (oq_ref * dq_out).sum().add((ok_ref * dk_out).sum()).backward()
    (oq_got * dq_out).sum().add((ok_got * dk_out).sum()).backward()
    tol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    checks = [("oq", oq_got, oq_ref), ("ok", ok_got, ok_ref), ("dq", q_got.grad, q_ref.grad)]
    if k_grad:
        checks.append(("dk", k_got.grad, k_ref.grad))
    elif k_got.grad is not None:
        findings.append(f"{{name}}: unexpected k grad")
    for tag, a, b_t in checks:
        if not torch.allclose(a, b_t, rtol=tol[0], atol=tol[1]):
            findings.append(f"{{name}} {{tag}}: max={{(a.float()-b_t.float()).abs().max().item():.3e}}")

print({_MARKER!r} + "|".join(findings))
"""


def test_cpu_tensors_fall_back_to_eager_rotary():
    q = torch.randn(2, 4, 8, 64, requires_grad=True)
    k = torch.randn(2, 2, 8, 64, requires_grad=True)
    cos = torch.randn(2, 8, 32)
    sin = torch.randn(2, 8, 32)
    assert not supports_fused_rotary(q, cos, sin, 1)
    oq, ok = fused_rotary_pos_emb(q, k, cos, sin)
    assert oq.shape == q.shape and ok.shape == k.shape
    (oq.sum() + ok.sum()).backward()
    assert q.grad is not None and k.grad is not None
    x = torch.randn(2, 4, 8, 32, requires_grad=True)
    y = fused_rotary_pos_emb_single(x, cos, sin)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None


def test_fused_rotary_matches_upstream_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
