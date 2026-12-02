#!/usr/bin/env python
"""Single-pass Triton RMSNorm: TRITON_INTERPRET forward/backward parity against eager llama and gemma casting modes
across same-dtype and mixed bf16/fp32 weights, narrow QK-norms, and frozen-weight/frozen-input grad masks."""

from __future__ import annotations

import pytest
import torch
from liger_kernel.transformers import LigerRMSNorm
from liger_kernel.transformers import rms_norm as liger_rms_norm_mod

from halo.kernels.rms_norm import is_narrow_rms_norm, supports_fused_rms_norm
from halo.model_loading.liger.fused_modules import patch_liger_rms_norm
from tests.common.repo import probe_findings

_MARKER = "RMS_NORM_TRITON_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.kernels.rms_norm import fused_rms_norm

findings = []
torch.manual_seed(0)

cases = [
    ("llama_bf16_bf16_narrow256", (2, 11, 96), torch.bfloat16, torch.bfloat16, "llama", 0.0),
    ("llama_bf16_fp32_narrow512", (2, 5, 300), torch.bfloat16, torch.float32, "llama", 0.0),
    ("llama_bf16_fp32_wide", (2, 4, 600), torch.bfloat16, torch.float32, "llama", 0.0),
    ("llama_fp32_fp32", (2, 4, 128), torch.float32, torch.float32, "llama", 0.0),
    ("gemma_bf16_fp32_narrow256", (2, 9, 96), torch.bfloat16, torch.float32, "gemma", 0.0),
    ("gemma_bf16_fp32_narrow512", (2, 5, 300), torch.bfloat16, torch.float32, "gemma", 0.0),
    ("gemma_bf16_fp32_wide", (2, 4, 600), torch.bfloat16, torch.float32, "gemma", 0.0),
    ("gemma_offset1_bf16_narrow256", (2, 9, 96), torch.bfloat16, torch.bfloat16, "gemma", 1.0),
    ("gemma_offset1_fp32w_narrow512", (2, 5, 300), torch.bfloat16, torch.float32, "gemma", 1.0),
    ("gemma_offset1_fp32w_wide", (2, 4, 600), torch.bfloat16, torch.float32, "gemma", 1.0),
]

for name, shape, x_dt, w_dt, mode, offset in cases:
    hidden = shape[-1]
    x0 = (torch.randn(shape) * 3.0).to(x_dt)
    w0 = torch.empty(hidden, dtype=w_dt).normal_(0.0 if offset else 1.0, 0.2)

    x_ref = x0.clone().requires_grad_()
    w_ref = w0.clone().requires_grad_()
    if mode == "llama":
        y_ref = (w_ref + offset) * F.rms_norm(x_ref, (hidden,), None, 1e-6)
    elif w_dt != x_dt or offset:
        y_ref = F.rms_norm(x_ref.float(), (hidden,), w_ref.float() + offset, 1e-6).type_as(x_ref)
    else:
        y_ref = F.rms_norm(x_ref, (hidden,), w_ref, 1e-6)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)

    x_got = x0.clone().requires_grad_()
    w_got = w0.clone().requires_grad_()
    y_got = fused_rms_norm(x_got, w_got, 1e-6, casting_mode=mode, offset=offset)
    y_got.backward(dy)

    if y_got.dtype != y_ref.dtype:
        findings.append(f"{{name}}: dtype {{y_got.dtype}} != {{y_ref.dtype}}")
        continue
    tol = (1e-5, 1e-5) if y_ref.dtype == torch.float32 and x_dt == torch.float32 else (2e-2, 2e-2)
    for label, a, b in (("y", y_got, y_ref), ("dx", x_got.grad, x_ref.grad), ("dw", w_got.grad, w_ref.grad)):
        if not torch.allclose(a, b, rtol=tol[0], atol=tol[1]):
            diff = (a.float() - b.float()).abs().max().item()
            findings.append(f"{{name}} {{label}}: max_diff={{diff:.4e}}")

# Frozen-weight (LoRA) and frozen-input backward masks must not crash or return unwanted grads.
x_lo = torch.randn(2, 5, 96, dtype=torch.bfloat16, requires_grad=True)
w_lo = torch.ones(96, dtype=torch.float32, requires_grad=False)
y_lo = fused_rms_norm(x_lo, w_lo, 1e-6, casting_mode="gemma")
y_lo.sum().backward()
if x_lo.grad is None or w_lo.grad is not None:
    findings.append("frozen_weight grad mask mismatch")

# Uniformly row-strided inputs (e.g. MLA compressed_kv split [512, 64] or Qwen3.5 q_norm chunk) run zero-copy.
parent = torch.randn(2, 5, 160, dtype=torch.bfloat16)
x_strided_ref = parent[..., :96].detach().clone().requires_grad_()
x_strided_got = parent[..., :96].detach().requires_grad_()
w_s_ref = torch.randn(96, dtype=torch.float32, requires_grad=True)
w_s_got = w_s_ref.detach().clone().requires_grad_()
dy_parent = torch.randn(2, 5, 160, dtype=torch.bfloat16)
dy_strided = dy_parent[..., :96]
y_s_ref = F.rms_norm(x_strided_ref.float(), (96,), w_s_ref.float(), 1e-6).type_as(x_strided_ref)
y_s_got = fused_rms_norm(x_strided_got, w_s_got, 1e-6, casting_mode="gemma")
(y_s_ref * dy_strided).sum().backward()
(y_s_got * dy_strided).sum().backward()
for label, a, b in (("y", y_s_got, y_s_ref), ("dx", x_strided_got.grad, x_strided_ref.grad), ("dw", w_s_got.grad, w_s_ref.grad)):
    if not torch.allclose(a, b, rtol=2e-2, atol=2e-2):
        findings.append(f"strided {{label}}: max_diff={{(a.float() - b.float()).abs().max().item():.4e}}")

# Weightless norms (Gemma 4 v_norm, Muse Spark QK/V, Inkling 2 unweighted): 2-D narrow, 1-D wide, and strided.
for w_name, w_shape, w_stride in (
    ("weightless_narrow256", (2, 9, 96), None),
    ("weightless_narrow512", (2, 5, 300), None),
    ("weightless_wide", (2, 4, 600), None),
    ("weightless_strided", (2, 5, 96), 160),
):
    if w_stride is None:
        xw0 = (torch.randn(w_shape) * 3.0).to(torch.bfloat16)
        xw_ref = xw0.clone().requires_grad_()
        xw_got = xw0.clone().requires_grad_()
    else:
        p0 = (torch.randn(*w_shape[:-1], w_stride) * 3.0).to(torch.bfloat16)
        xw_ref = p0[..., : w_shape[-1]].detach().clone().requires_grad_()
        xw_got = p0[..., : w_shape[-1]].detach().requires_grad_()
    dy_w = torch.randn_like(xw_ref)
    yw_ref = F.rms_norm(xw_ref, (w_shape[-1],), None, 1e-6)
    yw_got = fused_rms_norm(xw_got, None, 1e-6, casting_mode="gemma")
    yw_ref.backward(dy_w)
    yw_got.backward(dy_w)
    for label, a, b in (("y", yw_got, yw_ref), ("dx", xw_got.grad, xw_ref.grad)):
        if not torch.allclose(a, b, rtol=2e-2, atol=2e-2):
            findings.append(f"{{w_name}} {{label}}: max_diff={{(a.float() - b.float()).abs().max().item():.4e}}")

# Empty rows must return empty output with zero weight grad.
x_empty = torch.empty(0, 96, dtype=torch.bfloat16, requires_grad=True)
w_empty = torch.ones(96, dtype=torch.float32, requires_grad=True)
y_empty = fused_rms_norm(x_empty, w_empty, 1e-6, casting_mode="llama")
y_empty.sum().backward()
if y_empty.shape != (0, 96) or y_empty.dtype != torch.float32 or not torch.equal(w_empty.grad, torch.zeros_like(w_empty)):
    findings.append("empty_rows mismatch")

x_empty_wl = torch.empty(0, 96, dtype=torch.bfloat16, requires_grad=True)
y_empty_wl = fused_rms_norm(x_empty_wl, None, 1e-6, casting_mode="gemma")
y_empty_wl.sum().backward()
if y_empty_wl.shape != (0, 96) or y_empty_wl.dtype != torch.bfloat16 or x_empty_wl.grad is None:
    findings.append("empty_rows_weightless mismatch")

print({_MARKER!r} + "|".join(findings))
"""


def test_cpu_tensors_decline_fused_triton_path():
    assert not supports_fused_rms_norm(torch.randn(2, 64), torch.ones(64))
    assert not supports_fused_rms_norm(torch.randn(2, 64), None)
    assert is_narrow_rms_norm(torch.empty(1, 16, 4096, 512, device="meta"))
    assert not is_narrow_rms_norm(torch.empty(1, 4096, 2816, device="meta"))
    assert not is_narrow_rms_norm(torch.empty(2, 16, 256, device="meta"))


def test_patch_liger_rms_norm_keeps_forward_identity():
    orig_forward = LigerRMSNorm.forward
    orig_fn = liger_rms_norm_mod.LigerRMSNormFunction
    try:
        patch_liger_rms_norm()
        assert LigerRMSNorm.forward is orig_forward
        patched_fn = liger_rms_norm_mod.LigerRMSNormFunction
        patch_liger_rms_norm()
        assert liger_rms_norm_mod.LigerRMSNormFunction is patched_fn
    finally:
        liger_rms_norm_mod.LigerRMSNormFunction = orig_fn


def test_fused_rms_norm_matches_eager_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
