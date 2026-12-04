#!/usr/bin/env python
"""Single-pass Triton RMSNorm (llama/gemma, offset 0/1, narrow 2-D and wide 1-D) and fused residual-add Llama-mode
RMSNorm against eager PyTorch and ``Mistral4RMSNorm`` under Triton's interpreter in a fresh process."""

from __future__ import annotations

import pytest
import torch
from liger_kernel.transformers import LigerRMSNorm
from liger_kernel.transformers import rms_norm as liger_rms_norm_mod
from transformers.models.mistral4.modeling_mistral4 import Mistral4DecoderLayer

from halo.kernels.rms_norm import (
    _rms_norm_bwd_1d_kernel,
    _rms_norm_bwd_2d_kernel,
    _rms_norm_fwd_2d_kernel,
    is_narrow_rms_norm,
    supports_fused_rms_norm,
    uses_fused_rms_norm,
)
from halo.model_loading.liger.fused_modules import patch_liger_rms_norm
from halo.models.families.mistral4 import patch_mistral4_decoder_layer
from tests.common.repo import probe_findings

_MARKER = "RMS_NORM_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from transformers.models.mistral4.modeling_mistral4 import Mistral4RMSNorm
from halo.kernels.rms_norm import fused_rms_norm, llama_rms_norm, residual_add_llama_rms_norm

findings = []
torch.manual_seed(0)

# 1. Generalized fused_rms_norm across llama/gemma, offset 0/1, narrow 2-D and wide 1-D, and mixed bf16/fp32 weights.
cases = [
    ("llama_bf16_bf16_narrow256", (2, 11, 96), torch.bfloat16, torch.bfloat16, "llama", 0.0),
    ("llama_bf16_fp32_narrow512", (2, 5, 300), torch.bfloat16, torch.float32, "llama", 0.0),
    ("llama_bf16_fp32_wide", (2, 4, 600), torch.bfloat16, torch.float32, "llama", 0.0),
    ("llama_bf16_bf16_wide_pow2", (2, 4, 1024), torch.bfloat16, torch.bfloat16, "llama", 0.0),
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
    tol = (1e-5, 1e-5) if y_ref.dtype == torch.float32 and x_dt == torch.float32 else (5e-2, 5e-2)
    for label, a, b in (("y", y_got, y_ref), ("dx", x_got.grad, x_ref.grad), ("dw", w_got.grad, w_ref.grad)):
        if not torch.allclose(a, b, rtol=tol[0], atol=tol[1]):
            diff = (a.float() - b.float()).abs().max().item()
            findings.append(f"{{name}} {{label}}: max_diff={{diff:.4e}}")

# Frozen-weight (LoRA) backward mask must not crash or populate weight.grad.
x_lo = torch.randn(2, 5, 96, dtype=torch.bfloat16, requires_grad=True)
w_lo = torch.ones(96, dtype=torch.float32, requires_grad=False)
y_lo = fused_rms_norm(x_lo, w_lo, 1e-6, casting_mode="gemma")
y_lo.sum().backward()
if x_lo.grad is None or w_lo.grad is not None:
    findings.append("frozen_weight grad mask mismatch")

# Empty rows must return empty output with zero weight grad.
x_empty = torch.empty(0, 96, dtype=torch.bfloat16, requires_grad=True)
w_empty = torch.ones(96, dtype=torch.float32, requires_grad=True)
y_empty = fused_rms_norm(x_empty, w_empty, 1e-6, casting_mode="llama")
y_empty.sum().backward()
if y_empty.shape != (0, 96) or y_empty.dtype != torch.float32 or not torch.equal(w_empty.grad, torch.zeros_like(w_empty)):
    findings.append("empty_rows mismatch")

# 2. Mistral4RMSNorm parity on strided slices and fused residual-add RMSNorm (both, norm_only, res_only).
for act_dtype, w_dtype, atol, rtol, dw_tol in (
    (torch.float32, torch.float32, 1e-5, 1e-5, 1e-5),
    (torch.bfloat16, torch.bfloat16, 2e-2, 2e-2, 5e-2),
    (torch.bfloat16, torch.float32, 2e-2, 2e-2, 5e-2),
):
    bsz, seq, hidden, pad = 2, 11, 48, 16
    eager = Mistral4RMSNorm(hidden, eps=1e-6).to(w_dtype)
    with torch.no_grad():
        eager.weight.uniform_(0.5, 2.0)

    for strided in (False, True):
        base = (torch.randn(bsz, seq, hidden + (pad if strided else 0)) * 2.5).to(act_dtype)
        bf, be = base.clone().requires_grad_(True), base.clone().requires_grad_(True)
        xf, xe = (bf[..., :hidden], be[..., :hidden]) if strided else (bf, be)
        wf = eager.weight.detach().clone().requires_grad_(True)
        eager_w = Mistral4RMSNorm(hidden, eps=1e-6).to(w_dtype)
        with torch.no_grad():
            eager_w.weight.copy_(eager.weight)

        yf = llama_rms_norm(xf, wf, 1e-6)
        ye = eager_w(xe)
        if yf.dtype != ye.dtype:
            findings.append(f"norm dtype mismatch {{act_dtype}}/{{w_dtype}} strided={{strided}}")
        dy = torch.randn_like(ye)
        yf.backward(dy)
        ye.backward(dy)
        if not torch.allclose(yf.detach(), ye.detach(), atol=atol, rtol=rtol):
            dmax = (yf.detach().float() - ye.detach().float()).abs().max().item()
            findings.append(f"norm fwd mismatch {{act_dtype}}/{{w_dtype}} strided={{strided}} max={{dmax:.4g}}")
        if not torch.allclose(bf.grad, be.grad, atol=atol, rtol=rtol):
            dmax = (bf.grad.float() - be.grad.float()).abs().max().item()
            findings.append(f"norm dx mismatch {{act_dtype}}/{{w_dtype}} strided={{strided}} max={{dmax:.4g}}")
        if not torch.allclose(wf.grad, eager_w.weight.grad, atol=dw_tol, rtol=dw_tol):
            dmax = (wf.grad.float() - eager_w.weight.grad.float()).abs().max().item()
            findings.append(f"norm dw mismatch {{act_dtype}}/{{w_dtype}} strided={{strided}} max={{dmax:.4g}}")

    for mode in ("both", "norm_only", "res_only"):
        r0 = (torch.randn(bsz, seq, hidden) * 2.0).to(act_dtype)
        d0 = (torch.randn(bsz, seq, hidden) * 2.0).to(act_dtype)
        rf, re = r0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
        df, de = d0.clone().requires_grad_(True), d0.clone().requires_grad_(True)
        wf = eager.weight.detach().clone().requires_grad_(True)
        eager_w = Mistral4RMSNorm(hidden, eps=1e-6).to(w_dtype)
        with torch.no_grad():
            eager_w.weight.copy_(eager.weight)

        res_f, norm_f = residual_add_llama_rms_norm(rf, df, wf, 1e-6)
        res_e = re + de
        norm_e = eager_w(res_e)
        if not torch.allclose(res_f.detach(), res_e.detach(), atol=atol, rtol=rtol):
            dmax = (res_f.detach().float() - res_e.detach().float()).abs().max().item()
            findings.append(f"res fwd mismatch {{act_dtype}}/{{w_dtype}} mode={{mode}} max={{dmax:.4g}}")
        if not torch.allclose(norm_f.detach(), norm_e.detach(), atol=atol, rtol=rtol):
            findings.append(f"res-norm fwd mismatch {{act_dtype}}/{{w_dtype}} mode={{mode}}")

        dr = torch.randn_like(res_e)
        dn = torch.randn_like(norm_e)
        if mode == "both":
            (res_f * dr).sum().add((norm_f * dn).sum()).backward()
            (res_e * dr).sum().add((norm_e * dn).sum()).backward()
        elif mode == "norm_only":
            norm_f.backward(dn)
            norm_e.backward(dn)
        else:
            res_f.backward(dr)
            res_e.backward(dr)

        if not torch.allclose(rf.grad, re.grad, atol=atol, rtol=rtol):
            dmax = (rf.grad.float() - re.grad.float()).abs().max().item()
            findings.append(f"res dr mismatch {{act_dtype}}/{{w_dtype}} mode={{mode}} max={{dmax:.4g}}")
        if not torch.allclose(df.grad, de.grad, atol=atol, rtol=rtol):
            dmax = (df.grad.float() - de.grad.float()).abs().max().item()
            findings.append(f"res dd mismatch {{act_dtype}}/{{w_dtype}} mode={{mode}} max={{dmax:.4g}}")
        if mode == "res_only":
            if wf.grad is not None:
                findings.append(f"res_only unexpected dw {{act_dtype}}/{{w_dtype}}")
        elif not torch.allclose(wf.grad, eager_w.weight.grad, atol=dw_tol, rtol=dw_tol):
            dmax = (wf.grad.float() - eager_w.weight.grad.float()).abs().max().item()
            findings.append(f"res dw mismatch {{act_dtype}}/{{w_dtype}} mode={{mode}} max={{dmax:.4g}}")

print({_MARKER!r} + "|".join(findings))
"""


def test_triton_rms_norm_matches_eager_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


def test_cpu_tensors_decline_fused_triton_path():
    assert not supports_fused_rms_norm(torch.randn(2, 64), torch.ones(64))
    assert is_narrow_rms_norm(torch.empty(1, 16, 4096, 512, device="meta"))
    assert not is_narrow_rms_norm(torch.empty(1, 4096, 2816, device="meta"))
    assert not is_narrow_rms_norm(torch.empty(2, 16, 256, device="meta"))


def test_uses_fused_rms_norm_routes_strided_narrow_and_large_tensors():
    # Strided MLA kv_pass view (H=256 inside 320-wide compressed_kv) must route to Triton even below 48 MiB.
    compressed_kv = torch.empty(1, 1024, 320, dtype=torch.bfloat16, device="meta")
    kv_pass = compressed_kv[..., :256]
    w256 = torch.empty(256, dtype=torch.bfloat16, device="meta")
    assert not kv_pass.is_contiguous()
    assert uses_fused_rms_norm(kv_pass, w256)

    # Narrow multi-row QK-norm routes to 2-D Triton even below 48 MiB.
    assert uses_fused_rms_norm(torch.empty(1, 4096, 256, dtype=torch.bfloat16, device="meta"), w256)

    # Contiguous same-dtype wide norm stays on C++ F.rms_norm below 48 MiB and switches to Triton at >= 48 MiB.
    w4096 = torch.empty(4096, dtype=torch.bfloat16, device="meta")
    assert not uses_fused_rms_norm(torch.empty(1, 4096, 4096, dtype=torch.bfloat16, device="meta"), w4096)
    assert uses_fused_rms_norm(torch.empty(1, 8192, 4096, dtype=torch.bfloat16, device="meta"), w4096)

    # Warm-up kernels must leave n_rows and rows_per_cta unspecialized so training steps never recompile.
    for kernel, names in (
        (_rms_norm_fwd_2d_kernel, ("n_rows",)),
        (_rms_norm_bwd_1d_kernel, ("n_rows", "rows_per_cta")),
        (_rms_norm_bwd_2d_kernel, ("n_rows", "rows_per_cta")),
    ):
        params = {param.name: param for param in kernel.params}
        for name in names:
            assert params[name].do_not_specialize, f"{kernel.fn.__name__}.{name} is specializable"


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


def test_patch_mistral4_decoder_layer_is_idempotent():
    original_forward = Mistral4DecoderLayer.forward
    try:
        patch_mistral4_decoder_layer()
        patched = Mistral4DecoderLayer.forward
        assert patched is not original_forward
        assert getattr(patched, "_halo_mistral4_residual_rms_norm", False)
        patch_mistral4_decoder_layer()
        assert Mistral4DecoderLayer.forward is patched
    finally:
        Mistral4DecoderLayer.forward = original_forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
