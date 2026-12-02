#!/usr/bin/env python
"""Single-pass Triton Llama-mode RMSNorm and fused residual-add RMSNorm against ``Mistral4RMSNorm`` eager ops,
forward and backward, under Triton's interpreter in a fresh process."""

from __future__ import annotations

import pytest
from transformers.models.mistral4.modeling_mistral4 import Mistral4DecoderLayer

from halo.models.families.mistral4 import patch_mistral4_decoder_layer
from tests.common.repo import probe_findings

_MARKER = "RMS_NORM_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from transformers.models.mistral4.modeling_mistral4 import Mistral4RMSNorm
from halo.kernels.rms_norm import llama_rms_norm, residual_add_llama_rms_norm

findings = []
torch.manual_seed(0)

for act_dtype, w_dtype, atol, rtol, dw_tol in (
    (torch.float32, torch.float32, 1e-5, 1e-5, 1e-5),
    (torch.bfloat16, torch.bfloat16, 2e-2, 2e-2, 5e-2),
    (torch.bfloat16, torch.float32, 2e-2, 2e-2, 5e-2),
):
    bsz, seq, hidden, pad = 2, 11, 48, 16
    eager = Mistral4RMSNorm(hidden, eps=1e-6).to(w_dtype)
    with torch.no_grad():
        eager.weight.uniform_(0.5, 2.0)

    # Contiguous and non-contiguous strided slice (mirroring kv_pass = compressed_kv[..., :kv_lora_rank]).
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

    # Fused residual-add + Llama-RMSNorm: both grads, norm-only grad, and res-only grad.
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


def test_triton_llama_rms_norm_matches_mistral4_eager_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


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
