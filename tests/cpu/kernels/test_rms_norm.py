#!/usr/bin/env python
"""Single-pass Triton RMSNorm (llama/gemma, offset 0/1, narrow 2-D and wide 1-D) and fused residual-add Llama-mode
RMSNorm against eager PyTorch and ``Mistral4RMSNorm`` under Triton's interpreter in a fresh process."""

from __future__ import annotations

import pytest
import torch
import triton
from liger_kernel.transformers import LigerRMSNorm
from liger_kernel.transformers import rms_norm as liger_rms_norm_mod
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import rms_norm as rms_norm_mod
from halo.kernels.rms_norm import (
    _dual_llama_rms_norm_split_bwd_kernel,
    _dual_llama_rms_norm_split_fwd_kernel,
    _residual_add_rms_norm_fwd_kernel,
    _residual_add_rms_norm_scale_with_rstd_split_fwd_kernel,
    _residual_add_rms_norm_split_fwd_kernel,
    _rms_norm_bwd_1d_kernel,
    _rms_norm_bwd_2d_kernel,
    _rms_norm_bwd_split_1d_kernel,
    _rms_norm_fwd_2d_kernel,
    fused_rms_norm,
    is_narrow_rms_norm,
    supports_fused_rms_norm,
    supports_residual_add_rms_norm,
    uses_fused_rms_norm,
)
from halo.model_loading.liger.fused_modules import patch_liger_rms_norm
from tests.common.repo import probe_findings

_MARKER = "RMS_NORM_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from transformers.models.mistral4.modeling_mistral4 import Mistral4RMSNorm
from halo.kernels.rms_norm import (
    fused_dual_llama_rms_norm_split,
    fused_rms_norm,
    llama_rms_norm,
    residual_add_llama_rms_norm,
    residual_add_rms_norm,
)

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
        if mode == "both":
            with torch.no_grad():
                y_ng = llama_rms_norm(r0, eager.weight, 1e-6)
                res_ng, norm_ng = residual_add_llama_rms_norm(r0, d0, eager.weight, 1e-6)
                if not (
                    torch.allclose(y_ng, eager(r0), atol=atol, rtol=rtol)
                    and torch.allclose(res_ng, r0 + d0, atol=atol, rtol=rtol)
                    and torch.allclose(norm_ng, eager(r0 + d0), atol=atol, rtol=rtol)
                ):
                    findings.append(f"rms no_grad mismatch {{act_dtype}}/{{w_dtype}}")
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

# 2b. Fused residual-add Gemma-mode RMSNorm (offset 0/1, bf16/fp32, both/norm_only/res_only).
for act_dtype, w_dtype, offset, atol, rtol, dw_tol in (
    (torch.float32, torch.float32, 0.0, 1e-5, 1e-5, 1e-5),
    (torch.bfloat16, torch.bfloat16, 0.0, 2e-2, 2e-2, 5e-2),
    (torch.bfloat16, torch.float32, 0.0, 2e-2, 2e-2, 5e-2),
    (torch.bfloat16, torch.bfloat16, 1.0, 2e-2, 2e-2, 5e-2),
):
    bsz, seq, hidden = 2, 11, 48
    r0 = (torch.randn(bsz, seq, hidden) * 2.0).to(act_dtype)
    d0 = (torch.randn(bsz, seq, hidden) * 2.0).to(act_dtype)
    w0 = torch.empty(hidden, dtype=w_dtype).normal_(0.0 if offset else 1.0, 0.2)
    for mode in ("both", "norm_only", "res_only"):
        rf, re = r0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
        df, de = d0.clone().requires_grad_(True), d0.clone().requires_grad_(True)
        wf, we = w0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        res_f, norm_f = residual_add_rms_norm(rf, df, wf, 1e-6, casting_mode="gemma", offset=offset)
        res_e = re + de
        if w_dtype != act_dtype or offset:
            norm_e = F.rms_norm(res_e.float(), (hidden,), we.float() + offset, 1e-6).type_as(res_e)
        else:
            norm_e = F.rms_norm(res_e, (hidden,), we, 1e-6)
        if norm_f.dtype != norm_e.dtype:
            findings.append(f"gemma_res dtype {{act_dtype}}/{{w_dtype}} offset={{offset}} mode={{mode}}")
        if not torch.allclose(res_f.detach(), res_e.detach(), atol=atol, rtol=rtol):
            findings.append(f"gemma_res res fwd {{act_dtype}}/{{w_dtype}} offset={{offset}} mode={{mode}}")
        if not torch.allclose(norm_f.detach(), norm_e.detach(), atol=atol, rtol=rtol):
            findings.append(f"gemma_res norm fwd {{act_dtype}}/{{w_dtype}} offset={{offset}} mode={{mode}}")
        dr = torch.randn_like(res_e)
        dn = torch.randn_like(norm_e)
        if mode == "both":
            ((res_f * dr).sum() + (norm_f * dn).sum()).backward()
            ((res_e * dr).sum() + (norm_e * dn).sum()).backward()
        elif mode == "norm_only":
            norm_f.backward(dn)
            norm_e.backward(dn)
        else:
            res_f.backward(dr)
            res_e.backward(dr)
        if not torch.allclose(rf.grad, re.grad, atol=atol, rtol=rtol):
            findings.append(f"gemma_res dr {{act_dtype}}/{{w_dtype}} offset={{offset}} mode={{mode}}")
        if not torch.allclose(df.grad, de.grad, atol=atol, rtol=rtol):
            findings.append(f"gemma_res dd {{act_dtype}}/{{w_dtype}} offset={{offset}} mode={{mode}}")
        if mode == "res_only":
            if wf.grad is not None:
                findings.append(f"gemma_res unexpected dw {{act_dtype}}/{{w_dtype}}")
        elif not torch.allclose(wf.grad, we.grad, atol=dw_tol, rtol=dw_tol):
            findings.append(f"gemma_res dw {{act_dtype}}/{{w_dtype}} offset={{offset}} mode={{mode}}")

# 3. Fused dual Llama RMSNorm + split parity (pow2/non-pow2, bf16/fp32, no_grad, partial grads, frozen, empty).
for act_dtype, w_dtype, atol, rtol, dw_tol in (
    (torch.float32, torch.float32, 1e-5, 1e-5, 1e-5),
    (torch.bfloat16, torch.bfloat16, 2e-2, 2e-2, 5e-2),
    (torch.bfloat16, torch.float32, 2e-2, 2e-2, 5e-2),
):
    for d_q, d_kv, d_rot in ((64, 32, 16), (48, 24, 12)):
        qkv0 = (torch.randn(2, 9, d_q + d_kv + d_rot) * 2.0).to(act_dtype)
        eq = Mistral4RMSNorm(d_q, eps=1e-6).to(w_dtype)
        ekv = Mistral4RMSNorm(d_kv, eps=1e-5).to(w_dtype)
        with torch.no_grad():
            eq.weight.uniform_(0.5, 2.0)
            ekv.weight.uniform_(0.5, 2.0)

        with torch.no_grad():
            yq_ng, ykv_ng, yrot_ng = fused_dual_llama_rms_norm_split(
                qkv0, eq.weight, ekv.weight, d_q, d_kv, d_rot, 1e-6, 1e-5
            )
            qa_e, kv_e, rot_e = torch.split(qkv0, [d_q, d_kv, d_rot], dim=-1)
            yq_e0, ykv_e0 = eq(qa_e), ekv(kv_e)
            if not (
                torch.allclose(yq_ng, yq_e0, atol=atol, rtol=rtol)
                and torch.allclose(ykv_ng, ykv_e0, atol=atol, rtol=rtol)
                and torch.equal(yrot_ng, rot_e)
            ):
                findings.append(f"dual_split no_grad mismatch {{act_dtype}}/{{w_dtype}} dims={{(d_q, d_kv, d_rot)}}")

        for mode in ("all", "q_only", "kv_only", "rot_only"):
            xf, xe = qkv0.clone().requires_grad_(True), qkv0.clone().requires_grad_(True)
            wqf = eq.weight.detach().clone().requires_grad_(True)
            wkvf = ekv.weight.detach().clone().requires_grad_(True)
            eq_m = Mistral4RMSNorm(d_q, eps=1e-6).to(w_dtype)
            ekv_m = Mistral4RMSNorm(d_kv, eps=1e-5).to(w_dtype)
            with torch.no_grad():
                eq_m.weight.copy_(eq.weight)
                ekv_m.weight.copy_(ekv.weight)

            yq_f, ykv_f, yrot_f = fused_dual_llama_rms_norm_split(xf, wqf, wkvf, d_q, d_kv, d_rot, 1e-6, 1e-5)
            qa_e, kv_e, rot_e = torch.split(xe, [d_q, d_kv, d_rot], dim=-1)
            yq_e, ykv_e = eq_m(qa_e), ekv_m(kv_e)

            dq = torch.randn_like(yq_e)
            dkv = torch.randn_like(ykv_e)
            drot = torch.randn_like(rot_e)
            if mode == "all":
                ((yq_f * dq).sum() + (ykv_f * dkv).sum() + (yrot_f * drot).sum()).backward()
                ((yq_e * dq).sum() + (ykv_e * dkv).sum() + (rot_e * drot).sum()).backward()
            elif mode == "q_only":
                yq_f.backward(dq)
                yq_e.backward(dq)
            elif mode == "kv_only":
                ykv_f.backward(dkv)
                ykv_e.backward(dkv)
            else:
                yrot_f.backward(drot)
                rot_e.backward(drot)

            if not torch.allclose(xf.grad, xe.grad, atol=atol, rtol=rtol):
                dmax = (xf.grad.float() - xe.grad.float()).abs().max().item()
                findings.append(
                    f"dual_split dx {{act_dtype}}/{{w_dtype}} {{(d_q, d_kv, d_rot)}} {{mode}} max={{dmax:.4g}}"
                )
            if mode in ("all", "q_only"):
                if not torch.allclose(wqf.grad, eq_m.weight.grad, atol=dw_tol, rtol=dw_tol):
                    dmax = (wqf.grad.float() - eq_m.weight.grad.float()).abs().max().item()
                    findings.append(f"dual_split dw_q {{act_dtype}}/{{w_dtype}} {{mode}} max={{dmax:.4g}}")
            elif wqf.grad is not None:
                findings.append(f"dual_split unexpected dw_q {{mode}}")
            if mode in ("all", "kv_only"):
                if not torch.allclose(wkvf.grad, ekv_m.weight.grad, atol=dw_tol, rtol=dw_tol):
                    dmax = (wkvf.grad.float() - ekv_m.weight.grad.float()).abs().max().item()
                    findings.append(f"dual_split dw_kv {{act_dtype}}/{{w_dtype}} {{mode}} max={{dmax:.4g}}")
            elif wkvf.grad is not None:
                findings.append(f"dual_split unexpected dw_kv {{mode}}")

# Frozen weights & empty rows for dual split.
xfz = torch.randn(2, 5, 112, dtype=torch.bfloat16, requires_grad=True)
wqf_z = torch.ones(64, dtype=torch.float32, requires_grad=False)
wkvf_z = torch.ones(32, dtype=torch.float32, requires_grad=False)
yq_z, ykv_z, yrot_z = fused_dual_llama_rms_norm_split(xfz, wqf_z, wkvf_z, 64, 32, 16, 1e-6, 1e-6)
(yq_z.sum() + ykv_z.sum() + yrot_z.sum()).backward()
if xfz.grad is None or wqf_z.grad is not None or wkvf_z.grad is not None:
    findings.append("dual_split frozen weights mismatch")

x_emp = torch.empty(0, 112, dtype=torch.bfloat16, requires_grad=True)
wq_emp = torch.ones(64, dtype=torch.float32, requires_grad=True)
wkv_emp = torch.ones(32, dtype=torch.float32, requires_grad=True)
yq_em, ykv_em, yrot_em = fused_dual_llama_rms_norm_split(x_emp, wq_emp, wkv_emp, 64, 32, 16, 1e-6, 1e-6)
(yq_em.sum() + ykv_em.sum() + yrot_em.sum()).backward()
if yq_em.shape != (0, 64) or ykv_em.shape != (0, 32) or yrot_em.shape != (0, 16):
    findings.append("dual_split empty shape mismatch")
if not (torch.equal(wq_emp.grad, torch.zeros_like(wq_emp)) and torch.equal(wkv_emp.grad, torch.zeros_like(wkv_emp))):
    findings.append("dual_split empty dw mismatch")

print({_MARKER!r} + "|".join(findings))
"""


def test_triton_rms_norm_matches_eager_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


def test_cpu_tensors_decline_fused_triton_path():
    assert not supports_fused_rms_norm(torch.randn(2, 64), torch.ones(64))
    assert is_narrow_rms_norm(torch.empty(1, 16, 4096, 512, device="meta"))
    assert not is_narrow_rms_norm(torch.empty(1, 4096, 2816, device="meta"))
    assert not is_narrow_rms_norm(torch.empty(2, 16, 256, device="meta"))


def test_uses_fused_rms_norm_gates_on_l2_size_and_mixed_dtype():
    # Same-dtype tensors under 48 MiB (including strided kv_pass and narrow QK-norms) stay on C++ F.rms_norm,
    # where launch overhead is lower than Triton; mixed-dtype, offset!=0, and >= 48 MiB route to Triton.
    w256 = torch.empty(256, dtype=torch.bfloat16, device="meta")
    w256_fp32 = torch.empty(256, dtype=torch.float32, device="meta")
    kv_pass = torch.empty(1, 1024, 320, dtype=torch.bfloat16, device="meta")[..., :256]
    assert not uses_fused_rms_norm(kv_pass, w256)
    assert uses_fused_rms_norm(kv_pass, w256_fp32)
    assert uses_fused_rms_norm(kv_pass, w256, offset=1.0)

    w4096 = torch.empty(4096, dtype=torch.bfloat16, device="meta")
    assert not uses_fused_rms_norm(torch.empty(1, 4096, 4096, dtype=torch.bfloat16, device="meta"), w4096)
    assert uses_fused_rms_norm(torch.empty(1, 8192, 4096, dtype=torch.bfloat16, device="meta"), w4096)

    # Warm-up kernels must leave n_rows and rows_per_cta unspecialized so training steps never recompile.
    for kernel, names in (
        (_rms_norm_fwd_2d_kernel, ("n_rows",)),
        (_residual_add_rms_norm_fwd_kernel, ("n_rows", "rows_per_cta")),
        (_rms_norm_bwd_1d_kernel, ("n_rows", "rows_per_cta")),
        (_rms_norm_bwd_2d_kernel, ("n_rows", "rows_per_cta")),
        (_dual_llama_rms_norm_split_fwd_kernel, ("n_rows", "rows_per_cta")),
        (_dual_llama_rms_norm_split_bwd_kernel, ("n_rows", "rows_per_cta")),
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


def test_fused_rms_norm_accepts_out_dtype():
    """``fused_rms_norm`` honors explicit ``out_dtype`` (used by Inkling 2 fp32-to-bf16 pre-norms)."""
    x = torch.empty((0, 64), dtype=torch.float32, requires_grad=True)
    w = torch.ones(64, dtype=torch.float32)
    y = fused_rms_norm(x, w, 1e-6, casting_mode="gemma", out_dtype=torch.bfloat16)
    assert y.dtype == torch.bfloat16
    y.sum().backward()
    assert x.grad is not None and x.grad.dtype == torch.float32
    with torch.no_grad():
        y_ng = fused_rms_norm(x.detach(), w, 1e-6, casting_mode="gemma", out_dtype=torch.bfloat16)
    assert y_ng.dtype == torch.bfloat16


@pytest.mark.parametrize("capability", [90, 100, 103])
def test_dual_rms_bwd_hoisted_loads_has_zero_spills(capability):
    """Mistral 4 ``dual_rms`` backward (1024/256/64) with hoisted Q/KV/ROT loads compiles at ``num_warps=4`` with 0
    ``.local`` register spills on SM90/100/103."""
    src = ASTSource(
        fn=_dual_llama_rms_norm_split_bwd_kernel,
        signature={
            "dy_q_ptr": "*bf16",
            "dy_kv_ptr": "*bf16",
            "dy_rot_ptr": "*bf16",
            "x_ptr": "*bf16",
            "wq_ptr": "*fp32",
            "wkv_ptr": "*fp32",
            "rstd_q_ptr": "*fp32",
            "rstd_kv_ptr": "*fp32",
            "dx_ptr": "*bf16",
            "dw_part_ptr": "*fp32",
            "n_rows": "i32",
            "dy_q_row_stride": "i32",
            "dy_kv_row_stride": "i32",
            "dy_rot_row_stride": "i32",
            "x_row_stride": "i32",
            "d_q": "i32",
            "d_kv": "i32",
            "d_rot": "i32",
            "rows_per_cta": "i32",
        },
        constexprs={
            "BLOCK_Q": 1024,
            "BLOCK_KV": 256,
            "BLOCK_ROT": 64,
            "EVEN_Q": True,
            "EVEN_KV": True,
            "EVEN_ROT": True,
            "HAS_DQ": True,
            "HAS_DKV": True,
            "HAS_DROT": True,
            "COMPUTE_DX": True,
            "COMPUTE_DW_Q": True,
            "COMPUTE_DW_KV": True,
        },
    )
    compiled = triton.compile(src, target=GPUTarget("cuda", capability, 32), options={"num_warps": 4})
    ptx = compiled.asm["ptx"]
    assert ".local" not in ptx, f"SM{capability} hoisted dual_rms bwd spilled to .local"


def test_supports_residual_add_rms_norm_gemma_threshold(monkeypatch):
    """Same-dtype Gemma residual+RMSNorm engages at >= 52 MiB (T=10240 @ H=2880) and skips T<=8192."""
    monkeypatch.setattr("halo.kernels.rms_norm.supports_fused_rms_norm", lambda x, w: True)
    w_bf16 = torch.empty(2880, dtype=torch.bfloat16, device="meta")
    w_fp32 = torch.empty(2880, dtype=torch.float32, device="meta")
    x_8k = torch.empty(1, 8192, 2880, dtype=torch.bfloat16, device="meta")
    x_10k = torch.empty(1, 10240, 2880, dtype=torch.bfloat16, device="meta")
    assert not supports_residual_add_rms_norm(x_8k, w_bf16, casting_mode="gemma")
    assert supports_residual_add_rms_norm(x_10k, w_bf16, casting_mode="gemma")
    assert supports_residual_add_rms_norm(x_8k, w_fp32, casting_mode="gemma")


def test_residual_add_rms_norm_multi_row_matches_eager_interpreted():
    """Multi-row ``rows_per_cta=4`` residual+RMSNorm handles non-multiple-of-4 tails, hoisted ``OFFSET_ONE``
    weights, ``EVEN_H=False``, and both ``llama`` and ``gemma`` modes."""
    probe = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import halo.kernels.rms_norm as rn

torch.manual_seed(23)
rn._RES_NORM_MULTI_ROW_MIN_ROWS = 4
for hidden in (32, 24):
    for casting_mode, offset in (("llama", 0.0), ("gemma", 0.0), ("gemma", 1.0)):
        # n_rows=10 exercises two full 4-row CTAs plus a 2-row tail clamp.
        res = torch.randn(2, 5, hidden, dtype=torch.bfloat16)
        delta = torch.randn(2, 5, hidden, dtype=torch.bfloat16)
        w = torch.randn(hidden, dtype=torch.float32) * 0.5
        gr = torch.randn_like(res)
        gn = torch.randn(2, 5, hidden, dtype=torch.float32 if casting_mode == "llama" else torch.bfloat16)

        r_ref = res.clone().requires_grad_(True)
        d_ref = delta.clone().requires_grad_(True)
        w_ref = w.clone().requires_grad_(True)
        res_out_ref = r_ref + d_ref
        x_f32 = res_out_ref.to(torch.float32)
        rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        w_eff = w_ref + offset
        if casting_mode == "llama":
            norm_ref = (x_f32 * rstd).to(res.dtype) * w_eff
        else:
            norm_ref = (x_f32 * rstd * w_eff).to(res.dtype)
        torch.autograd.backward((res_out_ref, norm_ref), (gr, gn))

        r_tri = res.clone().requires_grad_(True)
        d_tri = delta.clone().requires_grad_(True)
        w_tri = w.clone().requires_grad_(True)
        res_out_tri, norm_tri = rn.residual_add_rms_norm(
            r_tri, d_tri, w_tri, 1e-6, casting_mode=casting_mode, offset=offset
        )
        torch.autograd.backward((res_out_tri, norm_tri), (gr, gn))

        assert torch.allclose(res_out_tri, res_out_ref, atol=2e-2, rtol=2e-2), (
            f"res_out mismatch H={hidden} {casting_mode} off={offset} "
            f"max={(res_out_tri.float() - res_out_ref.float()).abs().max().item():.4g}"
        )
        assert torch.allclose(norm_tri, norm_ref, atol=2e-2, rtol=2e-2), (
            f"norm mismatch H={hidden} {casting_mode} off={offset} "
            f"max={(norm_tri.float() - norm_ref.float()).abs().max().item():.4g}"
        )
        assert torch.allclose(r_tri.grad, r_ref.grad, atol=5e-2, rtol=5e-2)
        assert torch.allclose(d_tri.grad, d_ref.grad, atol=5e-2, rtol=5e-2)
        assert torch.allclose(w_tri.grad, w_ref.grad, atol=5e-2, rtol=5e-2)
        with torch.no_grad():
            res_ng, norm_ng = rn.residual_add_rms_norm(
                res, delta, w, 1e-6, casting_mode=casting_mode, offset=offset
            )
        assert torch.allclose(res_ng, res_out_ref.detach(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(norm_ng, norm_ref.detach(), atol=2e-2, rtol=2e-2)
print("RES_NORM_MULTI_ROW_PASS")
"""
    assert probe_findings(probe, "RES_NORM_MULTI_ROW_PASS") == []


@pytest.mark.parametrize("capability", [90, 100, 103])
@pytest.mark.parametrize(
    ("block_h", "even_h", "llama_cast", "offset_one", "num_warps"),
    [(4096, True, True, False, 8), (4096, False, False, False, 8)],
    ids=["mistral4_h4096", "gpt_oss_h2880"],
)
def test_residual_add_rms_norm_fwd_sm90_sm100_sm103_zero_spills(
    capability, block_h, even_h, llama_cast, offset_one, num_warps
):
    """Multi-row residual-add RMSNorm forward compiles with 0 ``.local`` spills on SM90/100/103."""
    src = ASTSource(
        fn=_residual_add_rms_norm_fwd_kernel,
        signature={
            "res_ptr": "*bf16",
            "delta_ptr": "*bf16",
            "w_ptr": "*fp32" if llama_cast else "*bf16",
            "res_out_ptr": "*bf16",
            "norm_out_ptr": "*fp32" if llama_cast else "*bf16",
            "rstd_ptr": "*fp32",
            "n_rows": "i32",
            "hidden": "i32",
            "rows_per_cta": "i32",
            "eps": "fp32",
        },
        constexprs={
            "BLOCK_H": block_h,
            "EVEN_H": even_h,
            "LLAMA_CAST": llama_cast,
            "OFFSET_ONE": offset_one,
            "SAVE_RSTD": True,
        },
    )
    compiled = triton.compile(src, target=GPUTarget("cuda", capability, 32), options={"num_warps": num_warps})
    assert ".local" not in compiled.asm["ptx"], f"SM{capability} multi-row residual_add_rms_norm spilled to .local"


@pytest.mark.parametrize("capability", [90, 100, 103])
def test_dual_rms_fwd_one_warp_has_zero_spills_and_zero_barriers(capability):
    """Mistral 4 ``dual_rms`` forward (1024/256/64) compiles at 1 warp with 0 ``.local`` spills and 0 ``bar.sync``."""
    src = ASTSource(
        fn=_dual_llama_rms_norm_split_fwd_kernel,
        signature={
            "x_ptr": "*bf16",
            "wq_ptr": "*bf16",
            "wkv_ptr": "*bf16",
            "yq_ptr": "*bf16",
            "ykv_ptr": "*bf16",
            "yrot_ptr": "*bf16",
            "rstd_q_ptr": "*fp32",
            "rstd_kv_ptr": "*fp32",
            "n_rows": "i32",
            "x_row_stride": "i32",
            "d_q": "i32",
            "d_kv": "i32",
            "d_rot": "i32",
            "rows_per_cta": "i32",
            "eps_q": "fp32",
            "eps_kv": "fp32",
        },
        constexprs={
            "BLOCK_Q": 1024,
            "BLOCK_KV": 256,
            "BLOCK_ROT": 64,
            "EVEN_Q": True,
            "EVEN_KV": True,
            "EVEN_ROT": True,
            "SAVE_RSTD": True,
        },
    )
    compiled = triton.compile(src, target=GPUTarget("cuda", capability, 32), options={"num_warps": 1})
    ptx = compiled.asm["ptx"]
    assert ".local" not in ptx, f"SM{capability} 1-warp dual_rms fwd spilled to .local"
    assert "bar.sync" not in ptx, f"SM{capability} 1-warp dual_rms fwd emitted bar.sync"


@pytest.mark.parametrize("capability", [90, 100, 103])
@pytest.mark.parametrize("compute_db,even_h,emit_y", [(False, True, False), (False, True, True), (True, False, False)])
def test_residual_rms_bwd_16w_native_w_has_zero_spills(capability, compute_db, even_h, emit_y):
    """Residual-add RMSNorm backward (16w, ``HAS_D_RES=True``) compiles with 0 ``.local`` spills on SM90/100/103
    for both Mistral 4 (``H=4096, EVEN_H=True, COMPUTE_DB=False``) and GPT-OSS deferred-bias
    (``H=2880, BLOCK_H=4096, EVEN_H=False, COMPUTE_DB=True``), including ``EMIT_Y_INPLACE=True``."""
    src = ASTSource(
        fn=_rms_norm_bwd_1d_kernel,
        signature={
            "dy_ptr": "*bf16",
            "dres_ptr": "*bf16",
            "x_ptr": "*bf16",
            "w_ptr": "*bf16",
            "rstd_ptr": "*fp32",
            "dx_ptr": "*bf16",
            "dw_part_ptr": "*fp32",
            "db_part_ptr": "*fp32",
            "n_rows": "i32",
            "dy_row_stride": "i32",
            "dres_row_stride": "i32",
            "x_row_stride": "i32",
            "hidden": "i32",
            "rows_per_cta": "i32",
        },
        constexprs={
            "BLOCK_H": 4096,
            "EVEN_H": even_h,
            "LLAMA_CAST": even_h,
            "OFFSET_ONE": False,
            "HAS_D_RES": True,
            "COMPUTE_DX": True,
            "COMPUTE_DW": True,
            "COMPUTE_DB": compute_db,
            "FUSED_DW_DB": compute_db,
            "EMIT_Y_INPLACE": emit_y,
        },
    )
    compiled = triton.compile(src, target=GPUTarget("cuda", capability, 32), options={"num_warps": 16})
    assert ".local" not in compiled.asm["ptx"], (
        f"SM{capability} 16w residual_rms bwd (compute_db={compute_db}, emit_y={emit_y}) spilled to .local"
    )


def test_dual_rms_norm_rstd_pair_keeps_16byte_alignment_for_unaligned_rows(monkeypatch):
    """``rstd_pair`` pads row stride to 4 floats so ``rstd_kv = rstd_pair[1]`` stays 16-byte aligned when
    ``n_rows % 4 != 0``, preserving direct C-launcher eligibility."""
    captured = {}

    def fake_launch(kernel, grid, cache_key, dev_idx, align_or, runtime_args, *args, **kwargs):
        captured["align_or"] = align_or
        captured["rstd_q"] = runtime_args[6]
        captured["rstd_kv"] = runtime_args[7]

    monkeypatch.setattr(rms_norm_mod, "launch_triton_kernel", fake_launch)
    x = torch.randn(5, 16 + 8 + 4, dtype=torch.float32)
    wq = torch.ones(16, dtype=torch.float32)
    wkv = torch.ones(8, dtype=torch.float32)
    _, _, _, rstd_pair = rms_norm_mod._dual_llama_rms_norm_split_fwd(
        x, 28, (5,), wq, wkv, 16, 8, 4, 1e-6, 1e-6, save_rstd=True
    )
    assert rstd_pair is not None
    assert rstd_pair.shape == (2, 8)
    assert captured["align_or"] == 0
    assert (captured["rstd_q"].data_ptr() & 15) == 0
    assert (captured["rstd_kv"].data_ptr() & 15) == 0


@pytest.mark.parametrize("capability", [90, 100, 103])
@pytest.mark.parametrize("compute_db,emit_y", [(False, False), (False, True), (True, False)])
def test_split_tile_rms_norm_kernels_zero_spills(capability, compute_db, emit_y):
    """Split-tile (2048+1024) forward and backward kernels compile with zero .local register spills on SM90/100/103."""
    target = GPUTarget("cuda", capability, 32)
    bwd_src = ASTSource(
        fn=_rms_norm_bwd_split_1d_kernel,
        signature={
            "dy_ptr": "*bf16",
            "dres_ptr": "*bf16",
            "x_ptr": "*bf16",
            "w_ptr": "*bf16",
            "rstd_ptr": "*fp32",
            "dx_ptr": "*bf16",
            "dw_part_ptr": "*fp32",
            "db_part_ptr": "*fp32",
            "n_rows": "i32",
            "dy_row_stride": "i32",
            "dres_row_stride": "i32",
            "x_row_stride": "i32",
            "hidden": "i32",
            "rows_per_cta": "i32",
        },
        constexprs={
            "BLOCK_0": 2048,
            "BLOCK_1": 1024,
            "EVEN_1": False,
            "LLAMA_CAST": False,
            "OFFSET_ONE": False,
            "HAS_D_RES": True,
            "COMPUTE_DX": True,
            "COMPUTE_DW": True,
            "COMPUTE_DB": compute_db,
            "FUSED_DW_DB": compute_db,
            "EMIT_Y_INPLACE": emit_y,
        },
    )
    compiled = triton.compile(bwd_src, target=target, options={"num_warps": 8})
    assert ".local" not in compiled.asm["ptx"], (
        f"SM{capability} split bwd (compute_db={compute_db}, emit_y={emit_y}) spilled"
    )
    if not compute_db and not emit_y:
        fwd_src = ASTSource(
            fn=_residual_add_rms_norm_split_fwd_kernel,
            signature={
                "res_ptr": "*bf16",
                "delta_ptr": "*bf16",
                "w_ptr": "*bf16",
                "res_out_ptr": "*bf16",
                "norm_out_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "n_rows": "i32",
                "hidden": "i32",
                "rows_per_cta": "i32",
                "eps": "fp32",
            },
            constexprs={
                "BLOCK_0": 2048,
                "BLOCK_1": 1024,
                "EVEN_1": False,
                "LLAMA_CAST": False,
                "OFFSET_ONE": False,
                "SAVE_RSTD": True,
            },
        )
        compiled_fwd = triton.compile(fwd_src, target=target, options={"num_warps": 8})
        assert ".local" not in compiled_fwd.asm["ptx"], f"SM{capability} split fwd spilled"
        scale_src = ASTSource(
            fn=_residual_add_rms_norm_scale_with_rstd_split_fwd_kernel,
            signature={
                "res_ptr": "*bf16",
                "delta_ptr": "*bf16",
                "w_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "res_out_ptr": "*bf16",
                "norm_out_ptr": "*bf16",
                "n_rows": "i32",
                "hidden": "i32",
                "rows_per_cta": "i32",
            },
            constexprs={
                "BLOCK_0": 2048,
                "BLOCK_1": 1024,
                "EVEN_1": False,
                "LLAMA_CAST": False,
                "OFFSET_ONE": False,
            },
        )
        compiled_scale = triton.compile(scale_src, target=target, options={"num_warps": 4})
        assert ".local" not in compiled_scale.asm["ptx"], f"SM{capability} split scale fwd spilled"


def test_bwd_grid_keeps_1k_wide_norms_compact_and_narrow_norms_saturated(monkeypatch):
    """Wide norms keep min_rows=16 at 1k (avoiding dw_part bloat); narrow 2-warp norms use min_rows=8."""
    rms_norm_mod._bwd_grid_cached.cache_clear()
    monkeypatch.setattr(rms_norm_mod, "_sm_count", lambda _dev: 132)
    try:
        rows_wide_1k, ctas_wide_1k = rms_norm_mod._bwd_grid_cached(0, 1024, 1, 8, True, 2)
        assert (rows_wide_1k, ctas_wide_1k) == (16, 64)
        rows_wide_4k, ctas_wide_4k = rms_norm_mod._bwd_grid_cached(0, 4096, 1, 8, True, 2)
        assert (rows_wide_4k, ctas_wide_4k) == (16, 256)
        rows_narrow_1k, ctas_narrow_1k = rms_norm_mod._bwd_grid_cached(0, 1024, 1, 2, True, 12)
        assert (rows_narrow_1k, ctas_narrow_1k) == (8, 128)
    finally:
        rms_norm_mod._bwd_grid_cached.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
