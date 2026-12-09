#!/usr/bin/env python
"""Single-launch Triton rotary embeddings: TRITON_INTERPRET forward/backward parity against upstream transformers
``apply_rotary_pos_emb`` (Gemma 4, Qwen3.5 / Zaya / Laguna) and ``apply_rotary_pos_emb_interleave`` (Mistral 4 /
GLM-4.7-Flash), including BSHD layout preservation, strided MLA slices, ``unsqueeze_dim=2``, and batch-1 broadcast."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import triton
from transformers.models.glm4_moe_lite import modeling_glm4_moe_lite
from transformers.models.mistral4 import modeling_mistral4
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_spark import modeling_muse_spark
from transformers.models.step3p7 import modeling_step3p7
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.rotary import (
    _rotary_qkv_half_fwd_kernel,
    fused_rotary_pos_emb,
    fused_rotary_pos_emb_half,
    fused_rotary_pos_emb_interleave,
    fused_rotary_pos_emb_single,
    supports_fused_rotary,
)
from halo.models.attention.rotary import apply_fused_rotary_patches
from tests.common.repo import probe_findings

_MARKER = "ROTARY_TRITON_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb as gemma4_rope
from transformers.models.gpt_oss.modeling_gpt_oss import apply_rotary_pos_emb as gpt_oss_rope
from transformers.models.mistral4.modeling_mistral4 import apply_rotary_pos_emb_interleave as mistral4_interleave
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import apply_rotary_pos_emb as qwen35_rope

from halo.kernels.rotary import _FusedRotaryQK, _FusedRotarySingle

findings = []
torch.manual_seed(0)

# 1. Single-tensor (Gemma 4): full width, BSHD transpose preservation, asymmetric cos/sin, unsqueeze_dim=1 and 2.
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
    if transposed and unsqueeze_dim == 1:
        if not y_got.transpose(1, 2).is_contiguous():
            findings.append(f"{{name}}: output lost BSHD layout")
        dy = dy.transpose(1, 2).contiguous().transpose(1, 2)
    y_ref.backward(dy)
    y_got.backward(dy)
    if transposed and unsqueeze_dim == 1 and not x_got.grad.transpose(1, 2).is_contiguous():
        findings.append(f"{{name}}: grad_in lost BSHD layout")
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
    oq_got, ok_got = _FusedRotaryQK.apply(q_got, k_got, cos, sin, 1, False, False)
    if not (oq_got.transpose(1, 2).is_contiguous() and ok_got.transpose(1, 2).is_contiguous()):
        findings.append(f"{{name}}: Q/K output lost BSHD layout")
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

# 3. Interleaved-in de-interleaving Q/K (Mistral 4 / GLM-4.7-Flash MLA strided slices with H_k=1 and unsqueeze_dim=2).
for name, b, hq, hk, s, r, unsqueeze_dim, dtype, k_grad in (
    ("mistral4_mla_bf16", 2, 8, 1, 9, 64, 1, torch.bfloat16, True),
    ("mistral4_mla_fp32_frozen_k", 2, 5, 1, 7, 48, 1, torch.float32, False),
    ("mistral4_bf16_u2", 2, 4, 2, 7, 32, 2, torch.bfloat16, True),
):
    if unsqueeze_dim == 1:
        # Mirror Mistral4Attention: q_rot split from [B, H, S, nope+rope], k_rot split from [B, S, lora+rope].
        q_full = torch.randn(b, s, hq, 32 + r, dtype=dtype).transpose(1, 2)
        q0 = q_full[..., 32:]
        k_full = torch.randn(b, s, 48 + r, dtype=dtype)
        k0 = k_full[..., 48:].view(b, 1, s, r) if hk == 1 else torch.randn(b, s, hk, r, dtype=dtype).transpose(1, 2)
    else:
        q0 = torch.randn(b, s, hq, r, dtype=dtype)
        k0 = torch.randn(b, s, hk, r, dtype=dtype)
    half_cos = torch.randn(b, s, r // 2, dtype=dtype)
    half_sin = torch.randn(b, s, r // 2, dtype=dtype)
    cos = torch.cat([half_cos, half_cos], dim=-1)
    sin = torch.cat([half_sin, half_sin], dim=-1)
    q_ref = q0.detach().clone().requires_grad_()
    k_ref = k0.detach().clone().requires_grad_(k_grad)
    q_got = q0.detach().clone().requires_grad_()
    k_got = k0.detach().clone().requires_grad_(k_grad)
    oq_ref, ok_ref = mistral4_interleave(q_ref, k_ref, cos, sin, unsqueeze_dim=unsqueeze_dim)
    oq_got, ok_got = _FusedRotaryQK.apply(q_got, k_got, cos, sin, unsqueeze_dim, True, False)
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

# 4. Half-width cos/sin Q/K (GptOss) in both BSHD (unsqueeze_dim=2) and BHSD (unsqueeze_dim=1) layouts.
for name, b, hq, hk, s, d, unsqueeze_dim, dtype, k_grad in (
    ("gptoss_bshd_bf16", 2, 8, 2, 9, 64, 2, torch.bfloat16, True),
    ("gptoss_bhsd_fp32_frozen_k", 2, 6, 2, 7, 48, 1, torch.float32, False),
):
    if unsqueeze_dim == 2:
        qkv = torch.randn(b, s, (hq + 2 * hk) * d, dtype=dtype)
        q0 = qkv[..., : hq * d].view(b, s, hq, d)
        k0 = qkv[..., hq * d : (hq + hk) * d].view(b, s, hk, d)
    else:
        q0 = torch.randn(b, s, hq, d, dtype=dtype).transpose(1, 2)
        k0 = torch.randn(b, s, hk, d, dtype=dtype).transpose(1, 2)
    cos = torch.randn(b, s, d // 2, dtype=dtype)
    sin = torch.randn(b, s, d // 2, dtype=dtype)
    q_ref = q0.detach().clone().requires_grad_()
    k_ref = k0.detach().clone().requires_grad_(k_grad)
    q_got = q0.detach().clone().requires_grad_()
    k_got = k0.detach().clone().requires_grad_(k_grad)
    oq_ref, ok_ref = gpt_oss_rope(q_ref, k_ref, cos, sin, unsqueeze_dim=unsqueeze_dim)
    oq_got, ok_got = _FusedRotaryQK.apply(q_got, k_got, cos, sin, unsqueeze_dim, False, True)
    if unsqueeze_dim == 2 and not (oq_got.is_contiguous() and ok_got.is_contiguous()):
        findings.append(f"{{name}}: BSHD output is not contiguous")
    if unsqueeze_dim == 1 and not (oq_got.transpose(1, 2).is_contiguous() and ok_got.transpose(1, 2).is_contiguous()):
        findings.append(f"{{name}}: BHSD output lost BSHD layout")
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
    qi = torch.randn(2, 4, 8, 32, requires_grad=True)
    ki = torch.randn(2, 1, 8, 32, requires_grad=True)
    oqi, oki = fused_rotary_pos_emb_interleave(qi, ki, cos, sin)
    assert oqi.shape == qi.shape and oki.shape == ki.shape
    (oqi.sum() + oki.sum()).backward()
    assert qi.grad is not None and ki.grad is not None
    qh = torch.randn(2, 8, 4, 64, requires_grad=True)
    kh = torch.randn(2, 8, 2, 64, requires_grad=True)
    oqh, okh = fused_rotary_pos_emb_half(qh, kh, cos, sin, unsqueeze_dim=2)
    assert oqh.shape == qh.shape and okh.shape == kh.shape
    (oqh.sum() + okh.sum()).backward()
    assert qh.grad is not None and kh.grad is not None


def test_apply_fused_rotary_patches_installs_interleaved_and_muse_families():
    orig = (
        modeling_mistral4.apply_rotary_pos_emb,
        modeling_mistral4.apply_rotary_pos_emb_interleave,
        modeling_glm4_moe_lite.apply_rotary_pos_emb,
        modeling_glm4_moe_lite.apply_rotary_pos_emb_interleave,
        modeling_muse_spark.apply_rotary_pos_emb,
        modeling_muse_glimmer.apply_rotary_pos_emb,
        modeling_step3p7.apply_rotary_pos_emb,
    )
    try:
        apply_fused_rotary_patches(SimpleNamespace(model_type="mistral4"))
        assert modeling_mistral4.apply_rotary_pos_emb is fused_rotary_pos_emb
        assert modeling_mistral4.apply_rotary_pos_emb_interleave is fused_rotary_pos_emb_interleave
        assert apply_fused_rotary_patches(SimpleNamespace(model_type="mistral4")) == []
        apply_fused_rotary_patches(SimpleNamespace(model_type="glm4_moe_lite"))
        assert modeling_glm4_moe_lite.apply_rotary_pos_emb is fused_rotary_pos_emb
        assert modeling_glm4_moe_lite.apply_rotary_pos_emb_interleave is fused_rotary_pos_emb_interleave
        apply_fused_rotary_patches(SimpleNamespace(model_type="muse_spark"))
        assert modeling_muse_spark.apply_rotary_pos_emb is fused_rotary_pos_emb
        apply_fused_rotary_patches(SimpleNamespace(model_type="muse_glimmer"))
        assert modeling_muse_glimmer.apply_rotary_pos_emb is fused_rotary_pos_emb
        apply_fused_rotary_patches(SimpleNamespace(model_type="step3p7"))
        assert modeling_step3p7.apply_rotary_pos_emb is fused_rotary_pos_emb
    finally:
        modeling_mistral4.apply_rotary_pos_emb, modeling_mistral4.apply_rotary_pos_emb_interleave = orig[0], orig[1]
        modeling_glm4_moe_lite.apply_rotary_pos_emb, modeling_glm4_moe_lite.apply_rotary_pos_emb_interleave = (
            orig[2],
            orig[3],
        )
        modeling_muse_spark.apply_rotary_pos_emb = orig[4]
        modeling_muse_glimmer.apply_rotary_pos_emb = orig[5]
        modeling_step3p7.apply_rotary_pos_emb = orig[6]


def test_fused_rotary_matches_upstream_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


@pytest.mark.parametrize("capability", [90, 100, 103])
@pytest.mark.parametrize(("block_half", "even_h", "num_warps"), [(32, True, 1), (32, False, 1), (64, True, 2)])
def test_rotary_qkv_half_fwd_kernel_zero_spills(capability, block_half, even_h, num_warps):
    """Fused QKV half-cos forward kernel compiles with zero .local spills and keeps all shape/stride args unspecialized."""
    params = {p.name: p for p in _rotary_qkv_half_fwd_kernel.params}
    for name in (
        "n_tokens",
        "seq_len",
        "rows_per_cta",
        "q_blocks",
        "kv_blocks",
        "h_q",
        "h_k",
        "dq_dim",
        "dk_dim",
        "qkv_dim",
        "cos_sb",
        "cos_ss",
        "sin_sb",
        "sin_ss",
    ):
        assert params[name].do_not_specialize, f"_rotary_qkv_half_fwd_kernel.{name} must be unspecialized"
    src = ASTSource(
        fn=_rotary_qkv_half_fwd_kernel,
        signature={
            "qkv_ptr": "*bf16",
            "cos_ptr": "*bf16",
            "sin_ptr": "*bf16",
            "out_q_ptr": "*bf16",
            "out_k_ptr": "*bf16",
            "out_v_ptr": "*bf16",
            "n_tokens": "i32",
            "seq_len": "i32",
            "seq_shift": "i32",
            "seq_mask": "i32",
            "rows_per_cta": "i32",
            "q_blocks": "i32",
            "kv_blocks": "i32",
            "h_q": "i32",
            "h_k": "i32",
            "dq_dim": "i32",
            "dk_dim": "i32",
            "qkv_dim": "i32",
            "cos_sb": "i32",
            "cos_ss": "i32",
            "sin_sb": "i32",
            "sin_ss": "i32",
        },
        constexprs={
            "BLOCK_HALF": block_half,
            "HEADS_PER_CTA": 8,
            "EVEN_H": even_h,
            "SINGLE_BATCH": True,
            "POW2_SEQ": False,
        },
    )
    compiled = triton.compile(src, target=GPUTarget("cuda", capability, 32), options={"num_warps": num_warps})
    assert ".local" not in compiled.asm["ptx"], f"SM{capability} rotary_qkv_half_fwd spilled"
    assert compiled.metadata.shared == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
