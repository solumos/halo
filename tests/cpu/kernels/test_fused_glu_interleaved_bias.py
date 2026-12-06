#!/usr/bin/env python
"""Fused interleaved/biased GLU, biased weighted unpermute, and ``offs``-segmented bias reduction: CPU fallbacks,
interpreted Triton kernels against float64 eager references, and offline compilation for SM90/100/103."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend
from halo.kernels import fused_glu, moe_permute
from halo.kernels.fused_glu import GluCombine
from halo.kernels.moe_permute import (
    MoEGatherPermute,
    MoEWeightedUnpermute,
    build_inv_map,
    sum_by_expert_offs,
    unwrap_padded_wire_tensor,
)
from tests.common.repo import probe_findings

ALPHA = 1.702
LIMIT = 7.0
_MARKER = "INTERLEAVED_BIAS_MISMATCHES:"
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))

_INTERP_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
from halo.kernels import fused_glu, moe_permute
from halo.kernels.fused_glu import GluCombine, gptoss_glu_eager

mismatches = []
torch.manual_seed(0)
alpha, limit = 1.702, 7.0
combine = GluCombine.gptoss(alpha, limit)
args = fused_glu._kernel_args(combine)

# 1. Segmented offs sum (both split_k=1 and split_k=4) with uneven counts, an empty expert (e=1), and tiny expert (<split_k).
counts = [5, 0, 19, 2]
offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)
eids = torch.repeat_interleave(torch.arange(len(counts), dtype=torch.long), torch.tensor(counts))
n_rows = int(offs[-1].item())
width = 70  # non-power-of-2; 2 * width = 140
grad = torch.randn((n_rows, 2 * width), dtype=torch.float32)
ref_sum = torch.zeros((len(counts), 2 * width), dtype=torch.float32)
start = 0
for e, end in enumerate(offs.tolist()):
    if end > start:
        ref_sum[e] = grad[start:end].double().sum(0).float()
    start = end
for split_k in (1, 4):
    partials = torch.empty((len(counts), split_k, 2 * width), dtype=torch.float32)
    moe_permute._segmented_sum_offs_kernel[(len(counts), split_k, triton.cdiv(2 * width, 64))](
        grad, offs, partials, n_rows, 2 * width, split_k, BLOCK_W=64, ROWS=16
    )
    got_sum = partials.sum(dim=1)
    if not torch.allclose(got_sum, ref_sum, rtol=1e-5, atol=1e-5):
        mismatches.append(f"segmented_sum_k{split_k} max diff {(got_sum - ref_sum).abs().max().item():.2e}")

# 2. Interleaved GLU + bias forward & backward.
gu = torch.randn((n_rows, 2 * width), dtype=torch.float32) * 3.0
bias = torch.randn((len(counts), 2 * width), dtype=torch.float32) * 0.5
dout = torch.randn((n_rows, width), dtype=torch.float32)
out = torch.empty((n_rows, width), dtype=torch.float32)
dgu = torch.empty_like(gu)
grid = (triton.cdiv(n_rows, 4), triton.cdiv(width, 64))
fused_glu._glu_interleaved_fwd_kernel[grid](
    gu, bias, eids, out, n_rows, width, gu.stride(0), bias.stride(0), **args, HAS_BIAS=True, BLOCK_M=64, ROWS=4
)
fused_glu._glu_interleaved_bwd_kernel[grid](
    gu, bias, eids, dout, dgu, n_rows, width, gu.stride(0), bias.stride(0), dgu.stride(0),
    **args, HAS_BIAS=True, BLOCK_M=64, ROWS=4
)
gu_ref = gu.double().requires_grad_(True)
bias_ref = bias.double().requires_grad_(True)
x_ref = gu_ref + bias_ref.index_select(0, eids)
out_ref = gptoss_glu_eager(x_ref[..., ::2], x_ref[..., 1::2], alpha, limit)
out_ref.backward(dout.double())
if not torch.allclose(out, out_ref.detach().float(), rtol=1e-5, atol=1e-5):
    mismatches.append(f"interleaved_fwd max diff {(out - out_ref.detach().float()).abs().max().item():.2e}")
if not torch.allclose(dgu, gu_ref.grad.float(), rtol=1e-5, atol=1e-5):
    mismatches.append(f"interleaved_bwd max diff {(dgu - gu_ref.grad.float()).abs().max().item():.2e}")
dbias_partials = torch.empty((len(counts), 2, 2 * width), dtype=torch.float32)
moe_permute._segmented_sum_offs_kernel[(len(counts), 2, triton.cdiv(2 * width, 64))](
    dgu, offs, dbias_partials, n_rows, 2 * width, 2, BLOCK_W=64, ROWS=16
)
dbias_got = dbias_partials.sum(dim=1)
if not torch.allclose(dbias_got, bias_ref.grad.float(), rtol=1e-5, atol=1e-5):
    mismatches.append(f"interleaved_dbias max diff {(dbias_got - bias_ref.grad.float()).abs().max().item():.2e}")

# 3. Separate GLU + bias forward & backward (ETP path).
gate, up = gu[..., ::2].contiguous(), gu[..., 1::2].contiguous()
gb, ub = bias[..., ::2].contiguous(), bias[..., 1::2].contiguous()
out_sep = torch.empty((n_rows, width), dtype=torch.float32)
dgate, dup = torch.empty_like(gate), torch.empty_like(up)
fused_glu._glu_fwd_kernel[grid](
    gate, up, gb, ub, eids, out_sep, n_rows, width, gate.stride(0), up.stride(0), gb.stride(0), ub.stride(0),
    **args, HAS_BIAS=True, BLOCK_M=64, ROWS=4
)
fused_glu._glu_bwd_kernel[grid](
    gate, up, gb, ub, eids, dout, dgate, dup, n_rows, width,
    gate.stride(0), up.stride(0), gb.stride(0), ub.stride(0), dgate.stride(0), dup.stride(0),
    **args, HAS_BIAS=True, BLOCK_M=64, ROWS=4
)
if not torch.allclose(out_sep, out_ref.detach().float(), rtol=1e-5, atol=1e-5):
    mismatches.append(f"sep_bias_fwd max diff {(out_sep - out_ref.detach().float()).abs().max().item():.2e}")
if not torch.allclose(dgate, gu_ref.grad[..., ::2].float(), rtol=1e-5, atol=1e-5):
    mismatches.append(f"sep_bias_dgate max diff {(dgate - gu_ref.grad[..., ::2].float()).abs().max().item():.2e}")
if not torch.allclose(dup, gu_ref.grad[..., 1::2].float(), rtol=1e-5, atol=1e-5):
    mismatches.append(f"sep_bias_dup max diff {(dup - gu_ref.grad[..., 1::2].float()).abs().max().item():.2e}")

# 4. Biased weighted unpermute forward & backward, including wire-padded output and single-pass pad kernel.
n_recv, top_k, hidden, wire_width = 12, 4, 70, 96
slot_tok = torch.arange(n_recv, dtype=torch.long).repeat_interleave(top_k)[:n_rows]
perm = torch.randperm(n_rows)
sorted_tok = slot_tok[perm]
inv_map = moe_permute.build_inv_map(sorted_tok, n_recv, top_k)
exp_out = torch.randn((n_rows, hidden), dtype=torch.float32)
weights = torch.randn((n_rows,), dtype=torch.float32)
down_bias = torch.randn((len(counts), hidden), dtype=torch.float32)
grad_comb_padded = torch.randn((n_recv, wire_width), dtype=torch.float32)
grad_comb = grad_comb_padded[:, :hidden]

unperm_out = torch.empty((n_recv, wire_width), dtype=torch.float32)
moe_permute._gather_reduce_kernel[(n_recv, triton.cdiv(wire_width, 64))](
    exp_out, weights, inv_map, down_bias, eids, unperm_out, n_rows, hidden, wire_width,
    TOP_K=top_k, HAS_WEIGHT=True, HAS_BIAS=True, BLOCK_H=64
)
grad_exp = torch.empty_like(exp_out)
grad_w = torch.empty((n_rows,), dtype=torch.float32)
moe_permute._weighted_unpermute_bwd_kernel[(n_rows,)](
    grad_comb_padded, exp_out, weights, sorted_tok, down_bias, eids, grad_exp, grad_w,
    hidden, grad_comb_padded.stride(0), 1, HAS_BIAS=True, BLOCK_H=64
)
exp_ref = exp_out.double().requires_grad_(True)
w_ref = weights.double().requires_grad_(True)
db_ref = down_bias.double().requires_grad_(True)
weighted = (exp_ref + db_ref.index_select(0, eids)) * w_ref.unsqueeze(-1)
comb_ref = torch.zeros((n_recv, hidden), dtype=torch.float64)
comb_ref.index_add_(0, sorted_tok, weighted)
comb_ref.backward(grad_comb.double())
if not torch.allclose(unperm_out[:, :hidden], comb_ref.detach().float(), rtol=1e-5, atol=1e-5):
    mismatches.append(
        f"unperm_bias_fwd max diff {(unperm_out[:, :hidden] - comb_ref.detach().float()).abs().max().item():.2e}"
    )
if not torch.equal(unperm_out[:, hidden:], torch.zeros((n_recv, wire_width - hidden), dtype=torch.float32)):
    mismatches.append("unperm_bias_fwd tail not zero")
if not torch.allclose(grad_exp, exp_ref.grad.float(), rtol=1e-5, atol=1e-5):
    mismatches.append(f"unperm_bias_dexp max diff {(grad_exp - exp_ref.grad.float()).abs().max().item():.2e}")
if not torch.allclose(grad_w, w_ref.grad.float(), rtol=1e-5, atol=1e-5):
    mismatches.append(f"unperm_bias_dw max diff {(grad_w - w_ref.grad.float()).abs().max().item():.2e}")

print("INTERLEAVED_BIAS_MISMATCHES:" + "|".join(mismatches))
"""


def _routing(counts: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)
    eids = torch.repeat_interleave(torch.arange(len(counts), dtype=torch.long), torch.tensor(counts))
    return eids, offs


def test_interpreted_triton_kernels_match_float64_reference():
    assert probe_findings(_INTERP_PROBE, _MARKER) == []


@pytest.mark.parametrize("counts", [[5, 0, 12, 3], [0, 0, 0, 0]], ids=["uneven-with-empty", "all-empty"])
def test_sum_by_expert_offs_cpu_matches_reference(counts):
    eids, offs = _routing(counts)
    n_rows, width = int(offs[-1].item()), 37
    grad = torch.randn((n_rows, width), dtype=torch.bfloat16)
    got = sum_by_expert_offs(grad, offs, out_dtype=torch.float32)
    expected = torch.zeros((len(counts), width), dtype=torch.float32)
    for row in range(n_rows):
        expected[eids[row]] += grad[row].float()
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)


def test_interleaved_and_with_bias_cpu_match_float64_reference():
    torch.manual_seed(1)
    combine = GluCombine.gptoss(ALPHA, LIMIT)
    eids, offs = _routing([4, 0, 7, 2])
    n_rows, width = int(offs[-1].item()), 35
    gu = torch.randn((n_rows, 2 * width), dtype=torch.float64, requires_grad=True)
    bias = torch.randn((4, 2 * width), dtype=torch.float64, requires_grad=True)
    dout = torch.randn((n_rows, width), dtype=torch.float64)

    out_interleaved = combine.interleaved(gu, bias=bias, eids=eids, offs=offs)
    out_interleaved.backward(dout)

    gate_ref = gu.detach()[..., ::2].clone().requires_grad_(True)
    up_ref = gu.detach()[..., 1::2].clone().requires_grad_(True)
    gb_ref = bias.detach()[..., ::2].clone().requires_grad_(True)
    ub_ref = bias.detach()[..., 1::2].clone().requires_grad_(True)
    out_sep = combine.with_bias(gate_ref, up_ref, gate_bias=gb_ref, up_bias=ub_ref, eids=eids, offs=offs)
    out_sep.backward(dout)

    torch.testing.assert_close(out_interleaved, out_sep, rtol=0, atol=1e-12)
    torch.testing.assert_close(gu.grad[..., ::2], gate_ref.grad, rtol=0, atol=1e-12)
    torch.testing.assert_close(gu.grad[..., 1::2], up_ref.grad, rtol=0, atol=1e-12)
    torch.testing.assert_close(bias.grad[..., ::2], gb_ref.grad, rtol=0, atol=1e-12)
    torch.testing.assert_close(bias.grad[..., 1::2], ub_ref.grad, rtol=0, atol=1e-12)


@pytest.mark.parametrize("weight_grad", [True, False], ids=["grad-weights", "frozen-weights"])
def test_weighted_unpermute_with_bias_cpu_matches_reference(weight_grad):
    torch.manual_seed(2)
    eids, offs = _routing([5, 0, 6, 3])
    n_rows, n_recv, top_k, hidden = int(offs[-1].item()), 6, 4, 29
    sorted_tok = torch.arange(n_recv, dtype=torch.long).repeat_interleave(top_k)[:n_rows]
    inv_map = build_inv_map(sorted_tok, n_recv, top_k)

    exp_out = torch.randn((n_rows, hidden), dtype=torch.float64, requires_grad=True)
    weights = torch.randn((n_rows,), dtype=torch.float64, requires_grad=weight_grad)
    bias = torch.randn((4, hidden), dtype=torch.float64, requires_grad=True)
    cotangent = torch.randn((n_recv, hidden), dtype=torch.float64)

    out = MoEWeightedUnpermute.apply(exp_out, weights, sorted_tok, inv_map, None, bias, eids, offs)
    out.backward(cotangent)

    exp_ref = exp_out.detach().clone().requires_grad_(True)
    w_ref = weights.detach().clone().requires_grad_(weight_grad)
    b_ref = bias.detach().clone().requires_grad_(True)
    ref = torch.zeros((n_recv, hidden), dtype=torch.float64)
    ref.index_add_(0, sorted_tok, (exp_ref + b_ref.index_select(0, eids)) * w_ref.unsqueeze(-1))
    ref.backward(cotangent)

    torch.testing.assert_close(out, ref, rtol=0, atol=1e-12)
    torch.testing.assert_close(exp_out.grad, exp_ref.grad, rtol=0, atol=1e-12)
    torch.testing.assert_close(bias.grad, b_ref.grad, rtol=0, atol=1e-12)
    if weight_grad:
        torch.testing.assert_close(weights.grad, w_ref.grad, rtol=0, atol=1e-12)
    else:
        assert weights.grad is None


def test_bias_without_routing_metadata_raises():
    combine = GluCombine.gptoss(ALPHA, LIMIT)
    x = torch.zeros((4, 8))
    b = torch.zeros((2, 8))
    with pytest.raises(ValueError, match="eids and offs"):
        combine.interleaved(x, bias=b)
    with pytest.raises(ValueError, match="eids and offs"):
        combine.with_bias(x[:, :4], x[:, 4:], gate_bias=b[:, :4], up_bias=b[:, 4:])
    with pytest.raises(ValueError, match="eids and offs"):
        MoEWeightedUnpermute.apply(
            torch.zeros((4, 8)),
            torch.ones(4),
            torch.zeros(4, dtype=torch.long),
            torch.zeros((2, 2), dtype=torch.long),
            None,
            b,
        )


def test_wire_padded_permute_and_elastic_backend_skip_redundant_copies():
    torch.manual_seed(3)
    eids, offs = _routing([5, 0, 6, 3])
    n_rows, n_recv, top_k, hidden, wire = int(offs[-1].item()), 6, 4, 28, 32
    sorted_tok = torch.arange(n_recv, dtype=torch.long).repeat_interleave(top_k)[:n_rows]
    inv_map = build_inv_map(sorted_tok, n_recv, top_k)

    # Wire-padded MoEGatherPermute emits a tagged zero-padded backing buffer to its upstream autograd node (DeepEP
    # dispatch backward in production; PyTorch's leaf AccumulateGrad clones non-contiguous grads and strips the tag).
    captured_grad: list[torch.Tensor] = []

    class _CaptureUpstream(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            captured_grad.append(grad)
            return grad

    tokens = torch.randn((n_recv, hidden), dtype=torch.float64, requires_grad=True)
    dispatched = _CaptureUpstream.apply(tokens)
    gathered = MoEGatherPermute.apply(dispatched, sorted_tok, inv_map, wire)
    assert gathered.shape == (n_rows, hidden)
    grad_gathered = torch.randn_like(gathered)
    gathered.backward(grad_gathered)
    assert len(captured_grad) == 1 and captured_grad[0].shape == (n_recv, hidden)
    unwrapped_grad = unwrap_padded_wire_tensor(captured_grad[0], hidden, wire)
    assert unwrapped_grad is not None and unwrapped_grad.shape == (n_recv, wire)
    assert torch.equal(unwrapped_grad[:, hidden:], torch.zeros((n_recv, wire - hidden), dtype=torch.float64))

    # Wire-padded biased MoEWeightedUnpermute returns a [n_recv, hidden] view over a zero-padded [n_recv, wire] buffer.
    exp_out = torch.randn((n_rows, hidden), dtype=torch.float64, requires_grad=True)
    weights = torch.randn((n_rows,), dtype=torch.float64, requires_grad=True)
    bias = torch.randn((4, hidden), dtype=torch.float64, requires_grad=True)
    out = MoEWeightedUnpermute.apply(exp_out, weights, sorted_tok, inv_map, wire, bias, eids, offs)
    assert out.shape == (n_recv, hidden)
    unwrapped_out = unwrap_padded_wire_tensor(out, hidden, wire)
    assert unwrapped_out is not None and unwrapped_out.shape == (n_recv, wire)
    assert torch.equal(unwrapped_out[:, hidden:], torch.zeros((n_recv, wire - hidden), dtype=torch.float64))
    cotangent = torch.randn((n_recv, hidden), dtype=torch.float64)
    out.backward(cotangent)

    exp_ref = exp_out.detach().clone().requires_grad_(True)
    w_ref = weights.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)
    ref = MoEWeightedUnpermute.apply(exp_ref, w_ref, sorted_tok, inv_map, None, b_ref, eids, offs)
    ref.backward(cotangent)
    torch.testing.assert_close(out, ref, rtol=0, atol=1e-12)
    torch.testing.assert_close(exp_out.grad, exp_ref.grad, rtol=0, atol=1e-12)
    torch.testing.assert_close(weights.grad, w_ref.grad, rtol=0, atol=1e-12)
    torch.testing.assert_close(bias.grad, b_ref.grad, rtol=0, atol=1e-12)

    # _ElasticBackend unwraps tagged zero-padded views without allocating a copy (and pads untagged inputs).
    backend = _ElasticBackend(SimpleNamespace(hidden_dim=2880, num_experts=32))
    assert backend.wire_hidden_dim == 3072
    tagged = MoEWeightedUnpermute.apply(
        torch.ones((4, 2880)),
        torch.ones((4,)),
        torch.arange(4, dtype=torch.long),
        torch.arange(4, dtype=torch.long).view(4, 1),
        3072,
    )
    unwrapped_padded = backend._pad(tagged)
    assert unwrapped_padded.shape == (4, 3072)
    assert unwrapped_padded.data_ptr() == tagged.data_ptr()
    assert torch.equal(unwrapped_padded[:, 2880:], torch.zeros((4, 192)))
    unpadded = torch.ones((4, 2880))
    got_padded = backend._pad(unpadded)
    assert got_padded.shape == (4, 3072)
    assert torch.equal(got_padded[:, :2880], unpadded)
    assert torch.equal(got_padded[:, 2880:], torch.zeros((4, 192)))


def test_weighted_unpermute_partial_bias_arity():
    """Calling MoEWeightedUnpermute.apply with 6 or 7 args when bias=None must match backward arity."""
    n_recv, hidden = 4, 8
    exp = torch.randn((n_recv, hidden), requires_grad=True)
    w = torch.randn((n_recv,), requires_grad=True)
    tok = torch.arange(n_recv, dtype=torch.long)
    inv_map = tok.view(n_recv, 1)
    for extra in ((None,), (None, None), (None, None, None)):
        e = exp.detach().clone().requires_grad_(True)
        wt = w.detach().clone().requires_grad_(True)
        out = MoEWeightedUnpermute.apply(e, wt, tok, inv_map, *extra)
        out.sum().backward()
        assert e.grad is not None and wt.grad is not None


@pytest.mark.parametrize("target", _TARGETS, ids=lambda t: f"sm_{t.arch}")
def test_new_triton_kernels_compile_offline(target):
    """Offline compilation guards against architecture-specific Triton lowering bugs on Hopper and Blackwell."""
    common_glu = {
        "ACTIVATION": fused_glu._CLAMPED_SILU,
        "CLAMP_ACTIVATED": False,
        "UP_PLUS_ONE": True,
        "HAS_BIAS": True,
        "BLOCK_M": 512,
        "ROWS": 8,
        "EVEN_W": False,
    }
    even_wide_glu = {**common_glu, "BLOCK_M": 1024, "ROWS": 4, "EVEN_W": True}
    small_width_glu = {**common_glu, "BLOCK_M": 1024, "ROWS": 4, "EVEN_W": False}
    cases = (
        (
            moe_permute._segmented_sum_offs_kernel,
            {"grad_ptr": "*bf16", "offs_ptr": "*i32", "out_ptr": "*fp32"},
            {"BLOCK_W": 128, "ROWS": 16},
        ),
        (
            fused_glu._glu_fwd_kernel,
            {
                "gate_ptr": "*bf16",
                "up_ptr": "*bf16",
                "gate_bias_ptr": "*bf16",
                "up_bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "out_ptr": "*bf16",
                "alpha": "fp32",
                "limit": "fp32",
            },
            common_glu,
        ),
        (
            fused_glu._glu_bwd_kernel,
            {
                "gate_ptr": "*bf16",
                "up_ptr": "*bf16",
                "gate_bias_ptr": "*bf16",
                "up_bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "dout_ptr": "*bf16",
                "dgate_ptr": "*bf16",
                "dup_ptr": "*bf16",
                "alpha": "fp32",
                "limit": "fp32",
            },
            common_glu,
        ),
        (
            fused_glu._glu_interleaved_fwd_kernel,
            {
                "gate_up_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "out_ptr": "*bf16",
                "alpha": "fp32",
                "limit": "fp32",
            },
            common_glu,
        ),
        (
            fused_glu._glu_interleaved_fwd_kernel,
            {
                "gate_up_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "out_ptr": "*bf16",
                "alpha": "fp32",
                "limit": "fp32",
            },
            small_width_glu,
        ),
        (
            fused_glu._glu_interleaved_bwd_kernel,
            {
                "gate_up_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "dout_ptr": "*bf16",
                "dgate_up_ptr": "*bf16",
                "alpha": "fp32",
                "limit": "fp32",
            },
            common_glu,
        ),
        (
            fused_glu._glu_interleaved_bwd_kernel,
            {
                "gate_up_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "dout_ptr": "*bf16",
                "dgate_up_ptr": "*bf16",
                "alpha": "fp32",
                "limit": "fp32",
            },
            small_width_glu,
        ),
        (
            fused_glu._glu_fwd_kernel,
            {
                "gate_ptr": "*bf16",
                "up_ptr": "*bf16",
                "gate_bias_ptr": "*bf16",
                "up_bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "out_ptr": "*bf16",
                "alpha": "fp32",
                "limit": "fp32",
            },
            even_wide_glu,
        ),
        (
            fused_glu._glu_bwd_kernel,
            {
                "gate_ptr": "*bf16",
                "up_ptr": "*bf16",
                "gate_bias_ptr": "*bf16",
                "up_bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "dout_ptr": "*bf16",
                "dgate_ptr": "*bf16",
                "dup_ptr": "*bf16",
                "alpha": "fp32",
                "limit": "fp32",
            },
            even_wide_glu,
        ),
        (
            fused_glu._glu_interleaved_fwd_kernel,
            {
                "gate_up_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "out_ptr": "*bf16",
                "alpha": "fp32",
                "limit": "fp32",
            },
            {**common_glu, "EVEN_W": True},
        ),
        (
            fused_glu._glu_interleaved_bwd_kernel,
            {
                "gate_up_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "dout_ptr": "*bf16",
                "dgate_up_ptr": "*bf16",
                "alpha": "fp32",
                "limit": "fp32",
            },
            {**common_glu, "EVEN_W": True},
        ),
        (
            moe_permute._gather_reduce_kernel,
            {
                "src_ptr": "*bf16",
                "weight_ptr": "*bf16",
                "inv_map_ptr": "*i64",
                "bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "out_ptr": "*bf16",
            },
            {"TOP_K": 4, "HAS_WEIGHT": True, "HAS_BIAS": True, "BLOCK_H": 1024, "EVEN_H": False},
        ),
        (
            fused_glu._glu_interleaved_fwd_kernel,
            {
                "gate_up_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "out_ptr": "*bf16",
                "alpha": "fp32",
                "limit": "fp32",
            },
            {**common_glu, "EVEN_W": True},
        ),
        (
            fused_glu._glu_interleaved_bwd_kernel,
            {
                "gate_up_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "dout_ptr": "*bf16",
                "dgate_up_ptr": "*bf16",
                "alpha": "fp32",
                "limit": "fp32",
            },
            {**common_glu, "EVEN_W": True},
        ),
        (
            moe_permute._gather_reduce_kernel,
            {
                "src_ptr": "*bf16",
                "weight_ptr": "*bf16",
                "inv_map_ptr": "*i64",
                "bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "out_ptr": "*bf16",
            },
            {"TOP_K": 4, "HAS_WEIGHT": True, "HAS_BIAS": True, "BLOCK_H": 1024, "EVEN_H": True},
        ),
        (
            moe_permute._weighted_unpermute_bwd_kernel,
            {
                "grad_out_ptr": "*bf16",
                "expert_out_ptr": "*bf16",
                "weight_ptr": "*bf16",
                "token_idx_ptr": "*i64",
                "bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "grad_expert_ptr": "*bf16",
                "grad_weight_ptr": "*fp32",
            },
            {"HAS_BIAS": True, "BLOCK_H": 1024, "EVEN_H": False},
        ),
        (
            moe_permute._weighted_unpermute_bwd_kernel,
            {
                "grad_out_ptr": "*bf16",
                "expert_out_ptr": "*bf16",
                "weight_ptr": "*bf16",
                "token_idx_ptr": "*i64",
                "bias_ptr": "*bf16",
                "eids_ptr": "*i64",
                "grad_expert_ptr": "*bf16",
                "grad_weight_ptr": "*fp32",
            },
            {"HAS_BIAS": True, "BLOCK_H": 1024, "EVEN_H": True},
        ),
    )
    for kernel, types, constexprs in cases:
        signature = {name: "constexpr" if name in constexprs else types.get(name, "i32") for name in kernel.arg_names}
        asm = triton.compile(ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=target).asm
        assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], (
            f"{kernel.__name__} not compiled for sm_{target.arch}"
        )
        assert asm.get("ptx"), f"{kernel.__name__} emitted no PTX for sm_{target.arch}"


def test_glu_launch_tile_selection_and_even_width_flag():
    """Width-aware tile selection prefers exact divisors in {1024, 512, 256} (interleaved capped at 512 above 1024)
    and minimizes padded lanes otherwise."""
    assert fused_glu._glu_launch(17, 2048)[1] == {"BLOCK_M": 1024, "ROWS": 4, "EVEN_W": True}
    assert fused_glu._glu_launch(17, 2880)[1] == {"BLOCK_M": 1024, "ROWS": 4, "EVEN_W": False}
    assert fused_glu._glu_launch(17, 2880, interleaved=True)[1] == {"BLOCK_M": 512, "ROWS": 8, "EVEN_W": False}
    assert fused_glu._glu_launch(17, 2048, interleaved=True)[1] == {"BLOCK_M": 512, "ROWS": 8, "EVEN_W": True}
    assert fused_glu._glu_launch(17, 1024, interleaved=True)[1] == {"BLOCK_M": 1024, "ROWS": 4, "EVEN_W": True}
    # Non-1024-multiple model widths select exact divisors with EVEN_W=True to eliminate wasted masked lanes.
    assert fused_glu._glu_launch(17, 768)[1] == {"BLOCK_M": 256, "ROWS": 8, "EVEN_W": True}
    assert fused_glu._glu_launch(17, 1536)[1] == {"BLOCK_M": 512, "ROWS": 8, "EVEN_W": True}
    assert fused_glu._glu_launch(17, 2560)[1] == {"BLOCK_M": 512, "ROWS": 8, "EVEN_W": True}
    assert fused_glu._glu_launch(17, 3072)[1] == {"BLOCK_M": 1024, "ROWS": 4, "EVEN_W": True}


def test_gather_reduce_sorted_sentinel_early_exit_under_interpreter():
    """``_gather_reduce_kernel`` exits its ``TOP_K`` loop on the first ``n_src`` sentinel in ``inv_map`` and handles
    tokens with 0, 1, or partial valid expert slots identically to reference."""
    marker = "EARLY_EXIT_MISMATCHES:"
    probe = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import moe_permute

torch.manual_seed(9)
n_recv, top_k, hidden = 4, 8, 64
# Row 0: 1 slot, Row 1: 0 slots (all n_src), Row 2: 3 slots, Row 3: 2 slots; all packed left as build_inv_map emits.
sorted_tok = torch.tensor([0, 2, 2, 2, 3, 3], dtype=torch.long)
inv_map = moe_permute.build_inv_map(sorted_tok, n_recv, top_k)
src = torch.randn((sorted_tok.numel(), hidden), dtype=torch.float32)
wt = torch.randn((sorted_tok.numel(),), dtype=torch.float32)
out = torch.empty((n_recv, hidden), dtype=torch.float32)
moe_permute._gather_reduce_kernel[(n_recv, 1)](
    src, wt, inv_map, src, sorted_tok, out, sorted_tok.numel(), hidden, hidden,
    TOP_K=top_k, HAS_WEIGHT=True, HAS_BIAS=False, BLOCK_H=64, EVEN_H=True,
)
ref = torch.zeros((n_recv, hidden), dtype=torch.float32)
ref.index_add_(0, sorted_tok, src * wt.unsqueeze(-1))
errs = []
if not torch.allclose(out, ref, atol=1e-5, rtol=1e-5):
    errs.append(f"max_diff={{(out - ref).abs().max().item():.2e}}")
if not torch.equal(out[1], torch.zeros(hidden)):
    errs.append("zero_slot_row_nonzero")
print({marker!r} + "|".join(errs))
"""
    assert probe_findings(probe, marker) == []


def test_even_w_and_even_h_with_padded_wire_under_interpreter():
    """Exercise EVEN_W=True on all 4 GLU kernels and EVEN_H=True on permute kernels (including padded wire
    hidden=64 -> out_cols=96 with trailing canary) under TRITON_INTERPRET=1."""
    marker = "EVEN_TILE_MISMATCHES:"
    probe = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import fused_glu, moe_permute
from halo.kernels.fused_glu import GluCombine

torch.manual_seed(0)
errs = []
comb = GluCombine.gptoss(alpha=1.702, limit=7.0)
n_rows, width, n_exp = 7, 32, 3
eids = torch.arange(n_rows, dtype=torch.long) % n_exp
gu = torch.randn((n_rows, 2 * width), dtype=torch.float32)
b = torch.randn((n_exp, 2 * width), dtype=torch.float32)
dout = torch.randn((n_rows, width), dtype=torch.float32)
g, u = gu[..., 0::2].contiguous(), gu[..., 1::2].contiguous()
gb, ub = b[..., 0::2].contiguous(), b[..., 1::2].contiguous()
g_r = (g + gb[eids]).requires_grad_(True)
u_r = (u + ub[eids]).requires_grad_(True)
out_r = comb._eager(g_r, u_r)
out_r.backward(dout)

out_s = torch.empty((n_rows, width), dtype=torch.float32)
fused_glu._glu_fwd_kernel[(2, 1)](
    g, u, gb, ub, eids, out_s, n_rows, width, width, width, width, width,
    comb.alpha, comb.limit, ACTIVATION=comb.activation, CLAMP_ACTIVATED=comb.clamp_activated,
    UP_PLUS_ONE=comb.up_plus_one, HAS_BIAS=True, BLOCK_M=32, ROWS=4, EVEN_W=True,
)
if not torch.allclose(out_s, out_r.detach(), atol=1e-5, rtol=1e-5):
    errs.append("glu_fwd_even")

dg_s, du_s = torch.empty_like(g), torch.empty_like(u)
fused_glu._glu_bwd_kernel[(2, 1)](
    g, u, gb, ub, eids, dout, dg_s, du_s, n_rows, width, width, width, width, width, width, width,
    comb.alpha, comb.limit, ACTIVATION=comb.activation, CLAMP_ACTIVATED=comb.clamp_activated,
    UP_PLUS_ONE=comb.up_plus_one, HAS_BIAS=True, BLOCK_M=32, ROWS=4, EVEN_W=True,
)
if not (torch.allclose(dg_s, g_r.grad, atol=1e-4, rtol=1e-4) and torch.allclose(du_s, u_r.grad, atol=1e-4, rtol=1e-4)):
    errs.append("glu_bwd_even")

out_i = torch.empty((n_rows, width), dtype=torch.float32)
fused_glu._glu_interleaved_fwd_kernel[(2, 1)](
    gu, b, eids, out_i, n_rows, width, 2 * width, 2 * width,
    comb.alpha, comb.limit, ACTIVATION=comb.activation, CLAMP_ACTIVATED=comb.clamp_activated,
    UP_PLUS_ONE=comb.up_plus_one, HAS_BIAS=True, BLOCK_M=32, ROWS=4, EVEN_W=True,
)
if not torch.allclose(out_i, out_r.detach(), atol=1e-5, rtol=1e-5):
    errs.append("glu_interleaved_fwd_even")

dgu_i = torch.empty_like(gu)
fused_glu._glu_interleaved_bwd_kernel[(2, 1)](
    gu, b, eids, dout, dgu_i, n_rows, width, 2 * width, 2 * width, 2 * width,
    comb.alpha, comb.limit, ACTIVATION=comb.activation, CLAMP_ACTIVATED=comb.clamp_activated,
    UP_PLUS_ONE=comb.up_plus_one, HAS_BIAS=True, BLOCK_M=32, ROWS=4, EVEN_W=True,
)
if not (torch.allclose(dgu_i[..., 0::2], g_r.grad, atol=1e-4, rtol=1e-4) and torch.allclose(dgu_i[..., 1::2], u_r.grad, atol=1e-4, rtol=1e-4)):
    errs.append("glu_interleaved_bwd_even")

# Permute EVEN_H=True with padded wire non-multiple of BLOCK_H (hidden=64, out_cols=96, BLOCK_H=64) + trailing canary.
hidden, out_cols = 64, 96
src = torch.randn((1, hidden), dtype=torch.float32)
wt = torch.tensor([1.5], dtype=torch.float32)
inv = torch.tensor([[0]], dtype=torch.long)
canary = torch.full((1, out_cols + 64), 77.0, dtype=torch.float32)
moe_permute._gather_reduce_kernel[(1, 2)](
    src, wt, inv, src, inv, canary, 1, hidden, out_cols,
    TOP_K=1, HAS_WEIGHT=True, HAS_BIAS=False, BLOCK_H=64, EVEN_H=True,
)
if not torch.allclose(canary[0, :hidden], src[0] * 1.5, atol=1e-5):
    errs.append("permute_even_h_body")
if not torch.equal(canary[0, hidden:out_cols], torch.zeros(out_cols - hidden)):
    errs.append("permute_even_h_pad_zeros")
if not torch.equal(canary[0, out_cols:], torch.full((64,), 77.0)):
    errs.append("permute_even_h_oob_canary")

go = torch.randn((1, hidden), dtype=torch.float32)
ge = torch.empty((1, hidden), dtype=torch.float32)
gw = torch.empty((1,), dtype=torch.float32)
tok = torch.tensor([0], dtype=torch.long)
moe_permute._weighted_unpermute_bwd_kernel[(1,)](
    go, src, wt, tok, src, tok, ge, gw, hidden, hidden, 1, HAS_BIAS=False, BLOCK_H=64, EVEN_H=True,
)
if not (torch.allclose(ge, go * 1.5, atol=1e-5) and torch.allclose(gw, (go * src).sum(dim=-1), atol=1e-4)):
    errs.append("permute_bwd_even_h")

print({marker!r} + "|".join(errs))
"""
    assert probe_findings(probe, marker) == []


def test_bf16_fused_bias_rounds_to_input_dtype_before_glu_and_unpermute():
    """All 6 fused ``+bias`` Triton sites must round to bf16 before GLU / weighted unpermute (sub-ULP bias rounds away
    in bf16, whereas unrounded fp32 leaks into the activation/unpermute and causes multi-layer routing flips)."""
    marker = "BF16_ROUND_MISMATCHES:"
    probe = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import fused_glu, moe_permute

findings = []
n_rows, n_experts, width, hidden = 8, 2, 16, 16
eids = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
# At 4.0 (< limit=7.0), 1 bf16 ULP = 0.03125; adding 0.01 rounds back to 4.0 in bf16 but stays 4.01 in fp32.
gu = torch.full((n_rows, 2 * width), 4.0, dtype=torch.bfloat16)
gu_bias = torch.full((n_experts, 2 * width), 0.01, dtype=torch.bfloat16)
gate = gu[..., 0::2].contiguous()
up = gu[..., 1::2].contiguous()
gb = gu_bias[..., 0::2].contiguous()
ub = gu_bias[..., 1::2].contiguous()
dout = torch.ones((n_rows, width), dtype=torch.bfloat16)
combine = fused_glu.GluCombine.gptoss(alpha=1.702, limit=7.0)

# Reference fwd & bwd (rounded vs unrounded)
g_ref = (gate + gb[eids]).float().requires_grad_(True)
u_ref = (up + ub[eids]).float().requires_grad_(True)
out_ref = combine(g_ref, u_ref)
out_ref.backward(dout.float())

g_unr = (gate.float() + gb[eids].float()).requires_grad_(True)
u_unr = (up.float() + ub[eids].float()).requires_grad_(True)
out_unr = combine(g_unr, u_unr)
out_unr.backward(dout.float())

if (out_ref - out_unr).abs().max().item() < 5e-2:
    findings.append("vacuous GLU fwd separation")
if (g_ref.grad - g_unr.grad).abs().max().item() < 5e-3 or (u_ref.grad - u_unr.grad).abs().max().item() < 5e-3:
    findings.append("vacuous GLU bwd separation")

# 1) _glu_interleaved_fwd_kernel (fp32 output avoids TRITON_INTERPRET bf16 RTZ store masking)
out_if = torch.empty((n_rows, width), dtype=torch.float32)
fused_glu._glu_interleaved_fwd_kernel[(n_rows, 1)](
    gu, gu_bias, eids, out_if, n_rows, width, 2 * width, 2 * width,
    combine.alpha, combine.limit,
    ACTIVATION=combine.activation, CLAMP_ACTIVATED=combine.clamp_activated,
    UP_PLUS_ONE=combine.up_plus_one, HAS_BIAS=True, BLOCK_M=16, ROWS=1,
)
if not torch.allclose(out_if, out_ref.detach(), atol=1e-5, rtol=1e-5):
    findings.append(f"interleaved fwd drift: {{(out_if - out_ref.detach()).abs().max().item()}}")

# 2) _glu_interleaved_bwd_kernel
dgu_ib = torch.empty((n_rows, 2 * width), dtype=torch.float32)
fused_glu._glu_interleaved_bwd_kernel[(n_rows, 1)](
    gu, gu_bias, eids, dout, dgu_ib, n_rows, width, 2 * width, 2 * width, 2 * width,
    combine.alpha, combine.limit,
    ACTIVATION=combine.activation, CLAMP_ACTIVATED=combine.clamp_activated,
    UP_PLUS_ONE=combine.up_plus_one, HAS_BIAS=True, BLOCK_M=16, ROWS=1,
)
if not torch.allclose(dgu_ib[..., 0::2], g_ref.grad, atol=1e-4, rtol=1e-4) or not torch.allclose(dgu_ib[..., 1::2], u_ref.grad, atol=1e-4, rtol=1e-4):
    findings.append("interleaved bwd drift")

# 3) _glu_fwd_kernel (HAS_BIAS=True)
out_sf = torch.empty((n_rows, width), dtype=torch.float32)
fused_glu._glu_fwd_kernel[(n_rows, 1)](
    gate, up, gb, ub, eids, out_sf, n_rows, width, width, width, width, width,
    combine.alpha, combine.limit,
    ACTIVATION=combine.activation, CLAMP_ACTIVATED=combine.clamp_activated,
    UP_PLUS_ONE=combine.up_plus_one, HAS_BIAS=True, BLOCK_M=16, ROWS=1,
)
if not torch.allclose(out_sf, out_ref.detach(), atol=1e-5, rtol=1e-5):
    findings.append(f"split glu fwd drift: {{(out_sf - out_ref.detach()).abs().max().item()}}")

# 4) _glu_bwd_kernel (HAS_BIAS=True)
dg_sb = torch.empty((n_rows, width), dtype=torch.float32)
du_sb = torch.empty((n_rows, width), dtype=torch.float32)
fused_glu._glu_bwd_kernel[(n_rows, 1)](
    gate, up, gb, ub, eids, dout, dg_sb, du_sb, n_rows, width,
    width, width, width, width, width, width,
    combine.alpha, combine.limit,
    ACTIVATION=combine.activation, CLAMP_ACTIVATED=combine.clamp_activated,
    UP_PLUS_ONE=combine.up_plus_one, HAS_BIAS=True, BLOCK_M=16, ROWS=1,
)
if not torch.allclose(dg_sb, g_ref.grad, atol=1e-4, rtol=1e-4) or not torch.allclose(du_sb, u_ref.grad, atol=1e-4, rtol=1e-4):
    findings.append("split glu bwd drift")

# 5) _gather_reduce_kernel (fp32 output avoids TRITON_INTERPRET bf16 RTZ truncating 30.075 -> 30.0)
# At 20.0, 1 bf16 ULP = 0.125; adding 0.05 rounds back to 20.0 in bf16, whereas unrounded fp32 gives 20.05005 * 1.5 = 30.075.
src = torch.full((n_rows, hidden), 20.0, dtype=torch.bfloat16)
dn_bias = torch.full((n_experts, hidden), 0.05, dtype=torch.bfloat16)
weights = torch.full((n_rows,), 1.5, dtype=torch.bfloat16)
tok = torch.arange(n_rows, dtype=torch.long)
inv_map = tok.view(n_rows, 1)
out_u = torch.empty((n_rows, hidden), dtype=torch.float32)
moe_permute._gather_reduce_kernel[(n_rows, 1)](
    src, weights, inv_map, dn_bias, eids, out_u,
    n_rows, hidden, hidden, TOP_K=1, HAS_WEIGHT=True, HAS_BIAS=True, BLOCK_H=16,
)
ref_u = (src + dn_bias[eids]).float() * weights.float().unsqueeze(-1)
unrounded_u = (src.float() + dn_bias[eids].float()) * weights.float().unsqueeze(-1)
if (ref_u - unrounded_u).abs().max().item() < 5e-2:
    findings.append("vacuous unpermute fwd separation")
if not torch.allclose(out_u, ref_u, atol=1e-5, rtol=1e-5):
    findings.append(f"unpermute fwd drift: {{(out_u - ref_u).abs().max().item()}}")

# 6) _weighted_unpermute_bwd_kernel (grad_weight is fp32: 16 * 20.0 = 320.0 vs unrounded 16 * 20.05 = 320.8)
grad_out_u = torch.ones((n_rows, hidden), dtype=torch.bfloat16)
grad_exp = torch.empty((n_rows, hidden), dtype=torch.bfloat16)
grad_w = torch.empty((n_rows,), dtype=torch.float32)
moe_permute._weighted_unpermute_bwd_kernel[(n_rows,)](
    grad_out_u, src, weights, tok, dn_bias, eids, grad_exp, grad_w,
    hidden, hidden, 1, HAS_BIAS=True, BLOCK_H=16,
)
ref_dw = (grad_out_u.float() * (src + dn_bias[eids]).float()).sum(dim=-1)
unr_dw = (grad_out_u.float() * (src.float() + dn_bias[eids].float())).sum(dim=-1)
if (ref_dw - unr_dw).abs().max().item() < 0.5:
    findings.append("vacuous unpermute bwd separation")
if not torch.allclose(grad_w, ref_dw, atol=1e-4, rtol=1e-4):
    findings.append(f"unpermute bwd drift: {{(grad_w - ref_dw).abs().max().item()}}")

print({marker!r} + "|".join(findings))
"""
    assert probe_findings(probe, marker) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
