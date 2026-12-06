#!/usr/bin/env python
"""The counting sort behind EP grouped-GEMM routing (``halo/kernels/moe_route_sort.py``) against the torch
construction it replaces, bit for bit, under Triton's interpreter in a fresh process."""

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels import moe_route_sort
from halo.kernels.moe_route_sort import (
    replay_sorted_weights,
    sort_routing_by_expert,
    sort_routing_by_expert_with_replay,
)
from halo.models.gradient_checkpointing import RecomputeScope
from tests.common.repo import probe_findings
from tests.common.route_sort_reference import CASES

_MARKER = "ROUTE_SORT_MISMATCHES:"
# 64-slot blocks and one-block scan chunks: every receive spans several blocks and the scan carries offsets across
# chunks.
_TILINGS = {"launch": "", "many_blocks": "moe_route_sort._BLOCK_SLOTS = 64\nmoe_route_sort._SCAN_TILE = 1\n"}
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from halo.kernels import moe_route_sort
{setup}from tests.common.route_sort_reference import {check}
print({marker!r} + "|".join({check}({args})))
"""
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))
# Every reference case's (top_k, local experts), the shapes the GPU leg runs on Blackwell; sm_90 has only this check.
_SHAPES = sorted({(case.top_k, case.local_experts) for case in CASES})


@pytest.mark.parametrize("tiling", _TILINGS)
def test_the_counting_sort_matches_the_torch_construction(tiling):
    probe = _PROBE.format(setup=_TILINGS[tiling], check="counting_sort_mismatches", marker=_MARKER, args='"cpu"')
    assert probe_findings(probe, _MARKER) == []


def test_the_comparison_and_the_count_check_hold_their_controls():
    probe = _PROBE.format(setup="", check="control_findings", marker=_MARKER, args="")
    assert probe_findings(probe, _MARKER) == []


def test_every_dispatch_size_launches_the_binaries_the_warm_up_compiled():
    """An uncompiled specialization builds between a dispatch and its combine, stalling every peer in DeepEP's
    barrier. The 64-slot tiling keeps interpreted receives cheap."""
    probe = _PROBE.format(setup=_TILINGS["many_blocks"], check="launch_key_findings", marker=_MARKER, args="")
    assert probe_findings(probe, _MARKER) == []


def test_the_launch_key_check_fails_its_negative_control():
    """Every integer specialized at gpt-oss's layout under expert TP: row and slot counts class apart from the
    warm-up's."""
    rebuild = "import triton\nmoe_route_sort._place_kernel = triton.jit(moe_route_sort._place_kernel.fn)\n"
    probe = _PROBE.format(
        setup=_TILINGS["many_blocks"] + rebuild, check="launch_key_findings", marker=_MARKER, args="((4, 8),)"
    )
    findings = probe_findings(probe, _MARKER)
    assert findings and all(finding.startswith("_place_kernel") for finding in findings), findings
    assert any("n_rows" in finding for finding in findings) and any("n_valid" in finding for finding in findings)


def test_every_receive_size_backward_launches_only_kernels_the_warm_up_loaded():
    """A kernel's first launch between dispatch and combine stalls every peer."""
    probe = _PROBE.format(setup=_TILINGS["many_blocks"], check="backward_kernel_findings", marker=_MARKER, args="")
    assert probe_findings(probe, _MARKER) == []


def test_the_backward_kernel_check_fails_its_negative_control():
    """``index_select`` takes a separate kernel for an index of up to 16 rows."""
    rebind = "import torch\ntorch.Tensor.gather = lambda self, dim, index: self.index_select(dim, index)\n"
    probe = _PROBE.format(
        setup=_TILINGS["many_blocks"] + rebind, check="backward_kernel_findings", marker=_MARKER, args=""
    )
    findings = probe_findings(probe, _MARKER)
    assert findings and all("index_select" in finding for finding in findings), findings


class _ReportsCuda(torch.Tensor):
    """Takes the sort's CUDA branch without a GPU."""

    @property
    def is_cuda(self) -> bool:
        return True


@pytest.mark.parametrize("counts", ((2, 0), None), ids=("receive_counts", "ep_size_1"))
def test_on_cuda_every_sort_is_the_counting_sort(monkeypatch, counts):
    """The torch construction's argsort picks kernels by slot count."""
    calls = []
    for name in ("_counting_sort", "_argsort_routing"):
        monkeypatch.setattr(moe_route_sort, name, lambda *args, _name=name: calls.append((_name, args[3])))
    experts, weights = torch.zeros(1, 2, dtype=torch.long), torch.rand(1, 2)
    sort_routing_by_expert(experts.as_subclass(_ReportsCuda), weights, 2, counts)
    sort_routing_by_expert(experts, weights, 2, counts)
    assert calls == [("_counting_sort", counts), ("_argsort_routing", counts)]


def test_mis_sized_counts_raise():
    with pytest.raises(ValueError, match="2 receive counts for 4 local experts"):
        sort_routing_by_expert(torch.zeros(2, 2, dtype=torch.long), torch.rand(2, 2), 4, (3, 1))


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
@pytest.mark.parametrize(("top_k", "local_experts"), _SHAPES)
def test_the_kernels_compile_for_every_target(target, top_k, local_experts):
    k_pad, e_pad = triton.next_power_of_2(top_k), triton.next_power_of_2(local_experts)
    block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": moe_route_sort._BLOCK_SLOTS // k_pad, "E_PAD": e_pad}
    kernels = (
        (moe_route_sort._histogram_kernel, block),
        (moe_route_sort._scan_kernel, {"E_PAD": e_pad, "CHUNK": max(1, moe_route_sort._SCAN_TILE // e_pad)}),
        (moe_route_sort._place_kernel, {**block, "LANE_BITS": moe_route_sort._LANE_BITS}),
        (moe_route_sort._scatter_sorted_weights_kernel, {"BLOCK": moe_route_sort._SCATTER_BLOCK}),
    )
    pointer_types = {"experts_ptr": "*i64", "weights_ptr": "*fp32", "sorted_token_ptr": "*i64"}
    pointer_types |= {"sorted_weight_ptr": "*fp32", "sorted_expert_ptr": "*i64", "inv_map_ptr": "*i64"}
    for kernel, constexprs in kernels:
        signature = {
            name: "constexpr"
            if name in constexprs
            else pointer_types.get(name, "*i32" if name.endswith("_ptr") else "i32")
            for name in kernel.arg_names
        }
        asm = triton.compile(ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=target).asm
        assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], (
            f"{kernel.__name__} not compiled for sm_{target.arch}"
        )


def test_replay_sorted_weights_matches_sort_forward_and_backward():
    """Pass-2 weight replay matches sort_routing_by_expert forward values and weight gradients, including n_valid==0."""
    torch.manual_seed(0)
    for all_remote in (False, True):
        experts = (
            torch.full((9, 4), -1, dtype=torch.long) if all_remote else torch.randint(-1, 6, (9, 4), dtype=torch.long)
        )
        counts = tuple(int((experts == e).sum().item()) for e in range(6))
        w1 = torch.randn((9, 4), dtype=torch.float32)
        w2 = torch.randn((9, 4), dtype=torch.float32, requires_grad=True)
        w2_ref = w2.detach().clone().requires_grad_(True)

        _, sw1, _, _, _, dest = sort_routing_by_expert_with_replay(experts, w1, 6, counts)
        _, sw2_ref, _, _, _ = sort_routing_by_expert(experts, w2_ref, 6, counts)
        sw2 = replay_sorted_weights(w2, dest, sw1.shape[0])

        assert torch.equal(sw2.detach(), sw2_ref.detach())
        if sw2.numel() > 0:
            grad_out = torch.randn_like(sw2)
            sw2.backward(grad_out)
            sw2_ref.backward(grad_out)
            torch.testing.assert_close(w2.grad, w2_ref.grad, rtol=0, atol=0)


@pytest.mark.parametrize("use_reentrant", (True, False))
def test_compute_route_sort_replay_runs_only_at_ep_gt_1_and_matches_grads(monkeypatch, use_reentrant):
    """At ep_size>1, Pass-2 GC replays Pass-1 sort tables with live weights (matching both reentrant and non-reentrant
    checkpointing); at ep_size==1, replay is disabled so near-tie routing flips cannot mispair Pass-1 tables."""
    torch.manual_seed(1)

    class _StubLayer(EPExpertComputeMixin):
        def __init__(self, ep_size: int, n_local: int):
            self.ep_size = ep_size
            self.experts_per_rank = n_local

    experts = torch.tensor([[0, -1, 2, 1], [1, 0, -1, 3], [3, 2, 0, -1]], dtype=torch.long)
    counts = tuple(int((experts == e).sum().item()) for e in range(4))
    tokens = torch.randn((3, 8), requires_grad=True)
    weights = torch.randn((3, 4), requires_grad=True)

    # ep_size > 1: Pass 1 sorts once; Pass 2 replays via replay_sorted_weights without re-sorting.
    layer_ep2 = _StubLayer(ep_size=2, n_local=4)
    sort_calls = 0
    orig_with_replay = moe_route_sort.sort_routing_by_expert_with_replay

    def _counting_with_replay(*args, **kwargs):
        nonlocal sort_calls
        sort_calls += 1
        return orig_with_replay(*args, **kwargs)

    monkeypatch.setattr(
        "halo.distributed.expert_parallel.moe_layer.compute.sort_routing_by_expert_with_replay",
        _counting_with_replay,
    )
    scope = RecomputeScope()

    def _fn(t, w):
        with scope:
            st, _, _, sw, _, _ = layer_ep2._sort_tokens_for_grouped_mm(t, experts, w, recv_counts=counts)
            return (st.sum(dim=-1) * sw).sum()

    out = torch.utils.checkpoint.checkpoint(_fn, tokens, weights, use_reentrant=use_reentrant)
    out.backward()
    assert sort_calls == 1, f"Pass-2 GC re-ran full sort instead of replaying (calls={sort_calls})"

    # Compare against uncheckpointed reference gradients.
    t_ref = tokens.detach().clone().requires_grad_(True)
    w_ref = weights.detach().clone().requires_grad_(True)
    st_r, _, _, sw_r, _, _ = layer_ep2._sort_tokens_for_grouped_mm(t_ref, experts, w_ref, recv_counts=counts)
    (st_r.sum(dim=-1) * sw_r).sum().backward()
    torch.testing.assert_close(tokens.grad, t_ref.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(weights.grad, w_ref.grad, rtol=1e-6, atol=1e-6)

    # ep_size == 1: must NEVER touch RecomputeScope route_sort slot even inside an active scope.
    layer_ep1 = _StubLayer(ep_size=1, n_local=4)
    ep1_experts = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.long)
    ep1_scope = RecomputeScope()
    with ep1_scope:
        layer_ep1._sort_tokens_for_grouped_mm(torch.randn(2, 8), ep1_experts, torch.randn(2, 4), recv_counts=None)
    assert ep1_scope._slots == {}, "ep_size==1 must never populate route_sort replay slots"


def test_scatter_sorted_weights_kernel_under_interpreter():
    """Exercise _scatter_sorted_weights_kernel directly under TRITON_INTERPRET=1 against sort_routing_by_expert."""
    marker = "SCATTER_WEIGHTS_MISMATCHES:"
    probe = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
from halo.kernels import moe_route_sort

torch.manual_seed(0)
errs = []
for n_tokens, top_k, n_local in ((9, 4, 6), (17, 8, 12)):
    experts = torch.randint(-1, n_local, (n_tokens, top_k), dtype=torch.long)
    counts = tuple(int((experts == e).sum().item()) for e in range(n_local))
    w1 = torch.randn((n_tokens, top_k), dtype=torch.float32)
    w2 = torch.randn((n_tokens, top_k), dtype=torch.float32)
    _, sw1, _, _, _, dest = moe_route_sort.sort_routing_by_expert_with_replay(experts, w1, n_local, counts)
    _, sw2_ref, _, _, _ = moe_route_sort.sort_routing_by_expert(experts, w2, n_local, counts)
    n_valid = sw1.shape[0]
    n_slots = dest.numel()
    out = torch.empty(n_valid, dtype=w2.dtype)
    if n_valid > 0:
        moe_route_sort._scatter_sorted_weights_kernel[(triton.cdiv(n_slots, 64),)](
            w2.contiguous(), dest, out, n_slots, n_valid, BLOCK=64
        )
    if not torch.equal(out, sw2_ref):
        errs.append(f"mismatch_{{n_tokens}}_{{top_k}}_{{n_local}}")
print({marker!r} + "|".join(errs))
"""
    assert probe_findings(probe, marker) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
