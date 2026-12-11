"""CPU, TRITON_INTERPRET, and offline SM90/100/103 PTX compile tests for ``halo/kernels/moe_routing.py`` and
``EPGroupLimitedMoELayerBase`` routing fallback contracts."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_pinned
from halo.kernels.moe_routing import (
    _aux_loss_bwd_kernel,
    _aux_loss_fwd_kernel,
    _aux_loss_reduce_tail_kernel,
    _moe_routing_bwd_kernel,
    _moe_routing_fwd_kernel,
    _routing_num_warps,
    _topk_softmax_bwd_kernel,
    _topk_softmax_fwd_kernel,
)


class TestMoERoutingInterpreterAndPTX(unittest.TestCase):
    def test_triton_interpret_softmax_full_jacobian_and_sigmoid_parity(self) -> None:
        """Run both full-E softmax (Mistral4) and sigmoid+bias routing through TRITON_INTERPRET=1 and verify forward
        outputs plus exact backward gradients (including non-zero gradients on non-selected experts under softmax)."""
        script = r"""
import torch
from halo.kernels.moe_routing import fused_moe_routing

def eager_ref(logits, bias, top_k, use_softmax, norm_topk_prob, norm_eps, scale):
    scores = logits.softmax(dim=-1) if use_softmax else logits.sigmoid()
    sel = scores if bias is None else scores + bias
    idx = torch.topk(sel, k=top_k, dim=-1, sorted=True)[1]
    w = scores.gather(1, idx)
    if norm_topk_prob:
        w = w / (w.sum(dim=-1, keepdim=True) + norm_eps)
    return idx, w * scale

torch.manual_seed(42)
for use_softmax in (False, True):
    for has_bias in (False, True):
        for norm_topk_prob, eps in ((True, 0.0), (True, 1e-15), (True, 1e-20), (False, 0.0)):
            for n_tok, n_exp, top_k, scale in ((0, 12, 4, 2.5), (7, 12, 4, 2.5), (5, 16, 4, 1.0), (5, 24, 6, 1.0)):
                logits = torch.randn((n_tok, n_exp), dtype=torch.float32, requires_grad=True)
                logits_ref = logits.detach().clone().requires_grad_(True)
                bias = torch.randn((n_exp,), dtype=torch.float32) * 0.25 if has_bias else None

                with torch.no_grad():
                    idx_ng, w_ng = fused_moe_routing(
                        logits,
                        bias=bias,
                        top_k=top_k,
                        use_softmax=use_softmax,
                        norm_topk_prob=norm_topk_prob,
                        norm_eps=eps,
                        routed_scaling_factor=scale,
                    )
                idx_f, w_f = fused_moe_routing(
                    logits,
                    bias=bias,
                    top_k=top_k,
                    use_softmax=use_softmax,
                    norm_topk_prob=norm_topk_prob,
                    norm_eps=eps,
                    routed_scaling_factor=scale,
                )
                idx_r, w_r = eager_ref(logits_ref, bias, top_k, use_softmax, norm_topk_prob, eps, scale)
                assert torch.equal(idx_ng, idx_r), f"no_grad idx mismatch: sm={use_softmax} bias={has_bias}"
                torch.testing.assert_close(w_ng, w_r, rtol=1e-5, atol=1e-5)
                assert torch.equal(idx_f, idx_r), f"idx mismatch: sm={use_softmax} bias={has_bias}"
                torch.testing.assert_close(w_f, w_r, rtol=1e-5, atol=1e-5)

                if n_tok > 0:
                    gw = torch.randn_like(w_f)
                    w_f.backward(gw)
                    w_r.backward(gw)
                    torch.testing.assert_close(logits.grad, logits_ref.grad, rtol=1e-5, atol=1e-5)
                    if use_softmax and not norm_topk_prob:
                        # Under unnormalized full-E softmax, non-selected experts receive -p_e * dot != 0.
                        # (When norm_topk_prob=True, p_k / sum_topk(p) is degree-0 homogeneous so Z cancels.)
                        mask = torch.ones((n_tok, n_exp), dtype=torch.bool)
                        mask.scatter_(1, idx_f, False)
                        non_sel_max = logits.grad[mask].abs().max().item()
                        assert non_sel_max > 1e-4, f"Non-selected softmax grad vanished: {non_sel_max}"
                    elif not use_softmax:
                        mask = torch.ones((n_tok, n_exp), dtype=torch.bool)
                        mask.scatter_(1, idx_f, False)
                        assert logits.grad[mask].abs().max().item() == 0.0

# Adversarial bias test: force top-k onto tiny-prob experts so denom != sum_r triggers exact softmax recompute.
adv_logits = torch.full((3, 16), -40.0, dtype=torch.float32)
adv_logits[:, 0] = 0.0
adv_logits = adv_logits.requires_grad_(True)
adv_logits_ref = adv_logits.detach().clone().requires_grad_(True)
adv_bias = torch.zeros((16,), dtype=torch.float32)
adv_bias[1:5] = 2.0
_, w_adv = fused_moe_routing(
    adv_logits, bias=adv_bias, top_k=4, use_softmax=True, norm_topk_prob=True, norm_eps=1e-12, routed_scaling_factor=1.0
)
_, w_adv_ref = eager_ref(adv_logits_ref, adv_bias, 4, True, True, 1e-12, 1.0)
gw_adv = torch.randn_like(w_adv)
w_adv.backward(gw_adv)
w_adv_ref.backward(gw_adv)
torch.testing.assert_close(adv_logits.grad, adv_logits_ref.grad, rtol=1e-5, atol=1e-5)
print("INTERP_MOE_ROUTING_PASS")
"""
        env = {**os.environ, "TRITON_INTERPRET": "1"}
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(
            proc.returncode, 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        self.assertIn("INTERP_MOE_ROUTING_PASS", proc.stdout)

    def test_offline_ptx_compile_sm90_sm100_sm103(self) -> None:
        """Compile forward and backward routing kernels offline across Hopper (sm_90) and Blackwell (sm_100/103)
        and verify zero spills, zero bar.sync, zero shared memory, and 128-bit v4 vectorization."""
        self.assertEqual(_routing_num_warps(512, use_softmax=False, backward=False), 1)
        self.assertEqual(_routing_num_warps(512, use_softmax=False, backward=True), 2)
        self.assertEqual(_routing_num_warps(512, use_softmax=True, backward=False), 2)
        for kernel in (_moe_routing_fwd_kernel, _moe_routing_bwd_kernel):
            params = {p.name: p for p in kernel.params}
            self.assertTrue(params["n_tokens"].do_not_specialize)
            self.assertTrue(params["rows_per_cta"].do_not_specialize)
        cases = (
            (128, 128, 4, 4, False, True),
            (128, 128, 4, 4, True, True),
            (512, 512, 8, 8, False, True),
            (384, 512, 8, 8, False, False),
        )
        for cc in (90, 100, 103):
            target = GPUTarget("cuda", cc, 32)
            for num_experts, e_pad, top_k, k_pad, use_softmax, even_e in cases:
                num_warps_fwd = _routing_num_warps(e_pad, use_softmax=use_softmax, backward=False)
                num_warps_bwd = _routing_num_warps(e_pad, use_softmax=use_softmax, backward=True)
                for save_for_bwd in (False, True):
                    fwd_src = ASTSource(
                        fn=_moe_routing_fwd_kernel,
                        signature={
                            "logits_ptr": "*fp32",
                            "bias_ptr": "*fp32",
                            "topk_idx_ptr": "*i64",
                            "raw_scores_ptr": "*fp32",
                            "topk_weights_ptr": "*fp32",
                            "n_tokens": "i32",
                            "rows_per_cta": "i32",
                            "norm_eps": "fp32",
                            "routed_scaling_factor": "fp32",
                        },
                        constexprs={
                            "NUM_EXPERTS": num_experts,
                            "TOP_K": top_k,
                            "K_PAD": k_pad,
                            "E_PAD": e_pad,
                            "EVEN_E": even_e,
                            "USE_SOFTMAX": use_softmax,
                            "HAS_BIAS": True,
                            "NORM_TOPK_PROB": True,
                            "SAVE_FOR_BWD": save_for_bwd,
                        },
                        attrs={
                            (0,): [["tt.divisibility", 16]],
                            (1,): [["tt.divisibility", 16]],
                        },
                    )
                    fwd_c = triton.compile(fwd_src, target=target, options={"num_warps": num_warps_fwd})
                    fwd_ptx = fwd_c.asm["ptx"]
                    self.assertNotIn(".local", fwd_ptx)
                    self.assertNotIn("bar.sync", fwd_ptx)
                    self.assertEqual(fwd_c.metadata.shared, 0)
                    self.assertIn(".v4.", fwd_ptx)

                bwd_src = ASTSource(
                    fn=_moe_routing_bwd_kernel,
                    signature={
                        "grad_weights_ptr": "*fp32",
                        "topk_idx_ptr": "*i64",
                        "raw_scores_ptr": "*fp32",
                        "logits_ptr": "*fp32",
                        "grad_logits_ptr": "*fp32",
                        "n_tokens": "i32",
                        "rows_per_cta": "i32",
                        "norm_eps": "fp32",
                        "routed_scaling_factor": "fp32",
                    },
                    constexprs={
                        "NUM_EXPERTS": num_experts,
                        "TOP_K": top_k,
                        "E_PAD": e_pad,
                        "EVEN_E": even_e,
                        "USE_SOFTMAX": use_softmax,
                        "NORM_TOPK_PROB": True,
                        "HAS_LOGITS": use_softmax,
                    },
                    attrs={
                        (3,): [["tt.divisibility", 16]],
                        (4,): [["tt.divisibility", 16]],
                    },
                )
                bwd_c = triton.compile(bwd_src, target=target, options={"num_warps": num_warps_bwd})
                bwd_ptx = bwd_c.asm["ptx"]
                self.assertNotIn(".local", bwd_ptx)
                self.assertNotIn("bar.sync", bwd_ptx)
                self.assertEqual(bwd_c.metadata.shared, 0)
                self.assertIn(".v4.", bwd_ptx)

    def test_group_limited_fallback_guards_and_mistral4_score_kind(self) -> None:
        self.assertEqual(EPGroupLimitedMoELayerBase._ROUTING_SCORE_KIND, "sigmoid")
        self.assertEqual(EPMistral4MoELayer._ROUTING_SCORE_KIND, "softmax")
        self.assertIs(EPMistral4MoELayer._routing_scores, EPGroupLimitedMoELayerBase._routing_scores)

        class _FakeCudaLogits:
            is_cuda = True
            ndim = 2

        class _CustomScoreLayer(EPGroupLimitedMoELayerBase):
            def _routing_scores(self, router_logits):
                return router_logits.tanh()

        def _make_stub(cls, **overrides):
            obj = object.__new__(cls)
            defaults = {
                "n_group": 1,
                "_forced_topk_indices": None,
                "num_experts": 128,
                "top_k": 4,
            }
            defaults.update(overrides)
            for k, v in defaults.items():
                setattr(obj, k, v)
            return obj

        logits = _FakeCudaLogits()
        with env_pinned("HALO_FUSED_MOE_ROUTING", "1"):
            self.assertTrue(_make_stub(EPGroupLimitedMoELayerBase)._can_use_fused_routing(logits))
            self.assertTrue(_make_stub(EPMistral4MoELayer)._can_use_fused_routing(logits))
            # CPU tensor -> fallback
            self.assertFalse(_make_stub(EPGroupLimitedMoELayerBase)._can_use_fused_routing(torch.zeros((4, 128))))
            # Group-limited (n_group > 1) -> fallback
            self.assertFalse(_make_stub(EPGroupLimitedMoELayerBase, n_group=8)._can_use_fused_routing(logits))
            # Routing replay armed -> fallback
            self.assertFalse(
                _make_stub(
                    EPGroupLimitedMoELayerBase, _forced_topk_indices=torch.zeros((4, 4))
                )._can_use_fused_routing(logits)
            )
            # Custom _routing_scores override -> fallback
            self.assertFalse(_make_stub(_CustomScoreLayer)._can_use_fused_routing(logits))
            # Experts above cap -> fallback
            self.assertFalse(_make_stub(EPGroupLimitedMoELayerBase, num_experts=1024)._can_use_fused_routing(logits))
            # DTensor-like -> fallback
            self.assertFalse(
                _make_stub(EPGroupLimitedMoELayerBase)._can_use_fused_routing(
                    SimpleNamespace(is_cuda=True, ndim=2, _local_tensor=torch.zeros((4, 128)))
                )
            )
        with env_pinned("HALO_FUSED_MOE_ROUTING", "0"):
            self.assertFalse(_make_stub(EPGroupLimitedMoELayerBase)._can_use_fused_routing(logits))

    def test_triton_interpret_topk_softmax_and_aux_loss_parity(self) -> None:
        """Verify 1-warp ``fused_topk_softmax`` and 1-pass ``fused_load_balancing_loss`` match PyTorch references
        (forward + backward, ties, masked/unmasked, int/float masks, even/uneven experts) under TRITON_INTERPRET=1."""
        script = r"""
import torch
import torch.nn.functional as F
from halo.kernels.moe_routing import fused_load_balancing_loss, fused_topk_softmax
from halo.models.families.gpt_oss import _batched_load_balancing_loss_func

torch.manual_seed(7)
# 1. fused_topk_softmax parity across even (32) and uneven (24) experts, fp32 & bf16, plus exact ties.
for n_tok, n_exp, top_k, dtype in ((0, 32, 4, torch.float32), (9, 32, 4, torch.float32), (7, 32, 4, torch.bfloat16), (6, 24, 4, torch.float32)):
    logits = torch.randn((n_tok, n_exp), dtype=dtype, requires_grad=True)
    if n_tok >= 2:
        with torch.no_grad():
            logits[0, 3] = 5.0
            logits[0, 11] = 5.0
            logits[0, 20] = 5.0
    ref_logits = logits.detach().clone().requires_grad_(True)
    idx_f, w_f = fused_topk_softmax(logits, top_k)
    vals_r, idx_r = torch.topk(ref_logits, top_k, dim=-1)
    w_r = F.softmax(vals_r, dim=-1, dtype=torch.float32).to(dtype)
    if n_tok >= 2:
        # Row 0 has a 3-way tie at (3, 11, 20): fused kernel guarantees deterministic left tie-break.
        assert idx_f[0, :3].tolist() == [3, 11, 20], idx_f[0].tolist()
        assert torch.equal(idx_f[1:], idx_r[1:]), (n_tok, n_exp, idx_f[1:], idx_r[1:])
        assert set(idx_f[0].tolist()) == set(idx_r[0].tolist())
    else:
        assert torch.equal(idx_f, idx_r), (n_tok, n_exp, idx_f, idx_r)
    tol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(w_f, w_r, rtol=tol[0], atol=tol[1])
    if n_tok > 0:
        gw = torch.randn_like(w_f)
        if n_tok >= 2:
            # Equal upstream grad across tied slots so tie-order permutation does not change expected d_logits.
            gw[0, :3] = gw[0, 0]
        w_f.backward(gw)
        w_r.backward(gw)
        torch.testing.assert_close(logits.grad, ref_logits.grad, rtol=tol[0], atol=tol[1])

# 2. fused_load_balancing_loss parity (unmasked, int mask, float mask; 4 layers x 70 tokens x 32 experts).
for mask_kind in ("none", "int", "float"):
    for n_exp in (32, 24):
        raw = [torch.randn((70, n_exp), dtype=torch.float32) for _ in range(4)]
        f_inputs = tuple(t.clone().requires_grad_(True) for t in raw)
        r_inputs = tuple(t.clone().requires_grad_(True) for t in raw)
        if mask_kind == "none":
            mask = None
        elif mask_kind == "int":
            mask = torch.ones((1, 70), dtype=torch.int64)
            mask[0, -17:] = 0
        else:
            mask = torch.rand((1, 70), dtype=torch.float32)
            mask[0, -10:] = 0.0
        loss_f = fused_load_balancing_loss(f_inputs, 4, attention_mask=mask)
        loss_r = _batched_load_balancing_loss_func(r_inputs, num_experts=n_exp, top_k=4, attention_mask=mask)
        torch.testing.assert_close(loss_f, loss_r, rtol=1e-4, atol=1e-4)
        (loss_f * 0.01).backward()
        (loss_r * 0.01).backward()
        for gf, gr in zip(f_inputs, r_inputs, strict=True):
            torch.testing.assert_close(gf.grad, gr.grad, rtol=1e-4, atol=1e-4)
print("INTERP_TOPK_AND_AUX_PASS")
"""
        env = {**os.environ, "TRITON_INTERPRET": "1"}
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(
            proc.returncode, 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        self.assertIn("INTERP_TOPK_AND_AUX_PASS", proc.stdout)

    def test_offline_ptx_compile_topk_softmax_and_aux_loss_zero_spill(self) -> None:
        """Offline SM90/100/103 PTX compile for 1-warp GptOss ``topk_softmax`` and ``aux_loss`` (E=32, K=4)."""
        for cc in (90, 100, 103):
            target = GPUTarget("cuda", cc, 32)
            for fn, sig, constexprs in (
                (
                    _topk_softmax_fwd_kernel,
                    {
                        "logits_ptr": "*bf16",
                        "topk_idx_ptr": "*i64",
                        "topk_weights_ptr": "*bf16",
                        "n_tokens": "i32",
                        "rows_per_cta": "i32",
                        "num_experts": "i32",
                    },
                    {"TOP_K": 4, "K_PAD": 4, "E_PAD": 32, "EVEN_E": True},
                ),
                (
                    _topk_softmax_bwd_kernel,
                    {
                        "grad_weights_ptr": "*bf16",
                        "topk_idx_ptr": "*i64",
                        "topk_weights_ptr": "*bf16",
                        "grad_logits_ptr": "*bf16",
                        "n_tokens": "i32",
                        "rows_per_cta": "i32",
                        "num_experts": "i32",
                    },
                    {"TOP_K": 4, "E_PAD": 32, "EVEN_E": True},
                ),
                (
                    _aux_loss_fwd_kernel,
                    {
                        "base_ptr": "*bf16",
                        "layer_offs_ptr": "*i64",
                        "mask_ptr": "*i64",
                        "partials_ptr": "*fp32",
                        "mask_partials_ptr": "*fp32",
                        "n_tokens": "i32",
                        "rows_per_cta": "i32",
                        "n_ctas_per_layer": "i32",
                        "num_experts": "i32",
                    },
                    {"TOP_K": 4, "E_PAD": 32, "EVEN_E": True, "HAS_MASK": False, "IS_FLOAT_MASK": False},
                ),
                (
                    _aux_loss_bwd_kernel,
                    {
                        "base_ptr": "*bf16",
                        "layer_offs_ptr": "*i64",
                        "mask_ptr": "*i64",
                        "c_base_ptr": "*fp32",
                        "grad_output_ptr": "*fp32",
                        "grad_all_ptr": "*bf16",
                        "n_tokens": "i32",
                        "rows_per_cta": "i32",
                        "num_experts": "i32",
                    },
                    {"E_PAD": 32, "EVEN_E": True, "HAS_MASK": False, "IS_FLOAT_MASK": False},
                ),
            ):
                src = ASTSource(fn=fn, signature=sig, constexprs=constexprs)
                compiled = triton.compile(src, target=target, options={"num_warps": 1})
                ptx = compiled.asm["ptx"]
                self.assertNotIn(".local", ptx, f"{fn.fn.__name__} spilled on sm_{cc}")
                self.assertNotIn("bar.sync", ptx, f"{fn.fn.__name__} emitted bar.sync on sm_{cc}")
                self.assertEqual(compiled.metadata.shared, 0, f"{fn.fn.__name__} used shmem on sm_{cc}")

            for num_exp, has_mask in ((32, False), (32, True), (128, True), (256, False), (384, True)):
                e_pad = max(16, triton.next_power_of_2(num_exp))
                block_r = max(4, 2048 // e_pad)
                warps = 4 if e_pad <= 128 else 8
                tail_src = ASTSource(
                    fn=_aux_loss_reduce_tail_kernel,
                    signature={
                        "partials_ptr": "*fp32",
                        "mask_partials_ptr": "*fp32",
                        "loss_out_ptr": "*fp32",
                        "c_base_ptr": "*fp32",
                        "total_ctas": "i32",
                        "n_mask_ctas": "i32",
                        "num_layers_f": "fp32",
                        "total_rows_unmasked": "fp32",
                        "num_experts_f": "fp32",
                        "num_experts": "i32",
                    },
                    constexprs={
                        "E_PAD": e_pad,
                        "EVEN_E": num_exp == e_pad,
                        "HAS_MASK": has_mask,
                        "BLOCK_R": block_r,
                    },
                )
                compiled = triton.compile(tail_src, target=target, options={"num_warps": warps})
                self.assertNotIn(
                    ".local", compiled.asm["ptx"], f"_aux_loss_reduce_tail_kernel E={num_exp} spilled on sm_{cc}"
                )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
