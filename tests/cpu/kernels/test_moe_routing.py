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
    _moe_routing_bwd_kernel,
    _moe_routing_fwd_kernel,
    _routing_num_warps,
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
        cases = (
            (128, 4, 4, False, True),
            (128, 4, 4, True, True),
            (512, 8, 8, False, True),
            (512, 8, 8, False, False),
        )
        for cc in (90, 100, 103):
            target = GPUTarget("cuda", cc, 32)
            for e_pad, top_k, k_pad, use_softmax, even_e in cases:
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
                            "num_experts": "i32",
                            "norm_eps": "fp32",
                            "routed_scaling_factor": "fp32",
                        },
                        constexprs={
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
                            (5,): [["tt.divisibility", 16]],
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
                        "num_experts": "i32",
                        "norm_eps": "fp32",
                        "routed_scaling_factor": "fp32",
                    },
                    constexprs={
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
                        (5,): [["tt.divisibility", 16]],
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
