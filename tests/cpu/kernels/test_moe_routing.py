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
    _ROUTING_2D_BLOCK_M,
    _moe_routing_bwd_2d_kernel,
    _moe_routing_bwd_kernel,
    _moe_routing_fwd_2d_kernel,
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
# Also exercise the 2D multi-row kernels on non-multiple-of-4 token counts and adversarial tiny-prob rows.
import halo.kernels.moe_routing as mr
mr._ROUTING_2D_MIN_TOKENS = 1
for use_softmax in (False, True):
    for norm_topk_prob, eps in ((True, 0.0), (True, 1e-20), (False, 0.0)):
        logits2 = torch.randn((7, 16), dtype=torch.float32, requires_grad=True)
        logits2_ref = logits2.detach().clone().requires_grad_(True)
        bias2 = torch.randn((16,), dtype=torch.float32) * 0.25
        idx2, w2 = fused_moe_routing(
            logits2, bias=bias2, top_k=4, use_softmax=use_softmax, norm_topk_prob=norm_topk_prob, norm_eps=eps, routed_scaling_factor=1.5
        )
        idx2_r, w2_r = eager_ref(logits2_ref, bias2, 4, use_softmax, norm_topk_prob, eps, 1.5)
        assert torch.equal(idx2, idx2_r), f"2d idx mismatch: sm={use_softmax}"
        torch.testing.assert_close(w2, w2_r, rtol=1e-5, atol=1e-5)
        gw2 = torch.randn_like(w2)
        w2.backward(gw2)
        w2_r.backward(gw2)
        torch.testing.assert_close(logits2.grad, logits2_ref.grad, rtol=1e-5, atol=1e-5)
adv2 = adv_logits.detach().clone().requires_grad_(True)
_, w_adv2 = fused_moe_routing(
    adv2, bias=adv_bias, top_k=4, use_softmax=True, norm_topk_prob=True, norm_eps=1e-12, routed_scaling_factor=1.0
)
w_adv2.backward(gw_adv)
torch.testing.assert_close(adv2.grad, adv_logits_ref.grad, rtol=1e-5, atol=1e-5)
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
        for cc in (90, 100, 103):
            target = GPUTarget("cuda", cc, 32)
            for use_softmax in (False, True):
                e_pad = 128
                k_pad = 4
                num_warps = _routing_num_warps(e_pad)
                for save_for_bwd in (False, True):
                    fwd_src = ASTSource(
                        fn=_moe_routing_fwd_kernel,
                        signature={
                            "logits_ptr": "*fp32",
                            "bias_ptr": "*fp32",
                            "topk_idx_ptr": "*i64",
                            "raw_scores_ptr": "*fp32",
                            "topk_weights_ptr": "*fp32",
                            "norm_eps": "fp32",
                            "routed_scaling_factor": "fp32",
                        },
                        constexprs={
                            "NUM_EXPERTS": 128,
                            "TOP_K": 4,
                            "K_PAD": k_pad,
                            "E_PAD": e_pad,
                            "EVEN_E": True,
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
                    fwd_c = triton.compile(fwd_src, target=target, options={"num_warps": num_warps})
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
                        "norm_eps": "fp32",
                        "routed_scaling_factor": "fp32",
                    },
                    constexprs={
                        "NUM_EXPERTS": 128,
                        "TOP_K": 4,
                        "E_PAD": e_pad,
                        "EVEN_E": True,
                        "USE_SOFTMAX": use_softmax,
                        "NORM_TOPK_PROB": True,
                        "HAS_LOGITS": use_softmax,
                    },
                    attrs={(3,): [["tt.divisibility", 16]], (4,): [["tt.divisibility", 16]]},
                )
                bwd_c = triton.compile(bwd_src, target=target, options={"num_warps": num_warps})
                bwd_ptx = bwd_c.asm["ptx"]
                self.assertNotIn(".local", bwd_ptx)
                self.assertNotIn("bar.sync", bwd_ptx)
                self.assertEqual(bwd_c.metadata.shared, 0)
                self.assertIn(".v4.", bwd_ptx)

                # 2D multi-row (BLOCK_M=4, 4 warps) fwd & bwd: zero spills on SM90/100/103, zero bar.sync in fwd.
                fwd2d_src = ASTSource(
                    fn=_moe_routing_fwd_2d_kernel,
                    signature={
                        "logits_ptr": "*fp32",
                        "bias_ptr": "*fp32",
                        "topk_idx_ptr": "*i64",
                        "raw_scores_ptr": "*fp32",
                        "topk_weights_ptr": "*fp32",
                        "n_tokens": "i32",
                        "norm_eps": "fp32",
                        "routed_scaling_factor": "fp32",
                    },
                    constexprs={
                        "BLOCK_M": _ROUTING_2D_BLOCK_M,
                        "NUM_EXPERTS": 128,
                        "TOP_K": 4,
                        "K_PAD": k_pad,
                        "E_PAD": e_pad,
                        "EVEN_E": True,
                        "USE_SOFTMAX": use_softmax,
                        "HAS_BIAS": True,
                        "NORM_TOPK_PROB": True,
                        "SAVE_FOR_BWD": True,
                    },
                    attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
                )
                fwd2d_c = triton.compile(fwd2d_src, target=target, options={"num_warps": _ROUTING_2D_BLOCK_M})
                fwd2d_ptx = fwd2d_c.asm["ptx"]
                self.assertNotIn(".local", fwd2d_ptx)
                self.assertNotIn("bar.sync", fwd2d_ptx)
                self.assertEqual(fwd2d_c.metadata.shared, 0)
                self.assertIn(".v4.", fwd2d_ptx)

                bwd2d_src = ASTSource(
                    fn=_moe_routing_bwd_2d_kernel,
                    signature={
                        "grad_weights_ptr": "*fp32",
                        "topk_idx_ptr": "*i64",
                        "raw_scores_ptr": "*fp32",
                        "logits_ptr": "*fp32",
                        "grad_logits_ptr": "*fp32",
                        "n_tokens": "i32",
                        "norm_eps": "fp32",
                        "routed_scaling_factor": "fp32",
                    },
                    constexprs={
                        "BLOCK_M": _ROUTING_2D_BLOCK_M,
                        "NUM_EXPERTS": 128,
                        "TOP_K": 4,
                        "K_PAD": k_pad,
                        "E_PAD": e_pad,
                        "EVEN_E": True,
                        "USE_SOFTMAX": use_softmax,
                        "NORM_TOPK_PROB": True,
                        "HAS_LOGITS": use_softmax,
                    },
                    attrs={(3,): [["tt.divisibility", 16]], (4,): [["tt.divisibility", 16]]},
                )
                bwd2d_c = triton.compile(bwd2d_src, target=target, options={"num_warps": _ROUTING_2D_BLOCK_M})
                self.assertNotIn(".local", bwd2d_c.asm["ptx"])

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
