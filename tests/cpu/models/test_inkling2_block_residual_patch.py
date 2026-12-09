"""Inkling 2's block attention residual patch: upstream's residual's outputs and input gradients under the eager
attention, from one block state to the full stack and for one and three queries, as plain matmuls;
``apply_inkling2_patches`` installs it."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import triton
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.inkling2_conv import (
    _STATIC_K4_BLOCK_C,
    _STATIC_K4_BLOCK_T,
    _STATIC_K4_NUM_WARPS,
    _static_conv_dx_bwd_k4_kernel,
    _static_conv_fwd_k4_kernel,
)
from halo.kernels.inkling2_glu import (
    _glu_launch,
    _softcapped_swiglu_bwd_kernel,
    _softcapped_swiglu_fwd_kernel,
)
from halo.kernels.inkling2_norm import (
    _MULTIHEAD_BLOCK_R,
    _l2_clip_bwd_kernel,
    _l2_clip_fwd_kernel,
    _l2_clip_multihead_bwd_kernel,
    _l2_clip_multihead_fwd_kernel,
    _resolve_l2_clip_multihead_block_h,
)
from halo.kernels.inkling2_residual import (
    _dual_norm_launch,
    _residual_fused_launch,
    _residual_tiled_bwd_kernel,
    _residual_tiled_fwd_kernel,
    _residual_tiled_launch,
    _resolve_residual_max_blocks,
)
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    UPSTREAM_TEXT_MODEL_FORWARD,
    _block_attention_residual_forward,
    apply_inkling2_patches,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

HIDDEN = 64
# Inkling-2-Small's 48 layers in blocks of 6: the final residual reads all eight finished blocks.
BLOCK_COUNTS = (0, 1, 8)


def _scored(forward, module, block_states, partial):
    block_states.grad = partial.grad = None
    outputs = torch.stack(forward(module, block_states, partial))
    weights = torch.linspace(-1.0, 1.0, HIDDEN)
    (outputs * weights).sum().backward()
    return outputs.detach(), block_states.grad.clone(), partial.grad.clone()


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_patch_is_the_upstream_residual(num_queries, blocks):
    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states = torch.randn(2, 7, blocks, HIDDEN, requires_grad=True)
    partial = torch.randn(2, 7, HIDDEN, requires_grad=True)
    expected = _scored(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, module, block_states, partial)
    actual = _scored(_block_attention_residual_forward, module, block_states, partial)
    assert actual[0].shape == (num_queries, 2, 7, HIDDEN)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_zero_copy_block_tuple_matches_upstream_residual(num_queries, blocks):
    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states = torch.randn(2, 7, blocks, HIDDEN, requires_grad=True)
    partial = torch.randn(2, 7, HIDDEN, requires_grad=True)
    expected = _scored(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, module, block_states, partial)

    block_tuple = tuple(block_states[:, :, i, :].detach().clone().requires_grad_(True) for i in range(blocks))
    partial_t = partial.detach().clone().requires_grad_(True)
    outputs = torch.stack(_block_attention_residual_forward(module, block_tuple, partial_t))
    weights = torch.linspace(-1.0, 1.0, HIDDEN)
    (outputs * weights).sum().backward()
    torch.testing.assert_close(outputs.detach(), expected[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(partial_t.grad, expected[2], rtol=1e-5, atol=1e-6)
    for i, b in enumerate(block_tuple):
        torch.testing.assert_close(b.grad, expected[1][:, :, i, :], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_zero_copy_text_model_matches_upstream_under_checkpointing(use_reentrant):
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"]).train()
    for module in model.modules():
        if isinstance(module, Inkling2BlockAttentionResidual):
            torch.nn.init.normal_(module.query, std=0.5)
    model.config._attn_implementation = "eager"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    input_ids = torch.randint(3, model.config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(7))

    def run_pass():
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=input_ids, use_cache=False).logits
        logits.float().square().mean().backward()
        return logits.detach().clone(), {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }

    patched_logits, patched_grads = run_pass()
    with mock.patch.object(inkling2_modeling.Inkling2TextModel, "forward", UPSTREAM_TEXT_MODEL_FORWARD):
        upstream_logits, upstream_grads = run_pass()
    torch.testing.assert_close(patched_logits, upstream_logits, rtol=1e-5, atol=1e-5)
    assert patched_grads.keys() == upstream_grads.keys()
    for name in upstream_grads:
        torch.testing.assert_close(patched_grads[name], upstream_grads[name], rtol=1e-4, atol=1e-4, msg=name)


def test_apply_installs_the_residual_patch():
    apply_inkling2_patches()
    assert Inkling2BlockAttentionResidual.forward is _block_attention_residual_forward


def test_tiled_residual_ptx_barriers_and_no_spills():
    """Verify roofline tiled residual kernels compile cleanly on SM90/100/103 with zero CUBIN spills, zero
    ``.local`` spills, zero ``bar.sync`` on single-warp kernels, and bounded barriers on multi-warp kernels."""
    hidden = 4608
    for cc in (90, 100, 103):
        target = GPUTarget("cuda", cc, 32)
        for num_q in (1, 3):
            use_tiled_f, split_p2, tile_f, bh, bh1, warps_fwd = _residual_tiled_launch(hidden, num_q, backward=False)
            assert use_tiled_f
            buckets = (1, 3, 8) if num_q == 1 else (2, 4, 8)
            for max_blocks in buckets:
                use_tiled_b, _, tile_b, _, _, warps_bwd = _residual_tiled_launch(
                    hidden, num_q, backward=True, max_blocks=max_blocks
                )
                assert use_tiled_b
                for partial_ty in ("*fp32", "*bf16"):
                    fwd_src = ASTSource(
                        fn=_residual_tiled_fwd_kernel,
                        signature={
                            **{f"b{i}_ptr": "*bf16" for i in range(8)},
                            "partial_ptr": partial_ty,
                            "queries_ptr": "*fp32",
                            "norm_w_ptr": "*fp32",
                            "rstd_ptr": "*fp32",
                            "logits_ptr": "*fp32",
                            "weights_ptr": "*fp32",
                            "out_rstd_ptr": "*fp32",
                            "out_ptr": "*bf16",
                            "num_rows": "i32",
                            "num_blocks": "i32",
                            "block_row_stride": "i32",
                            "hidden": "i32",
                            "eps": "fp32",
                            "norm_eps": "fp32",
                            "scale": "fp32",
                        },
                        constexprs={
                            "FUSE_RMS_NORM": True,
                            "SAVE_STATS": True,
                            "NUM_Q": num_q,
                            "TILE_H": tile_f,
                            "SPLIT_PASS2": split_p2,
                            "BLOCK_H": bh,
                            "BLOCK_H1": bh1,
                            "MAX_BLOCKS": max_blocks,
                        },
                    )
                    compiled_fwd = triton.compile(fwd_src, target=target, options={"num_warps": warps_fwd})
                    ptx_fwd = compiled_fwd.asm["ptx"]
                    bars_fwd = ptx_fwd.count("bar.sync")
                    assert getattr(compiled_fwd, "n_spills", 0) == 0, (
                        f"SM{cc} fwd num_q={num_q} partial={partial_ty} max_blocks={max_blocks} "
                        f"spilled CUBIN (n_spills={compiled_fwd.n_spills}, n_regs={compiled_fwd.n_regs})!"
                    )
                    assert ".local" not in ptx_fwd, (
                        f"SM{cc} fwd num_q={num_q} partial={partial_ty} max_blocks={max_blocks} spilled to .local!"
                    )
                    if warps_fwd == 1:
                        assert bars_fwd == 0, f"SM{cc} fwd num_q={num_q} w=1 emitted bar.sync: {bars_fwd}"
                        assert compiled_fwd.metadata.shared == 0, (
                            f"SM{cc} fwd num_q={num_q} w=1 used SMEM: {compiled_fwd.metadata.shared}"
                        )
                    else:
                        max_bars_fwd = 40 if num_q == 3 else 36
                        assert bars_fwd <= max_bars_fwd, (
                            f"SM{cc} fwd num_q={num_q} max_blocks={max_blocks} too many bar.sync: {bars_fwd}"
                        )

                    bwd_src = ASTSource(
                        fn=_residual_tiled_bwd_kernel,
                        signature={
                            **{f"b{i}_ptr": "*bf16" for i in range(8)},
                            "partial_ptr": partial_ty,
                            "queries_ptr": "*fp32",
                            "norm_w_ptr": "*fp32",
                            "grad_out_ptr": "*bf16",
                            "rstd_ptr": "*fp32",
                            "logits_ptr": "*fp32",
                            "weights_ptr": "*fp32",
                            "out_rstd_ptr": "*fp32",
                            "da_ptr": "*fp32",
                            "dnw_ptr": "*fp32",
                            **{f"dx{i}_ptr": "*bf16" for i in range(8)},
                            "dx_partial_ptr": partial_ty,
                            "skip_dxp_ptr": "*bf16",
                            "num_rows": "i32",
                            "num_blocks": "i32",
                            "block_row_stride": "i32",
                            "write_mask": "i32",
                            "hidden": "i32",
                            "scale": "fp32",
                        },
                        constexprs={
                            "FUSE_RMS_NORM": True,
                            "HAS_SKIP_DXP": True,
                            "ACCUM_DX_BLOCKS": True,
                            "SAVE_DA": False,
                            "SAVE_DNW": False,
                            "NUM_Q": num_q,
                            "TILE_H": tile_b,
                            "MAX_BLOCKS": max_blocks,
                            "HOIST_ACC": num_q == 1 and (warps_bwd > 1 or max_blocks == 1),
                        },
                    )
                    compiled_bwd = triton.compile(bwd_src, target=target, options={"num_warps": warps_bwd})
                    ptx_bwd = compiled_bwd.asm["ptx"]
                    bars_bwd = ptx_bwd.count("bar.sync")
                    assert getattr(compiled_bwd, "n_spills", 0) == 0, (
                        f"SM{cc} bwd num_q={num_q} partial={partial_ty} max_blocks={max_blocks} "
                        f"spilled CUBIN (n_spills={compiled_bwd.n_spills}, n_regs={compiled_bwd.n_regs})!"
                    )
                    assert ".local" not in ptx_bwd, (
                        f"SM{cc} bwd num_q={num_q} partial={partial_ty} max_blocks={max_blocks} spilled to .local!"
                    )
                    if warps_bwd == 1:
                        assert bars_bwd == 0, f"SM{cc} bwd num_q={num_q} w=1 emitted bar.sync: {bars_bwd}"
                        assert compiled_bwd.metadata.shared == 0, (
                            f"SM{cc} bwd num_q={num_q} w=1 used SMEM: {compiled_bwd.metadata.shared}"
                        )
                    else:
                        assert bars_bwd <= 16, (
                            f"SM{cc} bwd num_q={num_q} max_blocks={max_blocks} w={warps_bwd} too many bar.sync: {bars_bwd}"
                        )
            # Also compile unfused (FUSE_RMS_NORM=False) and full-FT (SAVE_DA/SAVE_DNW=True) at MAX_BLOCKS=8.
            use_tiled_b8, _, tile_b8, _, _, warps_bwd8 = _residual_tiled_launch(
                hidden, num_q, backward=True, max_blocks=8
            )
            assert use_tiled_b8
            for fuse_rn, save_da, save_dnw in ((False, False, False), (True, True, True)):
                fwd_extra = ASTSource(
                    fn=_residual_tiled_fwd_kernel,
                    signature={
                        **{f"b{i}_ptr": "*bf16" for i in range(8)},
                        "partial_ptr": "*fp32",
                        "queries_ptr": "*fp32",
                        "norm_w_ptr": "*fp32",
                        "rstd_ptr": "*fp32",
                        "logits_ptr": "*fp32",
                        "weights_ptr": "*fp32",
                        "out_rstd_ptr": "*fp32",
                        "out_ptr": "*bf16" if fuse_rn else "*fp32",
                        "num_rows": "i32",
                        "num_blocks": "i32",
                        "block_row_stride": "i32",
                        "hidden": "i32",
                        "eps": "fp32",
                        "norm_eps": "fp32",
                        "scale": "fp32",
                    },
                    constexprs={
                        "FUSE_RMS_NORM": fuse_rn,
                        "SAVE_STATS": True,
                        "NUM_Q": num_q,
                        "TILE_H": tile_f,
                        "SPLIT_PASS2": split_p2,
                        "BLOCK_H": bh,
                        "BLOCK_H1": bh1,
                        "MAX_BLOCKS": 8,
                    },
                )
                c_fe = triton.compile(fwd_extra, target=target, options={"num_warps": warps_fwd})
                assert getattr(c_fe, "n_spills", 0) == 0 and ".local" not in c_fe.asm["ptx"]
                bwd_extra = ASTSource(
                    fn=_residual_tiled_bwd_kernel,
                    signature={
                        **{f"b{i}_ptr": "*bf16" for i in range(8)},
                        "partial_ptr": "*fp32",
                        "queries_ptr": "*fp32",
                        "norm_w_ptr": "*fp32",
                        "grad_out_ptr": "*bf16" if fuse_rn else "*fp32",
                        "rstd_ptr": "*fp32",
                        "logits_ptr": "*fp32",
                        "weights_ptr": "*fp32",
                        "out_rstd_ptr": "*fp32",
                        "da_ptr": "*fp32",
                        "dnw_ptr": "*fp32",
                        **{f"dx{i}_ptr": "*bf16" for i in range(8)},
                        "dx_partial_ptr": "*fp32",
                        "skip_dxp_ptr": "*fp32",
                        "num_rows": "i32",
                        "num_blocks": "i32",
                        "block_row_stride": "i32",
                        "write_mask": "i32",
                        "hidden": "i32",
                        "scale": "fp32",
                    },
                    constexprs={
                        "FUSE_RMS_NORM": fuse_rn,
                        "HAS_SKIP_DXP": False,
                        "ACCUM_DX_BLOCKS": False,
                        "SAVE_DA": save_da,
                        "SAVE_DNW": save_dnw,
                        "NUM_Q": num_q,
                        "TILE_H": tile_b8,
                        "MAX_BLOCKS": 8,
                        "HOIST_ACC": num_q == 1 and warps_bwd8 > 1,
                    },
                )
                c_be = triton.compile(bwd_extra, target=target, options={"num_warps": warps_bwd8})
                assert getattr(c_be, "n_spills", 0) == 0 and ".local" not in c_be.asm["ptx"]

        # Static K=4 2-row unrolled conv fwd + bwd compile cleanly with zero .local spills on SM90/100/103.
        conv_fwd_src = ASTSource(
            fn=_static_conv_fwd_k4_kernel,
            signature={
                "x_ptr": "*bf16",
                "weight_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "mask_ptr": "*bf16",
                "pos_ptr": "*i64",
                "add_res_ptr": "*fp32",
                "out_ptr": "*fp32",
                "batch": "i32",
                "seq_len": "i32",
                "hidden": "i32",
                "pos_batch_stride": "i32",
                "inv_scale": "fp32",
            },
            constexprs={
                "HAS_BIAS": False,
                "HAS_MASK": False,
                "HAS_POS": False,
                "HAS_ADD_RES": True,
                "EVEN_C": True,
                "BLOCK_T": _STATIC_K4_BLOCK_T,
                "BLOCK_C": _STATIC_K4_BLOCK_C,
            },
        )
        ptx_cf = triton.compile(conv_fwd_src, target=target, options={"num_warps": _STATIC_K4_NUM_WARPS}).asm["ptx"]
        assert ".local" not in ptx_cf, f"SM{cc} static conv K=4 fwd spilled to .local!"

        conv_bwd_src = ASTSource(
            fn=_static_conv_dx_bwd_k4_kernel,
            signature={
                "dy_ptr": "*fp32",
                "weight_ptr": "*bf16",
                "mask_ptr": "*bf16",
                "pos_ptr": "*i64",
                "dx_ptr": "*bf16",
                "d_add_res_ptr": "*fp32",
                "batch": "i32",
                "seq_len": "i32",
                "hidden": "i32",
                "pos_batch_stride": "i32",
                "inv_scale": "fp32",
            },
            constexprs={
                "HAS_MASK": False,
                "HAS_POS": False,
                "WRITE_D_ADD_RES": True,
                "EVEN_C": True,
                "BLOCK_T": _STATIC_K4_BLOCK_T,
                "BLOCK_C": _STATIC_K4_BLOCK_C,
            },
        )
        ptx_cb = triton.compile(conv_bwd_src, target=target, options={"num_warps": _STATIC_K4_NUM_WARPS}).asm["ptx"]
        assert ".local" not in ptx_cb, f"SM{cc} static conv K=4 bwd spilled to .local!"

        # SoftcappedSwiGLU ROWS=4 + SAME_GU_STRIDE compiles with zero .local spills on SM90/100/103.
        _, _, bm, tr, rows_glu, even_w = _glu_launch(65536, 2304)
        glu_fwd_src = ASTSource(
            fn=_softcapped_swiglu_fwd_kernel,
            signature={
                "g_ptr": "*bf16",
                "u_ptr": "*bf16",
                "o_ptr": "*bf16",
                "n_rows": "i32",
                "cols": "i32",
                "stride_g": "i32",
                "stride_u": "i32",
                "stride_o": "i32",
                "gate_softcap": "fp32",
                "up_softcap": "fp32",
                "inv_gate_softcap": "fp32",
                "inv_up_softcap": "fp32",
            },
            constexprs={
                "BLOCK_M": bm,
                "TILE_R": tr,
                "ROWS": rows_glu,
                "EVEN_W": even_w,
                "USE_FAST_TANH": True,
                "SAME_IN_STRIDE": True,
            },
        )
        ptx_gf = triton.compile(glu_fwd_src, target=target, options={"num_warps": 4}).asm["ptx"]
        assert ".local" not in ptx_gf, f"SM{cc} SoftcappedSwiGLU ROWS={rows_glu} fwd spilled to .local!"

        for same_gu in (True, False):
            glu_bwd_src = ASTSource(
                fn=_softcapped_swiglu_bwd_kernel,
                signature={
                    "g_ptr": "*bf16",
                    "u_ptr": "*bf16",
                    "dy_ptr": "*bf16",
                    "dg_ptr": "*bf16",
                    "du_ptr": "*bf16",
                    "n_rows": "i32",
                    "cols": "i32",
                    "stride_g": "i32",
                    "stride_u": "i32",
                    "stride_dy": "i32",
                    "stride_dg": "i32",
                    "stride_du": "i32",
                    "gate_softcap": "fp32",
                    "up_softcap": "fp32",
                    "inv_gate_softcap": "fp32",
                    "inv_up_softcap": "fp32",
                },
                constexprs={
                    "WRITE_G": True,
                    "WRITE_U": True,
                    "BLOCK_M": bm,
                    "TILE_R": tr,
                    "ROWS": rows_glu,
                    "EVEN_W": even_w,
                    "USE_FAST_TANH": True,
                    "SAME_GU_STRIDE": same_gu,
                },
            )
            ptx_gb = triton.compile(glu_bwd_src, target=target, options={"num_warps": 4}).asm["ptx"]
            assert ".local" not in ptx_gb, (
                f"SM{cc} SoftcappedSwiGLU ROWS={rows_glu} SAME_GU={same_gu} bwd spilled to .local!"
            )

        # Multi-head coalesced rel_bias.norm (D=16, BLOCK_H=8, BLOCK_R=32) & single-head HAS_ARANGE_POS PTX check.
        for has_arange in (False, True):
            mh_fwd_src = ASTSource(
                fn=_l2_clip_multihead_fwd_kernel,
                signature={
                    "x_ptr": "*bf16",
                    "scale_ptr": "*bf16",
                    "pos_ptr": "*i64",
                    "out_ptr": "*bf16",
                    "norm_ptr": "*fp32",
                    "seq_len": "i32",
                    "num_heads": "i32",
                    "pos_batch_stride": "i32",
                    "pos_seq_stride": "i32",
                    "threshold": "fp32",
                    "alpha": "fp32",
                    "n_floor": "fp32",
                },
                constexprs={
                    "HAS_SCALE": True,
                    "HAS_LOG_SCALE": True,
                    "HAS_ARANGE_POS": has_arange,
                    "TRANSPOSE_OUT": True,
                    "SAVE_NORM": True,
                    "BLOCK_R": _MULTIHEAD_BLOCK_R,
                    "BLOCK_H": 8,
                    "DIM": 16,
                },
            )
            ptx_mhf = triton.compile(mh_fwd_src, target=target, options={"num_warps": 4}).asm["ptx"]
            assert ".local" not in ptx_mhf, f"SM{cc} multihead norm fwd arange={has_arange} spilled to .local!"
            for from_out in (True, False):
                mh_bwd_src = ASTSource(
                    fn=_l2_clip_multihead_bwd_kernel,
                    signature={
                        "x_or_out_ptr": "*bf16",
                        "norm_ptr": "*fp32",
                        "scale_ptr": "*bf16",
                        "pos_ptr": "*i64",
                        "dy_ptr": "*bf16",
                        "dx_ptr": "*bf16",
                        "ds_part_ptr": "*fp32",
                        "seq_len": "i32",
                        "num_heads": "i32",
                        "pos_batch_stride": "i32",
                        "pos_seq_stride": "i32",
                        "threshold": "fp32",
                        "alpha": "fp32",
                        "n_floor": "fp32",
                    },
                    constexprs={
                        "HAS_SCALE": True,
                        "HAS_LOG_SCALE": True,
                        "HAS_ARANGE_POS": has_arange,
                        "TRANSPOSE_OUT": True,
                        "FROM_OUT": from_out,
                        "WRITE_X": True,
                        "WRITE_SCALE": not from_out,
                        "BLOCK_R": _MULTIHEAD_BLOCK_R,
                        "BLOCK_H": 8,
                        "DIM": 16,
                    },
                )
                ptx_mhb = triton.compile(mh_bwd_src, target=target, options={"num_warps": 4}).asm["ptx"]
                assert ".local" not in ptx_mhb, (
                    f"SM{cc} multihead norm bwd arange={has_arange} from_out={from_out} spilled to .local!"
                )
        q_fwd_src = ASTSource(
            fn=_l2_clip_fwd_kernel,
            signature={
                "x_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "pos_ptr": "*bf16",
                "out_ptr": "*bf16",
                "norm_ptr": "*fp32",
                "n_tokens": "i32",
                "seq_len": "i32",
                "num_heads": "i32",
                "dim": "i32",
                "pos_batch_stride": "i32",
                "pos_seq_stride": "i32",
                "threshold": "fp32",
                "alpha": "fp32",
                "n_floor": "fp32",
            },
            constexprs={
                "HAS_SCALE": True,
                "HAS_LOG_SCALE": True,
                "HAS_MULTI_BATCH": False,
                "TRANSPOSE_OUT": True,
                "SAVE_NORM": True,
                "EVEN_D": True,
                "EVICT_STREAMING": True,
                "BLOCK_R": 32,
                "BLOCK_D": 128,
                "HAS_ARANGE_POS": True,
            },
        )
        assert ".local" not in triton.compile(q_fwd_src, target=target, options={"num_warps": 4}).asm["ptx"]
        q_bwd_src = ASTSource(
            fn=_l2_clip_bwd_kernel,
            signature={
                "x_or_out_ptr": "*bf16",
                "norm_ptr": "*fp32",
                "scale_ptr": "*bf16",
                "pos_ptr": "*bf16",
                "dy_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "ds_part_ptr": "*bf16",
                "n_tokens": "i32",
                "seq_len": "i32",
                "num_heads": "i32",
                "dim": "i32",
                "pos_batch_stride": "i32",
                "pos_seq_stride": "i32",
                "threshold": "fp32",
                "alpha": "fp32",
                "n_floor": "fp32",
            },
            constexprs={
                "HAS_SCALE": True,
                "HAS_LOG_SCALE": True,
                "HAS_MULTI_BATCH": False,
                "TRANSPOSE_OUT": True,
                "FROM_OUT": True,
                "WRITE_X": True,
                "WRITE_SCALE": False,
                "EVEN_D": True,
                "EVICT_STREAMING": True,
                "BLOCK_R": 32,
                "BLOCK_D": 128,
                "HAS_ARANGE_POS": True,
            },
        )
        assert ".local" not in triton.compile(q_bwd_src, target=target, options={"num_warps": 8}).asm["ptx"]


def test_resolve_residual_max_blocks_bucketing():
    """Hot fused-RMSNorm tiled paths bucket ``num_blocks`` into ``{1,3,8}`` (1q) / ``{2,4,8}`` (3q); all
    other paths stay on ``8``, and roofline launch selectors obey alignment & hidden guards."""
    assert [_resolve_residual_max_blocks(k, 1, True, True, False) for k in range(9)] == [1, 1, 3, 3, 8, 8, 8, 8, 8]
    assert [_resolve_residual_max_blocks(k, 3, True, True, False) for k in range(9)] == [2, 2, 2, 4, 4, 8, 8, 8, 8]
    assert _resolve_residual_max_blocks(1, 1, True, True, True) == 8
    assert _resolve_residual_max_blocks(1, 1, False, True, False) == 8
    assert _resolve_residual_max_blocks(1, 1, True, False, False) == 8
    assert _resolve_residual_max_blocks(1, 2, True, True, False) == 8
    # Roofline tiled launch selection rules
    assert _residual_tiled_launch(4608, 1, backward=False) == (True, True, 512, 4096, 512, 4)
    assert _residual_tiled_launch(2304, 1, backward=False) == (True, True, 256, 2048, 256, 4)
    assert _residual_tiled_launch(4096, 1, backward=False) == (False, False, 1, 1, 1, 1)
    assert _residual_tiled_launch(4608, 3, backward=False) == (True, True, 512, 4096, 512, 4)
    assert _residual_tiled_launch(2304, 3, backward=False) == (True, True, 256, 2048, 256, 4)
    assert _residual_tiled_launch(4608, 1, backward=True, max_blocks=1) == (True, False, 512, 1, 1, 4)
    assert _residual_tiled_launch(2304, 1, backward=True, max_blocks=1) == (True, False, 256, 1, 1, 2)
    assert _residual_tiled_launch(4608, 1, backward=True, max_blocks=3) == (True, False, 128, 1, 1, 1)
    assert _residual_tiled_launch(4608, 1, backward=True) == (True, False, 128, 1, 1, 1)
    assert _residual_tiled_launch(2304, 1, backward=True) == (True, False, 128, 1, 1, 1)
    assert _residual_tiled_launch(4608, 3, backward=True) == (True, False, 128, 1, 1, 1)
    assert _residual_tiled_launch(64, 1, backward=False) == (False, False, 1, 1, 1, 1)
    assert _residual_tiled_launch(4608, 2, backward=False) == (False, False, 1, 1, 1, 1)
    # Wave S8-57B: barrier-free 1-warp NUM_Q==4 residual + exact split-tile dual_norm launch
    assert _residual_fused_launch(2304, 4, False) == (False, 128, 1)
    assert _residual_fused_launch(4608, 4, False) == (False, 128, 1)
    assert _dual_norm_launch(2304) == (True, True, 2048, 256, 8)
    assert _dual_norm_launch(4608) == (True, True, 4096, 512, 8)
    assert _dual_norm_launch(768) == (True, True, 512, 256, 4)
    assert _dual_norm_launch(2048) == (True, False, 2048, 1, 8)
    assert _dual_norm_launch(1000) == (True, False, 1024, 1, 4)
    # Multi-head norm selector
    assert _resolve_l2_clip_multihead_block_h(16, 48, 2) == 8
    assert _resolve_l2_clip_multihead_block_h(16, 24, 2) == 8
    assert _resolve_l2_clip_multihead_block_h(16, 4, 2) == 1
    assert _resolve_l2_clip_multihead_block_h(16, 48, 4) == 8
    assert _resolve_l2_clip_multihead_block_h(32, 16, 2) == 4
    assert _resolve_l2_clip_multihead_block_h(32, 16, 4) == 1
    assert _resolve_l2_clip_multihead_block_h(128, 48, 2) == 1
    assert _resolve_l2_clip_multihead_block_h(24, 48, 2) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
