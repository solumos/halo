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

from halo.kernels.inkling2_residual import (
    _q_pad,
    _residual_fused_bwd_kernel,
    _residual_fused_fwd_kernel,
    _residual_fused_launch,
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


def test_split_tile_residual_ptx_barriers_and_no_local_spills():
    """Verify 2D-packed SPLIT_TILE (4608=4096+512) residual kernels compile cleanly on SM90/100/103 with low
    cross-warp ``bar.sync`` counts and zero ``.local`` register spills."""
    hidden = 4608
    for cc in (90, 100, 103):
        target = GPUTarget("cuda", cc, 32)
        for num_q in (1, 3):
            single, split, bh, bh1, warps_fwd = _residual_fused_launch(hidden, num_q, True, backward=False)
            assert not single and split and bh == 4096 and bh1 == 512
            fwd_src = ASTSource(
                fn=_residual_fused_fwd_kernel,
                signature={
                    **{f"b{i}_ptr": "*bf16" for i in range(8)},
                    "partial_ptr": "*fp32",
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
                    "SINGLE_TILE": False,
                    "SAVE_STATS": True,
                    "NUM_Q": num_q,
                    "Q_PAD": _q_pad(num_q),
                    "BLOCK_H": bh,
                    "SPLIT_TILE": True,
                    "BLOCK_H1": bh1,
                },
            )
            compiled_fwd = triton.compile(fwd_src, target=target, options={"num_warps": warps_fwd})
            ptx_fwd = compiled_fwd.asm["ptx"]
            bars_fwd = ptx_fwd.count("bar.sync")
            assert ".local" not in ptx_fwd, f"SM{cc} fwd num_q={num_q} spilled to .local!"
            assert bars_fwd <= 25, f"SM{cc} fwd num_q={num_q} too many bar.sync: {bars_fwd}"

            _, _, _, _, warps_bwd = _residual_fused_launch(hidden, num_q, True, backward=True)
            bwd_src = ASTSource(
                fn=_residual_fused_bwd_kernel,
                signature={
                    **{f"b{i}_ptr": "*bf16" for i in range(8)},
                    "partial_ptr": "*fp32",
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
                    "dx_partial_ptr": "*fp32",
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
                    "SINGLE_TILE": False,
                    "HAS_SKIP_DXP": True,
                    "ACCUM_DX_BLOCKS": True,
                    "SAVE_DA": False,
                    "SAVE_DNW": False,
                    "NUM_Q": num_q,
                    "Q_PAD": _q_pad(num_q),
                    "BLOCK_H": bh,
                    "SPLIT_TILE": True,
                    "BLOCK_H1": bh1,
                },
            )
            compiled_bwd = triton.compile(bwd_src, target=target, options={"num_warps": warps_bwd})
            ptx_bwd = compiled_bwd.asm["ptx"]
            bars_bwd = ptx_bwd.count("bar.sync")
            assert ".local" not in ptx_bwd, f"SM{cc} bwd num_q={num_q} spilled to .local!"
            assert bars_bwd <= 30, f"SM{cc} bwd num_q={num_q} too many bar.sync: {bars_bwd}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
