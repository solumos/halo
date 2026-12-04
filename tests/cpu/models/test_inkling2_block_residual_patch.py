"""Inkling 2's block attention residual patch: upstream's residual's outputs and input gradients under the eager
attention, from one block state to the full stack and for one and three queries, as plain matmuls;
``apply_inkling2_patches`` installs it."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
