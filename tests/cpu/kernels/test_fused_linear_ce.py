#!/usr/bin/env python
"""Coarse-chunk fused linear cross-entropy parity against PyTorch's ``ForCausalLMLoss`` on CPU across softcapping,
multi-chunk accumulation, ignored tokens, ``num_items_in_batch`` normalization, frozen head weights and token
accuracy."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.fused_linear_ce import coarse_chunk_fused_linear_cross_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX


def _reference_loss_and_acc(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    softcap: float | None,
    num_items_in_batch=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = F.linear(hidden, weight)
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss = ForCausalLMLoss(
        logits=logits,
        labels=labels,
        vocab_size=weight.shape[0],
        num_items_in_batch=num_items_in_batch,
    )
    shift_logits = logits[:, :-1]
    shift_labels = labels[:, 1:]
    valid = shift_labels != LABEL_IGNORE_INDEX
    acc = ((shift_logits.argmax(dim=-1) == shift_labels) & valid).sum().float() / valid.sum().clamp(min=1)
    return loss, acc


@pytest.mark.parametrize("softcap", [None, 30.0], ids=["plain", "softcap30"])
@pytest.mark.parametrize("chunk_rows", [5, 64], ids=["multi_chunk", "single_chunk"])
@pytest.mark.parametrize("num_items_in_batch", [None, 24, torch.tensor(24)], ids=["mean", "int_norm", "tensor_norm"])
def test_coarse_chunk_flce_matches_reference_loss_accuracy_and_grads(softcap, chunk_rows, num_items_in_batch):
    torch.manual_seed(0)
    batch, seq, hidden_dim, vocab = 2, 13, 16, 47
    hidden_ref = torch.randn(batch, seq, hidden_dim, requires_grad=True)
    weight_ref = torch.randn(vocab, hidden_dim, requires_grad=True)
    labels = torch.randint(0, vocab, (batch, seq))
    labels[:, :4] = LABEL_IGNORE_INDEX
    labels[1, 9:] = LABEL_IGNORE_INDEX

    hidden_fused = hidden_ref.detach().clone().requires_grad_(True)
    weight_fused = weight_ref.detach().clone().requires_grad_(True)

    ref_loss, ref_acc = _reference_loss_and_acc(
        hidden_ref, weight_ref, labels, softcap=softcap, num_items_in_batch=num_items_in_batch
    )
    ref_loss.backward()

    fused_loss, fused_acc = coarse_chunk_fused_linear_cross_entropy(
        hidden_fused,
        weight_fused,
        labels=labels,
        softcap=softcap,
        num_items_in_batch=num_items_in_batch,
        chunk_rows=chunk_rows,
        return_token_accuracy=True,
    )
    fused_loss.backward()

    torch.testing.assert_close(fused_loss, ref_loss, rtol=1e-5, atol=1e-5)
    assert fused_acc is not None
    torch.testing.assert_close(fused_acc, ref_acc, rtol=0.0, atol=0.0)
    torch.testing.assert_close(hidden_fused.grad, hidden_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(weight_fused.grad, weight_ref.grad, rtol=1e-5, atol=1e-5)


def test_coarse_chunk_flce_handles_all_ignored_labels_and_frozen_weight():
    torch.manual_seed(1)
    hidden = torch.randn(2, 8, 12, requires_grad=True)
    weight = torch.randn(32, 12, requires_grad=False)
    labels = torch.full((2, 8), LABEL_IGNORE_INDEX, dtype=torch.long)

    loss, acc = coarse_chunk_fused_linear_cross_entropy(
        hidden, weight, labels=labels, softcap=30.0, chunk_rows=4, return_token_accuracy=True
    )
    loss.backward()

    assert loss.item() == 0.0
    assert acc is not None and acc.item() == 0.0
    assert hidden.grad is not None and torch.equal(hidden.grad, torch.zeros_like(hidden))
    assert weight.grad is None


def test_coarse_chunk_flce_backward_scales_by_upstream_grad():
    """Gradient accumulation passes a non-unit scalar ``grad_output`` into backward."""
    torch.manual_seed(2)
    hidden_ref = torch.randn(2, 9, 8, requires_grad=True)
    weight_ref = torch.randn(29, 8, requires_grad=True)
    labels = torch.randint(0, 29, (2, 9))
    hidden_fused = hidden_ref.detach().clone().requires_grad_(True)
    weight_fused = weight_ref.detach().clone().requires_grad_(True)

    ref_loss, _ = _reference_loss_and_acc(hidden_ref, weight_ref, labels, softcap=30.0)
    (ref_loss * 0.25).backward()

    fused_loss, _ = coarse_chunk_fused_linear_cross_entropy(
        hidden_fused, weight_fused, labels=labels, softcap=30.0, chunk_rows=3
    )
    (fused_loss * 0.25).backward()

    torch.testing.assert_close(hidden_fused.grad, hidden_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(weight_fused.grad, weight_ref.grad, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
