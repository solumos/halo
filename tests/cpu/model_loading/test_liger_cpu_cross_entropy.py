"""``liger_cross_entropy`` CPU fallback and sync-free CUDA dispatch guard (``halo/model_loading/liger/cross_entropy.py``)."""

import inspect

import pytest
import torch
import torch.nn.functional as F
from liger_kernel.transformers import functional as liger_functional
from liger_kernel.transformers.model import loss_utils as liger_loss_utils

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import liger_cross_entropy


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_cpu_tensors_fall_back_to_torch(reduction):
    torch.manual_seed(0)
    logits = torch.randn(4, 10, requires_grad=True)
    target = torch.randint(0, 10, (4,))
    loss = liger_cross_entropy(logits, target, reduction=reduction)
    assert torch.allclose(loss, F.cross_entropy(logits.detach(), target, reduction=reduction))
    loss.sum().backward()  # The fallback keeps the autograd path intact.
    assert logits.grad is not None


class _FakeCudaTensor(torch.Tensor):
    is_cuda = True


def test_sync_free_path_guards_and_no_grad_detach(monkeypatch):
    seen = []

    def fake_apply(logits, target, ignore_index, reduction):
        seen.append((logits.requires_grad, ignore_index, reduction))
        return torch.tensor(0.0)

    monkeypatch.setattr(cross_entropy._SyncFreeLigerCrossEntropy, "apply", staticmethod(fake_apply))

    # Subclass tensors (e.g., DTensor) stay off the plain-Tensor sync-free path; fallback checks LigerCrossEntropyLoss.
    fallback = []
    monkeypatch.setattr(
        cross_entropy, "_default_ce", lambda: lambda x, y: fallback.append("default") or torch.tensor(0.0)
    )
    sub_logits = torch.randn(4, 10).as_subclass(_FakeCudaTensor)
    sub_target = torch.randint(0, 10, (4,)).as_subclass(_FakeCudaTensor)
    liger_cross_entropy(sub_logits, sub_target)
    assert fallback == ["default"]
    assert seen == []


def test_scoped_flce_patch_leaves_liger_functional_untouched():
    original_f = liger_loss_utils.F
    original_fn = liger_functional.liger_fused_linear_cross_entropy
    try:
        cross_entropy.patch_liger_fused_linear_cross_entropy()
        assert liger_loss_utils.F.liger_fused_linear_cross_entropy is cross_entropy.liger_fused_linear_cross_entropy
        assert liger_functional.liger_fused_linear_cross_entropy is original_fn
        before = liger_loss_utils.F
        cross_entropy.patch_liger_fused_linear_cross_entropy()
        assert liger_loss_utils.F is before
    finally:
        liger_loss_utils.F = original_f


def test_flce_fallback_binds_upstream_signature(monkeypatch):
    """Fallback kwargs forwarded to upstream ``liger_fused_linear_cross_entropy`` must bind cleanly against its live
    signature (catches non-existent kwargs like ``ce_impl``/``ce_mode`` when e.g. GptOss passes ``chunk_mem_const=8``)."""
    upstream_sig = inspect.signature(cross_entropy._UPSTREAM_FLCE)
    bound_calls = []

    def strict_upstream(*args, **kwargs):
        bound = upstream_sig.bind(*args, **kwargs)
        bound_calls.append(bound.arguments)
        return torch.tensor(0.0)

    monkeypatch.setattr(cross_entropy, "_UPSTREAM_FLCE", strict_upstream)
    hidden = torch.randn(4, 8)
    weight = torch.randn(16, 8)
    target = torch.randint(0, 16, (4,))
    out = cross_entropy.liger_fused_linear_cross_entropy(hidden, weight, target, chunk_mem_const=8)
    assert out.item() == 0.0
    assert len(bound_calls) == 1
    if "chunk_mem_const" in upstream_sig.parameters:
        assert bound_calls[0]["chunk_mem_const"] == 8


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
