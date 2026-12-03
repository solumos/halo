"""``liger_cross_entropy`` CPU fallback and sync-free CUDA dispatch guard (``halo/model_loading/liger/cross_entropy.py``)."""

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
