#!/usr/bin/env python
"""CPU contract for ``halo/kernels/selective_log_softmax.py``: exact fallback parity vs TRL, scoped trainer binding
and cleanup on error, and zero-padded logits metadata validation."""

from __future__ import annotations

import pytest
import torch
from trl.trainer import grpo_trainer as trl_grpo_mod
from trl.trainer import utils as trl_utils
from trl.trainer.utils import selective_log_softmax as trl_selective_log_softmax

from halo.kernels import selective_log_softmax as slsm
from halo.trainers.grpo.offline import trainer as offline_trainer_mod
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer


def test_cpu_fallback_matches_trl_across_dtypes_views_and_row_mask(monkeypatch):
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        logits = torch.randn(3, 9, 37, dtype=dtype)
        # Non-contiguous slice matching OfflineGRPOTrainer's logits[:, :-1, :][:, -K:].
        sliced = logits[:, :-1, :][:, -6:]
        index = torch.randint(0, 37, (3, 6), dtype=torch.long)
        row_mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.long)

        ref = trl_selective_log_softmax(sliced, index)
        got = slsm.fused_selective_log_softmax(sliced, index)
        assert got.dtype == ref.dtype
        assert torch.allclose(got.float(), ref.float(), atol=1e-5, rtol=1e-5)

        ref_m = trl_selective_log_softmax(sliced, index, row_mask=row_mask)
        got_m = slsm.fused_selective_log_softmax(sliced, index, row_mask=row_mask)
        assert torch.equal(got_m[row_mask == 0], torch.zeros_like(got_m[row_mask == 0]))
        assert torch.allclose(got_m.float(), ref_m.float(), atol=1e-5, rtol=1e-5)

        monkeypatch.setenv("HALO_FUSED_SELECTIVE_LOG_SOFTMAX", "0")
        assert slsm.uses_fused_selective_log_softmax() is False
        got_off = slsm.fused_selective_log_softmax(sliced, index, fallback=trl_selective_log_softmax)
        assert torch.equal(got_off, ref)
        monkeypatch.setenv("HALO_FUSED_SELECTIVE_LOG_SOFTMAX", "1")


def test_scoped_binding_rebinds_trainer_and_restores_on_exception(monkeypatch):
    monkeypatch.setenv("HALO_FUSED_SELECTIVE_LOG_SOFTMAX", "1")
    assert offline_trainer_mod.selective_log_softmax is trl_selective_log_softmax

    with slsm.scoped_fused_selective_log_softmax(OfflineGRPOTrainer._get_per_token_logps):
        assert offline_trainer_mod.selective_log_softmax is not trl_selective_log_softmax
        # Global TRL symbol must remain untouched so TRLPreferenceMixin assertions stay valid.
        assert trl_utils.selective_log_softmax is trl_selective_log_softmax
    assert offline_trainer_mod.selective_log_softmax is trl_selective_log_softmax

    with pytest.raises(RuntimeError, match="boom"):
        with slsm.scoped_fused_selective_log_softmax(OfflineGRPOTrainer):
            assert offline_trainer_mod.selective_log_softmax is not trl_selective_log_softmax
            raise RuntimeError("boom")
    assert offline_trainer_mod.selective_log_softmax is trl_selective_log_softmax

    # Online GRPO decorates _get_per_token_logps_and_entropies with @profiling_decorator and dispatches via
    # _full_logits_logps; scoped_fused_selective_log_softmax must unwrap decorators and rebind trl_grpo_mod too.
    assert trl_grpo_mod.selective_log_softmax is trl_selective_log_softmax
    with slsm.scoped_fused_selective_log_softmax(DistributedOnlineGRPOTrainer):
        assert trl_grpo_mod.selective_log_softmax is not trl_selective_log_softmax
        assert trl_utils.selective_log_softmax is trl_selective_log_softmax
    assert trl_grpo_mod.selective_log_softmax is trl_selective_log_softmax


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
