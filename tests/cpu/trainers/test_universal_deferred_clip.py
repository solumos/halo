"""Universal ``defer_to_optimizer`` gradient clipping across TP, DP/single-GPU, QLoRA, and PP."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import (
    GradientClippingMixin,
    clip_coefficient,
    pp_clip_grad_norm,
)

MAX_NORM = 0.5


def _params(dtype: torch.dtype = torch.float32, seed: int = 0) -> list[nn.Parameter]:
    gen = torch.Generator().manual_seed(seed)
    params = [nn.Parameter(torch.randn(8, 4, generator=gen).to(dtype)) for _ in range(3)]
    for p in params:
        p.grad = (torch.randn(p.shape, generator=gen) * 3.0).to(dtype)
    return params


def _clip_then_step_ref(optimizer_cls, dtype: torch.dtype) -> torch.optim.Optimizer:
    params = _params(dtype)
    norm = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(p.grad, dtype=torch.float32) for p in params])
    )
    for p in params:
        p.grad.mul_(clip_coefficient(MAX_NORM, norm))
    opt = optimizer_cls([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2)
    opt.step()
    return opt


class _ClipHost(GradientClippingMixin):
    def __init__(self, optimizer, mode: str, *, fp16: bool = False):
        self.optimizer = optimizer
        self.args = SimpleNamespace(fp16=fp16, use_cpu=True)
        self.accelerator = SimpleNamespace(clip_grad_norm_=lambda *_a, **_kw: torch.tensor(0.0), scaler=None)
        self.parallelism_config = SimpleNamespace(is_tp_mode=(mode == "tp"), pp_size=1)
        self._ep_config = None
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._pp_chain_group = None
        self._custom_clip_installed = False
        self.sync_calls = 0
        if mode == "dp":
            self._install_dp_clip()
        elif mode == "tp":
            self._install_tp_clip()
        elif mode == "qlora":
            self._install_qlora_clip()
        elif mode == "pp":
            self._install_pp_clip()

    def _get_sharded_expert_param_ids(self) -> frozenset[int]:
        return frozenset()

    def _tp_sharded_plain_param_ids(self) -> frozenset[int]:
        return frozenset()

    def _sync_tp_replicated_grads(self, _params) -> None:
        self.sync_calls += 1

    def _sync_qlora_grads(self) -> None:
        self.sync_calls += 1


@pytest.mark.parametrize("mode", ("dp", "tp", "qlora", "pp"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16), ids=("fp32", "bf16"))
def test_universal_clip_defers_to_adamw_bf16_bit_exact(mode, dtype):
    """DP/single-GPU, TP, QLoRA, and PP clips hand off ``clip_coefficient`` to AdamWBF16 without mutating grads."""
    params = _params(dtype)
    grads_before = [p.grad.clone() for p in params]
    opt = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2)
    host = _ClipHost(opt, mode)
    assert host._custom_clip_installed
    if mode == "pp":
        assert getattr(host.accelerator.clip_grad_norm_, "__wrapped__", None) is pp_clip_grad_norm

    with patch("torch.distributed.all_reduce"):
        host.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert opt._grad_scale is not None
    for p, before in zip(params, grads_before, strict=True):
        assert torch.equal(p.grad, before), f"{mode} clip mutated p.grad instead of deferring to AdamWBF16"
    if mode in ("tp", "qlora"):
        assert host.sync_calls == 1

    opt.step()
    assert opt._grad_scale is None

    ref = _clip_then_step_ref(AdamWBF16, dtype)
    for p, r in zip(opt.param_groups[0]["params"], ref.param_groups[0]["params"], strict=True):
        assert torch.equal(p.detach(), r.detach())
        assert torch.equal(opt.state[p]["exp_avg"], ref.state[r]["exp_avg"])


@pytest.mark.parametrize("mode", ("dp", "tp", "qlora", "pp"))
def test_universal_clip_falls_back_in_place_for_stock_optimizer(mode):
    """Optimizers without ``defer_grad_scale`` still receive exact in-place gradient clipping."""
    params = _params(torch.float32)
    opt = torch.optim.SGD(params, lr=1e-2)
    host = _ClipHost(opt, mode)

    with patch("torch.distributed.all_reduce"):
        host.accelerator.clip_grad_norm_(params, MAX_NORM)

    norm_after = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(p.grad, dtype=torch.float32) for p in params])
    )
    assert norm_after.item() <= MAX_NORM + 1e-4


def test_clip_keeps_cpu_device_even_if_current_device_is_cuda():
    """CPU params do not crash when ``current_device()`` reports CUDA (e.g. ``use_cpu=True`` on a GPU host)."""
    params = _params(torch.float32)
    opt = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2)
    host = _ClipHost(opt, "dp")

    with patch("halo.trainers.parallelism.grad_clipping.current_device", return_value=torch.device("cuda:0")):
        norm = host.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert norm.device.type == "cpu"
    assert opt._grad_scale is not None and opt._grad_scale.device.type == "cpu"
    opt.step()


def test_clip_disabled_max_norm_does_not_defer_scale():
    """``max_grad_norm <= 0`` or ``inf`` returns the norm without deferring any scale."""
    params = _params(torch.float32)
    opt = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2)
    host = _ClipHost(opt, "dp")

    for disabled in (0.0, -1.0, float("inf")):
        host.accelerator.clip_grad_norm_(params, disabled)
        assert opt._grad_scale is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
