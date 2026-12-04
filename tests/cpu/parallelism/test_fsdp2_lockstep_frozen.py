#!/usr/bin/env python
"""Unit tests for lockstep frozen FSDP2 helpers, backward cleanup, and FLCE/VLM guards."""

import functools
import types

import pytest
import torch
import torch.nn as nn

from halo.distributed import fsdp
from halo.entrypoints import data_setup
from halo.env import uses_fsdp_shard_frozen
from halo.model_loading.liger import cross_entropy
from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func


class _FakeGroup:
    def __init__(self, *, unsharded: bool = True, post_forward_mesh_info=None, trainable: bool = False):
        self.is_unsharded = unsharded
        self.reshard_calls = 0
        self.unshard_calls = 0
        self.post_forward_mesh_info = post_forward_mesh_info
        param = nn.Parameter(torch.zeros(2), requires_grad=trainable)
        self.fsdp_params = [types.SimpleNamespace(sharded_param=param)]

    def unshard(self) -> None:
        self.unshard_calls += 1
        self.is_unsharded = True

    def wait_for_unshard(self) -> None:
        pass

    def reshard(self) -> None:
        self.reshard_calls += 1
        self.is_unsharded = False


class _FakeShardedHead(nn.Module):
    def __init__(self, *, weight_grad: bool = False, bias_grad: bool | None = None, initially_unsharded: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4, 4), requires_grad=weight_grad)
        if bias_grad is not None:
            self.bias = nn.Parameter(torch.zeros(4), requires_grad=bias_grad)
        else:
            self.bias = None
        self._group = _FakeGroup(unsharded=initially_unsharded, trainable=weight_grad)
        self.unshard_calls = 0
        self.reshard_calls = 0

    def _get_fsdp_state(self):
        return types.SimpleNamespace(_fsdp_param_group=self._group)

    def unshard(self) -> None:
        self.unshard_calls += 1
        self._group.is_unsharded = True

    def reshard(self) -> None:
        self.reshard_calls += 1
        self._group.is_unsharded = False


def test_lockstep_tracker_preserves_pinned_groups_across_recompute_reshards():
    tracker = fsdp._LockstepFrozenTracker()
    pinned = _FakeGroup(unsharded=True)
    other = _FakeGroup(unsharded=True)
    current = _FakeGroup(unsharded=True)

    tracker.track_backward(pinned)
    tracker.track_recompute(10, other)
    tracker.track_recompute(10, pinned)
    tracker.track_recompute(20, current)

    assert tracker.is_pinned_for_backward(pinned)
    assert not tracker.is_pinned_for_backward(other)

    tracker.reshard_other_scopes(20)
    assert other.reshard_calls == 1 and not other.is_unsharded
    assert pinned.reshard_calls == 0 and pinned.is_unsharded
    assert current.reshard_calls == 0 and current.is_unsharded

    tracker.reshard_all()
    assert pinned.reshard_calls == 1 and not pinned.is_unsharded
    assert current.reshard_calls == 1 and not current.is_unsharded
    assert not tracker.is_pinned_for_backward(pinned)


def test_attach_backward_cleanup_reshards_pinned_groups_without_reentrant_gc():
    tracker = fsdp._LockstepFrozenTracker()
    pinned = _FakeGroup(unsharded=True)
    tracker.track_backward(pinned)

    x = torch.randn(4, 4, requires_grad=True)
    w = nn.Parameter(torch.randn(4, 4))
    out = {"hidden": (None, x @ w)}
    fsdp._attach_backward_cleanup(out, tracker)

    assert pinned.is_unsharded and pinned.reshard_calls == 0
    out["hidden"][1].sum().backward()
    assert not pinned.is_unsharded and pinned.reshard_calls == 1
    assert not tracker.is_pinned_for_backward(pinned)


def test_scoped_checkpoint_func_records_is_reentrant_flag():
    def fake_ckpt(fn, *args, use_reentrant: bool = True, **kwargs):
        return fn(*args)

    seen: list[bool] = []

    def body(x):
        scope = active_recompute_scope()
        assert scope is not None
        seen.append(scope.is_reentrant)
        return x

    reentrant = scoped_checkpoint_func(functools.partial(fake_ckpt, use_reentrant=True))
    non_reentrant = scoped_checkpoint_func(functools.partial(fake_ckpt, use_reentrant=False))
    reentrant(body, torch.zeros(1))
    non_reentrant(body, torch.zeros(1))
    assert seen == [True, False]


def test_unsharded_frozen_head_reentrant_and_trainable_guards():
    head = _FakeShardedHead(weight_grad=False)
    with cross_entropy._unsharded_frozen_head(head, reshard_on_exit=True):
        assert head._group.is_unsharded and head.unshard_calls == 1
        # Nested call sees already_unsharded=True and must not double-unshard or prematurely reshard.
        with cross_entropy._unsharded_frozen_head(head, reshard_on_exit=True):
            assert head._group.is_unsharded and head.unshard_calls == 1
        assert head._group.is_unsharded and head.reshard_calls == 0
    assert not head._group.is_unsharded and head.reshard_calls == 1

    # reshard_on_exit=False keeps head unsharded for deferred autograd use.
    head_keep = _FakeShardedHead(weight_grad=False)
    with cross_entropy._unsharded_frozen_head(head_keep, reshard_on_exit=False):
        assert head_keep._group.is_unsharded
    assert head_keep._group.is_unsharded and head_keep.reshard_calls == 0

    # Trainable weight or trainable bias is left untouched.
    trainable_w = _FakeShardedHead(weight_grad=True)
    trainable_b = _FakeShardedHead(weight_grad=False, bias_grad=True)
    with cross_entropy._unsharded_frozen_head(trainable_w, reshard_on_exit=True):
        pass
    with cross_entropy._unsharded_frozen_head(trainable_b, reshard_on_exit=True):
        pass
    assert trainable_w.unshard_calls == 0 and trainable_b.unshard_calls == 0


def test_identity_param_set_union_does_not_mutate_operands():
    p1 = nn.Parameter(torch.zeros(2))
    p2 = nn.Parameter(torch.zeros(2))
    p3 = nn.Parameter(torch.zeros(2))
    a = fsdp.IdentityParamSet([p1, p2])
    b = fsdp.IdentityParamSet([p2, p3])
    merged = a | b
    assert p1 in merged and p2 in merged and p3 in merged
    assert p3 not in a and p1 not in b


def test_vlm_no_image_pairing_ignores_frozen_zero3_groups(monkeypatch):
    embed = nn.Embedding(8, 4)
    embed.weight.requires_grad_(False)
    layer = nn.Linear(4, 4)
    for param in layer.parameters():
        param.requires_grad_(False)
    dummy_model = types.SimpleNamespace(
        is_gradient_checkpointing=False,
        layers=nn.ModuleList([layer]),
    )
    monkeypatch.setattr(data_setup, "is_accelerate_fsdp_launch", lambda: False)
    monkeypatch.setattr(data_setup, "embedding_module", lambda _m, _k: embed)
    monkeypatch.setattr(data_setup, "backbone_with_layers", lambda m: m)
    monkeypatch.setattr(data_setup, "decoder_layers", lambda m: m.layers)

    frozen_zero3 = _FakeGroup(post_forward_mesh_info="sharded", trainable=False)
    monkeypatch.setattr(data_setup, "fsdp2_param_groups", lambda _m: [frozen_zero3])
    assert data_setup._why_a_batch_holding_no_image_cannot_pair(dummy_model) is None

    # Negative control: a trainable ZeRO-3 group must still trigger the refusal.
    trainable_zero3 = _FakeGroup(post_forward_mesh_info="sharded", trainable=True)
    monkeypatch.setattr(data_setup, "fsdp2_param_groups", lambda _m: [frozen_zero3, trainable_zero3])
    assert data_setup._why_a_batch_holding_no_image_cannot_pair(dummy_model) is not None


def test_uses_fsdp_shard_frozen_env_flag(monkeypatch):
    monkeypatch.delenv("HALO_FSDP_SHARD_FROZEN", raising=False)
    assert uses_fsdp_shard_frozen() is True
    monkeypatch.setenv("HALO_FSDP_SHARD_FROZEN", "0")
    assert uses_fsdp_shard_frozen() is False
    monkeypatch.setenv("HALO_FSDP_SHARD_FROZEN", "1")
    assert uses_fsdp_shard_frozen() is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
