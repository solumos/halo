#!/usr/bin/env python
"""Gradient-checkpoint recompute replays EP's dispatch and combine through a live dispatcher. A second dispatch
reuses the buffer the backward node names and corrupts gradients silently. A looped layer (Inkling-2-Mini) calls its
block once per pass, each call its own frame, which the backward replays once."""

import re
import weakref
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin, _ZeroExpertOutput
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.gradient_checkpointing import (
    RecomputeScope,
    active_recompute_scope,
    enable_scoped_gradient_checkpointing,
)
from halo.models.introspection.loops import module_calls
from halo.models.moe.family_specs import find_moe_family_spec
from tests.common.ep_stubs import LoopbackBackend
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

BATCH, SEQ = 2, 8
CHECKPOINT_MODES = {"reentrant": True, "non_reentrant": False}
CHECKPOINTED_FAMILIES = tuple(
    name for name in TINY_MOE_FAMILIES if find_moe_family_spec(name).supports_gradient_checkpointing
)


@pytest.fixture(autouse=True)
def loopback_transport(monkeypatch):
    """DeepEP's index dtype without the native extension."""
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(ep_dispatcher, "_live_dispatchers", weakref.WeakValueDictionary())


def _live_model(name: str, log: list, *, use_reentrant: bool | None) -> torch.nn.Module:
    """``use_reentrant=None`` is unchecked."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[name]).train()
    apply_ep_layers(model, single_process_ep_config())
    layers = named_ep_layers(model)
    assert layers, f"{name}: the EP patch wrapped no MoE block"
    for _, layer in layers:
        layer.dispatcher._noop = False
        layer.dispatcher.backend = LoopbackBackend(layer.dispatcher, log)
    if use_reentrant is not None:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    return model


def _microbatch(model: torch.nn.Module, seed: int) -> torch.Tensor:
    vocab_size = model.get_input_embeddings().num_embeddings
    return torch.randint(0, vocab_size, (BATCH, SEQ), generator=torch.Generator().manual_seed(seed))


def _loss(model: torch.nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    return model(input_ids=input_ids).logits.float().square().mean()


def _ops_by_layer(model: torch.nn.Module, log: list) -> dict[str, list[tuple[str, str]]]:
    path_of = {layer.dispatcher: path for path, layer in named_ep_layers(model)}
    ops = {path: [] for path in path_of.values()}
    for op, dispatcher, handle in log:
        ops[path_of[dispatcher]].append((op, handle))
    return ops


def _record_passes(model: torch.nn.Module) -> dict[str, list]:
    """``(checkpoint scope, is recompute)`` of every forward pass."""
    passes = defaultdict(list)
    for path, layer in named_ep_layers(model):

        def record(_module, _args, path=path):
            scope = active_recompute_scope()
            passes[path].append((scope, scope is not None and scope.is_recompute))

        layer.register_forward_pre_hook(record)
    return passes


# Inkling 2's attention residuals sum each layer's gradient into every earlier block; a reentrant backward runs one
# nested backward per layer, which orders those sums differently, so its gradients agree to rounding, not bitwise.
_ROUNDING_UNDER_REENTRANT = {"inkling2_text", "inkling2_loop_text"}


def _calls(model: torch.nn.Module) -> dict[str, int]:
    """Each EP layer's block calls per forward: one, or a looped layer's passes."""
    calls = module_calls(model)
    return {path: calls.get(id(layer), 1) for path, layer in named_ep_layers(model)}


def _assert_replayed(ops: list, path: str, calls: int, microbatches: int = 1) -> list[str]:
    """Every call dispatches and combines in the forward, in order, each under its own handle; the backward runs each
    microbatch's calls whole, before the next's, each call's combine backward then its dispatch backward. Returns the
    forward handles."""
    total = calls * microbatches
    forward, backward = ops[: 2 * total], ops[2 * total :]
    handles = [handle for _, handle in forward[::2]]
    assert forward == [op for handle in handles for op in (("dispatch_forward", handle), ("combine_forward", handle))]
    assert len(set(handles)) == total, path
    backward_handles = [handle for _, handle in backward[::2]]
    assert backward == [
        op for handle in backward_handles for op in (("combine_backward", handle), ("dispatch_backward", handle))
    ], path
    for start in range(0, total, calls):
        assert sorted(backward_handles[start : start + calls]) == sorted(handles[start : start + calls]), path
    return handles


def _assert_same_gradients(model: torch.nn.Module, reference: torch.nn.Module, *, exact: bool = True) -> None:
    for (name, param), (_, expected) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        assert (param.grad is None) == (expected.grad is None), name
        if param.grad is None:
            continue
        if exact:
            assert torch.equal(param.grad, expected.grad), name
        else:
            torch.testing.assert_close(param.grad, expected.grad, rtol=0, atol=2e-6 * expected.grad.abs().max().item())
    for path, layer in named_ep_layers(model):
        ungraded = [name for name, param in layer.expert_named_params() if param.grad is None]
        assert not ungraded, f"{path}: no gradient reached the experts {ungraded}"


@pytest.mark.parametrize("mode", CHECKPOINT_MODES)
@pytest.mark.parametrize("name", CHECKPOINTED_FAMILIES)
def test_the_recompute_replays_the_forwards_dispatch_and_combine(name, mode):
    log = []
    model = _live_model(name, log, use_reentrant=CHECKPOINT_MODES[mode])
    reference = _live_model(name, [], use_reentrant=None)
    passes = _record_passes(model)
    input_ids = _microbatch(model, seed=1)
    _loss(model, input_ids).backward()
    _loss(reference, input_ids).backward()

    calls = _calls(model)
    for path, ops in _ops_by_layer(model, log).items():
        _assert_replayed(ops, path, calls[path])
        originals, replays = passes[path][: calls[path]], passes[path][calls[path] :]
        assert all(scope is not None and not recompute for scope, recompute in originals), path
        assert len(replays) == calls[path] and all(recompute for _, recompute in replays), path
        # Each call's recompute runs in that call's own scope.
        assert sorted(id(scope) for scope, _ in replays) == sorted(id(scope) for scope, _ in originals), path
        assert len({id(scope) for scope, _ in originals}) == calls[path], path
    _assert_same_gradients(model, reference, exact=not (name in _ROUNDING_UNDER_REENTRANT and mode == "reentrant"))


@pytest.mark.parametrize("mode", CHECKPOINT_MODES)
@pytest.mark.parametrize("name", CHECKPOINTED_FAMILIES)
def test_the_recompute_replays_the_forwards_receive_counts(name, mode, monkeypatch):
    """The grouped sort sizes its compaction off these host-side counts."""
    model = _live_model(name, [], use_reentrant=CHECKPOINT_MODES[mode])
    seen = defaultdict(list)
    compute = EPMoELayerBase._compute_experts

    def spy(self, tokens, experts, weights, output_dtype, *, recv_counts):
        seen[id(self)].append(recv_counts)
        return compute(self, tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    monkeypatch.setattr(EPMoELayerBase, "_compute_experts", spy)
    _loss(model, _microbatch(model, seed=1)).backward()

    calls = _calls(model)
    for path, layer in named_ep_layers(model):
        reported = layer.dispatcher.backend.counts
        assert len(reported) == calls[path] and all(sum(counts) > 0 for counts in reported), path
        forwards, recomputes = seen[id(layer)][: calls[path]], seen[id(layer)][calls[path] :]
        assert all(forward is counts for forward, counts in zip(forwards, reported, strict=True)), path
        assert sorted(map(id, recomputes)) == sorted(map(id, reported)), path


@pytest.mark.parametrize("mode", CHECKPOINT_MODES)
@pytest.mark.parametrize("name", CHECKPOINTED_FAMILIES)
def test_microbatches_in_flight_replay_their_own_frames(name, mode):
    log = []
    model = _live_model(name, log, use_reentrant=CHECKPOINT_MODES[mode])
    reference = _live_model(name, [], use_reentrant=None)
    microbatches = [_microbatch(model, seed) for seed in (1, 2)]
    losses = [_loss(model, input_ids) for input_ids in microbatches]
    for loss in losses:
        loss.backward()
    for input_ids in microbatches:
        _loss(reference, input_ids).backward()

    calls = _calls(model)
    for path, ops in _ops_by_layer(model, log).items():
        _assert_replayed(ops, path, calls[path], microbatches=2)
    _assert_same_gradients(model, reference, exact=not (name in _ROUNDING_UNDER_REENTRANT and mode == "reentrant"))


@pytest.mark.parametrize("mode", CHECKPOINT_MODES)
@pytest.mark.parametrize("name", CHECKPOINTED_FAMILIES)
def test_checkpointing_without_the_ep_scopes_raises_naming_the_family(name, mode):
    model = _live_model(name, [], use_reentrant=None)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": CHECKPOINT_MODES[mode]})
    (family_class,) = {type(layer).__name__ for _, layer in named_ep_layers(model)}
    with pytest.raises(RuntimeError, match=re.escape(f"{family_class}: training forward inside backward")):
        _loss(model, _microbatch(model, seed=1)).backward()


@pytest.mark.parametrize("mode", CHECKPOINT_MODES)
@pytest.mark.parametrize("name", CHECKPOINTED_FAMILIES)
def test_combine_replay_skip_matches_reference_on_allowlisted_families_only(name, mode, monkeypatch):
    """``HALO_EP_SKIP_COMBINE_REPLAY_CACHE=1`` drops the retained combine tensor only on reentrant GC for
    allowlisted pure-residual families and reproduces uncheckpointed gradients bit for bit."""
    monkeypatch.setenv("HALO_EP_SKIP_COMBINE_REPLAY_CACHE", "1")
    reentrant = CHECKPOINT_MODES[mode]
    model = _live_model(name, [], use_reentrant=reentrant)
    reference = _live_model(name, [], use_reentrant=None)

    seen_slots: list[tuple[bool, bool, bool]] = []
    orig_combine = ep_dispatcher.DeepEPDispatcher.combine

    def _spy_combine(self, x, topk_weights, handle, *, owner):
        out = orig_combine(self, x, topk_weights, handle, owner=owner)
        scope = active_recompute_scope()
        if scope is not None and not scope.is_recompute:
            slot = scope._slots[(id(owner), "combine")][-1]
            seen_slots.append((owner._SUPPORTS_COMBINE_REPLAY_SKIP, "combined" in slot, "combined_meta" in slot))
        return out

    monkeypatch.setattr(ep_dispatcher.DeepEPDispatcher, "combine", _spy_combine)
    input_ids = _microbatch(model, seed=3)
    _loss(model, input_ids).backward()
    _loss(reference, input_ids).backward()

    assert seen_slots, f"{name}: combine never ran inside a recompute scope"
    for supports_skip, has_tensor, has_meta in seen_slots:
        expect_skip = reentrant and supports_skip
        assert has_tensor is (not expect_skip), (name, mode, supports_skip, has_tensor, has_meta)
        assert has_meta is expect_skip, (name, mode, supports_skip, has_tensor, has_meta)
    _assert_same_gradients(model, reference, exact=not (name in _ROUNDING_UNDER_REENTRANT and mode == "reentrant"))


def test_s3_early_release_zero_slot_fast_path_and_recv_topk_idx_skip():
    """Exercise [S3.1] sorted_tokens weakref release before down_proj, [S3.2] sorted_expert_ids cache skip,
    [S3.4] NaN-safe ``_ZeroExpertOutput``, and [S5.3] grouped Pass-2 ``recv_topk_idx=None`` + fail-loud guards."""
    # [S3.4] _ZeroExpertOutput preserves autograd edges and emits exact zero grads even under NaN cotangent.
    tokens = torch.randn(4, 8, requires_grad=True)
    weights = torch.randn(4, 2, requires_grad=True)
    out = _ZeroExpertOutput.apply(tokens, weights, torch.bfloat16)
    assert out.shape == tokens.shape and out.dtype == torch.bfloat16
    assert torch.equal(out, torch.zeros_like(out))
    out.backward(torch.full_like(out, float("nan")))
    assert torch.equal(tokens.grad, torch.zeros_like(tokens))
    assert torch.equal(weights.grad, torch.zeros_like(weights))

    # [S3.2] _needs_sorted_expert_ids is False on base mixin without bias, True on GptOss or with down_bias.
    base_stub = EPExpertComputeMixin()
    assert not base_stub._needs_sorted_expert_ids(None)
    assert base_stub._needs_sorted_expert_ids(torch.zeros(2, 4))
    gptoss_stub = object.__new__(EPGptOssMoELayer)
    assert gptoss_stub._needs_sorted_expert_ids(None)

    # [S3.1] sorted_tokens weakref dies before down_proj runs under no_grad().
    alive_at_down: list[bool] = []
    ref_holder: list[weakref.ReferenceType] = []

    class _ReleaseProbe(EPExpertComputeMixin):
        _stores_fused_glu = True

        def _expert_proj(self, x, weight_attr, offs, out_dtype, *, recv_counts=None):
            if weight_attr == "down_proj":
                alive_at_down.append(ref_holder[0]() is not None)
                return x
            return torch.zeros((x.shape[0], 8))

        def _glu_combine_packed(self, gate_up):
            return gate_up[:, :4]

    probe = _ReleaseProbe()
    with torch.no_grad():
        st = torch.randn(3, 4)
        ref_holder.append(weakref.ref(st))
        box = [st]
        del st
        probe._grouped_expert_ffn(box.pop(), torch.tensor([3], dtype=torch.int32), None, torch.float32)
    assert alive_at_down == [False], "sorted_tokens must be freed before down_proj when not saved by autograd"

    # [S5.3] grouped Pass-1 omits recv_topk_idx from dispatch replay slot; non-replay/loop fail loud on None.
    scope = RecomputeScope(is_reentrant=True)
    scope.grad_enabled = True
    owner = SimpleNamespace(training=True, ep_size=2, _use_grouped_mm=True)
    disp = object.__new__(ep_dispatcher.DeepEPDispatcher)
    disp._noop = False
    disp._ensure_buffer = lambda *_a, **_kw: None
    disp.backend = SimpleNamespace(
        dispatch_forward=lambda x, idx, w: (x.clone(), idx.clone(), w.clone(), "h0", (2, 2))
    )
    with scope:
        disp.dispatch(torch.randn(4, 4), torch.zeros(4, 2, dtype=torch.int64), torch.ones(4, 2), owner=owner)
    assert scope._slots[(id(owner), "dispatch")][0]["recv_topk_idx"] is None

    loop_stub = EPExpertComputeMixin()
    loop_stub.ep_size = 2
    loop_stub.experts_per_rank = 2
    with pytest.raises(RuntimeError, match="recv_topk_idx=None"):
        loop_stub._compute_experts_loop(torch.randn(2, 4), None, torch.ones(2, 1), torch.float32, recv_counts=(1, 1))
    with pytest.raises(RuntimeError, match="recv_topk_idx=None"):
        loop_stub._sort_tokens_for_grouped_mm(
            torch.randn(2, 4), None, torch.ones(2, 1), recv_counts=(1, 1)
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
