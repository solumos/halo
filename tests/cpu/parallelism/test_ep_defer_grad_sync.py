#!/usr/bin/env python
"""EPConfig deferred-grad-sync and DP-scope-group contracts. PP forces ``gradient_accumulation_steps`` to 1, so
post-accumulate hooks would fire per microbatch and re-scale synced gradients."""

from __future__ import annotations

from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.moe_layer.grad_sync import build_dp_average_grad_hook
from halo.distributed.parallelism_config import ParallelismConfig
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism.grad_clipping import _same_process_group_ranks, local_grad_norm_sq
from tests.common.parallelism import built_ep_config, make_parallelism_config, stubbed_process_groups

_GS_MOD = "halo.distributed.expert_parallel.moe_layer.grad_sync"
# The sweep's globals, which the deferred-sync tests patch.
_MIXIN_MOD = "halo.trainers.parallelism.grad_sync"


def _make_ep(rank: int, *, world_size: int, stage_world_size: int, fsdp_shard_ep1_experts: bool = True, **kwargs):
    """Returns ``(config, calls)`` where ``calls`` is the ordered ``new_group`` rank-list sequence."""
    calls: list = []
    stage_base_rank = (rank // stage_world_size) * stage_world_size
    managed = fsdp_shard_ep1_experts and kwargs["ep_size"] * kwargs.get("expert_tp_size", 1) == 1
    with stubbed_process_groups(world_size, rank, calls):
        config = EPConfig(
            stage_world_size=stage_world_size, stage_base_rank=stage_base_rank, experts_fsdp_managed=managed, **kwargs
        )
        return config, calls


def test_defer_false_without_pp_single_node():
    """Router hooks stay, the expert divide defers."""
    cfg, _ = _make_ep(0, world_size=8, stage_world_size=8, ep_size=8, nvlink_domain_size=8, node_local=True)
    assert cfg.num_rank_blocks == 1
    assert not cfg.is_deferred_dp
    assert not cfg.sweep_reduces_across_replicas
    assert cfg.uses_backward_grad_hooks
    assert cfg.runs_post_backward_sweep
    assert cfg.dp_scope_group is None


def test_defer_true_for_multinode_deferred_dp_without_pp():
    cfg, _ = _make_ep(0, world_size=16, stage_world_size=16, ep_size=8, nvlink_domain_size=8, node_local=True)
    assert cfg.num_rank_blocks == 1
    assert cfg.is_deferred_dp
    assert cfg.sweep_reduces_across_replicas
    assert cfg.dp_scope_group is None  # Single rank block → default (world) group.


def test_defer_true_under_pp_even_without_deferred_dp():
    """The per-microbatch hook firing forces the deferral."""
    cfg, _ = _make_ep(0, world_size=16, stage_world_size=8, ep_size=8, nvlink_domain_size=8, node_local=True)
    assert cfg.num_rank_blocks == 2
    assert not cfg.is_deferred_dp
    assert cfg.sweep_reduces_across_replicas


def test_defer_false_under_pp_for_fsdp_sharded_ep1_experts():
    """FSDP reduce-scatter is the sole, accumulation-safe sync, so deferring would double-sync."""
    cfg, _ = _make_ep(
        0,
        world_size=16,
        stage_world_size=8,
        ep_size=1,
        nvlink_domain_size=8,
        node_local=True,
        fsdp_shard_ep1_experts=True,
    )
    assert cfg.num_rank_blocks == 2
    assert cfg.ep_group_size == 1
    assert not cfg.sweep_reduces_across_replicas


def test_defer_true_under_pp_for_unsharded_ep1_experts():
    """The EP hooks are the only sync, so they must defer."""
    cfg, _ = _make_ep(
        0,
        world_size=16,
        stage_world_size=8,
        ep_size=1,
        nvlink_domain_size=8,
        node_local=True,
        fsdp_shard_ep1_experts=False,
    )
    assert cfg.sweep_reduces_across_replicas


def test_defer_true_under_pp_for_pure_etp():
    """ep_group_size is 2, so the ep1-FSDP exception does not apply despite ep_size == 1."""
    cfg, _ = _make_ep(
        0,
        world_size=16,
        stage_world_size=8,
        ep_size=1,
        expert_tp_size=2,
        nvlink_domain_size=8,
        node_local=True,
        fsdp_shard_ep1_experts=True,
    )
    assert cfg.ep_group_size == 2
    assert cfg.sweep_reduces_across_replicas


def _parallelism_config(world, stage, ep_size, etp, ep_scope, fsdp_shard_ep1_experts) -> ParallelismConfig:
    return make_parallelism_config(
        world_size=world,
        pp_size=world // stage,
        ep_size=ep_size,
        expert_tp_size=etp,
        ep_scope=ep_scope,
        fsdp_shard_ep1_experts=fsdp_shard_ep1_experts,
    )


def _admitted(*topology) -> bool:
    try:
        _parallelism_config(*topology)
    except ValueError:
        return False
    return True


_TOPOLOGIES = [
    # (world, stage, ep_size, expert_tp_size, ep_scope, fsdp_shard_ep1_experts) of every shape the config admits.
    (world, stage, ep, etp, ep_scope, managed)
    for world, stage in ((8, 8), (16, 16), (16, 8), (32, 16))
    for ep, etp in ((1, 1), (1, 2), (2, 1), (4, 2), (8, 1))
    for ep_scope in ("node", "global")
    for managed in (True, False)
    if _admitted(world, stage, ep, etp, ep_scope, managed)
]


def test_every_topology_with_expert_replicas_defers_their_sync(subtests):
    """The global norm sums expert shards within the dispatch group, right only if the sweep already made replicas
    identical."""
    assert _TOPOLOGIES, "the sweep found no admitted topology"
    for world, stage, ep_size, etp, ep_scope, managed in _TOPOLOGIES:
        with subtests.test(f"{world}-{stage}-{ep_size}-{etp}-{ep_scope}-{managed}"):
            cfg = built_ep_config(_parallelism_config(world, stage, ep_size, etp, ep_scope, managed))
            if cfg.num_ep_groups > 1:
                assert cfg.sweep_reduces_across_replicas or cfg.experts_fsdp_managed, (
                    world,
                    stage,
                    ep_size,
                    etp,
                    ep_scope,
                    managed,
                )
            if cfg.experts_fsdp_managed:
                assert cfg.ep_group_size == 1
            # A reentrant recompute would repeat the divide on a hook.
            assert cfg.runs_post_backward_sweep == (not cfg.experts_fsdp_managed), (
                world,
                stage,
                ep_size,
                etp,
                ep_scope,
            )


@pytest.mark.parametrize("managed", [True, False])
def test_single_process_mode_defaults(managed):
    """The sweep's collectives have no group to run on."""
    cfg = EPConfig(ep_size=1, stage_world_size=1, nvlink_domain_size=1, experts_fsdp_managed=managed)
    assert cfg.num_rank_blocks == 1
    assert not cfg.sweep_reduces_across_replicas
    assert not cfg.runs_post_backward_sweep
    assert cfg.dp_scope_group is None


def test_dp_scope_groups_block_confined_and_identical_order():
    """Every rank creates both blocks' groups in one order and keeps its own."""
    built = {
        rank: _make_ep(rank, world_size=16, stage_world_size=8, ep_size=8, nvlink_domain_size=8, node_local=True)
        for rank in range(16)
    }
    for rank, (cfg, calls) in built.items():
        assert cfg.dp_scope_group == tuple(range((rank // 8) * 8, (rank // 8) * 8 + 8)), (rank, cfg.dp_scope_group)
        # The last two new_group calls, block-major, on every rank.
        assert calls[-2:] == [tuple(range(8)), tuple(range(8, 16))], (rank, calls[-2:])
    reference = built[0][1]
    for rank, (_, calls) in built.items():
        assert calls == reference, (rank, calls, reference)


def test_pp1_new_group_sequence_bit_identical_to_pre_pp():
    cfg, calls = _make_ep(3, world_size=8, stage_world_size=8, ep_size=2, nvlink_domain_size=8, node_local=True)
    assert cfg.dp_scope_group is None
    assert calls == [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2, 4, 6), (1, 3, 5, 7)], calls


def _router_hook_from(**ep_attrs):
    # Every attribute a real EPConfig sets: a getattr default would mask a typo into no expert grad sync.
    defaults = {
        "stage_world_size": 8,
        "expert_tp_size": 1,
        "needs_expert_grad_sync": False,
        "fp32_grad_reduce": False,
        "dp_scope_group": None,
    }
    return build_dp_average_grad_hook(SimpleNamespace(**{**defaults, **ep_attrs}))


def test_router_hook_reduces_over_dp_scope_group():
    """A world-group all-reduce under PP would blend gradients of different layers across stages."""
    for scope_group in (None, object()):
        hook = _router_hook_from(dp_scope_group=scope_group)
        recorded: dict = {}

        def _fake_reduce_grad(grad, *, op, divisor, group, fp32, _rec=recorded):
            _rec.update(op=op, divisor=divisor, group=group, fp32=fp32)

        param = nn.Parameter(torch.randn(2, 2))
        param.grad = torch.randn(2, 2)
        with (
            patch(f"{_GS_MOD}.reduce_grad", _fake_reduce_grad),
            patch(f"{_GS_MOD}.should_sync_gradients", return_value=True),
        ):
            hook(param)
        assert recorded["group"] is scope_group, recorded
        assert recorded["divisor"] == 8, recorded  # Block width, not global world.


class _FakeDTensor:
    """Only the isinstance test and the mesh matter."""

    def __init__(self, ndim: int, size: int):
        self.device_mesh = SimpleNamespace(ndim=ndim, size=lambda: size)


class _FakeParam:
    def __init__(self, data):
        self.requires_grad = True
        self.data = data
        self.grad = SimpleNamespace(_local_tensor=torch.zeros(2))


def _deferred_sweep_host(**ep_attrs):
    ep = SimpleNamespace(
        **{
            "sweep_reduces_across_replicas": True,
            "runs_post_backward_sweep": True,
            "expert_replica_group": None,
            "is_deferred_dp": True,
            "ep_group_size": 4,
            "stage_world_size": 8,
            "expert_tp_size": 1,
            "fp32_grad_reduce": False,
            "dp_scope_group": None,
            **ep_attrs,
        }
    )
    host = SimpleNamespace(
        _ep_config=ep,
        state=SimpleNamespace(global_step=1),
        _deferred_sweep_last_step=None,
        _get_sharded_expert_param_ids=lambda: set(),
        _get_ep_param_ids=lambda: set(),
        _top_level_model=lambda: SimpleNamespace(
            named_parameters=lambda: [("layers.0.mlp.gate.weight", _FakeParam(_FakeDTensor(1, 4)))]
        ),
    )
    host._classify_deferred_params = MethodType(DistributedTrainerMixin._classify_deferred_params, host)
    return host


def test_deferred_replica_average_refuses_the_world_group_fallback():
    """Under PP the world group spans stages holding different layers, so the reduce averages unrelated parameters
    or hangs."""
    host = _deferred_sweep_host()
    with (
        patch(f"{_MIXIN_MOD}.DTensor", _FakeDTensor),
        pytest.raises(RuntimeError, match="no expert replica group"),
    ):
        DistributedTrainerMixin._run_deferred_grad_sweep(host)


def test_the_sweep_refuses_a_missing_ep_config():
    """Returning would skip the cross-replica average and let expert replicas drift."""
    host = _deferred_sweep_host()
    host._ep_config = None
    with pytest.raises(RuntimeError, match="no EPConfig was captured"):
        DistributedTrainerMixin._run_deferred_grad_sweep(host)


def test_the_etp_generation_broadcast_refuses_a_missing_ep_config():
    """``None`` would skip the broadcast and let expert-TP partners generate different batches."""
    host = SimpleNamespace(
        parallelism_config=SimpleNamespace(is_tp_mode=False, is_expert_tp_mode=True), _ep_config=None
    )
    with pytest.raises(RuntimeError, match="no EPConfig was captured"):
        DistributedTrainerMixin._get_tp_or_etp_process_group(host)


def test_deferred_replica_average_uses_the_replica_group_when_there_is_one():
    replica_group = object()
    host = _deferred_sweep_host(expert_replica_group=replica_group)
    reduced: list = []
    with (
        patch(f"{_MIXIN_MOD}.DTensor", _FakeDTensor),
        # The membership mask's MAX over a group this stub cannot reduce.
        patch(f"{_MIXIN_MOD}.dist.all_reduce"),
        patch(
            f"{_MIXIN_MOD}.reduce_grads_bucketed",
            lambda grads, **kwargs: reduced.append((len(grads), kwargs.get("group"))),
        ),
    ):
        DistributedTrainerMixin._run_deferred_grad_sweep(host)
    assert (1, replica_group) in reduced, f"the sharded non-expert grad must average over the replicas: {reduced}"


def test_the_fsdp_norm_reduce_falls_back_to_the_stage_not_the_world():
    """The world group would count other stages' norms a second time in the chain reduction."""
    stage_group = object()
    model = nn.Linear(2, 2)
    host = SimpleNamespace(
        _pp_stage_group=stage_group,
        _pp_chain_group=None,
        _device_mesh=None,
        _fsdp_wrapped=True,
        _ep_config=None,
        _top_level_model=lambda: model,
        _get_sharded_expert_param_ids=lambda: set(),
        _tp_sharded_plain_param_ids=lambda: set(),
        _fsdp_shard_group=lambda mesh: pytest.fail("no DTensor param exists to derive a group from"),
    )
    host._bucket_grad_shards = MethodType(DistributedTrainerMixin._bucket_grad_shards, host)
    groups: list = []
    with patch(
        "halo.trainers.parallelism.grad_clipping.dist.all_reduce", lambda t, op=None, group=None: groups.append(group)
    ):
        DistributedTrainerMixin._compute_global_grad_norm(host, list(model.parameters()))
    assert groups == [stage_group]


def test_each_run_sweeps_its_own_first_step():
    """``global_step`` restarts at 0 with every ``train()``; an earlier sweep must not stop step 0, while a second
    sweep within one step still raises."""
    expert = nn.Parameter(torch.zeros(2))
    model = nn.Module()
    model.expert = expert
    host = SimpleNamespace(
        _ep_config=SimpleNamespace(
            sweep_reduces_across_replicas=False,
            runs_post_backward_sweep=True,
            expert_replica_group=None,
            stage_world_size=4,
            expert_tp_size=1,
            fp32_grad_reduce=False,
        ),
        state=SimpleNamespace(global_step=0),
        _get_sharded_expert_param_ids=lambda: {id(expert)},
        _get_ep_param_ids=lambda: {id(expert)},
        _top_level_model=lambda: model,
    )
    host._classify_deferred_params = MethodType(DistributedTrainerMixin._classify_deferred_params, host)
    expert.grad = torch.full((2,), 8.0)
    DistributedTrainerMixin._run_deferred_grad_sweep(host)
    with pytest.raises(RuntimeError, match="ran twice"):
        DistributedTrainerMixin._run_deferred_grad_sweep(host)
    host.state = SimpleNamespace(global_step=0)
    expert.grad = torch.full((2,), 8.0)
    DistributedTrainerMixin._run_deferred_grad_sweep(host)
    assert torch.equal(expert.grad, torch.full((2,), 2.0))


def test_restore_time_zero_lr_step_does_not_run_the_sweep():
    """``_init_optim_state``'s zero-LR step fires the pre-step hook at the restored ``global_step``, which would
    trip the sweep's non-idempotency guard."""
    calls: list[int] = []
    param = nn.Parameter(torch.zeros(2))
    fake = SimpleNamespace(
        optimizer=torch.optim.SGD([param], lr=0.0),
        _ep_config=SimpleNamespace(sweep_reduces_across_replicas=True, runs_post_backward_sweep=True),
        state=SimpleNamespace(global_step=4),
        _deferred_sweep_last_step=None,
        _run_deferred_grad_sweep=lambda: calls.append(1),
        parallelism_config=SimpleNamespace(is_tp_mode=False),
        _sync_qlora_grads=lambda: None,
    )
    DistributedTrainerMixin._register_grad_sync_step_hooks(fake)
    assert fake._deferred_ep_grad_sync_hook_registered

    fake._materializing_optimizer_state = True
    fake.optimizer.step()  # The restore-time _init_optim_state step.
    assert calls == [], "the sweep must not run during optimizer-state restore"

    fake._materializing_optimizer_state = False
    fake.optimizer.step()  # The first real step (clip disabled -> backstop path).
    assert calls == [1], "the first real step's sweep must still run exactly once"


def test_single_group_bucketed_router_sync_matches_router_hook_and_skips_non_ep_plain():
    """Bucketed single-group router sync must reduce only EP router/replicated params with ``SUM / stage_world_size``,
    match ``build_dp_average_grad_hook`` bit for bit, and leave non-EP plain params (e.g. TP-sliced sinks) untouched."""
    expert = nn.Parameter(torch.zeros(2, 2))
    router = nn.Parameter(torch.zeros(4, 3, dtype=torch.float32))
    latent = nn.Parameter(torch.zeros(3, 3, dtype=torch.bfloat16))
    non_ep_plain = nn.Parameter(torch.zeros(2, 2, dtype=torch.float32))
    model = nn.Module()
    model.expert = expert
    model.router = router
    model.latent = latent
    model.non_ep_plain = non_ep_plain

    torch.manual_seed(7)
    r_rank0, r_rank1 = torch.randn_like(router), torch.randn_like(router)
    l_rank0, l_rank1 = torch.randn_like(latent), torch.randn_like(latent)
    expert.grad = torch.full_like(expert, 8.0)
    router.grad = r_rank0.clone()
    latent.grad = l_rank0.clone()
    non_ep_plain.grad = torch.full_like(non_ep_plain, 13.0)

    # Reference: per-param router_grad_hook on the exact same two-rank sum.
    ref_router = nn.Parameter(torch.zeros_like(router))
    ref_latent = nn.Parameter(torch.zeros_like(latent))
    ref_router.grad = r_rank0.clone()
    ref_latent.grad = l_rank0.clone()
    scope_group = object()
    ep_cfg = SimpleNamespace(
        sweep_reduces_across_replicas=False,
        runs_post_backward_sweep=True,
        expert_replica_group=None,
        stage_world_size=2,
        expert_tp_size=1,
        fp32_grad_reduce=True,
        dp_scope_group=scope_group,
    )
    hook = build_dp_average_grad_hook(ep_cfg)

    def _ref_all_reduce(buf, *, op=None, group=None):
        assert op == torch.distributed.ReduceOp.SUM and group is scope_group
        peer = r_rank1 if buf.numel() == r_rank1.numel() else l_rank1.float()
        buf.add_(peer.reshape_as(buf))

    with (
        patch("halo.distributed.grad_reduce.dist.all_reduce", side_effect=_ref_all_reduce),
        patch(f"{_GS_MOD}.should_sync_gradients", return_value=True),
    ):
        hook(ref_router)
        hook(ref_latent)

    # Candidate: bucketed single-group sweep.
    layer = SimpleNamespace(
        dp_averaged_named_params=lambda: [("gate.weight", router), ("fc1_latent_proj.weight", latent)]
    )
    host = SimpleNamespace(
        _ep_config=ep_cfg,
        _bucketed_ep_router_sync=True,
        state=SimpleNamespace(global_step=0),
        _ep_layers=lambda: [layer],
        _get_sharded_expert_param_ids=lambda: {id(expert)},
        _get_ep_param_ids=lambda: {id(expert), id(router), id(latent)},
        _top_level_model=lambda: model,
    )
    host._classify_deferred_params = MethodType(DistributedTrainerMixin._classify_deferred_params, host)
    host._dp_averaged_ep_params = MethodType(DistributedTrainerMixin._dp_averaged_ep_params, host)

    bucket_calls: list[tuple[int, object, object]] = []

    class _DoneWork:
        def wait(self):
            pass

    def _bucket_all_reduce(buf, *, op=None, group=None, async_op=False):
        assert group is scope_group
        if op == torch.distributed.ReduceOp.MAX:
            return None
        assert op == torch.distributed.ReduceOp.SUM
        bucket_calls.append((buf.numel(), buf.dtype, group))
        peer = r_rank1 if buf.numel() == r_rank1.numel() else l_rank1.float()
        buf.add_(peer.reshape_as(buf))
        return _DoneWork() if async_op else None

    with (
        patch("halo.distributed.grad_reduce.collective_device", return_value=torch.device("cpu")),
        patch("halo.distributed.grad_reduce.dist.all_reduce", side_effect=_bucket_all_reduce),
    ):
        DistributedTrainerMixin._run_deferred_grad_sweep(host)

    assert len(bucket_calls) == 2, f"expected one bucket per dtype (bf16 + fp32), got {bucket_calls}"
    assert torch.equal(router.grad, ref_router.grad), "router grad diverged from per-param router_grad_hook"
    assert torch.equal(latent.grad, ref_latent.grad), "replicated EP grad diverged from per-param router_grad_hook"
    assert torch.equal(expert.grad, torch.full_like(expert, 4.0)), "expert grad not divided by stage_world_size"
    assert torch.equal(non_ep_plain.grad, torch.full_like(non_ep_plain, 13.0)), (
        "non-EP plain param must not be reduced by the single-group EP router sweep"
    )


@pytest.mark.parametrize(("flag", "expect_detached"), [("1", True), ("0", False)], ids=["enabled", "disabled"])
def test_install_ep_layer_hooks_honors_bucketed_router_sync_flag(monkeypatch, flag, expect_detached):
    """Single-group full-FT detaches hooks iff ``HALO_EP_BUCKETED_ROUTER_SYNC`` is on; PEFT keeps them either way."""
    monkeypatch.setenv("HALO_EP_BUCKETED_ROUTER_SYNC", flag)
    removed: list[int] = []

    class _Handle:
        def remove(self):
            removed.append(1)

    class _Layer:
        def __init__(self):
            self._grad_sync_hooks = [_Handle(), _Handle()]
            self.reattached = 0

        def detach_dp_average_grad_hooks(self):
            count = len(self._grad_sync_hooks)
            for h in self._grad_sync_hooks:
                h.remove()
            self._grad_sync_hooks.clear()
            return count

        def reattach_dp_average_grad_hooks(self):
            self.reattached += 1
            return 1

    layer = _Layer()
    host = SimpleNamespace(
        model=nn.Module(),
        _ep_config=SimpleNamespace(uses_backward_grad_hooks=True, runs_post_backward_sweep=True),
        _bucketed_ep_router_sync=False,
        _ep_layers=lambda: [layer],
    )
    with patch("halo.trainers.distributed_trainer.register_forward_generation_hook"):
        DistributedTrainerMixin._install_ep_layer_hooks(host)

    assert host._bucketed_ep_router_sync is expect_detached
    assert bool(removed) is expect_detached
    assert bool(layer._grad_sync_hooks) is (not expect_detached)

    # PEFT path: never detaches, always reattaches.
    peft_layer = _Layer()
    peft_host = SimpleNamespace(
        model=nn.Module(),
        _ep_config=SimpleNamespace(uses_backward_grad_hooks=True, runs_post_backward_sweep=True),
        _bucketed_ep_router_sync=False,
        _ep_layers=lambda: [peft_layer],
    )
    with (
        patch("halo.trainers.distributed_trainer.register_forward_generation_hook"),
        patch("halo.trainers.distributed_trainer.find_peft_model", return_value=object()),
    ):
        DistributedTrainerMixin._install_ep_layer_hooks(peft_host)
    assert not peft_host._bucketed_ep_router_sync
    assert peft_layer.reattached == 1
    assert len(peft_layer._grad_sync_hooks) == 2


def test_global_grad_norm_coalesces_identical_fsdp_and_ep_groups_only():
    """FSDP and EP scalar norm-squared SUMs coalesce into one 2-element collective iff both groups share identical
    global ranks; distinct groups keep separate collectives."""
    fsdp_group, ep_group = object(), object()
    other = nn.Parameter(torch.zeros(2, dtype=torch.float32))
    expert = nn.Parameter(torch.zeros(2, dtype=torch.float32))
    other.grad = torch.tensor([3.0, 4.0])  # sq = 25
    expert.grad = torch.tensor([1.0, 2.0])  # sq = 5
    model = nn.Module()
    model.other = other
    model.expert = expert

    def _run(same_ranks: bool):
        calls: list[tuple[tuple[int, ...], object]] = []

        def _fake_all_reduce(tensor, op=None, group=None):
            calls.append((tuple(tensor.shape), group))
            tensor.mul_(2.0)

        host = SimpleNamespace(
            _pp_stage_group=fsdp_group,
            _pp_chain_group=None,
            _device_mesh=None,
            _fsdp_wrapped=True,
            _ep_config=SimpleNamespace(expert_tp_size=1, expert_tp_group=None, dispatch_ep_group=ep_group),
            _top_level_model=lambda: model,
            _get_sharded_expert_param_ids=lambda: {id(expert)},
            _tp_sharded_plain_param_ids=lambda: set(),
            _fsdp_shard_group=lambda mesh: fsdp_group,
        )
        host._bucket_grad_shards = MethodType(DistributedTrainerMixin._bucket_grad_shards, host)
        with (
            patch("halo.trainers.parallelism.grad_clipping.current_device", return_value=torch.device("cpu")),
            patch("halo.trainers.parallelism.grad_clipping._same_process_group_ranks", return_value=same_ranks),
            patch("halo.trainers.parallelism.grad_clipping.dist.all_reduce", side_effect=_fake_all_reduce),
        ):
            norm = DistributedTrainerMixin._compute_global_grad_norm(host, [other, expert])
        return norm, calls

    coalesced_norm, coalesced_calls = _run(same_ranks=True)
    separate_norm, separate_calls = _run(same_ranks=False)

    assert coalesced_calls == [((2,), ep_group)], coalesced_calls
    assert separate_calls == [((), fsdp_group), ((), ep_group)], separate_calls
    assert torch.equal(coalesced_norm, separate_norm)
    assert float(coalesced_norm) == pytest.approx((25.0 + 2.0 * 5.0) ** 0.5)


def test_same_process_group_ranks_handles_default_subgroups_and_mocks():
    """``_same_process_group_ranks`` matches identical handles, default vs full-world groups, and matching subgroups,
    while returning False for differing subgroups or non-ProcessGroup stubs."""

    class _FakePG:
        def __init__(self, ranks):
            self.ranks = ranks

    pg_world = _FakePG([0, 1, 2, 3])
    pg_world_dup = _FakePG([0, 1, 2, 3])
    pg_half = _FakePG([0, 1])

    assert _same_process_group_ranks(pg_world, pg_world)
    assert not _same_process_group_ranks(object(), object())

    with (
        patch("halo.trainers.parallelism.grad_clipping.dist.ProcessGroup", _FakePG),
        patch("halo.trainers.parallelism.grad_clipping.dist.is_available", return_value=True),
        patch("halo.trainers.parallelism.grad_clipping.dist.is_initialized", return_value=True),
        patch("halo.trainers.parallelism.grad_clipping.dist.get_world_size", return_value=4),
        patch(
            "halo.trainers.parallelism.grad_clipping.dist.get_process_group_ranks",
            side_effect=lambda pg: pg.ranks,
        ),
    ):
        assert _same_process_group_ranks(None, pg_world)
        assert _same_process_group_ranks(pg_world, pg_world_dup)
        assert not _same_process_group_ranks(pg_world, pg_half)
        assert not _same_process_group_ranks(pg_world, object())


def test_power_of_two_expert_divisor_defers_to_adamw_bf16_and_matches_eager_bit_for_bit():
    """Power-of-2 expert divisor defers scaling into ``AdamWBF16`` (bit-identical update & norm), while non-power-of-2
    and non-``AdamWBF16`` optimizers fall back to eager in-place scaling."""
    torch.manual_seed(11)
    init = torch.randn(4, 4, dtype=torch.bfloat16)
    grad_in = torch.randn(4, 4, dtype=torch.bfloat16) * 4.0

    # 1. Deferred path (stage_world_size=4, AdamWBF16)
    p_def = nn.Parameter(init.clone())
    p_def.grad = grad_in.clone()
    opt_def = AdamWBF16([{"params": [p_def], "param_names": ["expert"]}], lr=1e-2)
    m_def = nn.Module()
    m_def.expert = p_def
    host_def = SimpleNamespace(
        optimizer=opt_def,
        _ep_config=SimpleNamespace(
            sweep_reduces_across_replicas=False,
            runs_post_backward_sweep=True,
            is_deferred_dp=False,
            expert_replica_group=None,
            stage_world_size=4,
            expert_tp_size=1,
            fp32_grad_reduce=False,
            dispatch_ep_group=None,
        ),
        _pp_stage_group=None,
        _pp_chain_group=None,
        _device_mesh=None,
        _fsdp_wrapped=False,
        state=SimpleNamespace(global_step=0),
        _get_sharded_expert_param_ids=lambda: {id(p_def)},
        _get_ep_param_ids=lambda: {id(p_def)},
        _tp_sharded_plain_param_ids=lambda: set(),
        _top_level_model=lambda: m_def,
    )
    host_def._classify_deferred_params = MethodType(DistributedTrainerMixin._classify_deferred_params, host_def)
    host_def._bucket_grad_shards = MethodType(DistributedTrainerMixin._bucket_grad_shards, host_def)

    DistributedTrainerMixin._run_deferred_grad_sweep(host_def)
    # Grad stays unscaled in memory; divisor is queued on AdamWBF16 and applied inside norm & step.
    assert torch.equal(p_def.grad, grad_in)
    assert host_def._deferred_expert_divisor_step == (host_def.state, 0, 4)
    norm_def = DistributedTrainerMixin._compute_global_grad_norm(host_def, [p_def])
    opt_def.step()

    # 2. Eager reference (same divisor applied eagerly before norm & step)
    p_ref = nn.Parameter(init.clone())
    p_ref.grad = grad_in.clone() / 4.0
    opt_ref = AdamWBF16([{"params": [p_ref], "param_names": ["expert"]}], lr=1e-2)
    norm_ref = local_grad_norm_sq([p_ref.grad], device=p_ref.device).sqrt()
    opt_ref.step()

    assert torch.equal(norm_def, norm_ref)
    assert torch.equal(p_def.data, p_ref.data)

    # 3. Non-power-of-2 divisor (stage_world_size=3) must scale eagerly even with AdamWBF16.
    p_odd = nn.Parameter(init.clone())
    p_odd.grad = grad_in.clone()
    host_def.optimizer = AdamWBF16([{"params": [p_odd], "param_names": ["expert"]}], lr=1e-2)
    host_def._ep_config.stage_world_size = 3
    host_def.state = SimpleNamespace(global_step=1)
    host_def._get_sharded_expert_param_ids = lambda: {id(p_odd)}
    host_def._get_ep_param_ids = lambda: {id(p_odd)}
    m_odd = nn.Module()
    m_odd.expert = p_odd
    host_def._top_level_model = lambda: m_odd
    DistributedTrainerMixin._run_deferred_grad_sweep(host_def)
    assert host_def._deferred_expert_divisor_step is None
    assert torch.equal(p_odd.grad, (grad_in.float() / 3.0).to(torch.bfloat16))


def test_router_sync_overlaps_and_drains_before_other_bucket_and_on_error():
    """With ``_defer_router_sync_wait=True``, the router bucket all-reduce finishes before ``buckets['other']`` norm
    is computed, and ``try/finally`` drains any pending handle if an error occurs."""
    events: list[str] = []
    router = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    expert = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    router.grad = torch.full((4,), 2.0)
    expert.grad = torch.full((4,), 3.0)
    model = nn.Module()
    model.router = router
    model.expert = expert

    def _finish():
        events.append("router_wait")
        router.grad.mul_(0.5)

    host = SimpleNamespace(
        _ep_config=SimpleNamespace(expert_tp_size=1, expert_tp_group=None, dispatch_ep_group=None),
        _pp_stage_group=None,
        _pp_chain_group=None,
        _device_mesh=None,
        _fsdp_wrapped=False,
        _pending_router_sync=_finish,
        _top_level_model=lambda: model,
        _get_sharded_expert_param_ids=lambda: {id(expert)},
        _tp_sharded_plain_param_ids=lambda: set(),
    )
    host._bucket_grad_shards = MethodType(DistributedTrainerMixin._bucket_grad_shards, host)

    norm = DistributedTrainerMixin._compute_global_grad_norm(host, [router, expert])
    assert events == ["router_wait"]
    assert host._pending_router_sync is None
    # router.grad became [1,1,1,1] (sq=4), expert.grad=[3,3,3,3] (sq=36) -> sqrt(40).
    assert float(norm) == pytest.approx(40.0**0.5)

    # Error path still drains _pending_router_sync.
    drained: list[str] = []
    host._pending_router_sync = lambda: drained.append("drained")
    with (
        patch("halo.trainers.parallelism.grad_clipping.local_grad_norm_sq", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        DistributedTrainerMixin._compute_global_grad_norm(host, [router, expert])
    assert drained == ["drained"]
    assert host._pending_router_sync is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
