"""Gradient synchronization: the FSDP2 grad-accum window and post-backward completion, the post-backward sweeps, and
the step-pre-hooks that run them on a step that missed the clip."""

import logging
from collections import defaultdict
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor

from halo.distributed.fsdp import (
    complete_fsdp2_post_backward,
    fsdp2_modules,
    fsdp2_param_groups,
    reject_unfinished_fsdp2_backward,
)
from halo.distributed.grad_reduce import agree_grad_presence, reduce_grads_bucketed
from halo.distributed.mesh import MeshDim, mesh_dim_names, tp_group
from halo.distributed.tensor_parallel.plain_params import hand_sliced_suffixes, per_head_norm_param_names
from halo.runtime.ranks import is_global_main_process
from halo.trainers.parallelism.ep_layers import require_ep_config
from halo.trainers.parallelism.grad_clipping import is_clipping_enabled

logger = logging.getLogger(__name__)


def register_grad_sync_step_hook(
    trainer, flag_attr: str, enabled: Callable[[], bool], action: Callable[[], None]
) -> None:
    """Sweeps live in the patched ``clip_grad_norm_``, which HF reaches at ``max_grad_norm <= 0`` only through its
    unclipped norm pass, so a backstop acts only on a step that missed it. Each sits out torch's zero-LR
    ``_init_optim_state`` step."""
    if trainer.optimizer is None or getattr(trainer, flag_attr, False) or not enabled():
        return

    def _pre_step_hook(optimizer, args, kwargs):
        if getattr(trainer, "_materializing_optimizer_state", False):
            return
        action()

    trainer.optimizer.register_step_pre_hook(_pre_step_hook)
    setattr(trainer, flag_attr, True)


def same_optimizer_step(marker: tuple | None, state) -> bool:
    """``marker`` is a sweep's ``(TrainerState, global_step)``. State compares by identity: ``global_step`` restarts
    with every ``train()``'s fresh state, and a step taken before one must not mark the run's first step done."""
    return marker is not None and marker[0] is state and marker[1] == state.global_step


def claim_optimizer_step(trainer, marker_attr: str) -> bool:
    """False when the step already carries this mark, which a sweep that is not idempotent must not run under twice."""
    state = trainer.state
    if same_optimizer_step(getattr(trainer, marker_attr, None), state):
        return False
    setattr(trainer, marker_attr, (state, state.global_step))
    return True


def _scale_grads_in_place(grads: list[torch.Tensor], divisor: int) -> None:
    """Scale ``grads`` by ``1 / divisor`` in place, batching same-(device, dtype) tensors via ``_foreach_mul_`` so
    multi-tensor launches match CUDA's reciprocal-multiply ``div_`` rounding without per-tensor kernel churn."""
    if not grads or divisor == 1:
        return
    if len(grads) == 1:
        grads[0].div_(divisor)
        return
    inv = 1.0 / divisor
    by_bucket: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    for grad in grads:
        by_bucket[(grad.device, grad.dtype)].append(grad)
    for bucket in by_bucket.values():
        if len(bucket) == 1:
            bucket[0].div_(divisor)
        else:
            torch._foreach_mul_(bucket, inv)


class _DeferredParamCache(NamedTuple):
    model: nn.Module
    ep_cfg: object
    is_deferred_dp: bool
    expert_ids_obj: frozenset[int]
    ep_ids_obj: frozenset[int]
    expert: tuple[nn.Parameter, ...]
    world: tuple[nn.Parameter, ...]
    replica: tuple[nn.Parameter, ...]
    trainable: tuple[nn.Parameter, ...]
    frozen: tuple[nn.Parameter, ...]


class _DpAveragedParamCache(NamedTuple):
    layers_key: tuple[int, ...]
    trainable: tuple[nn.Parameter, ...]
    frozen: tuple[nn.Parameter, ...]


class _ExpertScaleOptCache(NamedTuple):
    optimizer: object
    group_params: tuple[tuple[nn.Parameter, ...], ...]
    expert_params: tuple[nn.Parameter, ...]
    owns_all: bool


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _same_param_groups(groups: list[dict], cached: tuple[tuple[nn.Parameter, ...], ...]) -> bool:
    if len(groups) != len(cached):
        return False
    for group, expected in zip(groups, cached, strict=True):
        params = group["params"]
        if len(params) != len(expected) or not all(a is b for a, b in zip(params, expected, strict=True)):
            return False
    return True


def _find_expert_scale_optimizer(trainer, expert_params: tuple[nn.Parameter, ...]):
    """Unwrap an optimizer exposing ``defer_param_grad_scale`` that owns every param in ``expert_params``."""
    raw_optimizer = getattr(trainer, "optimizer", None)
    if getattr(raw_optimizer, "scaler", None) is not None:
        return None
    optimizer = getattr(raw_optimizer, "optimizer", raw_optimizer)
    if optimizer is None or not hasattr(optimizer, "defer_param_grad_scale"):
        return None
    groups = optimizer.param_groups
    cache = getattr(trainer, "_expert_scale_opt_cache", None)
    if (
        cache is not None
        and cache.optimizer is optimizer
        and cache.expert_params is expert_params
        and _same_param_groups(groups, cache.group_params)
    ):
        return optimizer if cache.owns_all else None
    group_params = tuple(tuple(group["params"]) for group in groups)
    owned_ids = {id(p) for gp in group_params for p in gp}
    owns_all = all(id(p) in owned_ids for p in expert_params)
    trainer._expert_scale_opt_cache = _ExpertScaleOptCache(optimizer, group_params, expert_params, owns_all)
    return optimizer if owns_all else None


def _apply_expert_grad_divisor(trainer, expert_params: tuple[nn.Parameter, ...], divisor: int) -> int:
    """Defer a power-of-two ``1 / divisor`` scale to ``AdamWBF16`` (exact in both bf16 and fp32) when it owns all
    ``expert_params``, returning the deferred divisor; otherwise divide in place and return ``1``."""
    if not expert_params or divisor <= 1:
        return 1
    if _is_power_of_two(divisor):
        optimizer = _find_expert_scale_optimizer(trainer, expert_params)
        if optimizer is not None:
            if hasattr(optimizer, "clear_deferred_grad_scale"):
                optimizer.clear_deferred_grad_scale()
            # Pass the full static tuple so AdamWBF16's steady-state plan hits O(1) identity lookup; step() skips None.
            optimizer.defer_param_grad_scale(expert_params, 1.0 / divisor)
            return divisor
    _scale_grads_in_place([p.grad for p in expert_params if p.grad is not None], divisor)
    return 1


def _resolve_dp_averaged_ep_params(trainer) -> tuple[nn.Parameter, ...]:
    layers = trainer._ep_layers()
    layers_key = tuple(id(layer) for layer in layers)
    cache = getattr(trainer, "_dp_averaged_ep_param_cache", None)
    if (
        cache is not None
        and cache.layers_key == layers_key
        and all(p.requires_grad for p in cache.trainable)
        and not any(p.requires_grad for p in cache.frozen)
    ):
        return cache.trainable
    seen: set[int] = set()
    trainable: list[nn.Parameter] = []
    frozen: list[nn.Parameter] = []
    for layer in layers:
        for _name, param in layer.dp_averaged_named_params():
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            (trainable if param.requires_grad else frozen).append(param)
    cache = _DpAveragedParamCache(layers_key, tuple(trainable), tuple(frozen))
    trainer._dp_averaged_ep_param_cache = cache
    return cache.trainable


def _resolve_deferred_params(
    trainer, ep_cfg
) -> tuple[tuple[nn.Parameter, ...], tuple[nn.Parameter, ...], tuple[nn.Parameter, ...]]:
    model = trainer._top_level_model()
    expert_ids = trainer._get_sharded_expert_param_ids()
    ep_ids = trainer._get_ep_param_ids()
    is_deferred_dp = bool(getattr(ep_cfg, "is_deferred_dp", False))
    cache = getattr(trainer, "_deferred_param_cache", None)
    if (
        cache is not None
        and cache.model is model
        and cache.ep_cfg is ep_cfg
        and cache.is_deferred_dp == is_deferred_dp
        and cache.expert_ids_obj is expert_ids
        and cache.ep_ids_obj is ep_ids
        and all(p.requires_grad for p in cache.trainable)
        and not any(p.requires_grad for p in cache.frozen)
    ):
        return cache.expert, cache.world, cache.replica

    expert_params: list[nn.Parameter] = []
    world_params: list[nn.Parameter] = []
    replica_params: list[nn.Parameter] = []
    trainable: list[nn.Parameter] = []
    frozen: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            frozen.append(param)
            continue
        trainable.append(param)
        pid = id(param)
        if pid in expert_ids:
            expert_params.append(param)
        elif pid in ep_ids or not isinstance(param.data, DTensor):
            world_params.append(param)
        elif is_deferred_dp:
            # Valid only when sharded over the EP group (1D mesh); any other mesh averages different slices.
            mesh = param.data.device_mesh
            if mesh.ndim != 1 or mesh.size() != ep_cfg.ep_group_size:
                raise RuntimeError(
                    f"Deferred cross-replica DP sync expects FSDP sharding over the EP group "
                    f"(1D mesh of {ep_cfg.ep_group_size}), got a {tuple(mesh.shape)} mesh for "
                    f"'{name}'. This topology must not set is_deferred_dp."
                )
            replica_params.append(param)
    cache = _DeferredParamCache(
        model=model,
        ep_cfg=ep_cfg,
        is_deferred_dp=is_deferred_dp,
        expert_ids_obj=expert_ids,
        ep_ids_obj=ep_ids,
        expert=tuple(expert_params),
        world=tuple(world_params),
        replica=tuple(replica_params),
        trainable=tuple(trainable),
        frozen=tuple(frozen),
    )
    trainer._deferred_param_cache = cache
    return cache.expert, cache.world, cache.replica


class GradientSyncMixin:
    # Set by the mode ladder over a quantized base: FSDP2 cannot shard it, so the trainer's own sweep is the sync.
    _qlora_grad_sync: bool = False
    # Set when single-group EP router/replicated hooks are detached in favour of the bucketed post-backward sweep.
    _bucketed_ep_router_sync: bool = False

    def _install_grad_accum_window(self) -> None:
        """Cache the FSDP2 modules :meth:`_set_window_end` toggles: empty unless ``fsdp_reshard_after_backward=False``
        or ``fsdp_defer_grad_sync`` is set on this trainer's wrap. Called after every wrap, which is what makes an
        ``FSDPModule``."""
        config = self.parallelism_config
        toggled = self._fsdp_wrapped and (not config.fsdp_reshard_after_backward or config.fsdp_defer_grad_sync)
        # The outermost model, not ``_top_level_model()``: every mode wraps at or below it.
        self._window_modules = fsdp2_modules(self.model) if toggled else []
        # fully_shard's own default, and what the modules carry until the first microstep toggles them.
        self._window_end_armed = True
        if self._window_modules and is_global_main_process():
            logger.info(
                f"  ✓ {len(self._window_modules)} FSDP2 modules toggle per grad-accum window "
                f"(fsdp_reshard_after_backward={config.fsdp_reshard_after_backward}, fsdp_defer_grad_sync="
                f"{config.fsdp_defer_grad_sync}): only the window's LAST backward runs the skipped work"
            )

    def _set_window_end(self, is_last: bool) -> None:
        """FSDP2's post-backward reshard and reduce: off for microbatches 1..n-1, on for the last. A reshard left off on
        the last leaves grad-less unsharded params the optimizer never captured; a reduce left off never reaches the
        sharded grads."""
        if not self._window_modules or is_last == self._window_end_armed:
            return
        config = self.parallelism_config
        for module in self._window_modules:
            if not config.fsdp_reshard_after_backward:
                module.set_reshard_after_backward(is_last, recurse=False)
            if config.fsdp_defer_grad_sync:
                module.set_requires_gradient_sync(is_last, recurse=False)
        self._window_end_armed = is_last

    def _finish_fsdp2_backward(self, model: nn.Module) -> None:
        """COLLECTIVE where a group reduces. Complete the post-backward FSDP2's hooks left undone, then refuse one still
        undone, before the clip. Groups come off the model the step ran, which an accelerate launch wraps only in
        ``train()``."""
        cached_model, groups = getattr(self, "_fsdp2_groups_of", (None, None))
        if cached_model is not model:
            groups = fsdp2_param_groups(model)
            self._fsdp2_groups_of = (model, groups)
        if not groups:
            return
        reduced = complete_fsdp2_post_backward(groups)
        reject_unfinished_fsdp2_backward(groups)
        if reduced and not getattr(self, "_fsdp2_completion_logged", False) and is_global_main_process():
            self._fsdp2_completion_logged = True
            logger.info(
                f"  FSDP2: {reduced} shard group(s) had their post-backward completed after the backward "
                f"(one extra reduce-scatter each per backward)"
            )

    def _register_grad_sync_step_hooks(self) -> None:
        """Back each sweep (TP-replicated, deferred EP, QLoRA, in that order) with a step-pre-hook for a step that
        never reaches the clip. Idempotent."""

        def sync_tp_replicated() -> None:
            if is_clipping_enabled(self.args.max_grad_norm):
                return  # the installed TP / EP clip already synced
            # Over model.parameters(), since Muon nests its optimizer.
            self._sync_tp_replicated_grads(self._non_expert_params(self.model.parameters()))

        def sweep_deferred_experts() -> None:
            # Gated on whether the sweep ran this step, never on max_grad_norm: at max_grad_norm == 0
            # transformers still calls _get_grad_norm -> the clip, which already swept.
            if not same_optimizer_step(getattr(self, "_deferred_sweep_last_step", None), self.state):
                self._run_deferred_grad_sweep()

        register_grad_sync_step_hook(
            self, "_tp_grad_sync_hook_registered", lambda: self.parallelism_config.is_tp_mode, sync_tp_replicated
        )
        register_grad_sync_step_hook(
            self,
            "_deferred_ep_grad_sync_hook_registered",
            lambda: self._ep_config is not None and self._ep_config.runs_post_backward_sweep,
            sweep_deferred_experts,
        )
        # The QLoRA sweep's per-step marker makes the clip's second call a no-op.
        register_grad_sync_step_hook(
            self,
            "_qlora_grad_sync_hook_registered",
            lambda: getattr(self, "_qlora_grad_sync", False),
            self._sync_qlora_grads,
        )

    def _sync_qlora_grads(self) -> None:
        """DP-average every trainable grad once per optimizer step, over the membership :func:`agree_grad_presence`
        agrees."""
        if not getattr(self, "_qlora_grad_sync", False):
            return
        if not claim_optimizer_step(self, "_qlora_sweep_last_step"):
            return
        params = [p for _name, p in self._top_level_model().named_parameters() if p.requires_grad]
        grads = [p.grad for p in agree_grad_presence(params)]
        reduce_grads_bucketed(grads, op=dist.ReduceOp.AVG, fp32=self.parallelism_config.fp32_grad_reduce)

    def _run_deferred_grad_sweep(self) -> None:
        """COLLECTIVE, once per optimizer step. Deferred because in-backward hooks would race the EP group's DeepEP
        combine, re-fire per microbatch (PP), or re-fire per nested backward of a reentrant recompute, which the expert
        divide cannot absorb."""
        ep_cfg = require_ep_config(self._ep_config)
        if not ep_cfg.runs_post_backward_sweep:
            return
        # The expert leg (SUM/world_size) is not idempotent: a second pass halves every expert grad.
        if not claim_optimizer_step(self, "_deferred_sweep_last_step"):
            raise RuntimeError(
                f"_run_deferred_grad_sweep ran twice at global_step={self.state.global_step}: the expert "
                f"SUM/world_size leg is not idempotent — a second pass halves every expert gradient."
            )
        self._deferred_expert_divisor_step = None
        self._pending_router_sync = None
        expert_params, world_params, replica_params = self._classify_deferred_params(ep_cfg)
        replica_group = ep_cfg.expert_replica_group  # None ⇔ one EP group per rank block (R==1)
        # ETP partners slice one expert and share a batch, so the DP divisor drops the ETP factor.
        expert_divisor = ep_cfg.stage_world_size // ep_cfg.expert_tp_size
        fp32 = ep_cfg.fp32_grad_reduce

        if not ep_cfg.sweep_reduces_across_replicas:
            # One EP group: the combine already summed every rank's tokens, so the experts take only the divide, with
            # no collective. When AdamWBF16 owns all local experts and the divisor is a power of two, defer 1/divisor
            # into the optimizer step and rescale expert_norm_sq in fp32 to skip a full HBM gradient sweep.
            deferred_div = _apply_expert_grad_divisor(self, tuple(expert_params), expert_divisor)
            if deferred_div > 1:
                self._deferred_expert_divisor_step = (self.state, self.state.global_step, deferred_div)
            if getattr(self, "_bucketed_ep_router_sync", False):
                # Same SUM + /stage_world_size as router_grad_hook, coalesced into bucketed collectives.
                router_params = self._dp_averaged_ep_params()
                if router_params:
                    router_grads = [p.grad for p in agree_grad_presence(router_params, ep_cfg.dp_scope_group)]
                    if getattr(self, "_defer_router_sync_wait", False):
                        self._pending_router_sync = reduce_grads_bucketed(
                            router_grads,
                            op=dist.ReduceOp.SUM,
                            divisor=ep_cfg.stage_world_size,
                            group=ep_cfg.dp_scope_group,
                            fp32=fp32,
                            async_op=True,
                        )
                    else:
                        reduce_grads_bucketed(
                            router_grads,
                            op=dist.ReduceOp.SUM,
                            divisor=ep_cfg.stage_world_size,
                            group=ep_cfg.dp_scope_group,
                            fp32=fp32,
                        )
            return

        if replica_group is not None:
            expert_grads = [p.grad for p in agree_grad_presence(expert_params, replica_group)]
            reduce_grads_bucketed(
                expert_grads, op=dist.ReduceOp.SUM, divisor=expert_divisor, group=replica_group, fp32=fp32
            )
        else:
            # R==1: the combine already summed every replica, so only the storage-dtype divide remains,
            # and with no collective an expert this rank never touched keeps grad None.
            deferred_div = _apply_expert_grad_divisor(self, tuple(expert_params), expert_divisor)
            if deferred_div > 1:
                self._deferred_expert_divisor_step = (self.state, self.state.global_step, deferred_div)
        # DP-scope AVG, not data_parallel_size: the per-rank loss is mean-normalized.
        world_grads = [p.grad for p in agree_grad_presence(world_params, ep_cfg.dp_scope_group)]
        reduce_grads_bucketed(world_grads, op=dist.ReduceOp.AVG, group=ep_cfg.dp_scope_group, fp32=fp32)
        if replica_params and replica_group is None:
            # group=None is the world group, which under PP spans stages holding different layers.
            raise RuntimeError(
                f"Deferred cross-replica DP sync collected {len(replica_params)} sharded expert "
                f"gradient(s) but has no expert replica group to average them over. Reducing over "
                f"the default world group would average across pipeline stages / dispatch groups "
                f"that hold different parameters."
            )
        replica_grads = [p.grad._local_tensor for p in agree_grad_presence(replica_params, replica_group)]
        reduce_grads_bucketed(replica_grads, op=dist.ReduceOp.AVG, group=replica_group, fp32=fp32)

    def _dp_averaged_ep_params(self) -> tuple[nn.Parameter, ...]:
        """Trainable router and replicated-EP params owned by this trainer's EP layers, in deterministic layer order."""
        return _resolve_dp_averaged_ep_params(self)

    def _classify_deferred_params(
        self, ep_cfg
    ) -> tuple[tuple[nn.Parameter, ...], tuple[nn.Parameter, ...], tuple[nn.Parameter, ...]]:
        """``(expert, world, replica)``: expert FFN shards (SUM over replicas, then the DP divide), router / replicated
        EP / plain non-expert params (AVG over the DP scope), and non-expert FSDP shards within the EP group
        (``is_deferred_dp``: replica-group AVG)."""
        return _resolve_deferred_params(self, ep_cfg)

    def _non_expert_params(self, params) -> list[nn.Parameter]:
        """``params`` minus the rank-owned EP/ETP expert shards; selected structurally, never by rank-local grad
        presence."""
        expert_ids = self._get_sharded_expert_param_ids()
        return [p for p in params if id(p) not in expert_ids]

    def _sync_tp_replicated_grads(self, params: list) -> None:
        """Plain replicated params are AVG-reduced; per-head attention norms are SUM-reduced, since each rank's
        gradient covers its own heads; hand-sliced plain shards sit out. Membership is agreed over the TP group: a
        router tie-break can leave grad=None on one rank only."""
        group = tp_group(self._device_mesh)
        if group is None or dist.get_world_size(group=group) <= 1:
            return
        # Once per step: max_grad_norm == 0 still reaches the clip via _get_grad_norm, and the SUM is not idempotent.
        if not claim_optimizer_step(self, "_tp_sync_last_step"):
            return
        sharded_plain_ids = self._tp_sharded_plain_param_ids()
        per_head_norm_ids = self._tp_per_head_norm_param_ids()
        candidates = []
        for p in params:
            if not p.requires_grad or id(p) in sharded_plain_ids:
                continue
            if (
                id(p) not in per_head_norm_ids
                and isinstance(p.data, DTensor)
                and MeshDim.TP in mesh_dim_names(p.data.device_mesh)
            ):
                # Plan-sharded: the TP forward's collectives leave each rank's gradient complete for its shard. A
                # DTensor without a tp dim is FSDP's dp shard of a TP-replicated param, whose reduce-scatter runs per
                # TP column, so without the AVG below the siblings' replicas drift apart.
                continue
            candidates.append(p)
        replicated_grads = []
        per_head_norm_grads = []
        for p in agree_grad_presence(candidates, group):
            # TP siblings hold the same dp shard of the same replica, so reducing local shards is the exact sync.
            local = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
            (per_head_norm_grads if id(p) in per_head_norm_ids else replicated_grads).append(local)
        fp32 = bool(self.parallelism_config.fp32_grad_reduce)
        reduce_grads_bucketed(replicated_grads, op=dist.ReduceOp.AVG, group=group, fp32=fp32)
        reduce_grads_bucketed(per_head_norm_grads, op=dist.ReduceOp.SUM, group=group, fp32=fp32)

    def _tp_sharded_plain_param_ids(self) -> set[int]:
        """Ids of the hand-sliced params (GptOss sinks) TP sharded as plain tensors: disjoint slices that look
        like replicas, whose grads must never be TP-averaged and whose norms sum over the TP group."""

        def build() -> set[int]:
            model = self._top_level_model()
            suffixes = hand_sliced_suffixes(model)
            return {id(param) for name, param in model.named_parameters() if suffixes and name.endswith(suffixes)}

        return self._memoized_param_ids("tp_sharded_plain", build)

    def _tp_per_head_norm_param_ids(self) -> set[int]:
        """Ids of the attention norms whose gradient covers only this rank's heads; their true gradient is the sum over
        the TP group. Registered as names, since FSDP2 replaces Parameter objects after TP is applied."""

        def build() -> set[int]:
            model = self._top_level_model()
            names = set(per_head_norm_param_names(model))
            ids = {id(param) for name, param in model.named_parameters() if name in names}
            if names and not ids:
                raise RuntimeError(
                    f"TP registered {len(names)} per-head attention norms for the step-time gradient SUM, but "
                    f"none of those names resolve against the trainer's model (e.g. {sorted(names)[:3]}). "
                    "Their gradients would stay divided across the TP group and the norms would train on a "
                    "1/tensor_parallel_size gradient. The registry is keyed on the model "
                    "apply_tp_to_attention_only saw."
                )
            return ids

        return self._memoized_param_ids("tp_per_head_norms", build)
