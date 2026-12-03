"""Gradient sync for EP MoE layers: post-accumulate hooks on the FSDP-ignored router and replicated params, bucketed
per backward pass via autograd ``queue_callback``. Expert grads take no hook; their divide and cross-replica sum run
once per optimizer step in the trainer's post-backward sweep, which every rank enters."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from functools import partial

import torch
import torch.distributed as dist
from accelerate.state import GradientState

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.grad_reduce import reduce_grad, reduce_grads_bucketed
from halo.models.gradient_checkpointing import current_graph_task

# Per-EPConfig deterministic hook registration order so bucketed all-reduce aligns identically across ranks even when
# multithreaded autograd or side-stream shared-expert overlap fires hooks in different orders.
_hook_param_orders: weakref.WeakKeyDictionary[EPConfig, dict[int, int]] = weakref.WeakKeyDictionary()
# Active backward buckets keyed by (graph_task_id, id(group), divisor, fp32) -> (group, [(order, grad), ...]).
_pending_backward_buckets: dict[
    tuple[int, int, int, bool], tuple[dist.ProcessGroup | None, list[tuple[int, torch.Tensor]]]
] = {}


def _register_param_order(ep_config: EPConfig, param: torch.Tensor) -> None:
    try:
        orders = _hook_param_orders.get(ep_config)
        if orders is None:
            orders = {}
            _hook_param_orders[ep_config] = orders
    except TypeError:
        return
    orders.setdefault(id(param), len(orders))


def _param_order(ep_config: EPConfig, param: torch.Tensor) -> int:
    try:
        orders = _hook_param_orders.get(ep_config)
    except TypeError:
        return 0
    return 0 if orders is None else orders.get(id(param), 0)


def _flush_backward_bucket(key: tuple[int, int, int, bool]) -> None:
    entry = _pending_backward_buckets.pop(key, None)
    if entry is None:
        return
    group, items = entry
    _, _, divisor, fp32 = key
    items.sort(key=lambda pair: pair[0])
    grads: list[torch.Tensor] = []
    seen: set[int] = set()
    for _, grad in items:
        gid = id(grad)
        if gid not in seen:
            seen.add(gid)
            grads.append(grad)
    reduce_grads_bucketed(grads, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)


def _enqueue_backward_grad(
    task: int,
    order: int,
    grad: torch.Tensor,
    *,
    divisor: int,
    group: dist.ProcessGroup | None,
    fp32: bool,
) -> None:
    key = (task, id(group), divisor, fp32)
    entry = _pending_backward_buckets.get(key)
    if entry is None:
        entry = (group, [])
        _pending_backward_buckets[key] = entry
        torch.autograd.Variable._execution_engine.queue_callback(partial(_flush_backward_bucket, key))
    entry[1].append((order, grad))


def should_sync_gradients() -> bool:
    """True on the final accumulation step; also True when GradientState is uninitialized (no Accelerator)."""
    return GradientState().sync_gradients


def build_dp_average_grad_hook(ep_config: EPConfig) -> Callable[[torch.Tensor], None]:
    """Router-param hook: ``all_reduce(SUM)`` over the DP-scope group (under PP this stage's rank block),
    divided by its size ``stage_world_size``. Inside backward, enqueues grads into one deterministic bucket flushed at
    backward end via ``reduce_grads_bucketed``."""
    divisor, group, fp32 = ep_config.stage_world_size, ep_config.dp_scope_group, ep_config.fp32_grad_reduce

    def router_grad_hook(param):
        if param.grad is None or not should_sync_gradients():
            return
        task = current_graph_task()
        if task == -1:
            reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)
            return
        _enqueue_backward_grad(
            task,
            _param_order(ep_config, param),
            param.grad,
            divisor=divisor,
            group=group,
            fp32=fp32,
        )

    return router_grad_hook


class EPGradSyncMixin:
    """The layer's grad-sync hooks, mixed into :class:`EPMoELayerBase`."""

    ep_config: EPConfig
    _grad_sync_hooks: list

    def reattach_dp_average_grad_hooks(self) -> int:
        """Hook the trainable router/replicated params again for PEFT ``modules_to_save``, which trains a copy the
        construction hooks never saw; returns how many."""
        return self._hook_dp_averaged_params()

    def synced_trainable_param_ids(self) -> set:
        """Ids of the trainable params this layer keeps DP/EP-consistent: all under the FSDP-sharded or deferred sweep,
        else the experts and adapters (the sweep's divide), router and replicated submodules (the router hook)."""
        trainable = {id(p) for p in self.parameters() if p.requires_grad}
        if not self.ep_config.uses_backward_grad_hooks:
            return trainable
        ids = {id(p) for _n, p in self.expert_named_params() if p.requires_grad}
        ids |= {id(p) for _n, p in self._dp_averaged_named_params() if p.requires_grad}
        return ids

    def _install_gradient_sync_hooks(self) -> None:
        self._hook_dp_averaged_params()

    def _hook_dp_averaged_params(self) -> int:
        # FSDP reduce-scatters fully replicated experts (ep_group_size==1, not pure ETP), and the deferred
        # sweep owns every cross-replica topology and PP rank block: a hook would double-sync or race it.
        if not (self.ep_config.uses_backward_grad_hooks and self.ep_config.has_grad_sync_peers):
            return 0
        dp_hook = build_dp_average_grad_hook(self.ep_config)
        trainable = [param for _, param in self._dp_averaged_named_params() if param.requires_grad]
        for param in trainable:
            _register_param_order(self.ep_config, param)
            self._grad_sync_hooks.append(param.register_post_accumulate_grad_hook(dp_hook))
        return len(trainable)

    def _dp_averaged_named_params(self) -> list:
        """What the router hook DP-averages: the live router, ``modules_to_save`` copy included, and replicas."""
        router = self._live_router_module()
        router_params = list(router.named_parameters()) if router is not None else []
        return router_params + self.replicated_named_params()
