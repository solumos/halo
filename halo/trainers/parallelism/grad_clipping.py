"""Gradient clipping: the ``clip_grad_norm_`` each parallel mode installs, the true global L2 norm they reduce across
EP/TP/FSDP/PP shards, and the primitives every clip path shares."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor

from halo.distributed.mesh import MeshDim, dp_group, mesh_dim_names, tp_group
from halo.hardware import current_device
from halo.trainers.parallelism.ep_layers import require_ep_config


def require_l2(norm_type, path: str) -> None:
    """Every distributed clip sums squared L2 shard norms across ranks, so any other norm would come back silently
    wrong."""
    if norm_type != 2:
        raise ValueError(
            f"{path} gradient clipping sums squared L2 norms across shards and supports norm_type=2 only, "
            f"got {norm_type}."
        )


def trainable_clip_params(parameters) -> list[nn.Parameter]:
    """``parameters`` may be a module or a one-shot iterable. Returns empty rather than short-circuit: the distributed
    clips issue collectives, so the caller answers with a zero norm."""
    if hasattr(parameters, "parameters"):
        parameters = parameters.parameters()
    return [p for p in parameters if p.requires_grad]


def is_clipping_enabled(max_norm) -> bool:
    """``max_grad_norm <= 0`` or unset disables clipping (HF's convention), where scaling by ``0 / norm`` would zero
    every gradient. transformers' infinite threshold at ``<= 0`` clips nothing either, so it skips the pass."""
    return bool(max_norm) and 0 < max_norm < math.inf


def local_grad_shards(params) -> list[torch.Tensor]:
    """``_foreach`` ops refuse DTensors and plain tensors together."""
    return [g.to_local() if isinstance(g, DTensor) else g for g in (p.grad for p in params) if g is not None]


def local_grad_norm_sq(shards: list[torch.Tensor], *, device, scale: float = 1.0) -> torch.Tensor:
    """This rank's summed squared L2 norms, 0-dim on ``device``, accumulated in fp32 rather than the shard's bf16. An
    empty list returns a zero, since every caller reduces the result across ranks. Optional ``scale`` multiplies the
    L2 norm in fp32 before squaring (for deferred power-of-two expert divisors without fp32 overflow)."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    norm = torch.linalg.vector_norm(torch.stack(norms))
    if scale != 1.0:
        norm = norm * scale
    return norm.pow(2).to(device)


def clip_coefficient(max_norm: float | torch.Tensor, total_norm: torch.Tensor) -> torch.Tensor:
    """``min(1, max_norm / total_norm)``, device-resident. ``nan_to_num`` before the clamp leaves gradients untouched
    on a NaN norm; the epsilon guards an all-zero step, as torch's own clip does."""
    return torch.nan_to_num(max_norm / (total_norm + 1e-6), nan=1.0).clamp(max=1.0)


def scale_shards_to_max_norm_(
    shards: list[torch.Tensor], max_norm: float | torch.Tensor, total_norm: torch.Tensor
) -> None:
    """Scale unconditionally, so no path pays a host sync to decide whether to clip; ``max_norm`` is taken as given for
    the same reason."""
    if shards:
        torch._foreach_mul_(shards, clip_coefficient(max_norm, total_norm))


def _same_process_group_ranks(group_a: dist.ProcessGroup | None, group_b: dist.ProcessGroup | None) -> bool:
    """True when both handles cover the exact same global ranks, so two scalar SUMs can share one collective."""
    if group_a is group_b:
        return True
    if not (dist.is_available() and dist.is_initialized()):
        return False
    if not isinstance(group_a, (dist.ProcessGroup, type(None))) or not isinstance(
        group_b, (dist.ProcessGroup, type(None))
    ):
        return False
    ranks_a = list(range(dist.get_world_size())) if group_a is None else dist.get_process_group_ranks(group_a)
    ranks_b = list(range(dist.get_world_size())) if group_b is None else dist.get_process_group_ranks(group_b)
    return ranks_a == ranks_b


def pp_clip_grad_norm(parameters, max_norm, norm_type=2) -> torch.Tensor:
    """For a stage whose every parameter is a DTensor, each sharded across exactly one stage's DP group, so the world
    sum of local squared norms is the global one."""
    require_l2(norm_type, "Pipeline-parallel")
    shards = local_grad_shards(trainable_clip_params(parameters))
    local = local_grad_norm_sq(shards, device=current_device())
    dist.all_reduce(local, op=dist.ReduceOp.SUM)
    total_norm = local.sqrt()
    if is_clipping_enabled(max_norm):
        scale_shards_to_max_norm_(shards, max_norm, total_norm)
    return total_norm


_BUCKET_NAMES = ("expert", "fsdp_full", "tp1d", "tp2d", "dp", "other")


class _NormTopologyCache(NamedTuple):
    model: nn.Module | None
    device_mesh: object
    fsdp_wrapped: bool
    ep_config: object
    dispatch_group: object
    pp_stage_group: object
    expert_ids_obj: frozenset[int] | None
    fsdp_group: dist.ProcessGroup | None
    coalesce_fsdp_ep: bool


class _GradBucketCache(NamedTuple):
    model: nn.Module | None
    device_mesh: object
    expert_ids_obj: frozenset[int]
    tp_sharded_plain_ids_obj: frozenset[int]
    params: tuple[nn.Parameter, ...]
    buckets: dict[str, tuple[tuple[nn.Parameter, ...], tuple[nn.Parameter, ...]]]


class _DeferOptimizerCache(NamedTuple):
    optimizer: object
    group_params: tuple[tuple[nn.Parameter, ...], ...]
    matched_clip_params: tuple[nn.Parameter, ...] | None


def _same_param_tuple(params: list[nn.Parameter], expected: tuple[nn.Parameter, ...]) -> bool:
    return len(params) == len(expected) and all(a is b for a, b in zip(params, expected, strict=True))


def _same_optim_groups(groups: list[dict], cached: tuple[tuple[nn.Parameter, ...], ...]) -> bool:
    if len(groups) != len(cached):
        return False
    return all(_same_param_tuple(group["params"], expected) for group, expected in zip(groups, cached, strict=True))


def _get_deferred_expert_divisor(trainer) -> int:
    marker = getattr(trainer, "_deferred_expert_divisor_step", None)
    state = getattr(trainer, "state", None)
    if marker is not None and state is not None and marker[0] is state and marker[1] == state.global_step:
        return marker[2]
    return 1


def _resolve_norm_topology(trainer) -> _NormTopologyCache:
    device_mesh = trainer._device_mesh
    fsdp_wrapped = bool(trainer._fsdp_wrapped)
    ep_cfg = trainer._ep_config
    dispatch_group = ep_cfg.dispatch_ep_group if ep_cfg is not None else None
    pp_stage_group = getattr(trainer, "_pp_stage_group", None)
    if device_mesh is not None or not fsdp_wrapped:
        return _NormTopologyCache(
            None, device_mesh, fsdp_wrapped, ep_cfg, dispatch_group, pp_stage_group, None, None, False
        )
    model = trainer._top_level_model()
    expert_ids = trainer._get_sharded_expert_param_ids()
    cache = getattr(trainer, "_norm_topology_cache", None)
    if (
        cache is not None
        and cache.model is model
        and cache.device_mesh is device_mesh
        and cache.fsdp_wrapped == fsdp_wrapped
        and cache.ep_config is ep_cfg
        and cache.dispatch_group is dispatch_group
        and cache.pp_stage_group is pp_stage_group
        and cache.expert_ids_obj is expert_ids
    ):
        return cache
    # Off the first non-expert DTensor *parameter*, which exists in identical order on every rank
    # (unlike the first non-None grad); without one, the stage group, never a cross-stage reduce.
    sharded = next(
        (p for p in model.parameters() if id(p) not in expert_ids and isinstance(p, DTensor)),
        None,
    )
    fsdp_group = pp_stage_group if sharded is None else trainer._fsdp_shard_group(sharded.device_mesh)
    coalesce = dispatch_group is not None and _same_process_group_ranks(fsdp_group, dispatch_group)
    cache = _NormTopologyCache(
        model, device_mesh, fsdp_wrapped, ep_cfg, dispatch_group, pp_stage_group, expert_ids, fsdp_group, coalesce
    )
    trainer._norm_topology_cache = cache
    return cache


def _bucket_grad_shards_uncached(trainer, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
    expert_ids = trainer._get_sharded_expert_param_ids()
    tp_sharded_plain_ids = trainer._tp_sharded_plain_param_ids()
    shards: dict[str, list[torch.Tensor]] = {name: [] for name in _BUCKET_NAMES}
    for param in params:
        grad = param.grad
        if grad is None:
            continue
        is_dtensor = isinstance(grad, DTensor)
        tp_disjoint = id(param) in tp_sharded_plain_ids
        if id(param) in expert_ids:
            bucket = "expert"
        elif is_dtensor and trainer._device_mesh is None:
            bucket = "fsdp_full"
        elif is_dtensor or tp_disjoint:
            bucket = trainer._sharded_grad_bucket(grad, tp_disjoint)
        else:
            bucket = "other"
        shards[bucket].append(grad._local_tensor if is_dtensor else grad)
    return shards


def _build_grad_bucket_cache(
    trainer,
    model: nn.Module | None,
    expert_ids: frozenset[int],
    tp_sharded_plain_ids: frozenset[int],
    params: list[nn.Parameter],
) -> _GradBucketCache:
    dt_buckets: dict[str, list[nn.Parameter]] = {name: [] for name in _BUCKET_NAMES}
    plain_buckets: dict[str, list[nn.Parameter]] = {name: [] for name in _BUCKET_NAMES}
    for param in params:
        is_dtensor = isinstance(param, DTensor)
        tp_disjoint = id(param) in tp_sharded_plain_ids
        if id(param) in expert_ids:
            bucket = "expert"
        elif is_dtensor and trainer._device_mesh is None:
            bucket = "fsdp_full"
        elif is_dtensor or tp_disjoint:
            bucket = trainer._sharded_grad_bucket(param, tp_disjoint)
        else:
            bucket = "other"
        (dt_buckets if is_dtensor else plain_buckets)[bucket].append(param)
    buckets = {name: (tuple(dt_buckets[name]), tuple(plain_buckets[name])) for name in _BUCKET_NAMES}
    return _GradBucketCache(model, trainer._device_mesh, expert_ids, tp_sharded_plain_ids, tuple(params), buckets)


def _extract_cached_buckets(
    trainer, cache: _GradBucketCache, params: list[nn.Parameter]
) -> dict[str, list[torch.Tensor]]:
    shards: dict[str, list[torch.Tensor]] = {}
    for name in _BUCKET_NAMES:
        dt_params, plain_params = cache.buckets[name]
        out: list[torch.Tensor] = []
        for p in dt_params:
            g = p.grad
            if g is not None:
                if type(g) is DTensor:
                    out.append(g._local_tensor)
                else:
                    return _bucket_grad_shards_uncached(trainer, params)
        for p in plain_params:
            g = p.grad
            if g is not None:
                if type(g) is torch.Tensor or not isinstance(g, DTensor):
                    out.append(g)
                else:
                    return _bucket_grad_shards_uncached(trainer, params)
        shards[name] = out
    return shards


def _bucket_grad_shards_cached(trainer, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
    model = trainer._top_level_model() if hasattr(trainer, "_top_level_model") else None
    expert_ids = trainer._get_sharded_expert_param_ids()
    tp_sharded_plain_ids = trainer._tp_sharded_plain_param_ids()
    cache = getattr(trainer, "_grad_bucket_cache", None)
    struct_match = (
        cache is not None
        and cache.model is model
        and cache.device_mesh is trainer._device_mesh
        and cache.expert_ids_obj is expert_ids
        and cache.tp_sharded_plain_ids_obj is tp_sharded_plain_ids
    )
    if struct_match and _same_param_tuple(params, cache.params):
        return _extract_cached_buckets(trainer, cache, params)
    if struct_match and len(params) < len(cache.params) and all(p.requires_grad for p in cache.params):
        # Transient custom subset: run uncached without evicting the warm full-model cache.
        return _bucket_grad_shards_uncached(trainer, params)
    cache = _build_grad_bucket_cache(trainer, model, expert_ids, tp_sharded_plain_ids, params)
    trainer._grad_bucket_cache = cache
    return _extract_cached_buckets(trainer, cache, params)


def _resolve_deferring_optimizer(trainer, params: list[nn.Parameter]):
    raw_optimizer = getattr(trainer, "optimizer", None)
    if getattr(raw_optimizer, "scaler", None) is not None:
        return None
    optimizer = getattr(raw_optimizer, "optimizer", raw_optimizer)  # accelerate's AcceleratedOptimizer wrapper
    if optimizer is None or not hasattr(optimizer, "defer_grad_scale"):
        return None
    groups = optimizer.param_groups
    cache = getattr(trainer, "_defer_optim_cache", None)
    if cache is not None and cache.optimizer is optimizer and _same_optim_groups(groups, cache.group_params):
        if cache.matched_clip_params is not None and _same_param_tuple(params, cache.matched_clip_params):
            return optimizer
        clipped = {id(p) for p in params if p.grad is not None}
        stepped = {id(p) for gp in cache.group_params for p in gp if p.grad is not None}
        return optimizer if clipped == stepped else None
    group_params = tuple(tuple(group["params"]) for group in groups)
    all_stepped_ids = {id(p) for gp in group_params for p in gp}
    all_clipped_ids = {id(p) for p in params}
    matched = tuple(params) if all_clipped_ids == all_stepped_ids else None
    trainer._defer_optim_cache = _DeferOptimizerCache(optimizer, group_params, matched)
    if matched is not None:
        return optimizer
    clipped = {id(p) for p in params if p.grad is not None}
    stepped = {id(p) for gp in group_params for p in gp if p.grad is not None}
    return optimizer if clipped == stepped else None


class GradientClippingMixin:
    def _install_ep_clip(self) -> None:
        """A model without EP layers here skipped EP patching and its experts would drift apart silently, so it raises
        at install, as does a missing EP config."""
        if not self._ep_layers():
            raise RuntimeError(
                "EP gradient clipping is being installed on a model with no EP-patched layers, so expert "
                "gradient synchronization will not work and experts on different ranks would silently "
                "diverge. Load the model with EP patching (via load_distributed_model), or drop "
                "expert_parallel_size for a dense model."
            )
        require_ep_config(self._ep_config)

        def sync(params: list) -> None:
            # Overlap bucketed router/replicated sync with non-other norm-sq only off TP:
            # EP+TP's _sync_tp_replicated_grads reads plain router grads immediately after.
            self._defer_router_sync_wait = not self.parallelism_config.is_tp_mode
            try:
                self._run_deferred_grad_sweep()
            finally:
                self._defer_router_sync_wait = False
            # EP+TP: TP-average replicated grads first, else norms / the shared expert drift across the TP axis.
            if self.parallelism_config.is_tp_mode:
                self._sync_tp_replicated_grads(self._non_expert_params(params))

        self.accelerator.clip_grad_norm_ = self._global_norm_clip("Expert-parallel", sync, defer_to_optimizer=True)
        self._custom_clip_installed = True

    def _install_tp_clip(self) -> None:
        """TP mixes DTensor params with plain replicated ones, which accelerate's ``torch._foreach_norm`` refuses
        together. Replicated grads are TP-averaged first, else the weights and the norm diverge across the TP group."""
        self.accelerator.clip_grad_norm_ = self._global_norm_clip(
            "Tensor-parallel", self._sync_tp_replicated_grads, defer_to_optimizer=True
        )
        self._custom_clip_installed = True

    def _install_qlora_clip(self) -> None:
        """Run the QLoRA DP average, a post-backward sweep, ahead of the norm, so every rank clips by the
        same coefficient instead of its own local one."""
        if getattr(self.args, "fp16", False) or getattr(self.accelerator, "scaler", None) is not None:
            base_clip = self.accelerator.clip_grad_norm_

            def qlora_clip_grad_norm_(parameters, max_norm, norm_type=2):
                self._sync_qlora_grads()
                return base_clip(parameters, max_norm, norm_type)

            self.accelerator.clip_grad_norm_ = qlora_clip_grad_norm_
        else:
            self.accelerator.clip_grad_norm_ = self._global_norm_clip(
                "QLoRA", lambda _params: self._sync_qlora_grads(), defer_to_optimizer=True
            )
        self._custom_clip_installed = True

    def _install_dp_clip(self) -> None:
        """Plain FSDP2, HSDP, CP-only FSDP2, single-GPU, and DDP: fp32 shard-local norm (one scalar reduce when
        FSDP2-wrapped) with deferred clip scaling into the optimizer when supported."""
        self.accelerator.clip_grad_norm_ = self._global_norm_clip(
            "Data-parallel", lambda _params: None, defer_to_optimizer=True
        )
        self._custom_clip_installed = True

    def _install_pp_clip(self) -> None:
        """Stage-DTensor pipeline-parallel clip with a single world scalar reduce and deferred optimizer scaling."""

        def pp_deferred_clip_grad_norm_(parameters, max_norm, norm_type=2) -> torch.Tensor:
            require_l2(norm_type, "Pipeline-parallel")
            params = trainable_clip_params(parameters)
            shards = local_grad_shards(params)
            device = getattr(params[0], "device", None) if params else None
            local = local_grad_norm_sq(shards, device=device or current_device())
            dist.all_reduce(local, op=dist.ReduceOp.SUM)
            total_norm = local.sqrt()
            if not is_clipping_enabled(max_norm):
                return total_norm
            deferred = self._grad_scale_deferring_optimizer(params)
            if deferred is not None:
                deferred.defer_grad_scale(clip_coefficient(float(max_norm), total_norm))
            else:
                scale_shards_to_max_norm_(shards, float(max_norm), total_norm)
            return total_norm

        pp_deferred_clip_grad_norm_.__wrapped__ = pp_clip_grad_norm  # type: ignore[attr-defined]
        self.accelerator.clip_grad_norm_ = pp_deferred_clip_grad_norm_
        self._custom_clip_installed = True

    def _global_norm_clip(self, path: str, sync: Callable[[list], None], *, defer_to_optimizer: bool):
        """A ``clip_grad_norm_`` that runs ``sync``, then clips to the global L2 norm; with ``defer_to_optimizer`` the
        coefficient goes to :meth:`_grad_scale_deferring_optimizer` instead of a pass over the grads."""

        def clip_grad_norm_(parameters, max_norm, norm_type=2) -> torch.Tensor:
            require_l2(norm_type, path)
            params = trainable_clip_params(parameters)
            # Structural, never grad-presence: the sync and the norm issue collectives.
            if not params:
                device = (
                    torch.device("cpu") if getattr(getattr(self, "args", None), "use_cpu", False) else current_device()
                )
                return torch.tensor(0.0, device=device)
            sync(params)
            try:
                global_norm = self._compute_global_grad_norm(params)
            finally:
                pending_sync = getattr(self, "_pending_router_sync", None)
                if pending_sync is not None:
                    self._pending_router_sync = None
                    pending_sync()
            # Device-resident: reading the norm back stalls the launch queue.
            if not is_clipping_enabled(max_norm):
                return global_norm
            deferred = self._grad_scale_deferring_optimizer(params) if defer_to_optimizer else None
            if deferred is not None:
                deferred.defer_grad_scale(clip_coefficient(float(max_norm), global_norm))
            else:
                scale_shards_to_max_norm_(local_grad_shards(params), float(max_norm), global_norm)
            return global_norm

        return clip_grad_norm_

    def _grad_scale_deferring_optimizer(self, params: list):
        """Only an optimizer exposing ``defer_grad_scale`` (AdamWBF16) whose parameters with gradients are exactly the
        clipped ones qualifies; any other set would leave a clipped parameter unclipped or scale one the clip did not
        select."""
        return _resolve_deferring_optimizer(self, params)

    def _compute_global_grad_norm(self, params: list[nn.Parameter]) -> torch.Tensor:
        """COLLECTIVE. Each bucket reduces over the group that tiles its shards once. Every reduce is gated on config,
        never on which grads exist; under PP each is stage-scoped and the chain sum adds the disjoint stages."""
        device = (getattr(params[0], "device", None) if params else None) or current_device()
        pending_sync = getattr(self, "_pending_router_sync", None)
        if pending_sync is not None:
            self._pending_router_sync = None
        try:
            expert_divisor = _get_deferred_expert_divisor(self)
            expert_scale = 1.0 / expert_divisor if expert_divisor > 1 else 1.0
            topo = _resolve_norm_topology(self)
            buckets = self._bucket_grad_shards(params)

            # Compute local norms for buckets disjoint from ``other`` while any async router all-reduce is in flight.
            tp_sq: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            fsdp_group: dist.ProcessGroup | None = topo.fsdp_group
            fsdp_norm_sq: torch.Tensor | None = None
            if self._device_mesh is not None:
                tp_sq = (
                    local_grad_norm_sq(buckets["tp1d"], device=device),
                    local_grad_norm_sq(buckets["tp2d"], device=device),
                    local_grad_norm_sq(buckets["dp"], device=device),
                )
            elif self._fsdp_wrapped:
                fsdp_norm_sq = local_grad_norm_sq(buckets["fsdp_full"], device=device)

            # The EP config holds the expert groups; a dense TP run has none and no expert bucket.
            ep_cfg = self._ep_config
            expert_norm_sq = (
                local_grad_norm_sq(buckets["expert"], device=device, scale=expert_scale)
                if ep_cfg is not None
                else None
            )

            # Finish async router/replicated reduce before reading ``other`` grads or launching norm collectives.
            if pending_sync is not None:
                finish_sync, pending_sync = pending_sync, None
                finish_sync()
        finally:
            if pending_sync is not None:
                pending_sync()

        total_norm_sq = local_grad_norm_sq(buckets["other"], device=device)
        if tp_sq is not None:
            total_norm_sq = total_norm_sq + self._reduce_shard_norm_buckets(*tp_sq)

        if ep_cfg is not None:
            assert expert_norm_sq is not None
            if ep_cfg.expert_tp_size > 1 and ep_cfg.expert_tp_group is not None:
                dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.expert_tp_group)
            dispatch_group = ep_cfg.dispatch_ep_group
            if fsdp_norm_sq is not None and topo.coalesce_fsdp_ep and dispatch_group is not None:
                # Same rank set (single-group EP, deferred-DP EP, PP+EP stage): coalesce both scalar SUMs into one.
                pair = torch.stack((fsdp_norm_sq, expert_norm_sq))
                dist.all_reduce(pair, op=dist.ReduceOp.SUM, group=dispatch_group)
                total_norm_sq = total_norm_sq + pair[0] + pair[1]
            else:
                if fsdp_norm_sq is not None:
                    dist.all_reduce(fsdp_norm_sq, op=dist.ReduceOp.SUM, group=fsdp_group)
                    total_norm_sq = total_norm_sq + fsdp_norm_sq
                if dispatch_group is not None:
                    dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=dispatch_group)
                total_norm_sq = total_norm_sq + expert_norm_sq
        elif fsdp_norm_sq is not None:
            dist.all_reduce(fsdp_norm_sq, op=dist.ReduceOp.SUM, group=fsdp_group)
            total_norm_sq = total_norm_sq + fsdp_norm_sq

        if self._pp_chain_group is not None:
            dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=self._pp_chain_group)
        return total_norm_sq.sqrt()

    def _bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
        """Every bucket is declared so an empty one still joins its reduce: ``expert`` (EP/ETP-distributed shards),
        ``fsdp_full`` (EP-only / EP+CP FSDP2, no device mesh), the TP buckets, ``other`` (replicated)."""
        return _bucket_grad_shards_cached(self, params)

    @staticmethod
    def _sharded_grad_bucket(grad: torch.Tensor, tp_disjoint: bool) -> str:
        """``"tp1d"`` (1D ``tp`` mesh, or a plain TP-disjoint slice under pure TP), ``"tp2d"`` (2D ``(dp, tp)`` mesh,
        or a hand-sliced sink FSDP-sharded over ``dp``), ``"dp"`` (a 1D ``dp`` shard replicated across TP);
        ``tp_disjoint`` separates the last two."""
        dims = mesh_dim_names(getattr(grad, "device_mesh", None))
        if MeshDim.TP in dims:
            return "tp2d" if len(dims) > 1 else "tp1d"
        if tp_disjoint:
            return "tp2d" if dims else "tp1d"
        return "dp"

    def _reduce_shard_norm_buckets(
        self, tp1d_sq: torch.Tensor, tp2d_sq: torch.Tensor, dp_sq: torch.Tensor
    ) -> torch.Tensor:
        """COLLECTIVE. Each bucket summed over the ranks that tile it, and their total: ``tp1d`` over TP, ``dp`` over
        DP, ``tp2d`` over the ``(dp, tp)`` plane, which is the pipeline stage since other stages hold other layers."""
        if (group := tp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp1d_sq, op=dist.ReduceOp.SUM, group=group)
        if (group := dp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp2d_sq, op=dist.ReduceOp.SUM, group=self._pp_stage_group)
            dist.all_reduce(dp_sq, op=dist.ReduceOp.SUM, group=group)
        return tp1d_sq + tp2d_sq + dp_sq

    @staticmethod
    def _fsdp_shard_group(mesh) -> dist.ProcessGroup:
        """The DP group of a 1D full-shard mesh, the ``dp_shard`` sub-group of a 2D HSDP mesh. Any other shape raises
        rather than fall back to the world group, which under PP spans every stage."""
        if mesh.ndim == 1:
            return mesh.get_group()
        dim_names = mesh_dim_names(mesh)
        if MeshDim.DP_SHARD in dim_names:
            return mesh[MeshDim.DP_SHARD].get_group()
        raise RuntimeError(
            f"Cannot pick an FSDP shard group from a {mesh.ndim}D mesh with dims {dim_names}: "
            f"expected a 1D full-shard mesh or a 2D HSDP mesh carrying {MeshDim.DP_SHARD!r}."
        )

    def _has_mixed_mesh_grads(self, model) -> bool:
        """Always ``False``: HF would send mixed DTensor/plain gradients to its own per-mesh norm, bypassing the
        EP/TP/QLoRA clips that carry the global norm and the grad sweeps."""
        return False
