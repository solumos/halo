"""Fine-grained per-layer and per-subblock adaptive gradient-checkpointing relaxation: chooses an exact subset of
decoder layers and attention/MLP sub-blocks to uncheckpoint from one fully checkpointed step's measurements."""

from __future__ import annotations

import contextlib
import functools
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.utils._pytree as pytree

from halo.models.gradient_checkpointing_plan import (
    EP_BUDGET_FRACTION,
    PlanContext,
    StepMemory,
    plan_budget_bytes,
    plan_layers,
)
from halo.models.introspection.unwrapping import base_transformers_model

# Safety multiplier applied on top of linear max_tokens / measured_tokens scaling for unpacked variable-length batches.
_UNPACKED_MILD_SAFETY = 1.15
_UNPACKED_WIDE_SAFETY = 1.25
_UNPACKED_MILD_RATIO_LIMIT = 1.35
# Activation-aware EP budget reserves a fixed fraction/floor for CUDA runtime + DeepEP buffers plus a dynamic margin
# over the measured per-step activation/recompute swing, rather than penalizing static frozen weights by 25%.
_EP_ADAPTIVE_RESERVE_FRACTION = 0.08
_EP_ADAPTIVE_MIN_RESERVE_BYTES = 10 * (1 << 30)
_EP_ADAPTIVE_DYNAMIC_MARGIN = 0.35

_ATTN_SUBBLOCK_ATTRS = ("self_attn", "linear_attn")
_MLP_SUBBLOCK_ATTRS = ("mlp", "feed_forward", "block_sparse_moe")
_PARALLEL_MOE_ATTRS = ("moe", "experts")
SUBBLOCK_CKPT_OVERHEAD_US = 25
_GIB = 1 << 30

LayerRelaxMode = Literal["full_ckpt", "unckpt_attn", "unckpt_mlp", "full_unckpt"]

_adaptive_probe_lock = threading.Lock()
_adaptive_probe_depth = 0
_subblock_patch_lock = threading.Lock()
_subblock_call_tls = threading.local()


def is_adaptive_probe_active() -> bool:
    """Process-wide flag: True while :class:`AdaptiveStepProbe` is measuring a fully checkpointed step."""
    return _adaptive_probe_depth > 0


@contextlib.contextmanager
def adaptive_probe_active():
    """Mark an :class:`AdaptiveStepProbe` measurement step across main and autograd-engine threads."""
    global _adaptive_probe_depth
    with _adaptive_probe_lock:
        _adaptive_probe_depth += 1
    try:
        yield
    finally:
        with _adaptive_probe_lock:
            _adaptive_probe_depth -= 1


def is_subblock_checkpointed(layer: torch.nn.Module, role: Literal["attn", "mlp"]) -> bool:
    """True when ``layer`` runs uncheckpointed at the layer boundary while its ``role`` sub-block stays checkpointed."""
    mode = getattr(layer, "_halo_subblock_mode", None)
    if role == "mlp":
        return mode == "unckpt_attn"
    if role == "attn":
        return mode == "unckpt_mlp"
    return False


def find_layer_subblocks(layer: torch.nn.Module) -> tuple[torch.nn.Module, torch.nn.Module] | None:
    """Return ``(attn_mod, mlp_mod)`` for a standard two-subblock decoder layer, or ``None`` if ineligible."""
    if not callable(getattr(layer, "_gradient_checkpointing_func", None)):
        return None
    children = getattr(layer, "_modules", None)
    if not isinstance(children, dict):
        return None
    # Layers with a parallel MoE branch beside a dense MLP (e.g. Gemma 4) cannot split safely around ``mlp`` alone.
    for moe_attr in _PARALLEL_MOE_ATTRS:
        if isinstance(children.get(moe_attr), torch.nn.Module):
            return None
    attn_mod = None
    for attr in _ATTN_SUBBLOCK_ATTRS:
        cand = children.get(attr)
        if isinstance(cand, torch.nn.Module):
            attn_mod = cand
            break
    mlp_mod = None
    for attr in _MLP_SUBBLOCK_ATTRS:
        cand = children.get(attr)
        if isinstance(cand, torch.nn.Module):
            mlp_mod = cand
            break
    if attn_mod is None or mlp_mod is None or attn_mod is mlp_mod:
        return None
    return attn_mod, mlp_mod


def _run_checkpointed_subblock(
    ckpt_spec: tuple[torch.nn.Module, bool],
    orig_call: Callable,
    mod: torch.nn.Module,
    args: tuple,
    kwargs: dict,
):
    parent_layer, has_trainable = ckpt_spec
    ckpt_fn = getattr(parent_layer, "_gradient_checkpointing_func", None)
    if ckpt_fn is None:
        return orig_call(mod, *args, **kwargs)
    flat_leaves, in_spec = pytree.tree_flatten((args, kwargs))
    tensor_indices: list[int] = []
    flat_tensors: list[torch.Tensor] = []
    for idx, leaf in enumerate(flat_leaves):
        if isinstance(leaf, torch.Tensor):
            tensor_indices.append(idx)
            flat_tensors.append(leaf)
            flat_leaves[idx] = None
    # Reentrant checkpoint only attaches grad_fn when at least one input requires_grad; attach a zero-cost dummy
    # scalar when all tensor inputs are frozen (e.g. Layer 0 or frozen-attn LoRA) while this sub-block is trainable.
    need_dummy = has_trainable and not any(t.requires_grad for t in flat_tensors)
    if need_dummy:
        dev = (
            flat_tensors[0].device if flat_tensors else next((p.device for p in mod.parameters()), torch.device("cpu"))
        )
        flat_tensors.append(torch.zeros((), dtype=torch.float32, device=dev, requires_grad=True))
    out_meta_box: list[tuple] = []

    def _reconstruct_and_run(*tensors: torch.Tensor):
        real_tensors = tensors[:-1] if need_dummy else tensors
        leaves = list(flat_leaves)
        for pos, t in zip(tensor_indices, real_tensors, strict=True):
            leaves[pos] = t
        r_args, r_kwargs = pytree.tree_unflatten(leaves, in_spec)
        out = orig_call(mod, *r_args, **r_kwargs)
        if isinstance(out, torch.Tensor) or (
            isinstance(out, tuple) and all(x is None or isinstance(x, torch.Tensor) for x in out)
        ):
            return out
        out_leaves, out_spec = pytree.tree_flatten(out)
        out_tensor_pos: list[int] = []
        out_tensors: list[torch.Tensor] = []
        for pos, leaf in enumerate(out_leaves):
            if isinstance(leaf, torch.Tensor):
                out_tensor_pos.append(pos)
                out_tensors.append(leaf)
        if not out_meta_box:
            template = [None if isinstance(x, torch.Tensor) else x for x in out_leaves]
            out_meta_box.append((out_spec, template, out_tensor_pos))
        return tuple(out_tensors)

    res = ckpt_fn(_reconstruct_and_run, *flat_tensors)
    if out_meta_box:
        out_spec, template_leaves, out_tensor_pos = out_meta_box[0]
        rebuilt = list(template_leaves)
        for pos, t in zip(out_tensor_pos, res, strict=True):
            rebuilt[pos] = t
        return pytree.tree_unflatten(rebuilt, out_spec)
    return res


def ensure_subblock_call_patched(mod: torch.nn.Module) -> None:
    """Idempotently install a hook-free class-level ``__call__`` shim on ``type(mod)`` so sub-block probing and
    checkpointing leave ``_forward_hooks``, ``vars(mod)["forward"]``, and ``type(mod)`` completely untouched."""
    cls = type(mod)
    if getattr(cls.__call__, "_halo_subblock_wrapper", False):
        return
    with _subblock_patch_lock:
        if getattr(cls.__call__, "_halo_subblock_wrapper", False):
            return
        orig_call = cls.__call__

        @functools.wraps(orig_call)
        def _subblock_call(self, *args, **kwargs):
            probe = getattr(self, "_halo_subblock_probe", None)
            ckpt_spec = getattr(self, "_halo_subblock_ckpt", None)
            if probe is None and ckpt_spec is None:
                return orig_call(self, *args, **kwargs)
            active = getattr(_subblock_call_tls, "active", None)
            if active is None:
                active = set()
                _subblock_call_tls.active = active
            mod_id = id(self)
            if mod_id in active:
                return orig_call(self, *args, **kwargs)
            active.add(mod_id)
            try:
                if probe is not None:
                    return probe(orig_call, self, args, kwargs)
                if ckpt_spec is not None and self.training and torch.is_grad_enabled():
                    return _run_checkpointed_subblock(ckpt_spec, orig_call, self, args, kwargs)
                return orig_call(self, *args, **kwargs)
            finally:
                active.discard(mod_id)

        _subblock_call._halo_subblock_wrapper = True
        cls.__call__ = _subblock_call


def resolve_adaptive_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """Usable allocated-peak budget for per-layer adaptive relaxation.

    For ``ep_group_size <= 1``, delegates to :func:`plan_budget_bytes`. For EP runs (where static weights/banks can
    occupy >75% of HBM while dynamic activations remain modest), exempts ``static_base`` from the 25% EP haircut while
    keeping both a fixed runtime reserve and the 25% EP margin on the remaining dynamic headroom.
    """
    if step.peak <= 0 or total_device_bytes <= 0:
        return 0
    base = plan_budget_bytes(step, total_device_bytes, ep_group_size)
    if ep_group_size <= 1:
        return base
    dynamic_swing = max(
        step.layer_recompute_bytes,
        abs(step.backward_peak - step.head_phase_peak),
        max(0, step.peak - step.head_phase_peak),
    )
    reserve = max(_EP_ADAPTIVE_MIN_RESERVE_BYTES, int(total_device_bytes * _EP_ADAPTIVE_RESERVE_FRACTION)) + int(
        math.ceil(dynamic_swing * _EP_ADAPTIVE_DYNAMIC_MARGIN)
    )
    static_base = min(total_device_bytes, max(0, step.peak - dynamic_swing))
    usable_cap = min(
        total_device_bytes - reserve,
        static_base + int((total_device_bytes - static_base) * EP_BUDGET_FRACTION),
    )
    device_share = max(int(total_device_bytes * EP_BUDGET_FRACTION), usable_cap) - step.non_torch_bytes
    if device_share <= 0:
        return base
    # Deduct observed allocator cached overhead additively rather than scaling static_base by peak/reserved,
    # applying a 15% fragmentation cushion only to newly added relaxation headroom.
    cached_overhead = max(0, step.reserved_peak - step.peak)
    available = device_share - cached_overhead
    adaptive = max(0, available) if available <= step.peak else step.peak + int((available - step.peak) / 1.15)
    return max(base, adaptive)


@dataclass(frozen=True)
class AdaptiveLayerMemory:
    """World-reduced step, per-layer, and optional per-subblock activation/timing readings from one checkpointed step."""

    step: StepMemory
    layer_extra_bytes: tuple[int, ...]
    layer_recompute_bytes: tuple[int, ...]
    layer_recompute_us: tuple[int, ...]
    measured_tokens: int
    max_tokens: int
    packed_rows: bool
    unckpt_attn_extra_bytes: tuple[int, ...] = ()
    unckpt_attn_saved_us: tuple[int, ...] = ()
    unckpt_mlp_extra_bytes: tuple[int, ...] = ()
    unckpt_mlp_saved_us: tuple[int, ...] = ()


def can_adapt_checkpointing(ctx: PlanContext, *, max_tokens: int | None) -> bool:
    """Whether automatic per-layer checkpointing relaxation is safe and applicable for this run."""
    return (
        ctx.gradient_checkpointing
        and ctx.num_layers > 0
        and not ctx.every_n_layers_configured
        and not ctx.offload
        and ctx.pp_size <= 1
        and not ctx.torch_compile
        and not ctx.trains_on_generated_rollouts
        and not ctx.auto_find_batch_size
        and not ctx.multimodal_rows
        and (ctx.packed_rows or (max_tokens is not None and max_tokens > 0))
    )


def _subtree_fsdp_frozen_bytes(root: torch.nn.Module, *, skip_root: bool) -> int:
    total = 0
    for sub in root.modules():
        if (skip_root and sub is root) or not callable(getattr(sub, "_get_fsdp_state", None)):
            continue
        for param in sub.parameters(recurse=False):
            if not param.requires_grad and param.is_floating_point():
                total += param.numel() * param.element_size()
    return total


def _has_lockstep_frozen_tracker(model: torch.nn.Module) -> bool:
    return (
        getattr(model, "_lockstep_frozen_tracker", None) is not None
        or getattr(base_transformers_model(model), "_lockstep_frozen_tracker", None) is not None
    )


def layer_fsdp_frozen_unsharded_bytes(model: torch.nn.Module) -> tuple[int, ...]:
    """Unsharded frozen base-layer bytes per decoder layer pinned through backward under lockstep FSDP2 frozen
    sharding (``_lockstep_frozen_tracker``), or all zeros when that tracker is absent."""
    layers = plan_layers(model)
    if not _has_lockstep_frozen_tracker(model):
        return (0,) * len(layers)
    return tuple(_subtree_fsdp_frozen_bytes(layer, skip_root=True) for layer in layers)


def layer_subblock_fsdp_frozen_unsharded_bytes(model: torch.nn.Module) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Per-layer ``(attn_frozen_bytes, mlp_frozen_bytes)`` pinned through backward under lockstep FSDP2 frozen
    sharding, or pairs of all zeros when that tracker is absent."""
    layers = plan_layers(model)
    if not _has_lockstep_frozen_tracker(model):
        zeros = (0,) * len(layers)
        return zeros, zeros
    attn_totals: list[int] = []
    mlp_totals: list[int] = []
    for layer in layers:
        pair = find_layer_subblocks(layer)
        if pair is None:
            attn_totals.append(0)
            mlp_totals.append(0)
        else:
            attn_mod, mlp_mod = pair
            attn_totals.append(_subtree_fsdp_frozen_bytes(attn_mod, skip_root=False))
            mlp_totals.append(_subtree_fsdp_frozen_bytes(mlp_mod, skip_root=False))
    return tuple(attn_totals), tuple(mlp_totals)


def _scale_extra_factor(mem: AdaptiveLayerMemory) -> float | None:
    if mem.packed_rows or (mem.max_tokens > 0 and mem.measured_tokens >= mem.max_tokens):
        return 1.0
    if mem.measured_tokens <= 0 or mem.max_tokens <= 0:
        return None
    ratio = mem.max_tokens / mem.measured_tokens
    safety = _UNPACKED_MILD_SAFETY if ratio <= _UNPACKED_MILD_RATIO_LIMIT else _UNPACKED_WIDE_SAFETY
    return ratio * safety


def scale_adaptive_memory(mem: AdaptiveLayerMemory) -> tuple[tuple[int, ...], int, int, int] | None:
    """Scale per-layer extra activation bytes and base peaks to worst-case token count.

    Returns ``(scaled_extra_bytes, scaled_head_peak, scaled_backward_peak, all_relaxed_reclaim)`` or ``None`` when
    worst-case tokens cannot be bounded.
    """
    eff = _scale_extra_factor(mem)
    if eff is None:
        return None
    if eff == 1.0:
        return (
            mem.layer_extra_bytes,
            mem.step.head_phase_peak,
            mem.step.backward_peak,
            mem.step.layer_recompute_bytes,
        )
    num_layers = len(mem.layer_extra_bytes)
    scaled_extra = tuple(int(math.ceil(b * eff)) for b in mem.layer_extra_bytes)
    # Scale both single-layer recompute and all L saved checkpoint boundaries + head/logits headroom conservatively.
    boundary_bytes = num_layers * mem.step.layer_input_bytes
    base_growth = int(math.ceil((eff - 1.0) * (mem.step.layer_recompute_bytes + boundary_bytes)))
    # On unpacked variable-length runs (eff > 1), never subtract recompute below the scaled base growth.
    return scaled_extra, mem.step.head_phase_peak + base_growth, mem.step.backward_peak + base_growth, 0


def _predict_peak_from_scaled(
    mem: AdaptiveLayerMemory,
    scaled_extra: tuple[int, ...],
    scaled_head: int,
    scaled_bwd: int,
    all_relaxed_reclaim: int,
    relaxed: frozenset[int],
) -> int:
    num_layers = len(scaled_extra)
    extra = sum(scaled_extra[i] for i in relaxed)
    all_relaxed = num_layers > 0 and len(relaxed) == num_layers
    head_phase = scaled_head + extra
    backward = scaled_bwd + extra - (all_relaxed_reclaim if all_relaxed else 0)
    return max(head_phase, backward, mem.step.peak)


def predict_adaptive_peak(mem: AdaptiveLayerMemory, relaxed: frozenset[int]) -> int | None:
    """Predicted allocated peak in bytes when ``relaxed`` layers stop checkpointing, or ``None`` if unpriceable."""
    scaled = scale_adaptive_memory(mem)
    if scaled is None:
        return None
    return _predict_peak_from_scaled(mem, *scaled, relaxed)


def _layer_upper_hull(options: list[tuple[int, int, LayerRelaxMode]]) -> list[tuple[int, int, LayerRelaxMode]]:
    """Build the strictly concave upper convex hull of ``(cost_bytes, saved_us, mode)`` options anchored at
    ``(0, 0, "full_ckpt")``."""
    # Prefer higher saved_us at identical cost, breaking ties in favor of full_unckpt over sub-block splits.
    mode_rank = {"full_ckpt": 0, "unckpt_attn": 1, "unckpt_mlp": 1, "full_unckpt": 2}
    non_base = [opt for opt in options if opt[2] != "full_ckpt" and opt[1] > 0]
    ordered = sorted(non_base, key=lambda o: (o[0], -o[1], -mode_rank[o[2]]))
    pareto: list[tuple[int, int, LayerRelaxMode]] = [(0, 0, "full_ckpt")]
    for cost, us, mode in ordered:
        if cost == pareto[-1][0] and pareto[-1][2] != "full_ckpt":
            continue
        if us <= pareto[-1][1]:
            continue
        pareto.append((cost, us, mode))
    hull: list[tuple[int, int, LayerRelaxMode]] = []
    for cand in pareto:
        while len(hull) >= 2:
            c0, u0, _ = hull[-2]
            c1, u1, _ = hull[-1]
            c2, u2, _ = cand
            # Drop hull[-1] whenever slope(p1 -> cand) >= slope(p0 -> p1) so incremental slopes strictly decrease.
            if (u2 - u1) * (c1 - c0) >= (u1 - u0) * (c2 - c1):
                hull.pop()
            else:
                break
        hull.append(cand)
    return hull


def resolve_adaptive_plan(
    mem: AdaptiveLayerMemory,
    budget_bytes: int,
    *,
    min_roi_us_per_gib: float = 0.0,
    max_relax_bytes: int | None = None,
) -> tuple[dict[int, LayerRelaxMode], int]:
    """Deterministic incremental convex-hull MCKP selection of per-layer relaxation modes within ``budget_bytes``.

    Returns ``(plan, predicted_peak_bytes)`` where ``plan`` maps each relaxed layer index to ``"unckpt_attn"``,
    ``"unckpt_mlp"``, or ``"full_unckpt"`` (omitting ``"full_ckpt"`` layers). When ``min_roi_us_per_gib > 0``, no
    transition whose incremental gain falls below that floor is taken; when ``max_relax_bytes`` is set, total added
    activation bytes are capped to preserve headroom for competing caches (e.g. persistent frozen-bank pinning).
    """
    num_layers = len(mem.layer_extra_bytes)
    if num_layers == 0 or budget_bytes <= 0:
        return {}, mem.step.peak
    eff = _scale_extra_factor(mem)
    scaled = scale_adaptive_memory(mem)
    if eff is None or scaled is None:
        return {}, mem.step.peak
    scaled_extra, scaled_head, scaled_bwd, all_relaxed_reclaim = scaled

    all_layers = frozenset(range(num_layers))
    if min_roi_us_per_gib <= 0.0 and max_relax_bytes is None:
        all_pred = _predict_peak_from_scaled(
            mem, scaled_extra, scaled_head, scaled_bwd, all_relaxed_reclaim, all_layers
        )
        if all_pred <= budget_bytes:
            return dict.fromkeys(range(num_layers), "full_unckpt"), all_pred

    base_peak = max(scaled_head, scaled_bwd, mem.step.peak)
    if base_peak > budget_bytes:
        return {}, base_peak
    extra_limit = budget_bytes - base_peak
    if max_relax_bytes is not None:
        extra_limit = min(extra_limit, max(0, max_relax_bytes))
    if extra_limit <= 0:
        return {}, base_peak

    has_attn = len(mem.unckpt_attn_extra_bytes) == num_layers and len(mem.unckpt_attn_saved_us) == num_layers
    has_mlp = len(mem.unckpt_mlp_extra_bytes) == num_layers and len(mem.unckpt_mlp_saved_us) == num_layers
    scaled_attn = tuple(int(math.ceil(b * eff)) for b in mem.unckpt_attn_extra_bytes) if has_attn else ()
    scaled_mlp = tuple(int(math.ceil(b * eff)) for b in mem.unckpt_mlp_extra_bytes) if has_mlp else ()

    # Per-layer candidate tables and concave upper hulls.
    layer_subblocks: dict[int, list[tuple[int, int, LayerRelaxMode]]] = {}
    segments: list[tuple[float, int, int, int, int, LayerRelaxMode]] = []
    min_slope_per_byte = min_roi_us_per_gib / _GIB if min_roi_us_per_gib > 0.0 else 0.0

    for idx in range(num_layers):
        if mem.layer_recompute_bytes[idx] <= 0:
            continue
        options: list[tuple[int, int, LayerRelaxMode]] = [(0, 0, "full_ckpt")]
        if mem.layer_recompute_us[idx] > 0:
            options.append((scaled_extra[idx], mem.layer_recompute_us[idx], "full_unckpt"))
        subs: list[tuple[int, int, LayerRelaxMode]] = []
        if has_attn and scaled_attn[idx] > 0 and mem.unckpt_attn_saved_us[idx] > 0:
            opt = (scaled_attn[idx], mem.unckpt_attn_saved_us[idx], "unckpt_attn")
            options.append(opt)
            subs.append(opt)
        if has_mlp and scaled_mlp[idx] > 0 and mem.unckpt_mlp_saved_us[idx] > 0:
            opt = (scaled_mlp[idx], mem.unckpt_mlp_saved_us[idx], "unckpt_mlp")
            options.append(opt)
            subs.append(opt)
        if subs:
            layer_subblocks[idx] = subs
        hull = _layer_upper_hull(options)
        for seg_idx in range(1, len(hull)):
            c_prev, u_prev, _ = hull[seg_idx - 1]
            c_cur, u_cur, mode = hull[seg_idx]
            dc = c_cur - c_prev
            du = u_cur - u_prev
            slope = du / max(dc, 1)
            if slope < min_slope_per_byte:
                continue
            segments.append((slope, idx, seg_idx, dc, du, mode))

    # Break ties toward suffix layers so uncheckpointed activations free earliest in backward.
    segments.sort(key=lambda item: (item[0], item[1]), reverse=True)

    cur_seg = [0] * num_layers
    plan: dict[int, LayerRelaxMode] = {}
    used_extra = 0
    for _slope, idx, seg_idx, dc, _du, mode in segments:
        if cur_seg[idx] != seg_idx - 1:
            continue
        if used_extra + dc <= extra_limit:
            used_extra += dc
            cur_seg[idx] = seg_idx
            plan[idx] = mode

    # Pack any leftover headroom with sub-block modes that were pruned from the upper hull by a larger full_unckpt
    # that did not fit the remaining budget.
    if used_extra < extra_limit and layer_subblocks:
        leftover: list[tuple[float, int, int, LayerRelaxMode]] = []
        for idx, subs in layer_subblocks.items():
            if idx in plan:
                continue
            for cost, us, mode in subs:
                slope = us / max(cost, 1)
                if slope >= min_slope_per_byte and cost <= extra_limit - used_extra:
                    leftover.append((slope, idx, cost, mode))
        leftover.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _slope, idx, cost, mode in leftover:
            if idx in plan:
                continue
            if used_extra + cost <= extra_limit:
                used_extra += cost
                plan[idx] = mode

    all_full = len(plan) == num_layers and all(m == "full_unckpt" for m in plan.values())
    pred_head = scaled_head + used_extra
    pred_bwd = scaled_bwd + used_extra - (all_relaxed_reclaim if all_full else 0)
    return plan, max(pred_head, pred_bwd, mem.step.peak)


def resolve_relaxed_layers(mem: AdaptiveLayerMemory, budget_bytes: int) -> tuple[frozenset[int], int]:
    """Deterministic greedy selection of full decoder layer indices to uncheckpoint within ``budget_bytes``."""
    full_only_mem = AdaptiveLayerMemory(
        step=mem.step,
        layer_extra_bytes=mem.layer_extra_bytes,
        layer_recompute_bytes=mem.layer_recompute_bytes,
        layer_recompute_us=mem.layer_recompute_us,
        measured_tokens=mem.measured_tokens,
        max_tokens=mem.max_tokens,
        packed_rows=mem.packed_rows,
    )
    plan, pred = resolve_adaptive_plan(full_only_mem, budget_bytes)
    return frozenset(idx for idx, mode in plan.items() if mode == "full_unckpt"), pred


def apply_adaptive_plan(model: torch.nn.Module, plan: dict[int, LayerRelaxMode]) -> dict[int, bool]:
    """Apply a per-layer full/sub-block relaxation plan without modifying layer checkpoint functions or hooks,
    returning original per-layer ``gradient_checkpointing`` flags for :func:`restore_adaptive_plan`."""
    layers = plan_layers(model)
    saved: dict[int, bool] = {}
    for idx, layer in enumerate(layers):
        orig = bool(getattr(layer, "gradient_checkpointing", False))
        saved[idx] = orig
        mode = plan.get(idx, "full_ckpt")
        if not orig or mode == "full_ckpt":
            continue
        if mode == "full_unckpt":
            layer.gradient_checkpointing = False
            continue
        pair = find_layer_subblocks(layer)
        if pair is None:
            continue
        attn_mod, mlp_mod = pair
        ckpt_target = mlp_mod if mode == "unckpt_attn" else attn_mod
        ensure_subblock_call_patched(ckpt_target)
        has_trainable = any(p.requires_grad for p in ckpt_target.parameters())
        ckpt_target._halo_subblock_ckpt = (layer, has_trainable)
        layer._halo_subblock_mode = mode
        layer.gradient_checkpointing = False
    return saved


def restore_adaptive_plan(model: torch.nn.Module, saved: dict[int, bool]) -> None:
    """Restore each text decoder layer's original ``gradient_checkpointing`` flag and clear sub-block checkpoint state."""
    if not saved:
        return
    for idx, layer in enumerate(plan_layers(model)):
        if idx not in saved:
            continue
        layer.gradient_checkpointing = saved[idx]
        if hasattr(layer, "_halo_subblock_mode"):
            delattr(layer, "_halo_subblock_mode")
        pair = find_layer_subblocks(layer)
        if pair is not None:
            for sub in pair:
                if hasattr(sub, "_halo_subblock_ckpt"):
                    delattr(sub, "_halo_subblock_ckpt")


def apply_relaxed_layers(model: torch.nn.Module, relaxed: frozenset[int]) -> dict[int, bool]:
    """Disable ``gradient_checkpointing`` on layers in ``relaxed`` (without replacing their scoped checkpoint
    function) and return the original flags for restoration."""
    return apply_adaptive_plan(model, dict.fromkeys(relaxed, "full_unckpt"))


def restore_checkpointing_flags(model: torch.nn.Module, saved: dict[int, bool]) -> None:
    """Restore each text decoder layer's original ``gradient_checkpointing`` flag."""
    restore_adaptive_plan(model, saved)
