"""Fine-grained per-layer adaptive gradient-checkpointing relaxation: chooses an exact subset of decoder layers to
uncheckpoint from one fully checkpointed step's per-layer activation and recompute-time measurements."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from halo.models.gradient_checkpointing_plan import PlanContext, StepMemory, plan_layers
from halo.models.introspection.unwrapping import base_transformers_model

# Safety multiplier applied on top of linear max_tokens / measured_tokens scaling for unpacked variable-length batches.
_UNPACKED_MILD_SAFETY = 1.15
_UNPACKED_WIDE_SAFETY = 1.25
_UNPACKED_MILD_RATIO_LIMIT = 1.35


@dataclass(frozen=True)
class AdaptiveLayerMemory:
    """World-reduced step and per-layer activation/timing readings from one fully checkpointed step."""

    step: StepMemory
    layer_extra_bytes: tuple[int, ...]
    layer_recompute_bytes: tuple[int, ...]
    layer_recompute_us: tuple[int, ...]
    measured_tokens: int
    max_tokens: int
    packed_rows: bool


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


def layer_fsdp_frozen_unsharded_bytes(model: torch.nn.Module) -> tuple[int, ...]:
    """Unsharded frozen base-layer bytes per decoder layer pinned through backward under lockstep FSDP2 frozen
    sharding (``_halo_lockstep_frozen_tracker``), or all zeros when that tracker is absent."""
    layers = plan_layers(model)
    if (
        getattr(model, "_halo_lockstep_frozen_tracker", None) is None
        and getattr(base_transformers_model(model), "_halo_lockstep_frozen_tracker", None) is None
    ):
        return (0,) * len(layers)
    totals: list[int] = []
    for layer in layers:
        layer_bytes = 0
        for sub in layer.modules():
            if sub is layer or not callable(getattr(sub, "_get_fsdp_state", None)):
                continue
            for param in sub.parameters(recurse=False):
                if not param.requires_grad and param.is_floating_point():
                    layer_bytes += param.numel() * param.element_size()
        totals.append(layer_bytes)
    return tuple(totals)


def scale_adaptive_memory(mem: AdaptiveLayerMemory) -> tuple[tuple[int, ...], int, int, int] | None:
    """Scale per-layer extra activation bytes and base peaks to worst-case token count.

    Returns ``(scaled_extra_bytes, scaled_head_peak, scaled_backward_peak, all_relaxed_reclaim)`` or ``None`` when
    worst-case tokens cannot be bounded.
    """
    if mem.packed_rows or (mem.max_tokens > 0 and mem.measured_tokens >= mem.max_tokens):
        return (
            mem.layer_extra_bytes,
            mem.step.head_phase_peak,
            mem.step.backward_peak,
            mem.step.layer_recompute_bytes,
        )
    if mem.measured_tokens <= 0 or mem.max_tokens <= 0:
        return None
    ratio = mem.max_tokens / mem.measured_tokens
    safety = _UNPACKED_MILD_SAFETY if ratio <= _UNPACKED_MILD_RATIO_LIMIT else _UNPACKED_WIDE_SAFETY
    eff = ratio * safety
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


def resolve_relaxed_layers(mem: AdaptiveLayerMemory, budget_bytes: int) -> tuple[frozenset[int], int]:
    """Deterministic greedy selection of decoder layer indices to uncheckpoint within ``budget_bytes``.

    Checks full relaxation first (which reclaims single-pass ``layer_recompute_bytes`` on fixed-length/packed runs),
    then ranks individual layers by measured recompute time per activation byte descending (breaking ties toward suffix
    layers so activations free earliest in backward).
    """
    num_layers = len(mem.layer_extra_bytes)
    if num_layers == 0 or budget_bytes <= 0:
        return frozenset(), mem.step.peak
    scaled = scale_adaptive_memory(mem)
    if scaled is None:
        return frozenset(), mem.step.peak
    scaled_extra, scaled_head, scaled_bwd, all_relaxed_reclaim = scaled

    all_layers = frozenset(range(num_layers))
    all_pred = _predict_peak_from_scaled(mem, scaled_extra, scaled_head, scaled_bwd, all_relaxed_reclaim, all_layers)
    if all_pred <= budget_bytes:
        return all_layers, all_pred

    # Only layers that actually executed recompute in the measured step (recompute_bytes > 0) are candidates.
    candidates = [i for i in range(num_layers) if mem.layer_recompute_bytes[i] > 0]
    candidates.sort(
        key=lambda i: (mem.layer_recompute_us[i] / max(scaled_extra[i], 1), i),
        reverse=True,
    )

    chosen: set[int] = set()
    best_pred = max(scaled_head, scaled_bwd, mem.step.peak)
    for idx in candidates:
        trial = frozenset(chosen | {idx})
        pred = _predict_peak_from_scaled(mem, scaled_extra, scaled_head, scaled_bwd, all_relaxed_reclaim, trial)
        if pred <= budget_bytes:
            chosen.add(idx)
            best_pred = pred
    return frozenset(chosen), best_pred


def apply_relaxed_layers(model: torch.nn.Module, relaxed: frozenset[int]) -> dict[int, bool]:
    """Disable ``gradient_checkpointing`` on layers in ``relaxed`` (without replacing their scoped checkpoint
    function) and return the original flags for restoration."""
    layers = plan_layers(model)
    saved: dict[int, bool] = {}
    for idx, layer in enumerate(layers):
        orig = bool(getattr(layer, "gradient_checkpointing", False))
        saved[idx] = orig
        if orig and idx in relaxed:
            layer.gradient_checkpointing = False
    return saved


def restore_checkpointing_flags(model: torch.nn.Module, saved: dict[int, bool]) -> None:
    """Restore each text decoder layer's original ``gradient_checkpointing`` flag."""
    if not saved:
        return
    for idx, layer in enumerate(plan_layers(model)):
        if idx in saved:
            layer.gradient_checkpointing = saved[idx]
