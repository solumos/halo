"""Automatic per-layer and per-subblock adaptive gradient-checkpointing relaxation: measures step 2 fully checkpointed
with Pass-1 replay and frozen-bank caches paused, agrees an exact relaxation plan across all ranks, applies it from
step 3 onward, and restores original state on exit."""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from dataclasses import replace

import pyarrow.compute as pc
import torch
import torch.utils._pytree as pytree
import torch.utils.checkpoint
from transformers import TrainerCallback

from halo.callbacks.gradient_checkpointing_plan import (
    CUDA_MEMORY,
    MEASURE_STEP,
    RESERVED_RATIO_SCALE,
    GradientCheckpointingPlanCallback,
    MemoryReader,
    build_plan_context,
)
from halo.data.collators.fixed_shape import FixedShapeCollator
from halo.data.collators.packing import DataCollatorWithPacking
from halo.data.collators.smpo import DataCollatorForVLMSMPO
from halo.data.collators.vlm import PreprocessedVLMDataCollator, VLMDataCollator
from halo.data.collators.vlm_preference import DataCollatorForVLMPreference
from halo.env import uses_adaptive_checkpointing
from halo.hardware import pause_recompute_replay
from halo.kernels.lowp.frozen_bank import (
    clear_persistent_skip_replay_reserve,
    pause_frozen_bank_caches,
    reset_persistent_bank_budget_for_replan,
)
from halo.models.adaptive_checkpointing import (
    SUBBLOCK_CKPT_OVERHEAD_US,
    AdaptiveLayerMemory,
    LayerRelaxMode,
    adaptive_probe_active,
    apply_adaptive_plan,
    can_adapt_checkpointing,
    ensure_subblock_call_patched,
    find_layer_subblocks,
    layer_fsdp_frozen_unsharded_bytes,
    layer_subblock_fsdp_frozen_unsharded_bytes,
    resolve_adaptive_budget_bytes,
    resolve_adaptive_plan,
    restore_adaptive_plan,
    scale_adaptive_memory,
)
from halo.models.attention.backend_setup import reset_recompute_replay_watermark
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import PlanContext, StepMemory, plan_layers
from halo.runtime.consensus import rank_max, rank_min, reject_divergent_settings
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Only true packed collators produce fixed-length rows matching max_length; DataCollatorWithFlattening is unpacked.
_PACKED_COLLATORS = (DataCollatorWithPacking,)
_VLM_COLLATORS = (VLMDataCollator, PreprocessedVLMDataCollator, DataCollatorForVLMPreference, DataCollatorForVLMSMPO)
# On EP models whose dequantized frozen expert banks exceed device HBM, only take relaxations beating persistent bank
# pinning's ~2.5-3.5 ms/GiB ROI (e.g. attention sub-blocks at 13-19 ms/GiB) and reserve 35% of spare budget for banks.
_FROZEN_BANK_MIN_ROI_US_PER_GIB = 4_000.0
_FROZEN_BANK_MAX_RELAX_FRACTION = 0.65


def _tensor_tokens(arg: object) -> int:
    if isinstance(arg, torch.Tensor) and arg.ndim >= 2 and arg.shape[-1] > 0:
        return int(arg.numel() // arg.shape[-1])
    return 0


def _unique_tensor_storage_bytes(args: tuple, kwargs: dict) -> int:
    seen: set[int] = set()
    total = 0
    for leaf in pytree.tree_leaves((args, kwargs)):
        if isinstance(leaf, torch.Tensor) and leaf.numel() > 0:
            storage = leaf.untyped_storage()
            ptr = storage.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += storage.nbytes()
    return total


class AdaptiveStepProbe:
    """Measure one fully checkpointed step's per-layer and per-subblock activation footprint and recompute time with
    Pass-1 replay and frozen-bank caches paused so readings reflect true uncheckpointed costs."""

    def __init__(
        self,
        model,
        reader: MemoryReader,
        *,
        max_tokens: int,
        packed_rows: bool,
        measure_subblocks: bool = True,
    ) -> None:
        self._reader = reader
        self._max_tokens = max_tokens
        self._packed_rows = packed_rows
        self._use_cuda_events = reader is CUDA_MEMORY and torch.cuda.is_available()
        self._layers = plan_layers(model)
        num_layers = len(self._layers)
        self._frozen_extra_bytes = layer_fsdp_frozen_unsharded_bytes(model)
        self._attn_frozen_bytes, self._mlp_frozen_bytes = (
            layer_subblock_fsdp_frozen_unsharded_bytes(model)
            if measure_subblocks
            else ((0,) * num_layers, (0,) * num_layers)
        )
        self._subblocks = (
            [find_layer_subblocks(layer) for layer in self._layers] if measure_subblocks else [None] * num_layers
        )
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._in_backward_recompute = False
        self._any_recompute = False
        self._measured_tokens = 0
        self._max_single_recompute_bytes = 0
        self._layer_input_bytes = [0] * num_layers
        self._layer_recompute_bytes = [0] * num_layers
        self._layer_recompute_us = [0] * num_layers
        self._sub_input_bytes = [[0, 0] for _ in range(num_layers)]
        self._sub_recompute_bytes = [[0, 0] for _ in range(num_layers)]
        self._sub_recompute_us = [[0, 0] for _ in range(num_layers)]
        self._micro_recompute_bytes: dict[int, int] = {}
        self._micro_recompute_us: dict[int, int] = {}
        self._micro_sub_bytes: dict[tuple[int, int], int] = {}
        self._micro_sub_us: dict[tuple[int, int], int] = {}
        self._micro_events: list[tuple[int, torch.cuda.Event, torch.cuda.Event]] = []
        self._all_micro_events: list[list[tuple[int, torch.cuda.Event, torch.cuda.Event]]] = []
        self._micro_sub_events: list[tuple[int, int, torch.cuda.Event, torch.cuda.Event]] = []
        self._all_micro_sub_events: list[list[tuple[int, int, torch.cuda.Event, torch.cuda.Event]]] = []

        self._checkpoint_funcs: dict[int, Callable] = {}
        self._probed_subblocks: list[torch.nn.Module] = []
        self._replay_pause = None
        self._bank_pause = None
        self._probe_scope = None
        self._early_stop = None
        try:
            for idx, layer in enumerate(self._layers):
                ckpt = layer._gradient_checkpointing_func
                self._checkpoint_funcs[idx] = ckpt
                layer._gradient_checkpointing_func = self._measuring(idx, ckpt)
                pair = self._subblocks[idx]
                if pair is not None:
                    for role_idx, sub in enumerate(pair):
                        ensure_subblock_call_patched(sub)
                        sub._halo_subblock_probe = self._build_subblock_probe(idx, role_idx)
                        self._probed_subblocks.append(sub)

            self._replay_pause = pause_recompute_replay()
            self._replay_pause.__enter__()
            self._bank_pause = pause_frozen_bank_caches()
            self._bank_pause.__enter__()
            self._probe_scope = adaptive_probe_active()
            self._probe_scope.__enter__()
            self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
            self._early_stop.__enter__()
            reader.reset_peak()
        except BaseException:
            self.close(collect=False)
            raise

    def mark_backward_end(self) -> None:
        """Record the forward/backward peak before the optimizer step allocates its own buffers."""
        self._backward_peak = self._reader.peak()

    def _flush_microstep(self) -> None:
        for idx, nbytes in self._micro_recompute_bytes.items():
            if nbytes > self._layer_recompute_bytes[idx]:
                self._layer_recompute_bytes[idx] = nbytes
        for idx, us in self._micro_recompute_us.items():
            if us > self._layer_recompute_us[idx]:
                self._layer_recompute_us[idx] = us
        for (idx, role_idx), nbytes in self._micro_sub_bytes.items():
            if nbytes > self._sub_recompute_bytes[idx][role_idx]:
                self._sub_recompute_bytes[idx][role_idx] = nbytes
        for (idx, role_idx), us in self._micro_sub_us.items():
            if us > self._sub_recompute_us[idx][role_idx]:
                self._sub_recompute_us[idx][role_idx] = us
        if self._micro_events:
            self._all_micro_events.append(self._micro_events)
            self._micro_events = []
        if self._micro_sub_events:
            self._all_micro_sub_events.append(self._micro_sub_events)
            self._micro_sub_events = []
        self._micro_recompute_bytes.clear()
        self._micro_recompute_us.clear()
        self._micro_sub_bytes.clear()
        self._micro_sub_us.clear()

    def close(self, *, collect: bool = True) -> AdaptiveLayerMemory | None:
        """Restore checkpoint functions, sub-block probes, and caches, returning measured readings when ``collect=True``."""
        try:
            for sub in self._probed_subblocks:
                if hasattr(sub, "_halo_subblock_probe"):
                    delattr(sub, "_halo_subblock_probe")
            self._probed_subblocks.clear()
        finally:
            try:
                for idx, ckpt in self._checkpoint_funcs.items():
                    self._layers[idx]._gradient_checkpointing_func = ckpt
                self._checkpoint_funcs.clear()
            finally:
                try:
                    if self._early_stop is not None:
                        self._early_stop.__exit__(None, None, None)
                        self._early_stop = None
                finally:
                    try:
                        if self._probe_scope is not None:
                            self._probe_scope.__exit__(None, None, None)
                            self._probe_scope = None
                    finally:
                        try:
                            if self._bank_pause is not None:
                                self._bank_pause.__exit__(None, None, None)
                                self._bank_pause = None
                        finally:
                            if self._replay_pause is not None:
                                self._replay_pause.__exit__(None, None, None)
                                self._replay_pause = None

        self._flush_microstep()
        if not collect or not self._any_recompute:
            self._all_micro_events.clear()
            self._all_micro_sub_events.clear()
            return None

        if self._use_cuda_events and self._all_micro_events:
            self._all_micro_events[-1][-1][2].synchronize()
            for micro_list in self._all_micro_events:
                micro_us: dict[int, int] = {}
                for idx, ev_start, ev_end in micro_list:
                    elapsed_us = max(1, int(ev_start.elapsed_time(ev_end) * 1000.0))
                    micro_us[idx] = micro_us.get(idx, 0) + elapsed_us
                for idx, us in micro_us.items():
                    if us > self._layer_recompute_us[idx]:
                        self._layer_recompute_us[idx] = us
            for micro_sub_list in self._all_micro_sub_events:
                micro_sub_us: dict[tuple[int, int], int] = {}
                for idx, role_idx, ev_start, ev_end in micro_sub_list:
                    elapsed_us = max(1, int(ev_start.elapsed_time(ev_end) * 1000.0))
                    key = (idx, role_idx)
                    micro_sub_us[key] = micro_sub_us.get(key, 0) + elapsed_us
                for (idx, role_idx), us in micro_sub_us.items():
                    if us > self._sub_recompute_us[idx][role_idx]:
                        self._sub_recompute_us[idx][role_idx] = us
        self._all_micro_events.clear()
        self._all_micro_sub_events.clear()

        peak = self._reader.peak()
        nonzero_inputs = [b for b in self._layer_input_bytes if b > 0]
        min_input = min(nonzero_inputs) if nonzero_inputs else 0
        # Add FSDP2 lockstep-sharded frozen base-layer bytes per layer (unsharded & pinned through backward once
        # uncheckpointed) so LoRA/QLoRA runs with shard_frozen=True price their true extra footprint.
        layer_extra = tuple(
            max(0, rec - inp) + frozen
            for rec, inp, frozen in zip(
                self._layer_recompute_bytes, self._layer_input_bytes, self._frozen_extra_bytes, strict=True
            )
        )
        unckpt_attn_extra: list[int] = []
        unckpt_attn_us: list[int] = []
        unckpt_mlp_extra: list[int] = []
        unckpt_mlp_us: list[int] = []
        for idx in range(len(self._layers)):
            layer_rec = self._layer_recompute_bytes[idx]
            layer_inp = self._layer_input_bytes[idx]
            layer_us = self._layer_recompute_us[idx]
            layer_frz = self._frozen_extra_bytes[idx]
            attn_rec, mlp_rec = self._sub_recompute_bytes[idx]
            attn_us, mlp_us = self._sub_recompute_us[idx]
            attn_inp, mlp_inp = self._sub_input_bytes[idx]
            attn_frz = self._attn_frozen_bytes[idx]
            mlp_frz = self._mlp_frozen_bytes[idx]
            if self._subblocks[idx] is None or layer_rec <= 0 or attn_us <= 0 or mlp_us <= 0:
                unckpt_attn_extra.append(0)
                unckpt_attn_us.append(0)
                unckpt_mlp_extra.append(0)
                unckpt_mlp_us.append(0)
                continue
            # Include layer-level norms/residuals and the checkpointed sibling's saved input boundary so sub-block
            # memory cost never underestimates true forward-to-backward retention.
            ua_extra = max(
                attn_rec + attn_frz,
                max(0, layer_rec - mlp_rec - layer_inp) + mlp_inp + max(0, layer_frz - mlp_frz),
            )
            um_extra = max(
                mlp_rec + mlp_frz,
                max(0, layer_rec - attn_rec - layer_inp) + attn_inp + max(0, layer_frz - attn_frz),
            )
            ua_us = max(0, min(layer_us, max(attn_us, layer_us - mlp_us)) - SUBBLOCK_CKPT_OVERHEAD_US)
            um_us = max(0, min(layer_us, max(mlp_us, layer_us - attn_us)) - SUBBLOCK_CKPT_OVERHEAD_US)
            unckpt_attn_extra.append(ua_extra)
            unckpt_attn_us.append(ua_us)
            unckpt_mlp_extra.append(um_extra)
            unckpt_mlp_us.append(um_us)

        step = StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=self._max_single_recompute_bytes,
            layer_input_bytes=min_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
        )
        return AdaptiveLayerMemory(
            step=step,
            layer_extra_bytes=layer_extra,
            layer_recompute_bytes=tuple(self._layer_recompute_bytes),
            layer_recompute_us=tuple(self._layer_recompute_us),
            measured_tokens=self._measured_tokens,
            max_tokens=self._max_tokens,
            packed_rows=self._packed_rows,
            unckpt_attn_extra_bytes=tuple(unckpt_attn_extra),
            unckpt_attn_saved_us=tuple(unckpt_attn_us),
            unckpt_mlp_extra_bytes=tuple(unckpt_mlp_extra),
            unckpt_mlp_saved_us=tuple(unckpt_mlp_us),
        )

    def _build_subblock_probe(self, layer_idx: int, role_idx: int) -> Callable:
        def _probe(orig_call: Callable, mod: torch.nn.Module, args: tuple, kwargs: dict):
            if not in_backward_pass():
                nbytes = _unique_tensor_storage_bytes(args, kwargs)
                if nbytes > self._sub_input_bytes[layer_idx][role_idx]:
                    self._sub_input_bytes[layer_idx][role_idx] = nbytes
                return orig_call(mod, *args, **kwargs)
            start_alloc = self._reader.allocated()
            if self._use_cuda_events:
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                output = orig_call(mod, *args, **kwargs)
                ev_end.record()
                self._micro_sub_events.append((layer_idx, role_idx, ev_start, ev_end))
            else:
                t0 = time.perf_counter_ns()
                output = orig_call(mod, *args, **kwargs)
                dt_us = max(1, (time.perf_counter_ns() - t0) // 1000)
                key = (layer_idx, role_idx)
                self._micro_sub_us[key] = self._micro_sub_us.get(key, 0) + dt_us
            delta = max(0, self._reader.allocated() - start_alloc)
            key = (layer_idx, role_idx)
            self._micro_sub_bytes[key] = self._micro_sub_bytes.get(key, 0) + delta
            return output

        return _probe

    def _measuring(self, layer_idx: int, checkpoint: Callable) -> Callable:
        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, layer_idx, function), *args, **kwargs)

        return measuring

    def _measure(self, layer_idx: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            if self._in_backward_recompute:
                self._flush_microstep()
                self._in_backward_recompute = False
            first_tensor = next((a for a in args if isinstance(a, torch.Tensor)), None)
            if first_tensor is None:
                kw_hidden = kwargs.get("hidden_states")
                if isinstance(kw_hidden, torch.Tensor):
                    first_tensor = kw_hidden
            if first_tensor is not None:
                nbytes = first_tensor.untyped_storage().nbytes()
                if nbytes > self._layer_input_bytes[layer_idx]:
                    self._layer_input_bytes[layer_idx] = nbytes
                toks = _tensor_tokens(first_tensor)
                if toks > 0 and (self._measured_tokens == 0 or toks < self._measured_tokens):
                    self._measured_tokens = toks
            return function(*args, **kwargs)

        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        self._any_recompute = True

        start_alloc = self._reader.allocated()
        if self._use_cuda_events:
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_start.record()
            output = function(*args, **kwargs)
            ev_end.record()
            self._micro_events.append((layer_idx, ev_start, ev_end))
        else:
            t0 = time.perf_counter_ns()
            output = function(*args, **kwargs)
            dt_us = max(1, (time.perf_counter_ns() - t0) // 1000)
            self._micro_recompute_us[layer_idx] = self._micro_recompute_us.get(layer_idx, 0) + dt_us
        delta = max(0, self._reader.allocated() - start_alloc)
        if delta > self._max_single_recompute_bytes:
            self._max_single_recompute_bytes = delta
        self._micro_recompute_bytes[layer_idx] = self._micro_recompute_bytes.get(layer_idx, 0) + delta
        return output


def adaptive_memory_across_ranks(local: AdaptiveLayerMemory) -> AdaptiveLayerMemory:
    """COLLECTIVE, one all-reduce: reduces step memory, per-layer, and per-subblock activation/timing arrays
    identically across all ranks so every rank resolves the exact same relaxation plan."""
    step = local.step
    num_layers = len(local.layer_extra_bytes)
    has_sub = (
        len(local.unckpt_attn_extra_bytes) == num_layers
        and len(local.unckpt_attn_saved_us) == num_layers
        and len(local.unckpt_mlp_extra_bytes) == num_layers
        and len(local.unckpt_mlp_saved_us) == num_layers
    )
    ratio = -(-step.reserved_peak * RESERVED_RATIO_SCALE // max(step.peak, 1))
    payload = [
        step.peak,
        step.head_phase_peak,
        step.backward_peak,
        step.layer_recompute_bytes,
        -step.layer_input_bytes,
        ratio,
        step.non_torch_bytes,
        -local.measured_tokens,
        *local.layer_extra_bytes,
        *local.layer_recompute_bytes,
        *local.layer_recompute_us,
    ]
    if has_sub:
        payload.extend(local.unckpt_attn_extra_bytes)
        payload.extend(local.unckpt_attn_saved_us)
        payload.extend(local.unckpt_mlp_extra_bytes)
        payload.extend(local.unckpt_mlp_saved_us)
    reduced = rank_max(payload)
    peak, head, backward, recompute, neg_input, world_ratio, non_torch, neg_tokens = reduced[:8]
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    off = 8
    extra = tuple(reduced[off : off + num_layers])
    off += num_layers
    rec = tuple(reduced[off : off + num_layers])
    off += num_layers
    us = tuple(reduced[off : off + num_layers])
    off += num_layers
    if has_sub:
        ua_extra = tuple(reduced[off : off + num_layers])
        off += num_layers
        ua_us = tuple(reduced[off : off + num_layers])
        off += num_layers
        um_extra = tuple(reduced[off : off + num_layers])
        off += num_layers
        um_us = tuple(reduced[off : off + num_layers])
    else:
        ua_extra = ()
        ua_us = ()
        um_extra = ()
        um_us = ()
    return AdaptiveLayerMemory(
        step=StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch),
        layer_extra_bytes=extra,
        layer_recompute_bytes=rec,
        layer_recompute_us=us,
        measured_tokens=-neg_tokens,
        max_tokens=local.max_tokens,
        packed_rows=local.packed_rows,
        unckpt_attn_extra_bytes=ua_extra,
        unckpt_attn_saved_us=ua_us,
        unckpt_mlp_extra_bytes=um_extra,
        unckpt_mlp_saved_us=um_us,
    )


class AdaptiveCheckpointingCallback(TrainerCallback):
    """Measure step :data:`MEASURE_STEP` fully checkpointed and relax the highest-ROI subset of layers and
    attention/MLP sub-blocks that fits safely within spare device memory from the next step on."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        max_tokens: int,
        reader: MemoryReader = CUDA_MEMORY,
        frozen_bank_constrained: bool = False,
    ) -> None:
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.max_tokens = max_tokens
        self.reader = reader
        self.frozen_bank_constrained = frozen_bank_constrained
        self.relaxed_layers: frozenset[int] | None = None
        self.relaxed_plan: dict[int, LayerRelaxMode] | None = None
        self._steps_begun = 0
        self._probe: AdaptiveStepProbe | None = None
        self._rebaseline_replay_pause = None
        self._model = None
        self._saved_flags: dict[int, bool] = {}

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        del args, state, control, kwargs
        self._steps_begun += 1
        if self.relaxed_plan is None and self._steps_begun == MEASURE_STEP and model is not None:
            self._model = model
            self._probe = AdaptiveStepProbe(
                model,
                self.reader,
                max_tokens=self.max_tokens,
                packed_rows=self.context.packed_rows,
                measure_subblocks=not self.context.looped_layers,
            )

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        del args, state, control, kwargs
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        del args, control, kwargs
        if self._rebaseline_replay_pause is not None:
            self._rebaseline_replay_pause.__exit__(None, None, None)
            self._rebaseline_replay_pause = None
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(collect=True), None
        all_measured = rank_min([1 if reading is not None else 0])[0]
        if not all_measured or reading is None:
            self.relaxed_layers = frozenset()
            self.relaxed_plan = {}
            if is_global_main_process():
                logger.info(
                    f"Adaptive checkpointing at step {state.global_step}: skipped (no checkpointed layer recomputed "
                    "on every rank during the measurement step)."
                )
            return
        world = adaptive_memory_across_ranks(reading)
        budget = resolve_adaptive_budget_bytes(world.step, self.total_device_bytes, self.context.ep_group_size)
        min_roi = _FROZEN_BANK_MIN_ROI_US_PER_GIB if self.frozen_bank_constrained else 0.0
        max_relax_bytes: int | None = None
        if self.frozen_bank_constrained:
            scaled = scale_adaptive_memory(world)
            base_peak = max(scaled[1], scaled[2], world.step.peak) if scaled is not None else world.step.peak
            max_relax_bytes = int(max(0, budget - base_peak) * _FROZEN_BANK_MAX_RELAX_FRACTION)
        plan, predicted = resolve_adaptive_plan(
            world,
            budget,
            min_roi_us_per_gib=min_roi,
            max_relax_bytes=max_relax_bytes,
        )
        # On frozen-bank-constrained EP runs, partial relaxation of only a few layers evicts persistent banks and drops
        # frozen-bank output replay on those layers; only commit when at least half of all decoder layers relax.
        if self.frozen_bank_constrained and len(plan) * 2 < self.context.num_layers:
            plan = {}
            predicted = world.step.peak
        reject_divergent_settings(
            {"plan": sorted(plan.items())},
            "The adaptive gradient-checkpointing plan",
            "Set HALO_ADAPTIVE_CHECKPOINT=0 to bypass adaptive checkpointing.",
        )
        self.relaxed_plan = plan
        self.relaxed_layers = frozenset(idx for idx, mode in plan.items() if mode == "full_unckpt")
        target_model = model if model is not None else self._model
        if plan and target_model is not None:
            self._model = target_model
            self._saved_flags = apply_adaptive_plan(target_model, plan)
            reset_recompute_replay_watermark()
            all_relaxed = len(self.relaxed_layers) == self.context.num_layers
            all_mlp_relaxed = len(plan) == self.context.num_layers and all(
                mode in ("full_unckpt", "unckpt_mlp") for mode in plan.values()
            )
            reset_persistent_bank_budget_for_replan(skip_replay_reserve=all_relaxed or all_mlp_relaxed)
            # On partial relaxation, keep Pass-1 replay paused across step 3 so the first relaxed step establishes
            # the true post-relaxation reserved/peak watermark before remaining checkpointed layers stash replay.
            if not all_relaxed:
                self._rebaseline_replay_pause = pause_recompute_replay()
                self._rebaseline_replay_pause.__enter__()
        if is_global_main_process():
            gib = 2**30
            n_full = len(self.relaxed_layers)
            n_attn = sum(1 for mode in plan.values() if mode == "unckpt_attn")
            n_mlp = sum(1 for mode in plan.values() if mode == "unckpt_mlp")
            if n_attn or n_mlp:
                summary = f"{n_full} full + {n_attn} attn + {n_mlp} mlp / {self.context.num_layers} layers"
            else:
                summary = f"{n_full}/{self.context.num_layers} layers"
            logger.info(
                f"Adaptive checkpointing at step {state.global_step}: relaxed {summary} "
                f"(predicted peak {predicted / gib:.2f} GiB vs {budget / gib:.2f} GiB budget; "
                f"fully-checkpointed peak {world.step.peak / gib:.2f} GiB, "
                f"reserved {world.step.reserved_peak / gib:.2f} GiB, tokens {world.measured_tokens}/{world.max_tokens})."
            )

    def on_train_end(self, args, state, control, **kwargs):
        del args, state, control, kwargs
        self.restore()

    def restore(self) -> None:
        """Close any active probe/pause without device sync and restore original layer checkpointing state."""
        try:
            if self._probe is not None:
                self._probe.close(collect=False)
                self._probe = None
        finally:
            try:
                if self._rebaseline_replay_pause is not None:
                    self._rebaseline_replay_pause.__exit__(None, None, None)
                    self._rebaseline_replay_pause = None
            finally:
                clear_persistent_skip_replay_reserve()
                if self._model is not None and self._saved_flags:
                    restore_adaptive_plan(self._model, self._saved_flags)
                    self._saved_flags = {}


def _unwrap_collator(collator):
    while isinstance(collator, FixedShapeCollator):
        collator = collator.inner
    return collator


def _is_packed_collator(collator) -> bool:
    return isinstance(_unwrap_collator(collator), _PACKED_COLLATORS)


def _is_multimodal_collator(collator) -> bool:
    return isinstance(_unwrap_collator(collator), _VLM_COLLATORS)


# Maximum dataset row count scanned with vectorized Arrow pc.list_value_length to tighten unpacked max_tokens.
_MAX_DATASET_LENGTH_SCAN_ROWS = 500_000


def _dataset_max_row_length_local(train_dataset) -> int:
    """Exact maximum tokenized sequence length of an Arrow-backed map-style dataset, or 0 if unavailable."""
    if train_dataset is None:
        return 0
    arrow_table = getattr(train_dataset, "data", None)
    if arrow_table is None:
        return 0
    try:
        n_rows = len(train_dataset)
    except TypeError:
        return 0
    if n_rows <= 0 or n_rows > _MAX_DATASET_LENGTH_SCAN_ROWS:
        return 0
    col_names = getattr(arrow_table, "column_names", None)
    if not col_names:
        return 0
    try:
        if "prompt_input_ids" in col_names and "completion_input_ids" in col_names:
            # OfflineGRPODataCollatorWithPadding pads prompts and completions independently, so worst-case joined
            # batch width is max(prompt_len) + max(1, max(completion_len)), not max(prompt_i + completion_i).
            max_p = pc.max(pc.list_value_length(arrow_table.column("prompt_input_ids"))).as_py()
            max_c = pc.max(pc.list_value_length(arrow_table.column("completion_input_ids"))).as_py()
            if max_p is None or max_c is None:
                return 0
            total = int(max_p) + max(1, int(max_c))
            return total if total > 0 else 0
        if "input_ids" in col_names:
            val = pc.max(pc.list_value_length(arrow_table.column("input_ids"))).as_py()
            return int(val) if val is not None and int(val) > 0 else 0
    except Exception:
        return 0
    return 0


def _resolve_max_tokens(training_config, parallelism_config, train_dataset=None, *, scan_dataset: bool = False) -> int:
    """COLLECTIVE when ``scan_dataset`` is True: worst-case per-rank forward token count."""
    max_length = getattr(training_config, "max_length", None)
    nominal_len = int(max_length) if max_length is not None and int(max_length) > 0 else 0
    if nominal_len <= 0:
        max_prompt = int(getattr(training_config, "max_prompt_length", 0) or 0)
        max_completion = int(getattr(training_config, "max_completion_length", 0) or 0)
        if max_prompt > 0 and max_completion > 0:
            nominal_len = max_prompt + max_completion
    if nominal_len <= 0:
        return 0
    if scan_dataset:
        local_max = _dataset_max_row_length_local(train_dataset)
        global_max, any_unknown = rank_max([local_max, 0 if local_max > 0 else 1])
        if any_unknown == 0 and global_max > 0:
            nominal_len = min(nominal_len, global_max)
    bsz = max(1, int(getattr(training_config, "per_device_train_batch_size", 1) or 1))
    cp_size = max(1, int(getattr(parallelism_config, "cp_size", 1) or 1))
    return max(1, (bsz * nominal_len) // cp_size)


def _model_has_cuda_param(model) -> bool:
    return any(p.is_cuda for p in model.parameters())


def _model_frozen_bank_bf16_bytes(model) -> int:
    """Total unsharded BF16 dequantized footprint of frozen NVFP4/MXFP8 expert banks resident on this rank."""
    total = 0
    for mod in model.modules():
        if not getattr(mod, "has_frozen_banks", False):
            continue
        formats = getattr(mod, "_frozen_formats", None)
        if not isinstance(formats, dict):
            continue
        for name, fmt in formats.items():
            buf = mod._buffers.get(f"{name}_frozen_data")
            if buf is None:
                continue
            total += buf.numel() * (4 if fmt in ("nvfp4", "mxfp4") else 2)
    return total


def build_adaptive_checkpointing_callback(
    trainer,
    context,
    *,
    single_forward: bool = True,
) -> AdaptiveCheckpointingCallback | None:
    """COLLECTIVE when enabled and eligible: build :class:`AdaptiveCheckpointingCallback`, or return ``None`` if the
    run is off-CUDA, non-single-forward, disabled, already carries an explicit plan, or hits a refusal guard."""
    if not single_forward or not uses_adaptive_checkpointing() or not torch.cuda.is_available():
        return None
    training_config = getattr(trainer, "args", None)
    model = getattr(trainer, "model", None)
    if (
        training_config is None
        or model is None
        or bool(getattr(training_config, "use_cpu", False))
        or not _model_has_cuda_param(model)
    ):
        return None
    # ``_install_ep_gradient_checkpointing`` enables scoped GC on every decoder layer and clears
    # ``training_config.gradient_checkpointing`` so HF's Trainer does not overwrite it with bare checkpointing.
    layers = plan_layers(model)
    gc_enabled = bool(getattr(training_config, "gradient_checkpointing", False)) or (
        bool(layers) and all(bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers)
    )
    if not gc_enabled:
        return None
    handler = getattr(trainer, "callback_handler", None)
    existing = getattr(handler, "callbacks", ()) if handler is not None else ()
    if any(isinstance(cb, (GradientCheckpointingPlanCallback, AdaptiveCheckpointingCallback)) for cb in existing):
        return None

    collator = getattr(trainer, "data_collator", None)
    packed_rows = _is_packed_collator(collator)
    multimodal_rows = _is_multimodal_collator(collator)
    parallelism_config = context.parallelism_config
    plan_ctx = replace(
        build_plan_context(
            training_config,
            model,
            parallelism_config,
            context.trainer_cls,
            packed_rows=packed_rows,
            multimodal_rows=multimodal_rows,
        ),
        gradient_checkpointing=gc_enabled,
    )
    if not can_adapt_checkpointing(plan_ctx, max_tokens=1):
        return None
    scan_dataset = not packed_rows
    max_tokens = _resolve_max_tokens(
        training_config,
        parallelism_config,
        train_dataset=getattr(trainer, "train_dataset", None) if scan_dataset else None,
        scan_dataset=scan_dataset,
    )
    if not can_adapt_checkpointing(plan_ctx, max_tokens=max_tokens):
        return None

    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    frozen_bank_constrained = False
    if plan_ctx.ep_group_size > 1:
        frozen_bf16_bytes = rank_max([_model_frozen_bank_bf16_bytes(model)])[0]
        frozen_bank_constrained = frozen_bf16_bytes > total_device_bytes
    return AdaptiveCheckpointingCallback(
        plan_ctx,
        total_device_bytes=total_device_bytes,
        max_tokens=max_tokens,
        frozen_bank_constrained=frozen_bank_constrained,
    )
