"""Expert compute for EP MoE layers: GLU combine, per-expert loop and grouped-GEMM paths, weights, kernel warm-up."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.nn as nn
from transformers.activations import ACT2FN

from halo.distributed.expert_parallel.config import EPConfig
from halo.env import env_flag, env_float, uses_ep_fused_wire_pad
from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, resolve_fused_glu_mul
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM, grouped_mm_grads
from halo.kernels.lowp.deepgemm import warm_fp8_wgrad
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.kernels.lowp.spec import LowpSpec
from halo.kernels.moe_permute import (
    MoEGatherPermute,
    MoEWeightedUnpermute,
    gather_reduce_rows,
    warm_permute_kernels,
)
from halo.kernels.moe_route_sort import RECEIVE_COUNTS_DISAGREE, sort_routing_by_expert, warm_route_sort_kernels
from halo.kernels.muse_spark import silu_mul_packed_backward
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.expert_layout import ExpertLayoutKind
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Tokens the expert-kernel warmup runs. The kernels do not specialize on their row count
# (``do_not_specialize``), so one count compiles the binary every dispatch size runs.
_WARMUP_TOKENS = 16
_GIB = 2**30
# Sorted-row threshold above which Pass-1 no_grad MoE compute chunks local experts into 4 groups (IN2_COMPACT) to cut
# transient [n_sorted, 2M] + [n_sorted, M] peak HBM at 16k-32k without hurting tile utilization at <=8k.
_CHUNK_EXPERT_SORTED_THRESHOLD = 65_536
_EXPERT_CHUNK_COUNT = 4


def uses_ep_retain_activations() -> bool:
    """Whether frozen-expert MoE layers retain Pass-1 ``(gate_up, y_raw)`` inside ``RecomputeScope`` when device
    headroom permits, skipping Pass-2 grouped-GEMM recompute."""
    return env_flag("HALO_EP_RETAIN_ACTIVATIONS", True)


def _ep_retain_reserve_bytes() -> int:
    return max(0, int(env_float("HALO_EP_RETAIN_RESERVE_GIB", 12.0) * _GIB))


def _has_hbm_headroom(device: torch.device, needed_bytes: int) -> bool:
    reserve = _ep_retain_reserve_bytes()
    if device.type != "cuda":
        return reserve == 0
    free_dev, _ = torch.cuda.mem_get_info(device)
    cached_free = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return (free_dev + cached_free) >= reserve + needed_bytes


class _ReplayGatherPermute(torch.autograd.Function):
    """Attaches ``MoEGatherPermute``'s gather-reduce backward without running ``index_select`` in Pass 2."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, inv_map: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(inv_map)
        return tokens.new_empty(0)

    @staticmethod
    def backward(ctx, grad_sorted: torch.Tensor):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None


class _ReplayFrozenGroupedFFN(torch.autograd.Function):
    """Replays ``down_proj(glu(gate_up_proj(sorted_tokens)))`` in Pass 2 with zero forward FLOPs from Pass-1 cached
    ``(gate_up, y_raw)`` when expert weights are frozen, executing the exact same grouped-GEMM and GLU backward."""

    @staticmethod
    def forward(
        ctx,
        sorted_tokens: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        offs: torch.Tensor,
        cached_gate_up: torch.Tensor,
        cached_y_raw: torch.Tensor,
        glu_fn: Callable[[torch.Tensor], torch.Tensor],
        output_dtype: torch.dtype,
        direct_silu_bwd: bool = False,
    ) -> torch.Tensor:
        ctx.save_for_backward(cached_gate_up, gate_up_proj, down_proj, offs.to(torch.int32))
        ctx.glu_fn = glu_fn
        ctx.output_dtype = output_dtype
        ctx.direct_silu_bwd = direct_silu_bwd
        return cached_y_raw

    @staticmethod
    def backward(ctx, grad_y_raw: torch.Tensor):
        cached_gate_up, gate_up_proj, down_proj, offs = ctx.saved_tensors
        output_dtype = ctx.output_dtype
        d_glu_out, _ = grouped_mm_grads(
            None, down_proj.to(output_dtype), grad_y_raw.to(output_dtype), offs, True, False
        )
        if ctx.direct_silu_bwd and cached_gate_up.is_cuda:
            d_gate_up = silu_mul_packed_backward(cached_gate_up, d_glu_out)
        else:
            with (
                torch.enable_grad(),
                torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
                torch.amp.autocast("cuda", dtype=output_dtype),
            ):
                gu = cached_gate_up.detach().requires_grad_(True)
                glu_out = ctx.glu_fn(gu)
                (d_gate_up,) = torch.autograd.grad(glu_out, gu, d_glu_out)
        d_sorted_tokens, _ = grouped_mm_grads(
            None, gate_up_proj.to(output_dtype), d_gate_up.to(output_dtype), offs, True, False
        )
        return d_sorted_tokens, None, None, None, None, None, None, None, None


def _wire_padded_hidden(layer: object, hidden: int) -> int | None:
    """Padded DeepEP wire width when larger than ``hidden`` and fused wire padding is enabled, else ``None``."""
    dispatcher = getattr(layer, "dispatcher", None)
    if dispatcher is None or not uses_ep_fused_wire_pad():
        return None
    wire_hidden = getattr(dispatcher, "wire_hidden_dim", hidden)
    return wire_hidden if wire_hidden > hidden else None


class EPExpertComputeMixin:
    """Expert compute, mixed into :class:`EPMoELayerBase`, whose construction builds the state annotated here."""

    ep_config: EPConfig
    ep_size: int
    experts_per_rank: int
    expert_start: int
    expert_end: int
    expert_tp_size: int
    expert_tp_rank: int
    fp32_experts: bool
    act_fn: Callable[[torch.Tensor], torch.Tensor]
    _use_grouped_mm: bool
    _expert_kernels_warmed: bool
    _lowp: LowpSpec | None
    _lowp_weight_cacheable: bool
    _expert_lora_attrs: frozenset[str]
    _expert_adapters_enabled: bool
    expert_lora_scaling: float
    expert_lora_dropout: nn.Module

    # Fused GLU-combine kernel, derived from the resolved activation by ``_resolve_activation``; None = eager.
    _fused_glu_mul: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None

    def set_lowp_compute(self, lowp: LowpSpec, *, weight_cacheable: bool) -> bool:
        """Set this layer's expert-compute precision from ``lowp``; return whether it applies, False on the
        per-expert loop, where the grouped kernels and their fake-quant never run."""
        self._lowp, self._lowp_weight_cacheable = lowp, weight_cacheable
        return self._use_grouped_mm

    def frozen_expert_banks(self) -> tuple[FrozenExpertBank, ...]:
        """The frozen quantized banks this layer computes its experts from: none where its experts are parameters."""
        return ()

    def _resolve_activation(self, source: nn.Module, *, original_layer: nn.Module) -> None:
        """Set ``act_fn`` from ``source``, else by name off ``original_layer`` or its config, and latch the fused combine
        that activation has. Naming none raises, since a default would train another non-linearity."""
        act_fn = getattr(source, "act_fn", None)
        if act_fn is None:
            hidden_act = getattr(original_layer, "hidden_act", None)
            if hidden_act is None:
                hidden_act = getattr(getattr(original_layer, "config", None), "hidden_act", None)
            if hidden_act is None:
                raise AttributeError(
                    f"{type(self).__name__}: neither {type(source).__name__}.act_fn nor a hidden_act on "
                    f"{type(original_layer).__name__} or its config names the expert activation."
                )
            act_fn = ACT2FN[hidden_act]
        self.act_fn = act_fn
        self._fused_glu_mul = resolve_fused_glu_mul(act_fn)

    def _init_fused_glu_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """Store this rank's fused-GLU experts in matmul convention ``[E, K, N]``: ``gate_up_proj`` + ``down_proj``, or
        gate and up apart under ETP, where sharding fused halves misaligns them, or on a ``SEPARATE_GLU`` family."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)
        gate_up = experts.gate_up_proj.data[start:end]  # [E, 2M, H], dim 1 = [gate(M) | up(M)]
        down = experts.down_proj.data[start:end]  # [E, H, M]
        if self.expert_tp_size > 1 or self.FAMILY.expert_layout.kind is ExpertLayoutKind.SEPARATE_GLU:
            self._store_separate_glu_params(*gate_up.chunk(2, dim=1), down)
        else:
            self.gate_up_proj = nn.Parameter(gate_up.transpose(1, 2).contiguous())
            self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _local_expert_range(self, weights_already_sharded: bool) -> tuple[int, int]:
        """This rank's ``[start, end)`` in the HF expert container: all of it once the lazy loader sliced it."""
        return (0, self.experts_per_rank) if weights_already_sharded else (self.expert_start, self.expert_end)

    @staticmethod
    def _require_fused_experts(experts: nn.Module) -> nn.Module:
        """Raise rather than register no expert weight and train an empty expert set."""
        missing = [name for name in ("gate_up_proj", "down_proj") if not hasattr(experts, name)]
        if missing:
            raise AttributeError(
                f"Expected fused-GLU experts carrying gate_up_proj and down_proj, but "
                f"{type(experts).__name__} carries no {missing} — the family renamed its expert "
                f"tensors upstream."
            )
        return experts

    def _store_separate_glu_params(self, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> None:
        """Store this rank's ``F.linear``-convention ``gate``/``up`` ``[E, M, H]`` and ``down`` ``[E, H, M]`` as
        matmul-convention ``gate_proj``/``up_proj``/``down_proj``, ETP-sharded."""
        self.gate_proj = nn.Parameter(self._etp_narrow(gate, 1).transpose(1, 2).contiguous())
        self.up_proj = nn.Parameter(self._etp_narrow(up, 1).transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(self._etp_narrow(down, 2).transpose(1, 2).contiguous())

    def _etp_narrow(self, tensor: torch.Tensor, dim: int) -> torch.Tensor:
        """A view of this ETP rank's contiguous slice of ``tensor`` along the expert-intermediate axis ``dim``."""
        shard = self._etp_shard_size(tensor.shape[dim])
        return tensor.narrow(dim, self.expert_tp_rank * shard, shard)

    def _etp_shard_size(self, intermediate: int) -> int:
        """Per-rank size of an ETP-sharded expert intermediate dim; raises when ``expert_tp_size`` does not
        divide it, which would drop the top units of every expert."""
        if intermediate % self.expert_tp_size != 0:
            raise ValueError(
                f"Expert TP requires the expert intermediate size ({intermediate}) to be divisible by "
                f"expert_tensor_parallel_size ({self.expert_tp_size}); got remainder "
                f"{intermediate % self.expert_tp_size}. Reduce expert_tensor_parallel_size."
            )
        return intermediate // self.expert_tp_size

    def _upcast_experts_to_fp32(self) -> None:
        """Upcast the expert weights and adapters under ``fp32_experts``, keeping each ``requires_grad`` (the
        LoRA-frozen base stays frozen); skipped where FSDP2 manages the experts and casts them to bf16."""
        if not self.fp32_experts:
            return
        if self.ep_config.experts_fsdp_managed:
            logger.warning(
                f"{type(self).__name__}: fp32_experts has NO effect with fsdp_shard_ep1_experts at "
                f"ep_group_size==1 — FSDP2 manages the replicated experts and its bf16 param_dtype "
                f"policy casts them for compute, so the upcast would only mix fp32 experts into a bf16 "
                f"fully_shard group. Skipping; for fp32 master weights set fp32_non_ep_params: true "
                f"AND fsdp_shard_ep1_experts: false (the managed-experts combination is refused at "
                f"config time)."
            )
            return
        for name, param in self.expert_named_params():
            setattr(self, name, nn.Parameter(param.data.float(), requires_grad=param.requires_grad))
        if is_global_main_process():
            logger.info(f"{type(self).__name__}: FP32 experts (compute stays BF16)")

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        """Launch this layer's expert kernels, forward and backward, before its first dispatch: a kernel's first launch
        compiles (Triton) and loads (CUDA lazy loading) it, and inside the span either stalls every peer in DeepEP's
        barrier. The grouped path warms at every ``ep_size``: its GEMM tile and ``index_select`` kernel follow the
        receive, and a rank first needing one later still holds up the expert-TP reduce or FSDP's next collective."""
        grouped, dispatched = self._use_grouped_mm, self.ep_size > 1
        if self._expert_kernels_warmed or not (grouped or dispatched):
            return
        self._expert_kernels_warmed = True
        width = 2 * self._expert_intermediate_width()
        # Zeros, not a draw: the recompute restores the RNG to region entry and this latched warmup does not
        # rerun, so a draw would shift expert-LoRA dropout's sample. Grad on and inference mode off, since a
        # first forward under either still has to compile the backward kernels.
        with torch.inference_mode(False):
            # Identity saved-tensor hooks: under a non-reentrant checkpoint the backward below would unpack a
            # packed tensor, run the recompute mid-forward and replay a dispatch the original pass has not made.
            with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
                if grouped:
                    self._warm_expert_gemm(device, dtype, hidden)
                    warm_route_sort_kernels(top_k, self.experts_per_rank, device)
                    warm_permute_kernels(
                        _WARMUP_TOKENS,
                        hidden,
                        top_k,
                        device,
                        dtype,
                        _wire_padded_hidden(self, hidden),
                        num_experts=self.experts_per_rank,
                        with_bias=self._grouped_down_bias(dtype) is not None,
                    )
                if dispatched:
                    gate_up = torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype, requires_grad=True)
                    torch.autograd.grad(self._warm_expert_activation(gate_up).sum(), gate_up)
                if grouped and device.type == "cuda" and self._glu_combine_name() == "silu_mul":
                    gu_w = torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype)
                    dg_w = torch.zeros((_WARMUP_TOKENS, width // 2), device=device, dtype=dtype)
                    silu_mul_packed_backward(gu_w, dg_w)
            if dispatched:
                with torch.no_grad():
                    self._warm_expert_activation(torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype))

    def _expert_intermediate_width(self) -> int:
        """This rank's expert FFN width ``M``: ``down_proj`` is ``[E, M, H]`` on every layout, ETP included."""
        return self.down_proj.shape[1]

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        """Run :meth:`_grouped_expert_ffn`, forward and backward, over zero tokens at one row per local expert and at
        one past :data:`GROUPED_MM_SMALL_TILE_DIM`: torch's bf16 grouped GEMM picks its tile by mean rows per group,
        which change with every receive. The backward also covers the expert-bias gather, whose one-hot GEMM cuBLAS
        picks by receive length. The RNG is restored, since expert-LoRA dropout draws; adapters run even if the first
        forward has them off, as training does. Under the native fp8 backward each trainable bank's weight gradient
        also has a kernel for long groups, which these few rows per expert never reach."""
        experts, adapters_enabled = self.experts_per_rank, self._expert_adapters_enabled
        self._expert_adapters_enabled = True
        try:
            trainable = [param for _, param in self.expert_named_params() if param.requires_grad]
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                for rows_per_expert in (1, GROUPED_MM_SMALL_TILE_DIM + 1):
                    rows = experts * rows_per_expert
                    tokens = torch.zeros((rows, hidden), device=device, dtype=dtype, requires_grad=True)
                    offs = torch.arange(1, experts + 1, device=device, dtype=torch.int32) * rows_per_expert
                    expert_ids = torch.arange(rows, device=device) // rows_per_expert
                    with torch.amp.autocast("cuda", dtype=dtype):
                        out = self._grouped_expert_ffn(tokens, offs, expert_ids, dtype)
                    torch.autograd.grad(out.sum(), [tokens, *trainable], allow_unused=True)
            if self._lowp is not None and self._lowp.native and self._lowp.backward_precision == "fp8":
                for _, bank in self._base_expert_named_params():
                    if bank.ndim == 3 and bank.requires_grad:  # [E, K, N]; a bias has no GEMM of its own
                        warm_fp8_wgrad(*bank.shape, dtype, device)
        finally:
            self._expert_adapters_enabled = adapters_enabled

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """The expert activation over a synthetic ``[T, 2M]``, in the operand layout the compute path hands
        it: Triton specializes a launch on its row strides."""
        if self._stores_fused_glu:
            return self._glu_combine_packed(gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return self._glu_combine(gate.contiguous(), up.contiguous())

    def _compute_experts(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Grouped GEMM when enabled and non-empty, else the per-expert loop. ``experts``/``weights`` are
        ``[T, top_k]`` local ids and gate weights; ``recv_counts`` counts per local expert, None at ``ep_size`` 1."""
        if self._use_grouped_mm and tokens.shape[0] > 0:
            return self._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        return self._compute_experts_loop(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    def _can_retain_frozen_expert_activations(self) -> bool:
        return (
            uses_ep_retain_activations()
            and self._stores_fused_glu
            and self._lowp is None
            and not self._expert_lora_attrs
            and not self.gate_up_proj.requires_grad
            and not self.down_proj.requires_grad
            and type(self)._grouped_expert_ffn is EPExpertComputeMixin._grouped_expert_ffn
            and type(self)._glu_ffn is EPExpertComputeMixin._glu_ffn
            and type(self)._expert_base_proj is EPExpertComputeMixin._expert_base_proj
        )

    def _post_expert_ffn(self, y_raw: torch.Tensor) -> torch.Tensor:
        """Per-sorted-row transform after ``down_proj`` and before ``MoEWeightedUnpermute`` (identity unless a family
        overrides it, such as Muse Spark's ``post_expert_norm``)."""
        return y_raw

    def _post_expert_and_unpermute(
        self,
        y_raw: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Apply :meth:`_post_expert_ffn` and ``MoEWeightedUnpermute``. Families whose post-expert norm fuses into the
        unpermute override this seam so both Pass 1 and retained Pass 2 take the fused kernel."""
        with torch.amp.autocast("cuda", dtype=output_dtype):
            expert_out = self._post_expert_ffn(y_raw)
        return MoEWeightedUnpermute.apply(
            expert_out.to(output_dtype).contiguous(), sorted_weights.to(output_dtype), sorted_token_idx, inv_map
        )

    def _needs_sorted_expert_ids(self) -> bool:
        """Only families with per-expert biases or a custom ``_grouped_expert_ffn`` read ``sorted_expert_ids``."""
        return (
            type(self)._grouped_expert_ffn is not EPExpertComputeMixin._grouped_expert_ffn
            or getattr(self, "gate_up_bias", None) is not None
            or getattr(self, "down_bias", None) is not None
        )

    def _chunked_no_grad_grouped_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Slice local experts into ``_EXPERT_CHUNK_COUNT`` chunks during Pass-1 ``no_grad`` when ``n_sorted`` is large
        (16k-32k), slashing transient ``gate_up`` + ``glu_out`` buffers by ~4x with zero host syncs."""
        y_raw = torch.empty(
            (sorted_tokens.shape[0], self.down_proj.shape[2]), device=sorted_tokens.device, dtype=output_dtype
        )
        n_local = self.experts_per_rank
        chunk_experts = max(1, (n_local + _EXPERT_CHUNK_COUNT - 1) // _EXPERT_CHUNK_COUNT)
        row_start = 0
        for e0 in range(0, n_local, chunk_experts):
            e1 = min(n_local, e0 + chunk_experts)
            row_count = sum(counts[e0:e1])
            if row_count == 0:
                continue
            row_end = row_start + row_count
            chunk_offs = offs[e0:e1] - row_start
            w_gu = self.gate_up_proj[e0:e1].to(output_dtype)
            w_dn = self.down_proj[e0:e1].to(output_dtype)
            gate_up = self._grouped_mm(sorted_tokens[row_start:row_end], w_gu, offs=chunk_offs)
            glu_out = self._glu_combine_packed(gate_up)
            del gate_up
            y_raw[row_start:row_end] = self._grouped_mm(glu_out, w_dn, offs=chunk_offs)
            del glu_out
            row_start = row_end
        return y_raw

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Sort -> :meth:`_grouped_expert_ffn` under autocast -> weighted unpermute. ``F.grouped_mm`` does not autocast,
        so the FFN casts its weights to ``output_dtype``. Inside a ``RecomputeScope`` with frozen experts and sufficient
        HBM headroom, Pass 1 retains ``(gate_up, y_raw)`` so Pass 2 skips the expert GEMMs bit-exactly."""
        scope = active_recompute_scope()
        is_recompute = scope is not None and scope.is_recompute
        can_retain = scope is not None and scope.grad_enabled and self._can_retain_frozen_expert_activations()
        if can_retain:
            slot = scope.slot(self, "moe_retain")
            if is_recompute and "gate_up" in slot:
                counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
                sort_slot = scope.slot(self, "route_sort")
                _, sorted_weights, _, _, _ = sort_routing_by_expert(
                    experts,
                    weights,
                    self.experts_per_rank,
                    counts,
                    need_expert_ids=False,
                    replay_slot=sort_slot,
                    is_recompute=True,
                )
                dummy_sorted = _ReplayGatherPermute.apply(tokens, slot["inv_map"])
                y_raw = _ReplayFrozenGroupedFFN.apply(
                    dummy_sorted,
                    self.gate_up_proj,
                    self.down_proj,
                    slot["offs"],
                    slot["gate_up"],
                    slot["y_raw"],
                    self._glu_combine_packed,
                    output_dtype,
                    self._glu_combine_name() == "silu_mul",
                )
                return self._post_expert_and_unpermute(
                    y_raw, sorted_weights, slot["sorted_token_idx"], slot["inv_map"], output_dtype
                )
        else:
            slot = None

        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map = (
            self._sort_tokens_for_grouped_mm(tokens, experts, weights, recv_counts=recv_counts)
        )

        can_fuse_post = type(self)._post_expert_and_unpermute is not EPExpertComputeMixin._post_expert_and_unpermute
        standard_fused_glu = (
            self._stores_fused_glu
            and type(self)._grouped_expert_ffn is EPExpertComputeMixin._grouped_expert_ffn
            and type(self)._glu_ffn is EPExpertComputeMixin._glu_ffn
        )
        can_chunk_no_grad = (
            not torch.is_grad_enabled()
            and standard_fused_glu
            and self._lowp is None
            and not self._expert_lora_attrs
            and type(self)._expert_base_proj is EPExpertComputeMixin._expert_base_proj
            and counts is not None
            and self.experts_per_rank >= _EXPERT_CHUNK_COUNT
            and sorted_tokens.shape[0] > getattr(self, "_chunk_sorted_threshold", _CHUNK_EXPERT_SORTED_THRESHOLD)
        )
        if can_chunk_no_grad:
            with torch.amp.autocast("cuda", dtype=output_dtype):
                y_raw = self._chunked_no_grad_grouped_ffn(sorted_tokens, offs, counts, output_dtype)
            return self._post_expert_and_unpermute(y_raw, sorted_weights, sorted_token_idx, inv_map, output_dtype)

        if (slot is not None and not is_recompute) or (can_fuse_post and standard_fused_glu):
            with torch.amp.autocast("cuda", dtype=output_dtype):
                gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)
                glu_out = self._glu_combine_packed(gate_up)
                y_raw = self._expert_proj(glu_out, "down_proj", offs, output_dtype)
            if slot is not None and not is_recompute and gate_up.shape[0] > 0:
                needed = gate_up.numel() * gate_up.element_size() + y_raw.numel() * y_raw.element_size()
                if _has_hbm_headroom(gate_up.device, needed):
                    slot.update(
                        gate_up=gate_up.detach(),
                        y_raw=y_raw.detach(),
                        offs=offs,
                        sorted_token_idx=sorted_token_idx,
                        inv_map=inv_map,
                    )
            return self._post_expert_and_unpermute(y_raw, sorted_weights, sorted_token_idx, inv_map, output_dtype)

        with torch.amp.autocast("cuda", dtype=output_dtype):
            expert_out = self._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)

        padded_hidden = _wire_padded_hidden(self, expert_out.shape[-1])
        down_bias = self._grouped_down_bias(output_dtype)
        expert_out_c = expert_out.to(output_dtype).contiguous()
        weights_c = sorted_weights.to(output_dtype)
        if down_bias is not None:
            return MoEWeightedUnpermute.apply(
                expert_out_c, weights_c, sorted_token_idx, inv_map, padded_hidden, down_bias, sorted_expert_ids, offs
            )
        if padded_hidden is not None:
            return MoEWeightedUnpermute.apply(expert_out_c, weights_c, sorted_token_idx, inv_map, padded_hidden)
        return MoEWeightedUnpermute.apply(expert_out_c, weights_c, sorted_token_idx, inv_map)

    def _grouped_down_bias(self, out_dtype: torch.dtype) -> torch.Tensor | None:
        """Optional ``[E_local, H]`` down-projection bias fused into :class:`MoEWeightedUnpermute`."""
        return None

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """The expert FFN over tokens sorted by expert; ``offs`` are their int32 group ends."""
        return self._glu_ffn(sorted_tokens, lambda x, attr: self._expert_proj(x, attr, offs, output_dtype))

    def _require_recv_counts(self, recv_counts: tuple[int, ...] | None) -> tuple[int, ...]:
        """``recv_counts`` when it holds one count per local expert; at ``ep_size > 1`` it sizes the index reads."""
        if recv_counts is None or len(recv_counts) != self.experts_per_rank:
            raise RuntimeError(
                f"{type(self).__name__}: the expert compute at ep_size={self.ep_size} needs the dispatch's "
                f"per-local-expert receive counts ({self.experts_per_rank} of them), got {recv_counts!r}."
            )
        return recv_counts

    def _sort_tokens_for_grouped_mm(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        *,
        recv_counts: tuple[int, ...] | None,
    ):
        """``(sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map)`` over the valid local
        assignments; DeepEP's -1 padding is dropped (it would misalign the groups). At ``ep_size > 1`` the host-side
        counts size the sort, so it reads nothing back from the device."""
        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        scope = active_recompute_scope()
        sort_slot = scope.slot(self, "route_sort") if scope is not None and scope.grad_enabled else None
        is_recompute = scope is not None and scope.is_recompute
        need_ids_fn = getattr(self, "_needs_sorted_expert_ids", None)
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
            experts,
            weights,
            self.experts_per_rank,
            counts,
            need_expert_ids=True if need_ids_fn is None else need_ids_fn(),
            replay_slot=sort_slot,
            is_recompute=is_recompute,
        )
        # Atomic-free in both directions: the bf16 ``index_add_`` of the default gather backward and the
        # scatter-back is a CAS-loop atomic, ~1.5 ms per call on the gpt-oss-20b ep8 shape.
        padded_hidden = _wire_padded_hidden(self, tokens.shape[-1])
        if padded_hidden is not None:
            sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map, padded_hidden)
        else:
            sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
        return sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map

    def _expert_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """Grouped-GEMM expert projection ``x @ W[weight_attr]``, plus the LoRA delta where it is adapted."""
        out = self._expert_base_proj(x, weight_attr, offs, out_dtype)
        if self._expert_adapters_enabled and weight_attr in self._expert_lora_attrs:
            # Adapters stay bf16 under lowp: block-scaling along rank r is unrepresentable (r < block size).
            lora_a = getattr(self, f"{weight_attr}_lora_A").to(out_dtype)
            lora_b = getattr(self, f"{weight_attr}_lora_B").to(out_dtype)
            hidden = self._grouped_mm(self.expert_lora_dropout(x), lora_a, offs=offs, lowp=False)
            out = out + self.expert_lora_scaling * self._grouped_mm(hidden, lora_b, offs=offs, lowp=False)
        return out

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """``x @ W[weight_attr]`` over the base weight alone; a layer whose base is no parameter overrides it."""
        return self._grouped_mm(x, getattr(self, weight_attr).to(out_dtype), offs=offs)

    def _grouped_mm(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        *,
        offs: torch.Tensor | None = None,
        lowp: bool = True,
    ) -> torch.Tensor:
        """Grouped GEMM at this layer's quantization format; ``lowp=False`` keeps bf16 (the LoRA adapters).
        Expert biases are fused into the GLU / ``MoEWeightedUnpermute`` kernels, never the GEMM itself."""
        return expert_gemm(
            mat_a,
            mat_b,
            offs=offs,
            lowp=self._lowp if lowp else None,
            weight_cacheable=self._lowp_weight_cacheable,
        )

    def _compute_experts_loop(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """The per-expert loop: :meth:`_expert_forward` per expert, outputs weighted and accumulated."""
        if tokens.shape[0] == 0:
            return torch.zeros((0, tokens.shape[-1]), device=tokens.device, dtype=output_dtype)

        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        output = torch.zeros(tokens.shape, device=tokens.device, dtype=output_dtype)

        with torch.amp.autocast("cuda", dtype=output_dtype, enabled=self.fp32_experts):
            for local_idx in range(self.experts_per_rank):
                slots = (experts == local_idx).t()
                if counts is None:
                    top_k_pos, token_idx = torch.where(slots)
                else:
                    # Sized off the host count, where torch.where would read the size back per expert. A
                    # wrong count would drop slots or pad with -1, which indexes the last row.
                    torch._assert_async(slots.sum() == counts[local_idx], RECEIVE_COUNTS_DISAGREE)
                    top_k_pos, token_idx = torch.nonzero_static(slots, size=counts[local_idx]).unbind(1)
                if token_idx.numel() == 0:
                    continue
                expert_weights = weights[token_idx, top_k_pos]
                out = self._expert_forward(local_idx, tokens.index_select(0, token_idx))
                expert_output = out.to(output_dtype) * expert_weights.unsqueeze(-1).to(output_dtype)
                output.index_add_(0, token_idx, expert_output)

        return output

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        return self._glu_ffn(x, lambda t, attr: self._expert_proj_single(idx, t, attr))

    @property
    def _stores_fused_glu(self) -> bool:
        """Whether the GLU halves are stored fused as ``gate_up_proj``, not apart (Qwen3, Bailing, any ETP run)."""
        return hasattr(self, "gate_up_proj")

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        """The GLU FFN through ``proj(x, weight_attr)`` on either stored layout, for the loop and grouped paths."""
        if self._stores_fused_glu:
            y_raw = proj(self._glu_combine_packed(proj(x, "gate_up_proj")), "down_proj")
        else:
            y_raw = proj(self._glu_combine(proj(x, "gate_proj"), proj(x, "up_proj")), "down_proj")
        return self._post_expert_ffn(y_raw)

    def _expert_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_base_proj_single(idx, x, weight_attr)
        if self._expert_adapters_enabled and weight_attr in self._expert_lora_attrs:
            lora_a = getattr(self, f"{weight_attr}_lora_A")[idx]
            lora_b = getattr(self, f"{weight_attr}_lora_B")[idx]
            out = out + self.expert_lora_scaling * (self.expert_lora_dropout(x) @ lora_a @ lora_b)
        return out

    def _expert_base_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        """One expert's ``x @ W[weight_attr][idx]`` over the base weight alone (the per-expert loop)."""
        return x @ getattr(self, weight_attr)[idx]

    def _glu_combine(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """``act_fn(gate) * up`` through the latched fused kernel where one exists; a family with its own combine
        latches it in ``_fused_glu_mul``."""
        if self._fused_glu_mul is not None:
            return self._fused_glu_mul(gate, up)
        return self.act_fn(gate) * up

    def _glu_combine_packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        """:meth:`_glu_combine` over a fused ``[gate | up]`` output, in place for a :class:`GluCombine` latch."""
        if isinstance(self._fused_glu_mul, GluCombine):
            return self._fused_glu_mul.packed(gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return self._glu_combine(gate, up)

    def _glu_combine_name(self) -> str:
        """The combine this layer runs, read off the latch; ``eager`` under ``HALO_FUSED_GLU=0``."""
        combine = self._fused_glu_mul
        if combine is None or not fused_glu_enabled():
            return "eager"
        if isinstance(combine, GluCombine):
            return combine.name
        combine = getattr(combine, "func", combine)
        return getattr(combine, "__name__", type(combine).__name__)
