"""Expert compute for EP MoE layers: GLU combine, per-expert loop and grouped-GEMM paths, weights, kernel warm-up."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.nn as nn
from transformers.activations import ACT2FN

from halo.distributed.expert_parallel.config import EPConfig
from halo.env import uses_ep_fused_wire_pad
from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, resolve_fused_glu_mul
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM, is_grouped_mm_replay_active
from halo.kernels.lowp.deepgemm import warm_fp8_wgrad
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.kernels.lowp.spec import LowpSpec
from halo.kernels.moe_glu_down import fused_moe_packed_glu_down, fused_moe_separate_glu_down
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute, warm_permute_kernels
from halo.kernels.moe_route_sort import (
    RECEIVE_COUNTS_DISAGREE,
    replay_sorted_weights,
    sort_routing_by_expert,
    sort_routing_by_expert_with_replay,
    warm_route_sort_kernels,
)
from halo.models.adaptive_checkpointing import is_adaptive_probe_active
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.expert_layout import ExpertLayoutKind
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Tokens the expert-kernel warmup runs. The kernels do not specialize on their row count
# (``do_not_specialize``), so one count compiles the binary every dispatch size runs.
_WARMUP_TOKENS = 16
# Minimum intermediate activation bytes (N * M * elem_size) before fusing GLU/ReLU^2 + down_proj to drop act [N, M];
# below this threshold act is small and unfused down_proj overlaps its async dW with GLU backward without recompute.
# Checkpointed layers only keep act live for a single layer during Pass-2 backward, so they use a higher floor.
_FUSED_GLU_DOWN_MIN_ACT_BYTES = 80 << 20
_FUSED_GLU_DOWN_CKPT_MIN_ACT_BYTES = 256 << 20


def _wire_padded_hidden(layer: object, hidden: int) -> int | None:
    """Padded DeepEP wire width when larger than ``hidden`` and fused wire padding is enabled, else ``None``."""
    dispatcher = getattr(layer, "dispatcher", None)
    if dispatcher is None or not uses_ep_fused_wire_pad():
        return None
    wire_hidden = getattr(dispatcher, "wire_hidden_dim", hidden)
    return wire_hidden if wire_hidden > hidden else None


class _ZeroExpertOutput(torch.autograd.Function):
    """Zero output of ``tokens``'s shape that preserves autograd edges to ``tokens`` and ``weights`` (with exact zero
    gradients, never ``0 * NaN``) when a rank receives zero valid expert assignments."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, weights: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        ctx.tokens_shape = tokens.shape
        ctx.tokens_dtype = tokens.dtype
        ctx.tokens_device = tokens.device
        ctx.weights_shape = weights.shape
        ctx.weights_dtype = weights.dtype
        ctx.weights_device = weights.device
        return torch.zeros(tokens.shape, device=tokens.device, dtype=output_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_tokens = (
            torch.zeros(ctx.tokens_shape, device=ctx.tokens_device, dtype=ctx.tokens_dtype)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_weights = (
            torch.zeros(ctx.weights_shape, device=ctx.weights_device, dtype=ctx.weights_dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_tokens, grad_weights, None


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
        experts: torch.Tensor | None,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Grouped GEMM when enabled and non-empty, else the per-expert loop. ``experts``/``weights`` are
        ``[T, top_k]`` local ids and gate weights; ``recv_counts`` counts per local expert, None at ``ep_size`` 1."""
        if self.ep_size > 1 and recv_counts is not None:
            counts = self._require_recv_counts(recv_counts)
            if sum(counts) == 0:
                if tokens.shape[0] > 0 and experts is not None:
                    valid = (experts >= 0) & (experts < self.experts_per_rank)
                    torch._assert_async(valid.sum() == 0, RECEIVE_COUNTS_DISAGREE)
                return _ZeroExpertOutput.apply(tokens, weights, output_dtype)
        if self._use_grouped_mm and tokens.shape[0] > 0:
            return self._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        return self._compute_experts_loop(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor | None,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Sort -> :meth:`_grouped_expert_ffn` under autocast -> weighted unpermute. ``F.grouped_mm`` does not autocast,
        so the FFN casts its weights to ``output_dtype``."""
        sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map = (
            self._sort_tokens_for_grouped_mm(tokens, experts, weights, recv_counts=recv_counts)
        )
        # Drop this frame's reference before _grouped_expert_ffn enters so sorted_tokens frees after the up-proj
        # whenever autograd does not retain it (Pass-1 no_grad or frozen-base LoRA).
        tokens_box = [sorted_tokens]
        del sorted_tokens

        with torch.amp.autocast("cuda", dtype=output_dtype):
            expert_out = self._grouped_expert_ffn(
                tokens_box.pop(), offs, sorted_expert_ids, output_dtype, recv_counts=recv_counts
            )

        padded_hidden = _wire_padded_hidden(self, expert_out.shape[-1])
        down_bias = self._grouped_down_bias(output_dtype)
        return self._post_expert_and_unpermute(
            expert_out,
            sorted_weights,
            sorted_token_idx,
            inv_map,
            output_dtype,
            padded_hidden=padded_hidden,
            down_bias=down_bias,
            sorted_expert_ids=sorted_expert_ids,
            offs=offs,
        )

    def _post_expert_ffn(self, expert_out: torch.Tensor) -> torch.Tensor:
        """Optional per-token transform between the expert FFN and weighted unpermute (e.g. Muse Spark's
        ``post_expert_norm``). Runs on both the grouped and per-expert loop paths."""
        return expert_out

    def _post_expert_and_unpermute(
        self,
        expert_out: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        padded_hidden: int | None,
        down_bias: torch.Tensor | None,
        sorted_expert_ids: torch.Tensor | None,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        expert_out_c = self._post_expert_ffn(expert_out).to(output_dtype).contiguous()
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

    def _needs_sorted_expert_ids(self) -> bool:
        """Whether ``_grouped_expert_ffn`` or ``MoEWeightedUnpermute`` reads ``sorted_expert_ids``."""
        return (
            type(self)._grouped_expert_ffn is not EPExpertComputeMixin._grouped_expert_ffn
            or type(self)._grouped_down_bias is not EPExpertComputeMixin._grouped_down_bias
        )

    def _resolve_fused_down_operands(
        self, probe: torch.Tensor, output_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float] | None:
        """Return ``(down_w, lora_a, lora_b, lora_scaling)`` when fused activation + ``down_proj`` grouped GEMM can
        drop saving ``act [N, M]`` safely (or skip Pass-2 replay forward), else ``None``."""
        if (
            not torch.is_grad_enabled()
            or not probe.is_cuda
            or probe.dtype != output_dtype
            or (self._lowp is not None and self._lowp.enabled)
            or getattr(self, "has_frozen_banks", False)
            or type(self)._expert_base_proj is not EPExpertComputeMixin._expert_base_proj
            or torch.is_anomaly_enabled()
            or torch.compiler.is_compiling()
        ):
            return None
        raw_down = getattr(self, "down_proj", None)
        if raw_down is None or not raw_down.is_cuda or hasattr(raw_down, "_local_tensor"):
            return None
        act_bytes = probe.shape[0] * raw_down.shape[1] * output_dtype.itemsize
        min_act_bytes = (
            _FUSED_GLU_DOWN_CKPT_MIN_ACT_BYTES
            if (active_recompute_scope() is not None and not is_adaptive_probe_active())
            else _FUSED_GLU_DOWN_MIN_ACT_BYTES
        )
        if act_bytes < min_act_bytes and not is_grouped_mm_replay_active():
            return None
        has_lora = bool(self._expert_adapters_enabled and "down_proj" in self._expert_lora_attrs)
        if has_lora:
            if getattr(self.expert_lora_dropout, "p", 0.0) != 0.0 or is_grouped_mm_replay_active():
                return None
            raw_la = self.down_proj_lora_A
            raw_lb = self.down_proj_lora_B
            if (
                not raw_la.is_cuda
                or not raw_lb.is_cuda
                or hasattr(raw_la, "_local_tensor")
                or hasattr(raw_lb, "_local_tensor")
                or not (raw_down.requires_grad or raw_la.requires_grad)
            ):
                return None
            return (
                raw_down.to(output_dtype),
                raw_la.to(output_dtype),
                raw_lb.to(output_dtype),
                float(self.expert_lora_scaling),
            )
        if not (raw_down.requires_grad or is_grouped_mm_replay_active()):
            return None
        return raw_down.to(output_dtype), None, None, 1.0

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor | None,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """The expert FFN over tokens sorted by expert; ``offs`` are their int32 group ends."""
        combine = self._fused_glu_mul
        if fused_glu_enabled() and type(combine) is GluCombine:
            down_ops = self._resolve_fused_down_operands(sorted_tokens, output_dtype)
            if down_ops is not None:
                down_w, down_la, down_lb, lora_scale = down_ops
                if self._stores_fused_glu:
                    gate_up = self._expert_proj(
                        sorted_tokens, "gate_up_proj", offs, output_dtype, recv_counts=recv_counts
                    )
                    del sorted_tokens
                    return fused_moe_packed_glu_down(
                        gate_up,
                        down_w,
                        offs,
                        combine,
                        recv_counts=recv_counts,
                        down_lora_a=down_la,
                        down_lora_b=down_lb,
                        lora_scaling=lora_scale,
                    )
                gate = self._expert_proj(sorted_tokens, "gate_proj", offs, output_dtype, recv_counts=recv_counts)
                up = self._expert_proj(sorted_tokens, "up_proj", offs, output_dtype, recv_counts=recv_counts)
                del sorted_tokens
                return fused_moe_separate_glu_down(
                    gate,
                    up,
                    down_w,
                    offs,
                    combine,
                    recv_counts=recv_counts,
                    down_lora_a=down_la,
                    down_lora_b=down_lb,
                    lora_scaling=lora_scale,
                )

        def _proj(x: torch.Tensor, attr: str) -> torch.Tensor:
            return self._expert_proj(x, attr, offs, output_dtype, recv_counts=recv_counts)

        tokens_box = [sorted_tokens]
        del sorted_tokens
        return self._glu_ffn(tokens_box.pop(), _proj)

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
        experts: torch.Tensor | None,
        weights: torch.Tensor,
        *,
        recv_counts: tuple[int, ...] | None,
    ):
        """``(sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map)`` over the valid local
        assignments; DeepEP's -1 padding is dropped (it would misalign the groups). At ``ep_size > 1`` the host-side
        counts size the sort, so it reads nothing back from the device."""
        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        # At ep_size > 1 DeepEP's ReplayDispatchFunction replays Pass-1's exact recv_topk_idx and recv_counts, so
        # Pass-2 GC can reuse Pass-1's integer sort tables and gather live weights directly. At ep_size == 1 routing
        # recomputes and near-tie flips would mispair Pass-1 tables with Pass-2 weights, so never replay at ep1.
        scope = active_recompute_scope() if self.ep_size > 1 else None
        if scope is not None and scope.grad_enabled:
            cache = scope.slot(self, "route_sort")
            if not scope.is_recompute:
                if experts is None:
                    raise RuntimeError(
                        f"{type(self).__name__}: grouped route_sort Pass-1 received recv_topk_idx=None."
                    )
                sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest = (
                    sort_routing_by_expert_with_replay(experts, weights, self.experts_per_rank, counts)
                )
                cached_eids = sorted_expert_ids if self._needs_sorted_expert_ids() else None
                cache["tables"] = (sorted_token_idx, cached_eids, offs, inv_map, dest, sorted_weights.shape[0])
            else:
                tables = cache.get("tables")
                if tables is None:
                    raise RuntimeError(
                        f"{type(self).__name__}: checkpoint recompute reached route_sort with no cached Pass-1 tables."
                    )
                sorted_token_idx, sorted_expert_ids, offs, inv_map, dest, n_valid = tables
                sorted_weights = replay_sorted_weights(weights, dest, n_valid)
        else:
            if experts is None:
                raise RuntimeError(
                    f"{type(self).__name__}: non-replay grouped route_sort received recv_topk_idx=None."
                )
            sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
                experts, weights, self.experts_per_rank, counts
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
        self,
        x: torch.Tensor,
        weight_attr: str,
        offs: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Grouped-GEMM expert projection ``x @ W[weight_attr]``, plus the LoRA delta where it is adapted."""
        out = self._expert_base_proj(x, weight_attr, offs, out_dtype, recv_counts=recv_counts)
        if self._expert_adapters_enabled and weight_attr in self._expert_lora_attrs:
            # Adapters stay bf16 under lowp: block-scaling along rank r is unrepresentable (r < block size).
            lora_a = getattr(self, f"{weight_attr}_lora_A").to(out_dtype)
            lora_b = getattr(self, f"{weight_attr}_lora_B").to(out_dtype)
            hidden = self._grouped_mm(self.expert_lora_dropout(x), lora_a, offs=offs, lowp=False)
            out = out + self.expert_lora_scaling * self._grouped_mm(hidden, lora_b, offs=offs, lowp=False)
        return out

    def _expert_base_proj(
        self,
        x: torch.Tensor,
        weight_attr: str,
        offs: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """``x @ W[weight_attr]`` over the base weight alone; a layer whose base is no parameter overrides it."""
        return self._grouped_mm(x, getattr(self, weight_attr).to(out_dtype), offs=offs, recv_counts=recv_counts)

    def _grouped_mm(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        *,
        offs: torch.Tensor | None = None,
        lowp: bool = True,
        recv_counts: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Grouped GEMM at this layer's quantization format; ``lowp=False`` keeps bf16 (the LoRA adapters).
        Expert biases are fused into the GLU / ``MoEWeightedUnpermute`` kernels, never the GEMM itself."""
        return expert_gemm(
            mat_a,
            mat_b,
            offs=offs,
            lowp=self._lowp if lowp else None,
            weight_cacheable=self._lowp_weight_cacheable,
            recv_counts=recv_counts,
        )

    def _compute_experts_loop(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor | None,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """The per-expert loop: :meth:`_expert_forward` per expert, outputs weighted and accumulated."""
        if tokens.shape[0] == 0:
            return torch.zeros((0, tokens.shape[-1]), device=tokens.device, dtype=output_dtype)
        if experts is None:
            raise RuntimeError(f"{type(self).__name__}: per-expert loop received recv_topk_idx=None.")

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
        return self._post_expert_ffn(self._glu_ffn(x, lambda t, attr: self._expert_proj_single(idx, t, attr)))

    @property
    def _stores_fused_glu(self) -> bool:
        """Whether the GLU halves are stored fused as ``gate_up_proj``, not apart (Qwen3, Bailing, any ETP run)."""
        return hasattr(self, "gate_up_proj")

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        """The GLU FFN through ``proj(x, weight_attr)`` on either stored layout, for the loop and grouped paths."""
        if self._stores_fused_glu:
            gate_up = proj(x, "gate_up_proj")
            del x
            act = self._glu_combine_packed(gate_up)
            del gate_up
            return proj(act, "down_proj")
        gate = proj(x, "gate_proj")
        up = proj(x, "up_proj")
        del x
        act = self._glu_combine(gate, up)
        del gate, up
        return proj(act, "down_proj")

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
