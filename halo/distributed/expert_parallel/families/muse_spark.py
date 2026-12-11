"""EP layer for Muse Spark: sigmoid-routed experts on a latent, each expert's output normalized before its routing
weight."""

from __future__ import annotations

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.routing import fp32_router_linear
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.muse_spark import (
    MAX_FUSED_POST_EXPERT_HIDDEN,
    input_scaled_rms_norm_weighted_unpermute,
    replay_frozen_sigmoid_router,
    replay_input_scaled_rms_norm_weighted_unpermute,
    split3_bf16_weight,
    split3_fp32_linear,
    warm_post_expert_unpermute,
    warm_split3_router,
)
from halo.models.families.muse_spark import uses_muse_spark_kernels
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import MUSE_SPARK


class EPMuseSparkMoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """EP layer for ``MuseSparkMoE``. ``MuseSparkTopkRouter`` scales its fp32 logits by ``output_multiplier``, selects
    top-k on ``sigmoid`` plus ``e_score_correction_bias`` and renormalizes the unbiased scores: the group-limited template
    at one group. Routing reads the hidden state; ``pre_expert_proj`` and ``pre_expert_norm`` take it to the latent the
    wire and the experts run at, and ``post_expert_proj`` takes the combine back. ``experts.post_expert_norm``, one weight
    shared by every expert, normalizes each (token, expert) output before its routing weight. It keeps its hub path under
    an ``experts`` container of its own, which holds nothing else. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the NVFP4 release's layout."""

    HF_MODULE_NAMES = ("MuseSparkMoE",)
    FAMILY = MUSE_SPARK

    # The router module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")
    # ``MuseSparkTopkRouter.norm_topk_prob_eps``.
    _TOPK_WEIGHT_NORM_EPS = 1e-15

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent ``down_proj [E, H_moe, M]`` writes, whose width a packed bank (``[E, H_moe, M/2]``) keeps; the
        router's input width is the hidden state's, which never reaches the wire."""
        return cls._require_fused_experts(experts).down_proj.shape[1]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.pre_expert_proj = original_layer.pre_expert_proj
        self.pre_expert_norm = original_layer.pre_expert_norm
        self.post_expert_proj = original_layer.post_expert_proj
        self.experts = nn.ModuleDict({"post_expert_norm": experts.post_expert_norm})
        self._split3_router_cache: tuple[int, int, torch.device, torch.Tensor] | None = None

    def _can_use_split3_router(self, flat: torch.Tensor) -> bool:
        w = self.gate.weight
        return (
            uses_muse_spark_kernels()
            and flat.is_cuda
            and flat.dtype == torch.bfloat16
            and w.dtype == torch.float32
            and not w.requires_grad
            and w.shape[0] <= 1024
            and type(w) in (nn.Parameter, torch.Tensor)
            and not hasattr(w, "_local_tensor")
        )

    def _get_split3_router_weight(self) -> torch.Tensor:
        w = self.gate.weight
        key = (w._version, w.data_ptr(), w.device)
        cached = self._split3_router_cache
        if cached is None or cached[:3] != key:
            w_cat3 = split3_bf16_weight(w.detach())
            self._split3_router_cache = (*key, w_cat3)
            return w_cat3
        return cached[3]

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 and scaled, as the upstream router; uses exact 3-split BF16 Tensor-Core GEMM when the fp32 router
        weight is frozen on CUDA."""
        if self._can_use_split3_router(flat):
            return split3_fp32_linear(flat, self._get_split3_router_weight(), float(self.gate.output_multiplier))
        logits = fp32_router_linear(flat, self._unsharded_router_weight(), force_fp32=True)
        return logits * self.gate.output_multiplier

    def _route_hidden_states(self, flat: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        scope = active_recompute_scope()
        can_replay = (
            scope is not None
            and scope.grad_enabled
            and self._forced_topk_indices is None
            and self.n_group == 1
            and self.norm_topk_prob
            and self._can_use_split3_router(flat)
        )
        if not can_replay:
            return super()._route_hidden_states(flat, **kwargs)
        slot = scope.slot(self, "router_replay")
        if scope.is_recompute and "topk_indices" in slot:
            w_cat3 = self._get_split3_router_weight()
            topk_indices = slot["topk_indices"].long()
            topk_weights = replay_frozen_sigmoid_router(
                flat,
                w_cat3,
                topk_indices,
                slot["raw_topk_scores"],
                float(self.gate.output_multiplier),
                self.routed_scaling_factor,
                self._TOPK_WEIGHT_NORM_EPS,
            )
            return topk_indices, topk_weights
        # Populate the Pass-2 replay cache only under reentrant GC (Pass 1 runs with grad disabled). Under
        # non-reentrant GC / PP, Pass 1 runs with grad enabled and must save the exact same tensors as Pass 2.
        if not scope.is_recompute and not torch.is_grad_enabled():
            logits = self._router_logits(flat).float()
            scores = self._routing_scores(logits)
            topk_indices = torch.topk(self._selection_scores(scores), k=self.top_k, dim=-1, sorted=False)[1]
            raw_topk_scores = scores.gather(1, topk_indices)
            topk_weights = self._renormalize_topk_weights(raw_topk_scores) * self.routed_scaling_factor
            slot["topk_indices"] = topk_indices.detach().to(torch.int16)
            slot["raw_topk_scores"] = raw_topk_scores.detach()
            return topk_indices, topk_weights
        return super()._route_hidden_states(flat, **kwargs)

    def _post_expert_ffn(self, expert_out: torch.Tensor) -> torch.Tensor:
        return self.experts.post_expert_norm(expert_out)

    def _can_fuse_post_expert_unpermute(self, y_raw: torch.Tensor) -> bool:
        norm = self.experts.post_expert_norm
        weight = norm.weight
        return (
            uses_muse_spark_kernels()
            and y_raw.is_cuda
            and y_raw.numel() > 0
            and y_raw.shape[-1] <= MAX_FUSED_POST_EXPERT_HIDDEN
            and y_raw.shape[-1] == weight.numel()
            and y_raw.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and type(weight) in (nn.Parameter, torch.Tensor)
            and not hasattr(weight, "_local_tensor")
            and not (
                norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks or norm._backward_pre_hooks
            )
        )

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
        y_cast = expert_out.to(output_dtype)
        if padded_hidden is None and down_bias is None and self._can_fuse_post_expert_unpermute(y_cast):
            norm = self.experts.post_expert_norm
            scope = active_recompute_scope()
            can_replay = (
                scope is not None
                and scope.grad_enabled
                and self.ep_size > 1
                and self.expert_tp_size == 1
                and not norm.weight.requires_grad
            )
            if can_replay:
                slot = scope.slot(self, "post_expert_rstd")
                if scope.is_recompute and "rstd" in slot:
                    return replay_input_scaled_rms_norm_weighted_unpermute(
                        y_cast,
                        norm.weight,
                        sorted_weights.to(output_dtype),
                        sorted_token_idx,
                        slot["rstd"],
                        n_out=inv_map.shape[0],
                    )
                # Populate rstd_slot only under reentrant GC (Pass 1 runs with grad disabled) so non-reentrant GC / PP
                # executes identical autograd Functions in Pass 1 and Pass 2.
                record_slot = slot if (not scope.is_recompute and not torch.is_grad_enabled()) else None
                return input_scaled_rms_norm_weighted_unpermute(
                    y_cast,
                    norm.weight,
                    sorted_weights.to(output_dtype),
                    sorted_token_idx,
                    inv_map,
                    norm.eps,
                    rstd_slot=record_slot,
                )
            return input_scaled_rms_norm_weighted_unpermute(
                y_cast, norm.weight, sorted_weights.to(output_dtype), sorted_token_idx, inv_map, norm.eps
            )
        return super()._post_expert_and_unpermute(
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

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        was_warmed = self._expert_kernels_warmed
        super()._warm_expert_kernels(device, dtype, hidden, top_k)
        if not was_warmed and self._use_grouped_mm and uses_muse_spark_kernels() and device.type == "cuda":
            norm = self.experts.post_expert_norm
            with (
                torch.inference_mode(False),
                torch.enable_grad(),
                torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
            ):
                warm_post_expert_unpermute(hidden, top_k, device, dtype, norm.weight.dtype, float(norm.eps))
                warm_split3_router(self.num_experts, self.gate.weight.shape[1], device)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        latent = self.pre_expert_norm(self.pre_expert_proj(flat))
        return self.post_expert_proj(super()._dispatch_compute_combine(latent, experts, weights, input_dtype))

    def _compute_experts(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """The expert outputs plus a zero reading a trainable ``post_expert_norm``: a rank whose experts received no
        token still takes its gradient, and fires its DP-average hook between the combine's backward and the
        dispatch's, as a rank that received tokens does. A term past the combine would run first in that rank's
        backward, so its all-reduce would wait on peers still inside DeepEP's combine."""
        output = super()._compute_experts(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        weight = self.experts.post_expert_norm.weight
        if not (weight.requires_grad and torch.is_grad_enabled()):
            return output
        return output + (weight.sum() * 0).to(output.dtype)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [
                ("pre_expert_proj", self.pre_expert_proj),
                ("pre_expert_norm", self.pre_expert_norm),
                ("post_expert_proj", self.post_expert_proj),
                ("experts", self.experts),
            ]
        )
