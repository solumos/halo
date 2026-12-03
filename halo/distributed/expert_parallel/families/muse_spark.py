"""EP layer for Muse Spark: sigmoid-routed experts on a latent, each expert's output normalized before its routing
weight."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.muse_spark import (
    MAX_FUSED_POST_EXPERT_HIDDEN,
    input_scaled_rms_norm_weighted_unpermute,
    warm_post_expert_unpermute,
)
from halo.models.families.muse_spark import uses_muse_spark_kernels
from halo.models.moe.family_specs import MUSE_SPARK


class EPMuseSparkMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``MuseSparkMoE``. ``MuseSparkTopkRouter`` scales its fp32 logits by ``output_multiplier``, selects
    top-k on ``sigmoid`` plus ``e_score_correction_bias`` and renormalizes the unbiased scores: the group-limited template
    at one group. Routing reads the hidden state; ``pre_expert_proj`` and ``pre_expert_norm`` take it to the latent the
    wire and the experts run at, and ``post_expert_proj`` takes the combine back. ``experts.post_expert_norm``, one weight
    shared by every expert, normalizes each (token, expert) output before its routing weight. It keeps its hub path under
    an ``experts`` container of its own, which holds nothing else."""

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
        """The latent ``gate_up_proj [E, 2M, H_moe]`` reads; the router's input width is the hidden state's, which
        never reaches the wire."""
        return cls._require_fused_experts(experts).gate_up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.pre_expert_proj = original_layer.pre_expert_proj
        self.pre_expert_norm = original_layer.pre_expert_norm
        self.post_expert_proj = original_layer.post_expert_proj
        self.experts = nn.ModuleDict({"post_expert_norm": experts.post_expert_norm})

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 and scaled, as the upstream router; the weight is upcast too, since a loader may have cast it to the
        run dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            logits = F.linear(flat.float(), self.gate.weight.float())
        return logits * self.gate.output_multiplier

    def _post_expert_ffn(self, y_raw: torch.Tensor) -> torch.Tensor:
        return self.experts.post_expert_norm(y_raw)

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
        y_raw: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        y_cast = y_raw.to(output_dtype)
        if self._can_fuse_post_expert_unpermute(y_cast):
            norm = self.experts.post_expert_norm
            return input_scaled_rms_norm_weighted_unpermute(
                y_cast, norm.weight, sorted_weights.to(output_dtype), sorted_token_idx, inv_map, norm.eps
            )
        return super()._post_expert_and_unpermute(y_raw, sorted_weights, sorted_token_idx, inv_map, output_dtype)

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
