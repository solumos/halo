"""EP layer for Mistral4 MoE: group-limited routing with a softmax score and no correction bias."""

from __future__ import annotations

import torch

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.models.moe.family_specs import MISTRAL4


class EPMistral4MoELayer(EPGroupLimitedMoELayerBase):
    HF_MODULE_NAMES = ("Mistral4MoE",)
    FAMILY = MISTRAL4
    _SUPPORTS_COMBINE_REPLAY_SKIP = True
    # Bypasses ``Mistral4TopkRouter.forward`` (which repeats group-limited top-k); the modeling has no aux loss.
    SEVERS_AUX_LOSS = True
    _ROUTING_SCORE_KIND = "softmax"

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """``Mistral4TopkRouter.forward`` computes ``F.linear(flat, self.weight)`` then throws away top-k we recompute."""
        return self._linear_router_logits(flat)
