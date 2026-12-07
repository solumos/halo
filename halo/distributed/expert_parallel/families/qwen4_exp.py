"""EP layer for Qwen3.8-Flash-Next (``qwen4_exp``): Qwen3-Next's router contract over Qwen3.5-MoE's block."""

from __future__ import annotations

from halo.distributed.expert_parallel.families.qwen3_next import EPQwen3NextMoELayer
from halo.models.moe.family_specs import QWEN4_EXP


class EPQwen4ExpMoELayer(EPQwen3NextMoELayer):
    HF_MODULE_NAMES = ("Qwen4ExpTextSparseMoeBlock",)
    FAMILY = QWEN4_EXP
    # Overrides EPQwen3_5MoELayer: Qwen4Exp applies learned hyper-connection injection gates to the MoE output.
    _SUPPORTS_COMBINE_REPLAY_SKIP = False
