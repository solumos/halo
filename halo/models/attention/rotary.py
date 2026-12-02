"""Installs single-launch Triton RoPE on families whose ``apply_rotary_pos_emb`` Liger leaves eager (single-tensor
Gemma 4 and leading-partial Qwen3.5 / Qwen3-Next / Zaya / Laguna)."""

from __future__ import annotations

import importlib
import logging

from halo.kernels.rotary import fused_rotary_pos_emb, fused_rotary_pos_emb_single
from halo.models.introspection.config_access import config_sources
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Families whose transformers modeling module implements standard half-split ``rotate_half`` (single-tensor or
# leading-partial Q/K) and runs eager because upstream Liger only swaps full-width Q/K rotary.
_ROTARY_PATCH_SPECS: tuple[tuple[frozenset[str], str, object], ...] = (
    (frozenset({"gemma4", "gemma4_text"}), "transformers.models.gemma4.modeling_gemma4", fused_rotary_pos_emb_single),
    (
        frozenset({"qwen3_5_moe", "qwen3_5_moe_text"}),
        "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
        fused_rotary_pos_emb,
    ),
    (frozenset({"qwen3_5", "qwen3_5_text"}), "transformers.models.qwen3_5.modeling_qwen3_5", fused_rotary_pos_emb),
    (frozenset({"qwen3_next"}), "transformers.models.qwen3_next.modeling_qwen3_next", fused_rotary_pos_emb),
    (frozenset({"zaya"}), "transformers.models.zaya.modeling_zaya", fused_rotary_pos_emb),
    (frozenset({"laguna"}), "transformers.models.laguna.modeling_laguna", fused_rotary_pos_emb),
)


def apply_fused_rotary_patches(model_config) -> list[str]:
    """Swap ``apply_rotary_pos_emb`` on matching families to our single-launch Triton RoPE. Idempotent."""
    model_types = {getattr(source, "model_type", None) for source in config_sources(model_config)}
    patched: list[str] = []
    for targets, module_path, replacement in _ROTARY_PATCH_SPECS:
        if not (model_types & targets):
            continue
        module = importlib.import_module(module_path)
        if getattr(module, "apply_rotary_pos_emb", None) is not replacement:
            module.apply_rotary_pos_emb = replacement
            patched.append(module_path.rsplit(".", 1)[-1])
    if patched and is_global_main_process():
        logger.info(f"Installed fused Triton RoPE on {', '.join(patched)}")
    return patched
