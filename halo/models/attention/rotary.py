"""Installs single-launch Triton RoPE on families whose rotary Liger leaves eager (single-tensor Gemma 4, leading-partial
Qwen3.5 / Qwen3-Next / Zaya / Laguna / Step-3.7, full-width Muse Spark / Muse Glimmer, and MLA Mistral 4 /
GLM-4.7-Flash)."""

from __future__ import annotations

import importlib
import logging

from halo.kernels.rotary import fused_rotary_pos_emb, fused_rotary_pos_emb_interleave, fused_rotary_pos_emb_single
from halo.models.introspection.config_access import config_sources
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Families whose transformers modeling module runs eager rotary because upstream Liger only swaps full-width Q/K
# half-split RoPE: ``(model_types, modeling_module, attribute_name, replacement)``.
_ROTARY_PATCH_SPECS: tuple[tuple[frozenset[str], str, str, object], ...] = (
    (
        frozenset({"gemma4", "gemma4_text"}),
        "transformers.models.gemma4.modeling_gemma4",
        "apply_rotary_pos_emb",
        fused_rotary_pos_emb_single,
    ),
    (
        frozenset({"qwen3_5_moe", "qwen3_5_moe_text"}),
        "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
        "apply_rotary_pos_emb",
        fused_rotary_pos_emb,
    ),
    (
        frozenset({"qwen3_5", "qwen3_5_text"}),
        "transformers.models.qwen3_5.modeling_qwen3_5",
        "apply_rotary_pos_emb",
        fused_rotary_pos_emb,
    ),
    (
        frozenset({"qwen3_next"}),
        "transformers.models.qwen3_next.modeling_qwen3_next",
        "apply_rotary_pos_emb",
        fused_rotary_pos_emb,
    ),
    (frozenset({"zaya"}), "transformers.models.zaya.modeling_zaya", "apply_rotary_pos_emb", fused_rotary_pos_emb),
    (
        frozenset({"laguna"}),
        "transformers.models.laguna.modeling_laguna",
        "apply_rotary_pos_emb",
        fused_rotary_pos_emb,
    ),
    (
        frozenset({"muse_spark", "muse_spark_text"}),
        "transformers.models.muse_spark.modeling_muse_spark",
        "apply_rotary_pos_emb",
        fused_rotary_pos_emb,
    ),
    (
        frozenset({"muse_glimmer", "muse_glimmer_text"}),
        "transformers.models.muse_glimmer.modeling_muse_glimmer",
        "apply_rotary_pos_emb",
        fused_rotary_pos_emb,
    ),
    (
        frozenset({"step3p7", "step3p5"}),
        "transformers.models.step3p7.modeling_step3p7",
        "apply_rotary_pos_emb",
        fused_rotary_pos_emb,
    ),
    (
        frozenset({"mistral4"}),
        "transformers.models.mistral4.modeling_mistral4",
        "apply_rotary_pos_emb",
        fused_rotary_pos_emb,
    ),
    (
        frozenset({"mistral4"}),
        "transformers.models.mistral4.modeling_mistral4",
        "apply_rotary_pos_emb_interleave",
        fused_rotary_pos_emb_interleave,
    ),
    (
        frozenset({"glm4_moe_lite"}),
        "transformers.models.glm4_moe_lite.modeling_glm4_moe_lite",
        "apply_rotary_pos_emb",
        fused_rotary_pos_emb,
    ),
    (
        frozenset({"glm4_moe_lite"}),
        "transformers.models.glm4_moe_lite.modeling_glm4_moe_lite",
        "apply_rotary_pos_emb_interleave",
        fused_rotary_pos_emb_interleave,
    ),
)


def apply_fused_rotary_patches(model_config) -> list[str]:
    """Swap eager rotary functions on matching families to our single-launch Triton RoPE. Idempotent."""
    model_types = {getattr(source, "model_type", None) for source in config_sources(model_config)}
    patched: list[str] = []
    for targets, module_path, attr_name, replacement in _ROTARY_PATCH_SPECS:
        if not (model_types & targets):
            continue
        module = importlib.import_module(module_path)
        if getattr(module, attr_name, None) is not replacement:
            setattr(module, attr_name, replacement)
            patched.append(f"{module_path.rsplit('.', 1)[-1]}.{attr_name}")
    if patched and is_global_main_process():
        logger.info(f"Installed fused Triton RoPE on {', '.join(patched)}")
    return patched
