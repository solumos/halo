"""Gemma 4 family patches: exact-IEEE fused QK-norm + RoPE and weightless V-norm with ``[B, S, H, D] -> [B, H, S, D]``
transpose on ``Gemma4TextAttention``."""

from __future__ import annotations

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.fused_rotary import (
    fused_qk_norm_rotary_bshd_to_bhsd,
    fused_rms_norm_bshd_to_bhsd,
    fused_rotary_bshd_to_bhsd,
    supports_fused_qk_norm_rotary,
    supports_fused_rms_norm_transpose,
    supports_fused_rotary,
    warm_fused_rotary_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

UPSTREAM_ATTENTION_FORWARD = modeling_gemma4.Gemma4TextAttention.forward


def _norm_eps(norm: torch.nn.Module) -> float:
    return float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))


def _apply_norm_and_rotary_bshd_to_bhsd(
    states: torch.Tensor, norm: torch.nn.Module, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    weight = getattr(norm, "weight", None) if getattr(norm, "with_scale", True) else None
    if weight is not None and supports_fused_qk_norm_rotary(states, weight, cos, sin):
        return fused_qk_norm_rotary_bshd_to_bhsd(states, weight, cos, sin, _norm_eps(norm))
    normed = norm(states)
    if supports_fused_rotary(normed, cos, sin):
        return fused_rotary_bshd_to_bhsd(normed, cos, sin)
    return modeling_gemma4.apply_rotary_pos_emb(normed, cos, sin, unsqueeze_dim=2).transpose(1, 2)


def _apply_value_norm_bshd_to_bhsd(states: torch.Tensor, norm: torch.nn.Module) -> torch.Tensor:
    if not getattr(norm, "with_scale", True) and supports_fused_rms_norm_transpose(states):
        return fused_rms_norm_bshd_to_bhsd(states, _norm_eps(norm))
    return norm(states).transpose(1, 2)


@takes_legacy_cache_names
def _gemma4_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    shared_kv_states,
    cache=None,
    **kwargs,
):
    """Upstream ``Gemma4TextAttention.forward`` with exact-IEEE fused QK-norm+RoPE and V-norm+transpose on CUDA."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings

    query_states = _apply_norm_and_rotary_bshd_to_bhsd(self.q_proj(hidden_states).view(hidden_shape), self.q_norm, cos, sin)

    if self.is_kv_shared_layer:
        key_states, value_states = shared_kv_states[self.layer_type]
    else:
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states

        key_states = _apply_norm_and_rotary_bshd_to_bhsd(key_states, self.k_norm, cos, sin)
        value_states = _apply_value_norm_bshd_to_bhsd(value_states, self.v_norm)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    if self.store_full_length_kv:
        shared_kv_states[self.layer_type] = key_states, value_states

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_gemma4.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _warm_gemma4_kernels(model: torch.nn.Module) -> None:
    if not torch.cuda.is_available():
        return
    attn_cls = modeling_gemma4.Gemma4TextAttention
    head_dims: set[int] = set()
    dtype: torch.dtype | None = None
    device: torch.device | None = None
    for module in model.modules():
        if isinstance(module, attn_cls):
            head_dims.add(int(module.head_dim))
            weight = getattr(module.q_norm, "weight", None)
            if dtype is None and weight is not None and weight.is_cuda:
                dtype, device = weight.dtype, weight.device
    if device is not None and dtype is not None and head_dims:
        warm_fused_rotary_kernels(tuple(head_dims), dtype=dtype, device=device)


def apply_gemma4_patches() -> None:
    """Install Gemma 4's exact-IEEE fused QK-norm+RoPE and V-norm+transpose attention forward. Idempotent."""
    attn_cls = modeling_gemma4.Gemma4TextAttention
    if attn_cls.forward is not _gemma4_attention_forward:
        verify_upstream_parameters(
            attn_cls.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "shared_kv_states", "cache", "kwargs"),
            "_gemma4_attention_forward",
        )
        patch_layer_forward(attn_cls, _gemma4_attention_forward)
    register_kernel_warmup(_warm_gemma4_kernels)
