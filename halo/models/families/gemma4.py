"""Gemma 4 family patches: bit-exact single-pass Triton RoPE with fused ``[B, S, H, D] -> [B, H, S, D]`` transpose
and fused MoE router norm+scale+tail with atomic-free fp32 backward."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.fused_rotary import fused_rotary_bshd_to_bhsd, supports_fused_rotary, warm_fused_rotary_kernels
from halo.kernels.gemma4_router import (
    fused_gemma4_router_enabled,
    fused_gemma4_router_tail,
    supports_fused_gemma4_router,
    warm_gemma4_router_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

UPSTREAM_ATTENTION_FORWARD = modeling_gemma4.Gemma4TextAttention.forward
UPSTREAM_ROUTER_FORWARD = modeling_gemma4.Gemma4TextRouter.forward


def _apply_rotary_bshd_to_bhsd(states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if supports_fused_rotary(states, cos, sin):
        return fused_rotary_bshd_to_bhsd(states, cos, sin)
    return modeling_gemma4.apply_rotary_pos_emb(states, cos, sin, unsqueeze_dim=2).transpose(1, 2)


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
    """Upstream ``Gemma4TextAttention.forward`` with bit-exact fused RoPE + transpose on CUDA."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))
    query_states = _apply_rotary_bshd_to_bhsd(query_states, cos, sin)

    if self.is_kv_shared_layer:
        key_states, value_states = shared_kv_states[self.layer_type]
    else:
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states

        key_states = _apply_rotary_bshd_to_bhsd(self.k_norm(key_states), cos, sin)
        value_states = self.v_norm(value_states).transpose(1, 2)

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


def _gemma4_router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Upstream ``Gemma4TextRouter.forward`` fusing RMSNorm+scale and the atomic-free Triton router tail."""
    if hidden_states.is_cuda and fused_gemma4_router_enabled():
        weight = (self.scale * self.scalar_root_size).to(hidden_states.dtype)
        hidden_states = F.rms_norm(hidden_states, (self.hidden_size,), weight, self.eps)
    else:
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states * self.scale * self.scalar_root_size

    expert_scores = self.proj(hidden_states)
    if supports_fused_gemma4_router(expert_scores, self.per_expert_scale, self.config.top_k_experts):
        return fused_gemma4_router_tail(expert_scores, self.per_expert_scale, self.config.top_k_experts)

    router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * self.per_expert_scale[top_k_index]
    return router_probabilities, top_k_weights, top_k_index


def _warm_gemma4_kernels(model: torch.nn.Module) -> None:
    if not torch.cuda.is_available():
        return
    attn_cls = modeling_gemma4.Gemma4TextAttention
    router_cls = modeling_gemma4.Gemma4TextRouter
    head_dims: set[int] = set()
    router_shapes: set[tuple[int, int]] = set()
    dtype: torch.dtype | None = None
    device: torch.device | None = None
    for module in model.modules():
        if isinstance(module, attn_cls):
            head_dims.add(int(module.head_dim))
            weight = getattr(module.q_norm, "weight", None)
            if dtype is None and weight is not None and weight.is_cuda:
                dtype, device = weight.dtype, weight.device
        elif isinstance(module, router_cls):
            router_shapes.add((int(module.config.num_experts), int(module.config.top_k_experts)))
            weight = getattr(module, "per_expert_scale", None)
            if dtype is None and weight is not None and weight.is_cuda:
                dtype, device = weight.dtype, weight.device
    if device is not None and dtype is not None:
        if head_dims:
            warm_fused_rotary_kernels(tuple(head_dims), dtype=dtype, device=device)
        for num_experts, top_k in sorted(router_shapes):
            warm_gemma4_router_kernels(num_experts, top_k, dtype=dtype, device=device)


def apply_gemma4_patches() -> None:
    """Install Gemma 4's bit-exact fused RoPE attention and fused router forwards. Idempotent."""
    attn_cls = modeling_gemma4.Gemma4TextAttention
    if attn_cls.forward is not _gemma4_attention_forward:
        verify_upstream_parameters(
            attn_cls.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "shared_kv_states", "cache", "kwargs"),
            "_gemma4_attention_forward",
        )
        patch_layer_forward(attn_cls, _gemma4_attention_forward)
    router_cls = modeling_gemma4.Gemma4TextRouter
    if router_cls.forward is not _gemma4_router_forward:
        verify_upstream_parameters(
            router_cls.forward,
            ("self", "hidden_states"),
            "_gemma4_router_forward",
        )
        patch_layer_forward(router_cls, _gemma4_router_forward)
    register_kernel_warmup(_warm_gemma4_kernels)
