"""Gemma 4 family patches: fused single-pass Triton QK-norm + RoPE on ``Gemma4TextAttention`` and privatized
atomic-free ``per_expert_scale`` gather/backward on ``Gemma4TextRouter``."""

from __future__ import annotations

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.fused_qk_norm_rope import (
    fused_qk_norm_rope,
    supports_fused_qk_norm_rope,
    warm_fused_qk_norm_rope_kernels,
)
from halo.kernels.indexed_scale import indexed_scale, warm_indexed_scale_kernels
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

UPSTREAM_ATTENTION_FORWARD = modeling_gemma4.Gemma4TextAttention.forward
UPSTREAM_ROUTER_FORWARD = modeling_gemma4.Gemma4TextRouter.forward


def _apply_norm_and_rope(
    states: torch.Tensor,
    norm: torch.nn.Module,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    weight = getattr(norm, "weight", None) if getattr(norm, "with_scale", True) else None
    if weight is not None and supports_fused_qk_norm_rope(states, weight, cos, sin):
        eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
        return fused_qk_norm_rope(states, weight, cos, sin, eps)
    return modeling_gemma4.apply_rotary_pos_emb(norm(states), cos, sin, unsqueeze_dim=2)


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
    """Upstream ``Gemma4TextAttention.forward`` with fused single-pass QK-norm + RoPE on CUDA."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings

    query_states = self.q_proj(hidden_states).view(hidden_shape)
    query_states = _apply_norm_and_rope(query_states, self.q_norm, cos, sin).transpose(1, 2)

    if self.is_kv_shared_layer:
        key_states, value_states = shared_kv_states[self.layer_type]
    else:
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states

        key_states = _apply_norm_and_rope(key_states, self.k_norm, cos, sin).transpose(1, 2)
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


def _gemma4_router_forward(self, hidden_states: torch.Tensor):
    """Upstream ``Gemma4TextRouter.forward`` with privatized Triton ``per_expert_scale`` gather/backward."""
    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states * self.scale * self.scalar_root_size
    expert_scores = self.proj(hidden_states)
    router_probabilities = torch.nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = indexed_scale(top_k_weights, self.per_expert_scale, top_k_index)
    return router_probabilities, top_k_weights, top_k_index


def _warm_gemma4_kernels(model: torch.nn.Module) -> None:
    if not torch.cuda.is_available():
        return
    attn_cls = modeling_gemma4.Gemma4TextAttention
    router_cls = modeling_gemma4.Gemma4TextRouter
    head_dims: set[int] = set()
    dtype: torch.dtype | None = None
    device: torch.device | None = None
    has_router = False
    for module in model.modules():
        if isinstance(module, attn_cls):
            head_dims.add(int(module.head_dim))
            weight = getattr(module.q_norm, "weight", None)
            if dtype is None and weight is not None and weight.is_cuda:
                dtype, device = weight.dtype, weight.device
        elif isinstance(module, router_cls):
            has_router = True
            if dtype is None and module.per_expert_scale.is_cuda:
                dtype, device = module.per_expert_scale.dtype, module.per_expert_scale.device
    if device is None or dtype is None:
        return
    if head_dims:
        warm_fused_qk_norm_rope_kernels(tuple(head_dims), dtype=dtype, device=device)
    if has_router:
        warm_indexed_scale_kernels(dtype=dtype, device=device)


def apply_gemma4_patches() -> None:
    """Install Gemma 4's fused QK-norm+RoPE attention and privatized router scale forwards. Idempotent."""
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
        verify_upstream_parameters(router_cls.forward, ("self", "hidden_states"), "_gemma4_router_forward")
        patch_layer_forward(router_cls, _gemma4_router_forward)

    register_kernel_warmup(_warm_gemma4_kernels)
