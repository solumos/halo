"""Toolkit patches for upstream GptOss modeling: drop neutralized sinks from FA3/FA4 ``s_aux`` onto the sink-less
kernel, and batch ``load_balancing_loss_func`` across layers for both transformers and Liger without ``F.one_hot``."""

from __future__ import annotations

import functools
import logging

import liger_kernel.transformers.model.gpt_oss as liger_gpt_oss_modeling
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling

from halo.env import uses_gpt_oss_bshd_rope, uses_gpt_oss_fused_qkv
from halo.kernels.bshd_rotary import (
    bshd_qk_half_rotary_inplace,
    bshd_qkv_half_rotary_inplace,
    supports_bshd_qk_rotary,
    supports_bshd_qkv_rotary,
)
from halo.kernels.histogram import sync_free_bincount, sync_free_masked_bincount
from halo.models.attention.gpt_oss_sinks import FLASH_SINK_ATTN_IMPLEMENTATIONS, SKIP_FLASH_SINKS_ATTR
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Kept for parity tests: this module is the only one that replaces them.
UPSTREAM_GPT_OSS_ATTENTION_FORWARD = gpt_oss_modeling.GptOssAttention.forward
UPSTREAM_LOAD_BALANCING_LOSS_FUNC = gpt_oss_modeling.load_balancing_loss_func
UPSTREAM_LIGER_LOAD_BALANCING_LOSS_FUNC = liger_gpt_oss_modeling.load_balancing_loss_func

_LOAD_BALANCING_PARAMS = ("gate_logits", "num_experts", "top_k", "attention_mask")


def _batched_load_balancing_loss_func(
    gate_logits: torch.Tensor | tuple[torch.Tensor, ...] | None,
    num_experts: int | None = None,
    top_k: int = 2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    """Switch-Transformer auxiliary load-balancing loss batched over all MoE layers in one softmax, one top-k, and
    one sync-free histogram, eliminating per-layer Python loops and Liger's ``F.one_hot`` allocation."""
    if not isinstance(gate_logits, tuple) or not gate_logits or gate_logits[0] is None:
        return 0

    compute_device = gate_logits[0].device
    num_layers = len(gate_logits)
    if num_experts is None:
        num_experts = gate_logits[0].shape[-1]

    concatenated = torch.cat([layer_gate.to(compute_device) for layer_gate in gate_logits], dim=0)
    routing_weights = F.softmax(concatenated, dim=-1)

    if attention_mask is None:
        with torch.no_grad():
            _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
            tokens_per_expert_sum = sync_free_bincount(selected_experts.reshape(-1), num_experts, dtype=torch.float32)
        router_prob_sum = routing_weights.sum(dim=0, dtype=torch.float32)
        total_rows: float | torch.Tensor = float(routing_weights.shape[0])
    else:
        mask_dev = attention_mask.reshape(-1).to(device=compute_device)
        num_tokens = mask_dev.numel()
        if routing_weights.shape[0] != num_layers * num_tokens:
            raise ValueError(
                f"attention_mask has {num_tokens} tokens, but {num_layers} gate_logits layers total "
                f"{routing_weights.shape[0]} rows (expected {num_layers * num_tokens})."
            )
        with torch.no_grad():
            _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
            if mask_dev.is_floating_point():
                flat_mask = mask_dev.to(dtype=torch.float32)
                repeated_weights = flat_mask.repeat(num_layers).repeat_interleave(top_k)
                tokens_per_expert_sum = sync_free_bincount(
                    selected_experts.reshape(-1), num_experts, dtype=torch.float32, weights=repeated_weights
                )
            else:
                flat_mask = (mask_dev != 0).to(dtype=torch.float32)
                tokens_per_expert_sum = sync_free_masked_bincount(
                    selected_experts, mask_dev, num_experts, dtype=torch.float32
                )
            total_rows = flat_mask.sum() * num_layers
        layer_prob_sum = routing_weights.view(num_layers, num_tokens, num_experts).sum(dim=0, dtype=torch.float32)
        router_prob_sum = flat_mask @ layer_prob_sum

    tokens_per_expert = tokens_per_expert_sum / total_rows
    router_prob_per_expert = router_prob_sum / total_rows
    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


_batched_load_balancing_loss_func._halo_batched_aux_loss = True


def _is_plain_linear(module: object) -> bool:
    return (
        type(module) is nn.Linear
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not module._backward_hooks
        and not module._backward_pre_hooks
    )


def _can_fuse_qkv(attn) -> bool:
    if not uses_gpt_oss_fused_qkv():
        return False
    q_proj, k_proj, v_proj = attn.q_proj, attn.k_proj, attn.v_proj
    if not (_is_plain_linear(q_proj) and _is_plain_linear(k_proj) and _is_plain_linear(v_proj)):
        return False
    qw, kw, vw = q_proj.weight, k_proj.weight, v_proj.weight
    if hasattr(qw, "_local_tensor") or hasattr(kw, "_local_tensor") or hasattr(vw, "_local_tensor"):
        return False
    if qw.dtype != kw.dtype or qw.dtype != vw.dtype or qw.device != kw.device or qw.device != vw.device:
        return False
    if q_proj.in_features != k_proj.in_features or q_proj.in_features != v_proj.in_features:
        return False
    qb, kb, vb = q_proj.bias, k_proj.bias, v_proj.bias
    if (qb is None) != (kb is None) or (qb is None) != (vb is None):
        return False
    if qb is not None:
        if hasattr(qb, "_local_tensor") or hasattr(kb, "_local_tensor") or hasattr(vb, "_local_tensor"):
            return False
        if qb.dtype != kb.dtype or qb.dtype != vb.dtype or qb.device != kb.device or qb.device != vb.device:
            return False
    return True


def patch_gpt_oss_attention_sinks_fast_path() -> None:
    """Pass ``s_aux=None`` to FA3/FA4 when sinks are neutralized, dispatching the faster sink-less kernel and skipping
    per-layer ``s_aux.to(query.dtype)`` casts while keeping ``attn.sinks`` as a frozen parameter."""
    attn_cls = gpt_oss_modeling.GptOssAttention
    if getattr(attn_cls.forward, "_halo_sinks_fast_path", False):
        return
    original_forward = attn_cls.forward
    verify_upstream_parameters(
        original_forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "patch_gpt_oss_attention_sinks_fast_path",
    )

    @takes_legacy_cache_names
    @functools.wraps(original_forward)
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings
        use_bshd_rope = hidden_states.is_cuda and uses_gpt_oss_bshd_rope()

        if _can_fuse_qkv(self):
            q_proj, k_proj, v_proj = self.q_proj, self.k_proj, self.v_proj
            w_qkv = torch.cat((q_proj.weight, k_proj.weight, v_proj.weight), dim=0)
            b_qkv = torch.cat((q_proj.bias, k_proj.bias, v_proj.bias), dim=0) if q_proj.bias is not None else None
            qkv = F.linear(hidden_states, w_qkv, b_qkv)
            q_size, k_size, v_size = q_proj.out_features, k_proj.out_features, v_proj.out_features
            n_heads_q = q_size // self.head_dim
            n_heads_k = k_size // self.head_dim
            if use_bshd_rope and supports_bshd_qkv_rotary(qkv, cos, sin, n_heads_q, n_heads_k, self.head_dim):
                qkv = bshd_qkv_half_rotary_inplace(qkv, cos, sin, n_heads_q, n_heads_k, self.head_dim)
                q_flat, k_flat, v_flat = qkv.split((q_size, k_size, v_size), dim=-1)
                query_states = q_flat.view(hidden_shape).transpose(1, 2)
                key_states = k_flat.view(hidden_shape).transpose(1, 2)
                value_states = v_flat.view(hidden_shape).transpose(1, 2)
            else:
                q_flat, k_flat, v_flat = qkv.split((q_size, k_size, v_size), dim=-1)
                query_states, key_states = gpt_oss_modeling.apply_rotary_pos_emb(
                    q_flat.view(hidden_shape).transpose(1, 2),
                    k_flat.view(hidden_shape).transpose(1, 2),
                    cos,
                    sin,
                )
                value_states = v_flat.view(hidden_shape).transpose(1, 2)
        else:
            q_bshd = self.q_proj(hidden_states).view(hidden_shape)
            k_bshd = self.k_proj(hidden_states).view(hidden_shape)
            v_bshd = self.v_proj(hidden_states).view(hidden_shape)
            if use_bshd_rope and supports_bshd_qk_rotary(q_bshd, k_bshd, cos, sin):
                q_bshd, k_bshd = bshd_qk_half_rotary_inplace(q_bshd, k_bshd, cos, sin)
                query_states = q_bshd.transpose(1, 2)
                key_states = k_bshd.transpose(1, 2)
            else:
                query_states, key_states = gpt_oss_modeling.apply_rotary_pos_emb(
                    q_bshd.transpose(1, 2), k_bshd.transpose(1, 2), cos, sin
                )
            value_states = v_bshd.transpose(1, 2)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attn_impl = self.config._attn_implementation
        attention_interface = gpt_oss_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            attn_impl, gpt_oss_modeling.eager_attention_forward
        )
        skip_sinks = getattr(self, SKIP_FLASH_SINKS_ATTR, False) and attn_impl in FLASH_SINK_ATTN_IMPLEMENTATIONS
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            s_aux=None if skip_sinks else self.sinks,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    forward._halo_sinks_fast_path = True
    patch_layer_forward(attn_cls, forward)
    if is_global_main_process():
        logger.info("Patched GptOssAttention.forward to drop neutralized sinks on FA3/FA4")


def patch_gpt_oss_load_balancing_loss() -> None:
    """Replace both transformers' and Liger's ``load_balancing_loss_func`` with the batched sync-free version."""
    patched = False
    for module in (gpt_oss_modeling, liger_gpt_oss_modeling):
        current = module.load_balancing_loss_func
        if getattr(current, "_halo_batched_aux_loss", False):
            continue
        verify_upstream_parameters(current, _LOAD_BALANCING_PARAMS, "patch_gpt_oss_load_balancing_loss")
        module.load_balancing_loss_func = _batched_load_balancing_loss_func
        patched = True
    if patched and is_global_main_process():
        logger.info("Patched GptOss load_balancing_loss_func (transformers + Liger) with batched sync-free kernel")


def apply_gpt_oss_patches() -> None:
    patch_gpt_oss_attention_sinks_fast_path()
    patch_gpt_oss_load_balancing_loss()
