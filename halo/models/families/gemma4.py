"""Gemma 4 family patches: bit-exact fused Q+K Triton RoPE with layout transpose, fused ``gate_proj``+``up_proj``
dense MLP, hybrid 0-ULP triple-RMSNorm (unweighted router norm), and opt-in dense-MLP/EP side-stream overlap."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4 import modeling_gemma4

from halo.env import uses_gemma4_fused_gate_up, uses_gemma4_mlp_overlap
from halo.kernels.fused_glu import GluCombine
from halo.kernels.fused_rotary import (
    fused_rotary_bshd_to_bhsd,
    fused_rotary_qk_bshd_to_bhsd,
    supports_fused_rotary,
    warm_fused_rotary_kernels,
)
from halo.kernels.gemma4_norms import supports_triple_rmsnorm, triple_rmsnorm, warm_gemma4_norm_kernels
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

UPSTREAM_ATTENTION_FORWARD = modeling_gemma4.Gemma4TextAttention.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_gemma4.Gemma4TextDecoderLayer.forward

# Below 2,048 tokens, concatenating [gate_proj.weight; up_proj.weight] (~48 MB) outweighs the saved activation read.
_FUSED_GATE_UP_MIN_ROWS = 2048
_GLU_MUL_ATTR = "_halo_glu_mul"

_mlp_overlap_streams: dict[int, torch.cuda.Stream] = {}


def _get_mlp_overlap_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _mlp_overlap_streams.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=idx)
        _mlp_overlap_streams[idx] = stream
    return stream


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
    """Upstream ``Gemma4TextAttention.forward`` with bit-exact fused Q+K RoPE + transpose on CUDA."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))

    if self.is_kv_shared_layer:
        query_states = _apply_rotary_bshd_to_bhsd(query_states, cos, sin)
        key_states, value_states = shared_kv_states[self.layer_type]
    else:
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states

        key_normed = self.k_norm(key_states)
        query_states, key_states = fused_rotary_qk_bshd_to_bhsd(query_states, key_normed, cos, sin)
        value_states = self.v_norm(value_states).transpose(1, 2)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    if self.store_full_length_kv:
        shared_kv_states[self.layer_type] = key_states, value_states

    impl = self.config._attn_implementation
    if self.__dict__.get("_halo_attn_impl") == impl:
        attention_interface = self.__dict__["_halo_attn_fn"]
    else:
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(impl, modeling_gemma4.eager_attention_forward)
        self.__dict__["_halo_attn_impl"] = impl
        self.__dict__["_halo_attn_fn"] = attention_interface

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


def _run_gemma4_mlp(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run ``Gemma4TextMLP`` with fused ``[gate_proj; up_proj]`` + ``GluCombine.packed`` on large CUDA batches."""
    if x.is_cuda and uses_gemma4_fused_gate_up() and (x.numel() // x.shape[-1]) >= _FUSED_GATE_UP_MIN_ROWS:
        gate = getattr(mlp, "gate_proj", None)
        up = getattr(mlp, "up_proj", None)
        combine = getattr(mlp, _GLU_MUL_ATTR, None)
        if (
            type(gate) is nn.Linear
            and type(up) is nn.Linear
            and isinstance(combine, GluCombine)
            and gate.bias is None
            and up.bias is None
            and gate.weight.dtype == up.weight.dtype
            and gate.weight.shape == up.weight.shape
            and not mlp._forward_hooks
            and not mlp._forward_pre_hooks
            and not gate._forward_hooks
            and not gate._forward_pre_hooks
            and not up._forward_hooks
            and not up._forward_pre_hooks
        ):
            w_gu = torch.cat((gate.weight, up.weight), dim=0)
            return mlp.down_proj(combine.packed(F.linear(x, w_gu)))
    return mlp(x)


def _router_project_and_select(router, normed_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact upstream ``Gemma4TextRouter`` post-norm math keeping bf16 rounding of ``normed * scale * root_size``."""
    scaled = normed_hidden * router.scale * router.scalar_root_size
    expert_scores = router.proj(scaled)
    router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=router.config.top_k_experts, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * router.per_expert_scale[top_k_index]
    return router_probabilities, top_k_weights, top_k_index


def _can_fuse_triple_rmsnorm(layer, residual: torch.Tensor) -> bool:
    if not layer.enable_moe_block:
        return False
    ln1, router, ln2 = layer.pre_feedforward_layernorm, layer.router, layer.pre_feedforward_layernorm_2
    if (
        ln1._forward_hooks
        or ln1._forward_pre_hooks
        or router._forward_hooks
        or router._forward_pre_hooks
        or ln2._forward_hooks
        or ln2._forward_pre_hooks
        or not getattr(ln1, "with_scale", True)
        or not getattr(ln2, "with_scale", True)
    ):
        return False
    eps1 = getattr(ln1, "eps", getattr(ln1, "variance_epsilon", None))
    eps2 = getattr(ln2, "eps", getattr(ln2, "variance_epsilon", None))
    if eps1 is None or eps1 != router.eps or eps1 != eps2:
        return False
    return supports_triple_rmsnorm(residual, ln1.weight, ln2.weight)


class _SideStreamEnter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, side: torch.cuda.Stream) -> torch.Tensor:
        current = torch.cuda.current_stream(x.device)
        side.wait_stream(current)
        x.record_stream(side)
        ctx.side = side
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        current = torch.cuda.current_stream(grad.device)
        current.wait_stream(ctx.side)
        grad.record_stream(current)
        return grad, None


class _SideStreamExit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, side: torch.cuda.Stream) -> torch.Tensor:
        current = torch.cuda.current_stream(x.device)
        current.wait_stream(side)
        x.record_stream(current)
        ctx.side = side
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        current = torch.cuda.current_stream(grad.device)
        ctx.side.wait_stream(current)
        grad.record_stream(ctx.side)
        return grad, None


@takes_legacy_cache_names
def _gemma4_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states=None,
    position_embeddings: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    """Upstream ``Gemma4TextDecoderLayer.forward`` with 0-ULP triple-RMSNorm, fused ``gate_up`` MLP, and optional
    dense-MLP/EP side-stream overlap."""
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = residual + hidden_states

    residual = hidden_states
    use_triple = _can_fuse_triple_rmsnorm(self, residual)
    overlap_mlp = self.enable_moe_block and residual.is_cuda and uses_gemma4_mlp_overlap()

    if use_triple:
        mlp_in, moe_in, router_in = triple_rmsnorm(
            residual,
            self.pre_feedforward_layernorm.weight,
            self.pre_feedforward_layernorm_2.weight,
            self.router.eps,
        )
        if overlap_mlp:
            side = _get_mlp_overlap_stream(residual.device)
            mlp_in_side = _SideStreamEnter.apply(mlp_in, side)
            with torch.cuda.stream(side):
                hidden_states_1 = self.post_feedforward_layernorm_1(_run_gemma4_mlp(self.mlp, mlp_in_side))
            _, top_k_weights, top_k_index = _router_project_and_select(
                self.router, router_in.reshape(-1, router_in.shape[-1])
            )
            hidden_states_2 = self.experts(moe_in.reshape(-1, moe_in.shape[-1]), top_k_index, top_k_weights)
            hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2.reshape(residual.shape))
            hidden_states_1 = _SideStreamExit.apply(hidden_states_1, side)
            hidden_states = hidden_states_1 + hidden_states_2
        else:
            hidden_states_1 = self.post_feedforward_layernorm_1(_run_gemma4_mlp(self.mlp, mlp_in))
            _, top_k_weights, top_k_index = _router_project_and_select(
                self.router, router_in.reshape(-1, router_in.shape[-1])
            )
            hidden_states_2 = self.experts(moe_in.reshape(-1, moe_in.shape[-1]), top_k_index, top_k_weights)
            hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2.reshape(residual.shape))
            hidden_states = hidden_states_1 + hidden_states_2
    elif overlap_mlp:
        side = _get_mlp_overlap_stream(residual.device)
        res_side = _SideStreamEnter.apply(residual, side)
        with torch.cuda.stream(side):
            hidden_states_1 = self.post_feedforward_layernorm_1(
                _run_gemma4_mlp(self.mlp, self.pre_feedforward_layernorm(res_side))
            )
        hidden_states_flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(hidden_states_flat)
        hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)
        hidden_states_2 = self.experts(hidden_states_2, top_k_index, top_k_weights)
        hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2.reshape(residual.shape))
        hidden_states_1 = _SideStreamExit.apply(hidden_states_1, side)
        hidden_states = hidden_states_1 + hidden_states_2
    else:
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = _run_gemma4_mlp(self.mlp, hidden_states)

        if self.enable_moe_block:
            hidden_states_1 = self.post_feedforward_layernorm_1(hidden_states)
            hidden_states_flat = residual.reshape(-1, residual.shape[-1])
            _, top_k_weights, top_k_index = self.router(hidden_states_flat)
            hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)
            hidden_states_2 = self.experts(hidden_states_2, top_k_index, top_k_weights)
            hidden_states_2 = hidden_states_2.reshape(residual.shape)
            hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)
            hidden_states = hidden_states_1 + hidden_states_2

    hidden_states = self.post_feedforward_layernorm(hidden_states)
    hidden_states = residual + hidden_states

    if self.hidden_size_per_layer_input:
        residual = hidden_states
        hidden_states = self.per_layer_input_gate(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = hidden_states * per_layer_input
        hidden_states = self.per_layer_projection(hidden_states)
        hidden_states = self.post_per_layer_input_norm(hidden_states)
        hidden_states = residual + hidden_states

    hidden_states *= self.layer_scalar
    return hidden_states


def _warm_gemma4_kernels(model: torch.nn.Module) -> None:
    if not torch.cuda.is_available():
        return
    attn_cls = modeling_gemma4.Gemma4TextAttention
    layer_cls = modeling_gemma4.Gemma4TextDecoderLayer
    head_dims: set[int] = set()
    hidden_sizes: set[int] = set()
    dtype: torch.dtype | None = None
    device: torch.device | None = None
    for module in model.modules():
        if isinstance(module, attn_cls):
            head_dims.add(int(module.head_dim))
            weight = getattr(module.q_norm, "weight", None)
            if dtype is None and weight is not None and weight.is_cuda:
                dtype, device = weight.dtype, weight.device
        elif isinstance(module, layer_cls):
            hidden_sizes.add(int(module.hidden_size))
    if device is not None and dtype is not None:
        if head_dims:
            warm_fused_rotary_kernels(tuple(head_dims), dtype=dtype, device=device)
        for hidden_size in sorted(hidden_sizes):
            warm_gemma4_norm_kernels(hidden_size, dtype=dtype, device=device)


def apply_gemma4_patches() -> None:
    """Install Gemma 4's bit-exact fused RoPE attention and fused decoder-layer forwards. Idempotent."""
    attn_cls = modeling_gemma4.Gemma4TextAttention
    if attn_cls.forward is not _gemma4_attention_forward:
        verify_upstream_parameters(
            attn_cls.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "shared_kv_states", "cache", "kwargs"),
            "_gemma4_attention_forward",
        )
        patch_layer_forward(attn_cls, _gemma4_attention_forward)
    layer_cls = modeling_gemma4.Gemma4TextDecoderLayer
    if layer_cls.forward is not _gemma4_decoder_layer_forward:
        verify_upstream_parameters(
            layer_cls.forward,
            (
                "self",
                "hidden_states",
                "per_layer_input",
                "shared_kv_states",
                "position_embeddings",
                "attention_mask",
                "position_ids",
                "cache",
                "kwargs",
            ),
            "_gemma4_decoder_layer_forward",
        )
        patch_layer_forward(layer_cls, _gemma4_decoder_layer_forward)
    register_kernel_warmup(_warm_gemma4_kernels)
