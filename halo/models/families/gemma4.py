"""Gemma 4 family patches: bit-exact fused Q+K Triton RoPE with layout transpose, FSDP2-safe fused ``gate_proj``+
``up_proj`` dense MLP, hybrid 0-ULP triple-RMSNorm with exact-order router scaling, and vectorized residual-scale."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4 import modeling_gemma4

from halo.env import uses_gemma4_fused_gate_up, uses_gemma4_fused_layer
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.fused_rotary import (
    fused_rotary_bshd_to_bhsd,
    fused_rotary_qk_bshd_to_bhsd,
    fused_rotary_qk_bshd_to_gh_bhsd,
    supports_fused_rotary,
    warm_fused_rotary_kernels,
)
from halo.kernels.gemma4_norms import (
    fused_geglu,
    fused_geglu_packed,
    fused_kv_shared_rmsnorm_bhsd,
    fused_residual_add_scale,
    fused_router_renorm_scale,
    residual_add_triple_rmsnorm,
    supports_residual_add_triple_rmsnorm,
    supports_residual_add_triple_rmsnorm_input,
    supports_triple_rmsnorm,
    supports_triple_rmsnorm_input,
    triple_rmsnorm,
    warm_gemma4_norm_kernels,
)
from halo.kernels.rms_norm import residual_add_rms_norm, supports_residual_add_rms_norm
from halo.models.attention.sdpa_flex_sliding import (
    flex_sliding_attention,
    uses_bshd_sliding_flash,
    uses_gh_tiled_wide,
)
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.recompute_terminal import has_only_chaining_safe_hooks, install_rng_free_ckpt
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

UPSTREAM_ATTENTION_FORWARD = modeling_gemma4.Gemma4TextAttention.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_gemma4.Gemma4TextDecoderLayer.forward
_UPSTREAM_GEMMA4_RMS_NORM_CLS = modeling_gemma4.Gemma4RMSNorm

# Measured faster on 4xH200 FSDP2 from N>=4,096 (below 4k, double-concatenating 23.8 MiB weights in fwd+bwd
# exceeds the saved activation read on Gemma 4's H=2816, M=2112 dense MLP).
_FUSED_GATE_UP_MIN_ROWS = 4096
_GLU_MUL_ATTR = "_halo_glu_mul"
_PATCHED_ATTR = "_halo_gemma4_patched"


def _can_alias_cat2_dim0(w1: torch.Tensor, w2: torch.Tensor) -> bool:
    """Whether two 2-D weights sit back-to-back in storage so dim-0 concatenation is a zero-copy view."""
    if (
        type(w1.data) is not torch.Tensor
        or type(w2.data) is not torch.Tensor
        or w1.numel() <= 0
        or w2.numel() <= 0
        or not (w1.is_contiguous() and w2.is_contiguous())
        or w1.ndim != 2
        or w2.ndim != 2
        or w1.shape[1] != w2.shape[1]
        or w1.dtype != w2.dtype
        or w1.device != w2.device
    ):
        return False
    storage = w1.untyped_storage()
    needed = (w1.storage_offset() + w1.numel() + w2.numel()) * w1.element_size()
    return (
        storage.data_ptr() == w2.untyped_storage().data_ptr()
        and w1.data_ptr() + w1.nbytes == w2.data_ptr()
        and storage.nbytes() >= needed
    )


def _try_alias_cat2_dim0_no_grad(w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor | None:
    """Zero-copy dim-0 concatenation view under ``no_grad`` when two 2-D weights sit back-to-back in FSDP2 storage."""
    if torch.is_grad_enabled() or not _can_alias_cat2_dim0(w1, w2):
        return None
    out = torch.empty((0,), dtype=w1.dtype, device=w1.device)
    out.set_(
        w1.untyped_storage(),
        w1.storage_offset(),
        (w1.shape[0] + w2.shape[0], w1.shape[1]),
        (w1.shape[1], 1),
    )
    return out


class _FusedStackedLinear(torch.autograd.Function):
    """Fused multi-output linear saving original weights rather than the concatenated buffer (FSDP2-reshard safe)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        w_cat = _try_alias_cat2_dim0_no_grad(*weights) if len(weights) == 2 else None
        if w_cat is None:
            w_cat = torch.cat(weights, dim=0)
        ctx.save_for_backward(x, *weights)
        ctx.out_sizes = tuple(w.shape[0] for w in weights)
        out = F.linear(x, w_cat)
        del w_cat
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        x, weights = saved[0], saved[1:]
        if grad_out.dtype != x.dtype:
            grad_out = grad_out.to(x.dtype)
        dx: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            w_cat = _try_alias_cat2_dim0_no_grad(*weights) if len(weights) == 2 else None
            if w_cat is None:
                w_cat = torch.cat(weights, dim=0)
            dx = torch.matmul(grad_out, w_cat)
            del w_cat
        needs_w = ctx.needs_input_grad[1:]
        if any(needs_w):
            go_2d = grad_out.reshape(-1, grad_out.shape[-1])
            x_2d = x.reshape(-1, x.shape[-1])
            dw_cat = torch.mm(go_2d.T, x_2d)
            dw_parts = dw_cat.split(ctx.out_sizes, dim=0)
            d_weights = tuple(part if req else None for part, req in zip(dw_parts, needs_w, strict=True))
        else:
            d_weights = (None,) * len(weights)
        return (dx, *d_weights)


class _FusedMultiProjLinear(torch.autograd.Function):
    """Separate bias-free linear projections whose backward folds input gradients with ``beta=1`` ``addmm``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor) -> tuple[torch.Tensor, ...]:
        ctx.save_for_backward(x, *weights)
        return tuple(F.linear(x, w) for w in weights)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads: torch.Tensor | None):
        saved = ctx.saved_tensors
        x, weights = saved[0], saved[1:]
        x2d = x.reshape(-1, x.shape[-1])
        dx: torch.Tensor | None = None
        needs_x = ctx.needs_input_grad[0]
        d_weights: list[torch.Tensor | None] = []
        for grad, w, needs_w in zip(grads, weights, ctx.needs_input_grad[1:], strict=True):
            if grad is None:
                d_weights.append(None)
                continue
            if grad.dtype != x.dtype:
                grad = grad.to(x.dtype)
            g2d = grad.reshape(-1, w.shape[0])
            if needs_x:
                if dx is None:
                    dx = torch.mm(g2d, w)
                else:
                    torch.addmm(dx, g2d, w, out=dx)
            d_weights.append(torch.mm(g2d.t(), x2d) if needs_w else None)
        if dx is not None:
            dx = dx.view_as(x)
        return (dx, *d_weights)


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _can_use_fused_projs(x: torch.Tensor, *projs: nn.Module) -> bool:
    if not x.is_cuda:
        return False
    if torch.is_autocast_enabled(x.device.type) and x.dtype != torch.get_autocast_dtype(x.device.type):
        return False
    return all(
        type(p) is nn.Linear
        and p.bias is None
        and "forward" not in vars(p)
        and not _has_module_hooks(p)
        and p.weight.dtype == x.dtype
        and type(p.weight.data) is torch.Tensor
        for p in projs
    )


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

    impl = self.config._attn_implementation
    if self.__dict__.get("_halo_attn_impl") == impl:
        attention_interface = self.__dict__["_halo_attn_fn"]
    else:
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(impl, modeling_gemma4.eager_attention_forward)
        self.__dict__["_halo_attn_impl"] = impl
        self.__dict__["_halo_attn_fn"] = attention_interface

    dropout = self.attention_dropout if self.training else 0.0

    if self.is_kv_shared_layer:
        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))
        query_states = _apply_rotary_bshd_to_bhsd(query_states, cos, sin)
        key_states, value_states = shared_kv_states[self.layer_type]
    else:
        fused_layer = uses_gemma4_fused_layer()
        if (
            self.v_proj is not None
            and fused_layer
            and _can_use_fused_projs(hidden_states, self.q_proj, self.k_proj, self.v_proj)
        ):
            q_raw, k_raw, v_raw = _FusedMultiProjLinear.apply(
                hidden_states, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight
            )
            query_states = self.q_norm(q_raw.view(hidden_shape))
            key_normed = self.k_norm(k_raw.view(hidden_shape))
            value_states = self.v_norm(v_raw.view(hidden_shape)).transpose(1, 2)
        else:
            if self.v_proj is None and fused_layer and _can_use_fused_projs(hidden_states, self.q_proj, self.k_proj):
                q_raw, k_raw = _FusedMultiProjLinear.apply(hidden_states, self.q_proj.weight, self.k_proj.weight)
                query_states = self.q_norm(q_raw.view(hidden_shape))
                key_states = k_raw.view(hidden_shape)
            else:
                query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))
                key_states = self.k_proj(hidden_states).view(hidden_shape)
            k_weight = getattr(self.k_norm, "weight", None)
            k_eps = getattr(self.k_norm, "eps", getattr(self.k_norm, "variance_epsilon", None))
            v_eps = getattr(self.v_norm, "eps", getattr(self.v_norm, "variance_epsilon", None))
            if (
                self.v_proj is None
                and key_states.is_cuda
                and fused_layer
                and k_weight is not None
                and k_weight.dtype == key_states.dtype
                and type(k_weight.data) is torch.Tensor
                and not _has_module_hooks(self.k_norm)
                and not _has_module_hooks(self.v_norm)
                and "forward" not in vars(self.k_norm)
                and "forward" not in vars(self.v_norm)
                and getattr(self.k_norm, "with_scale", True)
                and not getattr(self.v_norm, "with_scale", True)
                and getattr(self.v_norm, "weight", None) is None
                and k_eps is not None
                and k_eps == v_eps
            ):
                key_normed, value_states = fused_kv_shared_rmsnorm_bhsd(key_states, k_weight, k_eps)
            else:
                value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states
                key_normed = self.k_norm(key_states)
                value_states = self.v_norm(value_states).transpose(1, 2)

        is_flex_sliding = (
            attention_interface is flex_sliding_attention and cache is None and not self.store_full_length_kv
        )
        if is_flex_sliding and uses_gh_tiled_wide(
            self,
            query_states.shape[0],
            query_states.shape[1],
            query_states.shape[2],
            key_normed.shape[2],
            self.head_dim,
            query_states.dtype,
            query_states.device,
            attention_mask,
            self.sliding_window,
            dropout,
            kwargs,
        ):
            query_states, key_states = fused_rotary_qk_bshd_to_gh_bhsd(query_states, key_normed, cos, sin)
        else:
            emit_bshd = is_flex_sliding and uses_bshd_sliding_flash(
                self,
                query_states.shape[0],
                query_states.shape[1],
                query_states.shape[2],
                key_normed.shape[2],
                self.head_dim,
                query_states.dtype,
                query_states.device,
                attention_mask,
                self.sliding_window,
                dropout,
                kwargs,
            )
            query_states, key_states = fused_rotary_qk_bshd_to_bhsd(
                query_states, key_normed, cos, sin, contiguous_bshd=emit_bshd
            )

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    if self.store_full_length_kv:
        shared_kv_states[self.layer_type] = key_states, value_states

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _run_gemma4_mlp(mlp: nn.Module, x: torch.Tensor, *, fused_layer: bool) -> torch.Tensor:
    """Run ``Gemma4TextMLP`` with direct C-launched bit-exact GeGLU (and fused ``[gate_proj; up_proj]`` at >=4k rows)."""
    if x.is_cuda and fused_layer and fused_glu_enabled() and "forward" not in vars(mlp):
        gate = getattr(mlp, "gate_proj", None)
        up = getattr(mlp, "up_proj", None)
        combine = getattr(mlp, _GLU_MUL_ATTR, None)
        if (
            type(gate) is nn.Linear
            and type(up) is nn.Linear
            and isinstance(combine, GluCombine)
            and combine.name == "gelu_tanh"
            and gate.bias is None
            and up.bias is None
            and x.dtype == gate.weight.dtype
            and gate.weight.dtype == up.weight.dtype
            and gate.weight.shape == up.weight.shape
            and not _has_module_hooks(mlp)
            and not _has_module_hooks(gate)
            and not _has_module_hooks(up)
        ):
            if (
                uses_gemma4_fused_gate_up()
                and not torch.is_autocast_enabled(x.device.type)
                and "forward" not in vars(gate)
                and "forward" not in vars(up)
                and type(gate.weight.data) is torch.Tensor
                and type(up.weight.data) is torch.Tensor
                and (
                    _can_alias_cat2_dim0(gate.weight, up.weight)
                    or (x.numel() // x.shape[-1]) >= _FUSED_GATE_UP_MIN_ROWS
                )
            ):
                return mlp.down_proj(fused_geglu_packed(_FusedStackedLinear.apply(x, gate.weight, up.weight)))
            return mlp.down_proj(fused_geglu(gate(x), up(x)))
    return mlp(x)


def _router_project_and_select(
    router, scaled_hidden: torch.Tensor, *, fused_layer: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact upstream ``Gemma4TextRouter`` projection and top-k selection with fused post-topk renorm + scaling."""
    expert_scores = router.proj(scaled_hidden)
    router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=router.config.top_k_experts, dim=-1)
    if fused_layer:
        top_k_weights = fused_router_renorm_scale(top_k_weights, top_k_index, router.per_expert_scale)
    else:
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * router.per_expert_scale[top_k_index]
    return router_probabilities, top_k_weights, top_k_index


def _can_fuse_triple_rmsnorm_modules(layer) -> bool:
    ln1, router, ln2 = layer.pre_feedforward_layernorm, layer.router, layer.pre_feedforward_layernorm_2
    if (
        _has_module_hooks(ln1)
        or _has_module_hooks(router)
        or _has_module_hooks(ln2)
        or "forward" in vars(ln1)
        or "forward" in vars(router)
        or "forward" in vars(ln2)
        or type(router).forward is not modeling_gemma4.Gemma4TextRouter.forward
        or not getattr(ln1, "with_scale", True)
        or not getattr(ln2, "with_scale", True)
    ):
        return False
    eps1 = getattr(ln1, "eps", getattr(ln1, "variance_epsilon", None))
    eps2 = getattr(ln2, "eps", getattr(ln2, "variance_epsilon", None))
    return eps1 is not None and eps1 == router.eps and eps1 == eps2


def _can_fuse_triple_rmsnorm(layer, residual: torch.Tensor, *, fused_layer: bool) -> bool:
    if not fused_layer or not layer.enable_moe_block or not supports_triple_rmsnorm_input(residual):
        return False
    if not _can_fuse_triple_rmsnorm_modules(layer):
        return False
    return supports_triple_rmsnorm(
        residual,
        getattr(layer.pre_feedforward_layernorm, "weight", None),
        getattr(layer.pre_feedforward_layernorm_2, "weight", None),
        getattr(layer.router, "scale", None),
        getattr(layer.router, "scalar_root_size", None),
    )


def _can_fuse_residual_add_triple_rmsnorm(
    layer, residual: torch.Tensor, hidden: torch.Tensor, *, fused_layer: bool
) -> bool:
    if (
        not fused_layer
        or not layer.enable_moe_block
        or not supports_residual_add_triple_rmsnorm_input(residual, hidden)
    ):
        return False
    if not _can_fuse_triple_rmsnorm_modules(layer):
        return False
    return supports_residual_add_triple_rmsnorm(
        residual,
        hidden,
        getattr(layer.pre_feedforward_layernorm, "weight", None),
        getattr(layer.pre_feedforward_layernorm_2, "weight", None),
        getattr(layer.router, "scale", None),
        getattr(layer.router, "scalar_root_size", None),
    )


def _can_fuse_gemma4_post_ffn_res_norm(
    norm_mod: nn.Module, h1: torch.Tensor, h2: torch.Tensor, *, fused_layer: bool
) -> bool:
    weight = getattr(norm_mod, "weight", None)
    return (
        fused_layer
        and type(h1) is torch.Tensor
        and type(h2) is torch.Tensor
        and h1.shape == h2.shape
        and h1.dtype == h2.dtype
        and h1.device == h2.device
        and type(norm_mod) in (_UPSTREAM_GEMMA4_RMS_NORM_CLS, modeling_gemma4.Gemma4RMSNorm)
        and getattr(norm_mod, "with_scale", True)
        and "forward" not in vars(norm_mod)
        and not _has_module_hooks(norm_mod)
        and weight is not None
        and type(weight.data) is torch.Tensor
        and weight.device == h1.device
        and supports_residual_add_rms_norm(h1, weight, casting_mode="gemma")
    )


def _apply_post_ffn_residual_norm(
    norm_mod: nn.Module, h1: torch.Tensor, h2: torch.Tensor, *, fused_layer: bool
) -> torch.Tensor:
    if _can_fuse_gemma4_post_ffn_res_norm(norm_mod, h1, h2, fused_layer=fused_layer):
        post_eps = getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-6))
        _, out = residual_add_rms_norm(h1, h2, norm_mod.weight, post_eps, casting_mode="gemma")
        return out
    return norm_mod(h1 + h2)


def _run_gemma4_moe_branches(
    layer,
    mlp_in: torch.Tensor,
    moe_in: torch.Tensor,
    router_scaled: torch.Tensor,
    residual: torch.Tensor,
    *,
    fused_layer: bool,
) -> torch.Tensor:
    hidden_states_1 = layer.post_feedforward_layernorm_1(_run_gemma4_mlp(layer.mlp, mlp_in, fused_layer=fused_layer))
    _, top_k_weights, top_k_index = _router_project_and_select(
        layer.router, router_scaled.reshape(-1, router_scaled.shape[-1]), fused_layer=fused_layer
    )
    hidden_states_2 = layer.experts(moe_in.reshape(-1, moe_in.shape[-1]), top_k_index, top_k_weights)
    hidden_states_2 = layer.post_feedforward_layernorm_2(hidden_states_2.reshape(residual.shape))
    return _apply_post_ffn_residual_norm(
        layer.post_feedforward_layernorm, hidden_states_1, hidden_states_2, fused_layer=fused_layer
    )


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
    """Upstream ``Gemma4TextDecoderLayer.forward`` with fused residual+triple-RMSNorm, FSDP2-safe fused ``gate_up``
    MLP, fused post-FFN residual RMSNorm, and vectorized residual-scale."""
    if self.training and getattr(self, "gradient_checkpointing", False):
        install_rng_free_ckpt(self)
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

    fused_layer = uses_gemma4_fused_layer()
    if _can_fuse_residual_add_triple_rmsnorm(self, residual, hidden_states, fused_layer=fused_layer):
        mlp_in, moe_in, router_scaled, residual = residual_add_triple_rmsnorm(
            residual,
            hidden_states,
            self.pre_feedforward_layernorm.weight,
            self.pre_feedforward_layernorm_2.weight,
            self.router.eps,
            router_scale=self.router.scale,
            router_root_size=self.router.scalar_root_size,
        )
        hidden_states = _run_gemma4_moe_branches(
            self, mlp_in, moe_in, router_scaled, residual, fused_layer=fused_layer
        )
    else:
        hidden_states = residual + hidden_states
        residual = hidden_states
        if _can_fuse_triple_rmsnorm(self, residual, fused_layer=fused_layer):
            mlp_in, moe_in, router_scaled, residual = triple_rmsnorm(
                residual,
                self.pre_feedforward_layernorm.weight,
                self.pre_feedforward_layernorm_2.weight,
                self.router.eps,
                router_scale=self.router.scale,
                router_root_size=self.router.scalar_root_size,
                return_residual=True,
            )
            hidden_states = _run_gemma4_moe_branches(
                self, mlp_in, moe_in, router_scaled, residual, fused_layer=fused_layer
            )
        else:
            hidden_states = self.pre_feedforward_layernorm(hidden_states)
            hidden_states = _run_gemma4_mlp(self.mlp, hidden_states, fused_layer=fused_layer)

            if self.enable_moe_block:
                hidden_states_1 = self.post_feedforward_layernorm_1(hidden_states)
                hidden_states_flat = residual.reshape(-1, residual.shape[-1])
                if (
                    hidden_states_flat.is_cuda
                    and fused_layer
                    and not _has_module_hooks(self.router)
                    and "forward" not in vars(self.router)
                    and type(self.router).forward is modeling_gemma4.Gemma4TextRouter.forward
                ):
                    router_scaled = (
                        F.rms_norm(hidden_states_flat, (hidden_states_flat.shape[-1],), None, self.router.eps)
                        * self.router.scale
                        * self.router.scalar_root_size
                    )
                    _, top_k_weights, top_k_index = _router_project_and_select(
                        self.router, router_scaled, fused_layer=fused_layer
                    )
                else:
                    _, top_k_weights, top_k_index = self.router(hidden_states_flat)
                hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)
                hidden_states_2 = self.experts(hidden_states_2, top_k_index, top_k_weights)
                hidden_states_2 = hidden_states_2.reshape(residual.shape)
                hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)
                hidden_states = _apply_post_ffn_residual_norm(
                    self.post_feedforward_layernorm, hidden_states_1, hidden_states_2, fused_layer=fused_layer
                )
            else:
                hidden_states = self.post_feedforward_layernorm(hidden_states)

    scope = active_recompute_scope()
    skip_terminal = (
        scope is not None
        and scope.is_recompute
        and scope.is_reentrant
        and self.training
        and torch.is_grad_enabled()
        and getattr(self, "gradient_checkpointing", False)
        and getattr(getattr(self, "_gradient_checkpointing_func", None), "_ep_scoped", False)
        and cache is None
        and not kwargs.get("use_cache")
        and not kwargs.get("output_hidden_states")
        and not kwargs.get("output_attentions")
        and not kwargs.get("output_router_logits")
        and not getattr(getattr(self, "config", None), "output_hidden_states", False)
        and not getattr(getattr(self, "config", None), "output_attentions", False)
        and not getattr(getattr(self, "config", None), "output_router_logits", False)
        and not torch.compiler.is_compiling()
        and not torch.is_anomaly_enabled()
        and has_only_chaining_safe_hooks(self)
    )
    if self.hidden_size_per_layer_input:
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.per_layer_input_gate(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = hidden_states * per_layer_input
        hidden_states = self.per_layer_projection(hidden_states)
        hidden_states = self.post_per_layer_input_norm(hidden_states)
    return fused_residual_add_scale(residual, hidden_states, self.layer_scalar, skip_terminal=skip_terminal)


def _warm_gemma4_kernels(model: torch.nn.Module) -> None:
    if not torch.cuda.is_available():
        return
    attn_cls = modeling_gemma4.Gemma4TextAttention
    layer_cls = modeling_gemma4.Gemma4TextDecoderLayer
    head_dims: set[int] = set()
    hidden_sizes: set[int] = set()
    mlp_width: int | None = None
    router_top_k: int | None = None
    router_num_experts: int | None = None
    kv_shared_head_dim: int | None = None
    dtype: torch.dtype | None = None
    device: torch.device | None = None
    for module in model.modules():
        if isinstance(module, attn_cls):
            head_dims.add(int(module.head_dim))
            if module.v_proj is None and kv_shared_head_dim is None:
                kv_shared_head_dim = int(module.head_dim)
            weight = getattr(module.q_norm, "weight", None)
            if dtype is None and weight is not None and weight.is_cuda:
                dtype, device = weight.dtype, weight.device
        elif isinstance(module, layer_cls):
            hidden_sizes.add(int(module.hidden_size))
            if mlp_width is None:
                gate = getattr(getattr(module, "mlp", None), "gate_proj", None)
                if isinstance(gate, nn.Linear):
                    mlp_width = int(gate.out_features)
            if router_top_k is None and getattr(module, "enable_moe_block", False):
                router = getattr(module, "router", None)
                scale = getattr(router, "per_expert_scale", None)
                cfg = getattr(router, "config", None)
                if scale is not None and cfg is not None:
                    router_top_k = int(cfg.top_k_experts)
                    router_num_experts = int(scale.shape[0])
    if device is not None and dtype is not None:
        if head_dims:
            warm_fused_rotary_kernels(tuple(head_dims), dtype=dtype, device=device)
        for hidden_size in sorted(hidden_sizes):
            warm_gemma4_norm_kernels(
                hidden_size,
                dtype=dtype,
                device=device,
                mlp_width=mlp_width,
                router_top_k=router_top_k,
                router_num_experts=router_num_experts,
                kv_shared_head_dim=kv_shared_head_dim,
            )
            if (
                uses_gemma4_fused_layer()
                and dtype in (torch.bfloat16, torch.float16, torch.float32)
                and 0 < hidden_size <= 8192
            ):
                w = torch.ones((hidden_size,), dtype=dtype, device=device, requires_grad=True)
                for rows in (32, 4096):
                    r = torch.zeros((rows, hidden_size), dtype=dtype, device=device, requires_grad=True)
                    d = torch.zeros((rows, hidden_size), dtype=dtype, device=device, requires_grad=True)
                    with torch.no_grad():
                        residual_add_rms_norm(r, d, w, 1e-6, casting_mode="gemma")
                    with torch.enable_grad():
                        _, norm_only = residual_add_rms_norm(r, d, w, 1e-6, casting_mode="gemma")
                        torch.autograd.grad(norm_only.sum(), (r, d, w))


def apply_gemma4_patches() -> None:
    """Install Gemma 4's bit-exact fused RoPE attention and fused decoder-layer forwards. Idempotent."""
    attn_cls = modeling_gemma4.Gemma4TextAttention
    if not getattr(attn_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            attn_cls.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "shared_kv_states", "cache", "kwargs"),
            "_gemma4_attention_forward",
        )
        setattr(_gemma4_attention_forward, _PATCHED_ATTR, True)
        patch_layer_forward(attn_cls, _gemma4_attention_forward)
    layer_cls = modeling_gemma4.Gemma4TextDecoderLayer
    if not getattr(layer_cls.forward, _PATCHED_ATTR, False):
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
        setattr(_gemma4_decoder_layer_forward, _PATCHED_ATTR, True)
        patch_layer_forward(layer_cls, _gemma4_decoder_layer_forward)
    register_kernel_warmup(_warm_gemma4_kernels)
