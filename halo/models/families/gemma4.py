"""Gemma 4 family patches: bit-exact fused Q+K Triton RoPE with layout transpose, FSDP2-safe fused ``gate_proj``+
``up_proj`` dense MLP, hybrid 0-ULP triple-RMSNorm with exact-order router scaling, and vectorized residual-scale."""

from __future__ import annotations

import functools
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4 import modeling_gemma4

from halo.env import (
    uses_direct_flash_replay,
    uses_gemma4_fused_gate_up,
    uses_gemma4_fused_layer,
    uses_gemma4_fused_qkv_sep,
)
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.fused_rotary import (
    fused_rotary_bshd_to_bhsd,
    fused_rotary_qk_bshd_to_bhsd,
    fused_rotary_qk_bshd_to_gh_bhsd,
    supports_fused_rotary,
    warm_fused_rotary_kernels,
)
from halo.kernels.gemma4_norms import (
    QKV_ROTARY_DTYPES,
    QKV_ROTARY_MAX_HEAD_DIM,
    QKV_ROTARY_MIN_HEAD_DIM,
    fused_geglu,
    fused_geglu_packed,
    fused_kv_packed_rmsnorm,
    fused_kv_shared_rmsnorm_bhsd,
    fused_post_ffn_norm_res_scale,
    fused_post_ffn_norm_res_scale_with_rstd,
    fused_qk_shared_rmsnorm_rotary,
    fused_qk_shared_rmsnorm_rotary_sep,
    fused_qkv_rmsnorm_rotary,
    fused_qkv_rmsnorm_rotary_sep,
    fused_residual_add_scale,
    fused_router_norm_scale,
    fused_router_post_proj,
    fused_router_post_proj_with_raw,
    fused_router_renorm_scale,
    replay_fused_post_ffn_norm_res_scale,
    replay_fused_router_post_proj,
    supports_fused_post_ffn_norm_res_scale,
    supports_fused_router_post_proj,
    supports_triple_rmsnorm,
    supports_triple_rmsnorm_input,
    triple_rmsnorm,
    warm_gemma4_norm_kernels,
)
from halo.kernels.grouped_mm import grouped_mm_output_replay
from halo.models.attention.backend_setup import (
    is_memoized_all_ones_mask,
    mark_unpacked_position_ids,
    reserve_recompute_replay_bytes,
)
from halo.models.attention.inkling2_relative_flex import consume_mask_probe
from halo.models.attention.sdpa_flex_sliding import (
    FLEX_BLOCK_TILE,
    SDPA_FLEX_SLIDING,
    cached_sliding_block_mask,
    flex_sliding_attention,
    uses_bshd_sliding_flash,
    uses_gh_tiled_wide,
)
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.recompute_terminal import (
    ReplayDualLinear,
    ReplayLinear,
    ReplayTripleLinear,
    SkipFwdLinearZeroAlloc,
    has_only_chaining_safe_hooks,
    install_rng_free_ckpt,
    is_plain_replay_linear,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

UPSTREAM_ATTENTION_FORWARD = modeling_gemma4.Gemma4TextAttention.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_gemma4.Gemma4TextDecoderLayer.forward
UPSTREAM_TEXT_MODEL_FORWARD = modeling_gemma4.Gemma4TextModel.forward
UPSTREAM_MODEL_FORWARD = modeling_gemma4.Gemma4Model.forward

# Measured faster on 4xH200 FSDP2 from N>=4,096 (below 4k, double-concatenating 23.8 MiB weights in fwd+bwd
# exceeds the saved activation read on Gemma 4's H=2816, M=2112 dense MLP).
_FUSED_GATE_UP_MIN_ROWS = 4096
# Strictly descending FLOPs/byte ROI margins across Gemma 4 Pass-1/Pass-2 replay tiers:
#   Tier 1 (0 GiB):   o_proj (4096-8192 FLOP/B)
#   Tier 2 (1.5 GiB): dense MLP gate_up (2816 FLOP/B) & MoE gate_up (call_idx==0, 2816 FLOP/B)
#   Tier 3 (4 GiB):   qkv/qk_packed (2816 FLOP/B) & dense MLP down_proj (2112 FLOP/B)
#   Tier 4 (8 GiB):   MoE down_proj (call_idx>=1, 704 FLOP/B — sheds first under VRAM pressure)
_GEMMA4_TIER2_REPLAY_MARGIN_BYTES = (3 << 30) // 2
_GEMMA4_TIER3_REPLAY_MARGIN_BYTES = 4 << 30
_GEMMA4_MOE_DOWN_REPLAY_MARGIN_BYTES = 8 << 30


def _reserve_gemma4_gmm_replay_call(call_idx: int, device: torch.device, nbytes: int):
    """ROI-ordered MoE ``grouped_mm`` replay reservation keeping 4x-higher-ROI ``gate_up`` ahead of ``down_proj``."""
    margin = _GEMMA4_TIER2_REPLAY_MARGIN_BYTES if call_idx == 0 else _GEMMA4_MOE_DOWN_REPLAY_MARGIN_BYTES
    return reserve_recompute_replay_bytes(device, nbytes, reserve_margin_bytes=margin)


_GLU_MUL_ATTR = "_halo_glu_mul"
_PATCHED_ATTR = "_halo_gemma4_patched"
_ROTARY_CACHE_ATTR = "_halo_gemma4_rotary_cache"
_TEXT_MODEL_PARAMS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "per_layer_inputs",
    "use_cache",
    "logits_to_keep",
    "kwargs",
)
_MODEL_PARAMS = (
    "self",
    "input_ids",
    "pixel_values",
    "pixel_values_videos",
    "input_features",
    "attention_mask",
    "input_features_mask",
    "position_ids",
    "cache",
    "mm_token_type_ids",
    "inputs_embeds",
    "use_cache",
    "image_position_ids",
    "video_position_ids",
    "num_frames_per_video",
    "per_layer_inputs",
    "mm_encoder_outputs",
    "kwargs",
)
_KV_PACKED_MAX_HEAD_DIM = 1024


def _can_alias_cat_dim0(*weights: torch.Tensor) -> bool:
    """Whether two or more 2-D weights sit back-to-back in storage so dim-0 concatenation is a zero-copy view."""
    if len(weights) < 2 or torch.compiler.is_compiling():
        return False
    first = weights[0]
    if type(first.data) is not torch.Tensor or first.numel() <= 0 or not first.is_contiguous() or first.ndim != 2:
        return False
    storage = first.untyped_storage()
    storage_ptr = storage.data_ptr()
    expected_ptr = first.data_ptr() + first.nbytes
    total_numel = first.numel()
    for w in weights[1:]:
        if (
            type(w.data) is not torch.Tensor
            or w.numel() <= 0
            or not w.is_contiguous()
            or w.ndim != 2
            or w.shape[1] != first.shape[1]
            or w.dtype != first.dtype
            or w.device != first.device
            or w.untyped_storage().data_ptr() != storage_ptr
            or w.data_ptr() != expected_ptr
        ):
            return False
        expected_ptr += w.nbytes
        total_numel += w.numel()
    needed = (first.storage_offset() + total_numel) * first.element_size()
    return storage.nbytes() >= needed


def _try_alias_cat_dim0_no_grad(*weights: torch.Tensor) -> torch.Tensor | None:
    """Zero-copy dim-0 concatenation view under ``no_grad`` when 2-D weights sit back-to-back in FSDP2 storage."""
    if torch.is_grad_enabled() or not _can_alias_cat_dim0(*weights):
        return None
    first = weights[0]
    total_rows = sum(w.shape[0] for w in weights)
    out = torch.empty((0,), dtype=first.dtype, device=first.device)
    out.set_(
        first.untyped_storage(),
        first.storage_offset(),
        (total_rows, first.shape[1]),
        (first.shape[1], 1),
    )
    return out


def _stacked_linear_backward(ctx, grad_out: torch.Tensor, needs_w: tuple[bool, ...]):
    saved = ctx.saved_tensors
    x, weights = saved[0], saved[1:]
    if grad_out.dtype != x.dtype:
        grad_out = grad_out.to(x.dtype)
    dx: torch.Tensor | None = None
    go_2d = grad_out.reshape(-1, grad_out.shape[-1])
    if ctx.needs_input_grad[0]:
        w_cat = _try_alias_cat_dim0_no_grad(*weights)
        if w_cat is not None:
            dx = torch.matmul(grad_out, w_cat)
            del w_cat
        else:
            go_parts = go_2d.split(ctx.out_sizes, dim=-1)
            dx_2d = torch.mm(go_parts[0], weights[0])
            for part, w in zip(go_parts[1:], weights[1:], strict=True):
                torch.addmm(dx_2d, part, w, out=dx_2d)
            dx = dx_2d.view_as(x)
    if all(needs_w):
        x_2d = x.reshape(-1, x.shape[-1])
        dw_cat = torch.mm(go_2d.T, x_2d)
        d_weights = dw_cat.split(ctx.out_sizes, dim=0)
    elif any(needs_w):
        x_2d = x.reshape(-1, x.shape[-1])
        go_parts = go_2d.split(ctx.out_sizes, dim=-1)
        d_weights = tuple(torch.mm(part.T, x_2d) if req else None for part, req in zip(go_parts, needs_w, strict=True))
    else:
        d_weights = (None,) * len(weights)
    return dx, d_weights


class _FusedStackedLinear(torch.autograd.Function):
    """Fused multi-output linear saving original weights rather than the concatenated buffer (FSDP2-reshard safe)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        w_cat = _try_alias_cat_dim0_no_grad(*weights)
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
        dx, d_weights = _stacked_linear_backward(ctx, grad_out, ctx.needs_input_grad[1:])
        return (dx, *d_weights)


class _ReplayStackedLinear(_FusedStackedLinear):
    """Pass-2 recompute replay for ``_FusedStackedLinear``: skips the forward GEMM while saving live FSDP2 weights."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, saved_out: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, *weights)
        ctx.out_sizes = tuple(w.shape[0] for w in weights)
        out = saved_out.detach()
        if out.is_cuda:
            out.record_stream(torch.cuda.current_stream(out.device))
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dx, d_weights = _stacked_linear_backward(ctx, grad_out, ctx.needs_input_grad[2:])
        return (dx, None, *d_weights)


def _stacked_linear_with_replay(
    owner: nn.Module,
    slot_name: str,
    x: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    *,
    scope,
    margin_bytes: int,
) -> torch.Tensor:
    """Run ``_FusedStackedLinear`` with budgeted Pass-1->Pass-2 replay under reentrant gradient checkpointing."""
    if (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not (x.is_cuda and torch.cuda.is_current_stream_capturing())
    ):
        slot = scope.slot(owner, slot_name)
        total_out = sum(w.shape[0] for w in weights)
        if not scope.is_recompute:
            for stale_key in ("out", "outs"):
                prev = slot.pop(stale_key, None)
                if prev is not None and prev[-1] is not None:
                    prev[-1].release()
            out = _FusedStackedLinear.apply(x, *weights)
            if not torch.is_grad_enabled() and out.shape == (*x.shape[:-1], total_out):
                lease = reserve_recompute_replay_bytes(x.device, out.nbytes, reserve_margin_bytes=margin_bytes)
                if lease is not None:
                    slot["out"] = (out.detach(), lease)
            return out
        entry = slot.pop("out", None)
        if entry is not None:
            saved_out, lease = entry
            lease.release()
            if (
                torch.is_grad_enabled()
                and (x.requires_grad or any(w.requires_grad for w in weights))
                and saved_out.shape == (*x.shape[:-1], total_out)
                and saved_out.dtype == x.dtype
                and saved_out.device == x.device
            ):
                return _ReplayStackedLinear.apply(x, saved_out, *weights)
    return _FusedStackedLinear.apply(x, *weights)


def _multi_proj_with_replay(
    owner: nn.Module,
    slot_name: str,
    x: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    *,
    scope,
    margin_bytes: int,
) -> tuple[torch.Tensor, ...]:
    """Run ``_FusedMultiProjLinear`` with budgeted Pass-1->Pass-2 replay via ``ReplayDualLinear`` /
    ``ReplayTripleLinear`` under reentrant gradient checkpointing."""
    if (
        len(weights) in (2, 3)
        and scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not (x.is_cuda and torch.cuda.is_current_stream_capturing())
    ):
        slot = scope.slot(owner, slot_name)
        if not scope.is_recompute:
            for stale_key in ("out", "outs"):
                prev = slot.pop(stale_key, None)
                if prev is not None and prev[-1] is not None:
                    prev[-1].release()
            outs = _FusedMultiProjLinear.apply(x, *weights)
            if not torch.is_grad_enabled() and not torch.is_anomaly_enabled():
                total_bytes = sum(o.nbytes for o in outs)
                lease = reserve_recompute_replay_bytes(x.device, total_bytes, reserve_margin_bytes=margin_bytes)
                if lease is not None:
                    slot["outs"] = (tuple(o.detach() for o in outs), lease)
            return outs
        entry = slot.pop("outs", None)
        if entry is not None:
            saved_outs, lease = entry
            if lease is not None:
                lease.release()
            if (
                torch.is_grad_enabled()
                and not torch.is_anomaly_enabled()
                and (x.requires_grad or any(w.requires_grad for w in weights))
                and len(saved_outs) == len(weights)
                and all(
                    o.shape == (*x.shape[:-1], w.shape[0]) and o.dtype == x.dtype and o.device == x.device
                    for o, w in zip(saved_outs, weights, strict=True)
                )
            ):
                if len(weights) == 2:
                    return ReplayDualLinear.apply(x, weights[0], weights[1], saved_outs[0], saved_outs[1])
                return ReplayTripleLinear.apply(
                    x, weights[0], weights[1], weights[2], saved_outs[0], saved_outs[1], saved_outs[2]
                )
    return _FusedMultiProjLinear.apply(x, *weights)


def _plain_linear_with_replay(
    owner: nn.Module,
    slot_name: str,
    linear: nn.Module,
    x: torch.Tensor,
    *,
    scope,
    margin_bytes: int,
) -> torch.Tensor:
    """Run a bias-free plain ``nn.Linear`` with budgeted Pass-1->Pass-2 replay under reentrant checkpointing."""
    if (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and is_plain_replay_linear(linear, x)
    ):
        slot = scope.slot(owner, slot_name)
        if not scope.is_recompute:
            out = linear(x)
            if not torch.is_grad_enabled() and out.shape == (*x.shape[:-1], linear.weight.shape[0]):
                lease = reserve_recompute_replay_bytes(x.device, out.nbytes, reserve_margin_bytes=margin_bytes)
                if lease is not None:
                    slot["out"] = (out.detach(), lease)
            return out
        entry = slot.pop("out", None)
        if entry is not None:
            saved_out, lease = entry
            lease.release()
            if (
                torch.is_grad_enabled()
                and (x.requires_grad or linear.weight.requires_grad)
                and saved_out.shape == (*x.shape[:-1], linear.weight.shape[0])
                and saved_out.dtype == x.dtype
                and saved_out.device == x.device
            ):
                return ReplayLinear.apply(x, linear.weight, saved_out)
    return linear(x)


class _FusedMultiProjLinear(torch.autograd.Function):
    """Separate bias-free linear projections whose backward folds ``dx`` with ``beta=1`` ``addmm`` and runs ``dW``
    GEMMs back-to-back while ``x2d`` stays hot in L2."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor) -> tuple[torch.Tensor, ...]:
        ctx.save_for_backward(x, *weights)
        return tuple(F.linear(x, w) for w in weights)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads: torch.Tensor | None):
        saved = ctx.saved_tensors
        x, weights = saved[0], saved[1:]
        needs_x = ctx.needs_input_grad[0]
        needs_ws = ctx.needs_input_grad[1:]
        g2ds: list[torch.Tensor | None] = []
        dx: torch.Tensor | None = None
        for grad, w in zip(grads, weights, strict=True):
            if grad is None:
                g2ds.append(None)
                continue
            if grad.dtype != x.dtype:
                grad = grad.to(x.dtype)
            g2d = grad.reshape(-1, w.shape[0])
            g2ds.append(g2d)
            if needs_x:
                if dx is None:
                    dx = torch.mm(g2d, w)
                else:
                    torch.addmm(dx, g2d, w, out=dx)
        if dx is not None:
            dx = dx.view_as(x)
        x2d = x.reshape(-1, x.shape[-1]) if any(needs_ws) else None
        d_weights = tuple(
            torch.mm(g2d.t(), x2d) if (g2d is not None and needs_w) else None
            for g2d, needs_w in zip(g2ds, needs_ws, strict=True)
        )
        return (dx, *d_weights)


class _FusedQAndStackedKVLinear(torch.autograd.Function):
    """Separate ``q_proj`` plus zero-copy FSDP2-adjacent stacked ``[k_proj; v_proj]`` (2 GEMMs instead of 3 in fwd,
    ``dx``, and ``dW``) saving only original weight tensors so FSDP2 resharding remains safe."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_kv = _try_alias_cat_dim0_no_grad(w_k, w_v)
        if w_kv is None:
            w_kv = torch.cat((w_k, w_v), dim=0)
        q_out = F.linear(x, w_q)
        kv_packed = F.linear(x, w_kv)
        del w_kv
        ctx.save_for_backward(x, w_q, w_k, w_v)
        return q_out, kv_packed

    @staticmethod
    @once_differentiable
    def backward(ctx, dq: torch.Tensor | None, dkv_packed: torch.Tensor | None):
        x, w_q, w_k, w_v = ctx.saved_tensors
        needs_x, needs_q, needs_k, needs_v = ctx.needs_input_grad
        dq_2d = dq.to(x.dtype).reshape(-1, w_q.shape[0]) if dq is not None else None
        k_out, v_out = w_k.shape[0], w_v.shape[0]
        dkv_2d = dkv_packed.to(x.dtype).reshape(-1, k_out + v_out) if dkv_packed is not None else None

        dx: torch.Tensor | None = None
        if needs_x:
            if dq_2d is not None:
                dx = torch.mm(dq_2d, w_q)
            if dkv_2d is not None:
                w_kv = _try_alias_cat_dim0_no_grad(w_k, w_v)
                if w_kv is not None:
                    if dx is None:
                        dx = torch.mm(dkv_2d, w_kv)
                    else:
                        torch.addmm(dx, dkv_2d, w_kv, out=dx)
                    del w_kv
                else:
                    dk_2d, dv_2d = dkv_2d.split((k_out, v_out), dim=-1)
                    if dx is None:
                        dx = torch.mm(dk_2d, w_k)
                    else:
                        torch.addmm(dx, dk_2d, w_k, out=dx)
                    torch.addmm(dx, dv_2d, w_v, out=dx)
            if dx is not None:
                dx = dx.view_as(x)

        x_2d = x.reshape(-1, x.shape[-1]) if (needs_q or needs_k or needs_v) else None
        dw_q = torch.mm(dq_2d.t(), x_2d) if (needs_q and dq_2d is not None) else None
        dw_k: torch.Tensor | None = None
        dw_v: torch.Tensor | None = None
        if dkv_2d is not None and (needs_k or needs_v):
            if needs_k and needs_v:
                dw_kv = torch.mm(dkv_2d.t(), x_2d)
                dw_k, dw_v = dw_kv.split((k_out, v_out), dim=0)
            elif needs_k:
                dw_k = torch.mm(dkv_2d[:, :k_out].t(), x_2d)
            else:
                dw_v = torch.mm(dkv_2d[:, k_out:].t(), x_2d)
        return dx, dw_q, dw_k, dw_v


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


def _can_use_fused_qkv_norm_rotary(
    attn,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    """Return ``(q_weight, k_weight, eps)`` when ``q_norm/k_norm/v_norm`` and ``(cos, sin)`` qualify for 0-ULP fused
    norm+RoPE+layout store, else ``None``."""
    head_dim = attn.head_dim
    dtype = hidden_states.dtype
    if (
        hidden_states.ndim != 3
        or dtype not in QKV_ROTARY_DTYPES
        or not (QKV_ROTARY_MIN_HEAD_DIM <= head_dim <= QKV_ROTARY_MAX_HEAD_DIM)
        or (head_dim & (head_dim - 1)) != 0
        or not (cos.is_cuda and sin.is_cuda)
        or cos.device != hidden_states.device
        or sin.device != hidden_states.device
        or cos.dtype != dtype
        or sin.dtype != dtype
        or cos.ndim != 3
        or sin.ndim != 3
        or cos.shape != sin.shape
        or cos.shape[-1] != head_dim
        or cos.shape[1] != hidden_states.shape[1]
        or cos.shape[0] not in (1, hidden_states.shape[0])
        or cos.stride(-1) != 1
        or sin.stride(-1) != 1
        or cos.stride() != sin.stride()
        or cos.requires_grad
        or sin.requires_grad
    ):
        return None
    q_norm, k_norm, v_norm = attn.q_norm, attn.k_norm, attn.v_norm
    q_weight = getattr(q_norm, "weight", None)
    k_weight = getattr(k_norm, "weight", None)
    q_eps = getattr(q_norm, "eps", getattr(q_norm, "variance_epsilon", None))
    k_eps = getattr(k_norm, "eps", getattr(k_norm, "variance_epsilon", None))
    v_eps = getattr(v_norm, "eps", getattr(v_norm, "variance_epsilon", None))
    if (
        q_weight is None
        or k_weight is None
        or q_weight.dtype != dtype
        or k_weight.dtype != dtype
        or type(q_weight.data) is not torch.Tensor
        or type(k_weight.data) is not torch.Tensor
        or q_weight.shape != (head_dim,)
        or k_weight.shape != (head_dim,)
        or _has_module_hooks(q_norm)
        or _has_module_hooks(k_norm)
        or _has_module_hooks(v_norm)
        or "forward" in vars(q_norm)
        or "forward" in vars(k_norm)
        or "forward" in vars(v_norm)
        or not getattr(q_norm, "with_scale", True)
        or not getattr(k_norm, "with_scale", True)
        or getattr(v_norm, "with_scale", True)
        or getattr(v_norm, "weight", None) is not None
        or q_eps is None
        or q_eps != k_eps
        or q_eps != v_eps
    ):
        return None
    return q_weight, k_weight, float(q_eps)


def _resolve_qkv_target_layout(
    attn,
    is_flex_sliding: bool,
    batch: int,
    seq_len: int,
    q_heads: int,
    kv_heads: int,
    dtype: torch.dtype,
    device: torch.device,
    attention_mask: torch.Tensor | None,
    dropout: float,
    kwargs: dict,
) -> str:
    if is_flex_sliding and uses_gh_tiled_wide(
        attn,
        batch,
        seq_len,
        q_heads,
        kv_heads,
        attn.head_dim,
        dtype,
        device,
        attention_mask,
        attn.sliding_window,
        dropout,
        kwargs,
    ):
        return "gh_bhsd"
    if is_flex_sliding and uses_bshd_sliding_flash(
        attn,
        batch,
        seq_len,
        q_heads,
        kv_heads,
        attn.head_dim,
        dtype,
        device,
        attention_mask,
        attn.sliding_window,
        dropout,
        kwargs,
    ):
        return "bshd"
    return "bhsd"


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
        is_flex_sliding = (
            attention_interface is flex_sliding_attention and cache is None and not self.store_full_length_kv
        )
        rotary_done = False
        if (
            self.v_proj is not None
            and fused_layer
            and _can_use_fused_projs(hidden_states, self.q_proj, self.k_proj, self.v_proj)
        ):
            q_out = self.q_proj.weight.shape[0]
            k_out, v_out = self.k_proj.weight.shape[0], self.v_proj.weight.shape[0]
            can_alias_qkv = _can_alias_cat_dim0(self.q_proj.weight, self.k_proj.weight, self.v_proj.weight)
            qkv_norm_spec = (
                _can_use_fused_qkv_norm_rotary(self, hidden_states, cos, sin)
                if (
                    k_out == v_out
                    and q_out % self.head_dim == 0
                    and k_out % self.head_dim == 0
                    and (can_alias_qkv or uses_gemma4_fused_qkv_sep())
                )
                else None
            )
            if qkv_norm_spec is not None:
                q_weight, k_weight, q_eps = qkv_norm_spec
                q_heads, kv_heads = q_out // self.head_dim, k_out // self.head_dim
                target_layout = _resolve_qkv_target_layout(
                    self,
                    is_flex_sliding,
                    input_shape[0],
                    input_shape[1],
                    q_heads,
                    kv_heads,
                    hidden_states.dtype,
                    hidden_states.device,
                    attention_mask,
                    dropout,
                    kwargs,
                )
                if can_alias_qkv:
                    qkv_packed = _stacked_linear_with_replay(
                        self,
                        "gemma4_qkv_replay",
                        hidden_states,
                        (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight),
                        scope=active_recompute_scope(),
                        margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    )
                    query_states, key_states, value_states = fused_qkv_rmsnorm_rotary(
                        qkv_packed,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                    )
                else:
                    q_raw, k_raw, v_raw = _multi_proj_with_replay(
                        self,
                        "gemma4_qkv_replay",
                        hidden_states,
                        (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight),
                        scope=active_recompute_scope(),
                        margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    )
                    query_states, key_states, value_states = fused_qkv_rmsnorm_rotary_sep(
                        q_raw,
                        k_raw,
                        v_raw,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                    )
                rotary_done = True
            else:
                k_weight = getattr(self.k_norm, "weight", None)
                k_eps = getattr(self.k_norm, "eps", getattr(self.k_norm, "variance_epsilon", None))
                v_eps = getattr(self.v_norm, "eps", getattr(self.v_norm, "variance_epsilon", None))
                if (
                    _can_alias_cat_dim0(self.k_proj.weight, self.v_proj.weight)
                    and k_out == v_out
                    and k_out % self.head_dim == 0
                    and 1 <= self.head_dim <= _KV_PACKED_MAX_HEAD_DIM
                    and (self.head_dim & (self.head_dim - 1)) == 0
                    and k_weight is not None
                    and k_weight.dtype == hidden_states.dtype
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
                    q_raw, kv_packed = _FusedQAndStackedKVLinear.apply(
                        hidden_states, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight
                    )
                    query_states = self.q_norm(q_raw.view(hidden_shape))
                    key_normed, value_bshd = fused_kv_packed_rmsnorm(
                        kv_packed, k_weight, k_eps, k_out // self.head_dim, self.head_dim
                    )
                    value_states = value_bshd.transpose(1, 2)
                else:
                    q_raw, k_raw, v_raw = _FusedMultiProjLinear.apply(
                        hidden_states, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight
                    )
                    query_states = self.q_norm(q_raw.view(hidden_shape))
                    key_normed = self.k_norm(k_raw.view(hidden_shape))
                    value_states = self.v_norm(v_raw.view(hidden_shape)).transpose(1, 2)
        else:
            qk_norm_spec = None
            can_alias_qk = False
            if (
                self.v_proj is None
                and fused_layer
                and _can_use_fused_projs(hidden_states, self.q_proj, self.k_proj)
                and self.q_proj.weight.shape[0] % self.head_dim == 0
                and self.k_proj.weight.shape[0] % self.head_dim == 0
            ):
                can_alias_qk = _can_alias_cat_dim0(self.q_proj.weight, self.k_proj.weight)
                if can_alias_qk or uses_gemma4_fused_qkv_sep():
                    qk_norm_spec = _can_use_fused_qkv_norm_rotary(self, hidden_states, cos, sin)
            if qk_norm_spec is not None:
                q_weight, k_weight, q_eps = qk_norm_spec
                q_heads = self.q_proj.weight.shape[0] // self.head_dim
                kv_heads = self.k_proj.weight.shape[0] // self.head_dim
                target_layout = _resolve_qkv_target_layout(
                    self,
                    is_flex_sliding,
                    input_shape[0],
                    input_shape[1],
                    q_heads,
                    kv_heads,
                    hidden_states.dtype,
                    hidden_states.device,
                    attention_mask,
                    dropout,
                    kwargs,
                )
                if can_alias_qk:
                    qk_packed = _stacked_linear_with_replay(
                        self,
                        "gemma4_qk_replay",
                        hidden_states,
                        (self.q_proj.weight, self.k_proj.weight),
                        scope=active_recompute_scope(),
                        margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    )
                    query_states, key_states, value_states = fused_qk_shared_rmsnorm_rotary(
                        qk_packed,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                    )
                else:
                    q_raw, k_raw = _multi_proj_with_replay(
                        self,
                        "gemma4_qk_replay",
                        hidden_states,
                        (self.q_proj.weight, self.k_proj.weight),
                        scope=active_recompute_scope(),
                        margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    )
                    query_states, key_states, value_states = fused_qk_shared_rmsnorm_rotary_sep(
                        q_raw,
                        k_raw,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                    )
                rotary_done = True
            else:
                if (
                    self.v_proj is None
                    and fused_layer
                    and _can_use_fused_projs(hidden_states, self.q_proj, self.k_proj)
                ):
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
                    value_states = (
                        self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states
                    )
                    key_normed = self.k_norm(key_states)
                    value_states = self.v_norm(value_states).transpose(1, 2)

        if not rotary_done:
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
    attn_output = _plain_linear_with_replay(
        self, "gemma4_o_proj_replay", self.o_proj, attn_output, scope=active_recompute_scope(), margin_bytes=0
    )
    return attn_output, attn_weights


def _run_gemma4_mlp(mlp: nn.Module, x: torch.Tensor, *, fused_layer: bool) -> torch.Tensor:
    """Run ``Gemma4TextMLP`` with direct C-launched bit-exact GeGLU, ROI-ordered Pass-2 replay, and fused
    ``[gate_proj; up_proj]`` at >=4k rows."""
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
            scope = active_recompute_scope()
            if (
                uses_gemma4_fused_gate_up()
                and not (
                    torch.is_autocast_enabled(x.device.type) and x.dtype != torch.get_autocast_dtype(x.device.type)
                )
                and "forward" not in vars(gate)
                and "forward" not in vars(up)
                and type(gate.weight.data) is torch.Tensor
                and type(up.weight.data) is torch.Tensor
                and (
                    _can_alias_cat_dim0(gate.weight, up.weight)
                    or (x.numel() // x.shape[-1]) >= _FUSED_GATE_UP_MIN_ROWS
                )
            ):
                gu_packed = _stacked_linear_with_replay(
                    mlp,
                    "gemma4_mlp_gu_replay",
                    x,
                    (gate.weight, up.weight),
                    scope=scope,
                    margin_bytes=_GEMMA4_TIER2_REPLAY_MARGIN_BYTES,
                )
                act = fused_geglu_packed(gu_packed)
                return _plain_linear_with_replay(
                    mlp,
                    "gemma4_mlp_down_replay",
                    mlp.down_proj,
                    act,
                    scope=scope,
                    margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                )
            if _can_use_fused_projs(x, gate, up):
                can_dual_rep = (
                    scope is not None
                    and scope.is_reentrant
                    and scope.grad_enabled
                    and uses_direct_flash_replay()
                    and not torch.compiler.is_compiling()
                    and not torch.is_inference_mode_enabled()
                    and not torch.cuda.is_current_stream_capturing()
                )
                g_out = u_out = None
                if can_dual_rep:
                    slot = scope.slot(mlp, "gemma4_mlp_dual_replay")
                    if not scope.is_recompute:
                        g_out, u_out = _FusedMultiProjLinear.apply(x, gate.weight, up.weight)
                        if not torch.is_grad_enabled():
                            lease = reserve_recompute_replay_bytes(
                                x.device,
                                g_out.nbytes + u_out.nbytes,
                                reserve_margin_bytes=_GEMMA4_TIER2_REPLAY_MARGIN_BYTES,
                            )
                            if lease is not None:
                                slot["gu"] = (g_out.detach(), u_out.detach(), lease)
                    else:
                        entry = slot.pop("gu", None)
                        if entry is not None:
                            sg, su, lease = entry
                            lease.release()
                            if (
                                torch.is_grad_enabled()
                                and (x.requires_grad or gate.weight.requires_grad or up.weight.requires_grad)
                                and sg.shape == (*x.shape[:-1], gate.weight.shape[0])
                                and su.shape == (*x.shape[:-1], up.weight.shape[0])
                                and sg.dtype == x.dtype
                                and sg.device == x.device
                            ):
                                g_out, u_out = ReplayDualLinear.apply(x, gate.weight, up.weight, sg, su)
                if g_out is None or u_out is None:
                    g_out, u_out = _FusedMultiProjLinear.apply(x, gate.weight, up.weight)
                act = fused_geglu(g_out, u_out)
                return _plain_linear_with_replay(
                    mlp,
                    "gemma4_mlp_down_replay",
                    mlp.down_proj,
                    act,
                    scope=scope,
                    margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                )
            act = fused_geglu(gate(x), up(x))
            return _plain_linear_with_replay(
                mlp,
                "gemma4_mlp_down_replay",
                mlp.down_proj,
                act,
                scope=scope,
                margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
            )
    return mlp(x)


def _router_project_and_select(
    router, scaled_hidden: torch.Tensor, *, fused_layer: bool, scope=None
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Exact upstream ``Gemma4TextRouter`` projection and top-k selection with zero-probs-save fused backward and
    Pass-1->Pass-2 zero-alloc ``router.proj`` replay under reentrant gradient checkpointing."""
    top_k = router.config.top_k_experts
    per_scale = router.per_expert_scale
    can_replay = (
        fused_layer
        and scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and is_plain_replay_linear(router.proj, scaled_hidden)
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not torch.is_anomaly_enabled()
        and not (scaled_hidden.is_cuda and torch.cuda.is_current_stream_capturing())
    )
    if can_replay:
        slot = scope.slot(router, "gemma4_router_replay")
        r_sig = (
            scaled_hidden.shape,
            scaled_hidden.dtype,
            scaled_hidden.device,
            router.proj.weight.shape,
            router.proj.weight.dtype,
            router.proj.weight._version,
            per_scale.shape,
            per_scale.dtype,
            per_scale._version,
            top_k,
        )
        if not scope.is_recompute and not torch.is_grad_enabled():
            prev = slot.pop("router", None)
            if prev is not None and prev[-1] is not None:
                prev[-1].release()
            expert_scores = router.proj(scaled_hidden)
            if supports_fused_router_post_proj(expert_scores, per_scale, top_k):
                raw_w, top_k_index, top_k_weights = fused_router_post_proj_with_raw(expert_scores, per_scale, top_k)
                stash_bytes = raw_w.nbytes + top_k_index.nbytes + top_k_weights.nbytes
                lease = reserve_recompute_replay_bytes(scaled_hidden.device, stash_bytes, reserve_margin_bytes=0)
                if lease is not None:
                    slot["router"] = (raw_w.detach(), top_k_index.detach(), top_k_weights.detach(), r_sig, lease)
                return None, top_k_weights, top_k_index
            router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
            top_k_weights, top_k_index = torch.topk(router_probabilities, k=top_k, dim=-1)
            top_k_weights = fused_router_renorm_scale(top_k_weights, top_k_index, per_scale)
            return router_probabilities, top_k_weights, top_k_index
        if scope.is_recompute and torch.is_grad_enabled():
            entry = slot.pop("router", None)
            if entry is not None:
                saved_raw_w, saved_idx, saved_out_w, saved_sig, lease = entry
                if lease is not None:
                    lease.release()
                if saved_sig == r_sig and (
                    scaled_hidden.requires_grad or router.proj.weight.requires_grad or per_scale.requires_grad
                ):
                    scores_stub = SkipFwdLinearZeroAlloc.apply(scaled_hidden, router.proj.weight)
                    if supports_fused_router_post_proj(scores_stub, per_scale, top_k):
                        top_k_weights, top_k_index = replay_fused_router_post_proj(
                            scores_stub, per_scale, saved_raw_w, saved_idx, saved_out_w
                        )
                        return None, top_k_weights, top_k_index
    expert_scores = router.proj(scaled_hidden)
    if fused_layer and supports_fused_router_post_proj(expert_scores, per_scale, top_k):
        top_k_weights, top_k_index = fused_router_post_proj(expert_scores, per_scale, top_k)
        return None, top_k_weights, top_k_index
    router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=top_k, dim=-1)
    if fused_layer:
        top_k_weights = fused_router_renorm_scale(top_k_weights, top_k_index, per_scale)
    else:
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * per_scale[top_k_index]
    return router_probabilities, top_k_weights, top_k_index


def _run_post_ffn_norm_res_scale_with_replay(
    layer,
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor,
    residual: torch.Tensor,
    post_ffn_eps: tuple[float, float, float],
    *,
    scope,
    skip_terminal: bool,
) -> torch.Tensor:
    w1 = layer.post_feedforward_layernorm_1.weight
    w2 = layer.post_feedforward_layernorm_2.weight
    w3 = layer.post_feedforward_layernorm.weight
    scale = layer.layer_scalar
    eps1, eps2, eps3 = post_ffn_eps
    can_replay = (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not torch.is_anomaly_enabled()
        and not (residual.is_cuda and torch.cuda.is_current_stream_capturing())
    )
    if can_replay:
        slot = scope.slot(layer, "gemma4_post_ffn_rstd")
        p_sig = (
            mlp_out.shape,
            mlp_out.dtype,
            mlp_out.device,
            w1.shape,
            w1.dtype,
            w1._version,
            w2.shape,
            w2.dtype,
            w2._version,
            w3.shape,
            w3.dtype,
            w3._version,
            eps1,
            eps2,
            eps3,
        )
        if not scope.is_recompute and not torch.is_grad_enabled():
            prev = slot.pop("rstd", None)
            if prev is not None and prev[-1] is not None:
                prev[-1].release()
            out, rstd_all = fused_post_ffn_norm_res_scale_with_rstd(
                mlp_out, moe_out, residual, w1, w2, w3, scale, eps1, eps2, eps3
            )
            lease = reserve_recompute_replay_bytes(residual.device, rstd_all.nbytes, reserve_margin_bytes=0)
            if lease is not None:
                slot["rstd"] = (rstd_all.detach(), p_sig, lease)
            return out
        if scope.is_recompute and torch.is_grad_enabled():
            entry = slot.pop("rstd", None)
            if entry is not None:
                saved_rstd, saved_sig, lease = entry
                if lease is not None:
                    lease.release()
                if (
                    skip_terminal
                    and saved_sig == p_sig
                    and saved_rstd.device == residual.device
                    and saved_rstd.dtype == torch.float32
                    and (
                        mlp_out.requires_grad
                        or moe_out.requires_grad
                        or residual.requires_grad
                        or w1.requires_grad
                        or w2.requires_grad
                        or w3.requires_grad
                    )
                ):
                    return replay_fused_post_ffn_norm_res_scale(
                        mlp_out, moe_out, residual, w1, w2, w3, scale, saved_rstd
                    )
    return fused_post_ffn_norm_res_scale(
        mlp_out, moe_out, residual, w1, w2, w3, scale, eps1, eps2, eps3, skip_terminal=skip_terminal
    )


def _can_fuse_triple_rmsnorm(layer, residual: torch.Tensor, *, fused_layer: bool) -> bool:
    if not fused_layer or not layer.enable_moe_block or not supports_triple_rmsnorm_input(residual):
        return False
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
    if eps1 is None or eps1 != router.eps or eps1 != eps2:
        return False
    return supports_triple_rmsnorm(
        residual,
        getattr(ln1, "weight", None),
        getattr(ln2, "weight", None),
        getattr(router, "scale", None),
        getattr(router, "scalar_root_size", None),
    )


def _run_gemma4_experts(
    layer: nn.Module,
    moe_in: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Run ``layer.experts``, wrapping Pass-1/Pass-2 ``grouped_mm_output_replay`` under reentrant EP>1 GC."""
    scope = active_recompute_scope() if getattr(layer, "gradient_checkpointing", False) else None
    experts = layer.experts
    if (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and getattr(experts, "ep_size", 1) > 1
        and getattr(experts, "_use_grouped_mm", False)
        and getattr(getattr(experts, "expert_lora_dropout", None), "p", 0.0) == 0.0
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not (moe_in.is_cuda and torch.cuda.is_current_stream_capturing())
    ):
        with grouped_mm_output_replay(
            scope.slot(layer, "gmm_replay"),
            is_recompute=scope.is_recompute,
            call_reserve_fn=_reserve_gemma4_gmm_replay_call,
        ):
            return experts(moe_in, top_k_index, top_k_weights)
    return experts(moe_in, top_k_index, top_k_weights)


def _rmsnorm_eps(mod: nn.Module) -> float | None:
    if (
        _has_module_hooks(mod)
        or "forward" in vars(mod)
        or not getattr(mod, "with_scale", True)
        or getattr(mod, "offset", 0.0) != 0.0
    ):
        return None
    eps = getattr(mod, "eps", getattr(mod, "variance_epsilon", None))
    return float(eps) if eps is not None else None


def _resolve_post_ffn_fusion_eps(
    layer: nn.Module, residual: torch.Tensor, *, fused_layer: bool
) -> tuple[float, float, float] | None:
    if not fused_layer or not layer.enable_moe_block or layer.hidden_size_per_layer_input:
        return None
    eps1 = _rmsnorm_eps(layer.post_feedforward_layernorm_1)
    eps2 = _rmsnorm_eps(layer.post_feedforward_layernorm_2)
    eps3 = _rmsnorm_eps(layer.post_feedforward_layernorm)
    if eps1 is None or eps2 is None or eps3 is None:
        return None
    if not supports_fused_post_ffn_norm_res_scale(
        residual,
        residual,
        residual,
        getattr(layer.post_feedforward_layernorm_1, "weight", None),
        getattr(layer.post_feedforward_layernorm_2, "weight", None),
        getattr(layer.post_feedforward_layernorm, "weight", None),
        getattr(layer, "layer_scalar", None),
    ):
        return None
    return eps1, eps2, eps3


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
    """Upstream ``Gemma4TextDecoderLayer.forward`` with 0-ULP triple-RMSNorm, FSDP2-safe fused ``gate_up`` MLP,
    fused post-attention/post-FFN norm-residual tails, and vectorized residual-add-scale."""
    if self.training and getattr(self, "gradient_checkpointing", False):
        install_rng_free_ckpt(self)
    fused_layer = uses_gemma4_fused_layer()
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
    if not getattr(self, "gradient_checkpointing", False):
        skip_terminal = False
    else:
        scope = active_recompute_scope()
        skip_terminal = (
            scope is not None
            and scope.is_recompute
            and scope.is_reentrant
            and self.training
            and torch.is_grad_enabled()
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
    post_ffn_eps = _resolve_post_ffn_fusion_eps(self, residual, fused_layer=fused_layer)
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
        mlp_out = _run_gemma4_mlp(self.mlp, mlp_in, fused_layer=fused_layer)
        _, top_k_weights, top_k_index = _router_project_and_select(
            self.router, router_scaled.reshape(-1, router_scaled.shape[-1]), fused_layer=fused_layer, scope=scope
        )
        moe_out = _run_gemma4_experts(self, moe_in.reshape(-1, moe_in.shape[-1]), top_k_index, top_k_weights).reshape(
            residual.shape
        )
        if post_ffn_eps is not None and supports_fused_post_ffn_norm_res_scale(
            mlp_out,
            moe_out,
            residual,
            self.post_feedforward_layernorm_1.weight,
            self.post_feedforward_layernorm_2.weight,
            self.post_feedforward_layernorm.weight,
            self.layer_scalar,
        ):
            return _run_post_ffn_norm_res_scale_with_replay(
                self, mlp_out, moe_out, residual, post_ffn_eps, scope=scope, skip_terminal=skip_terminal
            )
        hidden_states = self.post_feedforward_layernorm_1(mlp_out) + self.post_feedforward_layernorm_2(moe_out)
    else:
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = _run_gemma4_mlp(self.mlp, hidden_states, fused_layer=fused_layer)

        if self.enable_moe_block:
            mlp_out = hidden_states
            hidden_states_flat = residual.reshape(-1, residual.shape[-1])
            if (
                hidden_states_flat.is_cuda
                and fused_layer
                and not _has_module_hooks(self.router)
                and "forward" not in vars(self.router)
                and type(self.router).forward is modeling_gemma4.Gemma4TextRouter.forward
            ):
                router_scaled = fused_router_norm_scale(
                    hidden_states_flat, self.router.scale, self.router.scalar_root_size, self.router.eps
                )
                _, top_k_weights, top_k_index = _router_project_and_select(
                    self.router, router_scaled, fused_layer=fused_layer, scope=scope
                )
            else:
                _, top_k_weights, top_k_index = self.router(hidden_states_flat)
            hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)
            moe_out = _run_gemma4_experts(self, hidden_states_2, top_k_index, top_k_weights).reshape(residual.shape)
            if post_ffn_eps is not None and supports_fused_post_ffn_norm_res_scale(
                mlp_out,
                moe_out,
                residual,
                self.post_feedforward_layernorm_1.weight,
                self.post_feedforward_layernorm_2.weight,
                self.post_feedforward_layernorm.weight,
                self.layer_scalar,
            ):
                return _run_post_ffn_norm_res_scale_with_replay(
                    self, mlp_out, moe_out, residual, post_ffn_eps, scope=scope, skip_terminal=skip_terminal
                )
            hidden_states = self.post_feedforward_layernorm_1(mlp_out) + self.post_feedforward_layernorm_2(moe_out)

    hidden_states = self.post_feedforward_layernorm(hidden_states)
    if self.hidden_size_per_layer_input:
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.per_layer_input_gate(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = hidden_states * per_layer_input
        hidden_states = self.per_layer_projection(hidden_states)
        hidden_states = self.post_per_layer_input_norm(hidden_states)
    return fused_residual_add_scale(residual, hidden_states, self.layer_scalar, skip_terminal=skip_terminal)


def _has_global_hooks() -> bool:
    return bool(
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_backward_hooks
        or nn.modules.module._global_backward_pre_hooks
    )


def _rotary_inv_specs(
    rotary_emb: nn.Module, layer_types: tuple[str, ...]
) -> tuple[tuple[torch.Tensor, ...], tuple] | None:
    invs: list[torch.Tensor] = []
    key_parts: list[tuple] = []
    for lt in layer_types:
        inv = getattr(rotary_emb, f"{lt}_inv_freq", None)
        if (
            not isinstance(inv, torch.Tensor)
            or type(inv.data) is not torch.Tensor
            or inv.requires_grad
            or inv.is_inference()
        ):
            return None
        invs.append(inv)
        key_parts.append((lt, inv.data_ptr(), inv._version, getattr(rotary_emb, f"{lt}_attention_scaling", None)))
    return tuple(invs), tuple(key_parts)


def _lookup_cached_synthesized_rotary(
    text_model: nn.Module, inputs_embeds: torch.Tensor, position_ids: torch.Tensor | None
) -> tuple[torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor]]] | None:
    """Return cached ``(pos_ids, dict(position_embeddings))`` when ``position_ids`` is ``None`` or matches the cached
    synthesized tensor, and every per-layer-type ``inv_freq`` and output buffer is still unmodified."""
    rotary_emb = getattr(text_model, "rotary_emb", None)
    if (
        type(rotary_emb) is not modeling_gemma4.Gemma4TextRotaryEmbedding
        or "forward" in vars(rotary_emb)
        or _has_module_hooks(rotary_emb)
        or _has_global_hooks()
        or torch.compiler.is_compiling()
    ):
        return None
    device = inputs_embeds.device
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    layer_types = tuple(sorted(text_model.unique_layer_types))
    specs = _rotary_inv_specs(rotary_emb, layer_types)
    if specs is None:
        return None
    invs, inv_key = specs
    seq_len = int(inputs_embeds.shape[1])
    key = (seq_len, device, inputs_embeds.dtype, inv_key)
    cached = getattr(text_model, _ROTARY_CACHE_ATTR, None)
    if cached is None or cached[0] != key:
        return None
    _, cached_rotary, cached_invs, pos_ids, pos_ver, cached_pe, pe_vers = cached
    if position_ids is not None and position_ids is not pos_ids:
        return None
    if (
        cached_rotary is not rotary_emb
        or len(cached_invs) != len(invs)
        or any(a is not b for a, b in zip(cached_invs, invs, strict=True))
        or pos_ids._version != pos_ver
    ):
        return None
    for lt, (cos_ver, sin_ver) in pe_vers.items():
        cos, sin = cached_pe[lt]
        if cos._version != cos_ver or sin._version != sin_ver:
            return None
    mark_unpacked_position_ids(pos_ids)
    return pos_ids, dict(cached_pe)


def _resolve_synthesized_rotary(
    text_model: nn.Module, inputs_embeds: torch.Tensor
) -> tuple[torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Synthesize ``[1, S]`` sequential ``position_ids`` and per-layer-type ``(cos, sin)`` with a 1-entry cache."""
    hit = _lookup_cached_synthesized_rotary(text_model, inputs_embeds, None)
    if hit is not None:
        return hit

    device = inputs_embeds.device
    seq_len = int(inputs_embeds.shape[1])
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    mark_unpacked_position_ids(position_ids)
    rotary_emb = text_model.rotary_emb
    layer_types = tuple(sorted(text_model.unique_layer_types))
    position_embeddings = {lt: rotary_emb(inputs_embeds, position_ids, lt) for lt in layer_types}

    can_cache = (
        type(rotary_emb) is modeling_gemma4.Gemma4TextRotaryEmbedding
        and "forward" not in vars(rotary_emb)
        and not _has_module_hooks(rotary_emb)
        and not _has_global_hooks()
        and not torch.compiler.is_compiling()
        and (device.type != "cuda" or not torch.cuda.is_current_stream_capturing())
        and not position_ids.is_inference()
    )
    if can_cache:
        post_specs = _rotary_inv_specs(rotary_emb, layer_types)
        if post_specs is not None and all(
            isinstance(pe, tuple)
            and len(pe) == 2
            and isinstance(pe[0], torch.Tensor)
            and isinstance(pe[1], torch.Tensor)
            and not pe[0].requires_grad
            and not pe[1].requires_grad
            and not pe[0].is_inference()
            and not pe[1].is_inference()
            for pe in position_embeddings.values()
        ):
            post_invs, post_inv_key = post_specs
            key = (seq_len, device, inputs_embeds.dtype, post_inv_key)
            pe_vers = {lt: (pe[0]._version, pe[1]._version) for lt, pe in position_embeddings.items()}
            setattr(
                text_model,
                _ROTARY_CACHE_ATTR,
                (key, rotary_emb, post_invs, position_ids, position_ids._version, dict(position_embeddings), pe_vers),
            )
    return position_ids, position_embeddings


def _try_bypass_gemma4_masks(
    text_config,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache,
    kwargs: dict,
    *,
    logits_to_keep: int | torch.Tensor = 0,
) -> dict[str, object] | None:
    """Zero-sync ``causal_mask_mapping`` for pure causal / sliding unpadded batches on ``sdpa_flex_sliding``."""
    seq_len = int(inputs_embeds.shape[1])
    window = getattr(text_config, "sliding_window", None)
    if (
        cache is not None
        or isinstance(attention_mask, dict)
        or not inputs_embeds.is_cuda
        or seq_len <= 1
        or not isinstance(window, int)
        or window < 1
        or (seq_len > window and seq_len <= FLEX_BLOCK_TILE)
        or getattr(text_config, "_attn_implementation", None) != SDPA_FLEX_SLIDING
        or getattr(text_config, "use_bidirectional_attention", None) == "all"
        or getattr(text_config, "output_attentions", False)
        or kwargs.get("output_attentions", False)
        or getattr(text_config, "attention_dropout", 0.0)
        or (
            getattr(text_config, "num_kv_shared_layers", 0)
            and (isinstance(logits_to_keep, torch.Tensor) or bool(logits_to_keep))
        )
        or not (set(getattr(text_config, "layer_types", ())) <= {"full_attention", "sliding_attention"})
    ):
        return None
    if attention_mask is not None and not (
        isinstance(attention_mask, torch.Tensor)
        and attention_mask.ndim == 2
        and not attention_mask.is_floating_point()
        and attention_mask.shape == (inputs_embeds.shape[0], seq_len)
        and (is_memoized_all_ones_mask(attention_mask) or consume_mask_probe(attention_mask) is True)
    ):
        return None
    sliding_mask = None if seq_len <= window else cached_sliding_block_mask(seq_len, window, inputs_embeds.device)
    return {"full_attention": None, "sliding_attention": sliding_mask}


def _patch_gemma4_text_model() -> None:
    model_cls = modeling_gemma4.Gemma4TextModel
    if getattr(model_cls.forward, _PATCHED_ATTR, False):
        return
    original_forward = model_cls.forward
    verify_upstream_parameters(original_forward, _TEXT_MODEL_PARAMS, "_patch_gemma4_text_model")
    unwrapped_original = inspect.unwrap(original_forward)

    @modeling_gemma4.merge_with_config_defaults
    @modeling_gemma4.capture_outputs
    @takes_legacy_cache_names
    @functools.wraps(unwrapped_original)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if input_ids is not None and per_layer_inputs is not None:
            raise ValueError("You cannot specify per_layer_inputs if input_ids is provided")
        if input_ids is not None:
            inputs_embeds = self.embed_tokens(input_ids)
        if self.hidden_size_per_layer_input:
            if per_layer_inputs is None:
                per_layer_inputs = self.get_per_layer_inputs(input_ids, inputs_embeds)
            per_layer_inputs = self.project_per_layer_inputs(inputs_embeds, per_layer_inputs)
        if use_cache and cache is None:
            cache = modeling_gemma4.DynamicCache(config=self.config)

        synthesized_rotary: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
        caller_omitted_pos = position_ids is None
        if caller_omitted_pos:
            if cache is None:
                position_ids, synthesized_rotary = _resolve_synthesized_rotary(self, inputs_embeds)
            else:
                past_seen_tokens = cache.get_seq_length()
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
                position_ids = position_ids.unsqueeze(0)
                mark_unpacked_position_ids(position_ids)
        elif cache is None:
            hit = _lookup_cached_synthesized_rotary(self, inputs_embeds, position_ids)
            if hit is not None:
                position_ids, synthesized_rotary = hit

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            bypassed = (
                _try_bypass_gemma4_masks(
                    self.config, inputs_embeds, attention_mask, cache, kwargs, logits_to_keep=logits_to_keep
                )
                if caller_omitted_pos
                else None
            )
            if bypassed is not None:
                causal_mask_mapping = bypassed
            else:
                mask_kwargs = {
                    "config": self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": cache,
                    "position_ids": position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": modeling_gemma4.create_causal_mask(**mask_kwargs),
                    "sliding_attention": modeling_gemma4.create_sliding_window_causal_mask(**mask_kwargs),
                }

        hidden_states = inputs_embeds
        if synthesized_rotary is not None:
            position_embeddings = synthesized_rotary
        else:
            position_embeddings = {}
            for layer_type in self.unique_layer_types:
                position_embeddings[layer_type] = self.rotary_emb(hidden_states, position_ids, layer_type)

        shared_kv_states = kwargs.pop("shared_kv_states", None)
        if not isinstance(shared_kv_states, modeling_gemma4.KVSharingDict):
            shared_kv_states = modeling_gemma4.KVSharingDict(shared_kv_states)

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            if i == self.first_kv_shared_layer_idx:
                hidden_states, per_layer_inputs, position_embeddings, causal_mask_mapping = (
                    self._maybe_slice_kv_shared_inputs(
                        hidden_states,
                        per_layer_inputs,
                        position_embeddings,
                        causal_mask_mapping,
                        logits_to_keep,
                        cache=cache,
                        **kwargs,
                    )
                )
            per_layer_input = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
            hidden_states = decoder_layer(
                hidden_states,
                per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings[self.config.layer_types[i]],
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return modeling_gemma4.Gemma4TextModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
            shared_kv_states=shared_kv_states if kwargs.get("return_shared_kv_states", False) else None,
        )

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(model_cls, forward)


def _patch_gemma4_model() -> None:
    model_cls = modeling_gemma4.Gemma4Model
    if getattr(model_cls.forward, _PATCHED_ATTR, False):
        return
    original_forward = model_cls.forward
    verify_upstream_parameters(original_forward, _MODEL_PARAMS, "_patch_gemma4_model")
    unwrapped_original = inspect.unwrap(original_forward)

    @modeling_gemma4.merge_with_config_defaults
    @modeling_gemma4.can_return_tuple
    @takes_legacy_cache_names
    @functools.wraps(unwrapped_original)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        mm_token_type_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        image_position_ids: torch.LongTensor | None = None,
        video_position_ids: torch.LongTensor | None = None,
        num_frames_per_video: torch.LongTensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (
            pixel_values is not None
            or pixel_values_videos is not None
            or input_features is not None
            or mm_encoder_outputs is not None
            or mm_token_type_ids is not None
            or cache is not None
            or use_cache
            or position_ids is not None
            or isinstance(attention_mask, dict)
        ):
            return unwrapped_original(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                input_features=input_features,
                attention_mask=attention_mask,
                input_features_mask=input_features_mask,
                position_ids=position_ids,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                image_position_ids=image_position_ids,
                video_position_ids=video_position_ids,
                num_frames_per_video=num_frames_per_video,
                per_layer_inputs=per_layer_inputs,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if input_ids is not None and per_layer_inputs is not None:
            raise ValueError("You cannot specify per_layer_inputs if input_ids is provided")

        image_mask, video_mask, audio_mask = self.get_placeholder_mask(input_ids, inputs_embeds)
        multimodal_mask = image_mask | video_mask | audio_mask

        llm_input_ids = None
        if inputs_embeds is None:
            llm_input_ids = input_ids.clone()
            llm_input_ids = torch.where(multimodal_mask, self.config.text_config.pad_token_id, llm_input_ids)
            inputs_embeds = self.get_input_embeddings()(llm_input_ids)

        text_config = self.config.get_text_config()
        if per_layer_inputs is None and text_config.hidden_size_per_layer_input:
            pad_embedding = self.language_model.embed_tokens.weight[self.config.text_config.pad_token_id, :]
            multimodal_mask = multimodal_mask.to(inputs_embeds.device)
            llm_inputs_embeds = torch.where(multimodal_mask[..., None], pad_embedding.view(1, 1, -1), inputs_embeds)
            per_layer_inputs = self.language_model.get_per_layer_inputs(llm_input_ids, llm_inputs_embeds)

        bypassed_masks = _try_bypass_gemma4_masks(
            text_config,
            inputs_embeds,
            attention_mask,
            cache,
            kwargs,
            logits_to_keep=kwargs.get("logits_to_keep", 0),
        )
        if bypassed_masks is not None:
            causal_mask_mapping = bypassed_masks
            lm_position_ids = None
        else:
            if (
                isinstance(self.language_model, modeling_gemma4.Gemma4TextModel)
                and getattr(type(self.language_model).forward, _PATCHED_ATTR, False)
                and not _has_module_hooks(self.language_model)
            ):
                lm_position_ids, _ = _resolve_synthesized_rotary(self.language_model, inputs_embeds)
            else:
                lm_position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
                mark_unpacked_position_ids(lm_position_ids)
            causal_mask_mapping = modeling_gemma4.create_masks_for_generate(
                config=text_config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=cache,
                position_ids=lm_position_ids,
            )

        kwargs.pop("return_dict", None)
        outputs = self.language_model(
            per_layer_inputs=per_layer_inputs,
            attention_mask=causal_mask_mapping,
            position_ids=lm_position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        return modeling_gemma4.Gemma4ModelOutputWithPast(**outputs, image_outputs=None, audio_outputs=None)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(model_cls, forward)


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
    kv_shared_head_dims: set[int] = set()
    kv_packed_head_dims: set[int] = set()
    dtype: torch.dtype | None = None
    device: torch.device | None = None
    for module in model.modules():
        if isinstance(module, attn_cls):
            head_dims.add(int(module.head_dim))
            if module.v_proj is None:
                kv_shared_head_dims.add(int(module.head_dim))
            else:
                kv_packed_head_dims.add(int(module.head_dim))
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
        sorted_shared = sorted(kv_shared_head_dims)
        sorted_packed = sorted(kv_packed_head_dims)
        for hidden_size in sorted(hidden_sizes):
            warm_gemma4_norm_kernels(
                hidden_size,
                dtype=dtype,
                device=device,
                mlp_width=mlp_width,
                router_top_k=router_top_k,
                router_num_experts=router_num_experts,
                kv_shared_head_dim=sorted_shared[0] if sorted_shared else None,
                kv_packed_head_dim=sorted_packed[0] if sorted_packed else None,
            )
            for extra_d in sorted_shared[1:]:
                warm_gemma4_norm_kernels(hidden_size, dtype=dtype, device=device, kv_shared_head_dim=extra_d)
            for extra_d in sorted_packed[1:]:
                warm_gemma4_norm_kernels(hidden_size, dtype=dtype, device=device, kv_packed_head_dim=extra_d)


def apply_gemma4_patches() -> None:
    """Install Gemma 4's bit-exact fused RoPE attention, decoder-layer, and rotary/mask-cache model forwards."""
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
    _patch_gemma4_text_model()
    _patch_gemma4_model()
    register_kernel_warmup(_warm_gemma4_kernels)
