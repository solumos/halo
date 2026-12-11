"""Mistral4 MLA attention and fused residual-add RMSNorm on Triton kernels (``halo/kernels/mla_rotary.py``,
``halo/kernels/rms_norm.py``), behind ``HALO_MISTRAL4_MLA_KERNELS`` and ``HALO_TRITON_LLAMA_RMS_NORM``.
Unsupported calls fall back cleanly to upstream's forwards."""

from __future__ import annotations

import functools
import logging
import threading

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint
import transformers.models.mistral4.modeling_mistral4 as mistral4_modeling
from torch import nn
from torch.autograd.function import once_differentiable
from transformers.integrations.flash_attention import flash_attention_forward
from transformers.modeling_outputs import MoeModelOutputWithPast

from halo.env import env_flag, uses_direct_flash_replay, uses_ep_async_dw
from halo.hardware import begin_cuda_capture_scope, end_cuda_capture_scope, is_cuda_stream_capturing
from halo.kernels.grouped_mm import grouped_mm_output_replay
from halo.kernels.mla_rotary import (
    mla_kv_proj_qkv_rope_scale_expand,
    mla_pre_attn_backward_from_dqkv,
    mla_pre_attn_forward_no_grad,
    mla_pre_attn_replay,
    mla_q_replay_kv_proj_rope_expand,
    mla_qkv_rope_scale_expand,
    warm_mla_rotary_kernels,
)
from halo.kernels.rms_norm import (
    dual_llama_rms_norm_split_bwd,
    dual_llama_rms_norm_split_fwd,
    dual_llama_rms_norm_split_scale_with_rstd,
    fused_dual_llama_rms_norm_split,
    fused_dual_llama_rms_norm_split_with_rstd,
    fused_residual_add_rms_norm_stacked_linear,
    fused_rms_norm_stacked_linear,
    fused_rms_norm_with_residual,
    llama_rms_norm_with_rstd,
    replay_dual_llama_rms_norm_split,
    replay_dual_llama_rms_norm_split_full,
    replay_fused_rms_norm_with_residual,
    replay_residual_add_llama_rms_norm,
    replay_residual_add_llama_rms_norm_from_rstd,
    replay_residual_add_rms_norm_full,
    residual_add_llama_rms_norm,
    residual_add_llama_rms_norm_with_rstd,
    supports_fused_rms_norm,
    supports_residual_add_llama_rms_norm,
    uses_triton_llama_rms_norm,
    warm_dual_llama_rms_norm_split_kernels,
    warm_llama_rms_norm_kernels,
)
from halo.log import warn_once
from halo.models.adaptive_checkpointing import is_adaptive_probe_active, is_subblock_checkpointed
from halo.models.attention.backend_setup import (
    is_memoized_all_ones_mask,
    mark_unpacked_position_ids,
    reserve_recompute_replay_bytes,
    resolve_direct_flash_call,
    resolve_direct_flash_lse_backward_spec,
    run_direct_flash_backward,
    run_replayed_direct_flash,
)
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import active_kernel_warmup_scope, register_kernel_warmup
from halo.models.recompute_terminal import (
    SHARED_OVERLAP_MAX_TOKENS,
    ReplayDualLinear,
    ReplayLinear,
    SkipFwdLinearZeroAlloc,
    add_or_skip_recompute,
    has_only_chaining_safe_hooks,
    is_non_chaining_hook,
    is_plain_replay_linear,
    is_recompute_skip_target,
    linear_or_skip_recompute,
    run_with_shared_overlap,
    scoped_glu_replay_reserve,
    scoped_rms_norm_source,
    scoped_shared_overlap,
    set_recompute_skip_target_id,
    supports_shared_experts_overlap,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MIN_FUSED_QKV_A_TOKENS = 1024
_MIN_FUSED_KV_B_TOKENS = 2048
_MIN_MLA_REPLAY_TOKENS = 2048
_MIN_SHARED_MLP_REPLAY_TOKENS = 2048
_MIN_FULL_NORM_REPLAY_TOKENS = 8192
# Fallback margins when Mistral4Attention / Mistral4DecoderLayer runs standalone outside Mistral4Model.forward:
# strictly descending ROI: Tier 1 (qkv_a/o_proj/shared_gu/gmm_gate_up, 4096 FLOP/B -> 0 GiB) > Tier 2 (gmm_down,
# 2048 FLOP/B -> 2 GiB) > Tier 3a (lean mla_q, 1024 FLOP/B -> 4 GiB) > Tier 3b (full mla_qkv, 469 FLOP/B -> 6 GiB).
_MLA_QKV_FALLBACK_MARGIN_BYTES = 6 * 1024**3
_MLA_Q_FALLBACK_MARGIN_BYTES = 4 * 1024**3
_GMM_DOWN_FALLBACK_MARGIN_BYTES = 2 * 1024**3
_MISTRAL4_REPLAY_CAP_RATIO = (3, 8)
_mistral4_replay_tls = threading.local()
_DIRECT_FLASH_IMPLS = frozenset({"flash_attention_4", "flash_attention_3", "flash_attention_2"})
_UPSTREAM_MISTRAL4_MLP_CLS = mistral4_modeling.Mistral4MLP
_FORWARD_ATTR = "_halo_mistral4_mla_kernels"
_DECODER_FORWARD_ATTR = "_halo_mistral4_residual_rms_norm"
_MLP_FORWARD_ATTR = "_halo_mistral4_mlp_recompute_skip"
_MODEL_FORWARD_ATTR = "_halo_mistral4_model_forward"
_NO_RNG_CKPT_ATTR = "_halo_mistral4_no_rng_ckpt"
_ZERO_BASED_UNPACKED_POS_ATTR = "_halo_mistral4_zero_based_pos_ver"
_CHAIN_PEAK_BYTES_ATTR = "_halo_mistral4_chain_peak_bytes"
_ROTARY_CACHE_ATTR = "_halo_mistral4_rotary_cache"
# Keep >=8 GiB unreserved margin above Step-1 peak (and >=16 GiB free headroom) and cap interior chaining at 4 GiB
# so freed VRAM at T=49k reinvests into 6-12x higher-ROI Tier-1 GEMM replay; Boundary 36 stays free at 0 VRAM.
_INTER_LAYER_CHAIN_STEP2_MARGIN_BYTES = 8 * 1024**3
_INTER_LAYER_CHAIN_MIN_FREE_BYTES = 16 * 1024**3
_INTER_LAYER_CHAIN_MAX_EXTRA_BYTES = 4 * 1024**3
_EXPECTED_FALLBACK = "off CUDA, empty input, or active KV cache"
_warned_fallbacks: set[str] = set()


def _is_unit_mla_scale(position_ids: torch.Tensor, seq_length: int, orig_max_pe: int, beta: float) -> bool:
    if beta == 0.0:
        return True
    return (
        seq_length <= orig_max_pe
        and not position_ids.is_inference()
        and getattr(position_ids, _ZERO_BASED_UNPACKED_POS_ATTR, None) == position_ids._version
    )


def uses_mistral4_mla_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MISTRAL4_MLA_KERNELS", True)


def _scale_params(module: nn.Module) -> tuple[float, int] | None:
    rope_params = getattr(module.config, "rope_parameters", None) or {}
    beta = rope_params.get("llama_4_scaling_beta")
    orig_max_pe = rope_params.get("original_max_position_embeddings")
    if beta is None or orig_max_pe is None or int(orig_max_pe) <= 0:
        return None
    return float(beta), int(orig_max_pe)


def _unfusable_reason(
    module: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    position_ids: torch.Tensor | None,
    cache,
    scale_params: tuple[float, int] | None,
) -> str | None:
    if not hidden_states.is_cuda or hidden_states.numel() == 0 or cache is not None:
        return _EXPECTED_FALLBACK
    if position_ids is None:
        return "missing position_ids"
    cos, sin = position_embeddings
    if not (cos.is_cuda and sin.is_cuda and position_ids.is_cuda):
        return _EXPECTED_FALLBACK
    if scale_params is None:
        return "rope_parameters without llama_4_scaling_beta or positive original_max_position_embeddings"
    if (
        module.qk_rope_head_dim <= 0
        or module.qk_rope_head_dim % 2 != 0
        or module.qk_nope_head_dim <= 0
        or module.v_head_dim <= 0
    ):
        return (
            f"odd or empty MLA dims (nope={module.qk_nope_head_dim}, "
            f"rope={module.qk_rope_head_dim}, v={module.v_head_dim})"
        )
    compute_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else hidden_states.dtype
    if compute_dtype not in _SUPPORTED_DTYPES or cos.dtype != compute_dtype or sin.dtype != compute_dtype:
        return f"dtype mismatch (compute={compute_dtype}, cos={cos.dtype}, sin={sin.dtype})"
    return None


def _log_fallback(reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            reason,
            "Mistral4Attention runs upstream's forward where %s.",
            reason,
        )


def _norm_eps(norm: nn.Module) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    return eps if eps is not None else getattr(norm, "eps", 1e-6)


def _has_global_hooks() -> bool:
    return bool(
        torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or torch.nn.modules.module._global_backward_hooks
        or torch.nn.modules.module._global_backward_pre_hooks
    )


def _has_no_hooks(module: nn.Module) -> bool:
    return not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _can_alias_cat2_dim0(w1: torch.Tensor, w2: torch.Tensor) -> bool:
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


def _stacked_linear_backward(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    need_x: bool,
    need_w1: bool,
    need_w2: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if x.numel() == 0:
        return (
            torch.empty_like(x) if need_x else None,
            torch.zeros_like(w1) if need_w1 else None,
            torch.zeros_like(w2) if need_w2 else None,
        )
    with torch.amp.autocast(w1.device.type, enabled=False):
        if grad_out.dtype != x.dtype:
            grad_out = grad_out.to(x.dtype)
        go_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        dx: torch.Tensor | None = None
        if need_x:
            w_cat = _try_alias_cat2_dim0_no_grad(w1, w2)
            if w_cat is None and x.nbytes > 2 * (w1.nbytes + w2.nbytes):
                w_cat = torch.cat((w1, w2), dim=0)
            if w_cat is not None:
                dx = torch.mm(go_2d, w_cat).view_as(x)
                del w_cat
            else:
                g1, g2 = go_2d.split((w1.shape[0], w2.shape[0]), dim=-1)
                dx_2d = torch.mm(g1, w1)
                torch.addmm(dx_2d, g2, w2, out=dx_2d)
                dx = dx_2d.view_as(x)
        dw1: torch.Tensor | None = None
        dw2: torch.Tensor | None = None
        if need_w1 or need_w2:
            x_2d = x.reshape(-1, x.shape[-1])
            if 0 in x_2d.stride():
                x_2d = x_2d.contiguous()
            dw_cat = torch.mm(go_2d.t(), x_2d)
            p1, p2 = dw_cat.split((w1.shape[0], w2.shape[0]), dim=0)
            dw1 = p1 if need_w1 else None
            dw2 = p2 if need_w2 else None
    return dx, dw1, dw2


class _FusedStackedLinear(torch.autograd.Function):
    """Fused 2-way linear saving original weights rather than ``w_cat`` (FSDP2-reshard safe, zero-``w_cat`` bwd)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w1, w2)
        m1, m2 = w1.shape[0], w2.shape[0]
        total_out = m1 + m2
        if x.numel() == 0:
            out_dtype = (
                torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
            )
            return x.new_empty((*x.shape[:-1], total_out), dtype=out_dtype)
        w_cat = _try_alias_cat2_dim0_no_grad(w1, w2)
        if w_cat is None:
            if (
                x.is_cuda
                and not (
                    torch.is_autocast_enabled(x.device.type) and x.dtype != torch.get_autocast_dtype(x.device.type)
                )
                and x.nbytes <= 2 * (w1.nbytes + w2.nbytes)
                and w1.dtype == x.dtype
                and w2.dtype == x.dtype
                and w1.is_contiguous()
                and w2.is_contiguous()
                and (m1 % 8) == 0
                and (m2 % 8) == 0
            ):
                x_2d = x.reshape(-1, x.shape[-1])
                if 0 in x_2d.stride():
                    x_2d = x_2d.contiguous()
                out_2d = x.new_empty((x_2d.shape[0], total_out))
                with torch.amp.autocast(x.device.type, enabled=False):
                    torch.mm(x_2d, w1.t(), out=out_2d[:, :m1])
                    torch.mm(x_2d, w2.t(), out=out_2d[:, m1:])
                return out_2d.view(*x.shape[:-1], total_out)
            w_cat = torch.cat((w1, w2), dim=0)
        out = F.linear(x, w_cat)
        del w_cat
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, w1, w2 = ctx.saved_tensors
        return _stacked_linear_backward(
            x,
            w1,
            w2,
            grad_out,
            need_x=ctx.needs_input_grad[0],
            need_w1=ctx.needs_input_grad[1],
            need_w2=ctx.needs_input_grad[2],
        )


class _ReplayStackedLinear(torch.autograd.Function):
    """Pass-2 recompute replay for stacked 2-way linear (zero fwd GEMM, exact zero-``w_cat`` bwd)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, saved_out: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w1, w2)
        out = saved_out.detach()
        if out.is_cuda:
            out.record_stream(torch.cuda.current_stream(out.device))
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, w1, w2 = ctx.saved_tensors
        dx, dw1, dw2 = _stacked_linear_backward(
            x,
            w1,
            w2,
            grad_out,
            need_x=ctx.needs_input_grad[0],
            need_w1=ctx.needs_input_grad[2],
            need_w2=ctx.needs_input_grad[3],
        )
        return dx, None, dw1, dw2


_ReplayLinear = ReplayLinear
_is_plain_replay_linear = is_plain_replay_linear


def _can_fuse_qkv_a(module: nn.Module, batch_size: int, seq_length: int) -> bool:
    """True when ``q_a_proj`` and ``kv_a_proj_with_mqa`` can share one input GEMM (saves 1 fwd + 1 bwd read of
    ``hidden_states``, the ``dx`` add, and unlocks fused dual RMSNorm + split at ``T >= 1024``)."""
    if batch_size * seq_length < _MIN_FUSED_QKV_A_TOKENS:
        return False
    q_a = module.q_a_proj
    kv_a = module.kv_a_proj_with_mqa
    return (
        type(q_a) is nn.Linear
        and type(kv_a) is nn.Linear
        and q_a.bias is None
        and kv_a.bias is None
        and "forward" not in vars(q_a)
        and "forward" not in vars(kv_a)
        and _has_no_hooks(q_a)
        and _has_no_hooks(kv_a)
        and q_a.weight.dtype == kv_a.weight.dtype
        and q_a.weight.shape[0] == module.q_lora_rank
        and kv_a.weight.shape[0] == module.kv_lora_rank + module.qk_rope_head_dim
        and not hasattr(q_a.weight, "_local_tensor")
        and not hasattr(kv_a.weight, "_local_tensor")
        and type(q_a.weight.data) is torch.Tensor
        and type(kv_a.weight.data) is torch.Tensor
    )


def _can_fuse_qkv_a_norms(module: nn.Module, qkv_a: torch.Tensor) -> bool:
    """True when packed ``qkv_a`` can run ``q_a_layernorm + kv_a_layernorm + k_rot`` split in one Triton kernel."""
    if not uses_triton_llama_rms_norm() or qkv_a.numel() == 0:
        return False
    q_norm = module.q_a_layernorm
    kv_norm = module.kv_a_layernorm
    if (
        not isinstance(q_norm, mistral4_modeling.Mistral4RMSNorm)
        or not isinstance(kv_norm, mistral4_modeling.Mistral4RMSNorm)
        or not getattr(q_norm, "with_scale", True)
        or not getattr(kv_norm, "with_scale", True)
        or not _has_no_hooks(q_norm)
        or not _has_no_hooks(kv_norm)
    ):
        return False
    w_q = getattr(q_norm, "weight", None)
    w_kv = getattr(kv_norm, "weight", None)
    if w_q is None or w_kv is None or w_q.ndim != 1 or w_kv.ndim != 1:
        return False
    d_q, d_kv, d_rot = module.q_lora_rank, module.kv_lora_rank, module.qk_rope_head_dim
    return (
        d_q > 0
        and d_kv > 0
        and d_rot > 0
        and qkv_a.shape[-1] == d_q + d_kv + d_rot
        and w_q.shape[0] == d_q
        and w_kv.shape[0] == d_kv
        and supports_fused_rms_norm(qkv_a, w_q)
        and supports_fused_rms_norm(qkv_a, w_kv)
    )


def _can_fuse_kv_b_proj(
    module, kv_normed: torch.Tensor, q_states: torch.Tensor, batch_size: int, seq_length: int
) -> bool:
    """True when ``kv_b_proj`` can fuse with MLA backward to eliminate the ``dv`` packing copy into ``dkv_b``."""
    if batch_size * seq_length < _MIN_FUSED_KV_B_TOKENS or not torch.is_grad_enabled():
        return False
    kv_b_proj = module.kv_b_proj
    if type(kv_b_proj) is not nn.Linear or kv_b_proj.bias is not None or not _has_no_hooks(kv_b_proj):
        return False
    w = kv_b_proj.weight
    if (
        type(w) not in (torch.Tensor, nn.Parameter)
        or hasattr(w, "_local_tensor")
        or type(w.data) is not torch.Tensor
        or not w.is_cuda
        or not kv_normed.is_cuda
        or not w.is_contiguous()
        or not kv_normed.is_contiguous()
        or w.dtype != kv_normed.dtype
        or w.dtype != q_states.dtype
        or w.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    if torch.is_autocast_enabled() and w.dtype != torch.get_autocast_dtype("cuda"):
        return False
    num_heads = q_states.shape[-1] // module.qk_head_dim if q_states.ndim == 3 else q_states.shape[2]
    return (
        w.shape[0] == num_heads * (module.qk_nope_head_dim + module.v_head_dim) and w.shape[1] == kv_normed.shape[-1]
    )


@functools.cache
def _device_total_memory(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).total_memory


def _resolve_direct_flash(
    module: nn.Module,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    batch_size: int,
    seq_length: int,
    query_states: torch.Tensor,
    kwargs: dict,
):
    """Return ``(flash_fn, call_kwargs, is_varlen)`` for direct dense BSHD or 3-D varlen FlashAttention dispatch,
    skipping BHSD transposes and transformers' per-layer wrapper chain, or ``None`` when any fallback holds."""
    if module.qk_head_dim != module.v_head_dim:
        return None
    impl = module.config._attn_implementation
    if impl not in _DIRECT_FLASH_IMPLS:
        return None
    if mistral4_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(impl, None) is not flash_attention_forward:
        return None
    if "position_ids" in kwargs:
        flash_kwargs = kwargs
    elif not kwargs:
        flash_kwargs = {"position_ids": position_ids}
    else:
        flash_kwargs = dict(kwargs)
        flash_kwargs["position_ids"] = position_ids
    return resolve_direct_flash_call(module, impl, attention_mask, batch_size, seq_length, query_states, flash_kwargs)


def _can_replay_mla_pre_attn(
    module: nn.Module, q_proj_mod: nn.Module, q_in: torch.Tensor, kv_normed: torch.Tensor
) -> bool:
    if not (_is_plain_replay_linear(q_proj_mod, q_in) and _is_plain_replay_linear(module.kv_b_proj, kv_normed)):
        return False
    if q_in.dtype != kv_normed.dtype or not kv_normed.is_contiguous():
        return False
    num_heads = q_proj_mod.weight.shape[0] // module.qk_head_dim
    return (
        q_proj_mod.weight.shape[0] == num_heads * module.qk_head_dim
        and q_proj_mod.weight.shape[1] == q_in.shape[-1]
        and module.kv_b_proj.weight.shape[0] == num_heads * (module.qk_nope_head_dim + module.v_head_dim)
        and module.kv_b_proj.weight.shape[1] == kv_normed.shape[-1]
    )


class _LeanUnckptMlaAttention(torch.autograd.Function):
    """Uncheckpointed MLA attention dropping expanded ``(Q, K, V)`` across backward (``-128 MiB/L @4k``,
    ``-512 MiB/L @16k``) and recomputing ``q_b_proj + kv_b_proj + RoPE`` from compact ``(q_in, kv_normed, k_rot)``
    while keeping ``(attn_out, lse)`` so FlashAttention forward is never recomputed."""

    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,
        w_q: torch.Tensor,
        kv_normed: torch.Tensor,
        w_kv_b: torch.Tensor,
        k_rot: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        impl: str,
        flash_fn,
        call_kwargs: dict,
        lse_spec: tuple,
        is_varlen: bool,
        d_nope: int,
        d_rope: int,
        d_v: int,
        beta: float,
        orig_max_pe: int,
        interleave: bool,
        zero_copy_v: bool,
        unit_scale: bool,
    ) -> torch.Tensor:
        batch_size, seq_len = q_in.shape[0], q_in.shape[1]
        q_out, k_out, v_out, cos_t, sin_t, pos_t, strides = mla_pre_attn_forward_no_grad(
            q_in,
            w_q,
            kv_normed,
            w_kv_b,
            k_rot,
            cos,
            sin,
            position_ids,
            d_nope=d_nope,
            d_rope=d_rope,
            d_v=d_v,
            beta=beta,
            orig_max_pe=orig_max_pe,
            interleave=interleave,
            zero_copy_v=zero_copy_v,
            unit_scale=unit_scale,
        )
        if is_varlen:
            q_fa = q_out.view(batch_size * seq_len, -1, d_nope + d_rope)
            k_fa = k_out.view(batch_size * seq_len, -1, d_nope + d_rope)
            v_fa = v_out.squeeze(0) if batch_size == 1 else v_out.reshape(batch_size * seq_len, -1, d_v)
        else:
            q_fa, k_fa, v_fa = q_out, k_out, v_out
        lse_key, win_l, win_r, cu_q, cu_k, max_q, max_k = lse_spec
        lse_kwargs = dict(call_kwargs)
        lse_kwargs[lse_key] = True
        if cu_q is not None:
            lse_kwargs["cu_seqlens_q"] = cu_q
            lse_kwargs["cu_seqlens_k"] = cu_k
        with torch.no_grad():
            res = flash_fn(q_fa, k_fa, v_fa, **lse_kwargs)
        del q_out, k_out, v_out, q_fa, k_fa, v_fa
        attn_out, lse = res[0], res[1]
        k_rot_save = k_rot.contiguous() if k_rot._base is not None else k_rot
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(q_in, w_q, kv_normed, w_kv_b, k_rot_save, cos_t, sin_t, pos_t, attn_out, lse, cu_q, cu_k)
        ctx.strides = strides
        ctx.dims = (d_nope, d_rope, d_v, float(beta), float(orig_max_pe), interleave)
        ctx.k_rot_shape = k_rot.shape
        ctx.impl = impl
        ctx.is_varlen = is_varlen
        ctx.zero_copy_v = zero_copy_v
        ctx.unit_scale = unit_scale
        ctx.softmax_scale = float(call_kwargs["softmax_scale"])
        ctx.causal = bool(call_kwargs["causal"])
        ctx.win_l = win_l
        ctx.win_r = win_r
        ctx.deterministic = bool(call_kwargs.get("deterministic", False))
        ctx.max_q = max_q
        ctx.max_k = max_k
        ctx.batch_size = batch_size
        ctx.seq_len = seq_len
        ctx.d_nope = d_nope
        ctx.d_rope = d_rope
        ctx.d_v = d_v
        return attn_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None or not any(ctx.needs_input_grad[:5]):
            return (None,) * 21
        q_in, w_q, kv_normed, w_kv_b, k_rot_save, cos_t, sin_t, pos_t, attn_out, lse, cu_q, cu_k = ctx.saved_tensors
        d_nope, d_rope, d_v, beta, orig_max_pe, interleave = ctx.dims
        q_out, k_out, v_out, *_ = mla_pre_attn_forward_no_grad(
            q_in,
            w_q,
            kv_normed,
            w_kv_b,
            k_rot_save,
            cos_t,
            sin_t,
            pos_t,
            d_nope=d_nope,
            d_rope=d_rope,
            d_v=d_v,
            beta=beta,
            orig_max_pe=int(orig_max_pe),
            interleave=interleave,
            zero_copy_v=ctx.zero_copy_v,
            unit_scale=ctx.unit_scale,
        )
        if ctx.is_varlen:
            q_fa = q_out.view(ctx.batch_size * ctx.seq_len, -1, d_nope + d_rope)
            k_fa = k_out.view(ctx.batch_size * ctx.seq_len, -1, d_nope + d_rope)
            v_fa = v_out.squeeze(0) if ctx.batch_size == 1 else v_out.reshape(ctx.batch_size * ctx.seq_len, -1, d_v)
            dout_fa = grad_out.reshape(ctx.batch_size * ctx.seq_len, -1, d_v)
        else:
            q_fa, k_fa, v_fa = q_out, k_out, v_out
            dout_fa = grad_out
        dq_fa, dk_fa, dv_fa = run_direct_flash_backward(
            ctx.impl,
            dout_fa,
            q_fa,
            k_fa,
            v_fa,
            attn_out,
            lse,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            window_left=ctx.win_l,
            window_right=ctx.win_r,
            deterministic=ctx.deterministic,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=ctx.max_q,
            max_seqlen_k=ctx.max_k,
        )
        del q_out, k_out, v_out, q_fa, k_fa, v_fa
        if ctx.is_varlen:
            num_heads = dq_fa.shape[1]
            grad_q = dq_fa.view(ctx.batch_size, ctx.seq_len, num_heads, d_nope + d_rope)
            grad_k = dk_fa.view(ctx.batch_size, ctx.seq_len, num_heads, d_nope + d_rope)
            grad_v = dv_fa.view(ctx.batch_size, ctx.seq_len, num_heads, d_v)
        else:
            grad_q, grad_k, grad_v = dq_fa, dk_fa, dv_fa
        d_q_in, d_w_q, d_kv_normed, d_w_kv_b, d_k_rot = mla_pre_attn_backward_from_dqkv(
            q_in,
            w_q,
            kv_normed,
            w_kv_b,
            cos_t,
            sin_t,
            pos_t,
            ctx.strides,
            ctx.dims,
            ctx.k_rot_shape,
            grad_q,
            grad_k,
            grad_v,
            need_q_in=ctx.needs_input_grad[0],
            need_w_q=ctx.needs_input_grad[1],
            need_kv_in=ctx.needs_input_grad[2],
            need_w_kv=ctx.needs_input_grad[3],
            need_k_rot=ctx.needs_input_grad[4],
            in_place_dq=True,
            unit_scale=ctx.unit_scale,
        )
        return (d_q_in, d_w_q, d_kv_normed, d_w_kv_b, d_k_rot) + (None,) * 16


class _LeanUnckptDualNormMlaAttention(torch.autograd.Function):
    """Uncheckpointed MLA attention fusing ``_DualLlamaRmsNormSplit`` + ``_LeanUnckptMlaAttention``: drops expanded
    ``(Q, K, V)`` AND intermediate ``(q_in, kv_normed, k_rot)`` across backward (``-138.5 MiB/L @4k``,
    ``-554 MiB/L @16k``) while keeping ``(qkv_a, rstd_pair, attn_out, lse)`` so FlashAttention forward is never
    recomputed."""

    @staticmethod
    def forward(
        ctx,
        qkv_a: torch.Tensor,
        w_q_norm: torch.Tensor,
        w_kv_norm: torch.Tensor,
        w_q: torch.Tensor,
        w_kv_b: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        impl: str,
        flash_fn,
        call_kwargs: dict,
        lse_spec: tuple,
        is_varlen: bool,
        d_q: int,
        d_kv: int,
        d_nope: int,
        d_rope: int,
        d_v: int,
        eps_q: float,
        eps_kv: float,
        beta: float,
        orig_max_pe: int,
        interleave: bool,
        zero_copy_v: bool,
        unit_scale: bool,
    ) -> torch.Tensor:
        batch_size, seq_len = qkv_a.shape[0], qkv_a.shape[1]
        qkv_a_2d, _wq_n, _wkv_n, q_in, kv_normed, k_rot, rstd_pair = dual_llama_rms_norm_split_fwd(
            qkv_a, w_q_norm, w_kv_norm, d_q, d_kv, d_rope, eps_q, eps_kv, save_rstd=True
        )
        assert rstd_pair is not None
        q_out, k_out, v_out, cos_t, sin_t, pos_t, strides = mla_pre_attn_forward_no_grad(
            q_in,
            w_q,
            kv_normed,
            w_kv_b,
            k_rot,
            cos,
            sin,
            position_ids,
            d_nope=d_nope,
            d_rope=d_rope,
            d_v=d_v,
            beta=beta,
            orig_max_pe=orig_max_pe,
            interleave=interleave,
            zero_copy_v=zero_copy_v,
            unit_scale=unit_scale,
        )
        k_rot_shape = k_rot.shape
        del q_in, kv_normed, k_rot
        if is_varlen:
            q_fa = q_out.view(batch_size * seq_len, -1, d_nope + d_rope)
            k_fa = k_out.view(batch_size * seq_len, -1, d_nope + d_rope)
            v_fa = v_out.squeeze(0) if batch_size == 1 else v_out.reshape(batch_size * seq_len, -1, d_v)
        else:
            q_fa, k_fa, v_fa = q_out, k_out, v_out
        lse_key, win_l, win_r, cu_q, cu_k, max_q, max_k = lse_spec
        lse_kwargs = dict(call_kwargs)
        lse_kwargs[lse_key] = True
        if cu_q is not None:
            lse_kwargs["cu_seqlens_q"] = cu_q
            lse_kwargs["cu_seqlens_k"] = cu_k
        with torch.no_grad():
            res = flash_fn(q_fa, k_fa, v_fa, **lse_kwargs)
        del q_out, k_out, v_out, q_fa, k_fa, v_fa
        attn_out, lse = res[0], res[1]
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(
            qkv_a_2d, w_q_norm, w_kv_norm, rstd_pair, w_q, w_kv_b, cos_t, sin_t, pos_t, attn_out, lse, cu_q, cu_k
        )
        ctx.qkv_a_shape = qkv_a.shape
        ctx.norm_dims = (d_q, d_kv, d_rope)
        ctx.strides = strides
        ctx.dims = (d_nope, d_rope, d_v, float(beta), float(orig_max_pe), interleave)
        ctx.k_rot_shape = k_rot_shape
        ctx.impl = impl
        ctx.is_varlen = is_varlen
        ctx.zero_copy_v = zero_copy_v
        ctx.unit_scale = unit_scale
        ctx.softmax_scale = float(call_kwargs["softmax_scale"])
        ctx.causal = bool(call_kwargs["causal"])
        ctx.win_l = win_l
        ctx.win_r = win_r
        ctx.deterministic = bool(call_kwargs.get("deterministic", False))
        ctx.max_q = max_q
        ctx.max_k = max_k
        ctx.batch_size = batch_size
        ctx.seq_len = seq_len
        return attn_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None or not any(ctx.needs_input_grad[:5]):
            return (None,) * 25
        qkv_a_2d, w_q_norm, w_kv_norm, rstd_pair, w_q, w_kv_b, cos_t, sin_t, pos_t, attn_out, lse, cu_q, cu_k = (
            ctx.saved_tensors
        )
        d_q, d_kv, d_rot = ctx.norm_dims
        d_nope, d_rope, d_v, beta, orig_max_pe, interleave = ctx.dims
        q_in, kv_normed, k_rot = dual_llama_rms_norm_split_scale_with_rstd(
            qkv_a_2d, (ctx.batch_size, ctx.seq_len), w_q_norm, w_kv_norm, rstd_pair, d_q, d_kv, d_rot
        )
        q_out, k_out, v_out, *_ = mla_pre_attn_forward_no_grad(
            q_in,
            w_q,
            kv_normed,
            w_kv_b,
            k_rot,
            cos_t,
            sin_t,
            pos_t,
            d_nope=d_nope,
            d_rope=d_rope,
            d_v=d_v,
            beta=beta,
            orig_max_pe=int(orig_max_pe),
            interleave=interleave,
            zero_copy_v=ctx.zero_copy_v,
            unit_scale=ctx.unit_scale,
        )
        del k_rot
        if ctx.is_varlen:
            q_fa = q_out.view(ctx.batch_size * ctx.seq_len, -1, d_nope + d_rope)
            k_fa = k_out.view(ctx.batch_size * ctx.seq_len, -1, d_nope + d_rope)
            v_fa = v_out.squeeze(0) if ctx.batch_size == 1 else v_out.reshape(ctx.batch_size * ctx.seq_len, -1, d_v)
            dout_fa = grad_out.reshape(ctx.batch_size * ctx.seq_len, -1, d_v)
        else:
            q_fa, k_fa, v_fa = q_out, k_out, v_out
            dout_fa = grad_out
        dq_fa, dk_fa, dv_fa = run_direct_flash_backward(
            ctx.impl,
            dout_fa,
            q_fa,
            k_fa,
            v_fa,
            attn_out,
            lse,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            window_left=ctx.win_l,
            window_right=ctx.win_r,
            deterministic=ctx.deterministic,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=ctx.max_q,
            max_seqlen_k=ctx.max_k,
        )
        del q_out, k_out, v_out, q_fa, k_fa, v_fa
        if ctx.is_varlen:
            num_heads = dq_fa.shape[1]
            grad_q = dq_fa.view(ctx.batch_size, ctx.seq_len, num_heads, d_nope + d_rope)
            grad_k = dk_fa.view(ctx.batch_size, ctx.seq_len, num_heads, d_nope + d_rope)
            grad_v = dv_fa.view(ctx.batch_size, ctx.seq_len, num_heads, d_v)
        else:
            grad_q, grad_k, grad_v = dq_fa, dk_fa, dv_fa
        need_qkv_a, need_w_q_norm, need_w_kv_norm, need_w_q, need_w_kv_b = ctx.needs_input_grad[:5]
        d_q_in, d_w_q, d_kv_normed, d_w_kv_b, d_k_rot = mla_pre_attn_backward_from_dqkv(
            q_in,
            w_q,
            kv_normed,
            w_kv_b,
            cos_t,
            sin_t,
            pos_t,
            ctx.strides,
            ctx.dims,
            ctx.k_rot_shape,
            grad_q,
            grad_k,
            grad_v,
            need_q_in=need_qkv_a or need_w_q_norm,
            need_w_q=need_w_q,
            need_kv_in=need_qkv_a or need_w_kv_norm,
            need_w_kv=need_w_kv_b,
            need_k_rot=need_qkv_a,
            in_place_dq=True,
            unit_scale=ctx.unit_scale,
        )
        del q_in, kv_normed
        d_qkv_a, d_w_q_norm, d_w_kv_norm = dual_llama_rms_norm_split_bwd(
            qkv_a_2d,
            ctx.qkv_a_shape,
            w_q_norm,
            w_kv_norm,
            rstd_pair,
            d_q,
            d_kv,
            d_rot,
            d_q_in,
            d_kv_normed,
            d_k_rot,
            compute_dx=need_qkv_a,
            compute_dw_q=need_w_q_norm,
            compute_dw_kv=need_w_kv_norm,
        )
        return (d_qkv_a, d_w_q_norm, d_w_kv_norm, d_w_q, d_w_kv_b) + (None,) * 20


def _build_forward(original):
    @takes_legacy_cache_names
    @functools.wraps(original)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        cache=None,
        **kwargs,
    ):
        if not uses_mistral4_mla_kernels():
            return original(
                self, hidden_states, position_embeddings, attention_mask, position_ids, cache=cache, **kwargs
            )
        precomp_entry = getattr(_mistral4_replay_tls, "precomputed_qkv_a", None)
        precomp_qkv_a: torch.Tensor | None = None
        if precomp_entry is not None and precomp_entry[0] is self:
            _mistral4_replay_tls.precomputed_qkv_a = None
            precomp_qkv_a = precomp_entry[1]

        scale_params = _scale_params(self)
        reason = _unfusable_reason(self, hidden_states, position_embeddings, position_ids, cache, scale_params)
        if reason is not None:
            _log_fallback(reason)
            return original(
                self, hidden_states, position_embeddings, attention_mask, position_ids, cache=cache, **kwargs
            )

        batch_size, seq_length = hidden_states.shape[:-1]
        scope = active_recompute_scope()
        replay_active = (
            batch_size * seq_length >= _MIN_MLA_REPLAY_TOKENS
            and uses_direct_flash_replay()
            and scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
        )
        slot = scope.slot(self, "mla_replay") if replay_active else None

        cos, sin = position_embeddings
        beta, orig_max_pe = scale_params
        unit_scale = _is_unit_mla_scale(position_ids, seq_length, orig_max_pe, beta)
        interleave = bool(self.config.rope_interleave)
        unckpt_for_bwd = torch.is_grad_enabled() and (scope is None or is_adaptive_probe_active())
        lean_unckpt_ran = False
        direct_flash = None
        can_zero_copy_v = False
        can_in_place_dq = False

        if self.q_lora_rank is None:
            q_proj_mod = self.q_proj
            q_in = hidden_states
            compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
            kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
            kv_normed = self.kv_a_layernorm(kv_pass)
        elif precomp_qkv_a is not None or _can_fuse_qkv_a(self, batch_size, seq_length):
            q_proj_mod = self.q_b_proj
            if precomp_qkv_a is not None:
                qkv_a = precomp_qkv_a
            else:
                w_q_a = self.q_a_proj.weight
                w_kv_a = self.kv_a_proj_with_mqa.weight
                can_use_stacked = (
                    not (torch.is_autocast_enabled("cuda") and hidden_states.dtype != torch.get_autocast_dtype("cuda"))
                    and w_q_a.dtype == hidden_states.dtype
                )
                qkv_a_replayed = False
                if slot is not None and scope.is_recompute and torch.is_grad_enabled() and can_use_stacked:
                    saved_qkv_entry = slot.pop("qkv_a", None)
                    if saved_qkv_entry is not None:
                        saved_qkv_a, qkv_a_lease = saved_qkv_entry
                        if qkv_a_lease is not None:
                            qkv_a_lease.release()
                        if (
                            saved_qkv_a.shape == (batch_size, seq_length, w_q_a.shape[0] + w_kv_a.shape[0])
                            and saved_qkv_a.dtype == hidden_states.dtype
                            and saved_qkv_a.device == hidden_states.device
                            and (hidden_states.requires_grad or w_q_a.requires_grad or w_kv_a.requires_grad)
                        ):
                            qkv_a = _ReplayStackedLinear.apply(hidden_states, saved_qkv_a, w_q_a, w_kv_a)
                            qkv_a_replayed = True
                if not qkv_a_replayed:
                    if can_use_stacked:
                        qkv_a = _FusedStackedLinear.apply(hidden_states, w_q_a, w_kv_a)
                    else:
                        w_qkv_a = torch.cat((w_q_a, w_kv_a), dim=0)
                        qkv_a = F.linear(hidden_states, w_qkv_a)
                    if can_use_stacked and slot is not None and not scope.is_recompute and not torch.is_grad_enabled():
                        qkv_a_lease = _reserve_mistral4_tier1_replay_bytes(qkv_a.device, qkv_a.nbytes)
                        if qkv_a_lease is not None:
                            slot["qkv_a"] = (qkv_a.detach(), qkv_a_lease)
            if _can_fuse_qkv_a_norms(self, qkv_a):
                if (
                    unckpt_for_bwd
                    and (slot is None or "qkv_a_rstd" not in slot)
                    and not torch.is_anomaly_enabled()
                    and not (qkv_a.is_cuda and is_cuda_stream_capturing())
                    and _is_plain_replay_linear(q_proj_mod, qkv_a)
                    and _is_plain_replay_linear(self.kv_b_proj, qkv_a)
                    and (
                        qkv_a.dtype == self.q_a_layernorm.weight.dtype
                        or torch.promote_types(qkv_a.dtype, self.q_a_layernorm.weight.dtype) == qkv_a.dtype
                    )
                    and (
                        qkv_a.dtype == self.kv_a_layernorm.weight.dtype
                        or torch.promote_types(qkv_a.dtype, self.kv_a_layernorm.weight.dtype) == qkv_a.dtype
                    )
                    and (
                        qkv_a.requires_grad
                        or self.q_a_layernorm.weight.requires_grad
                        or self.kv_a_layernorm.weight.requires_grad
                        or q_proj_mod.weight.requires_grad
                        or self.kv_b_proj.weight.requires_grad
                    )
                ):
                    num_heads_lean = q_proj_mod.weight.shape[0] // self.qk_head_dim
                    if (
                        q_proj_mod.weight.shape[0] == num_heads_lean * self.qk_head_dim
                        and q_proj_mod.weight.shape[1] == self.q_lora_rank
                        and self.kv_b_proj.weight.shape[0]
                        == num_heads_lean * (self.qk_nope_head_dim + self.v_head_dim)
                        and self.kv_b_proj.weight.shape[1] == self.kv_lora_rank
                    ):
                        direct_flash = _resolve_direct_flash(
                            self, attention_mask, position_ids, batch_size, seq_length, qkv_a, kwargs
                        )
                        if direct_flash is not None:
                            flash_fn, call_kwargs, is_varlen = direct_flash
                            lse_spec = resolve_direct_flash_lse_backward_spec(
                                self.config._attn_implementation, call_kwargs, is_varlen=is_varlen
                            )
                            if lse_spec is not None:
                                can_zero_copy_v = (
                                    (not is_varlen or batch_size == 1)
                                    and self.qk_nope_head_dim % 8 == 0
                                    and self.v_head_dim % 8 == 0
                                )
                                attn_output = _LeanUnckptDualNormMlaAttention.apply(
                                    qkv_a,
                                    self.q_a_layernorm.weight,
                                    self.kv_a_layernorm.weight,
                                    q_proj_mod.weight,
                                    self.kv_b_proj.weight,
                                    cos,
                                    sin,
                                    position_ids,
                                    self.config._attn_implementation,
                                    flash_fn,
                                    call_kwargs,
                                    lse_spec,
                                    is_varlen,
                                    self.q_lora_rank,
                                    self.kv_lora_rank,
                                    self.qk_nope_head_dim,
                                    self.qk_rope_head_dim,
                                    self.v_head_dim,
                                    _norm_eps(self.q_a_layernorm),
                                    _norm_eps(self.kv_a_layernorm),
                                    beta,
                                    orig_max_pe,
                                    interleave,
                                    can_zero_copy_v,
                                    unit_scale,
                                )
                                attn_weights = None
                                attn_output = (
                                    attn_output.view(batch_size, seq_length, -1)
                                    if attn_output.is_contiguous()
                                    else attn_output.reshape(batch_size, seq_length, -1).contiguous()
                                )
                                lean_unckpt_ran = True
                if not lean_unckpt_ran:
                    replayed_dual_norm = False
                    if slot is not None and scope.is_recompute and torch.is_grad_enabled():
                        rstd_entry = slot.pop("qkv_a_rstd", None)
                        if rstd_entry is not None:
                            saved_rstd_pair, saved_dual_outs, rstd_lease, full_lease = rstd_entry
                            if rstd_lease is not None:
                                rstd_lease.release()
                            if full_lease is not None:
                                full_lease.release()
                            n_rows_qkv = batch_size * seq_length
                            if (
                                saved_rstd_pair.ndim == 2
                                and saved_rstd_pair.shape[0] == 2
                                and saved_rstd_pair.shape[1] == ((n_rows_qkv + 3) & ~3)
                                and saved_rstd_pair.dtype == torch.float32
                                and saved_rstd_pair.device == qkv_a.device
                                and (
                                    qkv_a.requires_grad
                                    or self.q_a_layernorm.weight.requires_grad
                                    or self.kv_a_layernorm.weight.requires_grad
                                )
                            ):
                                out_q_dt = (
                                    qkv_a.dtype
                                    if qkv_a.dtype == self.q_a_layernorm.weight.dtype
                                    else torch.promote_types(qkv_a.dtype, self.q_a_layernorm.weight.dtype)
                                )
                                out_kv_dt = (
                                    qkv_a.dtype
                                    if qkv_a.dtype == self.kv_a_layernorm.weight.dtype
                                    else torch.promote_types(qkv_a.dtype, self.kv_a_layernorm.weight.dtype)
                                )
                                if (
                                    saved_dual_outs is not None
                                    and saved_dual_outs[0].shape == (batch_size, seq_length, self.q_lora_rank)
                                    and saved_dual_outs[1].shape == (batch_size, seq_length, self.kv_lora_rank)
                                    and saved_dual_outs[2].shape == (batch_size, seq_length, self.qk_rope_head_dim)
                                    and saved_dual_outs[0].dtype == out_q_dt
                                    and saved_dual_outs[1].dtype == out_kv_dt
                                    and saved_dual_outs[2].dtype == qkv_a.dtype
                                    and saved_dual_outs[0].device == qkv_a.device
                                    and saved_dual_outs[1].device == qkv_a.device
                                    and saved_dual_outs[2].device == qkv_a.device
                                ):
                                    q_in, kv_normed, k_rot = replay_dual_llama_rms_norm_split_full(
                                        qkv_a,
                                        self.q_a_layernorm.weight,
                                        self.kv_a_layernorm.weight,
                                        saved_dual_outs[0],
                                        saved_dual_outs[1],
                                        saved_dual_outs[2],
                                        saved_rstd_pair,
                                        self.q_lora_rank,
                                        self.kv_lora_rank,
                                        self.qk_rope_head_dim,
                                    )
                                else:
                                    q_in, kv_normed, k_rot = replay_dual_llama_rms_norm_split(
                                        qkv_a,
                                        self.q_a_layernorm.weight,
                                        self.kv_a_layernorm.weight,
                                        saved_rstd_pair,
                                        self.q_lora_rank,
                                        self.kv_lora_rank,
                                        self.qk_rope_head_dim,
                                    )
                                replayed_dual_norm = True
                    if not replayed_dual_norm:
                        if slot is not None and not scope.is_recompute and not torch.is_grad_enabled():
                            prev_rstd = slot.pop("qkv_a_rstd", None)
                            if prev_rstd is not None:
                                if prev_rstd[2] is not None:
                                    prev_rstd[2].release()
                                if prev_rstd[3] is not None:
                                    prev_rstd[3].release()
                            q_in, kv_normed, k_rot, rstd_pair = fused_dual_llama_rms_norm_split_with_rstd(
                                qkv_a,
                                self.q_a_layernorm.weight,
                                self.kv_a_layernorm.weight,
                                self.q_lora_rank,
                                self.kv_lora_rank,
                                self.qk_rope_head_dim,
                                _norm_eps(self.q_a_layernorm),
                                _norm_eps(self.kv_a_layernorm),
                            )
                            rstd_lease = _reserve_mistral4_tier1_replay_bytes(qkv_a.device, rstd_pair.nbytes)
                            if rstd_lease is not None:
                                full_lease = None
                                try:
                                    if batch_size * seq_length >= _MIN_FULL_NORM_REPLAY_TOKENS:
                                        margins_dn = getattr(_mistral4_replay_tls, "margins", None)
                                        t2_margin = (
                                            _MLA_Q_FALLBACK_MARGIN_BYTES if margins_dn is None else margins_dn[1]
                                        )
                                        full_lease = reserve_recompute_replay_bytes(
                                            qkv_a.device,
                                            q_in.nbytes + kv_normed.nbytes + k_rot.nbytes,
                                            reserve_margin_bytes=t2_margin,
                                            max_cap_ratio=_MISTRAL4_REPLAY_CAP_RATIO,
                                        )
                                    saved_outs = (
                                        (q_in.detach(), kv_normed.detach(), k_rot.detach())
                                        if full_lease is not None
                                        else None
                                    )
                                    slot["qkv_a_rstd"] = (rstd_pair.detach(), saved_outs, rstd_lease, full_lease)
                                except BaseException:
                                    rstd_lease.release()
                                    if full_lease is not None:
                                        full_lease.release()
                                    raise
                        else:
                            q_in, kv_normed, k_rot = fused_dual_llama_rms_norm_split(
                                qkv_a,
                                self.q_a_layernorm.weight,
                                self.kv_a_layernorm.weight,
                                self.q_lora_rank,
                                self.kv_lora_rank,
                                self.qk_rope_head_dim,
                                _norm_eps(self.q_a_layernorm),
                                _norm_eps(self.kv_a_layernorm),
                            )
            else:
                q_a, kv_pass, k_rot = torch.split(
                    qkv_a, [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
                )
                q_in = self.q_a_layernorm(q_a)
                kv_normed = self.kv_a_layernorm(kv_pass)
        else:
            q_proj_mod = self.q_b_proj
            q_in = self.q_a_layernorm(self.q_a_proj(hidden_states))
            compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
            kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
            kv_normed = self.kv_a_layernorm(kv_pass)

        mla_qkv_replayed = False
        if not lean_unckpt_ran:
            direct_flash = _resolve_direct_flash(
                self, attention_mask, position_ids, batch_size, seq_length, q_in, kwargs
            )
            is_varlen = direct_flash is not None and direct_flash[2]
            can_in_place_dq = direct_flash is not None and not torch.is_anomaly_enabled()
            can_zero_copy_v = (
                direct_flash is not None
                and (not is_varlen or batch_size == 1)
                and self.qk_nope_head_dim % 8 == 0
                and self.v_head_dim % 8 == 0
            )
        if (
            not lean_unckpt_ran
            and slot is not None
            and scope.is_recompute
            and torch.is_grad_enabled()
            and _can_replay_mla_pre_attn(self, q_proj_mod, q_in, kv_normed)
        ):
            saved_qkv = slot.pop("mla_qkv", None)
            saved_q_only = slot.pop("mla_q_only", None)
            if saved_qkv is not None:
                saved_q, saved_k, saved_v, qkv_lease = saved_qkv
                if qkv_lease is not None:
                    qkv_lease.release()
                if saved_q_only is not None and saved_q_only[1] is not None:
                    saved_q_only[1].release()
                num_heads = q_proj_mod.weight.shape[0] // self.qk_head_dim
                if (
                    saved_q.shape == (batch_size, seq_length, num_heads, self.qk_head_dim)
                    and saved_k.shape == (batch_size, seq_length, num_heads, self.qk_head_dim)
                    and saved_v.shape == (batch_size, seq_length, num_heads, self.v_head_dim)
                    and saved_q.dtype == q_in.dtype
                    and saved_q.device == q_in.device
                    and (
                        q_in.requires_grad
                        or q_proj_mod.weight.requires_grad
                        or kv_normed.requires_grad
                        or self.kv_b_proj.weight.requires_grad
                        or k_rot.requires_grad
                    )
                ):
                    query_states, key_states, value_states = mla_pre_attn_replay(
                        q_in,
                        q_proj_mod.weight,
                        kv_normed,
                        self.kv_b_proj.weight,
                        k_rot,
                        cos,
                        sin,
                        position_ids,
                        saved_q,
                        saved_k,
                        saved_v,
                        d_nope=self.qk_nope_head_dim,
                        d_rope=self.qk_rope_head_dim,
                        d_v=self.v_head_dim,
                        beta=beta,
                        orig_max_pe=orig_max_pe,
                        interleave=interleave,
                        in_place_dq=can_in_place_dq,
                        unit_scale=unit_scale,
                    )
                    mla_qkv_replayed = True
            elif saved_q_only is not None:
                saved_q, q_only_lease = saved_q_only
                if q_only_lease is not None:
                    q_only_lease.release()
                num_heads = q_proj_mod.weight.shape[0] // self.qk_head_dim
                if (
                    saved_q.shape == (batch_size, seq_length, num_heads, self.qk_head_dim)
                    and saved_q.dtype == q_in.dtype
                    and saved_q.device == q_in.device
                    and (
                        q_in.requires_grad
                        or q_proj_mod.weight.requires_grad
                        or kv_normed.requires_grad
                        or self.kv_b_proj.weight.requires_grad
                        or k_rot.requires_grad
                    )
                ):
                    query_states, key_states, value_states = mla_q_replay_kv_proj_rope_expand(
                        q_in,
                        q_proj_mod.weight,
                        kv_normed,
                        self.kv_b_proj.weight,
                        k_rot,
                        cos,
                        sin,
                        position_ids,
                        saved_q,
                        d_nope=self.qk_nope_head_dim,
                        d_rope=self.qk_rope_head_dim,
                        d_v=self.v_head_dim,
                        beta=beta,
                        orig_max_pe=orig_max_pe,
                        interleave=interleave,
                        zero_copy_v=can_zero_copy_v,
                        in_place_dq=can_in_place_dq,
                        unit_scale=unit_scale,
                    )
                    mla_qkv_replayed = True

        if (
            not lean_unckpt_ran
            and not mla_qkv_replayed
            and unckpt_for_bwd
            and direct_flash is not None
            and not torch.is_anomaly_enabled()
            and not (q_in.is_cuda and is_cuda_stream_capturing())
            and _can_replay_mla_pre_attn(self, q_proj_mod, q_in, kv_normed)
            and (
                q_in.requires_grad
                or q_proj_mod.weight.requires_grad
                or kv_normed.requires_grad
                or self.kv_b_proj.weight.requires_grad
                or k_rot.requires_grad
            )
        ):
            flash_fn, call_kwargs, is_varlen = direct_flash
            lse_spec = resolve_direct_flash_lse_backward_spec(
                self.config._attn_implementation, call_kwargs, is_varlen=is_varlen
            )
            if lse_spec is not None:
                attn_output = _LeanUnckptMlaAttention.apply(
                    q_in,
                    q_proj_mod.weight,
                    kv_normed,
                    self.kv_b_proj.weight,
                    k_rot,
                    cos,
                    sin,
                    position_ids,
                    self.config._attn_implementation,
                    flash_fn,
                    call_kwargs,
                    lse_spec,
                    is_varlen,
                    self.qk_nope_head_dim,
                    self.qk_rope_head_dim,
                    self.v_head_dim,
                    beta,
                    orig_max_pe,
                    interleave,
                    can_zero_copy_v,
                    unit_scale,
                )
                attn_weights = None
                attn_output = (
                    attn_output.view(batch_size, seq_length, -1)
                    if attn_output.is_contiguous()
                    else attn_output.reshape(batch_size, seq_length, -1).contiguous()
                )
                lean_unckpt_ran = True

        if not lean_unckpt_ran and not mla_qkv_replayed:
            q_states = q_proj_mod(q_in)
            # Plain nn.Linear backward never saves its output; keeping q_states as a 3-D non-view tensor lets mark_dirty
            # run legally on both Pass 1 (no_grad) and Pass 2 (enable_grad) inside multi-output MLA autograd functions.
            in_place_q = (
                type(q_proj_mod) is nn.Linear
                and _has_no_hooks(q_proj_mod)
                and q_states.is_contiguous()
                and q_states._base is None
                and not (q_states.requires_grad and q_states.is_leaf)
            )
            qkv_lease = None
            q_only_lease = None
            if (
                slot is not None
                and not scope.is_recompute
                and not torch.is_grad_enabled()
                and _can_replay_mla_pre_attn(self, q_proj_mod, q_in, kv_normed)
            ):
                num_heads = q_proj_mod.weight.shape[0] // self.qk_head_dim
                q_bytes = batch_size * seq_length * num_heads * self.qk_head_dim * q_in.element_size()
                qkv_bytes = (
                    batch_size
                    * seq_length
                    * num_heads
                    * (2 * self.qk_head_dim + self.v_head_dim)
                    * q_in.element_size()
                )
                margins = getattr(_mistral4_replay_tls, "margins", None)
                mla_q_margin = _MLA_Q_FALLBACK_MARGIN_BYTES if margins is None else margins[1]
                mla_qkv_margin = _MLA_QKV_FALLBACK_MARGIN_BYTES if margins is None else margins[2]
                qkv_lease = reserve_recompute_replay_bytes(
                    q_in.device,
                    qkv_bytes,
                    reserve_margin_bytes=mla_qkv_margin,
                    max_cap_ratio=_MISTRAL4_REPLAY_CAP_RATIO,
                )
                if qkv_lease is None:
                    q_only_lease = reserve_recompute_replay_bytes(
                        q_in.device,
                        q_bytes,
                        reserve_margin_bytes=mla_q_margin,
                        max_cap_ratio=_MISTRAL4_REPLAY_CAP_RATIO,
                    )
            # Full (Q,K,V) replay emits contiguous V in Triton; lean Q-only replay keeps zero_copy_v=True in Pass 1.
            # Uncheckpointed layers (and the Step-2 adaptive probe) emit contiguous V so FlashAttention does not pin
            # the larger kv_b buffer across backward (-192 MiB/layer at 49k).
            use_zero_copy_v = can_zero_copy_v and qkv_lease is None and not unckpt_for_bwd
            try:
                if _can_fuse_kv_b_proj(self, kv_normed, q_states, batch_size, seq_length):
                    query_states, key_states, value_states = mla_kv_proj_qkv_rope_scale_expand(
                        q_states,
                        kv_normed,
                        self.kv_b_proj.weight,
                        k_rot,
                        cos,
                        sin,
                        position_ids,
                        d_nope=self.qk_nope_head_dim,
                        d_rope=self.qk_rope_head_dim,
                        d_v=self.v_head_dim,
                        beta=beta,
                        orig_max_pe=orig_max_pe,
                        interleave=interleave,
                        in_place_q=in_place_q,
                        zero_copy_v=use_zero_copy_v,
                        in_place_dq=can_in_place_dq,
                        unit_scale=unit_scale,
                    )
                else:
                    kv_b = self.kv_b_proj(kv_normed).view(
                        batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim
                    )
                    # Direct FlashAttention reads 16B-aligned strided V views natively without copying V.
                    query_states, key_states, value_states = mla_qkv_rope_scale_expand(
                        q_states,
                        kv_b,
                        k_rot,
                        cos,
                        sin,
                        position_ids,
                        d_nope=self.qk_nope_head_dim,
                        d_rope=self.qk_rope_head_dim,
                        d_v=self.v_head_dim,
                        beta=beta,
                        orig_max_pe=orig_max_pe,
                        interleave=interleave,
                        in_place_q=in_place_q,
                        zero_copy_v=use_zero_copy_v and kv_b.is_contiguous(),
                        in_place_dq=can_in_place_dq,
                        unit_scale=unit_scale,
                    )
                query_states = query_states.view(batch_size, seq_length, -1, self.qk_head_dim)
                if qkv_lease is not None:
                    v_saved = value_states.detach()
                    if v_saved._base is not None:
                        v_saved = v_saved.contiguous()
                    slot["mla_qkv"] = (query_states.detach(), key_states.detach(), v_saved, qkv_lease)
                elif q_only_lease is not None:
                    slot["mla_q_only"] = (query_states.detach(), q_only_lease)
            except BaseException:
                if qkv_lease is not None:
                    qkv_lease.release()
                if q_only_lease is not None:
                    q_only_lease.release()
                raise

        if not lean_unckpt_ran and direct_flash is not None:
            flash_fn, call_kwargs, is_varlen = direct_flash
            fa_margins = getattr(_mistral4_replay_tls, "margins", None)
            fa_margin = None if fa_margins is None else fa_margins[3]
            if is_varlen:
                q_fa = query_states.view(batch_size * seq_length, -1, self.qk_head_dim)
                k_fa = key_states.view(batch_size * seq_length, -1, self.qk_head_dim)
                v_fa = (
                    value_states.squeeze(0)
                    if batch_size == 1
                    else value_states.reshape(batch_size * seq_length, -1, self.v_head_dim)
                )
                attn_output = run_replayed_direct_flash(
                    self,
                    self.config._attn_implementation,
                    flash_fn,
                    q_fa,
                    k_fa,
                    v_fa,
                    call_kwargs,
                    reserve_margin_bytes=fa_margin,
                    max_cap_ratio=_MISTRAL4_REPLAY_CAP_RATIO,
                )
            else:
                attn_output = run_replayed_direct_flash(
                    self,
                    self.config._attn_implementation,
                    flash_fn,
                    query_states,
                    key_states,
                    value_states,
                    call_kwargs,
                    reserve_margin_bytes=fa_margin,
                    max_cap_ratio=_MISTRAL4_REPLAY_CAP_RATIO,
                )
            attn_weights = None
            attn_output = (
                attn_output.view(batch_size, seq_length, -1)
                if attn_output.is_contiguous()
                else attn_output.reshape(batch_size, seq_length, -1).contiguous()
            )
        elif not lean_unckpt_ran:
            query_states = query_states.transpose(1, 2)
            key_states, value_states = key_states.transpose(1, 2), value_states.transpose(1, 2)
            attention_interface = mistral4_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, mistral4_modeling.eager_attention_forward
            )
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                position_ids=position_ids,
                **kwargs,
            )
            attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()

        o_proj_replayed = False
        can_replay_o = slot is not None and _is_plain_replay_linear(self.o_proj, attn_output)
        if (
            can_replay_o
            and scope.is_recompute
            and torch.is_grad_enabled()
            and getattr(_mistral4_replay_tls, "zero_alloc_o_proj_attn_id", 0) == id(self)
            and (attn_output.requires_grad or self.o_proj.weight.requires_grad)
        ):
            attn_output = SkipFwdLinearZeroAlloc.apply(attn_output, self.o_proj.weight)
            o_proj_replayed = True
        elif can_replay_o and scope.is_recompute and torch.is_grad_enabled():
            saved_o_entry = slot.pop("o_proj_out", None)
            if saved_o_entry is not None:
                saved_o, o_lease = saved_o_entry
                if o_lease is not None:
                    o_lease.release()
                if (
                    saved_o.shape == (batch_size, seq_length, self.o_proj.weight.shape[0])
                    and saved_o.dtype == attn_output.dtype
                    and saved_o.device == attn_output.device
                    and (attn_output.requires_grad or self.o_proj.weight.requires_grad)
                ):
                    attn_output = _ReplayLinear.apply(attn_output, self.o_proj.weight, saved_o)
                    o_proj_replayed = True
        if not o_proj_replayed:
            attn_output = self.o_proj(attn_output)
            if (
                can_replay_o
                and not scope.is_recompute
                and not torch.is_grad_enabled()
                and getattr(_mistral4_replay_tls, "skip_o_proj_stash_attn_id", 0) != id(self)
            ):
                o_lease = _reserve_mistral4_tier1_replay_bytes(attn_output.device, attn_output.nbytes)
                if o_lease is not None:
                    slot["o_proj_out"] = (attn_output.detach(), o_lease)
        return attn_output, attn_weights

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def patch_mistral4_attention() -> None:
    """Idempotent. Replace ``Mistral4Attention.forward`` with the fused MLA forward; raises on signature drift."""
    attn_cls = mistral4_modeling.Mistral4Attention
    if getattr(attn_cls.forward, _FORWARD_ATTR, False):
        return
    verify_upstream_parameters(
        attn_cls.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        "patch_mistral4_attention",
    )
    patch_layer_forward(attn_cls, _build_forward(attn_cls.forward))


def _is_bf16_config(config) -> bool:
    """True when ``config`` declares bf16 as its model dtype (e.g. ``fp32_non_ep_params`` under FSDP2 bf16)."""
    return getattr(config, "dtype", None) in (torch.bfloat16, "bfloat16") or getattr(config, "torch_dtype", None) in (
        torch.bfloat16,
        "bfloat16",
    )


def _mla_layouts(model: nn.Module) -> set[tuple]:
    layouts = set()
    for module in model.modules():
        if not isinstance(module, mistral4_modeling.Mistral4Attention):
            continue
        weight = module.kv_b_proj.weight
        if not weight.is_cuda:
            continue
        num_local_heads = module.kv_b_proj.out_features // (module.qk_nope_head_dim + module.v_head_dim)
        # fp32_non_ep_params holds fp32 masters while FSDP2/autocast computes attention in bf16; skip pure-fp32 warmup
        # when the model config declares bf16 so startup avoids ~16 unused Triton compilations.
        if weight.dtype == torch.float32:
            dtypes = (torch.bfloat16,) if _is_bf16_config(module.config) else (torch.bfloat16, torch.float32)
        else:
            dtypes = (weight.dtype,)
        impl = getattr(module.config, "_attn_implementation", None)
        direct_flash_ok = (
            impl in _DIRECT_FLASH_IMPLS
            and float(getattr(module, "attention_dropout", 0.0) or 0.0) == 0.0
            and mistral4_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(impl, None) is flash_attention_forward
            and module.qk_head_dim == module.v_head_dim
            and module.qk_nope_head_dim % 8 == 0
            and module.v_head_dim % 8 == 0
        )
        can_fuse_kv_b = (
            type(module.kv_b_proj) is nn.Linear
            and module.kv_b_proj.bias is None
            and not hasattr(weight, "_local_tensor")
            and _has_no_hooks(module.kv_b_proj)
        )
        for compute_dtype in dtypes:
            always_zero_copy_v = direct_flash_ok and compute_dtype in (torch.bfloat16, torch.float16)
            layouts.add(
                (
                    weight.device,
                    compute_dtype,
                    num_local_heads,
                    module.qk_nope_head_dim,
                    module.qk_rope_head_dim,
                    module.v_head_dim,
                    bool(module.config.rope_interleave),
                    always_zero_copy_v,
                    can_fuse_kv_b,
                )
            )
    return layouts


def warm_mistral4_mla(model: nn.Module) -> None:
    """Compile the MLA rotary kernels for every CUDA ``Mistral4Attention`` layout on ``model`` before step 1.
    Rank-local, no collectives; no-op with ``HALO_MISTRAL4_MLA_KERNELS=0``."""
    if not uses_mistral4_mla_kernels() or not torch.cuda.is_available():
        return
    scope = active_kernel_warmup_scope()
    if scope.batch_size == 1:
        batch_sizes: tuple[int, ...] = (1,)
    elif scope.batch_size is not None and scope.batch_size > 1:
        batch_sizes = (2,)
    else:
        batch_sizes = (1, 2)
    scope_unfused = scope.min_tokens is None or scope.min_tokens < _MIN_FUSED_KV_B_TOKENS
    scope_fused = scope.max_tokens is None or scope.max_tokens >= _MIN_FUSED_KV_B_TOKENS
    for device, dtype, num_heads, d_nope, d_rope, d_v, interleave, always_zero_copy_v, can_fuse_kv_b in sorted(
        _mla_layouts(model), key=str
    ):
        if dtype in _SUPPORTED_DTYPES and d_rope > 0 and d_rope % 2 == 0 and d_nope > 0 and d_v > 0:
            warm_mla_rotary_kernels(
                device,
                dtype,
                num_heads,
                d_nope,
                d_rope,
                d_v,
                interleave,
                batch_sizes=batch_sizes,
                zero_copy_v_choices=(
                    (True,)
                    if (always_zero_copy_v and not scope.warm_varlen and not uses_direct_flash_replay())
                    else (False, True)
                ),
                warm_unfused=scope_unfused or not can_fuse_kv_b,
                warm_fused=(scope_fused or uses_direct_flash_replay()) and can_fuse_kv_b,
                seq_len_is_pow2=scope.seq_len_is_pow2,
            )


def _is_rng_free_decoder_layer(layer: nn.Module) -> bool:
    if (
        torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or getattr(getattr(layer, "self_attn", None), "attention_dropout", 0.0) != 0
        or getattr(getattr(layer, "mlp", None), "router_jitter_noise", 0.0) != 0
    ):
        return False
    for mod in layer.modules():
        if isinstance(mod, nn.modules.dropout._DropoutNd) and mod.p > 0:
            return False
        if getattr(mod, "stochastic_rounding", False):
            return False
        for hook_map in (mod._forward_hooks, mod._forward_pre_hooks):
            for hook in hook_map.values():
                if is_non_chaining_hook(hook):
                    return False
    return True


def _install_rng_free_ckpt(layer: nn.Module) -> None:
    """Wrap an RNG-free decoder layer's default checkpoint callable with ``preserve_rng_state=False`` so reentrant
    GC skips per-layer CPU/CUDA RNG state save/restore without overriding explicit caller kwargs."""
    if torch.compiler.is_compiling() or not getattr(layer, "gradient_checkpointing", False):
        return
    ckpt = getattr(layer, "_gradient_checkpointing_func", None)
    if not callable(ckpt) or getattr(ckpt, _NO_RNG_CKPT_ATTR, False):
        return
    inner = ckpt
    while hasattr(inner, "__wrapped__"):
        inner = inner.__wrapped__
    is_default_ckpt = inner is torch_checkpoint.checkpoint or (
        isinstance(inner, functools.partial)
        and inner.func is torch_checkpoint.checkpoint
        and "preserve_rng_state" not in inner.keywords
    )
    if not is_default_ckpt or not _is_rng_free_decoder_layer(layer):
        return

    @functools.wraps(ckpt)
    def _ckpt_no_rng(*args, **kwargs):
        if (
            "preserve_rng_state" not in kwargs
            and not torch.nn.modules.module._global_forward_hooks
            and not torch.nn.modules.module._global_forward_pre_hooks
            and has_only_chaining_safe_hooks(layer)
        ):
            kwargs["preserve_rng_state"] = False
        return ckpt(*args, **kwargs)

    if hasattr(ckpt, "_ep_scoped"):
        _ckpt_no_rng._ep_scoped = ckpt._ep_scoped
    setattr(_ckpt_no_rng, _NO_RNG_CKPT_ATTR, True)
    layer._gradient_checkpointing_func = _ckpt_no_rng


def _can_fuse_residual_norm(norm: nn.Module, residual: torch.Tensor, delta: torch.Tensor) -> bool:
    if not isinstance(norm, mistral4_modeling.Mistral4RMSNorm) or not getattr(norm, "with_scale", True):
        return False
    if not _has_no_hooks(norm) or residual.dtype != delta.dtype or residual.shape != delta.shape:
        return False
    return supports_residual_add_llama_rms_norm(residual, getattr(norm, "weight", None))


def _resolve_inter_layer_chain_count(model: nn.Module, layers: nn.ModuleList, hidden_states: torch.Tensor) -> int:
    """Return how many checkpointed interior ``(residual, mlp_out)`` boundaries fit within the VRAM budget without
    double-counting bytes already absorbed into PyTorch's caching-allocator ``reserved`` watermark."""
    n_ckpt = (
        sum(1 for layer in layers[1:] if getattr(layer, "gradient_checkpointing", False))
        if torch.is_grad_enabled()
        else 0
    )
    if n_ckpt == 0:
        return max(0, len(layers) - 1)
    layer_bytes = hidden_states.numel() * hidden_states.element_size()
    if layer_bytes <= 0:
        return n_ckpt
    dev_idx = hidden_states.device.index or 0
    try:
        total_mem = _device_total_memory(dev_idx)
        reserved = torch.cuda.memory_reserved(dev_idx)
        allocated = torch.cuda.memory_allocated(dev_idx)
    except RuntimeError:
        return 0
    alloc_budget = total_mem - allocated - _INTER_LAYER_CHAIN_MIN_FREE_BYTES
    if alloc_budget < layer_bytes:
        return 0
    prev_peak = getattr(model, _CHAIN_PEAK_BYTES_ATTR, 0)
    # On Step 1 (before optimizer/recompute peak is reserved), cap extra GC memory at 1/24 of total VRAM so partial
    # chaining still activates even at T=49k; on Step 2+, credit prev_peak already inside ``reserved`` and allow up
    # to 1/16 while maintaining >=8 GiB unreserved margin above peak.
    if reserved < total_mem // 2:
        cap = total_mem // 24
    else:
        unreserved_budget = prev_peak + (total_mem - reserved) - _INTER_LAYER_CHAIN_STEP2_MARGIN_BYTES
        cap = min(total_mem // 16, max(0, unreserved_budget))
    safe_budget = min(alloc_budget, cap, _INTER_LAYER_CHAIN_MAX_EXTRA_BYTES)
    n_chain = min(n_ckpt, safe_budget // layer_bytes)
    chosen_bytes = n_chain * layer_bytes
    if chosen_bytes > prev_peak:
        setattr(model, _CHAIN_PEAK_BYTES_ATTR, chosen_bytes)
    return n_chain


def _resolve_synthesized_rotary(
    model: nn.Module, inputs_embeds: torch.Tensor
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Return ``(position_ids, (cos, sin))`` for ``position_ids=None``, caching the last ``(seq_len, device, dtype)``
    entry when ``rotary_emb`` is an unhooked ``Mistral4RotaryEmbedding`` with immutable ``inv_freq``."""
    seq_len = inputs_embeds.shape[1]
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype
    rotary_emb = model.rotary_emb
    inv_freq = getattr(rotary_emb, "inv_freq", None)
    can_cache = (
        not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and type(rotary_emb) is mistral4_modeling.Mistral4RotaryEmbedding
        and _has_no_hooks(rotary_emb)
        and isinstance(inv_freq, torch.Tensor)
        and not inv_freq.requires_grad
        and not inv_freq.is_inference()
        and (device.type != "cuda" or not is_cuda_stream_capturing())
    )
    key = None
    if can_cache:
        key = (
            seq_len,
            device,
            dtype,
            inv_freq.data_ptr(),
            inv_freq._version,
            getattr(rotary_emb, "attention_scaling", None),
        )
        cached = getattr(model, _ROTARY_CACHE_ATTR, None)
        if cached is not None and cached[0] == key:
            _, pos_ids, pos_ver, cos, cos_ver, sin, sin_ver = cached
            if pos_ids._version == pos_ver and cos._version == cos_ver and sin._version == sin_ver:
                return pos_ids, (cos, sin)

    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    mark_unpacked_position_ids(position_ids)
    if not position_ids.is_inference():
        setattr(position_ids, _ZERO_BASED_UNPACKED_POS_ATTR, position_ids._version)
    position_embeddings = rotary_emb(inputs_embeds, position_ids)
    if (
        can_cache
        and getattr(rotary_emb, "inv_freq", None) is inv_freq
        and inv_freq.data_ptr() == key[3]
        and inv_freq._version == key[4]
        and isinstance(position_embeddings, tuple)
        and len(position_embeddings) == 2
        and isinstance(position_embeddings[0], torch.Tensor)
        and isinstance(position_embeddings[1], torch.Tensor)
        and not position_embeddings[0].requires_grad
        and not position_embeddings[1].requires_grad
        and not position_ids.is_inference()
        and not position_embeddings[0].is_inference()
        and not position_embeddings[1].is_inference()
    ):
        cos, sin = position_embeddings
        setattr(
            model,
            _ROTARY_CACHE_ATTR,
            (key, position_ids, position_ids._version, cos, cos._version, sin, sin._version),
        )
    return position_ids, position_embeddings


def _can_skip_recompute_terminal(layer: nn.Module, cache, use_cache: bool | None, kwargs: dict) -> tuple[bool, int]:
    """Whether ``layer`` is in a scoped reentrant checkpoint recompute whose output tensor is discarded by autograd,
    paired with the ``id()`` of the terminal ``nn.Linear`` eligible to skip its forward GEMM (or ``0``)."""
    scope = active_recompute_scope()
    if (
        scope is None
        or not scope.is_recompute
        or not scope.is_reentrant
        or not layer.training
        or not torch.is_grad_enabled()
        or not getattr(layer, "gradient_checkpointing", False)
        or not getattr(getattr(layer, "_gradient_checkpointing_func", None), "_ep_scoped", False)
        or cache is not None
        or use_cache
        or "past_key_values" in kwargs
        or kwargs.get("output_hidden_states")
        or kwargs.get("output_attentions")
        or kwargs.get("output_router_logits")
        or getattr(getattr(layer, "config", None), "output_hidden_states", False)
        or getattr(getattr(layer, "config", None), "output_attentions", False)
        or getattr(getattr(layer, "config", None), "output_router_logits", False)
        or torch.compiler.is_compiling()
        or torch.is_anomaly_enabled()
        or not has_only_chaining_safe_hooks(layer)
        or not has_only_chaining_safe_hooks(layer.mlp)
    ):
        return False, 0

    mlp = layer.mlp
    mlp_classes = (_UPSTREAM_MISTRAL4_MLP_CLS, mistral4_modeling.Mistral4MLP)
    target: nn.Module | None = None
    if isinstance(mlp, mlp_classes):
        target = getattr(mlp, "down_proj", None)
    elif (
        type(mlp).__name__ in ("EPMistral4MoELayer", "Mistral4MoE")
        and not hasattr(mlp, "shared_expert_gate")
        and getattr(mlp, "_output_scale", 1.0) == 1.0
    ):
        shared = getattr(mlp, "shared_experts", None)
        if isinstance(shared, mlp_classes) and _has_no_hooks(shared):
            target = getattr(shared, "down_proj", None)

    if (
        target is not None
        and type(target) is nn.Linear
        and "forward" not in target.__dict__
        and target.bias is None
        and _has_no_hooks(target)
    ):
        return True, id(target)
    return True, 0


def _build_decoder_forward(original):
    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_mlp_out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return_residual_pair = kwargs.pop("_return_residual_pair", False)
        if not uses_triton_llama_rms_norm():
            if prev_mlp_out is not None:
                hidden_states = hidden_states + prev_mlp_out
            return original(
                self,
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        input_norm = self.input_layernorm
        layer_in = hidden_states
        scope = active_recompute_scope()
        n_tokens_layer = (
            hidden_states.numel() // hidden_states.shape[-1]
            if hidden_states.ndim >= 2 and hidden_states.shape[-1] > 0
            else 0
        )
        layer_chaining_safe = has_only_chaining_safe_hooks(self) if scope is not None else False
        can_replay_input_norm = (
            scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and uses_direct_flash_replay()
            and cache is None
            and not use_cache
            and n_tokens_layer >= _MIN_MLA_REPLAY_TOKENS
            and layer_chaining_safe
            and _can_fuse_residual_norm(
                input_norm, hidden_states, prev_mlp_out if prev_mlp_out is not None else hidden_states
            )
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and not torch.is_anomaly_enabled()
            and (not hidden_states.is_cuda or not is_cuda_stream_capturing())
        )
        in_slot = scope.slot(self, "input_norm_rstd_replay") if (can_replay_input_norm and scope is not None) else None
        in_pass1 = in_slot is not None and not scope.is_recompute and not torch.is_grad_enabled()
        saved_in_rstd: torch.Tensor | None = None
        if in_slot is not None and scope.is_recompute and torch.is_grad_enabled():
            saved_in_entry = in_slot.pop("input_norm_rstd", None)
            if saved_in_entry is not None:
                cand_rstd, in_lease, was_chained = saved_in_entry
                if in_lease is not None:
                    in_lease.release()
                if (
                    was_chained == (prev_mlp_out is not None)
                    and cand_rstd.shape == (n_tokens_layer,)
                    and cand_rstd.dtype == torch.float32
                    and cand_rstd.device == hidden_states.device
                    and (
                        hidden_states.requires_grad
                        or input_norm.weight.requires_grad
                        or (prev_mlp_out is not None and prev_mlp_out.requires_grad)
                    )
                ):
                    saved_in_rstd = cand_rstd
        precomp_qkv_a: torch.Tensor | None = None
        unckpt_for_bwd = torch.is_grad_enabled() and (scope is None or is_adaptive_probe_active())
        attn_mod = self.self_attn
        if (
            unckpt_for_bwd
            and saved_in_rstd is None
            and not in_pass1
            and uses_triton_llama_rms_norm()
            and uses_mistral4_mla_kernels()
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and not torch.is_anomaly_enabled()
            and (not hidden_states.is_cuda or not is_cuda_stream_capturing())
            and cache is None
            and not use_cache
            and position_ids is not None
            and position_embeddings is not None
            and hidden_states.ndim == 3
            and type(attn_mod) is mistral4_modeling.Mistral4Attention
            and getattr(type(attn_mod).forward, _FORWARD_ATTR, False)
            and "forward" not in vars(attn_mod)
            and _has_no_hooks(attn_mod)
            and not _has_global_hooks()
            and attn_mod.q_lora_rank is not None
            and "forward" not in vars(input_norm)
            and getattr(input_norm, "offset", 0.0) == 0.0
            and _can_fuse_residual_norm(
                input_norm, hidden_states, prev_mlp_out if prev_mlp_out is not None else hidden_states
            )
            and input_norm.weight.dtype == hidden_states.dtype
            and _can_fuse_qkv_a(attn_mod, hidden_states.shape[0], hidden_states.shape[1])
            and attn_mod.q_a_proj.weight.shape[1] == hidden_states.shape[-1]
            and attn_mod.kv_a_proj_with_mqa.weight.shape[1] == hidden_states.shape[-1]
            and attn_mod.q_a_proj.weight.dtype == hidden_states.dtype
            and attn_mod.q_a_proj.weight.device == hidden_states.device
            and attn_mod.kv_a_proj_with_mqa.weight.device == hidden_states.device
            and not (torch.is_autocast_enabled("cuda") and hidden_states.dtype != torch.get_autocast_dtype("cuda"))
            and not is_subblock_checkpointed(self, "attn")
            and (
                hidden_states.requires_grad
                or (prev_mlp_out is not None and prev_mlp_out.requires_grad)
                or input_norm.weight.requires_grad
                or attn_mod.q_a_proj.weight.requires_grad
                or attn_mod.kv_a_proj_with_mqa.weight.requires_grad
            )
            and _unfusable_reason(
                attn_mod, hidden_states, position_embeddings, position_ids, cache, _scale_params(attn_mod)
            )
            is None
        ):
            w_q_a = attn_mod.q_a_proj.weight
            w_kv_a = attn_mod.kv_a_proj_with_mqa.weight
            if prev_mlp_out is not None:
                residual, precomp_qkv_a = fused_residual_add_rms_norm_stacked_linear(
                    hidden_states,
                    prev_mlp_out,
                    input_norm.weight,
                    _norm_eps(input_norm),
                    (w_q_a, w_kv_a),
                    casting_mode="llama",
                )
            else:
                residual, precomp_qkv_a = fused_rms_norm_stacked_linear(
                    hidden_states,
                    input_norm.weight,
                    _norm_eps(input_norm),
                    (w_q_a, w_kv_a),
                    casting_mode="llama",
                )
            hidden_states = residual
        elif prev_mlp_out is not None:
            if saved_in_rstd is not None:
                residual, hidden_states = replay_residual_add_llama_rms_norm_from_rstd(
                    hidden_states, prev_mlp_out, input_norm.weight, saved_in_rstd
                )
            elif _can_fuse_residual_norm(input_norm, hidden_states, prev_mlp_out):
                in_lease = (
                    _reserve_mistral4_tier1_replay_bytes(hidden_states.device, n_tokens_layer * 4)
                    if in_pass1
                    else None
                )
                if in_lease is not None and in_slot is not None:
                    try:
                        residual, hidden_states, in_rstd = residual_add_llama_rms_norm_with_rstd(
                            hidden_states, prev_mlp_out, input_norm.weight, _norm_eps(input_norm)
                        )
                        in_slot["input_norm_rstd"] = (in_rstd.detach(), in_lease, True)
                    except BaseException:
                        in_lease.release()
                        raise
                else:
                    residual, hidden_states = residual_add_llama_rms_norm(
                        hidden_states, prev_mlp_out, input_norm.weight, _norm_eps(input_norm)
                    )
            else:
                residual = hidden_states + prev_mlp_out
                hidden_states = input_norm(residual)
        else:
            if saved_in_rstd is not None:
                hidden_states, residual = replay_fused_rms_norm_with_residual(
                    hidden_states, input_norm.weight, saved_in_rstd, casting_mode="llama"
                )
            elif in_pass1 and in_slot is not None:
                residual = hidden_states
                in_lease = _reserve_mistral4_tier1_replay_bytes(hidden_states.device, n_tokens_layer * 4)
                if in_lease is not None:
                    try:
                        hidden_states, in_rstd = llama_rms_norm_with_rstd(
                            hidden_states, input_norm.weight, _norm_eps(input_norm)
                        )
                        in_slot["input_norm_rstd"] = (in_rstd.detach(), in_lease, False)
                    except BaseException:
                        in_lease.release()
                        raise
                else:
                    hidden_states = input_norm(hidden_states)
            elif (
                n_tokens_layer >= _MIN_FUSED_QKV_A_TOKENS
                and torch.is_grad_enabled()
                and (hidden_states.requires_grad or input_norm.weight.requires_grad)
                and _can_fuse_residual_norm(input_norm, hidden_states, hidden_states)
            ):
                hidden_states, residual = fused_rms_norm_with_residual(
                    hidden_states, input_norm.weight, _norm_eps(input_norm), casting_mode="llama"
                )
            else:
                residual = hidden_states
                hidden_states = input_norm(hidden_states)
        post_norm = self.post_attention_layernorm
        o_proj_mod = getattr(self.self_attn, "o_proj", None)
        can_replay_post_norm = (
            scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and uses_direct_flash_replay()
            and cache is None
            and not use_cache
            and n_tokens_layer >= _MIN_MLA_REPLAY_TOKENS
            and o_proj_mod is not None
            and is_plain_replay_linear(o_proj_mod, residual)
            and o_proj_mod.weight.shape[0] == residual.shape[-1]
            and _can_fuse_residual_norm(post_norm, residual, residual)
            and layer_chaining_safe
            and _has_no_hooks(self.self_attn)
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and not torch.is_anomaly_enabled()
        )
        post_slot = (
            scope.slot(self, "post_attn_res_norm_replay") if (can_replay_post_norm and scope is not None) else None
        )
        post_pass1 = post_slot is not None and not scope.is_recompute and not torch.is_grad_enabled()
        saved_post_res: torch.Tensor | None = None
        saved_post_rstd: torch.Tensor | None = None
        saved_post_norm: torch.Tensor | None = None
        if post_slot is not None and scope.is_recompute and torch.is_grad_enabled():
            saved_post_entry = post_slot.pop("post_attn_res_norm", None)
            if saved_post_entry is not None:
                cand_res, cand_rstd, cand_norm, post_lease, norm_lease = saved_post_entry
                if post_lease is not None:
                    post_lease.release()
                if norm_lease is not None:
                    norm_lease.release()
                if (
                    cand_res.shape == residual.shape
                    and cand_res.dtype == residual.dtype
                    and cand_res.device == residual.device
                    and cand_rstd.shape == (n_tokens_layer,)
                    and cand_rstd.dtype == torch.float32
                    and cand_rstd.device == residual.device
                    and (
                        residual.requires_grad
                        or hidden_states.requires_grad
                        or o_proj_mod.weight.requires_grad
                        or post_norm.weight.requires_grad
                    )
                ):
                    saved_post_res = cand_res
                    saved_post_rstd = cand_rstd
                    out_post_dt = (
                        residual.dtype
                        if residual.dtype == post_norm.weight.dtype
                        else torch.promote_types(residual.dtype, post_norm.weight.dtype)
                    )
                    if (
                        cand_norm is not None
                        and cand_norm.shape == residual.shape
                        and cand_norm.dtype == out_post_dt
                        and cand_norm.device == residual.device
                    ):
                        saved_post_norm = cand_norm
        prev_skip_o_stash = getattr(_mistral4_replay_tls, "skip_o_proj_stash_attn_id", 0)
        prev_zero_o = getattr(_mistral4_replay_tls, "zero_alloc_o_proj_attn_id", 0)
        prev_precomp_qkv_a = getattr(_mistral4_replay_tls, "precomputed_qkv_a", None)
        if post_pass1:
            _mistral4_replay_tls.skip_o_proj_stash_attn_id = id(self.self_attn)
        if saved_post_res is not None:
            _mistral4_replay_tls.zero_alloc_o_proj_attn_id = id(self.self_attn)
        if precomp_qkv_a is not None:
            _mistral4_replay_tls.precomputed_qkv_a = (self.self_attn, precomp_qkv_a)
        try:
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        finally:
            if post_pass1:
                _mistral4_replay_tls.skip_o_proj_stash_attn_id = prev_skip_o_stash
            if saved_post_res is not None:
                _mistral4_replay_tls.zero_alloc_o_proj_attn_id = prev_zero_o
            if precomp_qkv_a is not None:
                _mistral4_replay_tls.precomputed_qkv_a = prev_precomp_qkv_a
        post_rstd_live: torch.Tensor | None = None
        if saved_post_res is not None and saved_post_rstd is not None:
            if saved_post_norm is not None:
                residual, hidden_states = replay_residual_add_rms_norm_full(
                    residual,
                    hidden_states,
                    post_norm.weight,
                    saved_post_res,
                    saved_post_norm,
                    saved_post_rstd,
                    casting_mode="llama",
                )
            else:
                residual, hidden_states = replay_residual_add_llama_rms_norm(
                    residual, hidden_states, post_norm.weight, saved_post_res, saved_post_rstd
                )
        elif _can_fuse_residual_norm(post_norm, residual, hidden_states):
            if post_pass1 and post_slot is not None:
                prev_post = post_slot.pop("post_attn_res_norm", None)
                if prev_post is not None:
                    if prev_post[3] is not None:
                        prev_post[3].release()
                    if prev_post[4] is not None:
                        prev_post[4].release()
            post_lease = (
                _reserve_mistral4_tier1_replay_bytes(residual.device, residual.nbytes + n_tokens_layer * 4)
                if post_pass1
                else None
            )
            if post_lease is not None and post_slot is not None:
                norm_lease = None
                try:
                    residual, hidden_states, post_rstd = residual_add_llama_rms_norm_with_rstd(
                        residual, hidden_states, post_norm.weight, _norm_eps(post_norm)
                    )
                    if n_tokens_layer >= _MIN_FULL_NORM_REPLAY_TOKENS:
                        margins_p = getattr(_mistral4_replay_tls, "margins", None)
                        t2_post_margin = _MLA_Q_FALLBACK_MARGIN_BYTES if margins_p is None else margins_p[1]
                        norm_lease = reserve_recompute_replay_bytes(
                            residual.device,
                            hidden_states.nbytes,
                            reserve_margin_bytes=t2_post_margin,
                            max_cap_ratio=_MISTRAL4_REPLAY_CAP_RATIO,
                        )
                    stashed_norm = hidden_states.detach() if norm_lease is not None else None
                    post_slot["post_attn_res_norm"] = (
                        residual.detach(),
                        post_rstd.detach(),
                        stashed_norm,
                        post_lease,
                        norm_lease,
                    )
                except BaseException:
                    post_lease.release()
                    if norm_lease is not None:
                        norm_lease.release()
                    raise
            else:
                post_rstd_box: dict[str, torch.Tensor] | None = {} if unckpt_for_bwd else None
                residual, hidden_states = residual_add_llama_rms_norm(
                    residual, hidden_states, post_norm.weight, _norm_eps(post_norm), rstd_slot=post_rstd_box
                )
                if post_rstd_box is not None:
                    post_rstd_live = post_rstd_box.get("rstd")
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = post_norm(hidden_states)
        skip_terminal, skip_linear_id = _can_skip_recompute_terminal(self, cache, use_cache, kwargs)
        prev_skip_id = set_recompute_skip_target_id(skip_linear_id) if skip_linear_id else 0
        gmm_replay_slot = (
            scope.slot(self, "gmm_replay")
            if (
                scope is not None
                and scope.is_reentrant
                and scope.grad_enabled
                and uses_direct_flash_replay()
                and getattr(self.mlp, "ep_size", 1) > 1
                and getattr(self.mlp, "_use_grouped_mm", False)
                and getattr(getattr(self.mlp, "expert_lora_dropout", None), "p", 0.0) == 0.0
                and not torch.compiler.is_compiling()
                and not torch.is_inference_mode_enabled()
                and not is_cuda_stream_capturing()
            )
            else None
        )
        shared_mod = getattr(self.mlp, "shared_experts", None)
        can_overlap_shared = (
            shared_mod is not None
            and getattr(self.mlp, "ep_size", 1) > 1
            and not hasattr(self.mlp, "shared_expert_gate")
            and supports_shared_experts_overlap(
                shared_mod,
                hidden_states,
                expected_types=(_UPSTREAM_MISTRAL4_MLP_CLS, mistral4_modeling.Mistral4MLP),
            )
        )
        is_recomp_bwd = (
            can_overlap_shared
            and scope is not None
            and scope.is_recompute
            and scope.is_reentrant
            and torch.is_grad_enabled()
        )
        is_prelaunch_fwd = can_overlap_shared and (scope is None or (scope.is_reentrant and not scope.is_recompute))
        sync_t = layer_in if layer_in.requires_grad else (residual if residual.requires_grad else hidden_states)
        use_post_norm_src = (
            unckpt_for_bwd
            and post_rstd_live is not None
            and getattr(post_norm, "offset", 0.0) == 0.0
            and has_only_chaining_safe_hooks(self)
            and has_only_chaining_safe_hooks(self.mlp)
        )
        try:
            with (
                scoped_rms_norm_source(
                    hidden_states if use_post_norm_src else None,
                    residual,
                    post_norm.weight,
                    post_rstd_live,
                    casting_mode="llama",
                    offset=0.0,
                ),
                scoped_glu_replay_reserve(_reserve_mistral4_tier1_replay_bytes),
                scoped_shared_overlap(
                    shared_mod if can_overlap_shared else None,
                    hidden_states,
                    sync_t,
                    is_prelaunch_fwd=is_prelaunch_fwd,
                    is_recomp_bwd=is_recomp_bwd,
                ),
            ):
                if gmm_replay_slot is not None and scope is not None:
                    with grouped_mm_output_replay(
                        gmm_replay_slot,
                        is_recompute=scope.is_recompute,
                        call_reserve_fn=_reserve_mistral4_gmm_replay_bytes,
                    ):
                        hidden_states = self.mlp(hidden_states)
                else:
                    hidden_states = self.mlp(hidden_states)
        finally:
            if skip_linear_id:
                set_recompute_skip_target_id(prev_skip_id)
        if return_residual_pair:
            return residual, hidden_states
        return add_or_skip_recompute(residual, hidden_states, skip_terminal=skip_terminal)

    @takes_legacy_cache_names
    @functools.wraps(original)
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_mlp_out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        cap_owned = begin_cuda_capture_scope(hidden_states.is_cuda)
        try:
            return _forward_impl(
                self,
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                prev_mlp_out=prev_mlp_out,
                **kwargs,
            )
        finally:
            end_cuda_capture_scope(cap_owned)

    setattr(forward, _DECODER_FORWARD_ATTR, True)
    return forward


def _reserve_mistral4_tier1_replay_bytes(device: torch.device, nbytes: int):
    margins = getattr(_mistral4_replay_tls, "margins", None)
    tier1_margin = 0 if margins is None else margins[4]
    return reserve_recompute_replay_bytes(
        device, nbytes, reserve_margin_bytes=tier1_margin, max_cap_ratio=_MISTRAL4_REPLAY_CAP_RATIO
    )


def _reserve_mistral4_gmm_replay_bytes(call_idx: int, device: torch.device, nbytes: int):
    # Tier 1: gate_up_proj (idx=0, K=4096, 4096 FLOP/B -> protects Tier-0 FA4 when S>=8k, else 0).
    # Tier 2: down_proj (idx>=1, K=2048, 2048 FLOP/B -> suffix margin protecting all remaining Tier-0/1 ops).
    margins = getattr(_mistral4_replay_tls, "margins", None)
    if call_idx == 0:
        margin = 0 if margins is None else margins[4]
    else:
        margin = _GMM_DOWN_FALLBACK_MARGIN_BYTES if margins is None else margins[0]
    return reserve_recompute_replay_bytes(
        device, nbytes, reserve_margin_bytes=margin, max_cap_ratio=_MISTRAL4_REPLAY_CAP_RATIO
    )


def patch_mistral4_mlp() -> None:
    """Idempotent. Replay ``Mistral4MLP.gate_proj``/``up_proj`` outputs and skip ``down_proj``'s discarded forward
    GEMM when targeted by a reentrant recompute. Patches the upstream class so a post-Liger re-application never wraps
    Liger's ``_FusedGluMLP`` subclass."""
    mlp_cls = _UPSTREAM_MISTRAL4_MLP_CLS
    if getattr(mlp_cls.forward, _MLP_FORWARD_ATTR, False):
        return
    original = mlp_cls.forward

    def _mlp_body(self, x: torch.Tensor) -> torch.Tensor:
        scope = active_recompute_scope()
        n_tokens = x.numel() // x.shape[-1] if x.ndim >= 2 and x.shape[-1] > 0 else 0
        can_replay_gu = (
            scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and uses_direct_flash_replay()
            and n_tokens >= _MIN_SHARED_MLP_REPLAY_TOKENS
            and is_plain_replay_linear(self.gate_proj, x)
            and is_plain_replay_linear(self.up_proj, x)
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
        )
        if can_replay_gu and scope is not None:
            gu_slot = scope.slot(self, "mistral4_mlp_gate_up_replay")
            if not torch.is_grad_enabled() and not scope.is_recompute:
                prev_gu = gu_slot.pop("gu", None)
                if prev_gu is not None and prev_gu[-1] is not None:
                    prev_gu[-1].release()
                g_out = self.gate_proj(x)
                u_out = self.up_proj(x)
                gu_lease = _reserve_mistral4_tier1_replay_bytes(g_out.device, g_out.nbytes + u_out.nbytes)
                if gu_lease is not None:
                    gu_slot["gu"] = (g_out.detach(), u_out.detach(), gu_lease)
                return linear_or_skip_recompute(self.down_proj, self.act_fn(g_out) * u_out)
            if scope.is_recompute and torch.is_grad_enabled():
                entry = gu_slot.pop("gu", None)
                if entry is not None:
                    g_s, u_s, gu_lease = entry
                    if gu_lease is not None:
                        gu_lease.release()
                    if (
                        g_s.shape == (*x.shape[:-1], self.gate_proj.weight.shape[0])
                        and u_s.shape == (*x.shape[:-1], self.up_proj.weight.shape[0])
                        and g_s.dtype == x.dtype
                        and u_s.dtype == x.dtype
                        and g_s.device == x.device
                    ):
                        g_out, u_out = ReplayDualLinear.apply(x, self.gate_proj.weight, self.up_proj.weight, g_s, u_s)
                        return linear_or_skip_recompute(self.down_proj, self.act_fn(g_out) * u_out)
        if is_recompute_skip_target(self.down_proj):
            return linear_or_skip_recompute(self.down_proj, self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return original(self, x)

    @functools.wraps(original)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_with_shared_overlap(self, x, _mlp_body)

    setattr(forward, _MLP_FORWARD_ATTR, True)
    patch_layer_forward(mlp_cls, forward)


def patch_mistral4_decoder_layer() -> None:
    """Idempotent. Fuse ``residual + attn_out`` with ``post_attention_layernorm`` and chained ``prev_res + prev_mlp``
    with ``input_layernorm`` in ``Mistral4DecoderLayer``."""
    layer_cls = mistral4_modeling.Mistral4DecoderLayer
    if getattr(layer_cls.forward, _DECODER_FORWARD_ATTR, False):
        return
    verify_upstream_parameters(
        layer_cls.forward,
        (
            "self",
            "hidden_states",
            "attention_mask",
            "position_ids",
            "cache",
            "use_cache",
            "position_embeddings",
            "kwargs",
        ),
        "patch_mistral4_decoder_layer",
    )
    patch_layer_forward(layer_cls, _build_decoder_forward(layer_cls.forward))


def _build_model_forward(original):
    @takes_legacy_cache_names
    @functools.wraps(original)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ) -> MoeModelOutputWithPast:
        if (
            not uses_triton_llama_rms_norm()
            or cache is not None
            or use_cache
            or kwargs.get("output_hidden_states")
            or kwargs.get("output_attentions")
            or kwargs.get("output_router_logits")
            or getattr(self.config, "output_hidden_states", False)
            or getattr(self.config, "output_attentions", False)
            or getattr(self.config, "output_router_logits", False)
            or (input_ids is None) ^ (inputs_embeds is not None)
        ):
            return original(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if position_ids is None:
            position_ids, position_embeddings = _resolve_synthesized_rotary(self, inputs_embeds)
        else:
            position_embeddings = None

        attn_impl = self.config._attn_implementation
        if attn_impl in _DIRECT_FLASH_IMPLS and (attention_mask is None or is_memoized_all_ones_mask(attention_mask)):
            causal_mask = None
        else:
            causal_mask = mistral4_modeling.create_causal_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=cache,
                position_ids=position_ids,
            )

        hidden_states = inputs_embeds
        if position_embeddings is None:
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

        layers = self.layers[: self.config.num_hidden_layers]
        n_layers = len(layers)
        grad_enabled = torch.is_grad_enabled()
        can_chain = (
            n_layers > 0
            and hidden_states.is_cuda
            and all(
                isinstance(layer, mistral4_modeling.Mistral4DecoderLayer)
                and getattr(type(layer).forward, _DECODER_FORWARD_ATTR, False)
                and has_only_chaining_safe_hooks(layer)
                for layer in layers
            )
        )
        max_ckpt_chains = (
            _resolve_inter_layer_chain_count(self, layers, hidden_states) if can_chain and n_layers > 1 else 0
        )
        chain_final = can_chain and _can_fuse_residual_norm(self.norm, hidden_states, hidden_states)

        prev_mlp_out: torch.Tensor | None = None
        ckpt_chained = 0
        # Precompute per-layer byte footprints for exact suffix ROI margins (Tier 1 4096 FLOP/B > Tier 2 gmm_down
        # 2048 FLOP/B > Tier 3 mla_qkv 469 FLOP/B).
        n_tokens_model = hidden_states.numel() // hidden_states.shape[-1] if hidden_states.shape[-1] > 0 else 0
        elem_b = hidden_states.element_size()
        cfg = self.config
        h_dim = int(getattr(cfg, "hidden_size", hidden_states.shape[-1]))
        q_lora = int(getattr(cfg, "q_lora_rank", 0) or 0)
        kv_lora = int(getattr(cfg, "kv_lora_rank", 0) or 0)
        d_rope = int(getattr(cfg, "qk_rope_head_dim", 0) or 0)
        qkv_a_b = n_tokens_model * elem_b * (q_lora + kv_lora + d_rope) if q_lora > 0 else 0
        o_b = n_tokens_model * (elem_b * h_dim + 4)
        moe_inter = int(getattr(cfg, "moe_intermediate_size", 0) or 0)
        shared_inter = int(getattr(cfg, "shared_expert_intermediate_size", moe_inter) or moe_inter)
        top_k = int(getattr(cfg, "num_experts_per_tok", 1) or 1)
        num_heads_cfg = int(getattr(cfg, "num_attention_heads", 0) or 0)
        d_qk_cfg = int(getattr(cfg, "qk_nope_head_dim", 0) or 0) + d_rope
        shared_b_full = n_tokens_model * elem_b * 2 * shared_inter
        if n_layers > 0:
            last_mlp = getattr(layers[-1], "mlp", None)
            topo_key = (
                n_layers,
                id(layers[0]),
                id(layers[-1]),
                id(getattr(layers[0], "mlp", None)),
                id(last_mlp),
                getattr(last_mlp, "ep_size", 1),
                bool(getattr(last_mlp, "_use_grouped_mm", False)),
            )
        else:
            topo_key = (0,)
        cached_topo = getattr(self, "_halo_mistral4_layer_topo", None)
        if cached_topo is None or cached_topo[0] != topo_key:
            topo_entries = []
            for dec in layers:
                mlp_mod = getattr(dec, "mlp", None)
                has_shared = getattr(mlp_mod, "shared_experts", None) is not None or hasattr(mlp_mod, "gate_proj")
                has_gmm = bool(getattr(mlp_mod, "ep_size", 1) > 1 and getattr(mlp_mod, "_use_grouped_mm", False))
                etp = max(1, int(getattr(mlp_mod, "expert_tp_size", 1) or 1)) if has_gmm else 1
                attn_mod = getattr(dec, "self_attn", None)
                q_proj_m = getattr(attn_mod, "q_b_proj", None) or getattr(attn_mod, "q_proj", None)
                q_proj_w = getattr(q_proj_m, "weight", None)
                q_out_dim = int(q_proj_w.shape[0]) if q_proj_w is not None else num_heads_cfg * d_qk_cfg
                local_heads = q_out_dim // max(1, d_qk_cfg) if d_qk_cfg > 0 else num_heads_cfg
                topo_entries.append((has_shared, has_gmm, etp, q_out_dim, local_heads))
            cached_topo = (topo_key, tuple(topo_entries))
            self._halo_mistral4_layer_topo = cached_topo
        shared_b_per_layer: list[int] = []
        gmm_gu_b_per_layer: list[int] = []
        gmm_dn_b_per_layer: list[int] = []
        mla_q_b_per_layer: list[int] = []
        fa_b_per_layer: list[int] = []
        seq_len_eff = int(hidden_states.shape[1]) if hidden_states.ndim >= 2 else 0
        for has_shared, has_gmm, etp, q_out_dim, local_heads in cached_topo[1]:
            shared_b_per_layer.append(shared_b_full if has_shared else 0)
            gmm_gu_b_per_layer.append(n_tokens_model * elem_b * top_k * ((2 * moe_inter) // etp) if has_gmm else 0)
            gmm_dn_b_per_layer.append(n_tokens_model * elem_b * top_k * h_dim if has_gmm else 0)
            q_bytes = n_tokens_model * elem_b * q_out_dim
            mla_q_b_per_layer.append(q_bytes)
            fa_b_per_layer.append(q_bytes + n_tokens_model * 4 * local_heads if seq_len_eff >= 1024 else 0)
        # Precompute per-layer byte footprints for exact suffix ROI margins, placing FlashAttention dynamically by
        # sequence length (S>=8k -> Tier 0 8k..32k FLOP/B; 4k<=S<8k -> Tier 1 ~4k FLOP/B; 2k<=S<4k -> Tier 2 ~2k;
        # S<2k -> Tier 3a ~1k FLOP/B).
        fa_tier = 0 if seq_len_eff >= 8192 else (1 if seq_len_eff >= 4096 else (2 if seq_len_eff >= 2048 else 3))
        shared_overlap = env_flag("HALO_EP_SHARED_OVERLAP") or (
            uses_ep_async_dw() and n_tokens_model <= SHARED_OVERLAP_MAX_TOKENS
        )
        t0_suffix = [0] * (n_layers + 1)
        t1_suffix = [0] * (n_layers + 1)
        t2_suffix = [0] * (n_layers + 1)
        t3a_suffix = [0] * (n_layers + 1)
        for idx in range(n_layers - 1, -1, -1):
            if not getattr(layers[idx], "gradient_checkpointing", False):
                t0_suffix[idx] = t0_suffix[idx + 1]
                t1_suffix[idx] = t1_suffix[idx + 1]
                t2_suffix[idx] = t2_suffix[idx + 1]
                t3a_suffix[idx] = t3a_suffix[idx + 1]
                continue
            fa_i = fa_b_per_layer[idx]
            t0_suffix[idx] = t0_suffix[idx + 1] + (fa_i if fa_tier == 0 else 0)
            t1_i = qkv_a_b + o_b + shared_b_per_layer[idx] + gmm_gu_b_per_layer[idx] + (fa_i if fa_tier == 1 else 0)
            t1_suffix[idx] = t1_suffix[idx + 1] + t1_i
            t2_suffix[idx] = t2_suffix[idx + 1] + gmm_dn_b_per_layer[idx] + (fa_i if fa_tier == 2 else 0)
            t3a_suffix[idx] = t3a_suffix[idx + 1] + mla_q_b_per_layer[idx] + (fa_i if fa_tier == 3 else 0)
        prev_replay_margins = getattr(_mistral4_replay_tls, "margins", None)
        try:
            for layer_idx, decoder_layer in enumerate(layers):
                if grad_enabled and getattr(decoder_layer, "gradient_checkpointing", False):
                    _install_rng_free_ckpt(decoder_layer)
                rem_t0 = t0_suffix[layer_idx + 1]
                rem_t1 = t1_suffix[layer_idx + 1]
                rem_t2 = t2_suffix[layer_idx + 1]
                rem_t3a = t3a_suffix[layer_idx + 1]
                cur_shared = shared_b_per_layer[layer_idx]
                cur_gu = gmm_gu_b_per_layer[layer_idx]
                cur_dn = gmm_dn_b_per_layer[layer_idx]
                cur_fa = fa_b_per_layer[layer_idx]
                # Tier 1 protects remaining layers' Tier-0 FA4 when S>=8k.
                tier1_margin = rem_t0
                # Under shared_experts overlap, shared_fn runs before routed grouped_mm so cur_shared is already live.
                cur_shared_after_gmm = 0 if shared_overlap else cur_shared
                # Tier 2 (gmm_down) protects remaining layers' Tier 0+1 + current layer's post-gmm shared_gu.
                gmm_down_margin = rem_t0 + rem_t1 + cur_shared_after_gmm
                # Tier 3a (lean mla_q) protects remaining layers' Tier 0+1+2 + current layer's FA/o_proj/shared/MoE.
                cur_fa_higher = cur_fa if fa_tier <= 2 else 0
                mla_q_margin = rem_t0 + rem_t1 + rem_t2 + cur_fa_higher + o_b + cur_shared + cur_gu + cur_dn
                # Tier 3b (full mla_qkv) also protects remaining layers' Tier 3a (lean mla_q / short-seq FA).
                mla_qkv_margin = mla_q_margin + rem_t3a + (cur_fa if fa_tier == 3 else 0)
                if fa_tier <= 1:
                    fa_margin = rem_t0 if fa_tier == 1 else 0
                elif fa_tier == 2:
                    fa_margin = rem_t0 + rem_t1 + o_b + cur_shared + cur_gu
                else:
                    fa_margin = rem_t0 + rem_t1 + rem_t2 + o_b + cur_shared + cur_gu + cur_dn
                _mistral4_replay_tls.margins = (gmm_down_margin, mla_q_margin, mla_qkv_margin, fa_margin, tier1_margin)
                is_last = layer_idx == n_layers - 1
                if is_last:
                    return_pair = chain_final
                elif can_chain:
                    next_is_ckpt = grad_enabled and getattr(layers[layer_idx + 1], "gradient_checkpointing", False)
                    return_pair = (not next_is_ckpt) or (ckpt_chained < max_ckpt_chains)
                    if return_pair and next_is_ckpt:
                        ckpt_chained += 1
                else:
                    return_pair = False
                if prev_mlp_out is not None:
                    # Pass prev_mlp_out as a top-level positional tensor so reentrant CheckpointFunction saves both
                    # residual inputs and propagates gradients through both branches.
                    out = decoder_layer(
                        hidden_states,
                        causal_mask,
                        position_ids,
                        cache,
                        use_cache,
                        position_embeddings,
                        prev_mlp_out,
                        _return_residual_pair=return_pair,
                        **kwargs,
                    )
                elif return_pair:
                    out = decoder_layer(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        cache=cache,
                        use_cache=use_cache,
                        _return_residual_pair=True,
                        **kwargs,
                    )
                else:
                    out = decoder_layer(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        cache=cache,
                        use_cache=use_cache,
                        **kwargs,
                    )
                if return_pair:
                    hidden_states, prev_mlp_out = out
                else:
                    hidden_states = out
                    prev_mlp_out = None
        finally:
            _mistral4_replay_tls.margins = prev_replay_margins

        if prev_mlp_out is not None:
            if _can_fuse_residual_norm(self.norm, hidden_states, prev_mlp_out):
                _, hidden_states = residual_add_llama_rms_norm(
                    hidden_states, prev_mlp_out, self.norm.weight, _norm_eps(self.norm)
                )
            else:
                hidden_states = self.norm(hidden_states + prev_mlp_out)
        else:
            hidden_states = self.norm(hidden_states)

        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    setattr(forward, _MODEL_FORWARD_ATTR, True)
    return forward


def patch_mistral4_model() -> None:
    """Idempotent. Install VRAM-gated inter-layer residual+RMSNorm chaining, final-norm fusion, RNG-free GC, and
    flash mask bypass on ``Mistral4Model``."""
    model_cls = mistral4_modeling.Mistral4Model
    if getattr(model_cls.forward, _MODEL_FORWARD_ATTR, False):
        return
    verify_upstream_parameters(
        model_cls.forward,
        ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
        "patch_mistral4_model",
    )
    patch_layer_forward(model_cls, _build_model_forward(model_cls.forward))


def _rms_norm_layouts(model: nn.Module, *, fsdp_bf16_params: bool = False) -> set[tuple]:
    layouts = set()
    fused_norms = set()
    dual_norms = set()
    bf16_cfg = _is_bf16_config(getattr(model, "config", None)) or _is_bf16_config(
        getattr(getattr(model, "config", None), "text_config", None)
    )
    mla_fused = uses_mistral4_mla_kernels()
    for module in model.modules():
        if isinstance(module, mistral4_modeling.Mistral4DecoderLayer):
            fused_norms.add(module.post_attention_layernorm)
            fused_norms.add(module.input_layernorm)
        elif isinstance(module, mistral4_modeling.Mistral4Model):
            fused_norms.add(module.norm)
        elif mla_fused and isinstance(module, mistral4_modeling.Mistral4Attention) and module.q_lora_rank is not None:
            dual_norms.add(module.q_a_layernorm)
            dual_norms.add(module.kv_a_layernorm)
    for module in model.modules():
        if not isinstance(module, mistral4_modeling.Mistral4RMSNorm) or module in dual_norms:
            continue
        weight = getattr(module, "weight", None)
        if weight is None or not weight.is_cuda:
            continue
        hidden = weight.shape[0]
        fused = module in fused_norms
        # fp32_non_ep_params holds fp32 masters while FSDP2 mixed precision casts forward weights to bf16; under
        # scoped FSDP2 bf16 runs only (bf16, bf16) executes, while unscoped/DDP also warms (bf16, fp32).
        if weight.dtype == torch.float32:
            if bf16_cfg and fsdp_bf16_params:
                pairs: tuple[tuple[torch.dtype, torch.dtype], ...] = ((torch.bfloat16, torch.bfloat16),)
            elif bf16_cfg:
                pairs = ((torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32))
            else:
                pairs = (
                    (torch.bfloat16, torch.bfloat16),
                    (torch.bfloat16, torch.float32),
                    (torch.float32, torch.float32),
                )
        else:
            pairs = ((weight.dtype, weight.dtype),)
        for act_dtype, weight_dtype in pairs:
            layouts.add((weight.device, act_dtype, weight_dtype, hidden, fused))
    return layouts


def _dual_qkv_a_norm_layouts(model: nn.Module, *, fsdp_bf16_params: bool = False) -> set[tuple]:
    layouts = set()
    for module in model.modules():
        if not isinstance(module, mistral4_modeling.Mistral4Attention) or module.q_lora_rank is None:
            continue
        w_q = getattr(module.q_a_layernorm, "weight", None)
        w_kv = getattr(module.kv_a_layernorm, "weight", None)
        if w_q is None or w_kv is None or not (w_q.is_cuda and w_kv.is_cuda):
            continue
        if w_q.dtype == torch.float32 or w_kv.dtype == torch.float32:
            bf16_mod = _is_bf16_config(module.config)
            if bf16_mod and fsdp_bf16_params:
                triples: tuple[tuple[torch.dtype, torch.dtype, torch.dtype], ...] = (
                    (torch.bfloat16, torch.bfloat16, torch.bfloat16),
                )
            elif bf16_mod:
                triples = (
                    (torch.bfloat16, torch.bfloat16, torch.bfloat16),
                    (torch.bfloat16, torch.float32, torch.float32),
                )
            else:
                triples = (
                    (torch.bfloat16, torch.bfloat16, torch.bfloat16),
                    (torch.bfloat16, torch.float32, torch.float32),
                    (torch.float32, torch.float32, torch.float32),
                )
        else:
            triples = ((w_q.dtype, w_q.dtype, w_kv.dtype),)
        for act_dtype, wq_dtype, wkv_dtype in triples:
            layouts.add(
                (
                    w_q.device,
                    act_dtype,
                    wq_dtype,
                    wkv_dtype,
                    module.q_lora_rank,
                    module.kv_lora_rank,
                    module.qk_rope_head_dim,
                )
            )
    return layouts


def warm_mistral4_rms_norm(model: nn.Module) -> None:
    """Compile Triton Llama-RMSNorm, residual-add RMSNorm, and dual Q/KV-norm split kernels."""
    if not uses_triton_llama_rms_norm() or not torch.cuda.is_available():
        return
    scope = active_kernel_warmup_scope()
    for device, act_dtype, weight_dtype, hidden, fused in sorted(
        _rms_norm_layouts(model, fsdp_bf16_params=scope.fsdp_bf16_params), key=str
    ):
        warm_llama_rms_norm_kernels(device, act_dtype, weight_dtype, hidden, fused_residual=fused)
    for device, act_dtype, wq_dtype, wkv_dtype, d_q, d_kv, d_rot in sorted(
        _dual_qkv_a_norm_layouts(model, fsdp_bf16_params=scope.fsdp_bf16_params), key=str
    ):
        warm_dual_llama_rms_norm_split_kernels(device, act_dtype, wq_dtype, wkv_dtype, d_q, d_kv, d_rot)


def apply_mistral4_patches() -> None:
    """Install the fused Mistral4 MLA attention, MLP, decoder-layer, and model forwards and register warm-ups."""
    patch_mistral4_attention()
    patch_mistral4_mlp()
    patch_mistral4_decoder_layer()
    patch_mistral4_model()
    register_kernel_warmup(warm_mistral4_mla)
    register_kernel_warmup(warm_mistral4_rms_norm)
