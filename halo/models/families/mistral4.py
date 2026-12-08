"""Mistral4 MLA attention and fused residual-add RMSNorm on Triton kernels (``halo/kernels/mla_rotary.py``,
``halo/kernels/rms_norm.py``), behind ``HALO_MISTRAL4_MLA_KERNELS`` and ``HALO_TRITON_LLAMA_RMS_NORM``.
Unsupported calls fall back cleanly to upstream's forwards."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint
import transformers.models.mistral4.modeling_mistral4 as mistral4_modeling
from torch import nn
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations.flash_attention import flash_attention_forward
from transformers.modeling_outputs import MoeModelOutputWithPast

from halo.env import env_flag, uses_mistral4_fa_replay
from halo.kernels.mla_rotary import (
    mla_kv_proj_qkv_rope_scale_expand,
    mla_qkv_rope_scale_expand,
    warm_mla_rotary_kernels,
)
from halo.kernels.rms_norm import (
    fused_dual_llama_rms_norm_split,
    residual_add_llama_rms_norm,
    supports_fused_rms_norm,
    supports_residual_add_llama_rms_norm,
    uses_triton_llama_rms_norm,
    warm_dual_llama_rms_norm_split_kernels,
    warm_llama_rms_norm_kernels,
)
from halo.log import warn_once
from halo.models.attention.backend_setup import is_memoized_all_ones_mask, mark_unpacked_position_ids
from halo.models.attention.selection import flash_attention_deterministic
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import active_kernel_warmup_scope, register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MIN_FUSED_QKV_A_TOKENS = 1024
_MIN_FUSED_KV_B_TOKENS = 12288
_DIRECT_FLASH_IMPLS = frozenset({"flash_attention_4", "flash_attention_3", "flash_attention_2"})
_INERT_DIRECT_FLASH_KWARGS = frozenset(
    {
        "use_cache",
        "cache_position",
        "output_attentions",
        "output_hidden_states",
        "output_router_logits",
        "return_dict",
    }
)
_SINGLE_DOC_VARLEN_KWARGS = frozenset({"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"})
_ALLOWED_DIRECT_FLASH_KWARGS = _INERT_DIRECT_FLASH_KWARGS | _SINGLE_DOC_VARLEN_KWARGS
_FORWARD_ATTR = "_halo_mistral4_mla_kernels"
_DECODER_FORWARD_ATTR = "_halo_mistral4_residual_rms_norm"
_MODEL_FORWARD_ATTR = "_halo_mistral4_model_forward"
_NO_RNG_CKPT_ATTR = "_halo_mistral4_no_rng_ckpt"
_CHAIN_PEAK_BYTES_ATTR = "_halo_mistral4_chain_peak_bytes"
_ROTARY_CACHE_ATTR = "_halo_mistral4_rotary_cache"
# Keep >=8 GiB unreserved margin above Step-1 peak (and >=16 GiB free headroom) before holding 2x checkpointed
# inter-layer residual tensors; Boundary 36 (last layer -> model.norm) adds 0 VRAM and always fuses.
_INTER_LAYER_CHAIN_STEP2_MARGIN_BYTES = 8 * 1024**3
_INTER_LAYER_CHAIN_MIN_FREE_BYTES = 16 * 1024**3
_FA_REPLAY_MIN_FREE_BYTES = 16 * 1024**3
_FA_REPLAY_ALLOWED_KWARGS = frozenset({"causal", "softmax_scale", "deterministic", "dropout_p"})
_EXPECTED_FALLBACK = "off CUDA, empty input, or active KV cache"
_warned_fallbacks: set[str] = set()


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


def _has_no_hooks(module: nn.Module) -> bool:
    return not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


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
        and _has_no_hooks(q_a)
        and _has_no_hooks(kv_a)
        and q_a.weight.dtype == kv_a.weight.dtype
        and q_a.weight.shape[0] == module.q_lora_rank
        and kv_a.weight.shape[0] == module.kv_lora_rank + module.qk_rope_head_dim
        and not hasattr(q_a.weight, "_local_tensor")
        and not hasattr(kv_a.weight, "_local_tensor")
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
def _direct_flash_backend(impl: str):
    """Cache the resolved FlashAttention callable and its supported keyword flags per implementation name."""
    (flash_fn, *_), (process_fn, _) = flash_utils.lazy_import_flash_attention(impl)
    supports = getattr(process_fn, "keywords", None)
    supports = supports.get("supports_mapping") if isinstance(supports, dict) else None
    if not isinstance(supports, dict):
        return None
    return flash_fn, bool(supports.get("dropout_p")), bool(supports.get("deterministic"))


def _is_single_dense_varlen(kwargs: dict, batch_size: int, seq_length: int) -> bool:
    """True when ``kwargs`` carries Halo's single-row ``[0, seq_length]`` varlen markers for an unpacked B=1 batch."""
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    return (
        batch_size == 1
        and isinstance(cu_q, torch.Tensor)
        and isinstance(cu_k, torch.Tensor)
        and cu_q.ndim == 1
        and cu_q.numel() == 2
        and cu_k.ndim == 1
        and cu_k.numel() == 2
        and isinstance(max_q, int)
        and isinstance(max_k, int)
        and max_q == seq_length
        and max_k == seq_length
    )


@functools.cache
def _replay_flash_backward_fn(impl: str):
    """Return the backend backward kernel for Pass-2 FlashAttention replay, or ``None`` if unavailable."""
    if impl == "flash_attention_3":
        try:
            import flash_attn_interface  # noqa: PLC0415 — optional Hopper-only dependency
        except ImportError:
            return None
        fn = getattr(flash_attn_interface, "_flash_attn_backward", None)
        return fn if callable(fn) else None
    if impl == "flash_attention_4":
        try:
            from flash_attn.cute import interface as fa4_interface  # noqa: PLC0415 — optional Blackwell-only dependency
        except ImportError:
            return None
        fn = getattr(fa4_interface, "_flash_attn_bwd", None)
        return fn if callable(fn) else None
    return None


class _ReplayFA3Func(torch.autograd.Function):
    """Replay Pass-1 FA3 ``(out, softmax_lse)`` during Pass-2 recompute, running only ``_flash_attn_backward``."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        saved_out: torch.Tensor,
        saved_lse: torch.Tensor,
        softmax_scale: float,
        causal: bool,
        deterministic: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(q, k, v, saved_out, saved_lse)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.deterministic = deterministic
        return saved_out.view_as(saved_out)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, softmax_lse = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        bwd_fn = _replay_flash_backward_fn("flash_attention_3")
        bwd_fn(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            None,
            None,
            None,
            None,
            None,
            None,
            dq,
            dk,
            dv,
            ctx.softmax_scale,
            ctx.causal,
            -1,
            -1,
            0.0,
            ctx.deterministic,
            0,
        )
        return dq, dk, dv, None, None, None, None, None


class _ReplayFA4Func(torch.autograd.Function):
    """Replay Pass-1 FA4 ``(out, lse)`` during Pass-2 recompute, running only ``_flash_attn_bwd``."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        saved_out: torch.Tensor,
        saved_lse: torch.Tensor,
        softmax_scale: float,
        causal: bool,
        deterministic: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(q, k, v, saved_out, saved_lse)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.deterministic = deterministic
        return saved_out.view_as(saved_out)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        bwd_fn = _replay_flash_backward_fn("flash_attention_4")
        dq, dk, dv = bwd_fn(
            q,
            k,
            v,
            out,
            dout,
            lse,
            ctx.softmax_scale,
            ctx.causal,
            0.0,
            window_size_left=None,
            window_size_right=None,
            deterministic=ctx.deterministic,
        )
        return dq, dk, dv, None, None, None, None, None


@functools.cache
def _device_total_memory(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).total_memory


def _has_fa_replay_headroom(device: torch.device, extra_bytes: int) -> bool:
    """True when stashing one layer's Pass-1 ``(out, lse)`` keeps at least 16 GiB above allocated CUDA memory."""
    if extra_bytes <= 0 or device.type != "cuda":
        return False
    dev_idx = device.index or 0
    try:
        total_mem = _device_total_memory(dev_idx)
        allocated = torch.cuda.memory_allocated(dev_idx)
    except RuntimeError:
        return False
    return (total_mem - allocated - _FA_REPLAY_MIN_FREE_BYTES) >= extra_bytes


def _can_replay_direct_flash(
    impl: str,
    query_states: torch.Tensor,
    value_states: torch.Tensor,
    call_kwargs: dict,
) -> bool:
    """True when direct FlashAttention can safely stash Pass-1 ``(out, lse)`` and replay on Pass 2."""
    return (
        uses_mistral4_fa_replay()
        and impl in ("flash_attention_3", "flash_attention_4")
        and _replay_flash_backward_fn(impl) is not None
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and query_states.is_cuda
        and query_states.shape[-1] % 8 == 0
        and value_states.shape[-1] % 8 == 0
        and set(call_kwargs).issubset(_FA_REPLAY_ALLOWED_KWARGS)
        and call_kwargs.get("dropout_p", 0.0) == 0.0
    )


def _run_direct_flash(
    module: nn.Module,
    impl: str,
    flash_fn,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    call_kwargs: dict,
) -> torch.Tensor:
    """Run direct dense FlashAttention, replaying Pass-1 ``(out, lse)`` inside reentrant checkpoint scopes."""
    scope = active_recompute_scope()
    if (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and _can_replay_direct_flash(impl, query_states, value_states, call_kwargs)
    ):
        slot = scope.slot(module, "fa_replay")
        if not scope.is_recompute:
            extra_bytes = (
                query_states.numel() * query_states.element_size()
                + query_states.shape[0] * query_states.shape[1] * query_states.shape[2] * 4
            )
            if _has_fa_replay_headroom(query_states.device, extra_bytes):
                lse_kwargs = dict(call_kwargs)
                lse_kwargs["return_attn_probs" if impl == "flash_attention_3" else "return_lse"] = True
                res = flash_fn(query_states, key_states, value_states, **lse_kwargs)
                if (
                    isinstance(res, tuple)
                    and len(res) >= 2
                    and isinstance(res[0], torch.Tensor)
                    and isinstance(res[1], torch.Tensor)
                ):
                    attn_output, softmax_lse = res[0], res[1]
                    slot["replay"] = (impl, attn_output, softmax_lse)
                    return attn_output
                return res[0] if isinstance(res, tuple) else res
        else:
            entry = slot.pop("replay", None)
            if (
                entry is not None
                and torch.is_grad_enabled()
                and (query_states.requires_grad or key_states.requires_grad or value_states.requires_grad)
            ):
                saved_impl, saved_out, saved_lse = entry
                if (
                    saved_impl == impl
                    and saved_out.shape == query_states.shape
                    and saved_out.dtype == query_states.dtype
                    and saved_out.device == query_states.device
                ):
                    replay_cls = _ReplayFA3Func if impl == "flash_attention_3" else _ReplayFA4Func
                    return replay_cls.apply(
                        query_states,
                        key_states,
                        value_states,
                        saved_out,
                        saved_lse,
                        float(call_kwargs["softmax_scale"]),
                        bool(call_kwargs["causal"]),
                        bool(call_kwargs.get("deterministic", False)),
                    )
    attn_output = flash_fn(query_states, key_states, value_states, **call_kwargs)
    return attn_output[0] if isinstance(attn_output, tuple) else attn_output


def _resolve_direct_flash(
    module: nn.Module,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    batch_size: int,
    seq_length: int,
    query_dtype: torch.dtype,
    kwargs: dict,
):
    """Return ``(flash_fn, call_kwargs)`` to call dense BSHD FlashAttention directly, skipping BHSD transposes and
    transformers' per-layer wrapper chain, or ``None`` when any fallback condition holds."""
    if (
        attention_mask is not None
        or (module.training and module.attention_dropout != 0.0)
        or module.qk_head_dim != module.v_head_dim
        or query_dtype not in (torch.bfloat16, torch.float16)
    ):
        return None
    has_varlen_keys = False
    if kwargs:
        if kwargs.get("output_attentions"):
            return None
        for key in kwargs:
            if key not in _ALLOWED_DIRECT_FLASH_KWARGS:
                return None
            if key in _SINGLE_DOC_VARLEN_KWARGS:
                has_varlen_keys = True
        if has_varlen_keys and not _is_single_dense_varlen(kwargs, batch_size, seq_length):
            return None
    impl = module.config._attn_implementation
    if impl not in _DIRECT_FLASH_IMPLS:
        return None
    if mistral4_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(impl, None) is not flash_attention_forward:
        return None
    if batch_size == 1 and not has_varlen_keys and flash_utils._is_packed_sequence(position_ids, batch_size):
        return None
    backend = _direct_flash_backend(impl)
    if backend is None:
        return None
    flash_fn, supports_dropout, supports_deterministic = backend
    call_kwargs: dict = {
        "causal": module.is_causal and seq_length > 1,
        "softmax_scale": module.scaling,
    }
    if supports_dropout:
        call_kwargs["dropout_p"] = 0.0
    if supports_deterministic:
        call_kwargs["deterministic"] = flash_attention_deterministic()
    return flash_fn, call_kwargs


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
        scale_params = _scale_params(self)
        reason = _unfusable_reason(self, hidden_states, position_embeddings, position_ids, cache, scale_params)
        if reason is not None:
            _log_fallback(reason)
            return original(
                self, hidden_states, position_embeddings, attention_mask, position_ids, cache=cache, **kwargs
            )

        batch_size, seq_length = hidden_states.shape[:-1]
        if self.q_lora_rank is None:
            q_proj_mod = self.q_proj
            q_states = q_proj_mod(hidden_states)
            compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
            kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
            kv_normed = self.kv_a_layernorm(kv_pass)
        elif _can_fuse_qkv_a(self, batch_size, seq_length):
            q_proj_mod = self.q_b_proj
            w_qkv_a = torch.cat((self.q_a_proj.weight, self.kv_a_proj_with_mqa.weight), dim=0)
            qkv_a = F.linear(hidden_states, w_qkv_a)
            if _can_fuse_qkv_a_norms(self, qkv_a):
                q_normed, kv_normed, k_rot = fused_dual_llama_rms_norm_split(
                    qkv_a,
                    self.q_a_layernorm.weight,
                    self.kv_a_layernorm.weight,
                    self.q_lora_rank,
                    self.kv_lora_rank,
                    self.qk_rope_head_dim,
                    _norm_eps(self.q_a_layernorm),
                    _norm_eps(self.kv_a_layernorm),
                )
                q_states = q_proj_mod(q_normed)
            else:
                q_a, kv_pass, k_rot = torch.split(
                    qkv_a, [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
                )
                q_states = q_proj_mod(self.q_a_layernorm(q_a))
                kv_normed = self.kv_a_layernorm(kv_pass)
        else:
            q_proj_mod = self.q_b_proj
            q_states = q_proj_mod(self.q_a_layernorm(self.q_a_proj(hidden_states)))
            compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
            kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
            kv_normed = self.kv_a_layernorm(kv_pass)
        cos, sin = position_embeddings
        beta, orig_max_pe = scale_params
        interleave = bool(self.config.rope_interleave)
        direct_flash = _resolve_direct_flash(
            self, attention_mask, position_ids, batch_size, seq_length, q_states.dtype, kwargs
        )
        # Plain nn.Linear backward never saves its output; keeping q_states as a 3-D non-view tensor lets mark_dirty
        # run legally on both Pass 1 (no_grad) and Pass 2 (enable_grad) inside multi-output MLA autograd functions.
        in_place_q = (
            type(q_proj_mod) is nn.Linear
            and _has_no_hooks(q_proj_mod)
            and q_states.is_contiguous()
            and q_states._base is None
            and not (q_states.requires_grad and q_states.is_leaf)
        )
        if _can_fuse_kv_b_proj(self, kv_normed, q_states, batch_size, seq_length):
            zero_copy_v = direct_flash is not None and self.qk_nope_head_dim % 8 == 0 and self.v_head_dim % 8 == 0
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
                zero_copy_v=zero_copy_v,
            )
        else:
            kv_b = self.kv_b_proj(kv_normed).view(batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim)
            # Direct dense FlashAttention reads 16B-aligned strided V views natively without copying V.
            zero_copy_v = (
                direct_flash is not None
                and kv_b.is_contiguous()
                and self.qk_nope_head_dim % 8 == 0
                and self.v_head_dim % 8 == 0
            )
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
                zero_copy_v=zero_copy_v,
            )
        query_states = query_states.view(batch_size, seq_length, -1, self.qk_head_dim)
        if direct_flash is not None:
            flash_fn, call_kwargs = direct_flash
            attn_output = _run_direct_flash(
                self,
                self.config._attn_implementation,
                flash_fn,
                query_states,
                key_states,
                value_states,
                call_kwargs,
            )
            attn_weights = None
            attn_output = (
                attn_output.view(batch_size, seq_length, -1)
                if attn_output.is_contiguous()
                else attn_output.reshape(batch_size, seq_length, -1).contiguous()
            )
        else:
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
        attn_output = self.o_proj(attn_output)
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
            and _direct_flash_backend(impl) is not None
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
                zero_copy_v_choices=(True,) if (always_zero_copy_v and not scope.warm_varlen) else (False, True),
                warm_unfused=scope_unfused or not can_fuse_kv_b,
                warm_fused=scope_fused and can_fuse_kv_b,
                seq_len_is_pow2=scope.seq_len_is_pow2,
            )


def _is_non_chaining_hook(hook) -> bool:
    owner = getattr(hook, "__self__", None)
    mod = getattr(owner, "__module__", None) or getattr(hook, "__module__", "")
    # FSDP2 hooks use tree_map_only (tuple-safe), and transformers' output_capturing hook is a no-op when
    # output_hidden_states=False (checked before chaining).
    return not (mod.startswith("torch.distributed.") or mod == "transformers.utils.output_capturing")


def _has_only_chaining_safe_hooks(module: nn.Module) -> bool:
    if nn.modules.module._global_forward_pre_hooks or nn.modules.module._global_forward_hooks:
        return False
    for hook_map in (
        module._forward_hooks,
        module._forward_pre_hooks,
        module._backward_hooks,
        module._backward_pre_hooks,
    ):
        for hook in hook_map.values():
            if _is_non_chaining_hook(hook):
                return False
    return True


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
                if _is_non_chaining_hook(hook):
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
            and _has_only_chaining_safe_hooks(layer)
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
    safe_budget = min(alloc_budget, cap)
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
        and (device.type != "cuda" or not torch.cuda.is_current_stream_capturing())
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


def _build_decoder_forward(original):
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
        if prev_mlp_out is not None:
            input_norm = self.input_layernorm
            if _can_fuse_residual_norm(input_norm, hidden_states, prev_mlp_out):
                residual, hidden_states = residual_add_llama_rms_norm(
                    hidden_states, prev_mlp_out, input_norm.weight, _norm_eps(input_norm)
                )
            else:
                residual = hidden_states + prev_mlp_out
                hidden_states = input_norm(residual)
        else:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        post_norm = self.post_attention_layernorm
        if _can_fuse_residual_norm(post_norm, residual, hidden_states):
            residual, hidden_states = residual_add_llama_rms_norm(
                residual, hidden_states, post_norm.weight, _norm_eps(post_norm)
            )
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = post_norm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if return_residual_pair:
            return residual, hidden_states
        return residual + hidden_states

    setattr(forward, _DECODER_FORWARD_ATTR, True)
    return forward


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
                and _has_only_chaining_safe_hooks(layer)
                for layer in layers
            )
        )
        max_ckpt_chains = (
            _resolve_inter_layer_chain_count(self, layers, hidden_states) if can_chain and n_layers > 1 else 0
        )
        chain_final = can_chain and _can_fuse_residual_norm(self.norm, hidden_states, hidden_states)

        prev_mlp_out: torch.Tensor | None = None
        ckpt_chained = 0
        for layer_idx, decoder_layer in enumerate(layers):
            if grad_enabled and getattr(decoder_layer, "gradient_checkpointing", False):
                _install_rng_free_ckpt(decoder_layer)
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
    """Install the fused Mistral4 MLA attention, decoder-layer, and model forwards and register kernel warm-ups."""
    patch_mistral4_attention()
    patch_mistral4_decoder_layer()
    patch_mistral4_model()
    register_kernel_warmup(warm_mistral4_mla)
    register_kernel_warmup(warm_mistral4_rms_norm)
