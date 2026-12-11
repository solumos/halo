"""Toolkit patches for upstream GptOss modeling: neutralized and frozen live-sink FA3/FA4 fast path with Pass-2
replay, fused residual-add + Gemma RMSNorm in ``GptOssDecoderLayer``, 1-warp fused ``GptOssTopKRouter``, and 1-pass
multi-layer aux load-balancing loss."""

from __future__ import annotations

import functools
import inspect
import logging
import threading

import liger_kernel.transformers.model.gpt_oss as liger_gpt_oss_modeling
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling
from torch.autograd.function import once_differentiable
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations.flash_attention import flash_attention_forward

from halo.env import (
    uses_direct_flash_replay,
    uses_gptoss_fused_aux_loss,
    uses_gptoss_fused_router,
    uses_gptoss_residual_norm,
)
from halo.hardware import (
    begin_cuda_capture_scope,
    end_cuda_capture_scope,
    is_cuda_stream_capturing,
    read_cuda_memory_watermarks,
)
from halo.kernels.grouped_mm import grouped_mm_output_replay
from halo.kernels.histogram import sync_free_bincount, sync_free_masked_bincount
from halo.kernels.moe_routing import (
    fused_load_balancing_loss,
    fused_topk_softmax,
    supports_fused_load_balancing_loss,
    supports_fused_topk_softmax,
)
from halo.kernels.rms_norm import (
    fused_rms_norm_with_residual,
    fused_rms_norm_with_rstd,
    replay_fused_rms_norm_with_residual,
    replay_residual_add_rms_norm,
    replay_residual_add_rms_norm_from_rstd,
    residual_add_rms_norm,
    residual_add_rms_norm_with_rstd,
    rms_norm_scale_with_rstd,
    supports_fused_rms_norm,
    supports_residual_add_rms_norm,
)
from halo.kernels.rotary import (
    fused_rotary_pos_emb_half,
    fused_rotary_qkv_half_fwd,
    packed_qkv_half_rope_bwd,
    rotary_qk_half_bwd_with_db,
    rotary_qkv_half_bwd_inplace_dq_packed_dkv,
    supports_fused_rotary_pair,
    supports_packed_qkv_half_rope,
)
from halo.models.adaptive_checkpointing import is_subblock_checkpointed
from halo.models.attention.backend_setup import (
    is_memoized_all_ones_mask,
    mark_unpacked_position_ids,
    reserve_recompute_replay_bytes,
    run_replayed_direct_flash,
)
from halo.models.attention.gpt_oss_sinks import FLASH_SINK_ATTN_IMPLEMENTATIONS, SKIP_FLASH_SINKS_ATTR
from halo.models.attention.selection import flash_attention_deterministic
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.recompute_terminal import (
    ReplayBiasedLinear,
    SkipFwdLinearZeroAlloc,
    add_or_skip_recompute,
    can_alias_cat_dim0,
    has_only_chaining_safe_hooks,
    install_rng_free_ckpt,
    is_plain_replay_biased_linear,
    try_alias_cat_dim0_no_grad,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Kept for parity tests: this module is the only one that replaces them.
UPSTREAM_GPT_OSS_ATTENTION_FORWARD = gpt_oss_modeling.GptOssAttention.forward
UPSTREAM_GPT_OSS_DECODER_LAYER_FORWARD = gpt_oss_modeling.GptOssDecoderLayer.forward
UPSTREAM_GPT_OSS_MODEL_FORWARD = gpt_oss_modeling.GptOssModel.forward
UPSTREAM_GPT_OSS_ROUTER_FORWARD = gpt_oss_modeling.GptOssTopKRouter.forward
UPSTREAM_LOAD_BALANCING_LOSS_FUNC = gpt_oss_modeling.load_balancing_loss_func
UPSTREAM_LIGER_LOAD_BALANCING_LOSS_FUNC = liger_gpt_oss_modeling.load_balancing_loss_func
_UPSTREAM_GPT_OSS_RMS_NORM_CLS = gpt_oss_modeling.GptOssRMSNorm

_LOAD_BALANCING_PARAMS = ("gate_logits", "num_experts", "top_k", "attention_mask")
_DECODER_LAYER_PARAMS = (
    "self",
    "hidden_states",
    "attention_mask",
    "position_ids",
    "cache",
    "use_cache",
    "position_embeddings",
    "kwargs",
)
_MODEL_PARAMS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "use_cache",
    "kwargs",
)
_ROUTER_PARAMS = ("self", "hidden_states")
# Multi-row 1-warp _topk_softmax eliminates per-k warp sums and wins from >=1024 tokens on H200/B300.
_MIN_FUSED_ROUTER_TOKENS = 1024
# Below 8,192 tokens, copying 28 MiB of unsharded (q, k, v) weights under FSDP2 exceeds the saved x read.
_FUSED_QKV_MIN_ROWS = 8192
_CHAIN_PEAK_BYTES_ATTR = "_halo_gpt_oss_chain_peak_bytes"
_ROTARY_CACHE_ATTR = "_halo_gpt_oss_rotary_cache"
_INTER_LAYER_CHAIN_STEP2_MARGIN_BYTES = 8 * 1024**3
_INTER_LAYER_CHAIN_MIN_FREE_BYTES = 16 * 1024**3
_DIRECT_FLASH_IMPLS = frozenset({"flash_attention_4", "flash_attention_3", "flash_attention_2"})
_INERT_DIRECT_FLASH_KWARGS = frozenset(
    {
        "use_cache",
        "cache_position",
        "position_ids",
        "output_attentions",
        "output_hidden_states",
        "output_router_logits",
        "return_dict",
        "shift_labels",
        "num_items_in_batch",
        "return_token_accuracy",
        "return_predicted_tokens",
        "use_token_scaling",
        "ce_weight",
        "lse_square_scale",
        "label_smoothing",
        "softcap",
        "accum_dtype",
        "chunk_mem_const",
        "ignore_index",
        "logits_to_keep",
    }
)
_SINGLE_DOC_VARLEN_KWARGS = frozenset({"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"})
_ALLOWED_DIRECT_FLASH_KWARGS = _INERT_DIRECT_FLASH_KWARGS | _SINGLE_DOC_VARLEN_KWARGS
_post_attn_tls = threading.local()
_model_fwd_tls = threading.local()
_in_norm_tls = threading.local()
_post_norm_tls = threading.local()


def _consume_in_norm_src(module: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Consume input-norm ``(res_x, w, rstd)`` from TLS if ``x`` is the unmodified norm output for ``module``."""
    ictx = getattr(_in_norm_tls, "ctx", None)
    if (
        ictx is None
        or ictx["attn"] is not module
        or x.data_ptr() != ictx["norm_ptr"]
        or x._version != ictx["norm_ver"]
        or x.shape != ictx["norm_shape"]
        or x.dtype != ictx["norm_dtype"]
        or x.device != ictx["res_x"].device
        or not x.is_contiguous()
    ):
        return None
    ictx["attn"] = None
    return ictx["res_x"], ictx["w"], ictx["rstd"]


def _matches_post_norm_src(
    module: nn.Module, flat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return ``(res_x, w, rstd)`` if ``flat`` is the post-attn norm output (or direct fp32 cast of it) for ``module``."""
    rctx = getattr(_post_norm_tls, "ctx", None)
    if rctx is None or rctx["router"] is not module or flat.device != rctx["res_x"].device:
        return None
    if flat.shape != (rctx["n_tokens"], rctx["hidden"]):
        return None
    if (
        flat.data_ptr() == rctx["norm_ptr"]
        and flat.dtype == rctx["norm_dtype"]
        and flat._version == rctx["norm_ver"]
        and flat.is_contiguous()
    ):
        rctx["router"] = None
        return rctx["res_x"], rctx["w"], rctx["rstd"]
    norm_gf = rctx["norm_grad_fn"]
    if flat.dtype == torch.float32 and rctx["norm_dtype"] != torch.float32 and norm_gf is not None:
        gf = flat.grad_fn
        if gf is not None and type(gf).__name__ == "ToCopyBackward0" and gf.next_functions:
            nf = gf.next_functions[0][0]
            if nf is norm_gf or (
                nf is not None
                and type(nf).__name__ == "ViewBackward0"
                and nf.next_functions
                and nf.next_functions[0][0] is norm_gf
            ):
                rctx["router"] = None
                return rctx["res_x"], rctx["w"], rctx["rstd"]
    return None


class _NormSourceLinear(torch.autograd.Function):
    """Linear projection dropping ``flat`` (post-attention norm output) and computing ``dW`` from ``(res_x, w, rstd)``
    by folding ``rstd`` into ``go_2d`` (avoiding a ``[T, H]`` temp allocation on bf16/fp32)."""

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        res_x: torch.Tensor,
        norm_w: torch.Tensor,
        norm_rstd: torch.Tensor,
    ) -> torch.Tensor:
        out = F.linear(flat, weight, bias)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(res_x, norm_w, norm_rstd, weight)
        ctx.flat_dtype = flat.dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else out.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None, None
        res_x, norm_w, norm_rstd, weight = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_b = ctx.has_bias and ctx.needs_input_grad[2]
        go_2d = grad_out.reshape(-1, weight.shape[0])
        if 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        mm_dtype = go_2d.dtype
        dx = None
        if need_x:
            w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
            dx = torch.mm(go_2d, w_mm)
            if dx.dtype != ctx.flat_dtype:
                dx = dx.to(ctx.flat_dtype)
        db = None
        if need_b:
            db = go_2d.sum(dim=0, dtype=torch.float32) if ctx.bias_dtype == torch.float32 else go_2d.sum(dim=0)
            if db.dtype != ctx.bias_dtype:
                db = db.to(ctx.bias_dtype)
        dw = None
        if need_w:
            if res_x.dtype != torch.float16 and (mm_dtype == res_x.dtype or res_x.is_cuda):
                with torch.amp.autocast(weight.device.type, enabled=False):
                    res_2d = res_x.reshape(-1, res_x.shape[-1])
                    if 0 in res_2d.stride():
                        res_2d = res_2d.contiguous()
                    go_scaled = (go_2d.float() * norm_rstd.reshape(-1, 1)).to(res_2d.dtype)
                    if res_2d.is_cuda and res_2d.dtype == torch.bfloat16 and weight.dtype == torch.float32:
                        dw_raw = torch.mm(go_scaled.t(), res_2d, out_dtype=torch.float32)
                    else:
                        dw_raw = torch.mm(go_scaled.t(), res_2d)
                    dw = (dw_raw.float() * norm_w.float()[None, :]).to(weight.dtype)
            else:
                x_bf16 = rms_norm_scale_with_rstd(res_x, norm_w, norm_rstd, casting_mode="gemma").reshape(
                    -1, res_x.shape[-1]
                )
                x_use = x_bf16 if x_bf16.dtype == mm_dtype else x_bf16.to(mm_dtype)
                dw = torch.mm(go_2d.t(), x_use)
                if dw.dtype != weight.dtype:
                    dw = dw.to(weight.dtype)
                del x_bf16, x_use
        return dx, dw, db, None, None, None


class _ModelFwdCtx:
    """Single-forward snapshot of step-invariant flags/flash checks for ``GptOssModel.forward`` (never cached across calls)."""

    __slots__ = (
        "res_norm_on",
        "fused_router_on",
        "is_compiling",
        "is_inference",
        "is_anomaly",
        "layer_hooks_safe",
        "attn_impl",
        "flash_step_backend",
        "flash_varlen_info",
        "flash_deterministic",
        "batch_size",
        "seq_length",
        "position_ids",
        "rem_ckpt_after",
        "layer_act_bytes",
    )

    def __init__(
        self,
        *,
        res_norm_on: bool,
        fused_router_on: bool,
        is_compiling: bool,
        is_inference: bool,
        is_anomaly: bool,
        layer_hooks_safe: bool,
        attn_impl: str,
        flash_step_backend,
        flash_varlen_info,
        flash_deterministic: bool,
        batch_size: int,
        seq_length: int,
        position_ids: torch.Tensor | None,
        layer_act_bytes: int = 0,
    ) -> None:
        self.res_norm_on = res_norm_on
        self.fused_router_on = fused_router_on
        self.is_compiling = is_compiling
        self.is_inference = is_inference
        self.is_anomaly = is_anomaly
        self.layer_hooks_safe = layer_hooks_safe
        self.attn_impl = attn_impl
        self.flash_step_backend = flash_step_backend
        self.flash_varlen_info = flash_varlen_info
        self.flash_deterministic = flash_deterministic
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.position_ids = position_ids
        self.rem_ckpt_after = -1
        self.layer_act_bytes = layer_act_bytes


def _extract_varlen_bounds(kwargs: dict) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    if (
        isinstance(cu_q, torch.Tensor)
        and isinstance(cu_k, torch.Tensor)
        and cu_q.ndim == 1
        and cu_k.ndim == 1
        and cu_q.numel() >= 2
        and cu_k.numel() >= 2
        and cu_q.dtype == torch.int32
        and cu_k.dtype == torch.int32
        and cu_q.is_cuda
        and cu_k.is_cuda
        and isinstance(max_q, int)
        and isinstance(max_k, int)
        and not isinstance(max_q, bool)
        and not isinstance(max_k, bool)
        and max_q > 0
        and max_k > 0
    ):
        return cu_q.contiguous(), cu_k.contiguous(), max_q, max_k
    return None


def _resolve_varlen_info(
    kwargs: dict, position_ids: torch.Tensor | None, batch_size: int, seq_length: int
) -> tuple[bool, tuple[torch.Tensor, torch.Tensor, int, int] | None]:
    """Return ``(ok, varlen_info)`` where ``varlen_info`` is ``None`` for dense BSHD or ``(cu_q, cu_k, max_q, max_k)``
    for 3-D packed varlen FlashAttention."""
    has_varlen_keys = False
    if kwargs:
        if kwargs.get("output_attentions"):
            return False, None
        for key in kwargs:
            if key not in _ALLOWED_DIRECT_FLASH_KWARGS:
                return False, None
            if key in _SINGLE_DOC_VARLEN_KWARGS:
                has_varlen_keys = True
    if has_varlen_keys:
        if _is_single_dense_varlen(kwargs, batch_size, seq_length):
            return True, None
        bounds = _extract_varlen_bounds(kwargs)
        return (bounds is not None), bounds
    if position_ids is not None and flash_utils._is_packed_sequence(position_ids, batch_size):
        (cu_q, cu_k), (max_q, max_k) = flash_utils.prepare_fa_kwargs_from_position_ids(position_ids)
        if not (isinstance(cu_q, torch.Tensor) and isinstance(cu_k, torch.Tensor) and cu_q.is_cuda and cu_k.is_cuda):
            return False, None
        max_q_int = int(max_q)
        max_k_int = max_q_int if max_k is max_q else int(max_k)
        return True, (cu_q, cu_k, max_q_int, max_k_int)
    return True, None


def _prevalidate_direct_flash_step(
    attn_impl: str,
    kwargs: dict,
    position_ids: torch.Tensor | None,
    batch_size: int,
    seq_length: int,
):
    """Validate step-constant direct-flash preconditions (dense and packed varlen) once in ``GptOssModel.forward``."""
    if attn_impl not in _DIRECT_FLASH_IMPLS:
        return None
    if gpt_oss_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(attn_impl, None) is not flash_attention_forward:
        return None
    ok, varlen_info = _resolve_varlen_info(kwargs, position_ids, batch_size, seq_length)
    if not ok:
        return None
    backend = _direct_flash_backend(attn_impl)
    if backend is None or (varlen_info is not None and backend[1] is None):
        return None
    return backend, varlen_info


@functools.cache
def _direct_flash_backend(impl: str):
    """Cache resolved FlashAttention dense/varlen callables and supported keyword flags per implementation name."""
    (flash_fn, varlen_fn, *_), (process_fn, _) = flash_utils.lazy_import_flash_attention(impl)
    supports = getattr(process_fn, "keywords", None)
    supports = supports.get("supports_mapping") if isinstance(supports, dict) else None
    if not isinstance(supports, dict):
        return None
    return (
        flash_fn,
        varlen_fn,
        bool(supports.get("dropout_p")),
        bool(supports.get("deterministic")),
        bool(supports.get("window_size")),
        bool(supports.get("max_seqlen_q") and supports.get("max_seqlen_k")),
        bool(supports.get("s_aux")),
        bool(supports.get("learnable_sink")),
    )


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


def _resolve_direct_flash(
    module,
    attn_impl: str,
    attention_mask: torch.Tensor | None,
    batch_size: int,
    seq_length: int,
    query_states: torch.Tensor,
    kwargs: dict,
    *,
    skip_sinks: bool = True,
):
    """Return ``(flash_fn, call_kwargs, is_varlen)`` for direct dense BSHD or 3-D packed varlen FlashAttention when
    sinks are neutralized or frozen live, or ``None`` on fallback."""
    if (
        attention_mask is not None
        or not query_states.is_cuda
        or query_states.dtype not in (torch.bfloat16, torch.float16)
        or (module.training and module.attention_dropout != 0.0)
        or attn_impl not in _DIRECT_FLASH_IMPLS
    ):
        return None
    mctx = getattr(_model_fwd_tls, "ctx", None)
    if (
        mctx is not None
        and mctx.attn_impl == attn_impl
        and mctx.batch_size == batch_size
        and mctx.seq_length == seq_length
        and mctx.flash_step_backend is not None
        and _has_no_hooks(module)
        and kwargs.get("position_ids") is mctx.position_ids
        and not kwargs.get("output_attentions")
    ):
        backend = mctx.flash_step_backend
        varlen_info = mctx.flash_varlen_info
        det_flag = mctx.flash_deterministic
    else:
        if gpt_oss_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(attn_impl, None) is not flash_attention_forward:
            return None
        ok, varlen_info = _resolve_varlen_info(kwargs, kwargs.get("position_ids"), batch_size, seq_length)
        if not ok:
            return None
        backend = _direct_flash_backend(attn_impl)
        if backend is None or (varlen_info is not None and backend[1] is None):
            return None
        det_flag = flash_attention_deterministic()
    (
        flash_fn,
        varlen_fn,
        supports_dropout,
        supports_deterministic,
        supports_window_size,
        supports_max_seqlen,
        supports_s_aux,
        supports_learnable_sink,
    ) = backend
    is_varlen = varlen_info is not None
    is_causal = getattr(module, "is_causal", True)
    call_kwargs: dict = {
        "causal": is_causal if is_varlen else (is_causal and seq_length > 1),
        "softmax_scale": module.scaling,
    }
    if is_varlen:
        cu_q, cu_k, max_q, max_k = varlen_info
        call_kwargs["cu_seqlens_q"] = cu_q
        call_kwargs["cu_seqlens_k"] = cu_k
        if supports_max_seqlen:
            call_kwargs["max_seqlen_q"] = max_q
            call_kwargs["max_seqlen_k"] = max_k
        eff_len = max_q
        target_fn = varlen_fn
    else:
        eff_len = seq_length
        target_fn = flash_fn
    if not skip_sinks:
        sinks = getattr(module, "sinks", None)
        if (
            sinks is None
            or type(sinks) not in (torch.Tensor, nn.Parameter)
            or hasattr(sinks, "_local_tensor")
            or type(sinks.data) is not torch.Tensor
            or sinks.requires_grad
            or not sinks.is_cuda
            or sinks.device != query_states.device
        ):
            return None
        sink_t = sinks if sinks.dtype == query_states.dtype else sinks.to(query_states.dtype)
        if attn_impl == "flash_attention_3" and supports_s_aux:
            call_kwargs["s_aux"] = sink_t
        elif attn_impl == "flash_attention_4" and supports_learnable_sink:
            call_kwargs["learnable_sink"] = sink_t
        else:
            return None
    sliding_window = module.sliding_window
    if sliding_window is not None and eff_len > sliding_window:
        if not supports_window_size:
            return None
        call_kwargs["window_size"] = (sliding_window - 1, sliding_window - 1)
    if supports_dropout:
        call_kwargs["dropout_p"] = 0.0
    if supports_deterministic:
        call_kwargs["deterministic"] = det_flag
    return target_fn, call_kwargs, is_varlen


def _run_gpt_oss_direct_flash(
    module,
    attn_impl: str,
    flash_fn,
    call_kwargs: dict,
    is_varlen: bool,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    input_shape: tuple[int, ...],
    scope,
) -> torch.Tensor:
    """Invoke dense BSHD or 3-D packed varlen FlashAttention (with replay on full layers) and return contiguous
    ``(*input_shape, q_dim)``."""
    if is_varlen:
        total_tokens = input_shape[0] * input_shape[1]
        q_fa = query_states.reshape(total_tokens, -1, module.head_dim)
        k_fa = key_states.reshape(total_tokens, -1, module.head_dim)
        v_fa = value_states.reshape(total_tokens, -1, module.head_dim)
    else:
        q_fa, k_fa, v_fa = query_states, key_states, value_states
    if scope is None or (module.sliding_window is not None and module.sliding_window <= 256):
        attn_output = flash_fn(q_fa, k_fa, v_fa, **call_kwargs)
        if isinstance(attn_output, tuple):
            attn_output = attn_output[0]
    else:
        attn_output = run_replayed_direct_flash(module, attn_impl, flash_fn, q_fa, k_fa, v_fa, call_kwargs)
    attn_output = attn_output.reshape(*input_shape, -1)
    if not attn_output.is_contiguous():
        attn_output = attn_output.contiguous()
    return attn_output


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

    effective_mask = attention_mask
    if effective_mask is not None and is_memoized_all_ones_mask(effective_mask):
        num_tokens = effective_mask.numel()
        total_logit_rows = sum(layer_gate.shape[0] for layer_gate in gate_logits)
        if total_logit_rows != num_layers * num_tokens:
            raise ValueError(
                f"attention_mask has {num_tokens} tokens, but {num_layers} gate_logits layers total "
                f"{total_logit_rows} rows (expected {num_layers * num_tokens})."
            )
        effective_mask = None

    if uses_gptoss_fused_aux_loss() and supports_fused_load_balancing_loss(
        gate_logits, num_experts, top_k, effective_mask
    ):
        return fused_load_balancing_loss(gate_logits, top_k, attention_mask=effective_mask)

    concatenated = torch.cat([layer_gate.to(compute_device) for layer_gate in gate_logits], dim=0)
    routing_weights = F.softmax(concatenated, dim=-1)

    if effective_mask is None:
        with torch.no_grad():
            _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
            tokens_per_expert_sum = sync_free_bincount(selected_experts.reshape(-1), num_experts, dtype=torch.float32)
        router_prob_sum = routing_weights.sum(dim=0, dtype=torch.float32)
        total_rows: float | torch.Tensor = float(routing_weights.shape[0])
    else:
        mask_dev = effective_mask.reshape(-1).to(device=compute_device)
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


def _has_no_hooks(module: nn.Module) -> bool:
    return not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _qkv_backward_core(
    x: torch.Tensor | None,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    grads: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    needs: tuple[bool, ...],
    *,
    norm_src: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    x_shape: tuple[int, ...] | None = None,
    x_dtype: torch.dtype | None = None,
):
    """Fold QKV ``dx`` via ``mm`` + ``addmm`` first, then run ``dW`` GEMMs back-to-back while ``x2d`` stays L2-hot."""
    needs_x = needs[0]
    eff_dtype = x.dtype if x is not None else x_dtype
    eff_shape = x.shape if x is not None else x_shape
    assert eff_dtype is not None and eff_shape is not None
    g2ds: list[torch.Tensor | None] = []
    dx: torch.Tensor | None = None
    for grad, w in zip(grads, weights, strict=True):
        if grad is None:
            g2ds.append(None)
            continue
        if grad.dtype != eff_dtype:
            grad = grad.to(eff_dtype)
        g2d = grad.reshape(-1, w.shape[0])
        g2ds.append(g2d)
        if needs_x:
            if dx is None:
                dx = torch.mm(g2d, w)
            else:
                torch.addmm(dx, g2d, w, out=dx)
    if dx is not None:
        dx = dx.view(eff_shape)
    x2d = None
    if any(g is not None and req for g, req in zip(g2ds, needs[1:4], strict=True)):
        if norm_src is not None:
            res_x, norm_w, norm_rstd = norm_src
            x2d = rms_norm_scale_with_rstd(res_x, norm_w, norm_rstd, casting_mode="gemma").reshape(-1, res_x.shape[-1])
        else:
            assert x is not None
            x2d = x.reshape(-1, x.shape[-1])
    d_weights = tuple(
        torch.mm(g2d.t(), x2d) if (g2d is not None and need_w) else None
        for g2d, need_w in zip(g2ds, needs[1:4], strict=True)
    )
    del x2d
    d_biases = tuple(
        g2d.sum(dim=0) if (g2d is not None and need_b) else None for g2d, need_b in zip(g2ds, needs[4:7], strict=True)
    )
    return dx, d_weights[0], d_weights[1], d_weights[2], d_biases[0], d_biases[1], d_biases[2]


class _FusedStackedQKVLinear(torch.autograd.Function):
    """Single stacked QKV forward GEMM saving original weights (FSDP2-reshard safe), copying only the compact V slice
    so the combined QKV buffer frees right after RoPE, and folding ``dx`` via ``beta=1`` ``addmm``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        bq: torch.Tensor | None,
        bk: torch.Tensor | None,
        bv: torch.Tensor | None,
        res_x: torch.Tensor | None = None,
        norm_w: torch.Tensor | None = None,
        norm_rstd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w_cat = try_alias_cat_dim0_no_grad(wq, wk, wv)
        if w_cat is None:
            w_cat = torch.cat((wq, wk, wv), dim=0)
        b_cat = None
        if bq is not None:
            b_cat = try_alias_cat_dim0_no_grad(bq, bk, bv)
            if b_cat is None:
                b_cat = torch.cat((bq, bk, bv), dim=0)
        qkv = F.linear(x, w_cat, b_cat)
        del w_cat, b_cat
        dq, dk = wq.shape[0], wk.shape[0]
        q = qkv[..., :dq]
        k = qkv[..., dq : dq + dk]
        v = qkv[..., dq + dk :].contiguous()
        ctx.has_norm_src = res_x is not None
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        if res_x is not None:
            ctx.save_for_backward(res_x, norm_w, norm_rstd, wq, wk, wv)
        else:
            ctx.save_for_backward(x, wq, wk, wv)
        return q, k, v

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        if ctx.has_norm_src:
            res_x, norm_w, norm_rstd, wq, wk, wv = ctx.saved_tensors
            out = _qkv_backward_core(
                None,
                (wq, wk, wv),
                (grad_q, grad_k, grad_v),
                ctx.needs_input_grad[:7],
                norm_src=(res_x, norm_w, norm_rstd),
                x_shape=ctx.x_shape,
                x_dtype=ctx.x_dtype,
            )
        else:
            x, wq, wk, wv = ctx.saved_tensors
            out = _qkv_backward_core(x, (wq, wk, wv), (grad_q, grad_k, grad_v), ctx.needs_input_grad[:7])
        return (*out, None, None, None)


class _ReplayStackedQKVLinear(_FusedStackedQKVLinear):
    """Pass-2 recompute replay for ``_FusedStackedQKVLinear``: skips the weight-concat copy and forward QKV GEMM."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        bq: torch.Tensor | None,
        bk: torch.Tensor | None,
        bv: torch.Tensor | None,
        saved_q: torch.Tensor,
        saved_k: torch.Tensor,
        saved_v: torch.Tensor,
        res_x: torch.Tensor | None = None,
        norm_w: torch.Tensor | None = None,
        norm_rstd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del bq, bk, bv
        ctx.has_norm_src = res_x is not None
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        if res_x is not None:
            ctx.save_for_backward(res_x, norm_w, norm_rstd, wq, wk, wv)
        else:
            ctx.save_for_backward(x, wq, wk, wv)
        q_d, k_d, v_d = saved_q.detach(), saved_k.detach(), saved_v.detach()
        if q_d.is_cuda:
            stream = torch.cuda.current_stream(q_d.device)
            q_d.record_stream(stream)
            k_d.record_stream(stream)
            v_d.record_stream(stream)
        return q_d.view_as(q_d), k_d.view_as(k_d), v_d.view_as(v_d)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        return (*_FusedStackedQKVLinear.backward(ctx, grad_q, grad_k, grad_v), None, None, None)


def _qkv_half_rope_packed_kv_backward(
    x: torch.Tensor | None,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int,
    grad_q: torch.Tensor | None,
    grad_k: torch.Tensor | None,
    grad_v: torch.Tensor | None,
    needs: tuple[bool, ...],
    q_bias_dtype: torch.dtype,
    k_bias_dtype: torch.dtype,
    v_bias_dtype: torch.dtype,
    *,
    norm_src: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    x_shape: tuple[int, ...] | None = None,
    x_dtype: torch.dtype | None = None,
    x_nbytes: int | None = None,
):
    """Shared backward for ``_FusedStackedQKVAndHalfRoPE`` and ``_ReplayStackedQKVAndHalfRoPE``: in-place ``dq``,
    compact packed ``dkv = [dk, dv]``, fused ``(db_q, db_k, db_v)``, and 2-GEMM ``dx`` / ``dW``."""
    need_x = needs[0]
    need_wq, need_wk, need_wv = needs[1], needs[2], needs[3]
    need_bq, need_bk, need_bv = needs[4], needs[5], needs[6]
    if not (need_x or need_wq or need_wk or need_wv or need_bq or need_bk or need_bv):
        return None, None, None, None, None, None, None
    eff_dtype = x.dtype if x is not None else x_dtype
    eff_shape = x.shape if x is not None else x_shape
    eff_nbytes = x.nbytes if x is not None else x_nbytes
    assert eff_dtype is not None and eff_shape is not None and eff_nbytes is not None
    q_heads = wq.shape[0] // head_dim
    kv_heads = wk.shape[0] // head_dim
    dk_dim = wk.shape[0]
    dv_dim = wv.shape[0]
    if dv_dim != dk_dim:
        raise ValueError(
            f"_qkv_half_rope_packed_kv_backward requires wv.shape[0] == wk.shape[0], got {dv_dim} vs {dk_dim}"
        )
    need_dq = need_x or need_wq
    need_dk = need_x or need_wk
    need_dv = need_x or need_wv
    dq_2d, dkv_2d, db_q, db_k, db_v = rotary_qkv_half_bwd_inplace_dq_packed_dkv(
        grad_q,
        grad_k,
        grad_v,
        cos,
        sin,
        q_heads,
        kv_heads,
        head_dim,
        out_dtype=eff_dtype,
        need_dq=need_dq,
        need_dk=need_dk,
        need_dv=need_dv,
        need_db_q=need_bq,
        need_db_k=need_bk,
        need_db_v=need_bv,
        q_bias_dtype=q_bias_dtype,
        k_bias_dtype=k_bias_dtype,
        v_bias_dtype=v_bias_dtype,
        inplace_dq=True,
    )
    has_dk = dkv_2d is not None and grad_k is not None and need_dk
    has_dv = dkv_2d is not None and grad_v is not None and need_dv
    dx: torch.Tensor | None = None
    dwq = dwk = dwv = None
    with torch.amp.autocast(wq.device.type, enabled=False):
        if need_x:
            if dq_2d is not None:
                dx = torch.mm(dq_2d, wq)
            if has_dk and has_dv:
                w_kv = try_alias_cat_dim0_no_grad(wk, wv)
                if w_kv is None and eff_nbytes > 2 * (wk.nbytes + wv.nbytes):
                    w_kv = torch.cat((wk, wv), dim=0)
                if w_kv is not None:
                    if dx is None:
                        dx = torch.mm(dkv_2d, w_kv)
                    else:
                        torch.addmm(dx, dkv_2d, w_kv, out=dx)
                    del w_kv
                else:
                    dk_2d = dkv_2d[:, :dk_dim]
                    dv_2d = dkv_2d[:, dk_dim:]
                    if dx is None:
                        dx = torch.mm(dk_2d, wk)
                    else:
                        torch.addmm(dx, dk_2d, wk, out=dx)
                    torch.addmm(dx, dv_2d, wv, out=dx)
            elif has_dk:
                dk_2d = dkv_2d[:, :dk_dim]
                if dx is None:
                    dx = torch.mm(dk_2d, wk)
                else:
                    torch.addmm(dx, dk_2d, wk, out=dx)
            elif has_dv:
                dv_2d = dkv_2d[:, dk_dim:]
                if dx is None:
                    dx = torch.mm(dv_2d, wv)
                else:
                    torch.addmm(dx, dv_2d, wv, out=dx)
            if dx is not None:
                dx = dx.view(eff_shape)
        if need_wq or need_wk or need_wv:
            if norm_src is not None:
                res_x, norm_w, norm_rstd = norm_src
                x2d = rms_norm_scale_with_rstd(res_x, norm_w, norm_rstd, casting_mode="gemma").reshape(
                    -1, res_x.shape[-1]
                )
            else:
                assert x is not None
                x2d = x.reshape(-1, x.shape[-1])
                if 0 in x2d.stride():
                    x2d = x2d.contiguous()
            if need_wq and dq_2d is not None:
                dwq = torch.mm(dq_2d.t(), x2d)
            if need_wk and need_wv and has_dk and has_dv:
                dw_kv = torch.mm(dkv_2d.t(), x2d)
                dwk, dwv = dw_kv.split((dk_dim, dv_dim), dim=0)
            else:
                if need_wk and has_dk:
                    dwk = torch.mm(dkv_2d[:, :dk_dim].t(), x2d)
                if need_wv and has_dv:
                    dwv = torch.mm(dkv_2d[:, dk_dim:].t(), x2d)
            del x2d
    return dx, dwq, dwk, dwv, db_q, db_k, db_v


class _FusedStackedQKVAndHalfRoPE(torch.autograd.Function):
    """Single-node stacked QKV + half-cos BSHD RoPE for long rows (``T >= _FUSED_QKV_MIN_ROWS``): saves original
    weights (FSDP2-safe), frees ``qkv`` immediately after RoPE, and runs in-place ``dq`` + 2-GEMM ``dx``/``dW``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        bq: torch.Tensor | None,
        bk: torch.Tensor | None,
        bv: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        head_dim: int,
        res_x: torch.Tensor | None = None,
        norm_w: torch.Tensor | None = None,
        norm_rstd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        if (bq is None) != (bk is None) or (bq is None) != (bv is None):
            raise ValueError("_FusedStackedQKVAndHalfRoPE requires biases to be all present or all None")
        with torch.amp.autocast(x.device.type, enabled=False):
            w_cat = try_alias_cat_dim0_no_grad(wq, wk, wv)
            if w_cat is None:
                w_cat = torch.cat((wq, wk, wv), dim=0)
            if bq is not None:
                b_cat = try_alias_cat_dim0_no_grad(bq, bk, bv)
                if b_cat is None:
                    b_cat = torch.cat((bq, bk, bv), dim=0)
            else:
                b_cat = None
            qkv = F.linear(x, w_cat, b_cat)
            del w_cat, b_cat
        dq, dk = wq.shape[0], wk.shape[0]
        q_out, k_out, v_out = fused_rotary_qkv_half_fwd(qkv, cos, sin, dq, dk, head_dim)
        del qkv
        ctx.has_norm_src = res_x is not None
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.x_nbytes = x.nbytes
        if res_x is not None:
            ctx.save_for_backward(res_x, norm_w, norm_rstd, wq, wk, wv, cos, sin)
        else:
            ctx.save_for_backward(x, wq, wk, wv, cos, sin)
        ctx.head_dim = head_dim
        ctx.q_bias_dtype = bq.dtype if bq is not None else x.dtype
        ctx.k_bias_dtype = bk.dtype if bk is not None else x.dtype
        ctx.v_bias_dtype = bv.dtype if bv is not None else x.dtype
        return q_out, k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        if ctx.has_norm_src:
            res_x, norm_w, norm_rstd, wq, wk, wv, cos, sin = ctx.saved_tensors
            x_t = None
            norm_src = (res_x, norm_w, norm_rstd)
        else:
            x_t, wq, wk, wv, cos, sin = ctx.saved_tensors
            norm_src = None
        dx, dwq, dwk, dwv, db_q, db_k, db_v = _qkv_half_rope_packed_kv_backward(
            x_t,
            wq,
            wk,
            wv,
            cos,
            sin,
            ctx.head_dim,
            grad_q,
            grad_k,
            grad_v,
            ctx.needs_input_grad[:7],
            ctx.q_bias_dtype,
            ctx.k_bias_dtype,
            ctx.v_bias_dtype,
            norm_src=norm_src,
            x_shape=ctx.x_shape,
            x_dtype=ctx.x_dtype,
            x_nbytes=ctx.x_nbytes,
        )
        return dx, dwq, dwk, dwv, db_q, db_k, db_v, None, None, None, None, None, None


class _ReplayStackedQKVAndHalfRoPE(torch.autograd.Function):
    """Pass-2 zero-GEMM, zero-RoPE replay for long-row (``T >= 8192``) stacked QKV + half-cos BSHD RoPE:
    backward uses in-place ``dq`` + compact packed ``dkv`` + 2-GEMM ``dx``/``dW``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        bq: torch.Tensor | None,
        bk: torch.Tensor | None,
        bv: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        head_dim: int,
        saved_q: torch.Tensor,
        saved_k: torch.Tensor,
        saved_v: torch.Tensor,
        res_x: torch.Tensor | None = None,
        norm_w: torch.Tensor | None = None,
        norm_rstd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.has_norm_src = res_x is not None
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.x_nbytes = x.nbytes
        if res_x is not None:
            ctx.save_for_backward(res_x, norm_w, norm_rstd, wq, wk, wv, cos, sin)
        else:
            ctx.save_for_backward(x, wq, wk, wv, cos, sin)
        ctx.head_dim = head_dim
        ctx.q_bias_dtype = bq.dtype if bq is not None else x.dtype
        ctx.k_bias_dtype = bk.dtype if bk is not None else x.dtype
        ctx.v_bias_dtype = bv.dtype if bv is not None else x.dtype
        q_d, k_d, v_d = saved_q.detach(), saved_k.detach(), saved_v.detach()
        if q_d.is_cuda:
            stream = torch.cuda.current_stream(q_d.device)
            q_d.record_stream(stream)
            k_d.record_stream(stream)
            v_d.record_stream(stream)
        return q_d.view_as(q_d), k_d.view_as(k_d), v_d.view_as(v_d)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        if ctx.has_norm_src:
            res_x, norm_w, norm_rstd, wq, wk, wv, cos, sin = ctx.saved_tensors
            x_t = None
            norm_src = (res_x, norm_w, norm_rstd)
        else:
            x_t, wq, wk, wv, cos, sin = ctx.saved_tensors
            norm_src = None
        dx, dwq, dwk, dwv, db_q, db_k, db_v = _qkv_half_rope_packed_kv_backward(
            x_t,
            wq,
            wk,
            wv,
            cos,
            sin,
            ctx.head_dim,
            grad_q,
            grad_k,
            grad_v,
            ctx.needs_input_grad[:7],
            ctx.q_bias_dtype,
            ctx.k_bias_dtype,
            ctx.v_bias_dtype,
            norm_src=norm_src,
            x_shape=ctx.x_shape,
            x_dtype=ctx.x_dtype,
            x_nbytes=ctx.x_nbytes,
        )
        return dx, dwq, dwk, dwv, db_q, db_k, db_v, None, None, None, None, None, None, None, None, None


class _FusedQKVLinearAndHalfRoPE(torch.autograd.Function):
    """Single-node short-row (``T < _FUSED_QKV_MIN_ROWS``) QKV projection + half-cos BSHD RoPE + fused ``d_bias``
    backward: avoids the 28 MiB ``w_cat`` copy via 3 forward linears and zero-copy strided ``mm``/``addmm`` backward
    GEMMs while saving only the original ``(x, wq, wk, wv, cos, sin)`` tensors (FSDP2-reshard safe)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        bq: torch.Tensor | None,
        bk: torch.Tensor | None,
        bv: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        head_dim: int,
        res_x: torch.Tensor | None = None,
        norm_w: torch.Tensor | None = None,
        norm_rstd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        batch, seq_len = x.shape[0], x.shape[1]
        q_heads = wq.shape[0] // head_dim
        kv_heads = wk.shape[0] // head_dim
        q_raw = F.linear(x, wq, bq).view(batch, seq_len, q_heads, head_dim)
        k_raw = F.linear(x, wk, bk).view(batch, seq_len, kv_heads, head_dim)
        v_bshd = F.linear(x, wv, bv).view(batch, seq_len, kv_heads, head_dim)
        q_rot, k_rot = fused_rotary_pos_emb_half(q_raw, k_raw, cos, sin, unsqueeze_dim=2, inplace=True)
        del q_raw, k_raw
        ctx.has_norm_src = res_x is not None
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.x_nbytes = x.nbytes
        if res_x is not None:
            ctx.save_for_backward(res_x, norm_w, norm_rstd, wq, wk, wv, cos, sin)
        else:
            ctx.save_for_backward(x, wq, wk, wv, cos, sin)
        ctx.head_dim = head_dim
        ctx.bias_dtypes = (
            bq.dtype if bq is not None else x.dtype,
            bk.dtype if bk is not None else x.dtype,
            bv.dtype if bv is not None else x.dtype,
        )
        return q_rot, k_rot, v_bshd

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        if ctx.has_norm_src:
            res_x, norm_w, norm_rstd, wq, wk, wv, cos, sin = ctx.saved_tensors
            x_t = None
            norm_src = (res_x, norm_w, norm_rstd)
        else:
            x_t, wq, wk, wv, cos, sin = ctx.saved_tensors
            norm_src = None
        dx, dwq, dwk, dwv, db_q, db_k, db_v = _qkv_half_rope_packed_kv_backward(
            x_t,
            wq,
            wk,
            wv,
            cos,
            sin,
            ctx.head_dim,
            grad_q,
            grad_k,
            grad_v,
            ctx.needs_input_grad[:7],
            *ctx.bias_dtypes,
            norm_src=norm_src,
            x_shape=ctx.x_shape,
            x_dtype=ctx.x_dtype,
            x_nbytes=ctx.x_nbytes,
        )
        return dx, dwq, dwk, dwv, db_q, db_k, db_v, None, None, None, None, None, None


class _ReplayQKVLinearAndHalfRoPE(_FusedQKVLinearAndHalfRoPE):
    """Pass-2 recompute replay for ``_FusedQKVLinearAndHalfRoPE``: skips all 3 QKV GEMMs and half-RoPE forward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        bq: torch.Tensor | None,
        bk: torch.Tensor | None,
        bv: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        head_dim: int,
        saved_q: torch.Tensor,
        saved_k: torch.Tensor,
        saved_v: torch.Tensor,
        res_x: torch.Tensor | None = None,
        norm_w: torch.Tensor | None = None,
        norm_rstd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.has_norm_src = res_x is not None
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.x_nbytes = x.nbytes
        if res_x is not None:
            ctx.save_for_backward(res_x, norm_w, norm_rstd, wq, wk, wv, cos, sin)
        else:
            ctx.save_for_backward(x, wq, wk, wv, cos, sin)
        ctx.head_dim = head_dim
        ctx.bias_dtypes = (
            bq.dtype if bq is not None else x.dtype,
            bk.dtype if bk is not None else x.dtype,
            bv.dtype if bv is not None else x.dtype,
        )
        q_d, k_d, v_d = saved_q.detach(), saved_k.detach(), saved_v.detach()
        if q_d.is_cuda:
            stream = torch.cuda.current_stream(q_d.device)
            q_d.record_stream(stream)
            k_d.record_stream(stream)
            v_d.record_stream(stream)
        return q_d.view_as(q_d), k_d.view_as(k_d), v_d.view_as(v_d)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        return (*_FusedQKVLinearAndHalfRoPE.backward(ctx, grad_q, grad_k, grad_v), None, None, None)


_GPT_OSS_REPLAY_CAP_RATIO = (3, 8)
_GPT_OSS_QKV_REPLAY_MARGIN_BYTES = 1 << 30
_GPT_OSS_GMM_DOWN_REPLAY_MARGIN_BYTES = 3 << 30
_GPT_OSS_GMM_GATE_UP_REPLAY_MARGIN_BYTES = 4 << 30
_LORA_BASE_DTYPES = (torch.bfloat16, torch.float16)
_LORA_ADAPTER_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_zero_1_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _cached_zero_1(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    z = _zero_1_cache.get(key)
    if z is None:
        z = torch.zeros((1, 1), device=device, dtype=dtype)
        _zero_1_cache[key] = z
    return z


@functools.cache
def _device_is_sm80_plus(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] >= 8


def _resolve_lora_dtype(x: torch.Tensor, adapter_dtype: torch.dtype) -> torch.dtype:
    """Under CUDA autocast, cast low-rank adapter weights to the autocast dtype so ``addmm_`` stays on Tensor Cores."""
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        ac = torch.get_autocast_dtype("cuda")
        if ac in _LORA_BASE_DTYPES:
            return ac
    return adapter_dtype


def _supports_fp32_out_mm(device: torch.device, compute_dtype: torch.dtype, target_dtype: torch.dtype) -> bool:
    return (
        device.type == "cuda"
        and getattr(torch.version, "hip", None) is None
        and target_dtype == torch.float32
        and compute_dtype in _LORA_BASE_DTYPES
        and _device_is_sm80_plus(device.index or 0)
    )


def _has_non_fsdp_hooks(module: nn.Module) -> bool:
    if module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks:
        return True
    fwd_hooks = module._forward_hooks
    if not fwd_hooks:
        return False
    return any(
        not (getattr(hook, "__module__", None) or "").startswith("torch.distributed.fsdp")
        for hook in fwd_hooks.values()
    )


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    return (
        type(tensor) in (nn.Parameter, torch.Tensor)
        and not hasattr(tensor, "_local_tensor")
        and type(tensor.data) is torch.Tensor
    )


def _extract_fusable_lora_proj(
    proj: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float] | None:
    """Return ``(base_w, base_b, lora_a_w, lora_b_w, scaling)`` when ``proj`` is a plain single-adapter frozen-base
    LoRA linear with zero dropout, else ``None``."""
    if (
        type(proj) is nn.Linear
        or not x.is_cuda
        or x.numel() == 0
        or type(x) is not torch.Tensor
        or torch.compiler.is_compiling()
        or is_cuda_stream_capturing()
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_backward_hooks
        or nn.modules.module._global_backward_pre_hooks
        or getattr(proj, "disable_adapters", False)
        or getattr(proj, "merged", False)
    ):
        return None
    active = getattr(proj, "active_adapters", None)
    if not isinstance(active, (list, tuple)) or len(active) != 1:
        return None
    adapter = active[0]
    base_layer = getattr(proj, "base_layer", None)
    lora_a_map = getattr(proj, "lora_A", None)
    lora_b_map = getattr(proj, "lora_B", None)
    dropout_map = getattr(proj, "lora_dropout", None)
    scaling_map = getattr(proj, "scaling", None)
    if (
        not isinstance(base_layer, nn.Linear)
        or type(base_layer).forward is not nn.Linear.forward
        or "forward" in vars(base_layer)
        or not isinstance(lora_a_map, nn.ModuleDict)
        or not isinstance(lora_b_map, nn.ModuleDict)
        or adapter not in lora_a_map
        or adapter not in lora_b_map
        or dropout_map is None
        or scaling_map is None
        or adapter not in dropout_map
        or adapter not in scaling_map
    ):
        return None
    dropout_mod = dropout_map[adapter]
    zero_dropout = type(dropout_mod) is nn.Identity or (type(dropout_mod) is nn.Dropout and dropout_mod.p == 0.0)
    if (
        getattr(proj, "fan_in_fan_out", False)
        or getattr(proj, "use_alora", False)
        or (getattr(proj, "use_dora", None) or {}).get(adapter, False)
        or (getattr(proj, "lora_variant", None) or {}).get(adapter) is not None
        or adapter in (getattr(proj, "lora_magnitude_vector", None) or {})
        or not zero_dropout
        or not _has_no_hooks(dropout_mod)
    ):
        return None
    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or "forward" in vars(lora_a)
        or "forward" in vars(lora_b)
        or lora_a.bias is not None
        or lora_b.bias is not None
        or "forward" in vars(proj)
        or not _has_no_hooks(proj)
        or _has_non_fsdp_hooks(base_layer)
        or not _has_no_hooks(lora_a)
        or not _has_no_hooks(lora_b)
    ):
        return None
    base_w, base_b = base_layer.weight, base_layer.bias
    a_w, b_w = lora_a.weight, lora_b.weight
    if (
        base_w.requires_grad
        or (base_b is not None and base_b.requires_grad)
        or not (_is_plain_tensor(base_w) and _is_plain_tensor(a_w) and _is_plain_tensor(b_w))
        or (base_b is not None and not _is_plain_tensor(base_b))
        or base_w.device != x.device
        or a_w.device != x.device
        or b_w.device != x.device
        or (base_b is not None and (base_b.device != x.device or base_b.dtype != base_w.dtype))
        or base_w.dtype != x.dtype
        or base_w.dtype not in _LORA_BASE_DTYPES
        or a_w.dtype != b_w.dtype
        or a_w.dtype not in _LORA_ADAPTER_DTYPES
    ):
        return None
    if torch.is_autocast_enabled("cuda") and base_w.dtype != torch.get_autocast_dtype("cuda"):
        return None
    return base_w, base_b, a_w, b_w, float(scaling_map[adapter])


def _extract_qkv_lora_args(module: nn.Module, hidden_states: torch.Tensor) -> tuple | None:
    parts = tuple(_extract_fusable_lora_proj(p, hidden_states) for p in (module.q_proj, module.k_proj, module.v_proj))
    if all(p is not None for p in parts):
        q_p, k_p, v_p = parts  # type: ignore[misc]
        if q_p[2].dtype == k_p[2].dtype == v_p[2].dtype:
            return (
                q_p[0],
                k_p[0],
                v_p[0],
                q_p[1],
                k_p[1],
                v_p[1],
                q_p[2],
                k_p[2],
                v_p[2],
                q_p[3],
                k_p[3],
                v_p[3],
                (q_p[4], k_p[4], v_p[4]),
            )
    return None


def _fused_biased_qkv_lora_fwd_impl(
    x: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    bq: torch.Tensor | None,
    bk: torch.Tensor | None,
    bv: torch.Tensor | None,
    qa: torch.Tensor,
    ka: torch.Tensor,
    va: torch.Tensor,
    qb: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    scales: tuple[float, float, float],
):
    x_shape = x.shape
    x_2d = x.reshape(-1, x_shape[-1])
    if 0 in x_2d.stride():
        x_2d = x_2d.contiguous()
    a_param_dtype = qa.dtype
    compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
    x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
    ranks = (qa.shape[0], ka.shape[0], va.shape[0])
    if a_param_dtype != compute_dtype:
        a_cat = torch.empty((sum(ranks), qa.shape[1]), device=qa.device, dtype=compute_dtype)
        torch.cat((qa, ka, va), dim=0, out=a_cat)
    else:
        a_cat = torch.cat((qa, ka, va), dim=0)
    h_all = F.linear(x_lora, a_cat)
    h_parts = h_all.split(ranks, dim=-1)

    outs = []
    b_cast = []
    out_prefix = x_shape[:-1]
    for w_base, b_base, h_i, b_w, scale_i in zip(
        (wq, wk, wv), (bq, bk, bv), h_parts, (qb, kb, vb), scales, strict=True
    ):
        b_c = b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)
        b_cast.append(b_c)
        out_i = F.linear(x_2d, w_base, b_base)
        if b_c.dtype == out_i.dtype:
            out_i.addmm_(h_i, b_c.t(), beta=1.0, alpha=scale_i)
        else:
            out_i = out_i + (F.linear(h_i, b_c) * scale_i).to(out_i.dtype)
        outs.append(out_i.view(*out_prefix, w_base.shape[0]))
    return (
        (outs[0], outs[1], outs[2]),
        x_lora,
        h_all,
        a_cat,
        b_cast,
        x_shape,
        a_param_dtype,
        compute_dtype,
        ranks,
    )


class _FusedBiasedQKVLoRA(torch.autograd.Function):
    """Fused biased Q/K/V linear + single-adapter LoRA sharing one ``[3*r, H]`` ``lora_A`` GEMM and in-place
    ``addmm_`` forward/backward epilogues."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        bq: torch.Tensor | None,
        bk: torch.Tensor | None,
        bv: torch.Tensor | None,
        qa: torch.Tensor,
        ka: torch.Tensor,
        va: torch.Tensor,
        qb: torch.Tensor,
        kb: torch.Tensor,
        vb: torch.Tensor,
        scales: tuple[float, float, float],
        res_x: torch.Tensor | None = None,
        norm_w: torch.Tensor | None = None,
        norm_rstd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outs, x_lora, h_all, a_cat, b_cast, x_shape, a_param_dtype, compute_dtype, ranks = (
            _fused_biased_qkv_lora_fwd_impl(x, wq, wk, wv, bq, bk, bv, qa, ka, va, qb, kb, vb, scales)
        )
        use_norm_src = res_x is not None and compute_dtype == x.dtype
        ctx.set_materialize_grads(False)
        ctx.has_norm_src = use_norm_src
        if use_norm_src:
            del x_lora
            ctx.save_for_backward(res_x, norm_w, norm_rstd, h_all, a_cat, wq, wk, wv, *b_cast)
        else:
            ctx.save_for_backward(x_lora, h_all, a_cat, wq, wk, wv, *b_cast)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.ranks = ranks
        ctx.scales = scales
        return outs

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        if ctx.has_norm_src:
            res_x, norm_w, norm_rstd, h_all, a_cat, wq, wk, wv, qb_c, kb_c, vb_c = ctx.saved_tensors
            x_lora = None
        else:
            x_lora, h_all, a_cat, wq, wk, wv, qb_c, kb_c, vb_c = ctx.saved_tensors
            res_x = norm_w = norm_rstd = None
        ranks = ctx.ranks
        scales = ctx.scales
        compute_dtype = ctx.compute_dtype
        a_param_dtype = ctx.a_param_dtype
        base_weights = (wq, wk, wv)
        b_weights = (qb_c, kb_c, vb_c)
        raw_grads = (grad_q, grad_k, grad_v)
        grads_2d = tuple(
            None if g is None else (g_2d.contiguous() if 0 in (g_2d := g.reshape(-1, w.shape[0])).stride() else g_2d)
            for g, w in zip(raw_grads, base_weights, strict=True)
        )
        grads_lora = tuple(
            None if g is None else (g if g.dtype == compute_dtype else g.to(compute_dtype)) for g in grads_2d
        )

        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[7:10]
        need_b = ctx.needs_input_grad[10:13]
        need_dh = need_x or any(need_a)
        h_parts = h_all.split(ranks, dim=-1)

        dh_cat = torch.empty_like(h_all) if need_dh else None
        d_bs: list[torch.Tensor | None] = [None, None, None]
        any_scaled = any(s != 1.0 for s in scales)
        fp32_out = _supports_fp32_out_mm(h_all.device, compute_dtype, a_param_dtype)
        zero_1 = _cached_zero_1(h_all.device, compute_dtype) if any_scaled else None
        zero_fp32 = _cached_zero_1(h_all.device, torch.float32) if (any_scaled and fp32_out) else None
        offset = 0
        for idx, (g_lora, b_c, h_i, r_i, scale_i) in enumerate(
            zip(grads_lora, b_weights, h_parts, ranks, scales, strict=True)
        ):
            if dh_cat is not None:
                dh_slice = dh_cat[:, offset : offset + r_i]
                if g_lora is None:
                    dh_slice.zero_()
                elif scale_i == 1.0:
                    torch.mm(g_lora, b_c, out=dh_slice)
                else:
                    torch.addmm(zero_1, g_lora, b_c, beta=0.0, alpha=scale_i, out=dh_slice)
            offset += r_i
            if need_b[idx] and g_lora is not None:
                if fp32_out:
                    if scale_i == 1.0:
                        d_b = torch.mm(g_lora.t(), h_i, out_dtype=torch.float32)
                    else:
                        d_b = torch.addmm(zero_fp32, g_lora.t(), h_i, beta=0.0, alpha=scale_i, out_dtype=torch.float32)
                    d_bs[idx] = d_b
                else:
                    if scale_i == 1.0:
                        d_b = torch.mm(g_lora.t(), h_i)
                    else:
                        d_b = torch.addmm(zero_1, g_lora.t(), h_i, beta=0.0, alpha=scale_i)
                    d_bs[idx] = d_b if d_b.dtype == a_param_dtype else d_b.to(a_param_dtype)

        d_as: list[torch.Tensor | None] = [None, None, None]
        if any(need_a) and dh_cat is not None:
            if ctx.has_norm_src:
                x_lora_use = rms_norm_scale_with_rstd(res_x, norm_w, norm_rstd, casting_mode="gemma").reshape(
                    -1, res_x.shape[-1]
                )
                if x_lora_use.dtype != compute_dtype:
                    x_lora_use = x_lora_use.to(compute_dtype)
            else:
                x_lora_use = x_lora
            d_a_all = (
                torch.mm(dh_cat.t(), x_lora_use, out_dtype=torch.float32)
                if fp32_out
                else torch.mm(dh_cat.t(), x_lora_use)
            )
            if ctx.has_norm_src:
                del x_lora_use
            d_a_parts = d_a_all.split(ranks, dim=0)
            for idx, req in enumerate(need_a):
                if req:
                    part = d_a_parts[idx]
                    d_as[idx] = part if part.dtype == a_param_dtype else part.to(a_param_dtype)

        d_x = None
        if need_x:
            lora_first = dh_cat is not None and h_all.shape[0] >= 4096 and compute_dtype == ctx.x_dtype
            if lora_first:
                d_x = torch.mm(dh_cat, a_cat)
            for g_i, w_i in zip(grads_2d, base_weights, strict=True):
                if g_i is None:
                    continue
                w_m = w_i if w_i.dtype == g_i.dtype else w_i.to(g_i.dtype)
                if d_x is None:
                    d_x = torch.mm(g_i, w_m)
                elif d_x.dtype == g_i.dtype:
                    d_x.addmm_(g_i, w_m)
                else:
                    d_x.add_(torch.mm(g_i, w_m).to(d_x.dtype))
            if dh_cat is not None and not lora_first:
                if d_x is None:
                    d_x = torch.mm(dh_cat, a_cat).to(ctx.x_dtype)
                elif compute_dtype == d_x.dtype:
                    d_x.addmm_(dh_cat, a_cat)
                else:
                    d_x.add_(torch.mm(dh_cat, a_cat).to(d_x.dtype))
            if d_x is not None:
                if d_x.dtype != ctx.x_dtype:
                    d_x = d_x.to(ctx.x_dtype)
                d_x = d_x.view(ctx.x_shape)

        return (
            d_x,
            None,
            None,
            None,
            None,
            None,
            None,
            d_as[0],
            d_as[1],
            d_as[2],
            d_bs[0],
            d_bs[1],
            d_bs[2],
            None,
            None,
            None,
            None,
        )


class _ReplayBiasedQKVLoRA(torch.autograd.Function):
    """Pass-2 zero-GEMM replay for :class:`_FusedBiasedQKVLoRA` reusing Pass-1 ``(h_all, q, k, v)``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        bq: torch.Tensor | None,
        bk: torch.Tensor | None,
        bv: torch.Tensor | None,
        qa: torch.Tensor,
        ka: torch.Tensor,
        va: torch.Tensor,
        qb: torch.Tensor,
        kb: torch.Tensor,
        vb: torch.Tensor,
        scales: tuple[float, float, float],
        saved_h_all: torch.Tensor,
        saved_q: torch.Tensor,
        saved_k: torch.Tensor,
        saved_v: torch.Tensor,
        saved_a_cat: torch.Tensor | None = None,
        saved_b_cast: tuple[torch.Tensor | None, ...] | None = None,
        res_x: torch.Tensor | None = None,
        norm_w: torch.Tensor | None = None,
        norm_rstd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del bq, bk, bv
        x_shape = x.shape
        a_param_dtype = qa.dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        use_norm_src = res_x is not None and compute_dtype == x.dtype
        if not use_norm_src:
            x_2d = x.reshape(-1, x_shape[-1])
            if 0 in x_2d.stride():
                x_2d = x_2d.contiguous()
            x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        ranks = (qa.shape[0], ka.shape[0], va.shape[0])
        cur_stream = torch.cuda.current_stream(x.device) if x.is_cuda else None
        if saved_a_cat is not None:
            a_cat = saved_a_cat
            if cur_stream is not None:
                a_cat.record_stream(cur_stream)
        elif a_param_dtype != compute_dtype:
            a_cat = torch.empty((sum(ranks), qa.shape[1]), device=qa.device, dtype=compute_dtype)
            torch.cat((qa, ka, va), dim=0, out=a_cat)
        else:
            a_cat = torch.cat((qa, ka, va), dim=0)
        raw_bs = (qb, kb, vb)
        if saved_b_cast is not None:
            b_cast_list: list[torch.Tensor] = []
            for b_w, b_s in zip(raw_bs, saved_b_cast, strict=True):
                if b_s is not None:
                    if cur_stream is not None:
                        b_s.record_stream(cur_stream)
                    b_cast_list.append(b_s)
                else:
                    b_cast_list.append(b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype))
            b_cast = tuple(b_cast_list)
        else:
            b_cast = tuple(b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype) for b_w in raw_bs)
        h_d, q_d, k_d, v_d = saved_h_all.detach(), saved_q.detach(), saved_k.detach(), saved_v.detach()
        if cur_stream is not None:
            h_d.record_stream(cur_stream)
            q_d.record_stream(cur_stream)
            k_d.record_stream(cur_stream)
            v_d.record_stream(cur_stream)
        ctx.set_materialize_grads(False)
        ctx.has_norm_src = use_norm_src
        if use_norm_src:
            ctx.save_for_backward(res_x, norm_w, norm_rstd, h_d, a_cat, wq, wk, wv, *b_cast)
        else:
            ctx.save_for_backward(x_lora, h_d, a_cat, wq, wk, wv, *b_cast)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.ranks = ranks
        ctx.scales = scales
        return q_d.view_as(q_d), k_d.view_as(k_d), v_d.view_as(v_d)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        return (*_FusedBiasedQKVLoRA.backward(ctx, grad_q, grad_k, grad_v), None, None, None, None, None, None)


def _fused_biased_single_proj_lora_fwd_impl(
    x: torch.Tensor,
    w_base: torch.Tensor,
    b_base: torch.Tensor | None,
    a_w: torch.Tensor,
    b_w: torch.Tensor,
    scale: float,
):
    x_shape = x.shape
    x_2d = x.reshape(-1, x_shape[-1])
    if 0 in x_2d.stride():
        x_2d = x_2d.contiguous()
    a_param_dtype = a_w.dtype
    compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
    x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
    a_c = a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype)
    b_c = b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)
    h = F.linear(x_lora, a_c)
    out = F.linear(x_2d, w_base, b_base)
    if b_c.dtype == out.dtype:
        out.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
    else:
        out = out + (F.linear(h, b_c) * scale).to(out.dtype)
    return out.view(*x_shape[:-1], w_base.shape[0]), x_lora, h, a_c, b_c, x_shape, a_param_dtype, compute_dtype


class _FusedBiasedSingleProjLoRA(torch.autograd.Function):
    """Fused biased single linear + LoRA (``o_proj``) with in-place ``addmm_`` forward/backward epilogues."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        out, x_lora, h, a_c, b_c, x_shape, a_param_dtype, compute_dtype = _fused_biased_single_proj_lora_fwd_impl(
            x, w_base, b_base, a_w, b_w, scale
        )
        ctx.save_for_backward(x_lora, h, w_base, a_c, b_c)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_lora, h, w_base, a_c, b_c = ctx.saved_tensors
        compute_dtype = ctx.compute_dtype
        a_param_dtype = ctx.a_param_dtype
        scale = ctx.scale
        g_2d = grad_out.reshape(-1, w_base.shape[0])
        if 0 in g_2d.stride():
            g_2d = g_2d.contiguous()
        g_lora = g_2d if g_2d.dtype == compute_dtype else g_2d.to(compute_dtype)
        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[3]
        need_b = ctx.needs_input_grad[4]

        fp32_out = _supports_fp32_out_mm(g_lora.device, compute_dtype, a_param_dtype)
        zero_1 = _cached_zero_1(g_lora.device, g_lora.dtype) if scale != 1.0 else None
        zero_fp32 = _cached_zero_1(g_lora.device, torch.float32) if (scale != 1.0 and fp32_out) else None
        dh = None
        if need_x or need_a:
            dh = torch.mm(g_lora, b_c) if scale == 1.0 else torch.addmm(zero_1, g_lora, b_c, beta=0.0, alpha=scale)

        d_b = None
        if need_b:
            if fp32_out:
                if scale == 1.0:
                    d_b = torch.mm(g_lora.t(), h, out_dtype=torch.float32)
                else:
                    d_b = torch.addmm(zero_fp32, g_lora.t(), h, beta=0.0, alpha=scale, out_dtype=torch.float32)
            else:
                if scale == 1.0:
                    d_b = torch.mm(g_lora.t(), h)
                else:
                    d_b = torch.addmm(zero_1, g_lora.t(), h, beta=0.0, alpha=scale)
                if d_b.dtype != a_param_dtype:
                    d_b = d_b.to(a_param_dtype)

        d_a = None
        if need_a and dh is not None:
            if fp32_out:
                d_a = torch.mm(dh.t(), x_lora, out_dtype=torch.float32)
            else:
                d_a = torch.mm(dh.t(), x_lora)
                if d_a.dtype != a_param_dtype:
                    d_a = d_a.to(a_param_dtype)

        d_x = None
        if need_x:
            w_m = w_base if w_base.dtype == g_2d.dtype else w_base.to(g_2d.dtype)
            if dh is not None and g_2d.shape[0] >= 4096 and compute_dtype == g_2d.dtype == ctx.x_dtype:
                d_x = torch.mm(dh, a_c)
                d_x.addmm_(g_2d, w_m)
            else:
                d_x = torch.mm(g_2d, w_m)
                if dh is not None:
                    if compute_dtype == d_x.dtype:
                        d_x.addmm_(dh, a_c)
                    else:
                        d_x.add_(torch.mm(dh, a_c).to(d_x.dtype))
            if d_x.dtype != ctx.x_dtype:
                d_x = d_x.to(ctx.x_dtype)
            d_x = d_x.view(ctx.x_shape)

        return d_x, None, None, d_a, d_b, None


class _ReplayBiasedSingleProjLoRA(torch.autograd.Function):
    """Pass-2 zero-GEMM replay for :class:`_FusedBiasedSingleProjLoRA` reusing Pass-1 ``(h, out)``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scale: float,
        saved_h: torch.Tensor,
        saved_out: torch.Tensor,
    ) -> torch.Tensor:
        del b_base
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        if 0 in x_2d.stride():
            x_2d = x_2d.contiguous()
        a_param_dtype = a_w.dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        a_c = a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype)
        b_c = b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)
        h_d, out_d = saved_h.detach(), saved_out.detach()
        if x.is_cuda:
            stream = torch.cuda.current_stream(x.device)
            h_d.record_stream(stream)
            out_d.record_stream(stream)
        ctx.save_for_backward(x_lora, h_d, w_base, a_c, b_c)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        return out_d.view_as(out_d)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return (*_FusedBiasedSingleProjLoRA.backward(ctx, grad_out), None, None)


class _BiasedLinearDeferredBias(torch.autograd.Function):
    """Exact ``F.linear(x, weight, bias)`` forward whose ``d_bias`` reduction is deferred to the fused
    ``residual_add_rms_norm`` backward immediately downstream."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias_detached: torch.Tensor) -> torch.Tensor:
        save_x = ctx.needs_input_grad[1]
        if save_x:
            ctx.save_for_backward(x, weight)
        else:
            ctx.save_for_backward(weight)
        ctx.saved_x = save_x
        ctx.x_shape = x.shape
        ctx.x_numel = x.numel()
        ctx.x_dtype = x.dtype
        ctx.x_device = x.device
        with torch.amp.autocast(weight.device.type, enabled=False):
            bias_c = bias_detached if bias_detached.dtype == x.dtype else bias_detached.to(x.dtype)
            return F.linear(x, weight, bias_c)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        dx, dw = SkipFwdLinearZeroAlloc.backward(ctx, grad_output)
        return dx, dw, None


class _SkipFwdBiasedSingleProjLoRA(torch.autograd.Function):
    """Pass-2 zero-GEMM, zero-alloc skip for :class:`_FusedBiasedSingleProjLoRA` feeding a replayed
    ``post_attention_layernorm`` (reuses Pass-1 ``h`` for exact ``dA``/``dB``/``dx`` backward)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scale: float,
        saved_h: torch.Tensor,
    ) -> torch.Tensor:
        del b_base
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        if 0 in x_2d.stride():
            x_2d = x_2d.contiguous()
        a_param_dtype = a_w.dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        a_c = a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype)
        b_c = b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)
        h_d = saved_h.detach()
        if x.is_cuda:
            h_d.record_stream(torch.cuda.current_stream(x.device))
        ctx.save_for_backward(x_lora, h_d, w_base, a_c, b_c)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        return torch.empty((1,), dtype=x.dtype, device=x.device).expand(*x_shape[:-1], w_base.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return (*_FusedBiasedSingleProjLoRA.backward(ctx, grad_out), None)


def _dynamic_replay_margin(fallback_bytes: int, act_multiplier: int) -> int:
    """Scale replay reservation margin to remaining checkpointed layers so tail layers safely unlock Tier-2/3 replay."""
    mctx = getattr(_model_fwd_tls, "ctx", None)
    if mctx is None or mctx.rem_ckpt_after < 0 or mctx.layer_act_bytes <= 0:
        return fallback_bytes
    return min(fallback_bytes, mctx.rem_ckpt_after * act_multiplier * mctx.layer_act_bytes)


def _reserve_gpt_oss_gmm_replay(call_idx: int, device: torch.device, nbytes: int):
    """ROI-ordered Pass-1 MoE ``grouped_mm`` replay reservation protecting Tier-1 ``o_proj`` and Tier-2 QKV."""
    margin = (
        _dynamic_replay_margin(_GPT_OSS_GMM_DOWN_REPLAY_MARGIN_BYTES, 4)
        if call_idx == 1
        else _dynamic_replay_margin(_GPT_OSS_GMM_GATE_UP_REPLAY_MARGIN_BYTES, 6)
    )
    return reserve_recompute_replay_bytes(
        device, nbytes, reserve_margin_bytes=margin, max_cap_ratio=_GPT_OSS_REPLAY_CAP_RATIO
    )


def _o_proj_with_replay(module: nn.Module, attn_output: torch.Tensor, scope) -> torch.Tensor:
    """Run ``module.o_proj(attn_output)`` with Tier-1 (0 GiB margin) Pass-1->Pass-2 biased-linear or LoRA replay,
    zero-alloc skip when ``post_attention_layernorm`` replays, and deferred ``o_proj.bias`` backward fusion."""
    o_proj = module.o_proj
    pctx = getattr(_post_attn_tls, "ctx", None)
    if pctx is not None and pctx["attn"] is not module:
        pctx = None
    can_replay_scope = (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
    )
    if type(o_proj) is nn.Linear:
        plain_ok = is_plain_replay_biased_linear(o_proj, attn_output)
        if plain_ok:
            if (
                pctx is not None
                and pctx["post_pass2"]
                and torch.is_grad_enabled()
                and attn_output.shape[:-1] == pctx["lead_shape"]
                and o_proj.weight.shape[0] == pctx["out_features"]
                and attn_output.dtype == pctx["dtype"]
                and attn_output.device == pctx["device"]
            ):
                if pctx["defer_bias"] and o_proj.bias is not None and o_proj.bias.requires_grad:
                    pctx["deferred_bias"] = o_proj.bias
                return SkipFwdLinearZeroAlloc.apply(attn_output, o_proj.weight)
            if pctx is not None and pctx["post_pass1"]:
                return o_proj(attn_output)
            if can_replay_scope:
                slot = scope.slot(module, "gpt_oss_o_proj_replay")
                if not scope.is_recompute:
                    prev_o = slot.pop("o_proj", None)
                    if prev_o is not None and prev_o[-1] is not None:
                        prev_o[-1].release()
                    out = o_proj(attn_output)
                    if not torch.is_grad_enabled() and out.shape == (*attn_output.shape[:-1], o_proj.weight.shape[0]):
                        lease = reserve_recompute_replay_bytes(
                            attn_output.device,
                            out.nbytes,
                            reserve_margin_bytes=0,
                            max_cap_ratio=_GPT_OSS_REPLAY_CAP_RATIO,
                        )
                        if lease is not None:
                            slot["o_proj"] = (out.detach(), lease)
                    return out
                entry = slot.pop("o_proj", None)
                if entry is not None:
                    saved_out, lease = entry
                    lease.release()
                    needs_grad = (
                        attn_output.requires_grad
                        or o_proj.weight.requires_grad
                        or (o_proj.bias is not None and o_proj.bias.requires_grad)
                    )
                    if (
                        torch.is_grad_enabled()
                        and needs_grad
                        and saved_out.shape == (*attn_output.shape[:-1], o_proj.weight.shape[0])
                        and saved_out.dtype == attn_output.dtype
                        and saved_out.device == attn_output.device
                    ):
                        replay_bias = o_proj.bias
                        if (
                            pctx is not None
                            and pctx["defer_bias"]
                            and replay_bias is not None
                            and replay_bias.requires_grad
                            and attn_output.shape[:-1] == pctx["lead_shape"]
                            and o_proj.weight.shape[0] == pctx["out_features"]
                            and attn_output.dtype == pctx["dtype"]
                            and attn_output.device == pctx["device"]
                        ):
                            pctx["deferred_bias"] = replay_bias
                            replay_bias = None
                        return ReplayBiasedLinear.apply(attn_output, o_proj.weight, replay_bias, saved_out)
            if (
                pctx is not None
                and pctx["defer_bias"]
                and torch.is_grad_enabled()
                and o_proj.bias is not None
                and o_proj.bias.requires_grad
                and attn_output.shape[:-1] == pctx["lead_shape"]
                and o_proj.weight.shape[0] == pctx["out_features"]
                and attn_output.dtype == pctx["dtype"]
                and attn_output.device == pctx["device"]
            ):
                pctx["deferred_bias"] = o_proj.bias
                return _BiasedLinearDeferredBias.apply(attn_output, o_proj.weight, o_proj.bias.detach())
        return o_proj(attn_output)
    o_lora = _extract_fusable_lora_proj(o_proj, attn_output)
    if o_lora is not None:
        w_base, b_base, a_w, b_w, scale = o_lora
        if torch.is_grad_enabled():
            if can_replay_scope and scope.is_recompute:
                slot = scope.slot(module, "gpt_oss_o_proj_replay")
                if (
                    pctx is not None
                    and pctx["post_pass2"]
                    and attn_output.shape[:-1] == pctx["lead_shape"]
                    and w_base.shape[0] == pctx["out_features"]
                    and attn_output.dtype == pctx["dtype"]
                    and attn_output.device == pctx["device"]
                ):
                    entry_h = slot.pop("o_proj_lora_h", None)
                    if entry_h is not None:
                        saved_h, lease = entry_h
                        lease.release()
                        n_tokens = attn_output.numel() // attn_output.shape[-1]
                        compute_dtype = _resolve_lora_dtype(attn_output, a_w.dtype)
                        if (
                            saved_h.shape == (n_tokens, a_w.shape[0])
                            and saved_h.dtype == compute_dtype
                            and saved_h.device == attn_output.device
                        ):
                            return _SkipFwdBiasedSingleProjLoRA.apply(
                                attn_output, w_base, b_base, a_w, b_w, scale, saved_h
                            )
                entry = slot.pop("o_proj_lora", None)
                if entry is not None:
                    saved_out, saved_h, lease = entry
                    lease.release()
                    n_tokens = attn_output.numel() // attn_output.shape[-1]
                    compute_dtype = _resolve_lora_dtype(attn_output, a_w.dtype)
                    if (
                        saved_out.shape == (*attn_output.shape[:-1], w_base.shape[0])
                        and saved_out.dtype == attn_output.dtype
                        and saved_out.device == attn_output.device
                        and saved_h.shape == (n_tokens, a_w.shape[0])
                        and saved_h.dtype == compute_dtype
                        and saved_h.device == attn_output.device
                    ):
                        return _ReplayBiasedSingleProjLoRA.apply(
                            attn_output, w_base, b_base, a_w, b_w, scale, saved_h, saved_out
                        )
            return _FusedBiasedSingleProjLoRA.apply(attn_output, w_base, b_base, a_w, b_w, scale)
        out, _, h, *_ = _fused_biased_single_proj_lora_fwd_impl(attn_output, w_base, b_base, a_w, b_w, scale)
        if can_replay_scope and not scope.is_recompute:
            slot = scope.slot(module, "gpt_oss_o_proj_replay")
            if pctx is not None and pctx["post_pass1"]:
                prev_h = slot.pop("o_proj_lora_h", None)
                if prev_h is not None and prev_h[-1] is not None:
                    prev_h[-1].release()
                lease = reserve_recompute_replay_bytes(
                    attn_output.device,
                    h.nbytes,
                    reserve_margin_bytes=0,
                    max_cap_ratio=_GPT_OSS_REPLAY_CAP_RATIO,
                )
                if lease is not None:
                    slot["o_proj_lora_h"] = (h.detach(), lease)
            else:
                prev_lora = slot.pop("o_proj_lora", None)
                if prev_lora is not None and prev_lora[-1] is not None:
                    prev_lora[-1].release()
                lease = reserve_recompute_replay_bytes(
                    attn_output.device,
                    out.nbytes + h.nbytes,
                    reserve_margin_bytes=0,
                    max_cap_ratio=_GPT_OSS_REPLAY_CAP_RATIO,
                )
                if lease is not None:
                    slot["o_proj_lora"] = (out.detach(), h.detach(), lease)
        return out
    return o_proj(attn_output)


def _can_use_fused_qkv_weights(module: nn.Module, hidden_states: torch.Tensor) -> bool:
    if not hidden_states.is_cuda or hidden_states.numel() == 0:
        return False
    if torch.is_autocast_enabled(hidden_states.device.type) and hidden_states.dtype != torch.get_autocast_dtype(
        hidden_states.device.type
    ):
        return False
    q_proj, k_proj, v_proj = module.q_proj, module.k_proj, module.v_proj
    h_dtype, h_dev = hidden_states.dtype, hidden_states.device
    if (
        type(q_proj) is not nn.Linear
        or type(k_proj) is not nn.Linear
        or type(v_proj) is not nn.Linear
        or "forward" in vars(q_proj)
        or "forward" in vars(k_proj)
        or "forward" in vars(v_proj)
        or not (_has_no_hooks(q_proj) and _has_no_hooks(k_proj) and _has_no_hooks(v_proj))
        or q_proj.weight.dtype != h_dtype
        or k_proj.weight.dtype != h_dtype
        or v_proj.weight.dtype != h_dtype
        or q_proj.weight.device != h_dev
        or k_proj.weight.device != h_dev
        or v_proj.weight.device != h_dev
        or type(q_proj.weight.data) is not torch.Tensor
        or type(k_proj.weight.data) is not torch.Tensor
        or type(v_proj.weight.data) is not torch.Tensor
    ):
        return False
    bq, bk, bv = q_proj.bias, k_proj.bias, v_proj.bias
    if bq is None and bk is None and bv is None:
        return True
    return (
        bq is not None
        and bk is not None
        and bv is not None
        and bq.dtype == h_dtype
        and bk.dtype == h_dtype
        and bv.dtype == h_dtype
        and bq.device == h_dev
        and bk.device == h_dev
        and bv.device == h_dev
        and type(bq.data) is torch.Tensor
        and type(bk.data) is torch.Tensor
        and type(bv.data) is torch.Tensor
    )


def _has_zero_copy_qkv(module: nn.Module) -> bool:
    wq, wk, wv = module.q_proj.weight, module.k_proj.weight, module.v_proj.weight
    if not can_alias_cat_dim0(wq, wk, wv):
        return False
    bq, bk, bv = module.q_proj.bias, module.k_proj.bias, module.v_proj.bias
    return bq is None or can_alias_cat_dim0(bq, bk, bv)


def _can_use_fused_qkv(module: nn.Module, hidden_states: torch.Tensor) -> bool:
    return _can_use_fused_qkv_weights(module, hidden_states) and (
        hidden_states.numel() // hidden_states.shape[-1] >= _FUSED_QKV_MIN_ROWS or _has_zero_copy_qkv(module)
    )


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
        attn_impl = self.config._attn_implementation
        skip_sinks = getattr(self, SKIP_FLASH_SINKS_ATTR, False) and attn_impl in FLASH_SINK_ATTN_IMPLEMENTATIONS
        if skip_sinks:
            can_direct_sinks = True
        elif attn_impl in FLASH_SINK_ATTN_IMPLEMENTATIONS:
            sinks_param = getattr(self, "sinks", None)
            can_direct_sinks = (
                type(sinks_param) in (torch.Tensor, nn.Parameter)
                and not hasattr(sinks_param, "_local_tensor")
                and type(sinks_param.data) is torch.Tensor
                and not sinks_param.requires_grad
                and sinks_param.is_cuda
            )
        else:
            can_direct_sinks = False
        scope = active_recompute_scope()
        can_replay = (
            scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and uses_direct_flash_replay()
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and not (hidden_states.is_cuda and is_cuda_stream_capturing())
        )

        # Short-row fast path (T < 8192): collapse 3 nn.Linears + half-cos RoPE into 1 autograd node with fused d_bias
        # backward (proven +19% @1k / +4% @4k on H200); >=8k stays on _FusedStackedQKVLinear + 16-head/CTA RoPE.
        if (
            cache is None
            and can_direct_sinks
            and len(input_shape) == 2
            and input_shape[0] * input_shape[1] < _FUSED_QKV_MIN_ROWS
            and _can_use_fused_qkv_weights(self, hidden_states)
            and not _has_zero_copy_qkv(self)
        ):
            wq, wk, wv = self.q_proj.weight, self.k_proj.weight, self.v_proj.weight
            q_heads = wq.shape[0] // self.head_dim
            kv_heads = wk.shape[0] // self.head_dim
            if (
                wq.shape[0] == q_heads * self.head_dim
                and wk.shape[0] == kv_heads * self.head_dim
                and wv.shape[0] == kv_heads * self.head_dim
                and supports_packed_qkv_half_rope(hidden_states, cos, sin, q_heads, kv_heads, self.head_dim)
            ):
                direct = _resolve_direct_flash(
                    self,
                    attn_impl,
                    attention_mask,
                    input_shape[0],
                    input_shape[1],
                    hidden_states,
                    kwargs,
                    skip_sinks=skip_sinks,
                )
                if direct is not None:
                    flash_fn, call_kwargs, is_varlen = direct
                    bq, bk, bv = self.q_proj.bias, self.k_proj.bias, self.v_proj.bias
                    qkv_slot = scope.slot(self, "gpt_oss_qkv_rope_replay") if can_replay else None
                    replayed_qkv = False
                    if torch.is_grad_enabled():
                        in_norm_src = _consume_in_norm_src(self, hidden_states)
                        ns_args = in_norm_src if in_norm_src is not None else (None, None, None)
                        if qkv_slot is not None and scope.is_recompute:
                            entry = qkv_slot.pop("qkv", None)
                            if entry is not None:
                                sq, sk, sv, saved_hd, lease = entry
                                lease.release()
                                if (
                                    saved_hd == self.head_dim
                                    and sq.shape == (*input_shape, q_heads, self.head_dim)
                                    and sk.shape == (*input_shape, kv_heads, self.head_dim)
                                    and sv.shape == (*input_shape, kv_heads, self.head_dim)
                                    and sq.dtype == hidden_states.dtype
                                    and sq.device == hidden_states.device
                                ):
                                    query_states, key_states, value_states = _ReplayQKVLinearAndHalfRoPE.apply(
                                        hidden_states,
                                        wq,
                                        wk,
                                        wv,
                                        bq,
                                        bk,
                                        bv,
                                        cos,
                                        sin,
                                        self.head_dim,
                                        sq,
                                        sk,
                                        sv,
                                        *ns_args,
                                    )
                                    replayed_qkv = True
                        if not replayed_qkv:
                            query_states, key_states, value_states = _FusedQKVLinearAndHalfRoPE.apply(
                                hidden_states, wq, wk, wv, bq, bk, bv, cos, sin, self.head_dim, *ns_args
                            )
                    else:
                        q_bshd = F.linear(hidden_states, wq, bq).view(hidden_shape)
                        k_bshd = F.linear(hidden_states, wk, bk).view(hidden_shape)
                        value_states = F.linear(hidden_states, wv, bv).view(hidden_shape)
                        query_states, key_states = fused_rotary_pos_emb_half(
                            q_bshd, k_bshd, cos, sin, unsqueeze_dim=2, inplace=True
                        )
                        if qkv_slot is not None and not scope.is_recompute:
                            stash_bytes = query_states.nbytes + key_states.nbytes + value_states.nbytes
                            lease = reserve_recompute_replay_bytes(
                                hidden_states.device,
                                stash_bytes,
                                reserve_margin_bytes=_dynamic_replay_margin(_GPT_OSS_QKV_REPLAY_MARGIN_BYTES, 2),
                                max_cap_ratio=_GPT_OSS_REPLAY_CAP_RATIO,
                            )
                            if lease is not None:
                                qkv_slot["qkv"] = (
                                    query_states.detach(),
                                    key_states.detach(),
                                    value_states.detach(),
                                    self.head_dim,
                                    lease,
                                )
                    attn_output = _run_gpt_oss_direct_flash(
                        self,
                        attn_impl,
                        flash_fn,
                        call_kwargs,
                        is_varlen,
                        query_states,
                        key_states,
                        value_states,
                        input_shape,
                        scope,
                    )
                    return _o_proj_with_replay(self, attn_output, scope), None

        if _can_use_fused_qkv(self, hidden_states):
            wq, wk, wv = self.q_proj.weight, self.k_proj.weight, self.v_proj.weight
            bq, bk, bv = self.q_proj.bias, self.k_proj.bias, self.v_proj.bias
            stacked_slot = scope.slot(self, "gpt_oss_qkv_stacked_replay") if can_replay else None
            direct_long = None
            if cache is None and can_direct_sinks and len(input_shape) == 2:
                q_heads_l = wq.shape[0] // self.head_dim
                kv_heads_l = wk.shape[0] // self.head_dim
                if (
                    wq.shape[0] == q_heads_l * self.head_dim
                    and wk.shape[0] == kv_heads_l * self.head_dim
                    and wv.shape[0] == kv_heads_l * self.head_dim
                    and supports_packed_qkv_half_rope(hidden_states, cos, sin, q_heads_l, kv_heads_l, self.head_dim)
                ):
                    direct_long = _resolve_direct_flash(
                        self,
                        attn_impl,
                        attention_mask,
                        input_shape[0],
                        input_shape[1],
                        hidden_states,
                        kwargs,
                        skip_sinks=skip_sinks,
                    )
            if direct_long is not None:
                flash_fn, call_kwargs, is_varlen = direct_long
                replayed_post = False
                if torch.is_grad_enabled():
                    in_norm_src = _consume_in_norm_src(self, hidden_states)
                    ns_args = in_norm_src if in_norm_src is not None else (None, None, None)
                    if stacked_slot is not None and scope.is_recompute:
                        entry = stacked_slot.pop("qkv_post", None)
                        if entry is not None:
                            sq, sk, sv, saved_hd, lease = entry
                            lease.release()
                            if (
                                saved_hd == self.head_dim
                                and sq.shape == (*input_shape, q_heads_l, self.head_dim)
                                and sk.shape == (*input_shape, kv_heads_l, self.head_dim)
                                and sv.shape == (*input_shape, kv_heads_l, self.head_dim)
                                and sq.dtype == hidden_states.dtype
                                and sq.device == hidden_states.device
                            ):
                                query_states, key_states, value_states = _ReplayStackedQKVAndHalfRoPE.apply(
                                    hidden_states,
                                    wq,
                                    wk,
                                    wv,
                                    bq,
                                    bk,
                                    bv,
                                    cos,
                                    sin,
                                    self.head_dim,
                                    sq,
                                    sk,
                                    sv,
                                    *ns_args,
                                )
                                replayed_post = True
                    if not replayed_post:
                        query_states, key_states, value_states = _FusedStackedQKVAndHalfRoPE.apply(
                            hidden_states, wq, wk, wv, bq, bk, bv, cos, sin, self.head_dim, *ns_args
                        )
                else:
                    w_cat = try_alias_cat_dim0_no_grad(wq, wk, wv)
                    if w_cat is None:
                        w_cat = torch.cat((wq, wk, wv), dim=0)
                    if bq is not None:
                        b_cat = try_alias_cat_dim0_no_grad(bq, bk, bv)
                        if b_cat is None:
                            b_cat = torch.cat((bq, bk, bv), dim=0)
                    else:
                        b_cat = None
                    qkv = F.linear(hidden_states, w_cat, b_cat)
                    del w_cat, b_cat
                    dq, dk = wq.shape[0], wk.shape[0]
                    query_states, key_states, value_states = fused_rotary_qkv_half_fwd(
                        qkv, cos, sin, dq, dk, self.head_dim
                    )
                    del qkv
                    if stacked_slot is not None and not scope.is_recompute:
                        for stale_k in ("qkv_post", "qkv"):
                            prev_s = stacked_slot.pop(stale_k, None)
                            if prev_s is not None and prev_s[-1] is not None:
                                prev_s[-1].release()
                        stash_bytes = query_states.nbytes + key_states.nbytes + value_states.nbytes
                        lease = reserve_recompute_replay_bytes(
                            hidden_states.device,
                            stash_bytes,
                            reserve_margin_bytes=_dynamic_replay_margin(_GPT_OSS_QKV_REPLAY_MARGIN_BYTES, 2),
                            max_cap_ratio=_GPT_OSS_REPLAY_CAP_RATIO,
                        )
                        if lease is not None:
                            stacked_slot["qkv_post"] = (
                                query_states.detach(),
                                key_states.detach(),
                                value_states.detach(),
                                self.head_dim,
                                lease,
                            )
                attn_output = _run_gpt_oss_direct_flash(
                    self,
                    attn_impl,
                    flash_fn,
                    call_kwargs,
                    is_varlen,
                    query_states,
                    key_states,
                    value_states,
                    input_shape,
                    scope,
                )
                return _o_proj_with_replay(self, attn_output, scope), None
            if torch.is_grad_enabled():
                in_norm_src = _consume_in_norm_src(self, hidden_states)
                ns_args = in_norm_src if in_norm_src is not None else (None, None, None)
                replayed_stacked = False
                if stacked_slot is not None and scope.is_recompute:
                    entry = stacked_slot.pop("qkv", None)
                    if entry is not None:
                        saved_qkv, lease = entry
                        lease.release()
                        dq, dk, dv = wq.shape[0], wk.shape[0], wv.shape[0]
                        if (
                            saved_qkv.shape == (*input_shape, dq + dk + dv)
                            and saved_qkv.dtype == hidden_states.dtype
                            and saved_qkv.device == hidden_states.device
                        ):
                            sq = saved_qkv[..., :dq]
                            sk = saved_qkv[..., dq : dq + dk]
                            sv = saved_qkv[..., dq + dk :].contiguous()
                            q_raw, k_raw, v_raw = _ReplayStackedQKVLinear.apply(
                                hidden_states, wq, wk, wv, bq, bk, bv, sq, sk, sv, *ns_args
                            )
                            replayed_stacked = True
                if not replayed_stacked:
                    q_raw, k_raw, v_raw = _FusedStackedQKVLinear.apply(hidden_states, wq, wk, wv, bq, bk, bv, *ns_args)
            else:
                w_cat = try_alias_cat_dim0_no_grad(wq, wk, wv)
                if w_cat is None:
                    w_cat = torch.cat((wq, wk, wv), dim=0)
                b_cat = None
                if bq is not None:
                    b_cat = try_alias_cat_dim0_no_grad(bq, bk, bv)
                    if b_cat is None:
                        b_cat = torch.cat((bq, bk, bv), dim=0)
                qkv = F.linear(hidden_states, w_cat, b_cat)
                dq, dk = wq.shape[0], wk.shape[0]
                q_raw, k_raw, v_raw = qkv[..., :dq], qkv[..., dq : dq + dk], qkv[..., dq + dk :].contiguous()
                if stacked_slot is not None and not scope.is_recompute:
                    for stale_k in ("qkv_post", "qkv"):
                        prev_s = stacked_slot.pop(stale_k, None)
                        if prev_s is not None and prev_s[-1] is not None:
                            prev_s[-1].release()
                    lease = reserve_recompute_replay_bytes(
                        hidden_states.device,
                        qkv.nbytes,
                        reserve_margin_bytes=_GPT_OSS_QKV_REPLAY_MARGIN_BYTES,
                        max_cap_ratio=_GPT_OSS_REPLAY_CAP_RATIO,
                    )
                    if lease is not None:
                        stacked_slot["qkv"] = (qkv.detach(), lease)
        else:
            qkv_lora = _extract_qkv_lora_args(self, hidden_states)
            if qkv_lora is not None:
                wq, wk, wv, bq, bk, bv, qa, ka, va, qb, kb, vb, scales = qkv_lora
                lora_slot = scope.slot(self, "gpt_oss_qkv_lora_replay") if can_replay else None
                compute_dtype = _resolve_lora_dtype(hidden_states, qa.dtype)
                lora_weight_sig = (
                    compute_dtype,
                    tuple((p.shape, p.dtype, p.device, p._version) for p in (qa, ka, va, qb, kb, vb)),
                )
                if torch.is_grad_enabled():
                    in_norm_src = (
                        _consume_in_norm_src(self, hidden_states) if compute_dtype == hidden_states.dtype else None
                    )
                    ns_args = in_norm_src if in_norm_src is not None else (None, None, None)
                    replayed_lora = False
                    if lora_slot is not None and scope.is_recompute:
                        entry = lora_slot.pop("qkv_lora", None)
                        if entry is not None:
                            sq, sk, sv, sh, saved_a_cat, saved_b_cast, saved_sig, lease = entry
                            lease.release()
                            n_tokens = hidden_states.numel() // hidden_states.shape[-1]
                            if (
                                saved_sig == lora_weight_sig
                                and sq.shape == (*input_shape, wq.shape[0])
                                and sk.shape == (*input_shape, wk.shape[0])
                                and sv.shape == (*input_shape, wv.shape[0])
                                and sq.dtype == hidden_states.dtype
                                and sq.device == hidden_states.device
                                and sh.shape == (n_tokens, qa.shape[0] + ka.shape[0] + va.shape[0])
                                and sh.dtype == compute_dtype
                                and sh.device == hidden_states.device
                            ):
                                q_raw, k_raw, v_raw = _ReplayBiasedQKVLoRA.apply(
                                    hidden_states,
                                    wq,
                                    wk,
                                    wv,
                                    bq,
                                    bk,
                                    bv,
                                    qa,
                                    ka,
                                    va,
                                    qb,
                                    kb,
                                    vb,
                                    scales,
                                    sh,
                                    sq,
                                    sk,
                                    sv,
                                    saved_a_cat,
                                    saved_b_cast,
                                    *ns_args,
                                )
                                replayed_lora = True
                    if not replayed_lora:
                        q_raw, k_raw, v_raw = _FusedBiasedQKVLoRA.apply(
                            hidden_states, wq, wk, wv, bq, bk, bv, qa, ka, va, qb, kb, vb, scales, *ns_args
                        )
                else:
                    (q_raw, k_raw, v_raw), _, h_all, a_cat, b_cast, *_ = _fused_biased_qkv_lora_fwd_impl(
                        hidden_states, wq, wk, wv, bq, bk, bv, qa, ka, va, qb, kb, vb, scales
                    )
                    if lora_slot is not None and not scope.is_recompute:
                        prev_l = lora_slot.pop("qkv_lora", None)
                        if prev_l is not None and prev_l[-1] is not None:
                            prev_l[-1].release()
                        stashed_b_cast = tuple(
                            b_t.detach() if raw_b.dtype != compute_dtype else None
                            for raw_b, b_t in zip((qb, kb, vb), b_cast, strict=True)
                        )
                        stash_bytes = (
                            q_raw.nbytes
                            + k_raw.nbytes
                            + v_raw.nbytes
                            + h_all.nbytes
                            + a_cat.nbytes
                            + sum(b_t.nbytes for b_t in stashed_b_cast if b_t is not None)
                        )
                        lease = reserve_recompute_replay_bytes(
                            hidden_states.device,
                            stash_bytes,
                            reserve_margin_bytes=_GPT_OSS_QKV_REPLAY_MARGIN_BYTES,
                            max_cap_ratio=_GPT_OSS_REPLAY_CAP_RATIO,
                        )
                        if lease is not None:
                            lora_slot["qkv_lora"] = (
                                q_raw.detach(),
                                k_raw.detach(),
                                v_raw.detach(),
                                h_all.detach(),
                                a_cat.detach(),
                                stashed_b_cast,
                                lora_weight_sig,
                                lease,
                            )
            else:
                q_raw = self.q_proj(hidden_states)
                k_raw = self.k_proj(hidden_states)
                v_raw = self.v_proj(hidden_states)

        q_bshd = q_raw.view(hidden_shape)
        k_bshd = k_raw.view(hidden_shape)
        value_states = v_raw.view(hidden_shape)

        if cache is None and can_direct_sinks and len(input_shape) == 2:
            direct = _resolve_direct_flash(
                self,
                attn_impl,
                attention_mask,
                input_shape[0],
                input_shape[1],
                q_bshd,
                kwargs,
                skip_sinks=skip_sinks,
            )
            if direct is not None:
                flash_fn, call_kwargs, is_varlen = direct
                if supports_fused_rotary_pair(q_bshd, k_bshd, cos, sin, 2, half_cos=True):
                    query_states, key_states = fused_rotary_pos_emb_half(q_bshd, k_bshd, cos, sin, unsqueeze_dim=2)
                else:
                    query_states, key_states = gpt_oss_modeling.apply_rotary_pos_emb(
                        q_bshd.transpose(1, 2), k_bshd.transpose(1, 2), cos, sin
                    )
                    query_states = query_states.transpose(1, 2)
                    key_states = key_states.transpose(1, 2)
                attn_output = _run_gpt_oss_direct_flash(
                    self,
                    attn_impl,
                    flash_fn,
                    call_kwargs,
                    is_varlen,
                    query_states,
                    key_states,
                    value_states,
                    input_shape,
                    scope,
                )
                return _o_proj_with_replay(self, attn_output, scope), None

        q_bhsd = q_bshd.transpose(1, 2)
        k_bhsd = k_bshd.transpose(1, 2)
        if supports_fused_rotary_pair(q_bhsd, k_bhsd, cos, sin, 1, half_cos=True):
            query_states, key_states = fused_rotary_pos_emb_half(q_bhsd, k_bhsd, cos, sin, unsqueeze_dim=1)
        else:
            query_states, key_states = gpt_oss_modeling.apply_rotary_pos_emb(q_bhsd, k_bhsd, cos, sin)
        value_states = value_states.transpose(1, 2)
        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface = gpt_oss_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            attn_impl, gpt_oss_modeling.eager_attention_forward
        )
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
        attn_output = _o_proj_with_replay(self, attn_output, scope)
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


@functools.cache
def _device_total_memory(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).total_memory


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
        allocated, reserved, _, _ = read_cuda_memory_watermarks(dev_idx, need_peak_alloc=False)
    except RuntimeError:
        return 0
    alloc_budget = total_mem - allocated - _INTER_LAYER_CHAIN_MIN_FREE_BYTES
    if alloc_budget < layer_bytes:
        return 0
    prev_peak = getattr(model, _CHAIN_PEAK_BYTES_ATTR, 0)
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


_GPT_OSS_MIN_RES_NORM_BYTES = 4 * 1024 * 1024


def _can_fuse_gpt_oss_norm(norm: nn.Module, residual: torch.Tensor, delta: torch.Tensor) -> bool:
    if not isinstance(norm, (_UPSTREAM_GPT_OSS_RMS_NORM_CLS, gpt_oss_modeling.GptOssRMSNorm)):
        return False
    if not _has_no_hooks(norm) or residual.dtype != delta.dtype or residual.shape != delta.shape:
        return False
    return supports_residual_add_rms_norm(
        residual, getattr(norm, "weight", None), casting_mode="gemma", min_bytes=_GPT_OSS_MIN_RES_NORM_BYTES
    )


def patch_gpt_oss_decoder_layer() -> None:
    """Fuse ``residual + attn_out`` with ``post_attention_layernorm`` and (when chained by ``GptOssModel``)
    ``prev_residual + prev_mlp_out`` with ``input_layernorm`` in ``GptOssDecoderLayer`` on CUDA."""
    layer_cls = gpt_oss_modeling.GptOssDecoderLayer
    if getattr(layer_cls.forward, "_halo_residual_norm", False):
        return
    original_forward = layer_cls.forward
    verify_upstream_parameters(original_forward, _DECODER_LAYER_PARAMS, "patch_gpt_oss_decoder_layer")

    def _forward_impl(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_mlp_out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        defer_residual_add = kwargs.pop("_defer_residual_add", False)
        mctx = getattr(_model_fwd_tls, "ctx", None)
        res_norm_on = mctx.res_norm_on if mctx is not None else uses_gptoss_residual_norm()
        if not res_norm_on:
            if prev_mlp_out is not None:
                hidden_states = hidden_states + prev_mlp_out
            elif isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0] + hidden_states[1]
            return original_forward(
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
            prev_residual, prev_delta = hidden_states, prev_mlp_out
        elif isinstance(hidden_states, tuple):
            prev_residual, prev_delta = hidden_states
        else:
            prev_residual = prev_delta = None
        scope = active_recompute_scope()
        can_in_rstd_replay = (
            cache is None
            and not use_cache
            and scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and uses_direct_flash_replay()
            and has_only_chaining_safe_hooks(self)
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and not torch.is_anomaly_enabled()
        )
        in_norm = self.input_layernorm
        in_eps = getattr(in_norm, "variance_epsilon", getattr(in_norm, "eps", 1e-6))
        in_rstd_live: torch.Tensor | None = None
        in_res_ok = False
        if prev_delta is not None:
            if _can_fuse_gpt_oss_norm(in_norm, prev_residual, prev_delta):
                in_slot = scope.slot(self, "gpt_oss_in_norm_rstd") if can_in_rstd_replay else None
                in_n_tokens = prev_residual.numel() // prev_residual.shape[-1] if prev_residual.shape[-1] > 0 else 0
                if (
                    in_slot is not None
                    and not scope.is_recompute
                    and not torch.is_grad_enabled()
                    and not (prev_residual.is_cuda and is_cuda_stream_capturing())
                ):
                    residual, hidden_states, in_rstd = residual_add_rms_norm_with_rstd(
                        prev_residual, prev_delta, in_norm.weight, in_eps, casting_mode="gemma"
                    )
                    in_slot["rstd"] = (
                        in_rstd.detach(),
                        prev_residual.shape,
                        prev_residual.dtype,
                        prev_residual.device,
                    )
                elif in_slot is not None and scope.is_recompute and torch.is_grad_enabled():
                    saved_in = in_slot.pop("rstd", None)
                    if (
                        saved_in is not None
                        and saved_in[1] == prev_residual.shape
                        and saved_in[2] == prev_residual.dtype
                        and saved_in[3] == prev_residual.device
                        and saved_in[0].shape == (in_n_tokens,)
                        and saved_in[0].dtype == torch.float32
                        and (prev_residual.requires_grad or prev_delta.requires_grad or in_norm.weight.requires_grad)
                    ):
                        residual, hidden_states = replay_residual_add_rms_norm_from_rstd(
                            prev_residual, prev_delta, in_norm.weight, saved_in[0], casting_mode="gemma"
                        )
                        in_rstd_live = saved_in[0]
                        in_res_ok = True
                    else:
                        in_rstd_box: dict[str, torch.Tensor] = {}
                        residual, hidden_states = residual_add_rms_norm(
                            prev_residual,
                            prev_delta,
                            in_norm.weight,
                            in_eps,
                            casting_mode="gemma",
                            rstd_slot=in_rstd_box,
                        )
                        in_rstd_live = in_rstd_box.get("rstd")
                        in_res_ok = True
                else:
                    in_rstd_box = {} if torch.is_grad_enabled() else None
                    residual, hidden_states = residual_add_rms_norm(
                        prev_residual,
                        prev_delta,
                        in_norm.weight,
                        in_eps,
                        casting_mode="gemma",
                        rstd_slot=in_rstd_box,
                    )
                    in_rstd_live = in_rstd_box.get("rstd") if in_rstd_box is not None else None
                    in_res_ok = True
            else:
                residual = prev_residual + prev_delta
                hidden_states = in_norm(residual)
        else:
            in_w = getattr(in_norm, "weight", None)
            can_in_plain_fuse = (
                isinstance(in_norm, (_UPSTREAM_GPT_OSS_RMS_NORM_CLS, gpt_oss_modeling.GptOssRMSNorm))
                and _has_no_hooks(in_norm)
                and "forward" not in vars(in_norm)
                and in_w is not None
                and hidden_states.ndim >= 1
                and in_w.ndim == 1
                and in_w.shape[0] == hidden_states.shape[-1]
                and supports_fused_rms_norm(hidden_states, in_w)
                and not torch.compiler.is_compiling()
                and not torch.is_inference_mode_enabled()
                and not torch.is_anomaly_enabled()
            )
            if can_in_plain_fuse:
                in_slot = scope.slot(self, "gpt_oss_in_norm_rstd") if can_in_rstd_replay else None
                in_n_tokens = hidden_states.numel() // hidden_states.shape[-1] if hidden_states.shape[-1] > 0 else 0
                if (
                    in_slot is not None
                    and not scope.is_recompute
                    and not torch.is_grad_enabled()
                    and not (hidden_states.is_cuda and is_cuda_stream_capturing())
                ):
                    residual = hidden_states
                    hidden_states, in_rstd = fused_rms_norm_with_rstd(
                        hidden_states, in_w, in_eps, casting_mode="gemma"
                    )
                    in_slot["rstd"] = (in_rstd.detach(), residual.shape, residual.dtype, residual.device)
                elif in_slot is not None and scope.is_recompute and torch.is_grad_enabled():
                    saved_in = in_slot.pop("rstd", None)
                    if (
                        saved_in is not None
                        and saved_in[1] == hidden_states.shape
                        and saved_in[2] == hidden_states.dtype
                        and saved_in[3] == hidden_states.device
                        and saved_in[0].shape == (in_n_tokens,)
                        and saved_in[0].dtype == torch.float32
                        and (hidden_states.requires_grad or in_w.requires_grad)
                    ):
                        hidden_states, residual = replay_fused_rms_norm_with_residual(
                            hidden_states, in_w, saved_in[0], casting_mode="gemma"
                        )
                        in_rstd_live = saved_in[0]
                        in_res_ok = residual.is_contiguous()
                    else:
                        in_rstd_box = {}
                        hidden_states, residual = fused_rms_norm_with_residual(
                            hidden_states, in_w, in_eps, casting_mode="gemma", rstd_slot=in_rstd_box
                        )
                        in_rstd_live = in_rstd_box.get("rstd")
                        in_res_ok = residual.is_contiguous()
                else:
                    in_rstd_box = {} if torch.is_grad_enabled() else None
                    hidden_states, residual = fused_rms_norm_with_residual(
                        hidden_states, in_w, in_eps, casting_mode="gemma", rstd_slot=in_rstd_box
                    )
                    in_rstd_live = in_rstd_box.get("rstd") if in_rstd_box is not None else None
                    in_res_ok = residual.is_contiguous()
            else:
                residual = hidden_states
                hidden_states = in_norm(hidden_states)
        post_norm = self.post_attention_layernorm
        n_tokens_layer = residual.numel() // residual.shape[-1] if residual.ndim >= 2 and residual.shape[-1] > 0 else 0
        o_proj_mod = getattr(self.self_attn, "o_proj", None)
        is_compiling = mctx.is_compiling if mctx is not None else torch.compiler.is_compiling()
        is_inference = mctx.is_inference if mctx is not None else torch.is_inference_mode_enabled()
        is_anomaly = mctx.is_anomaly if mctx is not None else torch.is_anomaly_enabled()
        layer_hooks_safe = True if (mctx is not None and mctx.layer_hooks_safe) else has_only_chaining_safe_hooks(self)
        post_norm_fusable = _can_fuse_gpt_oss_norm(post_norm, residual, residual)
        can_post_norm_fuse = (
            cache is None
            and not use_cache
            and post_norm_fusable
            and layer_hooks_safe
            and _has_no_hooks(self.self_attn)
            and not is_compiling
            and not is_inference
            and not is_anomaly
        )
        can_replay_post_norm = (
            can_post_norm_fuse
            and scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and uses_direct_flash_replay()
            and o_proj_mod is not None
            and (
                (
                    is_plain_replay_biased_linear(o_proj_mod, residual)
                    and o_proj_mod.weight.shape[0] == residual.shape[-1]
                )
                or (
                    _extract_fusable_lora_proj(o_proj_mod, residual) is not None
                    and getattr(getattr(o_proj_mod, "base_layer", None), "weight", None) is not None
                    and o_proj_mod.base_layer.weight.shape[0] == residual.shape[-1]
                )
            )
            and (not residual.is_cuda or not is_cuda_stream_capturing())
        )
        post_slot = scope.slot(self, "gpt_oss_post_attn_replay") if can_replay_post_norm else None
        post_pass1 = post_slot is not None and not scope.is_recompute and not torch.is_grad_enabled()
        saved_post_res: torch.Tensor | None = None
        saved_post_rstd: torch.Tensor | None = None
        if post_slot is not None and scope.is_recompute and torch.is_grad_enabled():
            saved_post_entry = post_slot.pop("post_attn_res_norm", None)
            if saved_post_entry is not None:
                cand_res, cand_rstd, post_lease = saved_post_entry
                if post_lease is not None:
                    post_lease.release()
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
                        or post_norm.weight.requires_grad
                        or any(p.requires_grad for p in o_proj_mod.parameters())
                    )
                ):
                    saved_post_res = cand_res
                    saved_post_rstd = cand_rstd
        attn_sub_ckpt = is_subblock_checkpointed(self, "attn")
        pctx = None
        if can_post_norm_fuse and not attn_sub_ckpt:
            pctx = {
                "attn": self.self_attn,
                "defer_bias": torch.is_grad_enabled(),
                "post_pass1": post_pass1,
                "post_pass2": saved_post_res is not None,
                "lead_shape": residual.shape[:-1],
                "out_features": residual.shape[-1],
                "dtype": residual.dtype,
                "device": residual.device,
                "deferred_bias": None,
            }
        in_w_live = getattr(in_norm, "weight", None)
        ictx = None
        if (
            not attn_sub_ckpt
            and torch.is_grad_enabled()
            and in_rstd_live is not None
            and in_res_ok
            and in_w_live is not None
            and in_w_live.is_contiguous()
            and supports_fused_rms_norm(residual, in_w_live)
            and _has_no_hooks(in_norm)
            and _has_no_hooks(self.self_attn)
            and not is_compiling
            and not is_inference
            and not is_anomaly
            and not (residual.is_cuda and is_cuda_stream_capturing())
            and cache is None
            and not use_cache
        ):
            ictx = {
                "attn": self.self_attn,
                "norm_ptr": hidden_states.data_ptr(),
                "norm_ver": hidden_states._version,
                "norm_shape": hidden_states.shape,
                "norm_dtype": hidden_states.dtype,
                "res_x": residual.detach(),
                "w": in_w_live,
                "rstd": in_rstd_live.detach(),
            }
        prev_pctx = getattr(_post_attn_tls, "ctx", None)
        prev_ictx = getattr(_in_norm_tls, "ctx", None)
        _post_attn_tls.ctx = pctx
        _in_norm_tls.ctx = ictx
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
            _post_attn_tls.ctx = prev_pctx
            _in_norm_tls.ctx = prev_ictx
        deferred_bias = pctx["deferred_bias"] if pctx is not None else None
        bias_ok = (
            deferred_bias is not None
            and deferred_bias.ndim == 1
            and deferred_bias.shape[0] == hidden_states.shape[-1]
            and deferred_bias.device == hidden_states.device
        )
        if deferred_bias is not None and not bias_ok:
            hidden_states = hidden_states + (deferred_bias - deferred_bias.detach())
        post_norm_ok = (
            post_norm_fusable
            and type(hidden_states) is torch.Tensor
            and hidden_states.shape == residual.shape
            and hidden_states.dtype == residual.dtype
            and hidden_states.device == residual.device
        ) or _can_fuse_gpt_oss_norm(post_norm, residual, hidden_states)
        post_rstd_live: torch.Tensor | None = None
        if saved_post_res is not None and post_norm_ok:
            residual, hidden_states = replay_residual_add_rms_norm(
                residual,
                hidden_states,
                post_norm.weight,
                saved_post_res,
                saved_post_rstd,
                casting_mode="gemma",
                delta_bias=deferred_bias if bias_ok else None,
            )
            post_rstd_live = saved_post_rstd
        elif post_pass1 and post_norm_ok:
            prev_post = post_slot.pop("post_attn_res_norm", None)
            if prev_post is not None and prev_post[-1] is not None:
                prev_post[-1].release()
            eps = getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-6))
            residual, hidden_states, post_rstd = residual_add_rms_norm_with_rstd(
                residual, hidden_states, post_norm.weight, eps, casting_mode="gemma"
            )
            post_lease = reserve_recompute_replay_bytes(
                residual.device,
                residual.nbytes + post_rstd.nbytes,
                reserve_margin_bytes=0,
                max_cap_ratio=_GPT_OSS_REPLAY_CAP_RATIO,
            )
            if post_lease is not None:
                post_slot["post_attn_res_norm"] = (residual.detach(), post_rstd.detach(), post_lease)
            else:
                stale_h = scope.slot(self.self_attn, "gpt_oss_o_proj_replay").pop("o_proj_lora_h", None)
                if stale_h is not None:
                    stale_h[1].release()
        elif post_norm_ok:
            if post_pass1 and scope is not None:
                stale_h = scope.slot(self.self_attn, "gpt_oss_o_proj_replay").pop("o_proj_lora_h", None)
                if stale_h is not None:
                    stale_h[1].release()
            eps = getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-6))
            post_rstd_box: dict[str, torch.Tensor] | None = {} if torch.is_grad_enabled() else None
            if bias_ok:
                residual, hidden_states = residual_add_rms_norm(
                    residual,
                    hidden_states,
                    post_norm.weight,
                    eps,
                    casting_mode="gemma",
                    delta_bias=deferred_bias,
                    rstd_slot=post_rstd_box,
                )
            else:
                residual, hidden_states = residual_add_rms_norm(
                    residual,
                    hidden_states,
                    post_norm.weight,
                    eps,
                    casting_mode="gemma",
                    rstd_slot=post_rstd_box,
                )
            post_rstd_live = post_rstd_box.get("rstd") if post_rstd_box is not None else None
        else:
            if post_pass1 and scope is not None:
                stale_h = scope.slot(self.self_attn, "gpt_oss_o_proj_replay").pop("o_proj_lora_h", None)
                if stale_h is not None:
                    stale_h[1].release()
            if bias_ok:
                hidden_states = hidden_states + (deferred_bias - deferred_bias.detach())
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = post_norm(hidden_states)
        router_mod = getattr(self.mlp, "router", None)
        post_w_live = getattr(post_norm, "weight", None)
        rctx = None
        if (
            not is_subblock_checkpointed(self, "mlp")
            and torch.is_grad_enabled()
            and post_rstd_live is not None
            and residual.is_contiguous()
            and post_w_live is not None
            and post_w_live.is_contiguous()
            and supports_fused_rms_norm(residual, post_w_live)
            and _has_no_hooks(post_norm)
            and _has_no_hooks(self.mlp)
            and isinstance(router_mod, gpt_oss_modeling.GptOssTopKRouter)
            and _has_no_hooks(router_mod)
            and not is_compiling
            and not is_inference
            and not is_anomaly
            and not (residual.is_cuda and is_cuda_stream_capturing())
        ):
            rctx = {
                "router": router_mod,
                "norm_ptr": hidden_states.data_ptr(),
                "norm_ver": hidden_states._version,
                "norm_dtype": hidden_states.dtype,
                "norm_grad_fn": hidden_states.grad_fn,
                "n_tokens": hidden_states.numel() // hidden_states.shape[-1],
                "hidden": hidden_states.shape[-1],
                "res_x": residual.detach(),
                "w": post_w_live,
                "rstd": post_rstd_live.detach(),
            }
        prev_rctx = getattr(_post_norm_tls, "ctx", None)
        _post_norm_tls.ctx = rctx
        try:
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
                and not (hidden_states.is_cuda and is_cuda_stream_capturing())
            ):
                with grouped_mm_output_replay(
                    scope.slot(self, "gpt_oss_gmm_replay"),
                    is_recompute=scope.is_recompute,
                    call_reserve_fn=_reserve_gpt_oss_gmm_replay,
                ):
                    hidden_states, _ = self.mlp(hidden_states)
            else:
                hidden_states, _ = self.mlp(hidden_states)
        finally:
            _post_norm_tls.ctx = prev_rctx
        if defer_residual_add:
            return (residual, hidden_states)
        if not getattr(self, "gradient_checkpointing", False):
            return residual + hidden_states
        skip_terminal = (
            scope is not None
            and scope.is_recompute
            and scope.is_reentrant
            and self.training
            and torch.is_grad_enabled()
            and getattr(getattr(self, "_gradient_checkpointing_func", None), "_ep_scoped", False)
            and cache is None
            and not use_cache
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
        return add_or_skip_recompute(residual, hidden_states, skip_terminal=skip_terminal)

    @takes_legacy_cache_names
    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_mlp_out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if getattr(_model_fwd_tls, "ctx", None) is not None:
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
        h_cuda = hidden_states[0].is_cuda if isinstance(hidden_states, tuple) else hidden_states.is_cuda
        cap_owned = begin_cuda_capture_scope(h_cuda)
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

    forward._halo_residual_norm = True
    patch_layer_forward(layer_cls, forward)
    if is_global_main_process():
        logger.info("Patched GptOssDecoderLayer.forward to fuse residual add + Gemma RMSNorm on CUDA")


def _resolve_synthesized_rotary(
    model: nn.Module, inputs_embeds: torch.Tensor
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Return ``(position_ids, (cos, sin))`` for ``position_ids=None, cache=None``, caching the last
    ``(seq_len, device, dtype)`` entry when ``rotary_emb`` is an unhooked ``GptOssRotaryEmbedding``."""
    seq_len = inputs_embeds.shape[1]
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype
    rotary_emb = model.rotary_emb
    inv_freq = getattr(rotary_emb, "inv_freq", None)
    can_cache = (
        not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and type(rotary_emb) is gpt_oss_modeling.GptOssRotaryEmbedding
        and "forward" not in vars(rotary_emb)
        and getattr(rotary_emb, "rope_type", "default") != "dynamic"
        and _has_no_hooks(rotary_emb)
        and not nn.modules.module._global_forward_hooks
        and not nn.modules.module._global_forward_pre_hooks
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
            _, cached_rotary, cached_inv, pos_ids, pos_ver, cos, cos_ver, sin, sin_ver = cached
            if (
                cached_rotary is rotary_emb
                and cached_inv is inv_freq
                and pos_ids._version == pos_ver
                and cos._version == cos_ver
                and sin._version == sin_ver
            ):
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
            (key, rotary_emb, inv_freq, position_ids, position_ids._version, cos, cos._version, sin, sin._version),
        )
    return position_ids, position_embeddings


def patch_gpt_oss_model() -> None:
    """Bypass causal mask construction on all-ones FlashAttention masks and chain inter-layer ``(residual, mlp_out)``
    tuples into the next layer's ``input_layernorm`` and final ``self.norm`` on CUDA."""
    model_cls = gpt_oss_modeling.GptOssModel
    if getattr(model_cls.forward, "_halo_gpt_oss_model", False):
        return
    original_forward = model_cls.forward
    verify_upstream_parameters(original_forward, _MODEL_PARAMS, "patch_gpt_oss_model")
    unwrapped_original = inspect.unwrap(original_forward)

    @gpt_oss_modeling.merge_with_config_defaults
    @gpt_oss_modeling.capture_outputs
    @takes_legacy_cache_names
    @functools.wraps(unwrapped_original)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if use_cache and cache is None:
            cache = gpt_oss_modeling.DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        synthesized_rotary = None
        if position_ids is None:
            if cache is None:
                position_ids, synthesized_rotary = _resolve_synthesized_rotary(self, inputs_embeds)
            else:
                past_seen_tokens = cache.get_seq_length()
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
                position_ids = position_ids.unsqueeze(0)
                mark_unpacked_position_ids(position_ids)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            attn_impl = self.config._attn_implementation
            if (
                cache is None
                and attn_impl in _DIRECT_FLASH_IMPLS
                and (attention_mask is None or is_memoized_all_ones_mask(attention_mask))
            ):
                causal_mask_mapping = {"full_attention": None, "sliding_attention": None}
            else:
                mask_kwargs = {
                    "config": self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": cache,
                }
                causal_mask_mapping = {
                    "full_attention": gpt_oss_modeling.create_causal_mask(**mask_kwargs),
                    "sliding_attention": gpt_oss_modeling.create_sliding_window_causal_mask(**mask_kwargs),
                }

        hidden_states = inputs_embeds
        position_embeddings = (
            synthesized_rotary if synthesized_rotary is not None else self.rotary_emb(hidden_states, position_ids)
        )

        num_layers = len(self.layers)
        # Probe eligibility on a zero-copy 1-D view of hidden_states so FSDP2-sharded layer weights (unsharded only
        # inside each layer's pre-forward hook) do not falsely disable inter-layer chaining.
        norm_probe = (
            hidden_states.reshape(-1, hidden_states.shape[-1])[0]
            if hidden_states.ndim >= 2 and hidden_states.numel() > 0
            else None
        )
        grad_enabled = torch.is_grad_enabled()
        can_chain = (
            uses_gptoss_residual_norm()
            and cache is None
            and not use_cache
            and not kwargs.get("output_hidden_states")
            and not self.config.output_hidden_states
            and not kwargs.get("output_attentions")
            and not self.config.output_attentions
            and not torch.compiler.is_compiling()
            and num_layers > 0
            and norm_probe is not None
            and supports_residual_add_rms_norm(
                hidden_states, norm_probe, casting_mode="gemma", min_bytes=_GPT_OSS_MIN_RES_NORM_BYTES
            )
            and all(
                isinstance(layer, gpt_oss_modeling.GptOssDecoderLayer)
                and "forward" not in vars(layer)
                and getattr(type(layer).forward, "_halo_residual_norm", False)
                and has_only_chaining_safe_hooks(layer)
                for layer in self.layers
            )
        )
        max_ckpt_chains = (
            _resolve_inter_layer_chain_count(self, self.layers, hidden_states) if can_chain and num_layers > 1 else 0
        )
        can_fuse_final = can_chain and _can_fuse_gpt_oss_norm(self.norm, hidden_states, hidden_states)

        prev_mlp_out: torch.Tensor | None = None
        ckpt_chained = 0
        attn_impl = self.config._attn_implementation
        bsz_model = hidden_states.shape[0] if hidden_states.ndim >= 2 else 0
        seq_model = hidden_states.shape[1] if hidden_states.ndim >= 2 else 0
        flash_step_info = (
            _prevalidate_direct_flash_step(attn_impl, kwargs, position_ids, bsz_model, seq_model)
            if bsz_model > 0 and seq_model > 0
            else None
        )
        flash_step_backend, flash_varlen_info = flash_step_info if flash_step_info is not None else (None, None)
        ckpt_flags = [bool(grad_enabled and getattr(layer, "gradient_checkpointing", False)) for layer in self.layers]
        rem_ckpt_counts = [0] * num_layers
        running_ckpt = 0
        for idx in range(num_layers - 1, -1, -1):
            rem_ckpt_counts[idx] = running_ckpt
            if ckpt_flags[idx]:
                running_ckpt += 1
        step_mctx = _ModelFwdCtx(
            res_norm_on=uses_gptoss_residual_norm(),
            fused_router_on=uses_gptoss_fused_router(),
            is_compiling=torch.compiler.is_compiling(),
            is_inference=torch.is_inference_mode_enabled(),
            is_anomaly=torch.is_anomaly_enabled(),
            layer_hooks_safe=can_chain,
            attn_impl=attn_impl,
            flash_step_backend=flash_step_backend,
            flash_varlen_info=flash_varlen_info,
            flash_deterministic=flash_attention_deterministic() if flash_step_backend is not None else False,
            batch_size=bsz_model,
            seq_length=seq_model,
            position_ids=position_ids,
            layer_act_bytes=hidden_states.nbytes,
        )
        prev_mctx = getattr(_model_fwd_tls, "ctx", None)
        cap_owned = begin_cuda_capture_scope(hidden_states.is_cuda)
        _model_fwd_tls.ctx = step_mctx
        try:
            for i, decoder_layer in enumerate(self.layers):
                step_mctx.rem_ckpt_after = rem_ckpt_counts[i]
                if ckpt_flags[i]:
                    install_rng_free_ckpt(decoder_layer)
                layer_mask = causal_mask_mapping[self.config.layer_types[i]]
                is_last = i == num_layers - 1
                if is_last:
                    return_pair = can_fuse_final
                elif can_chain:
                    next_is_ckpt = grad_enabled and getattr(self.layers[i + 1], "gradient_checkpointing", False)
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
                        layer_mask,
                        position_ids,
                        cache,
                        use_cache,
                        position_embeddings,
                        prev_mlp_out,
                        _defer_residual_add=return_pair,
                        **kwargs,
                    )
                elif return_pair:
                    out = decoder_layer(
                        hidden_states,
                        attention_mask=layer_mask,
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                        cache=cache,
                        use_cache=use_cache,
                        _defer_residual_add=True,
                        **kwargs,
                    )
                else:
                    out = decoder_layer(
                        hidden_states,
                        attention_mask=layer_mask,
                        position_embeddings=position_embeddings,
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
                if _can_fuse_gpt_oss_norm(self.norm, hidden_states, prev_mlp_out):
                    eps = getattr(self.norm, "variance_epsilon", getattr(self.norm, "eps", 1e-6))
                    _, hidden_states = residual_add_rms_norm(
                        hidden_states, prev_mlp_out, self.norm.weight, eps, casting_mode="gemma"
                    )
                else:
                    hidden_states = self.norm(hidden_states + prev_mlp_out)
            else:
                hidden_states = self.norm(hidden_states)
        finally:
            _model_fwd_tls.ctx = prev_mctx
            end_cuda_capture_scope(cap_owned)
        return gpt_oss_modeling.MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
        )

    forward._halo_gpt_oss_model = True
    patch_layer_forward(model_cls, forward)
    if is_global_main_process():
        logger.info("Patched GptOssModel.forward for inter-layer residual+RMSNorm chaining and Flash mask bypass")


def patch_gpt_oss_topk_router() -> None:
    """Fuse ``GptOssTopKRouter``'s ``topk`` + ``softmax`` into the 1-warp Triton kernel on CUDA."""
    router_cls = gpt_oss_modeling.GptOssTopKRouter
    if getattr(router_cls.forward, "_halo_fused_router", False):
        return
    original_forward = router_cls.forward
    verify_upstream_parameters(original_forward, _ROUTER_PARAMS, "patch_gpt_oss_topk_router")

    @functools.wraps(original_forward)
    def forward(self, hidden_states: torch.Tensor):
        mctx = getattr(_model_fwd_tls, "ctx", None)
        fused_router_on = mctx.fused_router_on if mctx is not None else uses_gptoss_fused_router()
        if hidden_states.numel() // hidden_states.shape[-1] < _MIN_FUSED_ROUTER_TOKENS or not fused_router_on:
            return original_forward(self, hidden_states)
        flat = hidden_states if hidden_states.ndim == 2 else hidden_states.reshape(-1, hidden_states.shape[-1])
        post_src = (
            _matches_post_norm_src(self, flat)
            if (
                torch.is_grad_enabled()
                and _is_plain_tensor(self.weight)
                and (self.bias is None or _is_plain_tensor(self.bias))
            )
            else None
        )
        if post_src is not None:
            router_logits = _NormSourceLinear.apply(flat, self.weight, self.bias, *post_src)
        else:
            router_logits = F.linear(flat, self.weight, self.bias)
        if supports_fused_topk_softmax(router_logits, self.top_k):
            router_indices, router_scores = fused_topk_softmax(
                router_logits, self.top_k, out_dtype=router_logits.dtype
            )
            return router_logits, router_scores, router_indices
        router_top_value, router_indices = torch.topk(router_logits, self.top_k, dim=-1)
        router_scores = F.softmax(router_top_value, dim=-1, dtype=router_top_value.dtype)
        return router_logits, router_scores, router_indices

    forward._halo_fused_router = True
    patch_layer_forward(router_cls, forward)
    if is_global_main_process():
        logger.info("Patched GptOssTopKRouter.forward with 1-warp fused Triton topk + softmax")


def _warm_gpt_oss_kernels(model: nn.Module) -> None:
    """Compile GPT-OSS ``residual_add_rms_norm`` (single-row and multi-row) and half-cos BSHD RoPE kernels before
    Step 1 so GC inter-layer chaining never triggers a mid-run Triton compile."""
    if not torch.cuda.is_available():
        return
    norm_layouts: set[tuple] = set()
    rotary_layouts: set[tuple] = set()
    router_layouts: set[tuple] = set()
    for module in model.modules():
        if isinstance(module, gpt_oss_modeling.GptOssDecoderLayer):
            w = getattr(module.post_attention_layernorm, "weight", None)
            if w is not None and w.is_cuda and w.dtype in (torch.bfloat16, torch.float16, torch.float32):
                eps = getattr(
                    module.post_attention_layernorm,
                    "variance_epsilon",
                    getattr(module.post_attention_layernorm, "eps", 1e-5),
                )
                norm_layouts.add((w.device, torch.bfloat16 if w.dtype == torch.float32 else w.dtype, w.shape[0], eps))
        elif isinstance(module, gpt_oss_modeling.GptOssAttention):
            w = getattr(module.q_proj, "weight", None)
            if w is not None and w.is_cuda and w.dtype in (torch.bfloat16, torch.float16, torch.float32):
                act_dt = torch.bfloat16 if w.dtype == torch.float32 else w.dtype
                n_q = getattr(module.config, "num_attention_heads", 0)
                n_kv = getattr(module.config, "num_key_value_heads", 0)
                hd = getattr(module, "head_dim", 0)
                if n_q > 0 and n_kv > 0 and hd > 0 and hd % 2 == 0:
                    rotary_layouts.add((w.device, act_dt, n_q, n_kv, hd))
        elif isinstance(module, gpt_oss_modeling.GptOssTopKRouter):
            w = getattr(module, "weight", None)
            if w is not None and w.is_cuda and w.dtype in (torch.bfloat16, torch.float16, torch.float32):
                act_dt = torch.bfloat16 if w.dtype == torch.float32 else w.dtype
                n_exp = getattr(module, "num_experts", w.shape[0])
                top_k = getattr(module, "top_k", 0)
                if n_exp > 0 and top_k > 0:
                    router_layouts.add((w.device, act_dt, n_exp, top_k))

    for device, dtype, hidden, eps in sorted(norm_layouts, key=str):
        w = torch.ones((hidden,), device=device, dtype=dtype, requires_grad=True)
        # Warm both single-row (32) and multi-row (4096) CTA shapes so inter-layer chaining never JITs mid-run.
        b = torch.zeros((hidden,), device=device, dtype=dtype, requires_grad=True)
        for rows in (32, 4096):
            r = torch.zeros((rows, hidden), device=device, dtype=dtype, requires_grad=True)
            d = torch.zeros((rows, hidden), device=device, dtype=dtype, requires_grad=True)
            with torch.no_grad():
                residual_add_rms_norm(r, d, w, eps, casting_mode="gemma")
                res_s, _, rstd_s = residual_add_rms_norm_with_rstd(r, d, w, eps, casting_mode="gemma")
            res_out, norm_out = residual_add_rms_norm(r, d, w, eps, casting_mode="gemma")
            torch.autograd.grad(res_out.sum() + norm_out.sum(), (r, d, w))
            res_b, norm_b = residual_add_rms_norm(r, d, w, eps, casting_mode="gemma", delta_bias=b)
            torch.autograd.grad(res_b.sum() + norm_b.sum(), (r, d, w, b))
            res_r, norm_r = replay_residual_add_rms_norm(r, d, w, res_s, rstd_s, casting_mode="gemma", delta_bias=b)
            torch.autograd.grad(res_r.sum() + norm_r.sum(), (r, d, w, b))
            _, norm_only = residual_add_rms_norm(r, d, w, eps, casting_mode="gemma")
            torch.autograd.grad(norm_only.sum(), (r, d, w))

    for device, dtype, n_q, n_kv, hd in sorted(rotary_layouts, key=str):
        for b_warm, s_warm in ((1, 16), (2, 16), (2, 12)):
            qg = torch.zeros((b_warm, s_warm, n_q, hd), device=device, dtype=dtype, requires_grad=True)
            kg = torch.zeros((b_warm, s_warm, n_kv, hd), device=device, dtype=dtype, requires_grad=True)
            cg = torch.ones((b_warm, s_warm, hd // 2), device=device, dtype=dtype)
            sg = torch.zeros((b_warm, s_warm, hd // 2), device=device, dtype=dtype)
            if supports_fused_rotary_pair(qg, kg, cg, sg, 2, half_cos=True):
                with torch.no_grad():
                    fused_rotary_pos_emb_half(qg, kg, cg, sg, unsqueeze_dim=2)
                qo, ko = fused_rotary_pos_emb_half(qg, kg, cg, sg, unsqueeze_dim=2)
                torch.autograd.grad(qo.sum() + ko.sum(), (qg, kg))
        q = torch.zeros((1, 16, n_q, hd), device=device, dtype=dtype, requires_grad=True)
        k = torch.zeros((1, 16, n_kv, hd), device=device, dtype=dtype, requires_grad=True)
        cos = torch.ones((1, 16, hd // 2), device=device, dtype=dtype)
        sin = torch.zeros((1, 16, hd // 2), device=device, dtype=dtype)
        x_probe = torch.zeros((1, 16, 1), device=device, dtype=dtype)
        if supports_packed_qkv_half_rope(x_probe, cos, sin, n_q, n_kv, hd):
            for b_warm, s_warm in ((1, 16), (2, 16), (2, 12)):
                qw = torch.zeros((b_warm, s_warm, n_q, hd), device=device, dtype=dtype)
                kw = torch.zeros((b_warm, s_warm, n_kv, hd), device=device, dtype=dtype)
                vw = torch.zeros((b_warm, s_warm, n_kv, hd), device=device, dtype=dtype)
                cw = torch.ones((b_warm, s_warm, hd // 2), device=device, dtype=dtype)
                sw = torch.zeros((b_warm, s_warm, hd // 2), device=device, dtype=dtype)
                with torch.no_grad():
                    fused_rotary_pos_emb_half(qw, kw, cw, sw, unsqueeze_dim=2, inplace=True)
                    qkv_w = torch.zeros((b_warm, s_warm, (n_q + 2 * n_kv) * hd), device=device, dtype=dtype)
                    fused_rotary_qkv_half_fwd(qkv_w, cw, sw, n_q * hd, n_kv * hd, hd)
                for need_db_w in (True, False):
                    packed_qkv_half_rope_bwd(
                        qw,
                        kw,
                        vw,
                        cw,
                        sw,
                        n_q,
                        n_kv,
                        hd,
                        out_dtype=dtype,
                        need_dqkv=True,
                        need_db=need_db_w,
                        bias_dtype=dtype,
                    )
                    rotary_qkv_half_bwd_inplace_dq_packed_dkv(
                        qw,
                        kw,
                        vw,
                        cw,
                        sw,
                        n_q,
                        n_kv,
                        hd,
                        out_dtype=dtype,
                        need_dq=True,
                        need_dk=True,
                        need_dv=True,
                        need_db_q=need_db_w,
                        need_db_k=need_db_w,
                        need_db_v=need_db_w,
                    )
            rotary_qk_half_bwd_with_db(
                q,
                k,
                cos,
                sin,
                n_q,
                n_kv,
                hd,
                out_dtype=dtype,
                need_dq=True,
                need_dk=True,
                need_db_q=True,
                need_db_k=True,
            )

    for device, dtype, n_exp, top_k in sorted(router_layouts, key=str):
        logits = torch.zeros((32, n_exp), device=device, dtype=dtype, requires_grad=True)
        if supports_fused_topk_softmax(logits, top_k):
            with torch.no_grad():
                fused_topk_softmax(logits, top_k)
            _, weights = fused_topk_softmax(logits, top_k)
            torch.autograd.grad(weights.sum(), (logits,))
        if supports_fused_load_balancing_loss((logits,), n_exp, top_k):
            aux_loss = fused_load_balancing_loss((logits,), top_k)
            torch.autograd.grad(aux_loss, (logits,))


def apply_gpt_oss_patches() -> None:
    patch_gpt_oss_attention_sinks_fast_path()
    patch_gpt_oss_decoder_layer()
    patch_gpt_oss_model()
    patch_gpt_oss_topk_router()
    patch_gpt_oss_load_balancing_loss()
    register_kernel_warmup(_warm_gpt_oss_kernels)
