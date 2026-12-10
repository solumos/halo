"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import math
import threading
import weakref
from collections.abc import Callable
from types import MappingProxyType
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.autograd.function import once_differentiable
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag, uses_direct_flash_replay
from halo.hardware import (
    begin_cuda_capture_scope,
    end_cuda_capture_scope,
    is_cuda_stream_capturing,
    supports_flash_attention,
)
from halo.kernels.inkling2_attention import (
    FactorizedRelativeBias,
    should_factorize_relative_bias,
    supports_factorized_inkling2_attention,
    supports_fused_inkling2_attention,
    uses_fused_inkling2_attention,
)
from halo.kernels.inkling2_conv import (
    fused_dynamic_short_conv,
    fused_dynamic_short_conv_l2_clip,
    fused_static_short_conv,
    replay_dynamic_short_conv_l2_clip,
    supports_fused_short_conv,
)
from halo.kernels.inkling2_glu import (
    SoftcappedSwiGLUCombine,
    fused_sigmoid_gate_mul,
    scoped_skip_softcapped_swiglu_fwd,
    supports_fused_sigmoid_gate_mul,
)
from halo.kernels.inkling2_norm import (
    fused_l2_clip,
    fused_unweighted_rms_norm,
    replay_fused_l2_clip,
    supports_fused_inkling2_norm,
)
from halo.kernels.inkling2_residual import (
    MAX_DIRECT_BLOCKS,
    fused_attention_residual,
    fused_attention_residual_blocks,
    fused_attention_residual_blocks_rms_norm,
    fused_dual_norm_cat,
    fused_rank64_tanh_gate_blend_rms_norm,
    fused_tanh_gate_blend,
    fused_tanh_gate_blend_rms_norm,
    replay_attention_residual_blocks_rms_norm,
    supports_fused_attention_residual,
    supports_fused_residual_blocks_rms_norm,
)
from halo.kernels.lowp.frozen_bank import (
    clear_prefetched_frozen_bank,
    evict_persistent_for_headroom,
    frozen_bank_output_replay,
    has_replayed_frozen_bank,
    peek_replayed_frozen_bank_match,
    register_backward_prefetch_cleanup,
    reserve_post_budget_replay_bytes,
    resolve_post_budget_replay_spare_bytes,
    try_prefetch_frozen_banks,
    uses_frozen_bank_output_replay,
)
from halo.kernels.rms_norm import fused_rms_norm, supports_fused_rms_norm
from halo.models.adaptive_checkpointing import is_adaptive_probe_active, is_subblock_checkpointed
from halo.models.attention.backend_setup import reserve_recompute_replay_bytes
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    POSITION_IS_ARANGE_ATTR,
    POSITION_RESTARTS_ATTR,
    consume_mask_and_pos_probe,
    has_active_mask_probe,
    inkling2_relative_flex_attention,
    is_text_only_input_ids_active,
    run_triton_inkling2_attention,
)
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_TEXT_MODEL_FORWARD = inkling2_modeling.Inkling2TextModel.forward
UPSTREAM_LOOP_TEXT_MODEL_FORWARD = inkling2_loop_modeling.Inkling2LoopTextModel.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Plain frozen projections at or below this output width pack with LoRA A weights into one bandwidth-bound GEMM.
_TINY_PROJ_MAX_OUT = 128
# At >=4096 tokens, start attention LoRA / shared-proj outputs from the write-only bandwidth-bound LoRA GEMM so the
# compute-bound base addmm_ hides the read-modify-write in its TensorCore epilogue.
_LORA_FIRST_MIN_TOKENS = 4096
# Pass-2 replay is net-regressive below 2048 tokens on CUDA (adds per-layer lease/stats/record_stream overhead and
# breaks Pass-2 bank-prefetch overlap on 1024x1 while winning strongly on 4k/8k/16k).
_MIN_REPLAY_TOKENS = 2048
# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_doc_positions_tls = threading.local()
_FUSED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_QUERY_PROJ_TYPES = (inkling2_modeling.Inkling2QueryProjection, inkling2_loop_modeling.Inkling2LoopQueryProjection)
_KV_PROJ_TYPES = (inkling2_modeling.Inkling2KeyValueProjection, inkling2_loop_modeling.Inkling2LoopKeyValueProjection)
_DYNAMIC_SCONV_TYPES = (
    inkling2_modeling.Inkling2DynamicShortConvolution,
    inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
)
_REL_BIAS_TYPES = (
    inkling2_modeling.Inkling2RelativePositionBias,
    inkling2_loop_modeling.Inkling2LoopRelativePositionBias,
)
_GATED_O_PROJ_TYPES = (
    inkling2_modeling.Inkling2GatedOutputProjection,
    inkling2_loop_modeling.Inkling2LoopGatedOutputProjection,
)
_BLOCK_DECODER_LAYER_TYPES = (
    inkling2_modeling.Inkling2SlidingDecoderLayer,
    inkling2_modeling.Inkling2FullDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopSlidingDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopFullDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopFullLoopDecoderLayer,
)
_NON_LOOP_DECODER_LAYER_TYPES = (
    inkling2_modeling.Inkling2SlidingDecoderLayer,
    inkling2_modeling.Inkling2FullDecoderLayer,
)
_FULL_DECODER_LAYER_TYPES = (
    inkling2_modeling.Inkling2FullDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopFullDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopFullLoopDecoderLayer,
)
_RMS_NORM_TYPES = (
    inkling2_modeling.Inkling2RMSNorm,
    inkling2_loop_modeling.Inkling2LoopRMSNorm,
)
_BLOCK_RESIDUAL_TYPES = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
)
_SHORT_CONV_TYPES = (
    inkling2_modeling.Inkling2ShortConvolution,
    inkling2_loop_modeling.Inkling2LoopShortConvolution,
)
_LOG_SCALED_L2_CLIP_TYPES = (
    inkling2_modeling.Inkling2LogScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,
)
_SCALED_L2_CLIP_TYPES = (
    inkling2_modeling.Inkling2ScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopScaledL2Clip,
)
_L2_CLIP_TYPES = (
    inkling2_modeling.Inkling2L2Clip,
    inkling2_loop_modeling.Inkling2LoopL2Clip,
)
_EMPTY_MAP = MappingProxyType({})
_DECODER_RESERVED_KWARGS = frozenset(
    (
        "attention_mask",
        "relative_distance",
        "conv_mask",
        "cache",
        "_detach_frozen_input",
        "_cross_dx_spec",
        "_loop_spec",
    )
)
_attn_rem_layers_tls = threading.local()
# Per-layer topology populated by _text_model_forward:
# decoder_layer -> (layer_idx, num_layers, prev_mlp_ref, next_mlp_ref, prev_layer_ref); self_attn -> remaining_layers.
_layer_topology: weakref.WeakKeyDictionary[
    nn.Module,
    tuple[
        int,
        int,
        weakref.ReferenceType[nn.Module] | None,
        weakref.ReferenceType[nn.Module] | None,
        weakref.ReferenceType[nn.Module] | None,
    ],
] = weakref.WeakKeyDictionary()
_attn_remaining_layers: weakref.WeakKeyDictionary[nn.Module, int] = weakref.WeakKeyDictionary()
# Per-MLP LIFO stack of whether Pass-1 stashed gate_up_proj (bools only — zero tensor refs, 1F1B-safe).
_active_mlp_gu_replayed: weakref.WeakKeyDictionary[nn.Module, list[bool]] = weakref.WeakKeyDictionary()
_MAX_ACTIVE_MLP_REPLAY_FLAGS = 16
_FSDP_OWNED_IDS_CACHE_ATTR = "_halo_fsdp_owned_ids_cache"
_NO_RNG_CKPT_ATTR = "_halo_no_rng_ckpt"


class _CrossLayerDxSpec:
    """Opaque non-pytree handoff for cross-layer in-place ``dx_blocks`` accumulation (survives FSDP2 ``tree_map``)."""

    __slots__ = ("box", "in_mask", "out_mask")

    def __init__(self, box: list[list[torch.Tensor | None] | None], in_mask: int, out_mask: int) -> None:
        self.box = box
        self.in_mask = in_mask
        self.out_mask = out_mask


class _LoopCallSpec:
    """Opaque per-call metadata for ``Inkling2LoopTextModel`` (loop pass depth, deferred ``message_input``, topology)."""

    __slots__ = (
        "num_blocks",
        "has_messages",
        "num_prev_blocks",
        "message_input_ref",
        "loop_layer_idx",
        "rem_calls",
        "prev_mlp_ref",
        "next_mlp_ref",
    )

    def __init__(
        self,
        num_blocks: int,
        *,
        has_messages: bool = False,
        num_prev_blocks: int = 0,
        message_input_ref: weakref.ReferenceType[nn.Module] | None = None,
        loop_layer_idx: int = -1,
        rem_calls: int = 0,
        prev_mlp_ref: weakref.ReferenceType[nn.Module] | None = None,
        next_mlp_ref: weakref.ReferenceType[nn.Module] | None = None,
    ) -> None:
        self.num_blocks = num_blocks
        self.has_messages = has_messages
        self.num_prev_blocks = num_prev_blocks
        self.message_input_ref = message_input_ref
        self.loop_layer_idx = loop_layer_idx
        self.rem_calls = rem_calls
        self.prev_mlp_ref = prev_mlp_ref
        self.next_mlp_ref = next_mlp_ref


_zero_scalars: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}


def _get_zero_scalar(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if device.type == "cuda" and is_cuda_stream_capturing():
        return torch.zeros((), device=device, dtype=dtype)
    dev = -1 if device.type != "cuda" else (device.index if device.index is not None else torch.cuda.current_device())
    key = (device.type, dev, dtype)
    zero = _zero_scalars.get(key)
    if zero is None:
        zero = torch.zeros((), device=device, dtype=dtype)
        _zero_scalars[key] = zero
    return zero


def _supports_fp32_out_mm(device: torch.device, compute_dtype: torch.dtype, target_dtype: torch.dtype) -> bool:
    """Direct FP32 GEMM epilogue on SM80+ CUDA avoids a bf16/fp16 -> fp32 gradient cast per LoRA matrix."""
    return (
        device.type == "cuda"
        and getattr(torch.version, "hip", None) is None
        and target_dtype == torch.float32
        and compute_dtype in (torch.bfloat16, torch.float16)
        and supports_flash_attention()
    )


def _scaled_mm(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    scaling: float,
    *,
    zero: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute ``scaling * (mat1 @ mat2)``, folding non-unit ``scaling`` into the cuBLAS epilogue."""
    if out_dtype is not None:
        if out is not None:
            raise ValueError("_scaled_mm does not combine out= with out_dtype=")
        if scaling == 1.0:
            return torch.mm(mat1, mat2, out_dtype=out_dtype)
        z = _get_zero_scalar(mat1.device, out_dtype) if zero is None else zero
        return torch.addmm(z, mat1, mat2, beta=0.0, alpha=scaling, out_dtype=out_dtype)
    if scaling == 1.0:
        return torch.mm(mat1, mat2, out=out) if out is not None else torch.mm(mat1, mat2)
    z = _get_zero_scalar(mat1.device, mat1.dtype) if zero is None else zero
    if out is not None:
        return torch.addmm(z, mat1, mat2, beta=0.0, alpha=scaling, out=out)
    return torch.addmm(z, mat1, mat2, beta=0.0, alpha=scaling)


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _unweighted_norm_eps(norm: nn.Module) -> float | None:
    if getattr(norm, "weight", None) is not None:
        return None
    eps = getattr(norm, "variance_epsilon", None)
    return getattr(norm, "eps", None) if eps is None else eps


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states: fused Triton on CUDA without materializing the fp32
    normed block stack, or two plain matmuls on CPU / fp64."""
    eps = _unweighted_norm_eps(self.norm)
    hidden_size = partial_block_states.shape[-1]
    queries = self.query.view(-1, hidden_size)
    if isinstance(block_states, tuple):
        if eps is not None and supports_fused_attention_residual(*block_states, partial_block_states, queries):
            return fused_attention_residual_blocks(partial_block_states, queries, eps, *block_states).unbind(-2)
        stacked_states = (
            partial_block_states.unsqueeze(-2).float()
            if not block_states
            else torch.stack([*block_states, partial_block_states], dim=-2).float()
        )
    else:
        if eps is not None and supports_fused_attention_residual(block_states, partial_block_states, queries):
            return fused_attention_residual(block_states, partial_block_states, queries, eps).unbind(-2)
        stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    queries = queries.float()
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    eps = _unweighted_norm_eps(self.norm)
    down_dtype = self.down_proj.weight.dtype
    if eps is not None and supports_fused_attention_residual(
        hidden_states, message, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight
    ):
        gate_hidden = self.down_proj(fused_dual_norm_cat(hidden_states, message, eps, down_dtype))
        forget_dtype = self.forget_gate_proj.weight.dtype
        msg_dtype = self.message_gate_proj.weight.dtype
        forget_in = gate_hidden if gate_hidden.dtype == forget_dtype else gate_hidden.to(forget_dtype)
        msg_in = (
            forget_in
            if msg_dtype == forget_dtype
            else (gate_hidden if gate_hidden.dtype == msg_dtype else gate_hidden.to(msg_dtype))
        )
        return fused_tanh_gate_blend(
            hidden_states, message, self.forget_gate_proj(forget_in), self.message_gate_proj(msg_in)
        )
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(down_dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _apply_message_gate_rms_norm_cast(
    gate: nn.Module,
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    norm: nn.Module,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fuse ``MessageGate`` blend + ``Inkling2LoopRMSNorm`` + cast to ``out_dtype`` without fp32 ``blended``."""
    down_w = getattr(getattr(gate, "down_proj", None), "weight", None)
    forget_w = getattr(getattr(gate, "forget_gate_proj", None), "weight", None)
    msg_w = getattr(getattr(gate, "message_gate_proj", None), "weight", None)
    norm_w = getattr(norm, "weight", None)
    if (
        isinstance(gate, inkling2_loop_modeling.Inkling2LoopMessageGate)
        and isinstance(norm, _RMS_NORM_TYPES)
        and "forward" not in gate.__dict__
        and "forward" not in norm.__dict__
        and not _has_module_hooks(gate)
        and not _has_module_hooks(gate.norm)
        and not _has_module_hooks(norm)
        and type(hidden_states) is torch.Tensor
        and type(message) is torch.Tensor
        and type(norm_w) in (torch.Tensor, nn.Parameter)
        and down_w is not None
        and forget_w is not None
        and msg_w is not None
        and hidden_states.ndim >= 1
        and hidden_states.shape[-1] > 0
        and message.shape == hidden_states.shape
        and norm_w.ndim == 1
        and norm_w.shape[0] == hidden_states.shape[-1]
        and message.device == hidden_states.device == norm_w.device
        and out_dtype in _FUSED_DTYPES
        and (gate_eps := _unweighted_norm_eps(gate.norm)) is not None
        and supports_fused_attention_residual(
            hidden_states,
            message,
            down_w,
            forget_w,
            msg_w,
            norm_w,
        )
    ):
        down_dtype = down_w.dtype
        gate_hidden = gate.down_proj(fused_dual_norm_cat(hidden_states, message, gate_eps, down_dtype))
        norm_eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
        f_proj = gate.forget_gate_proj
        m_proj = gate.message_gate_proj
        f_bias = getattr(f_proj, "bias", None)
        m_bias = getattr(m_proj, "bias", None)
        if (
            type(gate_hidden) is torch.Tensor
            and type(f_proj) is nn.Linear
            and type(m_proj) is nn.Linear
            and type(forget_w) in (torch.Tensor, nn.Parameter)
            and type(msg_w) in (torch.Tensor, nn.Parameter)
            and "forward" not in f_proj.__dict__
            and "forward" not in m_proj.__dict__
            and not _has_module_hooks(f_proj)
            and not _has_module_hooks(m_proj)
            and forget_w.dtype == msg_w.dtype
            and forget_w.shape == msg_w.shape == (hidden_states.shape[-1], gate_hidden.shape[-1])
            and not hasattr(forget_w, "_local_tensor")
            and not hasattr(msg_w, "_local_tensor")
            and type(forget_w.data) is torch.Tensor
            and type(msg_w.data) is torch.Tensor
            and (f_bias is None or (type(f_bias.data) is torch.Tensor and not hasattr(f_bias, "_local_tensor")))
            and (m_bias is None or (type(m_bias.data) is torch.Tensor and not hasattr(m_bias, "_local_tensor")))
            and not torch.compiler.is_compiling()
            and not torch.is_anomaly_enabled()
        ):
            return fused_rank64_tanh_gate_blend_rms_norm(
                hidden_states, message, gate_hidden, forget_w, f_bias, msg_w, m_bias, norm_w, norm_eps, out_dtype
            )
        forget_in = gate_hidden if gate_hidden.dtype == forget_w.dtype else gate_hidden.to(forget_w.dtype)
        msg_in = (
            forget_in
            if msg_w.dtype == forget_w.dtype
            else (gate_hidden if gate_hidden.dtype == msg_w.dtype else gate_hidden.to(msg_w.dtype))
        )
        return fused_tanh_gate_blend_rms_norm(
            hidden_states,
            message,
            f_proj(forget_in),
            m_proj(msg_in),
            norm_w,
            norm_eps,
            out_dtype,
        )
    return _apply_rms_norm_cast(norm, gate(hidden_states, message), out_dtype)


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    eps = _unweighted_norm_eps(self.norm)
    queries = self.query[loop_layer_idx]
    if isinstance(block_states, tuple):
        if eps is not None and supports_fused_attention_residual(*block_states, partial_block_states, queries):
            return fused_attention_residual_blocks(partial_block_states, queries, eps, *block_states)
        stacked_states = (
            partial_block_states.unsqueeze(-2).float()
            if not block_states
            else torch.stack([*block_states, partial_block_states], dim=-2).float()
        )
    else:
        if eps is not None and supports_fused_attention_residual(block_states, partial_block_states, queries):
            return fused_attention_residual(block_states, partial_block_states, queries, eps)
        stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = queries.float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _is_fsdp_post_forward_hook(hook: object, fsdp_state: object | None) -> bool:
    if fsdp_state is not None and getattr(hook, "__self__", None) is fsdp_state:
        return True
    return getattr(hook, "__module__", None) == "halo.distributed.fsdp" and getattr(hook, "__name__", None) in (
        "first_post_forward",
        "last_post_forward",
        "post_forward",
    )


def _is_fsdp_pre_forward_hook(hook: object, fsdp_state: object | None) -> bool:
    if fsdp_state is not None and getattr(hook, "__self__", None) is fsdp_state:
        return True
    return getattr(hook, "__module__", None) == "halo.distributed.fsdp" and getattr(hook, "__name__", None) in (
        "_pre_forward",
        "first_pre_forward",
        "later_pre_forward",
        "pre_forward",
    )


def _has_non_fsdp_forward_hooks(module: nn.Module) -> bool:
    """True if ``module`` has any forward hook other than FSDP2's own post-forward resharding hooks (which never read
    output tensor values)."""
    hooks = module._forward_hooks
    if not hooks:
        return False
    get_state = getattr(module, "_get_fsdp_state", None)
    fsdp_state = get_state() if callable(get_state) else None
    return any(not _is_fsdp_post_forward_hook(h, fsdp_state) for h in hooks.values())


def _has_non_fsdp_forward_pre_hooks(module: nn.Module) -> bool:
    hooks = module._forward_pre_hooks
    if not hooks:
        return False
    get_state = getattr(module, "_get_fsdp_state", None)
    fsdp_state = get_state() if callable(get_state) else None
    return any(not _is_fsdp_pre_forward_hook(h, fsdp_state) for h in hooks.values())


def _has_active_trainable_attn(attn_mod: nn.Module) -> bool:
    """True if ``attn_mod`` has an active trainable projection weight that guarantees ``self_attn``'s output carries
    ``requires_grad=True`` even when its input is detached (safely handles ``disable_adapter()`` / inactive adapters)."""
    for proj in (
        getattr(attn_mod.q_proj, "linear", None),
        getattr(attn_mod.k_proj, "linear", None),
        getattr(attn_mod.v_proj, "linear", None),
        getattr(attn_mod.relative_position_bias, "linear", None),
        getattr(attn_mod.o_proj, "linear", None),
        getattr(attn_mod.o_proj, "gate_proj", None),
    ):
        if proj is None:
            continue
        if hasattr(proj, "lora_A") and hasattr(proj, "lora_B"):
            if getattr(proj, "disable_adapters", False) or getattr(proj, "merged", False):
                base_layer = getattr(proj, "base_layer", None)
                if (
                    base_layer is not None
                    and getattr(base_layer, "weight", None) is not None
                    and base_layer.weight.requires_grad
                ):
                    return True
                continue
            for adapter in getattr(proj, "active_adapters", ()):
                if (
                    adapter in proj.lora_A
                    and adapter in proj.lora_B
                    and (proj.lora_A[adapter].weight.requires_grad or proj.lora_B[adapter].weight.requires_grad)
                ):
                    return True
        else:
            w = getattr(proj, "weight", None)
            if w is not None and w.requires_grad:
                return True
    return False


def _is_plain_or_lockstep_frozen_linear(module: nn.Module, checked_fsdp_groups: set[int] | None = None) -> bool:
    """True for a plain hook-free ``nn.Linear`` or an unsharded lockstep-frozen FSDP2 ``nn.Linear`` subclass whose
    parent hook removed its own hooks and left ``nn.Linear.forward`` intact."""
    if "forward" in module.__dict__ or _has_module_hooks(module):
        return False
    if type(module) is nn.Linear:
        return True
    get_state = getattr(module, "_get_fsdp_state", None)
    if not (isinstance(module, nn.Linear) and type(module).forward is nn.Linear.forward and callable(get_state)):
        return False
    state = get_state()
    group = getattr(state, "_fsdp_param_group", None)
    if group is None or not bool(getattr(group, "is_unsharded", False)):
        return False
    gid = id(group)
    if checked_fsdp_groups is not None and gid in checked_fsdp_groups:
        return True
    if any(p.sharded_param.requires_grad for p in group.fsdp_params):
        return False
    if checked_fsdp_groups is not None:
        checked_fsdp_groups.add(gid)
    return True


def _run_fused_frozen_base_lora_fwd(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    lora_a_weight: torch.Tensor,
    lora_b_weight: torch.Tensor,
    scaling: float,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    in_shape = x.shape
    x_2d = x.reshape(-1, in_shape[-1])
    if x_2d.dtype != compute_dtype:
        x_2d = x_2d.to(compute_dtype)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    w = base_weight if base_weight.dtype == compute_dtype else base_weight.to(compute_dtype)
    a = lora_a_weight if lora_a_weight.dtype == compute_dtype else lora_a_weight.to(compute_dtype)
    b = lora_b_weight if lora_b_weight.dtype == compute_dtype else lora_b_weight.to(compute_dtype)
    h = torch.mm(x_2d, a.t())
    if x_2d.shape[0] >= _LORA_FIRST_MIN_TOKENS:
        out = _scaled_mm(h, b.t(), scaling)
        out.addmm_(x_2d, w.t())
    else:
        out = torch.mm(x_2d, w.t())
        out.addmm_(h, b.t(), alpha=scaling)
    return out.view(*in_shape[:-1], w.shape[0]), x_2d, h, w, a, b


class _FusedFrozenBaseLoraLinear(torch.autograd.Function):
    """Fused ``base(x) + scaling * lora_B(lora_A(x))`` for a frozen bias-free base with active dropout-free LoRA:
    uses in-place ``addmm_`` in forward (1 ``[N, out]`` buffer instead of 4) and scales only the rank-``r`` hidden
    state in backward with in-place ``dx.addmm_``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        lora_a_weight: torch.Tensor,
        lora_b_weight: torch.Tensor,
        scaling: float,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        out, x_2d, h, w, a, b = _run_fused_frozen_base_lora_fwd(
            x, base_weight, lora_a_weight, lora_b_weight, scaling, compute_dtype
        )
        ctx.save_for_backward(x_2d, h, w, a, b)
        ctx.meta = (scaling, x.shape, x.dtype, lora_a_weight.dtype, lora_b_weight.dtype, compute_dtype)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_x, _, need_a, need_b = ctx.needs_input_grad[:4]
        if not (need_x or need_a or need_b):
            return None, None, None, None, None, None
        x_2d, h, w, a, b = ctx.saved_tensors
        scaling, in_shape, x_dtype, a_dtype, b_dtype, compute_dtype = ctx.meta
        dy_2d = grad_out.reshape(-1, w.shape[0])
        if dy_2d.dtype != compute_dtype:
            dy_2d = dy_2d.to(compute_dtype)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        zero = None if scaling == 1.0 else _get_zero_scalar(dy_2d.device, dy_2d.dtype)
        grad_b = None
        if need_b:
            if _supports_fp32_out_mm(dy_2d.device, compute_dtype, b_dtype):
                grad_b = _scaled_mm(dy_2d.t(), h, scaling, out_dtype=torch.float32)
            else:
                grad_b = _scaled_mm(dy_2d.t(), h, scaling, zero=zero)
                if grad_b.dtype != b_dtype:
                    grad_b = grad_b.to(b_dtype)
        dh = None
        if need_a or need_x:
            dh = _scaled_mm(dy_2d, b, scaling, zero=zero)
        grad_a = None
        if need_a:
            if _supports_fp32_out_mm(dy_2d.device, compute_dtype, a_dtype):
                grad_a = torch.mm(dh.t(), x_2d, out_dtype=torch.float32)
            else:
                grad_a = torch.mm(dh.t(), x_2d)
                if grad_a.dtype != a_dtype:
                    grad_a = grad_a.to(a_dtype)
        grad_x = None
        if need_x:
            if dy_2d.shape[0] >= _LORA_FIRST_MIN_TOKENS:
                grad_x = torch.mm(dh, a)
                grad_x.addmm_(dy_2d, w)
            else:
                grad_x = torch.mm(dy_2d, w)
                grad_x.addmm_(dh, a)
            if grad_x.dtype != x_dtype:
                grad_x = grad_x.to(x_dtype)
            grad_x = grad_x.view(in_shape)
        return grad_x, None, grad_a, grad_b, None, None


def _weight_cast_sig(t: torch.Tensor) -> tuple[torch.Size, torch.dtype, torch.device, int]:
    return (t.shape, t.dtype, t.device, t._version)


class _ReplayFrozenBaseLoraLinear(torch.autograd.Function):
    """Pass-2 zero-GEMM replay for :class:`_FusedFrozenBaseLoraLinear` using exact live-weight backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        lora_a_weight: torch.Tensor,
        lora_b_weight: torch.Tensor,
        scaling: float,
        compute_dtype: torch.dtype,
        saved_out: torch.Tensor,
        saved_h: torch.Tensor,
        saved_a: torch.Tensor | None = None,
        saved_b: torch.Tensor | None = None,
    ) -> torch.Tensor:
        in_shape = x.shape
        need_x, _, need_a, need_b = ctx.needs_input_grad[:4]
        x_2d = None
        if need_a:
            x_2d = x.reshape(-1, in_shape[-1])
            if x_2d.dtype != compute_dtype:
                x_2d = x_2d.to(compute_dtype)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
        w = base_weight if base_weight.dtype == compute_dtype else base_weight.to(compute_dtype)
        a = None
        if need_x:
            if saved_a is not None:
                if saved_a.is_cuda:
                    saved_a.record_stream(torch.cuda.current_stream(saved_a.device))
                a = saved_a
            else:
                a = lora_a_weight if lora_a_weight.dtype == compute_dtype else lora_a_weight.to(compute_dtype)
        b = None
        if need_x or need_a:
            if saved_b is not None:
                if saved_b.is_cuda:
                    saved_b.record_stream(torch.cuda.current_stream(saved_b.device))
                b = saved_b
            else:
                b = lora_b_weight if lora_b_weight.dtype == compute_dtype else lora_b_weight.to(compute_dtype)
        h_saved = None
        if need_b:
            if saved_h.is_cuda:
                saved_h.record_stream(torch.cuda.current_stream(saved_h.device))
            h_saved = saved_h.detach()
        ctx.save_for_backward(x_2d, h_saved, w, a, b)
        ctx.meta = (scaling, in_shape, x.dtype, lora_a_weight.dtype, lora_b_weight.dtype, compute_dtype)
        if saved_out.is_cuda:
            saved_out.record_stream(torch.cuda.current_stream(saved_out.device))
        out = saved_out.detach()
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return (*_FusedFrozenBaseLoraLinear.backward(ctx, grad_out), None, None, None, None)


def _resolve_cuda_compute_dtype(
    x_dtype: torch.dtype, weights: tuple[torch.Tensor, ...], autocast_dtype: torch.dtype | None | bool = False
) -> torch.dtype | None:
    """Resolve matmul compute dtype under CUDA autocast (or verify exact dtype match when autocast is off)."""
    if autocast_dtype is False:
        ac_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
    else:
        ac_dtype = autocast_dtype
    if ac_dtype is not None:
        return ac_dtype if ac_dtype in (torch.bfloat16, torch.float16) else None
    return x_dtype if all(w.dtype == x_dtype for w in weights) else None


def _extract_fused_lora_params(
    linear: nn.Module,
    x: torch.Tensor,
    *,
    autocast_dtype: torch.dtype | None | bool = False,
    checked_fsdp_groups: set[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.dtype] | None:
    """Return ``(base_w, lora_a_w, lora_b_w, scaling, compute_dtype)`` for a plain frozen-base PEFT LoRA linear on
    CUDA without hooks, bias, dropout, or DoRA/variants; else None."""
    if type(linear) is nn.Linear or not x.is_cuda or x.dtype not in _FUSED_DTYPES or x.ndim < 2 or x.numel() == 0:
        return None
    if (
        type(linear).__name__ != "Linear"
        or getattr(linear, "merged", True)
        or getattr(linear, "disable_adapters", True)
        or getattr(linear, "fan_in_fan_out", False)
        or not hasattr(linear, "base_layer")
        or not hasattr(linear, "lora_A")
        or not hasattr(linear, "lora_B")
        or not hasattr(linear, "scaling")
    ):
        return None
    active = getattr(linear, "active_adapters", ())
    if len(active) != 1:
        return None
    adapter = active[0]
    if adapter not in linear.lora_A or adapter not in linear.lora_B or adapter not in linear.scaling:
        return None
    if (
        getattr(linear, "lora_variant", _EMPTY_MAP).get(adapter)
        or getattr(linear, "use_dora", _EMPTY_MAP).get(adapter, False)
        or getattr(linear, "lora_magnitude_vector", None)
    ):
        return None
    dropout_map = getattr(linear, "lora_dropout", None)
    if dropout_map is None or adapter not in dropout_map or not isinstance(dropout_map[adapter], nn.Identity):
        return None
    base_layer = linear.base_layer
    lora_a = linear.lora_A[adapter]
    lora_b = linear.lora_B[adapter]
    if (
        not _is_plain_or_lockstep_frozen_linear(base_layer, checked_fsdp_groups)
        or type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
    ):
        return None
    if base_layer.bias is not None or lora_a.bias is not None or lora_b.bias is not None:
        return None
    if base_layer.weight.requires_grad:
        return None
    if (
        _has_module_hooks(linear)
        or _has_module_hooks(lora_a)
        or _has_module_hooks(lora_b)
        or "forward" in linear.__dict__
        or "forward" in lora_a.__dict__
        or "forward" in lora_b.__dict__
    ):
        return None
    base_w, lora_a_w, lora_b_w = base_layer.weight, lora_a.weight, lora_b.weight
    if any(
        t.ndim != 2
        or t.numel() == 0
        or t.device != x.device
        or t.dtype not in _FUSED_DTYPES
        or hasattr(t, "_local_tensor")
        for t in (base_w, lora_a_w, lora_b_w)
    ):
        return None
    compute_dtype = _resolve_cuda_compute_dtype(x.dtype, (base_w, lora_a_w, lora_b_w), autocast_dtype)
    if compute_dtype is None:
        return None
    return base_w, lora_a_w, lora_b_w, float(linear.scaling[adapter]), compute_dtype


def _extract_fused_frozen_linear_weight(
    linear: nn.Module,
    x: torch.Tensor,
    *,
    autocast_dtype: torch.dtype | None | bool = False,
    checked_fsdp_groups: set[int] | None = None,
) -> tuple[torch.Tensor, torch.dtype] | None:
    """Return ``(weight, compute_dtype)`` for a frozen bias-free hook-free ``nn.Linear`` (plain or lockstep-frozen
    FSDP2) on CUDA; else None."""
    if not x.is_cuda or x.dtype not in _FUSED_DTYPES or x.ndim < 2 or x.numel() == 0:
        return None
    if (
        not _is_plain_or_lockstep_frozen_linear(linear, checked_fsdp_groups)
        or linear.bias is not None
        or linear.weight.requires_grad
    ):
        return None
    w = linear.weight
    if (
        w.ndim != 2
        or w.numel() == 0
        or w.device != x.device
        or w.dtype not in _FUSED_DTYPES
        or hasattr(w, "_local_tensor")
    ):
        return None
    compute_dtype = _resolve_cuda_compute_dtype(x.dtype, (w,), autocast_dtype)
    if compute_dtype is None:
        return None
    return w, compute_dtype


def _extract_shared_proj_spec(
    linear: nn.Module,
    x: torch.Tensor,
    *,
    autocast_dtype: torch.dtype | None | bool = False,
    checked_fsdp_groups: set[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, torch.dtype] | None:
    """Extract either a frozen-base LoRA linear or a plain frozen linear for shared-input projection fusion."""
    if hasattr(linear, "lora_A"):
        lora = _extract_fused_lora_params(
            linear, x, autocast_dtype=autocast_dtype, checked_fsdp_groups=checked_fsdp_groups
        )
        if lora is not None:
            return lora
    frozen = _extract_fused_frozen_linear_weight(
        linear, x, autocast_dtype=autocast_dtype, checked_fsdp_groups=checked_fsdp_groups
    )
    if frozen is not None:
        w, compute_dtype = frozen
        return w, None, None, 0.0, compute_dtype
    return None


def _run_fused_shared_projections_fwd(
    x: torch.Tensor,
    ws_raw: list[torch.Tensor],
    lora_as_raw: list[torch.Tensor],
    lora_bs_raw: list[torch.Tensor],
    lora_ranks: tuple[int, ...] | list[int],
    lora_scalings: tuple[float, ...] | list[float],
    lora_pos: MappingProxyType | dict[int, int],
    tiny_slot_indices: tuple[int, ...] | list[int],
    tiny_widths: tuple[int, ...] | list[int],
    tiny_pos: MappingProxyType | dict[int, int],
    out_widths: tuple[int, ...] | list[int],
    compute_dtype: torch.dtype,
):
    in_shape = x.shape
    lead_shape = in_shape[:-1]
    x_2d = x.reshape(-1, in_shape[-1])
    if x_2d.dtype != compute_dtype:
        x_2d = x_2d.to(compute_dtype)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    ws = [w if w.dtype == compute_dtype else w.to(compute_dtype) for w in ws_raw]
    lora_as = [a if a.dtype == compute_dtype else a.to(compute_dtype) for a in lora_as_raw]
    lora_bs = [b if b.dtype == compute_dtype else b.to(compute_dtype) for b in lora_bs_raw]

    # Pack all tiny bandwidth-bound matrices (LoRA A + small plain frozen heads like sink/weight_proj) into 1 GEMM.
    small_ws = [*lora_as, *(ws[idx] for idx in tiny_slot_indices)]
    small_w_cat = None
    h_cat = None
    h_slices: tuple[torch.Tensor, ...] = ()
    tiny_slices: tuple[torch.Tensor, ...] = ()
    if small_ws:
        small_w_cat = small_ws[0] if len(small_ws) == 1 else torch.cat(small_ws, dim=0)
        small_out_cat = torch.mm(x_2d, small_w_cat.t())
        lora_total = sum(lora_ranks)
        if lora_as:
            h_cat = small_out_cat[:, :lora_total]
            h_slices = (h_cat,) if len(lora_as) == 1 else torch.split(h_cat, lora_ranks, dim=1)
        if tiny_slot_indices:
            tiny_block = small_out_cat[:, lora_total:]
            tiny_slices = (tiny_block,) if len(tiny_slot_indices) == 1 else torch.split(tiny_block, tiny_widths, dim=1)

    lora_first = x_2d.shape[0] >= _LORA_FIRST_MIN_TOKENS
    zero_fwd = (
        _get_zero_scalar(x_2d.device, compute_dtype) if (lora_first and any(s != 1.0 for s in lora_scalings)) else None
    )
    outs: list[torch.Tensor] = []
    for idx, out_f in enumerate(out_widths):
        t_pos = tiny_pos.get(idx)
        if t_pos is not None:
            out = tiny_slices[t_pos]
        elif (l_pos := lora_pos.get(idx)) is not None:
            scaling = lora_scalings[l_pos]
            if lora_first:
                out = _scaled_mm(h_slices[l_pos], lora_bs[l_pos].t(), scaling, zero=zero_fwd)
                out.addmm_(x_2d, ws[idx].t())
            else:
                out = torch.mm(x_2d, ws[idx].t())
                out.addmm_(h_slices[l_pos], lora_bs[l_pos].t(), alpha=scaling)
        else:
            out = torch.mm(x_2d, ws[idx].t())
        outs.append(out.view(*lead_shape, out_f))
    return tuple(outs), x_2d, ws, lora_as, lora_bs, h_cat, small_w_cat


@functools.lru_cache(maxsize=64)
def _resolve_shared_proj_plan(
    slot_meta: tuple[tuple[int, float, torch.dtype | None, torch.dtype | None, int], ...],
):
    tensor_offsets: list[int] = []
    out_widths: list[int] = []
    lora_slot_indices: list[int] = []
    lora_ranks: list[int] = []
    lora_scalings: list[float] = []
    tiny_widths: list[int] = []
    tiny_slot_indices: list[int] = []
    off = 0
    for idx, (out_f, scaling, _a_dtype, _b_dtype, rank) in enumerate(slot_meta):
        tensor_offsets.append(off)
        out_widths.append(out_f)
        if rank > 0:
            lora_slot_indices.append(idx)
            lora_ranks.append(rank)
            lora_scalings.append(scaling)
            off += 3
        else:
            if out_f <= _TINY_PROJ_MAX_OUT:
                tiny_widths.append(out_f)
                tiny_slot_indices.append(idx)
            off += 1
    lora_pos = MappingProxyType({slot_i: pos for pos, slot_i in enumerate(lora_slot_indices)})
    tiny_pos = MappingProxyType({slot_i: pos for pos, slot_i in enumerate(tiny_slot_indices)})
    return (
        tuple(tensor_offsets),
        tuple(out_widths),
        tuple(lora_slot_indices),
        tuple(lora_ranks),
        tuple(lora_scalings),
        lora_pos,
        tuple(tiny_widths),
        tuple(tiny_slot_indices),
        tiny_pos,
        frozenset(tiny_slot_indices),
        len(lora_slot_indices) + len(tiny_slot_indices),
    )


class _FusedSharedInputProjections(torch.autograd.Function):
    """Run multiple frozen-base (with optional PEFT LoRA) projections sharing one input ``x`` in one autograd node:
    packs all LoRA ``A`` and tiny frozen projections into one ``[N, H] @ [H, sum_small]`` pass in forward and backward,
    and accumulates ``grad_x`` in place via ``addmm_`` so only one ``[N, H]`` gradient buffer is ever allocated."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        slot_meta: tuple[tuple[int, float, torch.dtype | None, torch.dtype | None, int], ...],
        compute_dtype: torch.dtype,
        *tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        ctx.set_materialize_grads(False)
        (
            tensor_offsets,
            out_widths,
            lora_slot_indices,
            lora_ranks,
            lora_scalings,
            lora_pos,
            tiny_widths,
            tiny_slot_indices,
            tiny_pos,
            tiny_slot_set,
            n_small_ws,
        ) = _resolve_shared_proj_plan(slot_meta)
        ws_raw = [tensors[off] for off in tensor_offsets]
        lora_as_raw: list[torch.Tensor] = []
        lora_bs_raw: list[torch.Tensor] = []
        any_need_a = False
        any_need_b = False
        needs_grad = ctx.needs_input_grad
        for idx in lora_slot_indices:
            off = tensor_offsets[idx]
            lora_as_raw.append(tensors[off + 1])
            lora_bs_raw.append(tensors[off + 2])
            any_need_a = any_need_a or needs_grad[3 + off + 1]
            any_need_b = any_need_b or needs_grad[3 + off + 2]

        outs, x_2d, ws, lora_as, lora_bs, h_cat, small_w_cat = _run_fused_shared_projections_fwd(
            x,
            ws_raw,
            lora_as_raw,
            lora_bs_raw,
            lora_ranks,
            lora_scalings,
            lora_pos,
            tiny_slot_indices,
            tiny_widths,
            tiny_pos,
            out_widths,
            compute_dtype,
        )

        need_x = needs_grad[0]
        save_b = need_x or any_need_a
        saved_h = h_cat if (any_need_b and h_cat is not None) else None
        saved_small_w = small_w_cat if (need_x and n_small_ws > 1) else None
        ctx.save_for_backward(
            x_2d if any_need_a else None,
            saved_h,
            saved_small_w,
            *(ws if need_x else ()),
            *(lora_as if need_x else ()),
            *(lora_bs if save_b else ()),
        )
        ctx.meta = (
            slot_meta,
            tensor_offsets,
            lora_slot_indices,
            lora_ranks,
            lora_pos,
            tiny_slot_indices,
            tiny_slot_set,
            x.shape,
            x.dtype,
            compute_dtype,
            len(tensors),
            need_x,
            save_b,
        )
        return outs

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs: torch.Tensor | None):
        (
            slot_meta,
            tensor_offsets,
            lora_slot_indices,
            lora_ranks,
            lora_pos,
            tiny_slot_indices,
            tiny_slot_set,
            in_shape,
            x_dtype,
            compute_dtype,
            n_tensors,
            saved_x_weights,
            saved_b_weights,
        ) = ctx.meta
        n_slots = len(slot_meta)
        n_lora = len(lora_slot_indices)
        saved = ctx.saved_tensors
        x_2d = saved[0]
        h_cat = saved[1]
        saved_small_w = saved[2]
        pos_s = 3
        ws = saved[pos_s : pos_s + n_slots] if saved_x_weights else ()
        if saved_x_weights:
            pos_s += n_slots
        lora_as = saved[pos_s : pos_s + n_lora] if saved_x_weights else ()
        if saved_x_weights:
            pos_s += n_lora
        lora_bs = saved[pos_s : pos_s + n_lora] if saved_b_weights else ()

        need_x = ctx.needs_input_grad[0]
        grad_tensors: list[torch.Tensor | None] = [None] * n_tensors
        h_slices = () if h_cat is None else ((h_cat,) if n_lora == 1 else torch.split(h_cat, lora_ranks, dim=1))

        # Pre-count active small backward columns (LoRA dh + tiny dy) so we allocate one packed buffer up front and
        # run grad_b and dh back-to-back per LoRA slot while dy is hot in L2 cache (zero torch.cat launches).
        lora_dh_cols = 0
        tiny_dx_cols = 0
        n_small_slots = 0
        n_rows = 0
        device: torch.device | None = None
        for idx, grad_out in enumerate(grad_outs):
            if grad_out is None:
                continue
            out_f, _, _, _, rank = slot_meta[idx]
            off = tensor_offsets[idx]
            need_a = rank > 0 and ctx.needs_input_grad[3 + off + 1]
            need_b = rank > 0 and ctx.needs_input_grad[3 + off + 2]
            if not (need_x or need_a or need_b):
                continue
            if device is None:
                device = grad_out.device
                n_rows = grad_out.numel() // out_f
            if rank > 0 and (need_a or need_x):
                lora_dh_cols += rank
                n_small_slots += 1
            elif rank == 0 and need_x and idx in tiny_slot_set:
                tiny_dx_cols += out_f
                n_small_slots += 1

        total_small_cols = lora_dh_cols + tiny_dx_cols
        packed_small_dy = (
            torch.empty((n_rows, total_small_cols), device=device, dtype=compute_dtype)
            if total_small_cols > 0 and device is not None and n_small_slots > 1
            else None
        )

        dys: list[torch.Tensor | None] = [None] * n_slots
        active_dh: list[torch.Tensor] = []
        active_a: list[torch.Tensor] = []
        active_tiny_slots: list[int] = []
        active_lora_need_a: list[tuple[int, int, torch.dtype | None]] = []
        all_active_lora_need_a = True
        zero: torch.Tensor | None = None
        lora_col = 0
        tiny_col = lora_dh_cols
        for idx, grad_out in enumerate(grad_outs):
            if grad_out is None:
                continue
            out_f, scaling, a_dtype, b_dtype, rank = slot_meta[idx]
            off = tensor_offsets[idx]
            need_a = rank > 0 and ctx.needs_input_grad[3 + off + 1]
            need_b = rank > 0 and ctx.needs_input_grad[3 + off + 2]
            if not (need_x or need_a or need_b):
                continue
            dy = grad_out.reshape(-1, out_f)
            if dy.dtype != compute_dtype:
                dy = dy.to(compute_dtype)
            if not dy.is_contiguous():
                dy = dy.contiguous()
            if rank > 0:
                pos = lora_pos[idx]
                if need_b:
                    if _supports_fp32_out_mm(dy.device, compute_dtype, b_dtype):
                        gb = _scaled_mm(dy.t(), h_slices[pos], scaling, out_dtype=torch.float32)
                    else:
                        if zero is None and scaling != 1.0:
                            zero = _get_zero_scalar(dy.device, compute_dtype)
                        gb = _scaled_mm(dy.t(), h_slices[pos], scaling, zero=zero)
                        if gb.dtype != b_dtype:
                            gb = gb.to(b_dtype)
                    grad_tensors[off + 2] = gb
                if need_a or need_x:
                    if zero is None and scaling != 1.0:
                        zero = _get_zero_scalar(dy.device, compute_dtype)
                    if packed_small_dy is not None:
                        dh = packed_small_dy[:, lora_col : lora_col + rank]
                        _scaled_mm(dy, lora_bs[pos], scaling, zero=zero, out=dh)
                        lora_col += rank
                    else:
                        dh = _scaled_mm(dy, lora_bs[pos], scaling, zero=zero)
                    active_dh.append(dh)
                    if need_x:
                        active_a.append(lora_as[pos])
                    if need_a:
                        active_lora_need_a.append((len(active_dh) - 1, off + 1, a_dtype))
                    else:
                        all_active_lora_need_a = False
                if need_x:
                    dys[idx] = dy
            elif need_x and idx in tiny_slot_set:
                active_tiny_slots.append(idx)
                if packed_small_dy is not None:
                    packed_small_dy[:, tiny_col : tiny_col + out_f].copy_(dy)
                    tiny_col += out_f
                else:
                    dys[idx] = dy
            elif need_x:
                dys[idx] = dy

        if active_dh and active_lora_need_a:
            if all_active_lora_need_a:
                dh_a = packed_small_dy[:, :lora_dh_cols] if packed_small_dy is not None else active_dh[0]
                ga_ranks = [dh.shape[1] for dh in active_dh]
            else:
                dh_a = (
                    active_dh[active_lora_need_a[0][0]]
                    if len(active_lora_need_a) == 1
                    else torch.cat([active_dh[i] for i, _, _ in active_lora_need_a], dim=1)
                )
                ga_ranks = [active_dh[i].shape[1] for i, _, _ in active_lora_need_a]
            fp32_a = _supports_fp32_out_mm(x_2d.device, compute_dtype, torch.float32) and all(
                a_dtype == torch.float32 for _, _, a_dtype in active_lora_need_a
            )
            ga_cat = torch.mm(dh_a.t(), x_2d, out_dtype=torch.float32) if fp32_a else torch.mm(dh_a.t(), x_2d)
            ga_slices = (ga_cat,) if len(ga_ranks) == 1 else torch.split(ga_cat, ga_ranks, dim=0)
            for (_, grad_idx, a_dtype), ga in zip(active_lora_need_a, ga_slices, strict=True):
                grad_tensors[grad_idx] = ga if ga.dtype == a_dtype else ga.to(a_dtype)

        grad_x = None
        if need_x:
            dy_small = None
            w_small = None
            if total_small_cols > 0:
                if packed_small_dy is not None:
                    dy_small = packed_small_dy
                else:
                    dy_small = active_dh[0] if active_dh else dys[active_tiny_slots[0]]
                if (
                    saved_small_w is not None
                    and len(active_a) == n_lora
                    and len(active_tiny_slots) == len(tiny_slot_indices)
                ):
                    w_small = saved_small_w
                else:
                    small_dx_w = [*active_a, *(ws[idx] for idx in active_tiny_slots)]
                    w_small = small_dx_w[0] if len(small_dx_w) == 1 else torch.cat(small_dx_w, dim=0)
                if n_rows >= _LORA_FIRST_MIN_TOKENS:
                    grad_x = torch.mm(dy_small, w_small)
            for idx, dy in enumerate(dys):
                if dy is None or idx in tiny_slot_set:
                    continue
                if grad_x is None:
                    grad_x = torch.mm(dy, ws[idx])
                else:
                    grad_x.addmm_(dy, ws[idx])
                dys[idx] = None
            if dy_small is not None and n_rows < _LORA_FIRST_MIN_TOKENS:
                if grad_x is None:
                    grad_x = torch.mm(dy_small, w_small)
                else:
                    grad_x.addmm_(dy_small, w_small)
            if grad_x is not None:
                if grad_x.dtype != x_dtype:
                    grad_x = grad_x.to(x_dtype)
                grad_x = grad_x.view(in_shape)

        return (grad_x, None, None, *grad_tensors)


class _ReplaySharedInputProjections(torch.autograd.Function):
    """Pass-2 zero-GEMM replay for :class:`_FusedSharedInputProjections` using exact live-weight backward.

    Packs ``(slot_meta, saved_outs, saved_h_cat)`` into argument 1 so ``*tensors`` stays at offset 3 and
    :meth:`_FusedSharedInputProjections.backward` can run unmodified."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        payload: tuple[
            tuple[tuple[int, float, torch.dtype | None, torch.dtype | None, int], ...],
            list[torch.Tensor | None] | tuple[torch.Tensor | None, ...],
            torch.Tensor | None,
            torch.Tensor | None,
            tuple[torch.Tensor | None, ...] | None,
            tuple[torch.Tensor | None, ...] | None,
        ],
        compute_dtype: torch.dtype,
        *tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        ctx.set_materialize_grads(False)
        slot_meta, saved_outs, saved_h_cat, saved_small_w, saved_la, saved_lb = payload
        (
            tensor_offsets,
            _out_widths,
            lora_slot_indices,
            lora_ranks,
            _lora_scalings,
            lora_pos,
            _tiny_widths,
            tiny_slot_indices,
            _tiny_pos,
            tiny_slot_set,
            n_small_ws,
        ) = _resolve_shared_proj_plan(slot_meta)
        needs_grad = ctx.needs_input_grad
        need_x = needs_grad[0]
        any_need_a = False
        any_need_b = False
        ws_raw = [tensors[off] for off in tensor_offsets]
        lora_as_raw: list[torch.Tensor] = []
        lora_bs_raw: list[torch.Tensor] = []
        for idx in lora_slot_indices:
            off = tensor_offsets[idx]
            lora_as_raw.append(tensors[off + 1])
            lora_bs_raw.append(tensors[off + 2])
            any_need_a = any_need_a or needs_grad[3 + off + 1]
            any_need_b = any_need_b or needs_grad[3 + off + 2]

        x_2d = None
        if any_need_a:
            x_2d = x.reshape(-1, x.shape[-1])
            if x_2d.dtype != compute_dtype:
                x_2d = x_2d.to(compute_dtype)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()

        cur_stream = torch.cuda.current_stream(x.device) if x.is_cuda else None
        save_b = need_x or any_need_a
        ws = [w if w.dtype == compute_dtype else w.to(compute_dtype) for w in ws_raw] if need_x else []
        lora_as: list[torch.Tensor] = []
        if need_x:
            for pos, a in enumerate(lora_as_raw):
                cached_a = saved_la[pos] if (saved_la is not None and pos < len(saved_la)) else None
                if cached_a is not None:
                    if cur_stream is not None and cached_a.is_cuda:
                        cached_a.record_stream(cur_stream)
                    lora_as.append(cached_a)
                else:
                    lora_as.append(a if a.dtype == compute_dtype else a.to(compute_dtype))
        lora_bs: list[torch.Tensor] = []
        if save_b:
            for pos, b in enumerate(lora_bs_raw):
                cached_b = saved_lb[pos] if (saved_lb is not None and pos < len(saved_lb)) else None
                if cached_b is not None:
                    if cur_stream is not None and cached_b.is_cuda:
                        cached_b.record_stream(cur_stream)
                    lora_bs.append(cached_b)
                else:
                    lora_bs.append(b if b.dtype == compute_dtype else b.to(compute_dtype))
        saved_h = None
        if any_need_b and saved_h_cat is not None:
            if cur_stream is not None and saved_h_cat.is_cuda:
                saved_h_cat.record_stream(cur_stream)
            saved_h = saved_h_cat.detach()
        saved_sw = None
        if need_x and n_small_ws > 1 and saved_small_w is not None:
            if cur_stream is not None and saved_small_w.is_cuda:
                saved_small_w.record_stream(cur_stream)
            saved_sw = saved_small_w.detach()
        ctx.save_for_backward(x_2d, saved_h, saved_sw, *ws, *lora_as, *lora_bs)
        ctx.meta = (
            slot_meta,
            tensor_offsets,
            lora_slot_indices,
            lora_ranks,
            lora_pos,
            tiny_slot_indices,
            tiny_slot_set,
            x.shape,
            x.dtype,
            compute_dtype,
            len(tensors),
            need_x,
            save_b,
        )
        out_views: list[torch.Tensor] = []
        for idx, o in enumerate(saved_outs):
            if o is None:
                out_views.append(
                    torch.empty((1,), device=x.device, dtype=compute_dtype).expand(*x.shape[:-1], slot_meta[idx][0])
                )
            else:
                if cur_stream is not None and o.is_cuda:
                    o.record_stream(cur_stream)
                out_views.append(o.detach().view_as(o))
        return tuple(out_views)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs: torch.Tensor | None):
        return _FusedSharedInputProjections.backward(ctx, *grad_outs)


def _reserve_inkling2_proj_replay_bytes(device: torch.device, extra_bytes: int, *, reserve_margin_bytes: int = 0):
    """Reserve Pass-1 attention-projection replay bytes from the shared post-Step-5 persistent-bank pool (falling
    back to the general recompute replay pool on non-frozen-bank BF16 runs)."""
    if extra_bytes <= 0:
        return None
    spare = resolve_post_budget_replay_spare_bytes(device)
    if spare is None:
        return reserve_recompute_replay_bytes(device, extra_bytes, reserve_margin_bytes=reserve_margin_bytes)
    if spare < extra_bytes + reserve_margin_bytes:
        return None
    return reserve_post_budget_replay_bytes(
        device, extra_bytes, reserve_margin_bytes=reserve_margin_bytes, spare_bytes=spare
    )


def _release_inkling2_proj_replay_slot(slot: dict | None) -> None:
    if not slot:
        return
    for entry in slot.values():
        lease = entry[-1] if isinstance(entry, tuple) and entry else None
        if lease is not None:
            lease.release()
    slot.clear()


@contextlib.contextmanager
def _inkling2_proj_replay_scope(attn_mod: nn.Module, *, is_cuda: bool = False, n_tokens: int = _MIN_REPLAY_TOKENS):
    scope = active_recompute_scope()
    if (
        scope is None
        or not scope.is_reentrant
        or not scope.grad_enabled
        or not uses_direct_flash_replay()
        or (is_cuda and n_tokens < _MIN_REPLAY_TOKENS)
        or torch.compiler.is_compiling()
        or torch.is_inference_mode_enabled()
        or (is_cuda and is_cuda_stream_capturing())
    ):
        yield None, False
        return
    slot = scope.slot(attn_mod, "attn_proj_replay")
    is_recompute = scope.is_recompute
    try:
        yield slot, is_recompute
    except BaseException:
        if not is_recompute:
            _release_inkling2_proj_replay_slot(slot)
        raise
    finally:
        if is_recompute:
            _release_inkling2_proj_replay_slot(slot)


def _apply_fused_frozen_base_lora_linear(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    lora_a_weight: torch.Tensor,
    lora_b_weight: torch.Tensor,
    scaling: float,
    compute_dtype: torch.dtype,
    *,
    replay_slot: dict | None = None,
    replay_key: str = "",
    is_recompute: bool = False,
    reserve_margin_bytes: int = 0,
) -> torch.Tensor:
    if not torch.is_grad_enabled():
        out, _x_2d, h, _w, a_cast, b_cast = _run_fused_frozen_base_lora_fwd(
            x, base_weight, lora_a_weight, lora_b_weight, scaling, compute_dtype
        )
        if replay_slot is not None and not is_recompute and replay_key:
            prev_entry = replay_slot.pop(replay_key, None)
            if prev_entry is not None and prev_entry[-1] is not None:
                prev_entry[-1].release()
            # Never stash aliasing views of live parameters (FSDP2 safety): only keep fresh cast copies.
            stashed_a = a_cast.detach() if lora_a_weight.dtype != compute_dtype else None
            stashed_b = b_cast.detach() if lora_b_weight.dtype != compute_dtype else None
            stash_bytes = (
                out.nbytes
                + h.nbytes
                + (0 if stashed_a is None else stashed_a.nbytes)
                + (0 if stashed_b is None else stashed_b.nbytes)
            )
            lease = _reserve_inkling2_proj_replay_bytes(
                x.device, stash_bytes, reserve_margin_bytes=reserve_margin_bytes
            )
            if lease is not None:
                w_sig = (_weight_cast_sig(lora_a_weight), _weight_cast_sig(lora_b_weight))
                replay_slot[replay_key] = (
                    out.detach(),
                    h.detach(),
                    scaling,
                    compute_dtype,
                    (stashed_a, stashed_b, w_sig),
                    lease,
                )
        return out
    if replay_slot is not None and is_recompute and replay_key:
        entry = replay_slot.pop(replay_key, None)
        if entry is not None:
            saved_out, saved_h, saved_scaling, saved_dtype, saved_w_cache, lease = entry
            if lease is not None:
                lease.release()
            saved_a, saved_b, saved_w_sig = saved_w_cache
            live_w_sig = (_weight_cast_sig(lora_a_weight), _weight_cast_sig(lora_b_weight))
            if (
                saved_w_sig == live_w_sig
                and (x.requires_grad or lora_a_weight.requires_grad or lora_b_weight.requires_grad)
                and saved_scaling == scaling
                and saved_dtype == compute_dtype
                and saved_out.shape == (*x.shape[:-1], base_weight.shape[0])
                and saved_out.dtype == compute_dtype
                and saved_out.device == x.device
                and saved_h.shape == (x.numel() // x.shape[-1], lora_a_weight.shape[0])
                and saved_h.dtype == compute_dtype
                and saved_h.device == x.device
            ):
                return _ReplayFrozenBaseLoraLinear.apply(
                    x,
                    base_weight,
                    lora_a_weight,
                    lora_b_weight,
                    scaling,
                    compute_dtype,
                    saved_out,
                    saved_h,
                    saved_a,
                    saved_b,
                )
    return _FusedFrozenBaseLoraLinear.apply(x, base_weight, lora_a_weight, lora_b_weight, scaling, compute_dtype)


def _apply_fused_shared_projections(
    x: torch.Tensor,
    specs: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, torch.dtype]],
    *,
    replay_slot: dict | None = None,
    replay_key: str = "",
    is_recompute: bool = False,
    reserve_margin_bytes: int = 0,
    slot_tag: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, ...]:
    compute_dtype = specs[0][4]
    if not torch.is_grad_enabled():
        ws_raw: list[torch.Tensor] = []
        lora_as_raw: list[torch.Tensor] = []
        lora_bs_raw: list[torch.Tensor] = []
        lora_ranks: list[int] = []
        lora_scalings: list[float] = []
        lora_pos: dict[int, int] = {}
        tiny_slot_indices: list[int] = []
        tiny_widths: list[int] = []
        tiny_pos: dict[int, int] = {}
        out_widths: list[int] = []
        for idx, (base_w, lora_a_w, lora_b_w, scaling, _) in enumerate(specs):
            out_f = base_w.shape[0]
            ws_raw.append(base_w)
            out_widths.append(out_f)
            if lora_a_w is not None and lora_b_w is not None:
                lora_pos[idx] = len(lora_as_raw)
                lora_as_raw.append(lora_a_w)
                lora_bs_raw.append(lora_b_w)
                lora_ranks.append(lora_a_w.shape[0])
                lora_scalings.append(scaling)
            elif out_f <= _TINY_PROJ_MAX_OUT:
                tiny_pos[idx] = len(tiny_slot_indices)
                tiny_slot_indices.append(idx)
                tiny_widths.append(out_f)
        outs, _x_2d, _ws, la_cast, lb_cast, h_cat, small_w_cat = _run_fused_shared_projections_fwd(
            x,
            ws_raw,
            lora_as_raw,
            lora_bs_raw,
            lora_ranks,
            lora_scalings,
            lora_pos,
            tiny_slot_indices,
            tiny_widths,
            tiny_pos,
            out_widths,
            compute_dtype,
        )
        if replay_slot is not None and not is_recompute and replay_key:
            prev_entry = replay_slot.pop(replay_key, None)
            if prev_entry is not None and prev_entry[-1] is not None:
                prev_entry[-1].release()
            # Never stash aliasing views of live parameters (FSDP2 safety): only keep fresh cast copies and cat buffers.
            stashed_la = tuple(
                a.detach() if raw.dtype != compute_dtype else None for raw, a in zip(lora_as_raw, la_cast, strict=True)
            )
            stashed_lb = tuple(
                b.detach() if raw.dtype != compute_dtype else None for raw, b in zip(lora_bs_raw, lb_cast, strict=True)
            )
            stashed_sw = (
                small_w_cat.detach()
                if (small_w_cat is not None and (len(lora_as_raw) + len(tiny_slot_indices)) > 1)
                else None
            )
            stash_bytes = (
                sum(o.nbytes for o in outs)
                + (0 if h_cat is None else h_cat.nbytes)
                + (0 if stashed_sw is None else stashed_sw.nbytes)
                + sum(0 if t is None else t.nbytes for t in stashed_la)
                + sum(0 if t is None else t.nbytes for t in stashed_lb)
            )
            lease = _reserve_inkling2_proj_replay_bytes(
                x.device, stash_bytes, reserve_margin_bytes=reserve_margin_bytes
            )
            if lease is not None:
                stash_meta = tuple(
                    (base_w.shape[0], scaling, lora_a_w.dtype, lora_b_w.dtype, lora_a_w.shape[0])
                    if (lora_a_w is not None and lora_b_w is not None)
                    else (base_w.shape[0], 0.0, None, None, 0)
                    for base_w, lora_a_w, lora_b_w, scaling, _ in specs
                )
                w_sig = (
                    tuple(_weight_cast_sig(t) for t in lora_as_raw),
                    tuple(_weight_cast_sig(t) for t in lora_bs_raw),
                    tuple(_weight_cast_sig(ws_raw[idx]) for idx in tiny_slot_indices),
                )
                # Keep indices 0 (outs), 5 (evicted_keys), and -1 (lease) stable for _apply_head_norm_transposed.
                replay_slot[replay_key] = (
                    [o.detach() for o in outs],
                    None if h_cat is None else h_cat.detach(),
                    stash_meta,
                    compute_dtype,
                    x.shape,
                    {},
                    slot_tag,
                    (stashed_sw, stashed_la, stashed_lb, w_sig),
                    lease,
                )
        return outs

    slot_meta: list[tuple[int, float, torch.dtype | None, torch.dtype | None, int]] = []
    tensors: list[torch.Tensor] = []
    live_la: list[torch.Tensor] = []
    live_lb: list[torch.Tensor] = []
    live_tiny_w: list[torch.Tensor] = []
    for base_w, lora_a_w, lora_b_w, scaling, _ in specs:
        if lora_a_w is not None and lora_b_w is not None:
            slot_meta.append((base_w.shape[0], scaling, lora_a_w.dtype, lora_b_w.dtype, lora_a_w.shape[0]))
            tensors.extend((base_w, lora_a_w, lora_b_w))
            live_la.append(lora_a_w)
            live_lb.append(lora_b_w)
        else:
            slot_meta.append((base_w.shape[0], 0.0, None, None, 0))
            tensors.append(base_w)
            if base_w.shape[0] <= _TINY_PROJ_MAX_OUT:
                live_tiny_w.append(base_w)
    slot_meta_t = tuple(slot_meta)
    if replay_slot is not None and is_recompute and replay_key:
        entry = replay_slot.pop(replay_key, None)
        if entry is not None:
            (
                saved_outs,
                saved_h_cat,
                saved_meta,
                saved_dtype,
                saved_x_shape,
                evicted_keys,
                saved_tag,
                saved_w_cache,
                lease,
            ) = entry
            if lease is not None:
                lease.release()
            saved_sw, saved_la, saved_lb, saved_w_sig = saved_w_cache
            live_w_sig = (
                tuple(_weight_cast_sig(t) for t in live_la),
                tuple(_weight_cast_sig(t) for t in live_lb),
                tuple(_weight_cast_sig(t) for t in live_tiny_w),
            )
            if (
                saved_w_sig == live_w_sig
                and (x.requires_grad or any(t.requires_grad for t in tensors))
                and saved_meta == slot_meta_t
                and saved_tag == slot_tag
                and saved_dtype == compute_dtype
                and saved_x_shape == x.shape
                and len(saved_outs) == len(specs)
                and (not evicted_keys or not torch.is_anomaly_enabled())
                and all(
                    (o is None and idx in evicted_keys)
                    or (o is not None and o.device == x.device and o.dtype == compute_dtype)
                    for idx, o in enumerate(saved_outs)
                )
                and (saved_h_cat is None or (saved_h_cat.device == x.device and saved_h_cat.dtype == compute_dtype))
            ):
                return _ReplaySharedInputProjections.apply(
                    x,
                    (slot_meta_t, saved_outs, saved_h_cat, saved_sw, saved_la, saved_lb),
                    compute_dtype,
                    *tensors,
                )
    return _FusedSharedInputProjections.apply(x, slot_meta_t, compute_dtype, *tensors)


def _apply_maybe_fused_lora_linear(
    linear: nn.Module,
    x: torch.Tensor,
    *,
    autocast_dtype: torch.dtype | None | bool = False,
    checked_fsdp_groups: set[int] | None = None,
) -> torch.Tensor:
    params = _extract_fused_lora_params(
        linear, x, autocast_dtype=autocast_dtype, checked_fsdp_groups=checked_fsdp_groups
    )
    if params is not None:
        return _apply_fused_frozen_base_lora_linear(x, *params)
    return linear(x)


def _resolve_l2_clip_norm_args(
    norm: torch.nn.Module,
    states_shape: tuple[int, ...],
    position_ids: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
    states_probe: torch.Tensor | None = None,
) -> tuple[float, torch.Tensor | None, torch.Tensor | None, float, float, bool] | None:
    """Resolve fused ``L2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip`` args when ``norm`` is hook-free and
    supported, else ``None``."""
    if _has_module_hooks(norm) or len(states_shape) != 4:
        return None
    if states_probe is None:
        if device.type != "cuda" or dtype not in _FUSED_DTYPES or states_shape[-1] == 0:
            return None
        probe = torch.empty((1,), device=device, dtype=dtype).expand(states_shape)
    else:
        probe = states_probe
    norm_t = type(norm)
    if norm_t in _LOG_SCALED_L2_CLIP_TYPES or (
        getattr(norm, "log_scale", None) is not None
        and getattr(norm, "l2_clip", None) is not None
        and getattr(norm, "scale", None) is not None
    ):
        scale = norm.scale
        if (
            not _has_module_hooks(norm.l2_clip)
            and not _has_module_hooks(norm.log_scale)
            and scale.ndim == 2
            and states_shape[2] == scale.shape[0]
            and states_shape[3] == scale.shape[1]
            and position_ids is not None
            and position_ids.ndim == 2
            and position_ids.shape[1] == states_shape[1]
            and position_ids.shape[0] in (1, states_shape[0])
            and supports_fused_inkling2_norm(probe, scale, position_ids)
        ):
            return (
                float(norm.l2_clip.threshold),
                scale,
                position_ids,
                float(norm.log_scale.log_scaling_alpha),
                float(norm.log_scale.log_scaling_n_floor),
                bool(getattr(position_ids, POSITION_IS_ARANGE_ATTR, False)),
            )
    elif norm_t in _SCALED_L2_CLIP_TYPES or (
        getattr(norm, "log_scale", None) is None
        and getattr(norm, "scale", None) is not None
        and getattr(norm, "threshold", None) is not None
    ):
        scale = norm.scale
        if (
            scale.ndim == 2
            and states_shape[2] == scale.shape[0]
            and states_shape[3] == scale.shape[1]
            and supports_fused_inkling2_norm(probe, scale)
        ):
            return float(norm.threshold), scale, None, 0.0, 1.0, False
    elif (
        norm_t in _L2_CLIP_TYPES
        or (
            getattr(norm, "log_scale", None) is None
            and getattr(norm, "scale", None) is None
            and getattr(norm, "threshold", None) is not None
        )
    ) and supports_fused_inkling2_norm(probe):
        return float(norm.threshold), None, None, 0.0, 1.0, False
    return None


def _l2_clip_replay_signature(
    norm: torch.nn.Module,
    scale: torch.Tensor | None,
    pos_ids: torch.Tensor | None,
    th: float,
    al: float,
    nf: float,
    pos_is_arange: bool,
    states_shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple:
    # Omit id()/data_ptr() on FSDP2-managed params (reshard_after_forward reallocates buffers between Pass 1 and 2).
    scale_sig = None if scale is None else (scale.shape, scale.dtype, scale.device, scale._version)
    pos_sig = (
        None if pos_ids is None else (pos_ids.shape, pos_ids.dtype, pos_ids.device, pos_ids._version, pos_is_arange)
    )
    return (id(norm), scale_sig, pos_sig, th, al, nf, states_shape, device, dtype)


def _is_l2_clip_replay_entry_valid(
    entry: tuple | None,
    norm: torch.nn.Module,
    states_shape: tuple[int, ...],
    position_ids: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
) -> bool:
    if entry is None or torch.is_anomaly_enabled():
        return False
    args = _resolve_l2_clip_norm_args(norm, states_shape, position_ids, device, dtype)
    if args is None:
        return False
    th, scale, pos_ids, al, nf, pos_is_arange = args
    if (scale is not None and scale.requires_grad) or (pos_ids is not None and al < 0.0) or th <= 0.0:
        return False
    saved_out, saved_norm, _meta, saved_sig, _lease = entry
    live_sig = _l2_clip_replay_signature(norm, scale, pos_ids, th, al, nf, pos_is_arange, states_shape, device, dtype)
    return (
        saved_sig == live_sig
        and saved_out.is_contiguous()
        and saved_norm.is_contiguous()
        and saved_out.device == device
        and saved_out.dtype == dtype
        and saved_norm.device == device
    )


def _apply_head_norm_transposed(
    norm: torch.nn.Module,
    states: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    *,
    contiguous_fallback: bool = False,
    replay_slot: dict | None = None,
    replay_key: str = "",
    is_recompute: bool = False,
    reserve_margin_bytes: int = 0,
    evict_shared_slot: int = -1,
) -> torch.Tensor:
    """Apply an Inkling 2 L2-clip norm to ``[B, L, H, D]`` and emit contiguous ``[B, H, L, D]`` in one kernel."""
    args = _resolve_l2_clip_norm_args(
        norm, tuple(states.shape), position_ids, states.device, states.dtype, states_probe=states
    )
    if args is not None:
        th, scale, pos_ids, al, nf, pos_is_arange = args
        if not torch.is_grad_enabled() and replay_slot is not None and not is_recompute and replay_key:
            norm_slot: list[tuple[torch.Tensor, tuple] | None] = [None]
            out = fused_l2_clip(
                states,
                th,
                scale,
                pos_ids,
                al,
                nf,
                transpose_out=True,
                position_is_arange=pos_is_arange,
                norm_slot=norm_slot,
            )
            if norm_slot[0] is not None:
                norm_buf, meta = norm_slot[0]
                prev_entry = replay_slot.pop(replay_key, None)
                if prev_entry is not None and prev_entry[-1] is not None:
                    prev_entry[-1].release()
                evicted_bytes = 0
                can_evict = False
                shared_entry = replay_slot.get("shared") if evict_shared_slot >= 0 else None
                if shared_entry is not None:
                    shared_outs = shared_entry[0]
                    if evict_shared_slot < len(shared_outs) and shared_outs[evict_shared_slot] is not None:
                        evicted_t = shared_outs[evict_shared_slot]
                        can_evict = True
                        if evicted_t._base is None or evicted_t.untyped_storage().nbytes == evicted_t.nbytes:
                            evicted_bytes = evicted_t.nbytes
                delta_bytes = out.nbytes + norm_buf.nbytes - evicted_bytes
                if delta_bytes <= 0:
                    lease = None
                    budget_ok = True
                else:
                    lease = _reserve_inkling2_proj_replay_bytes(
                        out.device, delta_bytes, reserve_margin_bytes=reserve_margin_bytes
                    )
                    budget_ok = lease is not None
                if budget_ok:
                    if can_evict and shared_entry is not None:
                        shared_entry[0][evict_shared_slot] = None
                        shared_entry[5][evict_shared_slot] = replay_key
                    sig = _l2_clip_replay_signature(
                        norm,
                        scale,
                        pos_ids,
                        th,
                        al,
                        nf,
                        pos_is_arange,
                        tuple(states.shape),
                        states.device,
                        states.dtype,
                    )
                    replay_slot[replay_key] = (out.detach(), norm_buf, meta, sig, lease)
            return out
        if torch.is_grad_enabled() and replay_slot is not None and is_recompute and replay_key:
            entry = replay_slot.pop(replay_key, None)
            if entry is not None:
                saved_out, saved_norm, meta, saved_sig, lease = entry
                if lease is not None:
                    lease.release()
                live_sig = _l2_clip_replay_signature(
                    norm, scale, pos_ids, th, al, nf, pos_is_arange, tuple(states.shape), states.device, states.dtype
                )
                if (
                    not torch.is_anomaly_enabled()
                    and (scale is None or not scale.requires_grad)
                    and (pos_ids is None or al >= 0.0)
                    and th > 0.0
                    and saved_sig == live_sig
                    and saved_out.is_contiguous()
                    and saved_norm.is_contiguous()
                    and saved_out.device == states.device
                    and saved_out.dtype == states.dtype
                    and saved_norm.device == states.device
                ):
                    return replay_fused_l2_clip(states, saved_out, saved_norm, meta, scale=scale, position_ids=pos_ids)
        return fused_l2_clip(states, th, scale, pos_ids, al, nf, transpose_out=True, position_is_arange=pos_is_arange)
    out = (norm(states, position_ids) if position_ids is not None else norm(states)).transpose(1, 2)
    return out.contiguous() if contiguous_fallback else out


def _relative_position_bias_from_states(
    rel_mod: nn.Module,
    relative_states: torch.Tensor,
    position_ids,
    *,
    triton_attn_ok: bool | None = None,
    replay_slot: dict | None = None,
    replay_key: str = "",
    is_recompute: bool = False,
    reserve_margin_bytes: int = 0,
    evict_shared_slot: int = -1,
) -> torch.Tensor | FactorizedRelativeBias:
    """Normalize ``[B, L, H, d_rel]`` relative states and emit either factorized or compact ``[B, H, L, extent]``."""
    if rel_mod.proj.ndim == 2:
        normed = _apply_head_norm_transposed(
            rel_mod.norm,
            relative_states,
            position_ids,
            contiguous_fallback=True,
            replay_slot=replay_slot,
            replay_key=replay_key,
            is_recompute=is_recompute,
            reserve_margin_bytes=reserve_margin_bytes,
            evict_shared_slot=evict_shared_slot,
        )
        # Under uncheckpointed layers (active_recompute_scope() is None) or during AdaptiveStepProbe measurement,
        # factorize the relative bias unconditionally so ctx saves only [B, H, L, d_rel] (32x smaller than dense
        # [B, H, L, 1024]), roughly halving per-layer uncheckpointed activation memory across 48 layers.
        force_factorized = torch.is_grad_enabled() and (active_recompute_scope() is None or is_adaptive_probe_active())
        if (
            getattr(rel_mod, "emits_factorized_logits", False)
            and normed.is_cuda
            and rel_mod.proj.device == normed.device
            and normed.dtype == rel_mod.proj.dtype
            and not hasattr(rel_mod.proj, "_local_tensor")
            and (uses_fused_inkling2_attention() if triton_attn_ok is None else triton_attn_ok)
            and (
                force_factorized
                or should_factorize_relative_bias(
                    normed.shape[0],
                    normed.shape[1],
                    normed.shape[2],
                    rel_mod.proj.shape[1],
                    normed.element_size(),
                    device=normed.device,
                )
            )
        ):
            return FactorizedRelativeBias(normed, rel_mod.proj)
        return normed @ rel_mod.proj
    relative_states = rel_mod.norm(relative_states, position_ids)
    return (relative_states @ rel_mod.proj).transpose(1, 2)


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = _apply_maybe_fused_lora_linear(self.linear, hidden_states).view(
            *hidden_states.shape[:-1], self.num_heads, -1
        )
        return _relative_position_bias_from_states(self, relative_states, position_ids)

    return forward


def _apply_rms_norm_cast(norm: nn.Module, hidden_states: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Apply ``Inkling2RMSNorm`` and cast to ``out_dtype`` in one Triton pass without an fp32 intermediate."""
    if (
        isinstance(norm, _RMS_NORM_TYPES)
        and not _has_module_hooks(norm)
        and norm.weight is not None
        and out_dtype in _FUSED_DTYPES
        and supports_fused_rms_norm(hidden_states, norm.weight)
    ):
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
        return fused_rms_norm(hidden_states, norm.weight, eps, casting_mode="gemma", out_dtype=out_dtype)
    return norm(hidden_states).to(out_dtype)


def _can_fuse_residual_rms_norm_cast(
    residual_mod: nn.Module,
    norms: tuple[nn.Module, ...],
    blocks: tuple[torch.Tensor, ...],
    partial_block_states: torch.Tensor,
    out_dtype: torch.dtype,
) -> tuple[float, float, torch.Tensor, tuple[torch.Tensor, ...]] | None:
    """Return ``(res_eps, norm_eps, queries, norm_weights)`` when fused residual+RMSNorm+cast applies, else None."""
    if (
        isinstance(residual_mod, _BLOCK_RESIDUAL_TYPES)
        and not _has_module_hooks(residual_mod)
        and not _has_module_hooks(residual_mod.norm)
        and (res_eps := _unweighted_norm_eps(residual_mod.norm)) is not None
        and all(isinstance(n, _RMS_NORM_TYPES) and not _has_module_hooks(n) and n.weight is not None for n in norms)
    ):
        eps0 = getattr(norms[0], "variance_epsilon", getattr(norms[0], "eps", 1e-6))
        if len(norms) == 1 or all(getattr(n, "variance_epsilon", getattr(n, "eps", 1e-6)) == eps0 for n in norms[1:]):
            queries = residual_mod.query.view(-1, partial_block_states.shape[-1])
            norm_weights = tuple(n.weight for n in norms)
            if supports_fused_residual_blocks_rms_norm(blocks, partial_block_states, queries, norm_weights, out_dtype):
                return res_eps, eps0, queries, norm_weights
    return None


def _get_stacked_norm_weights(residual_mod: nn.Module, norm_weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Stack multi-query norm weights, caching the stacked tensor when all weights are frozen and unchanged."""
    if len(norm_weights) == 1:
        return norm_weights[0].unsqueeze(0)
    if not any(w.requires_grad for w in norm_weights) and not (norm_weights[0].is_cuda and is_cuda_stream_capturing()):
        key = tuple((id(w), w.data_ptr(), w._version, w.device, w.dtype, w.shape, w.stride()) for w in norm_weights)
        cached = getattr(residual_mod, "_inkling2_stacked_norm_w", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        stacked = torch.stack(norm_weights, dim=0)
        residual_mod._inkling2_stacked_norm_w = (key, stacked)
        return stacked
    return torch.stack(norm_weights, dim=0)


def _apply_residual_rms_norm_cast(
    residual_mod: nn.Module,
    norms: tuple[nn.Module, ...],
    blocks: tuple[torch.Tensor, ...],
    partial_block_states: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    skip_dxp_box: list[torch.Tensor | None] | None = None,
    accum_dx_blocks_box: list[list[torch.Tensor | None] | None] | None = None,
    emit_dx_blocks_box: list[list[torch.Tensor | None] | None] | None = None,
    emit_block_grad_mask: int = 0,
    emit_last_skip_box: list[torch.Tensor | None] | None = None,
    prechecked_spec: tuple[float, float, torch.Tensor, tuple[torch.Tensor, ...]] | None = None,
    replay_slot: dict | None = None,
    replay_key: str = "",
    is_recompute: bool = False,
    reserve_margin_bytes: int = 0,
    min_replay_blocks: int = 2,
) -> tuple[tuple[torch.Tensor, ...], bool]:
    """Fuse ``BlockAttentionResidual`` with ``Inkling2RMSNorm`` + output cast; returns ``(outputs, fused_used)``."""
    spec = (
        prechecked_spec
        if prechecked_spec is not None
        else _can_fuse_residual_rms_norm_cast(residual_mod, norms, blocks, partial_block_states, out_dtype)
    )
    if spec is not None:
        res_eps, norm_eps, queries, norm_weights = spec
        stacked_w = _get_stacked_norm_weights(residual_mod, norm_weights)
        if (
            not torch.is_grad_enabled()
            and replay_slot is not None
            and not is_recompute
            and replay_key
            and len(blocks) >= min_replay_blocks
        ):
            stats_slot: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None]
            out = fused_attention_residual_blocks_rms_norm(
                partial_block_states,
                queries,
                stacked_w,
                res_eps,
                norm_eps,
                out_dtype,
                *blocks,
                stats_slot=stats_slot,
            )
            if stats_slot[0] is not None:
                rstd, logits, weights, out_rstd = stats_slot[0]
                prev_entry = replay_slot.pop(replay_key, None)
                if prev_entry is not None and prev_entry[-1] is not None:
                    prev_entry[-1].release()
                stash_bytes = out.nbytes + rstd.nbytes + logits.nbytes + weights.nbytes + out_rstd.nbytes
                lease = _reserve_inkling2_proj_replay_bytes(
                    out.device, stash_bytes, reserve_margin_bytes=reserve_margin_bytes
                )
                if lease is not None:
                    sig = (
                        res_eps,
                        norm_eps,
                        out_dtype,
                        len(blocks),
                        tuple(b.dtype for b in blocks),
                        partial_block_states.shape,
                        partial_block_states.dtype,
                        partial_block_states.device,
                        queries.shape,
                        queries.dtype,
                        queries._version,
                        stacked_w.shape,
                        stacked_w.dtype,
                        tuple(w._version for w in norm_weights),
                    )
                    replay_slot[replay_key] = (out.detach(), rstd, logits, weights, out_rstd, sig, lease)
            return out.unbind(0), True
        if torch.is_grad_enabled() and replay_slot is not None and is_recompute and replay_key:
            entry = replay_slot.pop(replay_key, None)
            if entry is not None:
                saved_out, rstd, logits, weights, out_rstd, saved_sig, lease = entry
                if lease is not None:
                    lease.release()
                live_sig = (
                    res_eps,
                    norm_eps,
                    out_dtype,
                    len(blocks),
                    tuple(b.dtype for b in blocks),
                    partial_block_states.shape,
                    partial_block_states.dtype,
                    partial_block_states.device,
                    queries.shape,
                    queries.dtype,
                    queries._version,
                    stacked_w.shape,
                    stacked_w.dtype,
                    tuple(w._version for w in norm_weights),
                )
                if (
                    not torch.is_anomaly_enabled()
                    and saved_sig == live_sig
                    and saved_out.device == partial_block_states.device
                    and saved_out.dtype == out_dtype
                    and all(
                        b.shape == partial_block_states.shape and b.device == partial_block_states.device
                        for b in blocks
                    )
                ):
                    out = replay_attention_residual_blocks_rms_norm(
                        partial_block_states,
                        queries,
                        stacked_w,
                        saved_out,
                        rstd,
                        logits,
                        weights,
                        out_rstd,
                        out_dtype,
                        *blocks,
                        skip_dxp_box=skip_dxp_box,
                        accum_dx_blocks_box=accum_dx_blocks_box,
                        emit_dx_blocks_box=emit_dx_blocks_box,
                        emit_block_grad_mask=emit_block_grad_mask,
                        emit_last_skip_box=emit_last_skip_box,
                    )
                    return out.unbind(0), True
        out = fused_attention_residual_blocks_rms_norm(
            partial_block_states,
            queries,
            stacked_w,
            res_eps,
            norm_eps,
            out_dtype,
            *blocks,
            skip_dxp_box=skip_dxp_box,
            accum_dx_blocks_box=accum_dx_blocks_box,
            emit_dx_blocks_box=emit_dx_blocks_box,
            emit_block_grad_mask=emit_block_grad_mask,
            emit_last_skip_box=emit_last_skip_box,
        )
        return out.unbind(0), True
    res = residual_mod(blocks, partial_block_states)
    return tuple(_apply_rms_norm_cast(norm, state, out_dtype) for norm, state in zip(norms, res, strict=True)), False


def _apply_post_conv_residual(
    conv: nn.Module,
    hidden_states: torch.Tensor,
    add_residual: torch.Tensor | None,
    out_dtype: torch.dtype,
    *,
    cache,
    conv_mask: torch.Tensor | None,
    extra: dict,
    skip_add_res_grad_box: list[torch.Tensor | None] | None = None,
    skip_fwd_kernel: bool = False,
) -> torch.Tensor:
    """Fuse ``post_attention_convolution`` / ``post_mlp_convolution`` with the fp32 residual add and output cast."""
    if (
        cache is None
        and extra.get("seq_idx") is None
        and isinstance(conv, _SHORT_CONV_TYPES)
        and type(conv.conv1d) is nn.Conv1d
        and not _has_module_hooks(conv)
        and not _has_module_hooks(conv.conv1d)
        and out_dtype in _FUSED_DTYPES
        and (add_residual is None or add_residual.shape == hidden_states.shape)
    ):
        positions = _resolve_conv_positions(conv, hidden_states)
        weight = conv.conv1d.weight.squeeze(1)
        bias = conv.conv1d.bias
        mask_ok = (
            conv_mask is None
            or (conv_mask.is_cuda and conv_mask.numel() == hidden_states.shape[0] * hidden_states.shape[1])
        ) and (positions is None or positions.is_cuda)
        tensors = (
            hidden_states,
            weight,
            *(() if bias is None else (bias,)),
            *(() if add_residual is None else (add_residual,)),
        )
        if mask_ok and supports_fused_short_conv(*tensors):
            defer_res = skip_add_res_grad_box is not None and add_residual is not None
            return fused_static_short_conv(
                hidden_states,
                weight,
                bias,
                conv_mask,
                positions,
                add_residual=add_residual.detach() if defer_res else add_residual,
                out_dtype=out_dtype,
                skip_add_res_grad_box=skip_add_res_grad_box if defer_res else None,
                skip_fwd_kernel=skip_fwd_kernel,
            )
    out = conv(hidden_states, cache=cache, conv_mask=conv_mask, **extra)
    if add_residual is None:
        return out.to(out_dtype)
    return (add_residual.float() + out.float()).to(out_dtype)


def _cached_mlp_frozen_banks(mlp: nn.Module) -> tuple[object, ...]:
    """Return cached ``(gate_up_proj[, down_proj])`` ``FrozenExpertBank`` descriptors, invalidated if buffers move."""
    if (
        not getattr(mlp, "has_frozen_banks", False)
        or not getattr(mlp, "_use_grouped_mm", False)
        or not hasattr(mlp, "build_frozen_bank")
    ):
        return ()
    cached = getattr(mlp, "_inkling2_prefetch_banks_cache", None)
    bufs = mlp._buffers
    if cached is not None:
        buf_keys, banks = cached
        if all(
            bufs.get(dk) is bank.data and bufs.get(sk) is bank.scales and bufs.get(gk) is bank.global_scale
            for (dk, sk, gk), bank in zip(buf_keys, banks, strict=True)
        ):
            return banks
    formats = getattr(mlp, "_frozen_formats", None)
    names = ("gate_up_proj", "down_proj") if (formats is None or "down_proj" in formats) else ("gate_up_proj",)
    buf_keys = tuple((f"{name}_frozen_data", f"{name}_frozen_scales", f"{name}_frozen_global") for name in names)
    banks = tuple(mlp.build_frozen_bank(name) for name in names)
    mlp._inkling2_prefetch_banks_cache = (buf_keys, banks)
    return banks


def _can_replay_mlp_frozen_banks(mlp: nn.Module) -> bool:
    """True when ``mlp`` uses EP>1 grouped frozen banks with zero dropout so Pass-2 inputs match Pass-1 exactly."""
    if not (
        uses_frozen_bank_output_replay()
        and getattr(mlp, "has_frozen_banks", False)
        and getattr(mlp, "_use_grouped_mm", False)
        and getattr(mlp, "ep_size", 1) > 1
    ):
        return False
    dropout = getattr(mlp, "expert_lora_dropout", None)
    return (
        dropout is None
        or isinstance(dropout, nn.Identity)
        or (isinstance(dropout, nn.modules.dropout._DropoutNd) and dropout.p == 0.0)
    )


def _maybe_prefetch_mlp_frozen_banks(
    mlp: nn.Module,
    dtype: torch.dtype,
    n_tokens: int,
    *,
    extra_headroom_bytes: int = 0,
    dual_extra_headroom_bytes: int = 0,
    banks: tuple[object, ...] | None = None,
    clear_existing: bool = True,
    fallback_smaller: bool = False,
    chain_from_bank=None,
) -> tuple[bool, tuple[object, ...], object | None]:
    """Overlap frozen ``gate_up_proj`` (+ ``down_proj`` when headroom permits) dequantization on a side stream with
    preceding attention, layernorm, router, DeepEP dispatch, and token permute."""
    if banks is None:
        banks = _cached_mlp_frozen_banks(mlp)
        if not banks:
            return False, (), None
    gate_up_ref = banks[0]
    launched, retry_banks = try_prefetch_frozen_banks(
        banks,
        dtype,
        n_tokens=n_tokens,
        extra_headroom_bytes=extra_headroom_bytes,
        dual_extra_headroom_bytes=dual_extra_headroom_bytes,
        clear_existing=clear_existing,
        fallback_smaller=fallback_smaller,
        chain_from_bank=chain_from_bank,
    )
    return launched > 0, retry_banks, gate_up_ref


def _can_fuse_residual_site_structural(
    residual_mod: nn.Module,
    norms: tuple[nn.Module, ...],
    device: torch.device,
    hidden: int,
    *,
    fsdp_owned_param_ids: frozenset[int] = frozenset(),
) -> bool:
    if (
        not isinstance(residual_mod, _BLOCK_RESIDUAL_TYPES)
        or _has_module_hooks(residual_mod)
        or _has_module_hooks(residual_mod.norm)
        or _unweighted_norm_eps(residual_mod.norm) is None
    ):
        return False
    q = residual_mod.query
    if (
        q.device != device
        or q.dtype not in _FUSED_DTYPES
        or q.numel() != len(norms) * hidden
        or (hasattr(q, "_local_tensor") and id(q) not in fsdp_owned_param_ids)
    ):
        return False
    eps0: float | None = None
    w0_dtype: torch.dtype | None = None
    for n in norms:
        if not isinstance(n, _RMS_NORM_TYPES) or _has_module_hooks(n) or n.weight is None:
            return False
        eps = getattr(n, "variance_epsilon", getattr(n, "eps", 1e-6))
        if eps0 is None:
            eps0 = eps
        elif eps != eps0:
            return False
        w = n.weight
        if (
            w.ndim != 1
            or w.shape[0] != hidden
            or w.device != device
            or w.dtype not in _FUSED_DTYPES
            or (hasattr(w, "_local_tensor") and id(w) not in fsdp_owned_param_ids)
        ):
            return False
        if w0_dtype is None:
            w0_dtype = w.dtype
        elif w.dtype != w0_dtype:
            return False
    return True


def _get_fsdp_owned_param_ids(param_group) -> frozenset[int]:
    fsdp_params = getattr(param_group, "fsdp_params", ())
    n_params = len(fsdp_params)
    if n_params == 0:
        return frozenset()
    first_id = id(getattr(fsdp_params[0], "sharded_param", None))
    last_id = id(getattr(fsdp_params[-1], "sharded_param", None))
    cached = getattr(param_group, _FSDP_OWNED_IDS_CACHE_ATTR, None)
    if cached is not None and cached[0] == n_params and cached[1] == first_id and cached[2] == last_id:
        return cached[3]
    owned_ids = frozenset(id(p.sharded_param) for p in fsdp_params if hasattr(p, "sharded_param"))
    with contextlib.suppress(AttributeError):
        setattr(param_group, _FSDP_OWNED_IDS_CACHE_ATTR, (n_params, first_id, last_id, owned_ids))
    return owned_ids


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
        if (
            getattr(mod, "stochastic_rounding", False)
            or _has_non_fsdp_forward_hooks(mod)
            or _has_non_fsdp_forward_pre_hooks(mod)
        ):
            return False
    return True


def _maybe_disable_ckpt_rng_state(layer: nn.Module) -> None:
    """Wrap an RNG-free decoder layer's default ``torch.utils.checkpoint.checkpoint`` with ``preserve_rng_state=False``
    so reentrant GC skips 96x CPU/CUDA RNG save/restore per step without overriding explicit caller kwargs."""
    if torch.compiler.is_compiling() or not getattr(layer, "gradient_checkpointing", False):
        return
    ckpt = getattr(layer, "_gradient_checkpointing_func", None)
    if not callable(ckpt) or getattr(ckpt, _NO_RNG_CKPT_ATTR, False):
        return
    inner = ckpt
    while hasattr(inner, "__wrapped__"):
        inner = inner.__wrapped__
    is_default_ckpt = inner is torch.utils.checkpoint.checkpoint or (
        isinstance(inner, functools.partial)
        and inner.func is torch.utils.checkpoint.checkpoint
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
            and not _has_non_fsdp_forward_hooks(layer)
            and not _has_non_fsdp_forward_pre_hooks(layer)
        ):
            kwargs["preserve_rng_state"] = False
        return ckpt(*args, **kwargs)

    if hasattr(ckpt, "_ep_scoped"):
        _ckpt_no_rng._ep_scoped = ckpt._ep_scoped
    setattr(_ckpt_no_rng, _NO_RNG_CKPT_ATTR, True)
    layer._gradient_checkpointing_func = _ckpt_no_rng


def _can_use_cross_layer_dx_accum(model: nn.Module, inputs_embeds: torch.Tensor, kwargs: dict) -> bool:
    """True when every decoder layer and ``final_input`` can accumulate ``dx_blocks`` in place across layers via one
    shared ``_CrossLayerDxSpec`` box without autograd ``InputBuffer`` duplication."""
    if (
        not torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or "block_states" in kwargs
        or not inputs_embeds.is_cuda
        or inputs_embeds.numel() == 0
        or inputs_embeds.dtype not in _FUSED_DTYPES
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or torch.nn.modules.module._global_backward_hooks
        or torch.nn.modules.module._global_backward_pre_hooks
    ):
        return False
    device = inputs_embeds.device
    hidden = inputs_embeds.shape[-1]
    if not _can_fuse_residual_site_structural(model.final_input, (model.norm,), device, hidden):
        return False
    blocks_before = 0
    for layer in model.layers:
        if (
            not isinstance(layer, _NON_LOOP_DECODER_LAYER_TYPES)
            or "forward" in layer.__dict__
            or layer._backward_hooks
            or layer._backward_pre_hooks
            or _has_non_fsdp_forward_hooks(layer)
            or _has_non_fsdp_forward_pre_hooks(layer)
        ):
            return False
        get_state = getattr(layer, "_get_fsdp_state", None)
        fsdp_state = get_state() if callable(get_state) else None
        fsdp_owned_ids: frozenset[int] = frozenset()
        if fsdp_state is not None:
            mp_policy = getattr(fsdp_state, "_mp_policy", None)
            if mp_policy is not None:
                param_dtype = getattr(mp_policy, "param_dtype", None)
                output_dtype = getattr(mp_policy, "output_dtype", None)
                if param_dtype is not None and param_dtype not in _FUSED_DTYPES:
                    return False
                if (
                    getattr(mp_policy, "cast_forward_inputs", False)
                    and param_dtype is not None
                    and param_dtype != inputs_embeds.dtype
                ):
                    return False
                if output_dtype is not None and output_dtype != inputs_embeds.dtype:
                    return False
            param_group = getattr(fsdp_state, "_fsdp_param_group", None)
            if param_group is not None:
                fsdp_owned_ids = _get_fsdp_owned_param_ids(param_group)
        if layer.attention_input is None:
            if blocks_before > 0:
                return False
        else:
            attn_norms = (
                (layer.q_input_layernorm, layer.k_input_layernorm, layer.v_input_layernorm)
                if isinstance(layer, inkling2_modeling.Inkling2FullDecoderLayer)
                else (layer.input_layernorm,)
            )
            if not _can_fuse_residual_site_structural(
                layer.attention_input, attn_norms, device, hidden, fsdp_owned_param_ids=fsdp_owned_ids
            ):
                return False
        if not _can_fuse_residual_site_structural(
            layer.mlp_input, (layer.post_attention_layernorm,), device, hidden, fsdp_owned_param_ids=fsdp_owned_ids
        ):
            return False
        if layer.is_block_boundary:
            blocks_before += 1
    return 1 <= blocks_before <= MAX_DIRECT_BLOCKS


def _has_subtree_hooks(root: nn.Module) -> bool:
    """True when ``root`` or any descendant submodule has forward/backward hooks, without ``named_modules()`` allocs."""
    if _has_module_hooks(root):
        return True
    children = root._modules
    if not children:
        return False
    seen = {id(root)}
    stack = list(children.values())
    while stack:
        mod = stack.pop()
        if mod is None:
            continue
        mod_id = id(mod)
        if mod_id in seen:
            continue
        seen.add(mod_id)
        if _has_module_hooks(mod):
            return True
        sub = mod._modules
        if sub:
            stack.extend(sub.values())
    return False


def _decoder_layer_blocks_forward(
    self,
    hidden_states: torch.Tensor,
    blocks: tuple[torch.Tensor, ...],
    kwargs: dict,
    extra_pos: tuple[torch.Tensor, ...] = (),
) -> torch.Tensor:
    """Run an Inkling 2 / Inkling-2-Loop decoder layer over zero-copy positional block tensors without ``torch.cat``."""
    dtype = hidden_states.dtype
    block_residual = hidden_states
    attention_mask = kwargs.get("attention_mask")
    relative_distance = kwargs.get("relative_distance")
    conv_mask = kwargs.get("conv_mask")
    cache = kwargs.get("cache")
    if (
        (len(kwargs) == 5 or (len(kwargs) == 6 and ("_cross_dx_spec" in kwargs or "_loop_spec" in kwargs)))
        and "position_ids" in kwargs
        and "attention_mask" in kwargs
        and "relative_distance" in kwargs
        and "conv_mask" in kwargs
        and "cache" in kwargs
    ):
        extra = {"position_ids": kwargs["position_ids"]}
    else:
        extra = {k: v for k, v in kwargs.items() if k not in _DECODER_RESERVED_KWARGS}
    grad_enabled = torch.is_grad_enabled()
    cross_spec = kwargs.get("_cross_dx_spec")
    use_cross = grad_enabled and isinstance(cross_spec, _CrossLayerDxSpec) and cross_spec.out_mask != 0
    loop_spec = kwargs.get("_loop_spec")
    if not isinstance(loop_spec, _LoopCallSpec):
        loop_spec = None
    messages: torch.Tensor | None = None
    if loop_spec is not None:
        if loop_spec.has_messages:
            messages = extra_pos[0]
        elif loop_spec.message_input_ref is not None:
            msg_mod = loop_spec.message_input_ref()
            if msg_mod is None:
                raise RuntimeError("Deferred message_input module was garbage-collected before recompute.")
            messages = msg_mod(extra_pos[1:], extra_pos[0], loop_spec.loop_layer_idx)
    detach_frozen_input = bool(kwargs.get("_detach_frozen_input", False))
    if (
        detach_frozen_input
        and grad_enabled
        and not blocks
        and messages is None
        and hidden_states.grad_fn is None
        and self.attention_input is None
        and not isinstance(self, _FULL_DECODER_LAYER_TYPES)
        and not self._backward_hooks
        and not self._backward_pre_hooks
        and not self.input_layernorm.weight.requires_grad
        and not _has_module_hooks(self.input_layernorm)
        and _has_active_trainable_attn(self.self_attn)
    ):
        hidden_states = hidden_states.detach()
        block_residual = hidden_states
    if use_cross:
        cross_box = cross_spec.box
        cross_in_mask = cross_spec.in_mask
        cross_out_mask = cross_spec.out_mask
        attn_accum_box: list[list[torch.Tensor | None] | None] | None = cross_box if cross_in_mask != 0 else None
        attn_emit_box: list[list[torch.Tensor | None] | None] | None = cross_box if cross_in_mask != 0 else None
        attn_emit_mask = cross_in_mask
    else:
        cross_box = None
        cross_in_mask = 0
        cross_out_mask = 0
        attn_accum_box = [None] if (grad_enabled and blocks and messages is None) else None
        attn_emit_box = None
        attn_emit_mask = 0
    attn_skip_box: list[torch.Tensor | None] | None = [None] if (grad_enabled and messages is None) else None
    fused_attn_in = False
    attn_inputs_need_grad = False
    n_tokens = hidden_states.shape[0] * hidden_states.shape[1]
    hidden_bytes = n_tokens * hidden_states.shape[-1] * dtype.itemsize
    # Reserve headroom for MLP dispatch/permute transients (12x [T, H] bf16); when launching prefetch before self_attn
    # (overlaps dequant with FlashAttention + FSDP2 all-gather + Pass-2 zero-dispatch), also reserve attention
    # transients, and reserve gate_up+glu transients (12x [T, H]) before prefetching down_proj alongside gate_up_proj.
    dispatch_headroom = 12 * hidden_bytes
    early_attn_headroom = (512 << 20) + 11 * hidden_bytes
    prefetch_device = hidden_states.device
    prefetched = False
    retry_banks: tuple[object, ...] = ()
    scope = active_recompute_scope()
    replay_slot: dict | None = None
    replay_tokens_ok = not hidden_states.is_cuda or n_tokens >= _MIN_REPLAY_TOKENS
    if (
        cache is None
        and replay_tokens_ok
        and scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and _can_replay_mlp_frozen_banks(self.mlp)
    ):
        replay_slot = scope.slot(self.mlp, "frozen_bank_output_replay")
    mlp_banks = _cached_mlp_frozen_banks(self.mlp) if replay_slot is not None else ()
    gate_up_replayed = (
        bool(mlp_banks)
        and scope is not None
        and scope.is_recompute
        and has_replayed_frozen_bank(replay_slot, mlp_banks[0], dtype)
    )
    if loop_spec is not None:
        rem_layers = loop_spec.rem_calls
        prev_mlp_ref = loop_spec.prev_mlp_ref
        next_mlp_ref = loop_spec.next_mlp_ref
        prev_layer_ref = None
    else:
        topo = _layer_topology.get(self)
        rem_layers = max(0, topo[1] - 1 - topo[0]) if topo is not None else 0
        prev_mlp_ref = topo[2] if topo is not None else None
        next_mlp_ref = topo[3] if topo is not None else None
        prev_layer_ref = topo[4] if topo is not None else None
    keep_prefetch_for_bwd = False
    prefetched_next = False
    res_replay_slot: dict | None = None
    res_is_recompute = False
    if (
        cache is None
        and messages is None
        and replay_tokens_ok
        and scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not (hidden_states.is_cuda and is_cuda_stream_capturing())
    ):
        res_replay_slot = scope.slot(self, "res_norm_replay")
        res_is_recompute = scope.is_recompute
    n_heads_layer = getattr(getattr(self.self_attn, "config", None), "num_attention_heads", 36)
    res_attn_bytes_est = hidden_bytes + n_tokens * n_heads_layer * 4
    res_replay_margin = rem_layers * (res_attn_bytes_est + 3 * hidden_bytes) + dispatch_headroom
    q_msg = k_msg = v_msg = mlp_msg = None
    if messages is not None:
        q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
    try:
        if cache is None:
            evict_persistent_for_headroom(prefetch_device, early_attn_headroom)
            if gate_up_replayed:
                bwd_banks = tuple(reversed(mlp_banks))
                prefetched, retry_banks, _ = _maybe_prefetch_mlp_frozen_banks(
                    self.mlp,
                    dtype,
                    n_tokens,
                    extra_headroom_bytes=dispatch_headroom + early_attn_headroom,
                    dual_extra_headroom_bytes=dispatch_headroom,
                    banks=bwd_banks,
                    fallback_smaller=False,
                )
                keep_prefetch_for_bwd = True
                register_backward_prefetch_cleanup(prefetch_device)
            else:
                prefetched, retry_banks, _ = _maybe_prefetch_mlp_frozen_banks(
                    self.mlp,
                    dtype,
                    n_tokens,
                    extra_headroom_bytes=dispatch_headroom + early_attn_headroom,
                    dual_extra_headroom_bytes=dispatch_headroom,
                )
        prev_rem_tls = getattr(_attn_rem_layers_tls, "val", None)
        if loop_spec is not None:
            _attn_rem_layers_tls.val = rem_layers
        try:
            if isinstance(self, _FULL_DECODER_LAYER_TYPES):
                if messages is not None:
                    if self.attention_input is None:
                        q_res = k_res = v_res = hidden_states
                    else:
                        q_res, k_res, v_res = self.attention_input(blocks, hidden_states)
                    q_in = _apply_message_gate_rms_norm_cast(
                        self.q_message_gate, q_res, q_msg, self.q_input_layernorm, dtype
                    )
                    k_in = _apply_message_gate_rms_norm_cast(
                        self.k_message_gate, k_res, k_msg, self.k_input_layernorm, dtype
                    )
                    v_in = _apply_message_gate_rms_norm_cast(
                        self.v_message_gate, v_res, v_msg, self.v_input_layernorm, dtype
                    )
                    del q_res, k_res, v_res
                elif self.attention_input is None:
                    q_in = _apply_rms_norm_cast(self.q_input_layernorm, hidden_states, dtype)
                    k_in = _apply_rms_norm_cast(self.k_input_layernorm, hidden_states, dtype)
                    v_in = _apply_rms_norm_cast(self.v_input_layernorm, hidden_states, dtype)
                else:
                    (q_in, k_in, v_in), fused_attn_in = _apply_residual_rms_norm_cast(
                        self.attention_input,
                        (self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm),
                        blocks,
                        hidden_states,
                        dtype,
                        skip_dxp_box=attn_skip_box,
                        accum_dx_blocks_box=attn_accum_box,
                        emit_dx_blocks_box=attn_emit_box,
                        emit_block_grad_mask=attn_emit_mask,
                        replay_slot=res_replay_slot,
                        replay_key="attn_in",
                        is_recompute=res_is_recompute,
                        reserve_margin_bytes=res_replay_margin,
                    )
                    attn_inputs_need_grad = q_in.requires_grad or k_in.requires_grad or v_in.requires_grad
                hidden_states, _ = self.self_attn(
                    hidden_states=q_in,
                    key_hidden_states=k_in,
                    value_hidden_states=v_in,
                    attention_mask=attention_mask,
                    relative_distance=relative_distance,
                    conv_mask=conv_mask,
                    cache=cache,
                    **extra,
                )
                del q_in, k_in, v_in
                attn_out_needs_grad = hidden_states.requires_grad
            elif messages is not None:
                attn_res = (
                    hidden_states if self.attention_input is None else self.attention_input(blocks, hidden_states)[0]
                )
                q_in = _apply_message_gate_rms_norm_cast(
                    self.q_message_gate, attn_res, q_msg, self.input_layernorm, dtype
                )
                k_in = _apply_message_gate_rms_norm_cast(
                    self.k_message_gate, attn_res, k_msg, self.input_layernorm, dtype
                )
                v_in = _apply_message_gate_rms_norm_cast(
                    self.v_message_gate, attn_res, v_msg, self.input_layernorm, dtype
                )
                del attn_res
                hidden_states, _ = self.self_attn(
                    hidden_states=q_in,
                    key_hidden_states=k_in,
                    value_hidden_states=v_in,
                    attention_mask=attention_mask,
                    relative_distance=relative_distance,
                    conv_mask=conv_mask,
                    cache=cache,
                    **extra,
                )
                del q_in, k_in, v_in
                attn_out_needs_grad = hidden_states.requires_grad
            else:
                if self.attention_input is None:
                    attn_in = _apply_rms_norm_cast(self.input_layernorm, hidden_states, dtype)
                else:
                    (attn_in,), fused_attn_in = _apply_residual_rms_norm_cast(
                        self.attention_input,
                        (self.input_layernorm,),
                        blocks,
                        hidden_states,
                        dtype,
                        skip_dxp_box=attn_skip_box,
                        accum_dx_blocks_box=attn_accum_box,
                        emit_dx_blocks_box=attn_emit_box,
                        emit_block_grad_mask=attn_emit_mask,
                        replay_slot=res_replay_slot,
                        replay_key="attn_in",
                        is_recompute=res_is_recompute,
                        reserve_margin_bytes=res_replay_margin,
                    )
                    attn_inputs_need_grad = attn_in.requires_grad
                hidden_states, _ = self.self_attn(
                    hidden_states=attn_in,
                    attention_mask=attention_mask,
                    relative_distance=relative_distance,
                    conv_mask=conv_mask,
                    cache=cache,
                    **extra,
                )
                del attn_in
                attn_out_needs_grad = hidden_states.requires_grad
        finally:
            if loop_spec is not None:
                _attn_rem_layers_tls.val = prev_rem_tls
        if (
            use_cross
            and self.attention_input is not None
            and not (fused_attn_in and attn_inputs_need_grad and attn_out_needs_grad)
        ):
            raise RuntimeError(
                "Cross-layer dx_blocks accumulation expected fused attention_input with active gradients; "
                "falling back mid-forward would drop detached block gradients."
            )
        if self.is_block_boundary:
            residual = hidden_states = _apply_post_conv_residual(
                self.post_attention_convolution,
                hidden_states,
                None,
                torch.float32,
                cache=cache,
                conv_mask=conv_mask,
                extra=extra,
            )
            blocks = (*blocks, block_residual)
        else:
            defer_attn_res_grad = (
                fused_attn_in
                and attn_skip_box is not None
                and attn_inputs_need_grad
                and attn_out_needs_grad
                and block_residual.requires_grad
                and hidden_states.shape == block_residual.shape
            )
            residual = hidden_states = _apply_post_conv_residual(
                self.post_attention_convolution,
                hidden_states,
                block_residual,
                torch.float32,
                cache=cache,
                conv_mask=conv_mask,
                extra=extra,
                skip_add_res_grad_box=attn_skip_box if defer_attn_res_grad else None,
            )
        if retry_banks:
            retry_launched, _, _ = _maybe_prefetch_mlp_frozen_banks(
                self.mlp,
                dtype,
                n_tokens,
                extra_headroom_bytes=dispatch_headroom,
                dual_extra_headroom_bytes=dispatch_headroom,
                banks=retry_banks,
                clear_existing=not prefetched,
                fallback_smaller=gate_up_replayed,
                chain_from_bank=None,
            )
            prefetched = prefetched or retry_launched
        skip_box: list[torch.Tensor | None] | None = (
            [None] if (grad_enabled and residual.requires_grad and messages is None) else None
        )
        if messages is not None:
            mlp_res = self.mlp_input(blocks, hidden_states)[0]
            mlp_in = _apply_message_gate_rms_norm_cast(
                self.mlp_message_gate, mlp_res, mlp_msg, self.post_attention_layernorm, dtype
            )
            del mlp_res
            fused_mlp_in = False
        else:
            mlp_blocks = blocks
            mlp_accum_box: list[list[torch.Tensor | None] | None] | None = None
            emit_mask = 0
            emit_dx_box: list[list[torch.Tensor | None] | None] | None = None
            emit_last_box: list[torch.Tensor | None] | None = None
            mlp_spec = _can_fuse_residual_rms_norm_cast(
                self.mlp_input, (self.post_attention_layernorm,), blocks, hidden_states, dtype
            )
            if use_cross:
                if mlp_spec is None or not residual.requires_grad:
                    raise RuntimeError(
                        "Cross-layer dx_blocks accumulation expected fused mlp_input with active residual gradients; "
                        "falling back mid-forward would drop detached block gradients."
                    )
                mlp_accum_box = cross_box
                if self.attention_input is not None:
                    emit_mask = cross_out_mask
                    emit_last_box = (
                        attn_skip_box
                        if (self.is_block_boundary and blocks and ((cross_out_mask >> (len(blocks) - 1)) & 1))
                        else None
                    )
                    emit_dx_box = cross_box if cross_in_mask != 0 else None
                    mlp_blocks = tuple(
                        blk.detach() if ((cross_out_mask >> idx) & 1) else blk for idx, blk in enumerate(blocks)
                    )
            elif (
                fused_attn_in
                and attn_inputs_need_grad
                and attn_out_needs_grad
                and grad_enabled
                and residual.requires_grad
                and (attn_accum_box is not None or (self.is_block_boundary and attn_skip_box is not None))
                and mlp_spec is not None
            ):
                for idx, blk in enumerate(blocks):
                    if blk.requires_grad:
                        emit_mask |= 1 << idx
                if emit_mask != 0:
                    mlp_blocks = tuple(blk.detach() if blk.requires_grad else blk for blk in blocks)
                    emit_dx_box = attn_accum_box
                    emit_last_box = attn_skip_box if self.is_block_boundary else None
            (mlp_in,), fused_mlp_in = _apply_residual_rms_norm_cast(
                self.mlp_input,
                (self.post_attention_layernorm,),
                mlp_blocks,
                hidden_states,
                dtype,
                skip_dxp_box=skip_box,
                accum_dx_blocks_box=mlp_accum_box,
                emit_dx_blocks_box=emit_dx_box,
                emit_block_grad_mask=emit_mask,
                emit_last_skip_box=emit_last_box,
                prechecked_spec=mlp_spec,
                replay_slot=res_replay_slot,
                replay_key="mlp_in",
                is_recompute=res_is_recompute,
                reserve_margin_bytes=res_replay_margin,
            )
        mlp_in_needs_grad = mlp_in.requires_grad
        is_reentrant_recompute = scope is not None and scope.is_recompute and scope.is_reentrant
        is_uncheckpointed_bwd_prefetch = scope is None and not is_adaptive_probe_active()
        if (
            cache is None
            and replay_tokens_ok
            and (is_reentrant_recompute or is_uncheckpointed_bwd_prefetch)
            and grad_enabled
            and mlp_in_needs_grad
            and prev_mlp_ref is not None
        ):
            if is_reentrant_recompute:
                # Register backward prefetch cleanup once in the outer backward graph task (T_outer) rather than inside
                # the hook (which runs in T_inner_i and would clear prev_mlp's prefetch before prev_layer starts).
                register_backward_prefetch_cleanup(prefetch_device)
            _prev_ref = prev_mlp_ref
            _prev_layer_ref = prev_layer_ref
            _prev_dtype = dtype
            _prev_tokens = n_tokens
            _prev_extra = dispatch_headroom + early_attn_headroom
            _prev_dual = dispatch_headroom
            _prefetch_dev = prefetch_device
            _register_cleanup_in_hook = is_uncheckpointed_bwd_prefetch
            _fired = [False]

            def _prefetch_prev_mlp_bwd_hook(_grad: torch.Tensor) -> None:
                if _fired[0]:
                    return
                _fired[0] = True
                if _register_cleanup_in_hook:
                    # For uncheckpointed layers this hook runs directly in T_outer, so register cleanup now.
                    register_backward_prefetch_cleanup(_prefetch_dev)
                prev_mlp_mod = _prev_ref()
                if prev_mlp_mod is None:
                    return
                prev_banks = _cached_mlp_frozen_banks(prev_mlp_mod)
                if not prev_banks:
                    return
                prev_layer_mod = _prev_layer_ref() if _prev_layer_ref is not None else None
                prev_uncheckpointed = (
                    prev_layer_mod is not None
                    and not getattr(prev_layer_mod, "gradient_checkpointing", False)
                    and not is_subblock_checkpointed(prev_layer_mod, "mlp")
                )
                flags = _active_mlp_gu_replayed.get(prev_mlp_mod)
                prev_gu_replayed = bool(flags and flags[-1])
                target_banks = tuple(reversed(prev_banks)) if (prev_uncheckpointed or prev_gu_replayed) else prev_banks
                _maybe_prefetch_mlp_frozen_banks(
                    prev_mlp_mod,
                    _prev_dtype,
                    _prev_tokens,
                    extra_headroom_bytes=_prev_extra,
                    dual_extra_headroom_bytes=_prev_dual,
                    banks=target_banks,
                    clear_existing=True,
                    fallback_smaller=False,
                )

            mlp_in.register_hook(_prefetch_prev_mlp_bwd_hook)
        mlp_in_ref = [mlp_in]
        del mlp_in
        if cache is None:
            evict_persistent_for_headroom(prefetch_device, dispatch_headroom)
        if replay_slot is not None and scope is not None:
            reserve_margin_fn = None
            if not scope.is_recompute and rem_layers > 0:
                n_heads = getattr(getattr(self.self_attn, "config", None), "num_attention_heads", 36)
                attn_bytes_est = hidden_bytes + n_tokens * n_heads * 4
                rem_attn_proj = rem_layers * (attn_bytes_est + 3 * hidden_bytes)
                first_bank = mlp_banks[0] if mlp_banks else None
                first_data = None if first_bank is None else first_bank.data
                first_out_f = 0 if first_bank is None else first_bank.out_features

                def _bank_replay_margin(
                    bank,
                    out_nbytes: int,
                    _first_data=first_data,
                    _first_out_f: int = first_out_f,
                    _rem_ap: int = rem_attn_proj,
                    _rem: int = rem_layers,
                ) -> int:
                    if _first_data is not None and bank.data is _first_data:
                        return _rem_ap
                    gu_est = (
                        (out_nbytes * _first_out_f) // bank.out_features
                        if (_first_out_f > 0 and bank.out_features > 0)
                        else out_nbytes
                    )
                    return _rem_ap + _rem * gu_est

                reserve_margin_fn = _bank_replay_margin
            if scope.is_recompute:
                flags = _active_mlp_gu_replayed.get(self.mlp)
                if flags:
                    flags.pop()
            can_skip_glu = (
                scope.is_recompute
                and torch.is_grad_enabled()
                and len(mlp_banks) >= 2
                and type(self.mlp).__name__ == "EPInkling2MoELayer"
                and not (
                    getattr(self.mlp, "_expert_adapters_enabled", False)
                    and "down_proj" in getattr(self.mlp, "_expert_lora_attrs", ())
                )
                and not _has_subtree_hooks(self.mlp)
            )
            with frozen_bank_output_replay(
                replay_slot, is_recompute=scope.is_recompute, reserve_margin_fn=reserve_margin_fn
            ):
                if can_skip_glu:
                    down_bank = mlp_banks[1]

                    def _down_bank_will_replay(gu: torch.Tensor, _slot=replay_slot, _bank=down_bank) -> bool:
                        return (
                            gu.ndim == 2
                            and (gu.shape[1] // 2) == _bank.in_features
                            and peek_replayed_frozen_bank_match(_slot, _bank, gu.shape[0], gu.dtype, gu.device)
                        )

                    with scoped_skip_softcapped_swiglu_fwd(_down_bank_will_replay):
                        hidden_states = self.mlp(mlp_in_ref.pop())
                else:
                    hidden_states = self.mlp(mlp_in_ref.pop())
            if not scope.is_recompute and mlp_banks:
                flags = _active_mlp_gu_replayed.setdefault(self.mlp, [])
                flags.append(has_replayed_frozen_bank(replay_slot, mlp_banks[0], dtype))
                if len(flags) > _MAX_ACTIVE_MLP_REPLAY_FLAGS:
                    del flags[: len(flags) - _MAX_ACTIVE_MLP_REPLAY_FLAGS]
        else:
            hidden_states = self.mlp(mlp_in_ref.pop())
        if use_cross and not (fused_mlp_in and mlp_in_needs_grad and hidden_states.requires_grad):
            raise RuntimeError(
                "Cross-layer dx_blocks accumulation expected fused mlp_input and active MLP output gradients; "
                "falling back mid-forward would drop detached block gradients."
            )
        if (
            cache is None
            and ((scope is not None and not grad_enabled) or (scope is None and not is_adaptive_probe_active()))
            and not keep_prefetch_for_bwd
            and next_mlp_ref is not None
        ):
            next_mlp_live = next_mlp_ref()
            if next_mlp_live is not None:
                prefetched_next, _, _ = _maybe_prefetch_mlp_frozen_banks(
                    next_mlp_live,
                    dtype,
                    n_tokens,
                    extra_headroom_bytes=dispatch_headroom + early_attn_headroom,
                    dual_extra_headroom_bytes=dispatch_headroom,
                    clear_existing=True,
                )
        defer_res_grad = (
            fused_mlp_in
            and skip_box is not None
            and mlp_in_needs_grad
            and hidden_states.requires_grad
            and hidden_states.shape == residual.shape
        )
        # In Pass-2 reentrant checkpoint recompute of a single decoder layer, torch.utils.checkpoint discards the layer
        # output's data immediately (keeping only grad_fn/shape/dtype), and frozen post_mlp_convolution saves neither x
        # nor out for backward: skip the dead forward Triton kernel.
        if not grad_enabled:
            scope = None
        skip_terminal_conv_fwd = (
            scope is not None
            and scope.is_recompute
            and scope.is_reentrant
            and self.training
            and bool(getattr(self, "gradient_checkpointing", False))
            and not _has_non_fsdp_forward_hooks(self)
            and not torch.nn.modules.module._global_forward_hooks
        )
        out = _apply_post_conv_residual(
            self.post_mlp_convolution,
            hidden_states,
            residual,
            dtype,
            cache=cache,
            conv_mask=conv_mask,
            extra=extra,
            skip_add_res_grad_box=skip_box if defer_res_grad else None,
            skip_fwd_kernel=skip_terminal_conv_fwd,
        )
    except BaseException:
        if res_replay_slot is not None and not res_is_recompute:
            _release_inkling2_proj_replay_slot(res_replay_slot)
        if prefetched or retry_banks or keep_prefetch_for_bwd or prefetched_next:
            clear_prefetched_frozen_bank(prefetch_device)
        raise
    else:
        if (prefetched or retry_banks) and not keep_prefetch_for_bwd and not prefetched_next:
            clear_prefetched_frozen_bank(prefetch_device)
    finally:
        if res_replay_slot is not None and res_is_recompute:
            _release_inkling2_proj_replay_slot(res_replay_slot)
    return out


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        is_relative_flex = attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        attention.relative_position_bias.emits_compact_logits = is_relative_flex
        attention.relative_position_bias.emits_factorized_logits = is_relative_flex
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        loop_spec = kwargs.get("_loop_spec")
        if isinstance(loop_spec, _LoopCallSpec) and isinstance(self, _BLOCK_DECODER_LAYER_TYPES) and args:
            use_blocks_fast = True
            blocks_pos = args[1 : 1 + loop_spec.num_blocks]
            extra_pos = args[1 + loop_spec.num_blocks :]
        else:
            use_blocks_fast = (
                isinstance(self, _BLOCK_DECODER_LAYER_TYPES)
                and args
                and "block_states" not in kwargs
                and "messages" not in kwargs
                and isinstance(args[0], torch.Tensor)
                and all(isinstance(b, torch.Tensor) and b.ndim == args[0].ndim for b in args[1:])
            )
            blocks_pos = args[1:]
            extra_pos = ()
        if (
            use_blocks_fast
            and not torch.nn.modules.module._global_forward_pre_hooks
            and not torch.nn.modules.module._global_forward_hooks
            and not any(_has_module_hooks(c) for c in convolutions)
        ):
            prev_positions = getattr(_doc_positions_tls, "positions", None)
            cap_owned = begin_cuda_capture_scope(args[0].is_cuda)
            _doc_positions_tls.positions = positions
            try:
                return _decoder_layer_blocks_forward(self, args[0], blocks_pos, kwargs, extra_pos)
            finally:
                _doc_positions_tls.positions = prev_positions
                end_cuda_capture_scope(cap_owned)
        first_tensor = args[0] if (args and isinstance(args[0], torch.Tensor)) else kwargs.get("hidden_states")
        cap_owned = begin_cuda_capture_scope(isinstance(first_tensor, torch.Tensor) and first_tensor.is_cuda)
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            if use_blocks_fast:
                return _decoder_layer_blocks_forward(self, args[0], blocks_pos, kwargs, extra_pos)
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None
            end_cuda_capture_scope(cap_owned)

    return forward


def _text_model_forward(upstream):
    """Pass finished block states as direct positional tensor args so gradient checkpointing holds zero ``torch.cat``
    copies across the decoder loop."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        effective_use_cache = (
            bool(getattr(self.config, "use_cache", False)) and not (self.gradient_checkpointing and self.training)
            if use_cache is None
            else bool(use_cache)
        )
        needs_capture = any(
            kwargs.get(flag) or getattr(self.config, flag, False)
            for flag in ("output_hidden_states", "output_attentions", "output_router_logits")
        )
        return_dict = kwargs.get("return_dict")
        if return_dict is None:
            return_dict = getattr(self.config, "return_dict", True)
        if cache is not None or effective_use_cache or needs_capture or not return_dict:
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        # Probe 2D attention_mask (and multi-row CUDA position_ids restart flag) BEFORE embed_tokens so host probes
        # run on an empty queue and coalesce into one sync instead of stalling behind FSDP2 all-gather.
        causal_mask_mapping = attention_mask if isinstance(attention_mask, dict) else None
        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        can_probe_cuda = not torch.compiler.is_compiling() and not (
            torch.cuda.is_available() and (is_cuda_stream_capturing() or torch.cuda.get_sync_debug_mode() != 0)
        )
        need_pos_restart_probe = (
            position_ids is not None
            and position_ids.is_cuda
            and position_ids.ndim == 2
            and position_ids.shape[-1] > 1
            and (position_ids.shape[0] != 1 or batch_size != 1)
            and getattr(position_ids, POSITION_RESTARTS_ATTR, None) is None
            and can_probe_cuda
        )
        deferred_mask_probe = (
            causal_mask_mapping is None
            and self.config._attn_implementation == INKLING2_RELATIVE_FLEX
            and isinstance(attention_mask, torch.Tensor)
            and attention_mask.ndim == 2
            and (not attention_mask.is_cuda or can_probe_cuda)
            and has_active_mask_probe(attention_mask)
        )
        if not deferred_mask_probe:
            if (
                causal_mask_mapping is None
                and self.config._attn_implementation == INKLING2_RELATIVE_FLEX
                and (attention_mask is None or (isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2))
            ):
                # Under inkling2_relative_flex with cache=None, all three mask builders reduce to None (when unpadded)
                # or the 2D padding mask; check all-ones at most once when host probing is allowed.
                can_probe_mask = attention_mask is not None and (not attention_mask.is_cuda or can_probe_cuda)
                if attention_mask is None:
                    all_ones = True
                    if need_pos_restart_probe:
                        setattr(position_ids, POSITION_RESTARTS_ATTR, bool((position_ids[..., 1:] == 0).any()))
                elif (
                    can_probe_mask
                    and need_pos_restart_probe
                    and attention_mask.is_cuda
                    and attention_mask.device == position_ids.device
                ):
                    mask_ok_t = (attention_mask == 1).all()
                    pos_rst_t = (position_ids[..., 1:] == 0).any()
                    mask_ok, pos_rst = torch.stack((mask_ok_t, pos_rst_t)).tolist()
                    all_ones = bool(mask_ok)
                    setattr(position_ids, POSITION_RESTARTS_ATTR, bool(pos_rst))
                else:
                    all_ones = bool((attention_mask == 1).all()) if can_probe_mask else False
                    if need_pos_restart_probe:
                        setattr(position_ids, POSITION_RESTARTS_ATTR, bool((position_ids[..., 1:] == 0).any()))
                if all_ones:
                    causal_mask_mapping = {
                        "full_attention": None,
                        "sliding_attention": None,
                        "linear_attention": None,
                    }
                else:
                    causal_mask_mapping = {
                        "full_attention": attention_mask,
                        "sliding_attention": attention_mask,
                        "linear_attention": attention_mask.bool().contiguous(),
                    }
            elif need_pos_restart_probe:
                setattr(position_ids, POSITION_RESTARTS_ATTR, bool((position_ids[..., 1:] == 0).any()))
        from_embed_tokens = inputs_embeds is None
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if deferred_mask_probe:
            # Consume the side-stream probe right after embed_tokens so FSDP2's embed_tokens all_gather hides the D2H.
            probed_all_ones, probed_pos_restarts = consume_mask_and_pos_probe(attention_mask, position_ids)
            if (
                probed_all_ones is None
                and need_pos_restart_probe
                and attention_mask.is_cuda
                and attention_mask.device == position_ids.device
            ):
                mask_ok, pos_rst = torch.stack(
                    ((attention_mask == 1).all(), (position_ids[..., 1:] == 0).any())
                ).tolist()
                all_ones = bool(mask_ok)
                setattr(position_ids, POSITION_RESTARTS_ATTR, bool(pos_rst))
            else:
                all_ones = bool((attention_mask == 1).all()) if probed_all_ones is None else probed_all_ones
                if need_pos_restart_probe:
                    pos_rst = (
                        probed_pos_restarts
                        if probed_pos_restarts is not None
                        else bool((position_ids[..., 1:] == 0).any())
                    )
                    setattr(position_ids, POSITION_RESTARTS_ATTR, pos_rst)
            causal_mask_mapping = (
                {"full_attention": None, "sliding_attention": None, "linear_attention": None}
                if all_ones
                else {
                    "full_attention": attention_mask,
                    "sliding_attention": attention_mask,
                    "linear_attention": attention_mask.bool().contiguous(),
                }
            )
        embed_w = getattr(self.embed_tokens, "weight", None)
        frozen_embed_leaf = (
            torch.is_grad_enabled()
            and (from_embed_tokens or is_text_only_input_ids_active())
            and inputs_embeds.requires_grad
            and inputs_embeds.grad_fn is None
            and not isinstance(inputs_embeds, nn.Parameter)
            and not getattr(inputs_embeds, "_backward_hooks", None)
            and embed_w is not None
            and not embed_w.requires_grad
            and not self.embed_tokens._backward_hooks
            and not self.embed_tokens._backward_pre_hooks
            and not torch.nn.modules.module._global_backward_hooks
            and not torch.nn.modules.module._global_backward_pre_hooks
        )
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
            setattr(position_ids, POSITION_RESTARTS_ATTR, False)
            setattr(position_ids, POSITION_IS_ARANGE_ATTR, True)
        if causal_mask_mapping is None:
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": None,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": inkling2_modeling.create_causal_mask(**mask_kwargs),
                "sliding_attention": inkling2_modeling.create_sliding_window_causal_mask(**mask_kwargs),
                "linear_attention": inkling2_modeling.create_recurrent_attention_mask(**mask_kwargs),
            }
        relative_distance_mapping = {
            "full_attention": inkling2_modeling.get_relative_distance(inputs_embeds, None, is_sliding=False),
            "sliding_attention": inkling2_modeling.get_relative_distance(inputs_embeds, None, is_sliding=True),
        }
        conv_mask = causal_mask_mapping["linear_attention"]
        if conv_mask is not None and (conv_mask.dtype != torch.bool or not conv_mask.is_contiguous()):
            conv_mask = conv_mask.bool().contiguous()
        hidden_states = inputs_embeds
        blocks: list[torch.Tensor] = []
        cross_dx_box: list[list[torch.Tensor | None] | None] | None = (
            [None] if _can_use_cross_layer_dx_accum(self, inputs_embeds, kwargs) else None
        )
        cross_mask = 0
        grad_enabled = torch.is_grad_enabled()
        num_layers = len(self.layers)
        if num_layers > 0:
            first_topo = _layer_topology.get(self.layers[0])
            if first_topo is None or first_topo[1] != num_layers:
                for idx, dec in enumerate(self.layers):
                    prev_layer = self.layers[idx - 1] if idx > 0 else None
                    prev_m = getattr(prev_layer, "mlp", None) if prev_layer is not None else None
                    next_m = getattr(self.layers[idx + 1], "mlp", None) if idx + 1 < num_layers else None
                    _layer_topology[dec] = (
                        idx,
                        num_layers,
                        None if prev_m is None else weakref.ref(prev_m),
                        None if next_m is None else weakref.ref(next_m),
                        None if prev_layer is None else weakref.ref(prev_layer),
                    )
                    attn_m = getattr(dec, "self_attn", None)
                    if attn_m is not None:
                        _attn_remaining_layers[attn_m] = num_layers - 1 - idx
        cap_owned = begin_cuda_capture_scope(hidden_states.is_cuda)
        try:
            for layer_idx, decoder_layer in enumerate(self.layers):
                if grad_enabled and getattr(decoder_layer, "gradient_checkpointing", False):
                    _maybe_disable_ckpt_rng_state(decoder_layer)
                if blocks and blocks[-1].device != hidden_states.device:
                    blocks = [b.to(hidden_states.device) for b in blocks]
                if cross_dx_box is not None:
                    in_mask = cross_mask
                    if in_mask != 0 and not hidden_states.requires_grad:
                        raise RuntimeError(
                            "Cross-layer dx_blocks accumulation expected hidden_states.requires_grad=True once blocks "
                            "are tracked."
                        )
                    track_new = (
                        decoder_layer.is_block_boundary
                        and hidden_states.requires_grad
                        and not (layer_idx == 0 and frozen_embed_leaf)
                    )
                    out_mask = (in_mask | (1 << len(blocks))) if track_new else in_mask
                    layer_blocks = tuple(b.detach() if ((in_mask >> k) & 1) else b for k, b in enumerate(blocks))
                    cross_spec = _CrossLayerDxSpec(cross_dx_box, in_mask, out_mask) if out_mask != 0 else None
                else:
                    out_mask = 0
                    layer_blocks = tuple(blocks)
                    cross_spec = None
                if layer_idx == 0 and frozen_embed_leaf:
                    new_hidden_states = decoder_layer(
                        hidden_states,
                        *layer_blocks,
                        attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                        relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                        conv_mask=conv_mask,
                        cache=None,
                        position_ids=position_ids,
                        _detach_frozen_input=True,
                        **kwargs,
                    )
                elif cross_spec is not None:
                    new_hidden_states = decoder_layer(
                        hidden_states,
                        *layer_blocks,
                        attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                        relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                        conv_mask=conv_mask,
                        cache=None,
                        position_ids=position_ids,
                        _cross_dx_spec=cross_spec,
                        **kwargs,
                    )
                else:
                    new_hidden_states = decoder_layer(
                        hidden_states,
                        *layer_blocks,
                        attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                        relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                        conv_mask=conv_mask,
                        cache=None,
                        position_ids=position_ids,
                        **kwargs,
                    )
                if decoder_layer.is_block_boundary:
                    if layer_idx == 0 and frozen_embed_leaf and not blocks and new_hidden_states.requires_grad:
                        blocks.append(hidden_states.detach())
                    else:
                        blocks.append(hidden_states)
                if cross_dx_box is not None:
                    cross_mask = out_mask
                hidden_states = new_hidden_states
            if blocks and blocks[-1].device != hidden_states.device:
                blocks = [b.to(hidden_states.device) for b in blocks]
            if cross_dx_box is not None and cross_mask != 0:
                if not hidden_states.requires_grad:
                    raise RuntimeError(
                        "Cross-layer dx_blocks accumulation expected hidden_states.requires_grad=True at final_input."
                    )
                final_blocks = tuple(b.detach() if ((cross_mask >> k) & 1) else b for k, b in enumerate(blocks))
                (hidden_states,), fused_final = _apply_residual_rms_norm_cast(
                    self.final_input,
                    (self.norm,),
                    final_blocks,
                    hidden_states,
                    inputs_embeds.dtype,
                    emit_dx_blocks_box=cross_dx_box,
                    emit_block_grad_mask=cross_mask,
                )
                if not fused_final:
                    raise RuntimeError(
                        "Cross-layer dx_blocks accumulation expected fused final_input; falling back would drop "
                        "detached block gradients."
                    )
            else:
                (hidden_states,), _ = _apply_residual_rms_norm_cast(
                    self.final_input, (self.norm,), tuple(blocks), hidden_states, inputs_embeds.dtype
                )
        finally:
            end_cuda_capture_scope(cap_owned)
        return inkling2_modeling.MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=None)

    return forward


def _prepare_loop_text_model_inputs(
    self,
    input_ids,
    attention_mask,
    position_ids,
    inputs_embeds,
):
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
    causal_mask_mapping = attention_mask if isinstance(attention_mask, dict) else None
    batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
    can_probe_cuda = not torch.compiler.is_compiling() and not (
        torch.cuda.is_available() and (is_cuda_stream_capturing() or torch.cuda.get_sync_debug_mode() != 0)
    )
    need_pos_restart_probe = (
        position_ids is not None
        and position_ids.is_cuda
        and position_ids.ndim == 2
        and position_ids.shape[-1] > 1
        and (position_ids.shape[0] != 1 or batch_size != 1)
        and getattr(position_ids, POSITION_RESTARTS_ATTR, None) is None
        and can_probe_cuda
    )
    deferred_mask_probe = (
        causal_mask_mapping is None
        and self.config._attn_implementation == INKLING2_RELATIVE_FLEX
        and isinstance(attention_mask, torch.Tensor)
        and attention_mask.ndim == 2
        and (not attention_mask.is_cuda or can_probe_cuda)
        and has_active_mask_probe(attention_mask)
    )
    if not deferred_mask_probe:
        if (
            causal_mask_mapping is None
            and self.config._attn_implementation == INKLING2_RELATIVE_FLEX
            and (attention_mask is None or (isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2))
        ):
            can_probe_mask = attention_mask is not None and (not attention_mask.is_cuda or can_probe_cuda)
            if attention_mask is None:
                all_ones = True
                if need_pos_restart_probe:
                    setattr(position_ids, POSITION_RESTARTS_ATTR, bool((position_ids[..., 1:] == 0).any()))
            elif (
                can_probe_mask
                and need_pos_restart_probe
                and attention_mask.is_cuda
                and attention_mask.device == position_ids.device
            ):
                mask_ok, pos_rst = torch.stack(
                    ((attention_mask == 1).all(), (position_ids[..., 1:] == 0).any())
                ).tolist()
                all_ones = bool(mask_ok)
                setattr(position_ids, POSITION_RESTARTS_ATTR, bool(pos_rst))
            else:
                all_ones = bool((attention_mask == 1).all()) if can_probe_mask else False
                if need_pos_restart_probe:
                    setattr(position_ids, POSITION_RESTARTS_ATTR, bool((position_ids[..., 1:] == 0).any()))
            causal_mask_mapping = (
                {"full_attention": None, "sliding_attention": None, "linear_attention": None}
                if all_ones
                else {
                    "full_attention": attention_mask,
                    "sliding_attention": attention_mask,
                    "linear_attention": attention_mask.bool().contiguous(),
                }
            )
        elif need_pos_restart_probe:
            setattr(position_ids, POSITION_RESTARTS_ATTR, bool((position_ids[..., 1:] == 0).any()))
    from_embed_tokens = inputs_embeds is None
    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)
    if deferred_mask_probe:
        probed_all_ones, probed_pos_restarts = consume_mask_and_pos_probe(attention_mask, position_ids)
        if (
            probed_all_ones is None
            and need_pos_restart_probe
            and attention_mask.is_cuda
            and attention_mask.device == position_ids.device
        ):
            mask_ok, pos_rst = torch.stack(((attention_mask == 1).all(), (position_ids[..., 1:] == 0).any())).tolist()
            all_ones = bool(mask_ok)
            setattr(position_ids, POSITION_RESTARTS_ATTR, bool(pos_rst))
        else:
            all_ones = bool((attention_mask == 1).all()) if probed_all_ones is None else probed_all_ones
            if need_pos_restart_probe:
                pos_rst = (
                    probed_pos_restarts
                    if probed_pos_restarts is not None
                    else bool((position_ids[..., 1:] == 0).any())
                )
                setattr(position_ids, POSITION_RESTARTS_ATTR, pos_rst)
        causal_mask_mapping = (
            {"full_attention": None, "sliding_attention": None, "linear_attention": None}
            if all_ones
            else {
                "full_attention": attention_mask,
                "sliding_attention": attention_mask,
                "linear_attention": attention_mask.bool().contiguous(),
            }
        )
    embed_w = getattr(self.embed_tokens, "weight", None)
    embed_norm = getattr(self.embed_tokens, "embed_norm", None)
    embed_norm_w = getattr(embed_norm, "weight", None) if embed_norm is not None else None
    frozen_embed_leaf = (
        torch.is_grad_enabled()
        and (from_embed_tokens or is_text_only_input_ids_active())
        and inputs_embeds.requires_grad
        and inputs_embeds.grad_fn is None
        and not isinstance(inputs_embeds, nn.Parameter)
        and not getattr(inputs_embeds, "_backward_hooks", None)
        and embed_w is not None
        and not embed_w.requires_grad
        and (embed_norm_w is None or not embed_norm_w.requires_grad)
        and not self.embed_tokens._backward_hooks
        and not self.embed_tokens._backward_pre_hooks
        and (embed_norm is None or (not embed_norm._backward_hooks and not embed_norm._backward_pre_hooks))
        and not torch.nn.modules.module._global_backward_hooks
        and not torch.nn.modules.module._global_backward_pre_hooks
    )
    if position_ids is None:
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        setattr(position_ids, POSITION_RESTARTS_ATTR, False)
        setattr(position_ids, POSITION_IS_ARANGE_ATTR, True)
    if causal_mask_mapping is None:
        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": inkling2_loop_modeling.create_causal_mask(**mask_kwargs),
            "sliding_attention": inkling2_loop_modeling.create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": inkling2_loop_modeling.create_recurrent_attention_mask(**mask_kwargs),
        }
    relative_distance_mapping = {
        "full_attention": inkling2_loop_modeling.get_relative_distance(inputs_embeds, None, is_sliding=False),
        "sliding_attention": inkling2_loop_modeling.get_relative_distance(inputs_embeds, None, is_sliding=True),
    }
    conv_mask = causal_mask_mapping["linear_attention"]
    if conv_mask is not None and (conv_mask.dtype != torch.bool or not conv_mask.is_contiguous()):
        conv_mask = conv_mask.bool().contiguous()
    return inputs_embeds, position_ids, causal_mask_mapping, relative_distance_mapping, conv_mask, frozen_embed_leaf


_LOOP_CUDAGRAPH_MAX_TOKENS = 4096
_LOOP_CUDAGRAPH_MIN_FREE_BYTES = 18 * (1 << 30)
_loop_cudagraph_state: weakref.WeakKeyDictionary[nn.Module, dict] = weakref.WeakKeyDictionary()


def _run_loop_trunk(
    model,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    causal_mask_mapping: dict,
    relative_distance_mapping: dict,
    conv_mask: torch.Tensor | None,
    frozen_embed_leaf: bool,
    extra_kwargs: dict,
) -> torch.Tensor:
    loop_start = model.config.loop_layer_index_start
    loop_end = model.config.loop_layer_index_end
    num_loop_layers = loop_end - loop_start
    loop_num_passes = model.config.loop_num_passes
    grad_enabled = torch.is_grad_enabled()

    # Build execution schedule of layers so rem_calls and prev/next MLP refs match the exact unrolled loop order.
    exec_layers: list[nn.Module] = list(model.layers[:loop_start])
    for _ in range(loop_num_passes):
        exec_layers.extend(model.layers[loop_start:loop_end])
    exec_layers.extend(model.layers[loop_end:])
    total_calls = len(exec_layers)
    mlp_refs = [None if (m := getattr(lay, "mlp", None)) is None else weakref.ref(m) for lay in exec_layers]

    if grad_enabled:
        for dec in model.layers:
            if getattr(dec, "gradient_checkpointing", False):
                _maybe_disable_ckpt_rng_state(dec)

    hidden_states = inputs_embeds
    blocks: list[torch.Tensor] = []
    call_idx = 0

    # Pre-loop layers
    for layer_idx, decoder_layer in enumerate(model.layers[:loop_start]):
        if blocks and blocks[-1].device != hidden_states.device:
            blocks = [b.to(hidden_states.device) for b in blocks]
        spec = _LoopCallSpec(
            len(blocks),
            rem_calls=total_calls - 1 - call_idx,
            prev_mlp_ref=mlp_refs[call_idx - 1] if call_idx > 0 else None,
            next_mlp_ref=mlp_refs[call_idx + 1] if call_idx + 1 < total_calls else None,
        )
        call_idx += 1
        if layer_idx == 0 and frozen_embed_leaf:
            new_hidden_states = decoder_layer(
                hidden_states,
                *blocks,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=conv_mask,
                cache=None,
                position_ids=position_ids,
                _detach_frozen_input=True,
                _loop_spec=spec,
                **extra_kwargs,
            )
        else:
            new_hidden_states = decoder_layer(
                hidden_states,
                *blocks,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=conv_mask,
                cache=None,
                position_ids=position_ids,
                _loop_spec=spec,
                **extra_kwargs,
            )
        if decoder_layer.is_block_boundary:
            if layer_idx == 0 and frozen_embed_leaf and not blocks and new_hidden_states.requires_grad:
                blocks.append(hidden_states.detach())
            else:
                blocks.append(hidden_states)
        hidden_states = new_hidden_states

    pre_loop_hidden_states = hidden_states
    pre_loop_blocks = tuple(blocks)
    num_pre_loop_blocks = len(pre_loop_blocks)

    # Pass 0 over loop layers (messages=None)
    for decoder_layer in model.layers[loop_start:loop_end]:
        if blocks and blocks[-1].device != hidden_states.device:
            blocks = [b.to(hidden_states.device) for b in blocks]
        spec = _LoopCallSpec(
            len(blocks),
            rem_calls=total_calls - 1 - call_idx,
            prev_mlp_ref=mlp_refs[call_idx - 1] if call_idx > 0 else None,
            next_mlp_ref=mlp_refs[call_idx + 1] if call_idx + 1 < total_calls else None,
        )
        call_idx += 1
        new_hidden_states = decoder_layer(
            hidden_states,
            *blocks,
            attention_mask=causal_mask_mapping[decoder_layer.attention_type],
            relative_distance=relative_distance_mapping[decoder_layer.attention_type],
            conv_mask=conv_mask,
            cache=None,
            position_ids=position_ids,
            _loop_spec=spec,
            **extra_kwargs,
        )
        if decoder_layer.is_block_boundary:
            blocks.append(hidden_states)
        hidden_states = new_hidden_states

    # Passes 1..loop_num_passes-1: restart from pre-loop states with messages from previous pass.
    can_defer_msg_model = (
        model.gradient_checkpointing
        and model.training
        and grad_enabled
        and (not hidden_states.is_cuda or hidden_states.shape[0] * hidden_states.shape[1] >= 2048)
        and getattr(model, "_get_fsdp_state", None) is None
        and "forward" not in model.message_input.__dict__
        and not hasattr(model.message_input.query, "_local_tensor")
        and not _has_module_hooks(model.message_input)
        and not _has_module_hooks(model.message_input.norm)
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
    )
    msg_input_ref = weakref.ref(model.message_input) if can_defer_msg_model else None
    for loop_idx in range(1, loop_num_passes):
        previous_blocks = tuple(blocks[num_pre_loop_blocks + 1 :])
        previous_hidden_states = hidden_states
        hidden_states = pre_loop_hidden_states
        blocks = list(pre_loop_blocks)
        cache_offset = model.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
        for loop_layer_idx, decoder_layer in enumerate(model.layers[loop_start:loop_end]):
            if blocks and blocks[-1].device != hidden_states.device:
                blocks = [b.to(hidden_states.device) for b in blocks]
            msg_grad_safe = (
                not model.message_input.query.requires_grad
                or hidden_states.requires_grad
                or previous_hidden_states.requires_grad
                or any(b.requires_grad for b in blocks)
                or any(b.requires_grad for b in previous_blocks)
            )
            defer_msg = (
                can_defer_msg_model
                and msg_grad_safe
                and getattr(decoder_layer, "gradient_checkpointing", False)
                and getattr(decoder_layer, "_get_fsdp_state", None) is None
            )
            if defer_msg:
                prev_h = (
                    previous_hidden_states
                    if previous_hidden_states.device == hidden_states.device
                    else previous_hidden_states.to(hidden_states.device)
                )
                prev_bs = (
                    previous_blocks
                    if (not previous_blocks or previous_blocks[-1].device == hidden_states.device)
                    else tuple(b.to(hidden_states.device) for b in previous_blocks)
                )
                spec = _LoopCallSpec(
                    len(blocks),
                    has_messages=False,
                    num_prev_blocks=len(prev_bs),
                    message_input_ref=msg_input_ref,
                    loop_layer_idx=loop_layer_idx,
                    rem_calls=total_calls - 1 - call_idx,
                    prev_mlp_ref=mlp_refs[call_idx - 1] if call_idx > 0 else None,
                    next_mlp_ref=mlp_refs[call_idx + 1] if call_idx + 1 < total_calls else None,
                )
                call_idx += 1
                new_hidden_states = decoder_layer(
                    hidden_states,
                    *blocks,
                    prev_h,
                    *prev_bs,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=conv_mask,
                    cache=None,
                    cache_offset=cache_offset,
                    position_ids=position_ids,
                    _loop_spec=spec,
                    **extra_kwargs,
                )
            else:
                messages = model.message_input(previous_blocks, previous_hidden_states, loop_layer_idx)
                spec = _LoopCallSpec(
                    len(blocks),
                    has_messages=True,
                    rem_calls=total_calls - 1 - call_idx,
                    prev_mlp_ref=mlp_refs[call_idx - 1] if call_idx > 0 else None,
                    next_mlp_ref=mlp_refs[call_idx + 1] if call_idx + 1 < total_calls else None,
                )
                call_idx += 1
                new_hidden_states = decoder_layer(
                    hidden_states,
                    *blocks,
                    messages,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=conv_mask,
                    cache=None,
                    cache_offset=cache_offset,
                    position_ids=position_ids,
                    _loop_spec=spec,
                    **extra_kwargs,
                )
            if decoder_layer.is_block_boundary:
                blocks.append(hidden_states)
            hidden_states = new_hidden_states

    # Post-loop layers
    for decoder_layer in model.layers[loop_end:]:
        if blocks and blocks[-1].device != hidden_states.device:
            blocks = [b.to(hidden_states.device) for b in blocks]
        spec = _LoopCallSpec(
            len(blocks),
            rem_calls=total_calls - 1 - call_idx,
            prev_mlp_ref=mlp_refs[call_idx - 1] if call_idx > 0 else None,
            next_mlp_ref=mlp_refs[call_idx + 1] if call_idx + 1 < total_calls else None,
        )
        call_idx += 1
        new_hidden_states = decoder_layer(
            hidden_states,
            *blocks,
            attention_mask=causal_mask_mapping[decoder_layer.attention_type],
            relative_distance=relative_distance_mapping[decoder_layer.attention_type],
            conv_mask=conv_mask,
            cache=None,
            position_ids=position_ids,
            _loop_spec=spec,
            **extra_kwargs,
        )
        if decoder_layer.is_block_boundary:
            blocks.append(hidden_states)
        hidden_states = new_hidden_states

    if blocks and blocks[-1].device != hidden_states.device:
        blocks = [b.to(hidden_states.device) for b in blocks]
    (hidden_states,), _ = _apply_residual_rms_norm_cast(
        model.final_input, (model.norm,), tuple(blocks), hidden_states, inputs_embeds.dtype
    )
    return hidden_states


class _LoopTrunkGraphModule(nn.Module):
    """Thin nn.Module view exposing exactly the decoder trunk parameters for ``make_graphed_callables``."""

    def __init__(
        self,
        model: nn.Module,
        causal_mask_mapping: dict,
        relative_distance_mapping: dict,
        frozen_embed_leaf: bool,
        is_arange_pos: bool,
        pos_restarts: bool,
        extra_kwargs: dict,
    ) -> None:
        super().__init__()
        self.layers = model.layers
        self.message_input = model.message_input
        self.final_input = model.final_input
        self.norm = model.norm
        self._model_ref = weakref.ref(model)
        self._causal_mask_mapping = causal_mask_mapping
        self._relative_distance_mapping = relative_distance_mapping
        self._frozen_embed_leaf = frozen_embed_leaf
        self._is_arange_pos = is_arange_pos
        self._pos_restarts = pos_restarts
        self._extra_kwargs = extra_kwargs

    def forward(self, inputs_embeds: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        model = self._model_ref()
        assert model is not None
        setattr(position_ids, POSITION_IS_ARANGE_ATTR, self._is_arange_pos)
        setattr(position_ids, POSITION_RESTARTS_ATTR, self._pos_restarts)
        return _run_loop_trunk(
            model,
            inputs_embeds,
            position_ids,
            self._causal_mask_mapping,
            self._relative_distance_mapping,
            None,
            self._frozen_embed_leaf,
            self._extra_kwargs,
        )


def _can_cudagraph_loop_trunk(
    model: nn.Module,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor | None,
    causal_mask_mapping: dict,
    conv_mask: torch.Tensor | None,
    extra_kwargs: dict,
) -> bool:
    if (
        not env_flag("HALO_INKLING2_LOOP_CUDAGRAPH", default=True)
        or not inputs_embeds.is_cuda
        or not model.training
        or not torch.is_grad_enabled()
        or is_adaptive_probe_active()
        or is_cuda_stream_capturing()
        or torch.compiler.is_compiling()
        or torch.is_anomaly_enabled()
        or conv_mask is not None
        or not isinstance(position_ids, torch.Tensor)
        or not position_ids.is_cuda
        or position_ids.ndim != 2
        or any(v is not None for v in causal_mask_mapping.values())
        or any(isinstance(v, torch.Tensor) for v in extra_kwargs.values())
        or inputs_embeds.shape[0] * inputs_embeds.shape[1] > _LOOP_CUDAGRAPH_MAX_TOKENS
        or getattr(model, "_get_fsdp_state", None) is not None
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or torch.nn.modules.module._global_backward_hooks
        or torch.nn.modules.module._global_backward_pre_hooks
    ):
        return False
    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    ):
        return False
    for sub in (model.message_input, model.final_input, model.norm):
        if _has_subtree_hooks(sub) or getattr(sub, "_get_fsdp_state", None) is not None:
            return False
    for layer in model.layers:
        if (
            getattr(layer, "gradient_checkpointing", False)
            or is_subblock_checkpointed(layer, "attn")
            or is_subblock_checkpointed(layer, "mlp")
            or getattr(layer, "_get_fsdp_state", None) is not None
            or _has_subtree_hooks(layer)
        ):
            return False
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            if getattr(mlp, "has_frozen_banks", False) or getattr(mlp, "ep_size", 1) > 1:
                return False
            if hasattr(mlp, "_use_grouped_mm") and not getattr(mlp, "_use_grouped_mm", False):
                return False
        for mod in layer.modules():
            if isinstance(mod, nn.Dropout) and mod.p > 0.0:
                return False
    return True


class _LoopGraphInFlightToken:
    """Weakref-able token owned by a graphed output's backward hook so abandoned forwards self-clear on GC."""


def _run_graphed_loop_guarded(
    state: dict,
    graphed: Callable,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor | None:
    live_token_ref = state.get("in_flight_ref")
    if state.get("in_flight") and live_token_ref is not None and live_token_ref() is not None:
        return None
    out = graphed(inputs_embeds, position_ids)
    grad_fn = out.grad_fn
    if grad_fn is not None:
        token = _LoopGraphInFlightToken()
        state["in_flight"] = True
        state["in_flight_ref"] = weakref.ref(token)

        def _clear_in_flight(_grad_inputs, _grad_outputs, _keep=token) -> None:
            state["in_flight"] = False
            state["in_flight_ref"] = None

        grad_fn.register_hook(_clear_in_flight)
    else:
        state["in_flight"] = False
        state["in_flight_ref"] = None
    return out


def _try_run_graphed_loop_trunk(
    model: nn.Module,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    causal_mask_mapping: dict,
    relative_distance_mapping: dict,
    frozen_embed_leaf: bool,
    extra_kwargs: dict,
) -> torch.Tensor | None:
    state = _loop_cudagraph_state.get(model)
    if state is None:
        state = {"failed": False, "key": None, "graphed": None, "seen": {}, "in_flight": False, "in_flight_ref": None}
        _loop_cudagraph_state[model] = state
    if state["failed"]:
        return None
    is_arange_pos = bool(getattr(position_ids, POSITION_IS_ARANGE_ATTR, False))
    pos_restarts = bool(getattr(position_ids, POSITION_RESTARTS_ATTR, False))
    if inputs_embeds.shape[0] != 1 and pos_restarts:
        return None
    trunk_roots = (model.layers, model.message_input, model.final_input, model.norm)
    trainable = [p for root in trunk_roots for p in root.parameters() if p.requires_grad]
    if not trainable:
        return None
    autocast_on = torch.is_autocast_enabled("cuda")
    autocast_dt = torch.get_autocast_dtype("cuda") if autocast_on else None
    key = (
        tuple(inputs_embeds.shape),
        inputs_embeds.dtype,
        inputs_embeds.device,
        inputs_embeds.requires_grad,
        tuple(position_ids.shape),
        position_ids.dtype,
        is_arange_pos,
        pos_restarts,
        frozen_embed_leaf,
        autocast_on,
        autocast_dt,
        tuple((id(p), p.data_ptr()) for p in trainable),
    )
    if state["key"] == key and state["graphed"] is not None:
        return _run_graphed_loop_guarded(state, state["graphed"], inputs_embeds, position_ids)

    # Require one eager uncheckpointed pass on this shape to compile/warm all Triton & cuBLAS kernels before capture.
    seen = state["seen"].get(key, 0)
    if seen < 1:
        state["seen"][key] = seen + 1
        return None
    if any(p.grad is not None for p in trainable):
        return None
    live_fn_ref = state.get("in_flight_ref")
    if state.get("in_flight") and live_fn_ref is not None and live_fn_ref() is not None:
        return None
    dev = inputs_embeds.device
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    if free_bytes < _LOOP_CUDAGRAPH_MIN_FREE_BYTES:
        return None

    # Release any prior graph before capturing a new shape so at most one graph pool exists.
    state["key"] = None
    state["graphed"] = None
    wrapper = _LoopTrunkGraphModule(
        model,
        causal_mask_mapping,
        relative_distance_mapping,
        frozen_embed_leaf,
        is_arange_pos,
        pos_restarts,
        extra_kwargs,
    )
    rng_state = torch.cuda.get_rng_state(dev)
    sample_embeds = inputs_embeds.detach().clone().requires_grad_(inputs_embeds.requires_grad)
    sample_pos = position_ids.detach().clone()
    try:
        with torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False):
            graphed = torch.cuda.make_graphed_callables(
                wrapper,
                (sample_embeds, sample_pos),
                num_warmup_iters=2,
                allow_unused_input=True,
            )
    except Exception as exc:
        state["failed"] = True
        for p in trainable:
            p.grad = None
        torch.cuda.set_rng_state(rng_state, dev)
        if is_global_main_process():
            logger.info(
                f"Inkling2 loop trunk CUDA graph capture skipped for shape {tuple(inputs_embeds.shape)}: {type(exc).__name__}: {exc}"
            )
        return None
    for p in trainable:
        p.grad = None
    torch.cuda.set_rng_state(rng_state, dev)
    state["key"] = key
    state["graphed"] = graphed
    if is_global_main_process():
        logger.info(
            f"Inkling2 loop trunk CUDA graph captured for shape {tuple(inputs_embeds.shape)} "
            f"({len(trainable)} trainable params)."
        )
    return _run_graphed_loop_guarded(state, graphed, inputs_embeds, position_ids)


def _loop_text_model_forward(upstream):
    """Zero-copy block-state loop model forward with RNG-free GC, deferred in-checkpoint ``message_input`` (saves
    24x ``[B, L, 4, H]`` fp32 checkpoint pins on single-GPU/non-FSDP LoRA), whole-trunk CUDA Graph capture on
    uncheckpointed single-GPU runs, and fused final residual norm."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        effective_use_cache = (
            bool(getattr(self.config, "use_cache", False)) and not (self.gradient_checkpointing and self.training)
            if use_cache is None
            else bool(use_cache)
        )
        needs_capture = any(
            kwargs.get(flag) or getattr(self.config, flag, False)
            for flag in ("output_hidden_states", "output_attentions", "output_router_logits")
        )
        return_dict = kwargs.get("return_dict")
        if return_dict is None:
            return_dict = getattr(self.config, "return_dict", True)
        if cache is not None or effective_use_cache or needs_capture or not return_dict:
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
        inputs_embeds, position_ids, causal_mask_mapping, relative_distance_mapping, conv_mask, frozen_embed_leaf = (
            _prepare_loop_text_model_inputs(self, input_ids, attention_mask, position_ids, inputs_embeds)
        )
        if _can_cudagraph_loop_trunk(self, inputs_embeds, position_ids, causal_mask_mapping, conv_mask, kwargs):
            graphed_out = _try_run_graphed_loop_trunk(
                self,
                inputs_embeds,
                position_ids,
                causal_mask_mapping,
                relative_distance_mapping,
                frozen_embed_leaf,
                kwargs,
            )
            if graphed_out is not None:
                return inkling2_loop_modeling.MoeModelOutputWithPast(last_hidden_state=graphed_out, cache=None)
        hidden_states = _run_loop_trunk(
            self,
            inputs_embeds,
            position_ids,
            causal_mask_mapping,
            relative_distance_mapping,
            conv_mask,
            frozen_embed_leaf,
            kwargs,
        )
        return inkling2_loop_modeling.MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=None)

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, POSITION_RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, POSITION_RESTARTS_ATTR, restarts)
    return restarts


def _resolve_conv_positions(convolution, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """Validate ``document_positions`` against the packed-row contract and return the single ``[1, N]`` row when
    document-boundary masking applies, else None."""
    positions = getattr(convolution, "document_positions", None)
    if positions is None:
        positions = getattr(_doc_positions_tls, "positions", None)
    if positions is None or positions.dim() != 2 or getattr(positions, POSITION_IS_ARANGE_ATTR, False):
        return None
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return None
    if hidden_states.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
                "run as one [1, N] row."
            )
        return None
    return positions


def _short_convolution_forward(upstream):
    """Fused Triton depthwise causal short convolution on CUDA (handling both packed and unpacked rows without host
    syncs or ``index_add`` copies); CPU / cached / ``seq_idx`` / unsupported dtypes run the eager path."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        positions = None if cache is not None else _resolve_conv_positions(self, hidden_states)
        if cache is None and kwargs.get("seq_idx") is None:
            weight = self.conv1d.weight.squeeze(1)
            bias = self.conv1d.bias
            mask_ok = (
                conv_mask is None
                or (conv_mask.is_cuda and conv_mask.numel() == hidden_states.shape[0] * hidden_states.shape[1])
            ) and (positions is None or positions.is_cuda)
            if mask_ok and supports_fused_short_conv(hidden_states, weight, *(() if bias is None else (bias,))):
                return fused_static_short_conv(hidden_states, weight, bias, conv_mask, positions)
        taps = () if positions is None else crossing_taps(positions, self.conv_kernel_size)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """Fused Triton dynamic depthwise causal short convolution on CUDA (no ``[B, L, H_kv, D, K]`` allocations, for both
    packed and unpacked rows); CPU / cached / ``seq_idx`` / unsupported dtypes run the eager path."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        positions = None if cache is not None else _resolve_conv_positions(self, hidden_states)
        if cache is None and kwargs.get("seq_idx") is None:
            mask_ok = (
                conv_mask is None
                or (conv_mask.is_cuda and conv_mask.numel() == hidden_states.shape[0] * hidden_states.shape[1])
            ) and (positions is None or positions.is_cuda)
            if mask_ok and supports_fused_short_conv(hidden_states, self.static_weight, self.weight_proj.weight):
                dynamic_weights = self.weight_proj(dynamic_input)
                return fused_dynamic_short_conv(
                    hidden_states,
                    self.static_weight,
                    dynamic_weights,
                    conv_mask,
                    positions,
                    self.num_heads,
                )
        taps = () if positions is None else crossing_taps(positions, self.conv_kernel_size)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


class _SoftcappedSwiGLUForward:
    """Descriptor binding ``Inkling2SoftcappedSwiGLU.forward`` to a :class:`SoftcappedSwiGLUCombine` so EP's
    ``_adopt_expert_compute`` latches packed SwiGLU automatically while preserving class-level signature inspection."""

    def __init__(self, upstream):
        self._upstream = upstream
        self.__name__ = "forward"
        self.__signature__ = inspect.signature(upstream)

    def __call__(_desc, self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return _desc.__get__(self)(gate, up)

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        gate_cap = getattr(instance, "gate_softcap", None)
        up_cap = getattr(instance, "up_softcap", None)
        gate_val = getattr(gate_cap, "softcap", None)
        up_val = getattr(up_cap, "softcap", None)
        if (
            gate_cap is not None
            and up_cap is not None
            and not _has_module_hooks(gate_cap)
            and not _has_module_hooks(up_cap)
            and isinstance(gate_val, (int, float))
            and isinstance(up_val, (int, float))
            and gate_val > 0.0
            and up_val > 0.0
        ):
            return SoftcappedSwiGLUCombine(
                activation=-1,
                gate_softcap=float(gate_val),
                up_softcap=float(up_val),
            )
        return functools.partial(self._upstream, instance)


def _query_projection_forward(upstream):
    """Routes plain frozen-base PEFT LoRA ``self.linear`` through :class:`_FusedFrozenBaseLoraLinear` when safe."""

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        params = _extract_fused_lora_params(self.linear, hidden_states)
        if params is None:
            return upstream(self, hidden_states, position_ids)
        states = _apply_fused_frozen_base_lora_linear(hidden_states, *params)
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        return _apply_head_norm_transposed(self.norm, states, position_ids)

    return forward


def _kv_projection_forward(upstream):
    """Routes plain frozen-base PEFT LoRA ``self.linear`` through :class:`_FusedFrozenBaseLoraLinear` when safe."""

    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        cache=None,
        conv_mask: torch.Tensor | None = None,
        cache_offset: int = 0,
        **kwargs,
    ) -> torch.Tensor:
        params = _extract_fused_lora_params(self.linear, hidden_states)
        if params is None:
            return upstream(self, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
        states = _apply_fused_frozen_base_lora_linear(hidden_states, *params)
        states = self.sconv(
            states, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        return _apply_head_norm_transposed(self.norm, states)

    return forward


def _supports_fused_attention_gate(attn_mod: nn.Module, hidden_states: torch.Tensor, cache) -> bool:
    if (
        cache is not None
        or not hidden_states.is_cuda
        or hidden_states.dtype == torch.float16
        or not uses_fused_inkling2_attention()
        or (attn_mod.training and attn_mod.attention_dropout)
        or attn_mod.config._attn_implementation != INKLING2_RELATIVE_FLEX
    ):
        return False
    if (
        ALL_ATTENTION_FUNCTIONS.get_interface(attn_mod.config._attn_implementation, None)
        is not inkling2_relative_flex_attention
    ):
        return False
    o_proj = attn_mod.o_proj
    return type(o_proj) in _GATED_O_PROJ_TYPES and "forward" not in o_proj.__dict__ and not _has_module_hooks(o_proj)


def _is_plain_wrapper(module: nn.Module, expected_types: tuple[type, ...]) -> bool:
    return type(module) in expected_types and "forward" not in module.__dict__ and not _has_module_hooks(module)


def _apply_dynamic_conv_and_norm(
    kv_mod: nn.Module,
    states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    conv_mask: torch.Tensor | None,
    positions: torch.Tensor | None,
    input_shape: tuple[int, ...],
    *,
    replay_slot: dict | None = None,
    replay_key: str = "",
    is_recompute: bool = False,
    reserve_margin_bytes: int = 0,
) -> torch.Tensor:
    """Fuse ``dynamic_short_conv -> ScaledL2Clip/L2Clip -> transpose(1, 2)`` into one kernel when weights are frozen."""
    sconv = kv_mod.sconv
    norm = kv_mod.norm
    norm_t = type(norm)
    if norm_t in _SCALED_L2_CLIP_TYPES:
        scale = norm.scale
        threshold = norm.threshold
        no_log_scale = True
    elif norm_t in _L2_CLIP_TYPES:
        scale = None
        threshold = norm.threshold
        no_log_scale = True
    else:
        scale = getattr(norm, "scale", None)
        threshold = getattr(norm, "threshold", 0.0)
        no_log_scale = getattr(norm, "log_scale", None) is None
    if (
        not sconv.static_weight.requires_grad
        and not _has_module_hooks(norm)
        and no_log_scale
        and threshold > 0.0
        and states.shape[-1] == sconv.num_heads * kv_mod.head_dim
        and (
            scale is None
            or (
                not scale.requires_grad
                and scale.ndim == 2
                and scale.shape[0] == sconv.num_heads
                and scale.shape[1] == kv_mod.head_dim
                and supports_fused_short_conv(states, sconv.static_weight, dynamic_weights, scale)
            )
        )
        and (scale is not None or supports_fused_short_conv(states, sconv.static_weight, dynamic_weights))
    ):
        sw = sconv.static_weight
        conv_sig = (
            id(kv_mod),
            sw.shape,
            sw.dtype,
            sw.device,
            sw._version,
            None if scale is None else (scale.shape, scale.dtype, scale.device, scale._version),
            float(threshold),
            sconv.num_heads,
            states.shape,
            states.dtype,
            states.device,
            dynamic_weights.shape,
            dynamic_weights.dtype,
            None if conv_mask is None else (conv_mask.shape, conv_mask.dtype, conv_mask.device, conv_mask._version),
            None if positions is None else (positions.shape, positions.dtype, positions.device, positions._version),
        )
        if not torch.is_grad_enabled() and replay_slot is not None and not is_recompute and replay_key:
            norm_slot: list[tuple[torch.Tensor, tuple] | None] = [None]
            out = fused_dynamic_short_conv_l2_clip(
                states,
                sw,
                dynamic_weights,
                scale,
                threshold,
                conv_mask,
                positions,
                sconv.num_heads,
                norm_slot=norm_slot,
            )
            if norm_slot[0] is not None:
                norm_buf, meta = norm_slot[0]
                prev_entry = replay_slot.pop(replay_key, None)
                if prev_entry is not None and prev_entry[-1] is not None:
                    prev_entry[-1].release()
                lease = _reserve_inkling2_proj_replay_bytes(
                    out.device, out.nbytes + norm_buf.nbytes, reserve_margin_bytes=reserve_margin_bytes
                )
                if lease is not None:
                    replay_slot[replay_key] = (out.detach(), norm_buf, meta, conv_sig, lease)
            return out
        if torch.is_grad_enabled() and replay_slot is not None and is_recompute and replay_key:
            entry = replay_slot.pop(replay_key, None)
            if entry is not None:
                saved_out, saved_norm, meta, saved_sig, lease = entry
                if lease is not None:
                    lease.release()
                if (
                    not torch.is_anomaly_enabled()
                    and saved_sig == conv_sig
                    and saved_out.is_contiguous()
                    and saved_norm.is_contiguous()
                    and saved_out.device == states.device
                    and saved_out.dtype == states.dtype
                    and saved_norm.device == states.device
                ):
                    return replay_dynamic_short_conv_l2_clip(
                        states, sw, dynamic_weights, scale, saved_out, saved_norm, conv_mask, positions, meta
                    )
        return fused_dynamic_short_conv_l2_clip(
            states, sw, dynamic_weights, scale, threshold, conv_mask, positions, sconv.num_heads
        )
    conv_out = fused_dynamic_short_conv(
        states, sconv.static_weight, dynamic_weights, conv_mask, positions, sconv.num_heads
    )
    return _apply_head_norm_transposed(norm, conv_out.view(*input_shape, -1, kv_mod.head_dim))


def _run_fused_kv_projection(
    kv_mod: nn.Module,
    kv_hidden_states: torch.Tensor,
    input_shape: tuple[int, ...],
    conv_mask: torch.Tensor | None,
    cache_offset: int,
    kwargs: dict,
    *,
    autocast_dtype: torch.dtype | None | bool = False,
    checked_fsdp_groups: set[int] | None = None,
) -> torch.Tensor:
    """Fuse ``kv_mod.linear`` with ``kv_mod.sconv.weight_proj`` on full-attention dynamic convolutions so both share
    one packed tiny GEMM and one in-place ``grad_x.addmm_``."""
    sconv = getattr(kv_mod, "sconv", None)
    if (
        kwargs.get("seq_idx") is None
        and _is_plain_wrapper(kv_mod, _KV_PROJ_TYPES)
        and _is_plain_wrapper(sconv, _DYNAMIC_SCONV_TYPES)
    ):
        positions = _resolve_conv_positions(sconv, kv_hidden_states)
        mask_ok = (
            conv_mask is None
            or (conv_mask.is_cuda and conv_mask.numel() == kv_hidden_states.shape[0] * kv_hidden_states.shape[1])
        ) and (positions is None or positions.is_cuda)
        lin_spec = _extract_shared_proj_spec(
            kv_mod.linear, kv_hidden_states, autocast_dtype=autocast_dtype, checked_fsdp_groups=checked_fsdp_groups
        )
        wp_spec = _extract_shared_proj_spec(
            sconv.weight_proj,
            kv_hidden_states,
            autocast_dtype=autocast_dtype,
            checked_fsdp_groups=checked_fsdp_groups,
        )
        if (
            mask_ok
            and lin_spec is not None
            and wp_spec is not None
            and lin_spec[4] == wp_spec[4]
            and supports_fused_short_conv(kv_hidden_states, sconv.static_weight, wp_spec[0])
        ):
            states, dynamic_weights = _apply_fused_shared_projections(kv_hidden_states, [lin_spec, wp_spec])
            return _apply_dynamic_conv_and_norm(kv_mod, states, dynamic_weights, conv_mask, positions, input_shape)
    return kv_mod(kv_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)


class _AttnFusionSlot(NamedTuple):
    is_lora: bool
    lin: nn.Module
    base_layer: nn.Module
    lora_a: nn.Module | None
    lora_b: nn.Module | None
    lora_dropout: nn.Module | None
    adapter: str
    scaling: float


class _AttnFusionPlan(NamedTuple):
    key: tuple
    mod_refs: tuple
    slots: tuple[_AttnFusionSlot, ...]
    slot_pos: tuple[int, int, int, int, int, int, int, int]
    fsdp_groups: tuple[object, ...]
    hook_modules: tuple[nn.Module, ...]
    compute_dtype: torch.dtype
    strict_dtype: bool
    k_sconv: nn.Module | None
    v_sconv: nn.Module | None
    o_slot: _AttnFusionSlot | None = None
    k_kv_slots: tuple[_AttnFusionSlot, _AttnFusionSlot] | None = None
    v_kv_slots: tuple[_AttnFusionSlot, _AttnFusionSlot] | None = None
    k_lin_slot: _AttnFusionSlot | None = None
    v_lin_slot: _AttnFusionSlot | None = None


_ATTN_SLOT_MAP = MappingProxyType({"q": 0, "k": 1, "k_wp": 2, "v": 3, "v_wp": 4, "rel": 5, "sink": 6, "gate": 7})


def _collect_fsdp_group(module: nn.Module, out: list[object], seen: set[int]) -> None:
    if type(module) is nn.Linear:
        return
    get_state = getattr(module, "_get_fsdp_state", None)
    if callable(get_state):
        group = getattr(get_state(), "_fsdp_param_group", None)
        if group is not None and id(group) not in seen:
            seen.add(id(group))
            out.append(group)


def _build_attn_fusion_slot(
    lin: nn.Module,
    spec: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, torch.dtype],
    fsdp_groups: list[object],
    fsdp_seen: set[int],
    hook_mods: list[nn.Module],
) -> _AttnFusionSlot:
    if spec[1] is not None:
        adapter = lin.active_adapters[0]
        base_layer = lin.base_layer
        lora_a = lin.lora_A[adapter]
        lora_b = lin.lora_B[adapter]
        lora_drop = lin.lora_dropout[adapter]
        _collect_fsdp_group(base_layer, fsdp_groups, fsdp_seen)
        hook_mods.extend((lin, base_layer, lora_a, lora_b))
        return _AttnFusionSlot(True, lin, base_layer, lora_a, lora_b, lora_drop, adapter, spec[3])
    _collect_fsdp_group(lin, fsdp_groups, fsdp_seen)
    hook_mods.append(lin)
    return _AttnFusionSlot(False, lin, lin, None, None, None, "", 0.0)


def _validate_attn_fusion_slot(
    slot: _AttnFusionSlot,
    dev: torch.device,
    x_dtype: torch.dtype,
    strict_dtype: bool,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, torch.dtype] | None:
    base_layer = slot.base_layer
    if slot.is_lora and slot.lin.base_layer is not base_layer:
        return None
    if base_layer.bias is not None:
        return None
    base_w = base_layer.weight
    if (
        base_w.requires_grad
        or base_w.ndim != 2
        or base_w.numel() == 0
        or base_w.device != dev
        or (base_w.dtype != x_dtype if strict_dtype else base_w.dtype not in _FUSED_DTYPES)
        or getattr(base_w, "_local_tensor", None) is not None
    ):
        return None
    if not slot.is_lora:
        return base_w, None, None, 0.0, compute_dtype
    lin = slot.lin
    adapter = slot.adapter
    active = lin.active_adapters
    if (
        lin.merged
        or lin.disable_adapters
        or getattr(lin, "fan_in_fan_out", False)
        or len(active) != 1
        or active[0] != adapter
        or adapter not in lin.lora_A
        or lin.lora_A[adapter] is not slot.lora_a
        or adapter not in lin.lora_B
        or lin.lora_B[adapter] is not slot.lora_b
        or adapter not in lin.lora_dropout
        or lin.lora_dropout[adapter] is not slot.lora_dropout
        or lin.scaling.get(adapter) != slot.scaling
        or getattr(lin, "lora_variant", _EMPTY_MAP).get(adapter)
        or getattr(lin, "use_dora", _EMPTY_MAP).get(adapter, False)
        or getattr(lin, "lora_magnitude_vector", None)
        or slot.lora_a.bias is not None
        or slot.lora_b.bias is not None
    ):
        return None
    a_w = slot.lora_a.weight
    b_w = slot.lora_b.weight
    if (
        a_w.ndim != 2
        or b_w.ndim != 2
        or a_w.numel() == 0
        or b_w.numel() == 0
        or a_w.device != dev
        or b_w.device != dev
        or (
            a_w.dtype != x_dtype or b_w.dtype != x_dtype
            if strict_dtype
            else (a_w.dtype not in _FUSED_DTYPES or b_w.dtype not in _FUSED_DTYPES)
        )
        or getattr(a_w, "_local_tensor", None) is not None
        or getattr(b_w, "_local_tensor", None) is not None
    ):
        return None
    return base_w, a_w, b_w, slot.scaling, compute_dtype


def _try_run_attn_fusion_plan(
    plan: _AttnFusionPlan,
    hidden_states: torch.Tensor,
    key: tuple,
    mod_refs: tuple,
    *,
    key_hidden_states: torch.Tensor | None = None,
    value_hidden_states: torch.Tensor | None = None,
    replay_slot: dict | None = None,
    is_recompute: bool = False,
    reserve_margin_bytes: int = 0,
) -> (
    tuple[
        tuple[torch.Tensor, ...],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.dtype] | None,
        list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, torch.dtype]] | None,
        list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, torch.dtype]] | None,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.dtype] | None,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.dtype] | None,
    ]
    | None
):
    """Validate live FSDP, hook, LoRA-adapter, and weight invariants without caching weight tensors; execute the
    shared projection fusion directly and return live validated specs for ``o_proj`` and full-layer ``k/v``, or
    ``None`` to rebuild."""
    if plan.key != key or plan.mod_refs != mod_refs:
        return None
    for group in plan.fsdp_groups:
        if not bool(getattr(group, "is_unsharded", False)):
            return None
    for mod in plan.hook_modules:
        if (
            mod._forward_hooks
            or mod._forward_pre_hooks
            or mod._backward_hooks
            or mod._backward_pre_hooks
            or "forward" in mod.__dict__
        ):
            return None
    dev = hidden_states.device
    x_dtype = hidden_states.dtype
    if plan.k_sconv is not None:
        sw = plan.k_sconv.static_weight
        if sw.device != dev or sw.dtype not in _FUSED_DTYPES or type(sw) not in (torch.Tensor, nn.Parameter):
            return None
    if plan.v_sconv is not None:
        sw = plan.v_sconv.static_weight
        if sw.device != dev or sw.dtype not in _FUSED_DTYPES or type(sw) not in (torch.Tensor, nn.Parameter):
            return None
    compute_dtype = plan.compute_dtype
    strict_dtype = plan.strict_dtype
    specs: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, torch.dtype]] = []
    for slot in plan.slots:
        spec = _validate_attn_fusion_slot(slot, dev, x_dtype, strict_dtype, compute_dtype)
        if spec is None:
            return None
        specs.append(spec)

    o_spec = None
    if plan.o_slot is not None:
        if not plan.o_slot.is_lora:
            return None
        o_spec = _validate_attn_fusion_slot(plan.o_slot, dev, x_dtype, strict_dtype, compute_dtype)
        if o_spec is None:
            return None

    k_kv_specs = None
    if plan.k_kv_slots is not None:
        if (
            key_hidden_states is None
            or key_hidden_states.device != dev
            or key_hidden_states.dtype != x_dtype
            or key_hidden_states.shape[:-1] != hidden_states.shape[:-1]
            or type(key_hidden_states) not in (torch.Tensor, nn.Parameter)
            or key_hidden_states.ndim != 3
            or key_hidden_states.numel() == 0
        ):
            return None
        s0 = _validate_attn_fusion_slot(plan.k_kv_slots[0], dev, x_dtype, strict_dtype, compute_dtype)
        s1 = _validate_attn_fusion_slot(plan.k_kv_slots[1], dev, x_dtype, strict_dtype, compute_dtype)
        if s0 is None or s1 is None:
            return None
        k_kv_specs = [s0, s1]

    v_kv_specs = None
    if plan.v_kv_slots is not None:
        if (
            value_hidden_states is None
            or value_hidden_states.device != dev
            or value_hidden_states.dtype != x_dtype
            or value_hidden_states.shape[:-1] != hidden_states.shape[:-1]
            or type(value_hidden_states) not in (torch.Tensor, nn.Parameter)
            or value_hidden_states.ndim != 3
            or value_hidden_states.numel() == 0
        ):
            return None
        s0 = _validate_attn_fusion_slot(plan.v_kv_slots[0], dev, x_dtype, strict_dtype, compute_dtype)
        s1 = _validate_attn_fusion_slot(plan.v_kv_slots[1], dev, x_dtype, strict_dtype, compute_dtype)
        if s0 is None or s1 is None:
            return None
        v_kv_specs = [s0, s1]

    k_lin_spec = None
    if plan.k_lin_slot is not None:
        if (
            not plan.k_lin_slot.is_lora
            or key_hidden_states is None
            or key_hidden_states.device != dev
            or key_hidden_states.dtype != x_dtype
            or key_hidden_states.shape[:-1] != hidden_states.shape[:-1]
            or type(key_hidden_states) not in (torch.Tensor, nn.Parameter)
            or key_hidden_states.ndim != 3
            or key_hidden_states.numel() == 0
        ):
            return None
        k_lin_spec = _validate_attn_fusion_slot(plan.k_lin_slot, dev, x_dtype, strict_dtype, compute_dtype)
        if k_lin_spec is None:
            return None

    v_lin_spec = None
    if plan.v_lin_slot is not None:
        if (
            not plan.v_lin_slot.is_lora
            or value_hidden_states is None
            or value_hidden_states.device != dev
            or value_hidden_states.dtype != x_dtype
            or value_hidden_states.shape[:-1] != hidden_states.shape[:-1]
            or type(value_hidden_states) not in (torch.Tensor, nn.Parameter)
            or value_hidden_states.ndim != 3
            or value_hidden_states.numel() == 0
        ):
            return None
        v_lin_spec = _validate_attn_fusion_slot(plan.v_lin_slot, dev, x_dtype, strict_dtype, compute_dtype)
        if v_lin_spec is None:
            return None

    return (
        _apply_fused_shared_projections(
            hidden_states,
            specs,
            replay_slot=replay_slot,
            replay_key="shared",
            is_recompute=is_recompute,
            reserve_margin_bytes=reserve_margin_bytes,
            slot_tag=plan.slot_pos,
        ),
        o_spec,
        k_kv_specs,
        v_kv_specs,
        k_lin_spec,
        v_lin_spec,
    )


def _run_fused_gated_attention_body(
    attn_mod: nn.Module,
    hidden_states: torch.Tensor,
    key_hidden_states: torch.Tensor,
    value_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor,
    conv_mask: torch.Tensor | None,
    cache_offset: int,
    kwargs: dict,
    *,
    attn_replay_slot: dict | None,
    is_recompute: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    input_shape = hidden_states.shape[:-1]
    position_ids = kwargs["position_ids"]
    q_mod = attn_mod.q_proj
    k_mod = attn_mod.k_proj
    v_mod = attn_mod.v_proj
    rel_mod = attn_mod.relative_position_bias
    sink_proj = attn_mod.sink_proj
    gate_proj = attn_mod.o_proj.gate_proj

    same_k = key_hidden_states is hidden_states
    same_v = value_hidden_states is hidden_states
    k_sconv = getattr(k_mod, "sconv", None)
    v_sconv = getattr(v_mod, "sconv", None)
    no_seq_idx = kwargs.get("seq_idx") is None
    sconv_mask_ok = conv_mask is None or (
        conv_mask.is_cuda and conv_mask.numel() == hidden_states.shape[0] * hidden_states.shape[1]
    )
    k_sconv_pos = (
        _resolve_conv_positions(k_sconv, key_hidden_states)
        if (k_sconv is not None and no_seq_idx and sconv_mask_ok)
        else None
    )
    v_sconv_pos = (
        _resolve_conv_positions(v_sconv, value_hidden_states)
        if (v_sconv is not None and no_seq_idx and sconv_mask_ok)
        else None
    )
    k_pos_ok = k_sconv_pos is None or k_sconv_pos.is_cuda
    v_pos_ok = v_sconv_pos is None or v_sconv_pos.is_cuda
    rel_compact = (
        bool(getattr(rel_mod, "emits_compact_logits", False))
        and relative_distance.shape[-2] == relative_distance.shape[-1]
    )
    ac_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
    o_lin = getattr(attn_mod.o_proj, "linear", None)
    plan_key = (
        same_k,
        same_v,
        no_seq_idx and sconv_mask_ok and k_pos_ok,
        no_seq_idx and sconv_mask_ok and v_pos_ok,
        rel_compact,
        type(hidden_states) in (torch.Tensor, nn.Parameter),
        hidden_states.device,
        hidden_states.dtype,
        ac_dtype,
        hidden_states.ndim >= 2 and hidden_states.numel() > 0,
    )
    mod_refs = (
        q_mod,
        getattr(q_mod, "linear", None),
        k_mod,
        getattr(k_mod, "linear", None),
        k_sconv,
        None if k_sconv is None else getattr(k_sconv, "weight_proj", None),
        v_mod,
        getattr(v_mod, "linear", None),
        v_sconv,
        None if v_sconv is None else getattr(v_sconv, "weight_proj", None),
        rel_mod,
        getattr(rel_mod, "linear", None),
        sink_proj,
        gate_proj,
        o_lin,
    )

    raw_outs: tuple[torch.Tensor, ...] | None = None
    o_spec = None
    k_kv_specs = None
    v_kv_specs = None
    k_lin_spec = None
    v_lin_spec = None
    slot_pos = (-1, -1, -1, -1, -1, -1, -1, -1)
    rem_tls = getattr(_attn_rem_layers_tls, "val", None)
    rem_layers = _attn_remaining_layers.get(attn_mod, 0) if rem_tls is None else rem_tls
    n_heads_attn = getattr(getattr(attn_mod, "config", None), "num_attention_heads", 36)
    attn_bytes_est = hidden_states.nbytes + (hidden_states.numel() // hidden_states.shape[-1]) * n_heads_attn * 4
    shared_replay_margin = (rem_layers + 1) * attn_bytes_est
    o_proj_replay_margin = rem_layers * attn_bytes_est
    if is_recompute and attn_replay_slot is not None and "shared" in attn_replay_slot:
        shared_entry = attn_replay_slot["shared"]
        evicted_keys = shared_entry[5]
        if evicted_keys:
            saved_meta = shared_entry[2]
            saved_dtype = shared_entry[3]
            evicted_ok = not torch.is_anomaly_enabled()
            for slot_idx, dep_key in evicted_keys.items():
                if not evicted_ok:
                    break
                out_f = saved_meta[slot_idx][0]
                if dep_key == "q_norm":
                    evicted_ok = out_f % q_mod.head_dim == 0 and _is_l2_clip_replay_entry_valid(
                        attn_replay_slot.get("q_norm"),
                        q_mod.norm,
                        (*input_shape, out_f // q_mod.head_dim, q_mod.head_dim),
                        position_ids,
                        hidden_states.device,
                        saved_dtype,
                    )
                elif dep_key == "rel_norm":
                    evicted_ok = (
                        rel_mod.proj.ndim == 2
                        and out_f % rel_mod.num_heads == 0
                        and _is_l2_clip_replay_entry_valid(
                            attn_replay_slot.get("rel_norm"),
                            rel_mod.norm,
                            (*input_shape, rel_mod.num_heads, out_f // rel_mod.num_heads),
                            position_ids,
                            hidden_states.device,
                            saved_dtype,
                        )
                    )
                else:
                    evicted_ok = False
            if not evicted_ok:
                dropped = attn_replay_slot.pop("shared", None)
                if dropped is not None and dropped[-1] is not None:
                    dropped[-1].release()
    plan_bucket_key = (same_k, same_v)
    cached_plans = getattr(attn_mod, "_inkling2_attn_fusion_plans", None)
    cached_plan = cached_plans.get(plan_bucket_key) if isinstance(cached_plans, dict) else None
    if cached_plan is not None:
        plan_res = _try_run_attn_fusion_plan(
            cached_plan,
            hidden_states,
            plan_key,
            mod_refs,
            key_hidden_states=key_hidden_states,
            value_hidden_states=value_hidden_states,
            replay_slot=attn_replay_slot,
            is_recompute=is_recompute,
            reserve_margin_bytes=shared_replay_margin,
        )
        if plan_res is not None:
            raw_outs, o_spec, k_kv_specs, v_kv_specs, k_lin_spec, v_lin_spec = plan_res
            slot_pos = cached_plan.slot_pos

    checked_fsdp_groups: set[int] | None = None
    if raw_outs is None:
        candidates: list[tuple[str, nn.Module]] = []
        wrapper_mods: list[nn.Module] = []
        if _is_plain_wrapper(q_mod, _QUERY_PROJ_TYPES):
            candidates.append(("q", q_mod.linear))
            wrapper_mods.append(q_mod)
        if same_k and _is_plain_wrapper(k_mod, _KV_PROJ_TYPES):
            candidates.append(("k", k_mod.linear))
            wrapper_mods.append(k_mod)
            if (
                no_seq_idx
                and sconv_mask_ok
                and k_pos_ok
                and _is_plain_wrapper(k_sconv, _DYNAMIC_SCONV_TYPES)
                and supports_fused_short_conv(hidden_states, k_sconv.static_weight)
            ):
                candidates.append(("k_wp", k_sconv.weight_proj))
                wrapper_mods.append(k_sconv)
        if same_v and _is_plain_wrapper(v_mod, _KV_PROJ_TYPES):
            candidates.append(("v", v_mod.linear))
            wrapper_mods.append(v_mod)
            if (
                no_seq_idx
                and sconv_mask_ok
                and v_pos_ok
                and _is_plain_wrapper(v_sconv, _DYNAMIC_SCONV_TYPES)
                and supports_fused_short_conv(hidden_states, v_sconv.static_weight)
            ):
                candidates.append(("v_wp", v_sconv.weight_proj))
                wrapper_mods.append(v_sconv)
        if rel_compact and _is_plain_wrapper(rel_mod, _REL_BIAS_TYPES):
            candidates.append(("rel", rel_mod.linear))
            wrapper_mods.append(rel_mod)
        candidates.append(("sink", sink_proj))
        candidates.append(("gate", gate_proj))

        fused_names: list[str] = []
        fused_lins: list[nn.Module] = []
        fused_specs: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, torch.dtype]] = []
        checked_fsdp_groups = set()
        for name, lin in candidates:
            if (name == "k_wp" and "k" not in fused_names) or (name == "v_wp" and "v" not in fused_names):
                continue
            spec = _extract_shared_proj_spec(
                lin, hidden_states, autocast_dtype=ac_dtype, checked_fsdp_groups=checked_fsdp_groups
            )
            if spec is not None and (not fused_specs or spec[4] == fused_specs[0][4]):
                fused_names.append(name)
                fused_lins.append(lin)
                fused_specs.append(spec)

        if len(fused_specs) >= 2:
            pos_list = [-1, -1, -1, -1, -1, -1, -1, -1]
            for out_idx, name in enumerate(fused_names):
                pos_list[_ATTN_SLOT_MAP[name]] = out_idx
            slot_pos = tuple(pos_list)
            raw_outs = _apply_fused_shared_projections(
                hidden_states,
                fused_specs,
                replay_slot=attn_replay_slot,
                replay_key="shared",
                is_recompute=is_recompute,
                reserve_margin_bytes=shared_replay_margin,
                slot_tag=slot_pos,
            )
            compute_dtype = fused_specs[0][4]
            plan_slots: list[_AttnFusionSlot] = []
            fsdp_groups: list[object] = []
            fsdp_seen: set[int] = set()
            hook_mods: list[nn.Module] = list(wrapper_mods)
            for lin, spec in zip(fused_lins, fused_specs, strict=True):
                plan_slots.append(_build_attn_fusion_slot(lin, spec, fsdp_groups, fsdp_seen, hook_mods))

            o_slot: _AttnFusionSlot | None = None
            if o_lin is not None:
                o_params = _extract_fused_lora_params(
                    o_lin, hidden_states, autocast_dtype=ac_dtype, checked_fsdp_groups=checked_fsdp_groups
                )
                if o_params is not None and o_params[4] == compute_dtype:
                    o_spec = o_params
                    o_slot = _build_attn_fusion_slot(o_lin, o_params, fsdp_groups, fsdp_seen, hook_mods)

            k_kv_slots: tuple[_AttnFusionSlot, _AttnFusionSlot] | None = None
            k_plan_sconv = k_sconv if pos_list[2] >= 0 else None
            if (
                not same_k
                and no_seq_idx
                and sconv_mask_ok
                and k_pos_ok
                and key_hidden_states.ndim == 3
                and key_hidden_states.shape[:-1] == input_shape
                and key_hidden_states.device == hidden_states.device
                and key_hidden_states.dtype == hidden_states.dtype
                and _is_plain_wrapper(k_mod, _KV_PROJ_TYPES)
                and _is_plain_wrapper(k_sconv, _DYNAMIC_SCONV_TYPES)
                and supports_fused_short_conv(key_hidden_states, k_sconv.static_weight)
            ):
                k_ls = _extract_shared_proj_spec(
                    k_mod.linear, key_hidden_states, autocast_dtype=ac_dtype, checked_fsdp_groups=checked_fsdp_groups
                )
                k_ws = (
                    _extract_shared_proj_spec(
                        k_sconv.weight_proj,
                        key_hidden_states,
                        autocast_dtype=ac_dtype,
                        checked_fsdp_groups=checked_fsdp_groups,
                    )
                    if k_ls is not None and k_ls[4] == compute_dtype
                    else None
                )
                if k_ws is not None and k_ws[4] == compute_dtype:
                    hook_mods.extend((k_mod, k_sconv))
                    k_kv_slots = (
                        _build_attn_fusion_slot(k_mod.linear, k_ls, fsdp_groups, fsdp_seen, hook_mods),
                        _build_attn_fusion_slot(k_sconv.weight_proj, k_ws, fsdp_groups, fsdp_seen, hook_mods),
                    )
                    k_kv_specs = [k_ls, k_ws]
                    k_plan_sconv = k_sconv

            v_kv_slots: tuple[_AttnFusionSlot, _AttnFusionSlot] | None = None
            v_plan_sconv = v_sconv if pos_list[4] >= 0 else None
            if (
                not same_v
                and no_seq_idx
                and sconv_mask_ok
                and v_pos_ok
                and value_hidden_states.ndim == 3
                and value_hidden_states.shape[:-1] == input_shape
                and value_hidden_states.device == hidden_states.device
                and value_hidden_states.dtype == hidden_states.dtype
                and _is_plain_wrapper(v_mod, _KV_PROJ_TYPES)
                and _is_plain_wrapper(v_sconv, _DYNAMIC_SCONV_TYPES)
                and supports_fused_short_conv(value_hidden_states, v_sconv.static_weight)
            ):
                v_ls = _extract_shared_proj_spec(
                    v_mod.linear,
                    value_hidden_states,
                    autocast_dtype=ac_dtype,
                    checked_fsdp_groups=checked_fsdp_groups,
                )
                v_ws = (
                    _extract_shared_proj_spec(
                        v_sconv.weight_proj,
                        value_hidden_states,
                        autocast_dtype=ac_dtype,
                        checked_fsdp_groups=checked_fsdp_groups,
                    )
                    if v_ls is not None and v_ls[4] == compute_dtype
                    else None
                )
                if v_ws is not None and v_ws[4] == compute_dtype:
                    hook_mods.extend((v_mod, v_sconv))
                    v_kv_slots = (
                        _build_attn_fusion_slot(v_mod.linear, v_ls, fsdp_groups, fsdp_seen, hook_mods),
                        _build_attn_fusion_slot(v_sconv.weight_proj, v_ws, fsdp_groups, fsdp_seen, hook_mods),
                    )
                    v_kv_specs = [v_ls, v_ws]
                    v_plan_sconv = v_sconv

            k_lin_slot: _AttnFusionSlot | None = None
            if (
                not same_k
                and k_kv_slots is None
                and key_hidden_states.ndim == 3
                and key_hidden_states.shape[:-1] == input_shape
                and key_hidden_states.device == hidden_states.device
                and key_hidden_states.dtype == hidden_states.dtype
                and _is_plain_wrapper(k_mod, _KV_PROJ_TYPES)
                and type(k_sconv) not in _DYNAMIC_SCONV_TYPES
            ):
                k_lp = _extract_fused_lora_params(
                    k_mod.linear, key_hidden_states, autocast_dtype=ac_dtype, checked_fsdp_groups=checked_fsdp_groups
                )
                if k_lp is not None and k_lp[4] == compute_dtype:
                    hook_mods.append(k_mod)
                    k_lin_spec = k_lp
                    k_lin_slot = _build_attn_fusion_slot(k_mod.linear, k_lp, fsdp_groups, fsdp_seen, hook_mods)

            v_lin_slot: _AttnFusionSlot | None = None
            if (
                not same_v
                and v_kv_slots is None
                and value_hidden_states.ndim == 3
                and value_hidden_states.shape[:-1] == input_shape
                and value_hidden_states.device == hidden_states.device
                and value_hidden_states.dtype == hidden_states.dtype
                and _is_plain_wrapper(v_mod, _KV_PROJ_TYPES)
                and type(v_sconv) not in _DYNAMIC_SCONV_TYPES
            ):
                v_lp = _extract_fused_lora_params(
                    v_mod.linear, value_hidden_states, autocast_dtype=ac_dtype, checked_fsdp_groups=checked_fsdp_groups
                )
                if v_lp is not None and v_lp[4] == compute_dtype:
                    hook_mods.append(v_mod)
                    v_lin_spec = v_lp
                    v_lin_slot = _build_attn_fusion_slot(v_mod.linear, v_lp, fsdp_groups, fsdp_seen, hook_mods)

            slot_pos = tuple(pos_list)
            dedup_hooks = tuple({id(m): m for m in hook_mods}.values())
            plans_map = getattr(attn_mod, "_inkling2_attn_fusion_plans", None)
            if not isinstance(plans_map, dict):
                plans_map = {}
                attn_mod._inkling2_attn_fusion_plans = plans_map
            plans_map[plan_bucket_key] = _AttnFusionPlan(
                key=plan_key,
                mod_refs=mod_refs,
                slots=tuple(plan_slots),
                slot_pos=slot_pos,
                fsdp_groups=tuple(fsdp_groups),
                hook_modules=dedup_hooks,
                compute_dtype=compute_dtype,
                strict_dtype=ac_dtype is None,
                k_sconv=k_plan_sconv,
                v_sconv=v_plan_sconv,
                o_slot=o_slot,
                k_kv_slots=k_kv_slots,
                v_kv_slots=v_kv_slots,
                k_lin_slot=k_lin_slot,
                v_lin_slot=v_lin_slot,
            )
        else:
            plans_map = getattr(attn_mod, "_inkling2_attn_fusion_plans", None)
            if isinstance(plans_map, dict):
                plans_map.pop(plan_bucket_key, None)

    q_i, k_i, k_wp_i, v_i, v_wp_i, rel_i, sink_i, gate_i = slot_pos
    raw_outs_list: list[torch.Tensor | None] = list(raw_outs) if raw_outs is not None else []
    del raw_outs

    if q_i >= 0:
        q_raw = raw_outs_list[q_i]
        raw_outs_list[q_i] = None
        query_states = _apply_head_norm_transposed(
            q_mod.norm,
            q_raw.view(*input_shape, -1, q_mod.head_dim),
            position_ids,
            replay_slot=attn_replay_slot,
            replay_key="q_norm",
            is_recompute=is_recompute,
            reserve_margin_bytes=shared_replay_margin,
            evict_shared_slot=q_i,
        )
        del q_raw
    else:
        query_states = q_mod(hidden_states, position_ids)

    if k_i >= 0:
        k_raw = raw_outs_list[k_i]
        raw_outs_list[k_i] = None
        if k_wp_i >= 0:
            k_wp_raw = raw_outs_list[k_wp_i]
            raw_outs_list[k_wp_i] = None
            key_states = _apply_dynamic_conv_and_norm(
                k_mod,
                k_raw,
                k_wp_raw,
                conv_mask,
                k_sconv_pos,
                input_shape,
                replay_slot=attn_replay_slot,
                replay_key="k_conv",
                is_recompute=is_recompute,
                reserve_margin_bytes=shared_replay_margin,
            )
            del k_wp_raw
        else:
            k_states = k_mod.sconv(
                k_raw,
                key_hidden_states,
                cache=None,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
            key_states = _apply_head_norm_transposed(k_mod.norm, k_states.view(*input_shape, -1, k_mod.head_dim))
            del k_states
        del k_raw
    elif k_kv_specs is not None:
        k_states, k_dyn = _apply_fused_shared_projections(
            key_hidden_states,
            k_kv_specs,
            replay_slot=attn_replay_slot,
            replay_key="k_kv",
            is_recompute=is_recompute,
            reserve_margin_bytes=shared_replay_margin,
        )
        key_states = _apply_dynamic_conv_and_norm(
            k_mod,
            k_states,
            k_dyn,
            conv_mask,
            k_sconv_pos,
            input_shape,
            replay_slot=attn_replay_slot,
            replay_key="k_conv",
            is_recompute=is_recompute,
            reserve_margin_bytes=shared_replay_margin,
        )
        del k_states, k_dyn
    elif k_lin_spec is not None:
        k_raw = _apply_fused_frozen_base_lora_linear(
            key_hidden_states,
            *k_lin_spec,
            replay_slot=attn_replay_slot,
            replay_key="k_lin",
            is_recompute=is_recompute,
            reserve_margin_bytes=shared_replay_margin,
        )
        k_states = k_mod.sconv(
            k_raw,
            key_hidden_states,
            cache=None,
            conv_mask=conv_mask,
            cache_offset=cache_offset,
            **kwargs,
        )
        del k_raw
        key_states = _apply_head_norm_transposed(
            k_mod.norm,
            k_states.view(*input_shape, -1, k_mod.head_dim),
            replay_slot=attn_replay_slot,
            replay_key="k_norm",
            is_recompute=is_recompute,
            reserve_margin_bytes=shared_replay_margin,
        )
        del k_states
    else:
        key_states = _run_fused_kv_projection(
            k_mod,
            key_hidden_states,
            input_shape,
            conv_mask,
            cache_offset,
            kwargs,
            autocast_dtype=ac_dtype,
            checked_fsdp_groups=checked_fsdp_groups,
        )

    if v_i >= 0:
        v_raw = raw_outs_list[v_i]
        raw_outs_list[v_i] = None
        if v_wp_i >= 0:
            v_wp_raw = raw_outs_list[v_wp_i]
            raw_outs_list[v_wp_i] = None
            value_states = _apply_dynamic_conv_and_norm(
                v_mod,
                v_raw,
                v_wp_raw,
                conv_mask,
                v_sconv_pos,
                input_shape,
                replay_slot=attn_replay_slot,
                replay_key="v_conv",
                is_recompute=is_recompute,
                reserve_margin_bytes=shared_replay_margin,
            )
            del v_wp_raw
        else:
            v_states = v_mod.sconv(
                v_raw,
                value_hidden_states,
                cache=None,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
            value_states = _apply_head_norm_transposed(v_mod.norm, v_states.view(*input_shape, -1, v_mod.head_dim))
            del v_states
        del v_raw
    elif v_kv_specs is not None:
        v_states, v_dyn = _apply_fused_shared_projections(
            value_hidden_states,
            v_kv_specs,
            replay_slot=attn_replay_slot,
            replay_key="v_kv",
            is_recompute=is_recompute,
            reserve_margin_bytes=shared_replay_margin,
        )
        value_states = _apply_dynamic_conv_and_norm(
            v_mod,
            v_states,
            v_dyn,
            conv_mask,
            v_sconv_pos,
            input_shape,
            replay_slot=attn_replay_slot,
            replay_key="v_conv",
            is_recompute=is_recompute,
            reserve_margin_bytes=shared_replay_margin,
        )
        del v_states, v_dyn
    elif v_lin_spec is not None:
        v_raw = _apply_fused_frozen_base_lora_linear(
            value_hidden_states,
            *v_lin_spec,
            replay_slot=attn_replay_slot,
            replay_key="v_lin",
            is_recompute=is_recompute,
            reserve_margin_bytes=shared_replay_margin,
        )
        v_states = v_mod.sconv(
            v_raw,
            value_hidden_states,
            cache=None,
            conv_mask=conv_mask,
            cache_offset=cache_offset,
            **kwargs,
        )
        del v_raw
        value_states = _apply_head_norm_transposed(
            v_mod.norm,
            v_states.view(*input_shape, -1, v_mod.head_dim),
            replay_slot=attn_replay_slot,
            replay_key="v_norm",
            is_recompute=is_recompute,
            reserve_margin_bytes=shared_replay_margin,
        )
        del v_states
    else:
        value_states = _run_fused_kv_projection(
            v_mod,
            value_hidden_states,
            input_shape,
            conv_mask,
            cache_offset,
            kwargs,
            autocast_dtype=ac_dtype,
            checked_fsdp_groups=checked_fsdp_groups,
        )

    fresh_internal_bias = False
    if rel_i >= 0:
        rel_raw = raw_outs_list[rel_i]
        raw_outs_list[rel_i] = None
        position_bias = _relative_position_bias_from_states(
            rel_mod,
            rel_raw.view(*input_shape, rel_mod.num_heads, -1),
            position_ids,
            triton_attn_ok=True,
            replay_slot=attn_replay_slot,
            replay_key="rel_norm",
            is_recompute=is_recompute,
            reserve_margin_bytes=shared_replay_margin,
            evict_shared_slot=rel_i,
        )
        del rel_raw
        fresh_internal_bias = not isinstance(position_bias, FactorizedRelativeBias)
    else:
        position_bias = rel_mod(hidden_states, relative_distance, position_ids)

    if sink_i >= 0:
        sinks_raw = raw_outs_list[sink_i]
        raw_outs_list[sink_i] = None
    else:
        sinks_raw = sink_proj(hidden_states)
    sinks = sinks_raw.transpose(1, 2).unsqueeze(-1)
    if gate_i >= 0:
        gate_logits = raw_outs_list[gate_i]
        raw_outs_list[gate_i] = None
        # Do not let Triton attention overwrite gate_logits in place when Pass-1 stashed raw_outs for Pass-2 replay.
        gate_from_fresh_linear = attn_replay_slot is None or "shared" not in attn_replay_slot
    else:
        gate_logits = _apply_maybe_fused_lora_linear(gate_proj, hidden_states, autocast_dtype=ac_dtype)
        gate_from_fresh_linear = (
            type(gate_proj) is nn.Linear
            and not _has_module_hooks(gate_proj)
            and not torch.nn.modules.module._global_forward_hooks
        )
    del raw_outs_list

    heads, head_dim = query_states.shape[1], query_states.shape[3]
    fused_gate = gate_logits.shape == (*input_shape, heads * head_dim) and gate_logits.device == query_states.device
    output_gate = gate_logits.reshape(*input_shape, heads, head_dim) if fused_gate else None
    fresh_output_gate = (
        fused_gate and gate_from_fresh_linear and gate_logits._base is None and gate_logits.is_contiguous()
    )
    if fused_gate:
        del gate_logits
    batch_sz, seq_len = input_shape[0], input_shape[1]
    triton_mask_ok = attention_mask is None or (
        attention_mask.ndim == 2
        and attention_mask.device == query_states.device
        and attention_mask.shape == (batch_sz, seq_len)
    )
    direct_triton = (
        position_ids is not None
        and position_bias is not None
        and position_ids.device == query_states.device
        and triton_mask_ok
        and key_states.shape[2] == seq_len
        and (
            supports_factorized_inkling2_attention(
                query_states,
                key_states,
                value_states,
                position_bias.relative_states,
                position_bias.proj,
                sinks,
                output_gate=output_gate,
            )
            if isinstance(position_bias, FactorizedRelativeBias)
            else supports_fused_inkling2_attention(
                query_states,
                key_states,
                value_states,
                position_bias,
                sinks,
                output_gate=output_gate,
            )
        )
    )
    if direct_triton:
        attn_output = run_triton_inkling2_attention(
            query_states,
            key_states,
            value_states,
            position_bias,
            sinks,
            position_ids,
            attention_mask,
            attn_mod.sliding_window,
            attn_mod.scaling,
            output_gate=output_gate,
            overwrite_bias=fresh_internal_bias,
            overwrite_gate=fresh_output_gate,
            replay_module=attn_mod,
        )
        attn_weights = None
    else:
        attn_output, attn_weights = inkling2_relative_flex_attention(
            attn_mod,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0,
            scaling=attn_mod.scaling,
            sliding_window=attn_mod.sliding_window,
            position_bias=position_bias,
            sinks=sinks,
            output_gate=output_gate,
            overwrite_bias=fresh_internal_bias,
            overwrite_gate=fresh_output_gate,
            **kwargs,
        )
    del query_states, key_states, value_states, position_bias, sinks, sinks_raw, output_gate
    attn_output = attn_output.reshape(*input_shape, -1)
    if not attn_output.is_contiguous():
        attn_output = attn_output.contiguous()
    if not fused_gate:
        if supports_fused_sigmoid_gate_mul(attn_output, gate_logits):
            attn_output = fused_sigmoid_gate_mul(attn_output, gate_logits)
        else:
            attn_output = (attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)
        del gate_logits
    if (
        o_spec is not None
        and attn_output.device == hidden_states.device
        and attn_output.dtype == hidden_states.dtype
        and type(attn_output) in (torch.Tensor, nn.Parameter)
    ):
        return (
            _apply_fused_frozen_base_lora_linear(
                attn_output,
                *o_spec,
                replay_slot=attn_replay_slot,
                replay_key="o_proj",
                is_recompute=is_recompute,
                reserve_margin_bytes=o_proj_replay_margin,
            ),
            attn_weights,
        )
    return (
        _apply_maybe_fused_lora_linear(
            attn_mod.o_proj.linear, attn_output, autocast_dtype=ac_dtype, checked_fsdp_groups=checked_fsdp_groups
        ),
        attn_weights,
    )


def _run_fused_gated_attention(
    attn_mod: nn.Module,
    hidden_states: torch.Tensor,
    key_hidden_states: torch.Tensor,
    value_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor,
    conv_mask: torch.Tensor | None,
    cache_offset: int,
    kwargs: dict,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fuse shared-input attention projections (packed LoRA A + in-place ``grad_x.addmm_``) and ``o_proj.gate_proj``
    sigmoid gating into the Triton attention epilogue."""
    n_tokens_attn = hidden_states.shape[0] * hidden_states.shape[1] if hidden_states.ndim >= 2 else 0
    with _inkling2_proj_replay_scope(attn_mod, is_cuda=hidden_states.is_cuda, n_tokens=n_tokens_attn) as (
        attn_replay_slot,
        is_recompute,
    ):
        return _run_fused_gated_attention_body(
            attn_mod,
            hidden_states,
            key_hidden_states,
            value_hidden_states,
            attention_mask,
            relative_distance,
            conv_mask,
            cache_offset,
            kwargs,
            attn_replay_slot=attn_replay_slot,
            is_recompute=is_recompute,
        )


def _sliding_attention_forward(upstream):
    """Fuses ``o_proj`` sigmoid gating into Triton attention on uncached CUDA forwards; delegates all else upstream."""

    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        relative_distance: torch.Tensor,
        conv_mask: torch.Tensor | None = None,
        cache=None,
        key_hidden_states: torch.Tensor | None = None,
        value_hidden_states: torch.Tensor | None = None,
        cache_offset: int = 0,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Under sub-block attention checkpointing, Pass-2 runs on the autograd thread without the outer layer TLS.
        prev_pos = getattr(_doc_positions_tls, "positions", None)
        bound_pos = prev_pos is None and cache is None and kwargs.get("position_ids") is not None
        if bound_pos:
            _doc_positions_tls.positions = kwargs.get("position_ids")
        try:
            if _supports_fused_attention_gate(self, hidden_states, cache):
                return _run_fused_gated_attention(
                    self,
                    hidden_states,
                    hidden_states if key_hidden_states is None else key_hidden_states,
                    hidden_states if value_hidden_states is None else value_hidden_states,
                    attention_mask,
                    relative_distance,
                    conv_mask,
                    cache_offset,
                    kwargs,
                )
            return upstream(
                self,
                hidden_states,
                attention_mask,
                relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                key_hidden_states=key_hidden_states,
                value_hidden_states=value_hidden_states,
                cache_offset=cache_offset,
                **kwargs,
            )
        finally:
            if bound_pos:
                _doc_positions_tls.positions = prev_pos

    return forward


def _full_attention_forward(upstream):
    """Fuses ``o_proj`` sigmoid gating into Triton attention on uncached CUDA forwards; delegates all else upstream."""

    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        key_hidden_states: torch.Tensor,
        value_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        relative_distance: torch.Tensor,
        conv_mask: torch.Tensor | None = None,
        cache=None,
        cache_offset: int = 0,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        prev_pos = getattr(_doc_positions_tls, "positions", None)
        bound_pos = prev_pos is None and cache is None and kwargs.get("position_ids") is not None
        if bound_pos:
            _doc_positions_tls.positions = kwargs.get("position_ids")
        try:
            if _supports_fused_attention_gate(self, hidden_states, cache):
                return _run_fused_gated_attention(
                    self,
                    hidden_states,
                    key_hidden_states,
                    value_hidden_states,
                    attention_mask,
                    relative_distance,
                    conv_mask,
                    cache_offset,
                    kwargs,
                )
            return upstream(
                self,
                hidden_states,
                key_hidden_states,
                value_hidden_states,
                attention_mask,
                relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                cache_offset=cache_offset,
                **kwargs,
            )
        finally:
            if bound_pos:
                _doc_positions_tls.positions = prev_pos

    return forward


def _gated_output_projection_forward(upstream):
    """Fuses the fp32 sigmoid gate and routes plain frozen-base PEFT LoRA ``self.linear`` through
    :class:`_FusedFrozenBaseLoraLinear` while delegating all other paths to the modules directly."""

    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if attn_output.device.type == "cuda" and hidden_states.device == attn_output.device:
            gate_logits = self.gate_proj(hidden_states)
            if supports_fused_sigmoid_gate_mul(attn_output, gate_logits):
                return _apply_maybe_fused_lora_linear(self.linear, fused_sigmoid_gate_mul(attn_output, gate_logits))
            gate = torch.sigmoid(gate_logits.float())
            return _apply_maybe_fused_lora_linear(self.linear, (attn_output.float() * gate).to(attn_output.dtype))
        return upstream(self, attn_output, hidden_states)

    return forward


def _unweighted_rms_norm_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if supports_fused_inkling2_norm(hidden_states):
            return fused_unweighted_rms_norm(hidden_states, self.eps)
        return upstream(self, hidden_states)

    return forward


def _l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if supports_fused_inkling2_norm(hidden_states):
            return fused_l2_clip(hidden_states, self.threshold)
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if supports_fused_inkling2_norm(hidden_states, self.scale) and tuple(hidden_states.shape[-2:]) == tuple(
            self.scale.shape
        ):
            return fused_l2_clip(hidden_states, self.threshold, self.scale)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if (
            supports_fused_inkling2_norm(hidden_states, self.scale, position_ids)
            and hidden_states.ndim == 4
            and tuple(hidden_states.shape[-2:]) == tuple(self.scale.shape)
            and position_ids is not None
            and position_ids.ndim == 2
            and position_ids.shape[1] == hidden_states.shape[1]
            and position_ids.shape[0] in (1, hidden_states.shape[0])
        ):
            return fused_l2_clip(
                hidden_states,
                self.l2_clip.threshold,
                self.scale,
                position_ids,
                self.log_scale.log_scaling_alpha,
                self.log_scale.log_scaling_n_floor,
                position_is_arange=bool(getattr(position_ids, POSITION_IS_ARANGE_ATTR, False)),
            )
        return upstream(self, hidden_states, position_ids)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "softcapped_swiglu": cls("SoftcappedSwiGLU").forward,
        "query_projection": cls("QueryProjection").forward,
        "kv_projection": cls("KeyValueProjection").forward,
        "sliding_attention": cls("SlidingAttention").forward,
        "full_attention": cls("FullAttention").forward,
        "gated_output_projection": cls("GatedOutputProjection").forward,
        "unweighted_rms_norm": cls("UnweightedRMSNorm").forward,
        "l2_clip": cls("L2Clip").forward,
        "scaled_l2_clip": cls("ScaledL2Clip").forward,
        "log_scaled_l2_clip": cls("LogScaledL2Clip").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(upstream["softcapped_swiglu"], ("self", "gate", "up"), "_softcapped_swiglu_forward")
    verify_upstream_parameters(
        upstream["query_projection"], ("self", "hidden_states", "position_ids"), "_query_projection_forward"
    )
    verify_upstream_parameters(
        upstream["kv_projection"],
        ("self", "hidden_states", "cache", "conv_mask", "cache_offset", "kwargs"),
        "_kv_projection_forward",
    )
    verify_upstream_parameters(
        upstream["sliding_attention"],
        (
            "self",
            "hidden_states",
            "attention_mask",
            "relative_distance",
            "conv_mask",
            "cache",
            "key_hidden_states",
            "value_hidden_states",
            "cache_offset",
            "kwargs",
        ),
        "_sliding_attention_forward",
    )
    verify_upstream_parameters(
        upstream["full_attention"],
        (
            "self",
            "hidden_states",
            "key_hidden_states",
            "value_hidden_states",
            "attention_mask",
            "relative_distance",
            "conv_mask",
            "cache",
            "cache_offset",
            "kwargs",
        ),
        "_full_attention_forward",
    )
    verify_upstream_parameters(
        upstream["gated_output_projection"],
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(
        upstream["unweighted_rms_norm"], ("self", "hidden_states"), "_unweighted_rms_norm_forward"
    )
    verify_upstream_parameters(upstream["l2_clip"], ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        upstream["scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        upstream["log_scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(cls("SoftcappedSwiGLU"), _SoftcappedSwiGLUForward(upstream["softcapped_swiglu"]))
    patch_layer_forward(cls("QueryProjection"), _query_projection_forward(upstream["query_projection"]))
    patch_layer_forward(cls("KeyValueProjection"), _kv_projection_forward(upstream["kv_projection"]))
    patch_layer_forward(cls("SlidingAttention"), _sliding_attention_forward(upstream["sliding_attention"]))
    patch_layer_forward(cls("FullAttention"), _full_attention_forward(upstream["full_attention"]))
    patch_layer_forward(
        cls("GatedOutputProjection"), _gated_output_projection_forward(upstream["gated_output_projection"])
    )
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward(upstream["unweighted_rms_norm"]))
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward(upstream["l2_clip"]))
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward(upstream["scaled_l2_clip"]))
    patch_layer_forward(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward(upstream["log_scaled_l2_clip"]))
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    text_model = inkling2_modeling.Inkling2TextModel
    if text_model.forward is UPSTREAM_TEXT_MODEL_FORWARD:
        verify_upstream_parameters(
            text_model.forward,
            ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
            "_text_model_forward",
        )
        for layer_name in ("Inkling2SlidingDecoderLayer", "Inkling2FullDecoderLayer"):
            verify_upstream_parameters(
                getattr(inkling2_modeling, layer_name).forward,
                (
                    "self",
                    "hidden_states",
                    "block_states",
                    "attention_mask",
                    "relative_distance",
                    "conv_mask",
                    "cache",
                    "kwargs",
                ),
                "_decoder_layer_blocks_forward",
            )
        patch_layer_forward(text_model, _text_model_forward(text_model.forward))
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    loop_text_model = inkling2_loop_modeling.Inkling2LoopTextModel
    if loop_text_model.forward is UPSTREAM_LOOP_TEXT_MODEL_FORWARD:
        verify_upstream_parameters(
            loop_text_model.forward,
            ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
            "_loop_text_model_forward",
        )
        for layer_name in ("Inkling2LoopSlidingDecoderLayer", "Inkling2LoopFullDecoderLayer"):
            verify_upstream_parameters(
                getattr(inkling2_loop_modeling, layer_name).forward,
                (
                    "self",
                    "hidden_states",
                    "block_states",
                    "attention_mask",
                    "relative_distance",
                    "conv_mask",
                    "cache",
                    "kwargs",
                ),
                "_decoder_layer_blocks_forward",
            )
        for layer_name in ("Inkling2LoopSlidingLoopDecoderLayer", "Inkling2LoopFullLoopDecoderLayer"):
            verify_upstream_parameters(
                getattr(inkling2_loop_modeling, layer_name).forward,
                (
                    "self",
                    "hidden_states",
                    "block_states",
                    "messages",
                    "attention_mask",
                    "relative_distance",
                    "conv_mask",
                    "cache",
                    "cache_offset",
                    "kwargs",
                ),
                "_decoder_layer_blocks_forward",
            )
        patch_layer_forward(loop_text_model, _loop_text_model_forward(loop_text_model.forward))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
