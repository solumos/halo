"""Muse Spark's fused Triton kernels and fp32-gate residual mix behind ``HALO_MUSE_SPARK_KERNELS``. Every patched module
preserves upstream's precision (including fp32 residual mixing when weights are stored in bf16) and falls back cleanly
to eager PyTorch off CUDA or where a kernel cannot run."""

from __future__ import annotations

import logging

import torch
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_spark import modeling_muse_spark

from halo.env import env_flag
from halo.kernels.muse_spark import (
    centered_rms_norm,
    input_scaled_rms_norm,
    input_scaled_rms_norm_residual_gate,
    residual_gate_mix,
    rms_norm_residual_gate,
    rms_norm_scale_bthd_to_bhtd,
    rms_norm_sigmoid_gate,
    warm_muse_spark_kernels,
)
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The forwards transformers ships, before apply_muse_spark_patches replaces them.
UPSTREAM_RESIDUAL_GATE_FORWARD = modeling_muse_spark.MuseSparkResidualGate.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_spark.MuseSparkTextCenteredRMSNorm.forward
UPSTREAM_INPUT_SCALED_RMS_NORM_FORWARD = modeling_muse_spark.MuseSparkTextInputScaledRMSNorm.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_muse_spark.MuseSparkTextDecoderLayer.forward
UPSTREAM_ATTENTION_FORWARD = modeling_muse_spark.MuseSparkTextAttention.forward

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_EXPECTED_FALLBACK = "off CUDA, empty or misshapen input"
_warned_fallbacks: set[str] = set()


def uses_muse_spark_kernels() -> bool:
    """Read per call so tests and A/B runs toggle without reinstalling."""
    return env_flag("HALO_MUSE_SPARK_KERNELS", True)


def _log_fallback(reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            reason,
            "Muse Spark fused kernels fall back to eager where a module has %s.",
            reason,
        )


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    """Exact Parameter or Tensor check without importing ``torch.distributed``, rejecting sharded DTensors."""
    return type(tensor) in (nn.Parameter, torch.Tensor) and not hasattr(tensor, "_local_tensor")


def _norm_unfusable_reason(module: nn.Module, x: torch.Tensor) -> str | None:
    if _has_hooks(module):
        return "forward or backward hooks on a norm module"
    weight = module.weight
    if not _is_plain_tensor(weight):
        return "non-plain norm weight tensor (such as a sharded DTensor)"
    if not x.is_cuda or x.numel() == 0 or x.shape[-1] != weight.numel():
        return _EXPECTED_FALLBACK
    if x.dtype not in _SUPPORTED_DTYPES or weight.dtype not in _SUPPORTED_DTYPES:
        return f"unsupported norm dtypes ({x.dtype}, {weight.dtype})"
    return None


def _residual_gate_unfusable_reason(
    module: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor
) -> str | None:
    if _has_hooks(module):
        return "forward or backward hooks on a residual gate"
    gate = module.gate
    if not _is_plain_tensor(gate):
        return "non-plain residual gate tensor (such as a sharded DTensor)"
    if (
        not residual.is_cuda
        or not hidden_states.is_cuda
        or residual.numel() == 0
        or residual.shape != hidden_states.shape
        or residual.shape[-1] != gate.numel()
    ):
        return _EXPECTED_FALLBACK
    if (
        residual.dtype not in _SUPPORTED_DTYPES
        or hidden_states.dtype not in _SUPPORTED_DTYPES
        or gate.dtype not in _SUPPORTED_DTYPES
    ):
        return f"unsupported residual-gate dtypes ({residual.dtype}, {hidden_states.dtype}, {gate.dtype})"
    return None


def _is_norm_fusable(module: nn.Module, x: torch.Tensor) -> bool:
    if not uses_muse_spark_kernels():
        return False
    reason = _norm_unfusable_reason(module, x)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def _is_residual_gate_fusable(module: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor) -> bool:
    if not uses_muse_spark_kernels():
        return False
    reason = _residual_gate_unfusable_reason(module, residual, hidden_states)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def _is_weightless_norm_fusable(module: nn.Module, x: torch.Tensor) -> bool:
    return (
        not getattr(module, "with_scale", True)
        and not _has_hooks(module)
        and x.is_cuda
        and x.numel() > 0
        and x.dtype in _SUPPORTED_DTYPES
    )


def _can_fuse_attn_residual(layer: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor) -> bool:
    return (
        type(layer.post_attention_residual_gate).forward is _residual_gate_forward
        and _is_weightless_norm_fusable(layer.post_attention_layernorm, hidden_states)
        and _is_residual_gate_fusable(layer.post_attention_residual_gate, residual, hidden_states)
    )


def _can_fuse_ffn_residual(layer: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor) -> bool:
    return (
        type(layer.post_feedforward_residual_gate).forward is _residual_gate_forward
        and type(layer.post_feedforward_layernorm).forward is _input_scaled_rms_norm_forward
        and _is_norm_fusable(layer.post_feedforward_layernorm, hidden_states)
        and _is_residual_gate_fusable(layer.post_feedforward_residual_gate, residual, hidden_states)
    )


def _can_fuse_attention(module: nn.Module, hidden_states: torch.Tensor) -> bool:
    return (
        uses_muse_spark_kernels()
        and hidden_states.is_cuda
        and hidden_states.numel() > 0
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and not getattr(module.qk_norm, "with_scale", True)
        and not getattr(module.o_norm, "with_scale", True)
        and not _has_hooks(module.qk_norm)
        and not _has_hooks(module.o_norm)
    )


def _residual_gate_eager_fp32(self, residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """The upstream forward with the gate upcast at use, so alpha, beta and the mix run in fp32 as on its fp32 gate."""
    w = self.gate.float() / self.temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=self.eps))
    return (alpha * residual + beta * hidden_states).to(residual.dtype)


def _residual_gate_forward(self, residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    if not _is_residual_gate_fusable(self, residual, hidden_states):
        return _residual_gate_eager_fp32(self, residual, hidden_states)
    width = self.gate.numel()
    mixed = residual_gate_mix(
        residual.reshape(-1, width),
        hidden_states.reshape(-1, width),
        self.gate,
        self.temperature,
        self.eps,
    )
    return mixed.view(residual.shape)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not _is_norm_fusable(self, x):
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, x)
    width = self.weight.numel()
    return centered_rms_norm(x.reshape(-1, width), self.weight, self.eps).view(x.shape)


def _input_scaled_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not _is_norm_fusable(self, x):
        return UPSTREAM_INPUT_SCALED_RMS_NORM_FORWARD(self, x)
    width = self.weight.numel()
    return input_scaled_rms_norm(x.reshape(-1, width), self.weight, self.eps).view(x.shape)


@takes_legacy_cache_names
def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    if not uses_muse_spark_kernels() or not hidden_states.is_cuda or hidden_states.numel() == 0:
        return UPSTREAM_DECODER_LAYER_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    if _can_fuse_attn_residual(self, residual, hidden_states):
        width = self.post_attention_residual_gate.gate.numel()
        hidden_states = rms_norm_residual_gate(
            residual.reshape(-1, width),
            hidden_states.reshape(-1, width),
            self.post_attention_residual_gate.gate,
            self.post_attention_residual_gate.temperature,
            self.post_attention_residual_gate.eps,
            self.post_attention_layernorm.eps,
        ).view(residual.shape)
    else:
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.post_attention_residual_gate(residual, hidden_states)

    residual = hidden_states
    hidden_states = self.pre_feedforward_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    if _can_fuse_ffn_residual(self, residual, hidden_states):
        width = self.post_feedforward_residual_gate.gate.numel()
        hidden_states = input_scaled_rms_norm_residual_gate(
            residual.reshape(-1, width),
            hidden_states.reshape(-1, width),
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_residual_gate.gate,
            self.post_feedforward_residual_gate.temperature,
            self.post_feedforward_residual_gate.eps,
            self.post_feedforward_layernorm.eps,
        ).view(residual.shape)
    else:
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = self.post_feedforward_residual_gate(residual, hidden_states)
    return hidden_states


@takes_legacy_cache_names
def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not _can_fuse_attention(self, hidden_states):
        return UPSTREAM_ATTENTION_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = rms_norm_scale_bthd_to_bhtd(
        self.q_proj(hidden_states).view(hidden_shape), self.qk_norm.eps, float(self.qk_scale_factor)
    )
    key_states = rms_norm_scale_bthd_to_bhtd(self.k_proj(hidden_states).view(hidden_shape), self.qk_norm.eps, 1.0)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    if position_embeddings is not None:
        cos, sin = position_embeddings
        query_states, key_states = modeling_muse_spark.apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_spark.eager_attention_forward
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

    gate_logits = self.gate_proj(hidden_states)
    attn_output = rms_norm_sigmoid_gate(attn_output, gate_logits, self.o_norm.eps).reshape(*input_shape, -1)
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def warm_muse_spark(model: nn.Module) -> None:
    """Compile every Muse Spark Triton kernel that ``model``'s CUDA modules will launch, so no step compiles mid-run.
    Rank-local, no collective; a no-op with the knob off."""
    if not uses_muse_spark_kernels() or not torch.cuda.is_available():
        return
    by_device: dict[tuple[torch.device, torch.dtype], tuple[set, set, set, set, set, set]] = {}

    def _bucket(device: torch.device, dtype: torch.dtype):
        return by_device.setdefault((device, dtype), (set(), set(), set(), set(), set(), set()))

    for module in model.modules():
        if isinstance(module, modeling_muse_spark.MuseSparkTextCenteredRMSNorm):
            param = module.weight
            if param.is_cuda and param.dtype in _SUPPORTED_DTYPES and _is_plain_tensor(param):
                _bucket(param.device, param.dtype)[0].add((param.numel(), float(module.eps)))
        elif isinstance(module, modeling_muse_spark.MuseSparkTextInputScaledRMSNorm):
            param = module.weight
            if param.is_cuda and param.dtype in _SUPPORTED_DTYPES and _is_plain_tensor(param):
                _bucket(param.device, param.dtype)[1].add((param.numel(), float(module.eps)))
        elif isinstance(module, modeling_muse_spark.MuseSparkResidualGate):
            param = module.gate
            if param.is_cuda and param.dtype in _SUPPORTED_DTYPES and _is_plain_tensor(param):
                _bucket(param.device, param.dtype)[2].add(
                    (param.numel(), float(module.temperature), float(module.eps))
                )
        elif isinstance(module, modeling_muse_spark.MuseSparkTextDecoderLayer):
            attn_gate = module.post_attention_residual_gate.gate
            if attn_gate.is_cuda and attn_gate.dtype in _SUPPORTED_DTYPES and _is_plain_tensor(attn_gate):
                _bucket(attn_gate.device, attn_gate.dtype)[3].add(
                    (
                        attn_gate.numel(),
                        float(module.post_attention_residual_gate.temperature),
                        float(module.post_attention_residual_gate.eps),
                        float(module.post_attention_layernorm.eps),
                    )
                )
            ffn_gate = module.post_feedforward_residual_gate.gate
            if ffn_gate.is_cuda and ffn_gate.dtype in _SUPPORTED_DTYPES and _is_plain_tensor(ffn_gate):
                _bucket(ffn_gate.device, ffn_gate.dtype)[4].add(
                    (
                        ffn_gate.numel(),
                        float(module.post_feedforward_residual_gate.temperature),
                        float(module.post_feedforward_residual_gate.eps),
                        float(module.post_feedforward_layernorm.eps),
                    )
                )
        elif isinstance(module, modeling_muse_spark.MuseSparkTextAttention):
            q_weight = getattr(module.q_proj, "weight", None)
            if q_weight is not None and q_weight.is_cuda and q_weight.dtype in _SUPPORTED_DTYPES:
                n_q = q_weight.shape[0] // module.head_dim
                _bucket(q_weight.device, q_weight.dtype)[5].add((n_q, module.head_dim, float(module.qk_norm.eps)))
                k_weight = getattr(module.k_proj, "weight", None)
                if k_weight is not None:
                    n_k = k_weight.shape[0] // module.head_dim
                    _bucket(q_weight.device, q_weight.dtype)[5].add((n_k, module.head_dim, float(module.qk_norm.eps)))
    for (device, dtype), (centered, input_scaled, residual, attn_res, ffn_res, attn_heads) in sorted(
        by_device.items(), key=str
    ):
        warm_muse_spark_kernels(device, dtype, dtype, centered, input_scaled, residual, attn_res, ffn_res, attn_heads)


def apply_muse_spark_patches() -> None:
    """Idempotent."""
    gate = modeling_muse_spark.MuseSparkResidualGate
    if gate.forward is not _residual_gate_forward:
        verify_upstream_parameters(gate.forward, ("self", "residual", "hidden_states"), "_residual_gate_forward")
        patch_layer_forward(gate, _residual_gate_forward)

    centered = modeling_muse_spark.MuseSparkTextCenteredRMSNorm
    if centered.forward is not _centered_rms_norm_forward:
        verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
        patch_layer_forward(centered, _centered_rms_norm_forward)

    input_scaled = modeling_muse_spark.MuseSparkTextInputScaledRMSNorm
    if input_scaled.forward is not _input_scaled_rms_norm_forward:
        verify_upstream_parameters(input_scaled.forward, ("self", "x"), "_input_scaled_rms_norm_forward")
        patch_layer_forward(input_scaled, _input_scaled_rms_norm_forward)

    layer = modeling_muse_spark.MuseSparkTextDecoderLayer
    if layer.forward is not _decoder_layer_forward:
        verify_upstream_parameters(
            layer.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
            "_decoder_layer_forward",
        )
        patch_layer_forward(layer, _decoder_layer_forward)

    attn = modeling_muse_spark.MuseSparkTextAttention
    if attn.forward is not _attention_forward:
        verify_upstream_parameters(
            attn.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
            "_attention_forward",
        )
        patch_layer_forward(attn, _attention_forward)

    register_kernel_warmup(warm_muse_spark)
