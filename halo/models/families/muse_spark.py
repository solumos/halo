"""Muse Spark's fused Triton kernels and fp32-gate residual mix behind ``HALO_MUSE_SPARK_KERNELS``. Every patched module
preserves upstream's precision (including fp32 residual mixing when weights are stored in bf16) and falls back cleanly
to eager PyTorch off CUDA or where a kernel cannot run."""

from __future__ import annotations

import logging

import torch
from torch import nn
from transformers.models.muse_spark import modeling_muse_spark

from halo.env import env_flag
from halo.kernels.muse_spark import (
    centered_rms_norm,
    input_scaled_rms_norm,
    residual_gate_mix,
    warm_muse_spark_kernels,
)
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The forwards transformers ships, before apply_muse_spark_patches replaces them.
UPSTREAM_RESIDUAL_GATE_FORWARD = modeling_muse_spark.MuseSparkResidualGate.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_spark.MuseSparkTextCenteredRMSNorm.forward
UPSTREAM_INPUT_SCALED_RMS_NORM_FORWARD = modeling_muse_spark.MuseSparkTextInputScaledRMSNorm.forward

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


def warm_muse_spark(model: nn.Module) -> None:
    """Compile every Muse Spark Triton kernel that ``model``'s CUDA modules will launch, so no step compiles mid-run.
    Rank-local, no collective; a no-op with the knob off."""
    if not uses_muse_spark_kernels() or not torch.cuda.is_available():
        return
    by_device: dict[
        tuple[torch.device, torch.dtype],
        tuple[set[tuple[int, float]], set[tuple[int, float]], set[tuple[int, float, float]]],
    ] = {}
    for module in model.modules():
        if isinstance(module, modeling_muse_spark.MuseSparkTextCenteredRMSNorm):
            param = module.weight
            if param.is_cuda and param.dtype in _SUPPORTED_DTYPES and _is_plain_tensor(param):
                key = (param.device, param.dtype)
                entry = by_device.setdefault(key, (set(), set(), set()))
                entry[0].add((param.numel(), float(module.eps)))
        elif isinstance(module, modeling_muse_spark.MuseSparkTextInputScaledRMSNorm):
            param = module.weight
            if param.is_cuda and param.dtype in _SUPPORTED_DTYPES and _is_plain_tensor(param):
                key = (param.device, param.dtype)
                entry = by_device.setdefault(key, (set(), set(), set()))
                entry[1].add((param.numel(), float(module.eps)))
        elif isinstance(module, modeling_muse_spark.MuseSparkResidualGate):
            param = module.gate
            if param.is_cuda and param.dtype in _SUPPORTED_DTYPES and _is_plain_tensor(param):
                key = (param.device, param.dtype)
                entry = by_device.setdefault(key, (set(), set(), set()))
                entry[2].add((param.numel(), float(module.temperature), float(module.eps)))
    for (device, dtype), (centered, input_scaled, residual) in sorted(by_device.items(), key=str):
        warm_muse_spark_kernels(device, dtype, dtype, centered, input_scaled, residual)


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

    register_kernel_warmup(warm_muse_spark)
