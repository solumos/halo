"""Frozen expert weights kept in a release's block-scaled format (NVFP4 or MXFP8) and dequantized to bf16 per GEMM.

A bank holds one projection for this rank's experts in ``F.linear`` convention (``[E, N, K]``, blocks along ``K``).
The grouped GEMM dequantizes it for the call and again in backward instead of saving the bf16 weight, and gives the
weight no gradient: a bank is the frozen base under LoRA."""

from __future__ import annotations

import logging
import threading
import weakref
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.lowp.dequant_triton import FUSED_DEQUANT_BLOCK, dequantize_bank_triton, supports_fused_dequant
from halo.kernels.lowp.frozen_bank_gemm import (
    fused_bank_grouped_mm_bwd,
    fused_bank_grouped_mm_fwd,
    supports_fused_bank_gemm,
    warm_fused_bank_gemm_kernels,
)
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor, dequantize
from halo.kernels.lowp.spec import QuantFormat
from halo.log import warn_once

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from halo.models.moe.family_specs import FrozenExpertSlot

# ``dequantize`` holds int64 nibble indices and fp32 elements, ~15x its bf16 output, so it runs a few experts at a time.
_DEQUANT_EXPERT_CHUNK = 4
# Mean tokens per expert below which in-register fused GEMM beats materializing bf16 weights + cuBLAS F.grouped_mm.
_FUSED_GEMM_MAX_MEAN_ROWS = 256
# Extra free GPU memory reserved beyond the sibling projection before holding a recomputed weight into backward.
_RECOMPUTE_CACHE_HEADROOM_BYTES = 2 << 30
# At most one layer's gate/up + down weights stay live between recompute and immediate backward.
_MAX_RECOMPUTE_CACHE_ENTRIES = 2

# (format, K) of the CUDA banks already reported on the eager path.
_eager_cuda_banks_warned: set[tuple[QuantFormat, int]] = set()
# Bounded weight cache shared from checkpoint recompute into immediate backward (process-wide with lock so reentrant
# nested autograd tasks and CUDA worker threads share the slot; cleared on backward exit).
_recompute_cache_lock = threading.Lock()
_recompute_cache: dict[
    tuple[int, int, int, QuantFormat, tuple[int, ...]], tuple[weakref.ReferenceType, torch.Tensor]
] = {}
_recompute_callbacks_queued: set[int] = set()


@dataclass(frozen=True)
class FrozenExpertBank:
    """``data``: ``[E, N, K/2]`` uint8 nibbles (NVFP4) or ``[E, N, K]`` e4m3 (MXFP8); ``scales``: one per block along
    ``K``; ``global_scale``: NVFP4's fp32 per-expert scale ``[E]``."""

    quant_format: QuantFormat
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"frozen expert banks hold nvfp4 or mxfp8, got {self.quant_format!r}")
        expected_scales = (*self.data.shape[:-1], self.in_features // FORMAT_BLOCK_SIZE[self.quant_format])
        expected_global = (self.num_experts,) if self.quant_format == "nvfp4" else None
        actual_global = None if self.global_scale is None else tuple(self.global_scale.shape)
        if tuple(self.scales.shape) != expected_scales or actual_global != expected_global:
            raise ValueError(
                f"{self.quant_format} bank of data {list(self.data.shape)} needs scales {list(expected_scales)} and "
                f"global scale {expected_global}, got {list(self.scales.shape)} and {actual_global}"
            )

    @property
    def num_experts(self) -> int:
        return self.data.shape[0]

    @property
    def out_features(self) -> int:
        return self.data.shape[1]

    @property
    def in_features(self) -> int:
        return self.data.shape[2] * (2 if self.quant_format == "nvfp4" else 1)

    def dequantize_linear(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        """Experts ``[start, end)`` as bf16 ``[E, N, K]``."""
        end = self.num_experts if end is None else end
        # One fused kernel on CUDA, bit-identical to the eager path below.
        if supports_fused_dequant(self.data, self.in_features):
            with torch.profiler.record_function(f"frozen_bank.dequantize_fused[{self.quant_format}]"):
                global_scale = None if self.global_scale is None else self.global_scale[start:end]
                return dequantize_bank_triton(
                    self.data[start:end], self.scales[start:end], global_scale, self.quant_format
                )
        if self.data.is_cuda:
            warn_once(
                logger,
                _eager_cuda_banks_warned,
                (self.quant_format, self.in_features),
                "A CUDA %s frozen expert bank of K=%d dequantizes on the eager path: the fused kernel takes K a "
                "multiple of %d.",
                self.quant_format,
                self.in_features,
                FUSED_DEQUANT_BLOCK,
            )
        packed = self.quant_format == "nvfp4"
        out = torch.empty(
            (end - start, self.out_features, self.in_features), dtype=torch.bfloat16, device=self.data.device
        )
        with torch.profiler.record_function(f"frozen_bank.dequantize[{self.quant_format}]"):
            for lo in range(start, end, _DEQUANT_EXPERT_CHUNK):
                hi = min(lo + _DEQUANT_EXPERT_CHUNK, end)
                chunk = BlockScaledTensor(
                    data=self.data[lo:hi],
                    scales=self.scales[lo:hi],
                    block_size=FORMAT_BLOCK_SIZE[self.quant_format],
                    axis=-1,
                    packed=packed,
                    pow2_scale=not packed,
                    global_scale=None if self.global_scale is None else self.global_scale[lo:hi].view(-1, 1, 1),
                )
                out[lo - start : hi - start] = dequantize(chunk)
        return out


def _warm_cutlass_large_tile_grouped_mm(
    weight_1e: torch.Tensor, out_features: int, in_features: int, device: torch.device
) -> None:
    """Warm CUTLASS ``F.grouped_mm`` fwd + bwd above :data:`_FUSED_GEMM_MAX_MEAN_ROWS` so the first large-M step does
    not lazy-init a new tile kernel inside a DeepEP dispatch/combine span."""
    rows = _FUSED_GEMM_MAX_MEAN_ROWS + 1
    offs = torch.tensor([rows], dtype=torch.int32, device=device)
    tokens = torch.zeros((rows, in_features), dtype=torch.bfloat16, device=device)
    grad_out = torch.zeros((rows, out_features), dtype=torch.bfloat16, device=device)
    w_t = weight_1e.transpose(1, 2)
    F.grouped_mm(tokens, w_t, offs=offs)
    grouped_mm_grads(None, w_t, grad_out, offs, needs_a=True, needs_b=False)


def warm_fused_dequant_kernels(banks: Iterable[FrozenExpertBank]) -> None:
    """Launch the fused dequant on one expert of each format and ``K`` among ``banks``, plus the fused in-register
    grouped GEMM once per real-CUDA format and large-tile CUTLASS ``F.grouped_mm`` once per shape, as each kernel's
    first launch compiles it. A bank on the eager path launches nothing."""
    warmed_dequant: set[tuple[QuantFormat, int]] = set()
    warmed_gemm: set[QuantFormat] = set()
    warmed_cutlass: set[tuple[int, int]] = set()
    for bank in banks:
        variant = (bank.quant_format, bank.in_features)
        one_expert_w: torch.Tensor | None = None
        if variant not in warmed_dequant and supports_fused_dequant(bank.data, bank.in_features):
            warmed_dequant.add(variant)
            one_expert_w = bank.dequantize_linear(0, 1)
        if bank.data.device.type != "cuda" or not supports_fused_dequant(bank.data, bank.in_features):
            continue
        if bank.quant_format not in warmed_gemm:
            warmed_gemm.add(bank.quant_format)
            warm_fused_bank_gemm_kernels(bank.data, bank.scales, bank.global_scale, bank.quant_format)
        shape_key = (bank.out_features, bank.in_features)
        if shape_key not in warmed_cutlass:
            warmed_cutlass.add(shape_key)
            w_1e = (
                one_expert_w
                if one_expert_w is not None and one_expert_w.shape[1] == bank.out_features
                else torch.zeros(
                    (1, bank.out_features, bank.in_features), dtype=torch.bfloat16, device=bank.data.device
                )
            )
            _warm_cutlass_large_tile_grouped_mm(w_1e, bank.out_features, bank.in_features, bank.data.device)


def build_frozen_banks(
    experts: nn.Module, slots: Sequence[FrozenExpertSlot], start: int, end: int, *, already_sharded: bool
) -> dict[str, FrozenExpertBank]:
    """Experts ``[start, end)`` of the container the load filled per ``slots``, one bank per projection keyed by its
    weight name; ``already_sharded`` when the container holds only this rank's experts."""
    rows = slice(None) if already_sharded else slice(start, end)
    banks = {}
    for slot in slots:
        data, scales = experts._buffers[slot.weight], experts._buffers[slot.scale]
        global_scale = None
        if data.dtype == torch.uint8:
            amax = experts._buffers[slot.amax][rows]
            global_scale = (amax.float() / experts._buffers[slot.denominator].float()).contiguous()
        quant_format = "nvfp4" if data.dtype == torch.uint8 else "mxfp8"
        banks[slot.weight] = FrozenExpertBank(
            quant_format, data[rows].contiguous(), scales[rows].contiguous(), global_scale
        )
    return banks


def _current_graph_task_id() -> int:
    """``-1`` outside autograd backward; matches ``torch`` FSDP2 and ``gradient_checkpointing``."""
    return torch._C._current_graph_task_id()


def _recompute_cache_key(bank: FrozenExpertBank) -> tuple[int, int, int, QuantFormat, tuple[int, ...]]:
    return (id(bank.data), bank.data.data_ptr(), bank.scales.data_ptr(), bank.quant_format, tuple(bank.data.shape))


def _clear_recompute_cache_for_task(task_id: int) -> None:
    with _recompute_cache_lock:
        _recompute_callbacks_queued.discard(task_id)
        _recompute_cache.clear()


def _store_recompute_weight(bank: FrozenExpertBank, weight: torch.Tensor) -> None:
    """Hold at most :data:`_MAX_RECOMPUTE_CACHE_ENTRIES` weights across checkpoint recompute into the layer's
    immediate backward (covering both reentrant nested graph tasks and non-reentrant checkpoints), clearing when
    backward exits."""
    task_id = _current_graph_task_id()
    if task_id == -1:
        return
    need_callback = False
    key = _recompute_cache_key(bank)
    with _recompute_cache_lock:
        if task_id not in _recompute_callbacks_queued:
            _recompute_callbacks_queued.add(task_id)
            need_callback = True
        _recompute_cache.pop(key, None)
        _recompute_cache[key] = (weakref.ref(bank.data), weight)
        while len(_recompute_cache) > _MAX_RECOMPUTE_CACHE_ENTRIES:
            _recompute_cache.pop(next(iter(_recompute_cache)))
    if need_callback:
        torch.autograd.Variable._execution_engine.queue_callback(
            lambda tid=task_id: _clear_recompute_cache_for_task(tid)
        )


def _pop_recompute_weight(bank: FrozenExpertBank) -> torch.Tensor | None:
    if _current_graph_task_id() == -1:
        return None
    key = _recompute_cache_key(bank)
    with _recompute_cache_lock:
        entry = _recompute_cache.pop(key, None)
    if entry is None:
        return None
    data_ref, weight = entry
    return weight if data_ref() is bank.data else None


def _has_recompute_cache_headroom(weight: torch.Tensor) -> bool:
    """Whether the device has ``weight.nbytes + _RECOMPUTE_CACHE_HEADROOM_BYTES`` of additional free memory (``weight``
    is already counted in ``memory_allocated``) to cover the sibling projection and layer activations without OOM."""
    if weight.device.type != "cuda":
        return True
    required = weight.nbytes + _RECOMPUTE_CACHE_HEADROOM_BYTES
    device = weight.device
    cached_free = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if cached_free >= required:
        return True
    cuda_free, _ = torch.cuda.mem_get_info(device)
    return cached_free + cuda_free >= required


def _should_use_fused_bank_gemm(mat_a: torch.Tensor, bank: FrozenExpertBank, offs: torch.Tensor | None) -> bool:
    if not supports_fused_bank_gemm(mat_a, bank.data, bank.in_features, offs):
        return False
    return mat_a.shape[0] <= bank.num_experts * _FUSED_GEMM_MAX_MEAN_ROWS


class _FrozenBankGroupedMM(Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, offs: torch.Tensor | None, bank: FrozenExpertBank) -> torch.Tensor:
        offs = None if offs is None else offs.to(torch.int32)
        ctx.bank = bank
        ctx._use_fused_gemm = False
        ctx.save_for_backward(offs)
        if _should_use_fused_bank_gemm(mat_a, bank, offs):
            ctx._use_fused_gemm = True
            with torch.profiler.record_function(f"frozen_bank.fused_gemm_fwd[{bank.quant_format}]"):
                return fused_bank_grouped_mm_fwd(
                    mat_a, bank.data, bank.scales, bank.global_scale, offs, bank.quant_format
                )
        weight = bank.dequantize_linear().to(mat_a.dtype).transpose(1, 2)
        # During checkpoint recompute inside backward, this layer's backward runs next: hold the weight in a bounded
        # thread-local slot (covering both reentrant and non-reentrant checkpoints) so backward skips a 3rd dequant.
        if ctx.needs_input_grad[0] and _current_graph_task_id() != -1 and _has_recompute_cache_headroom(weight):
            _store_recompute_weight(bank, weight)
        return F.grouped_mm(mat_a, weight, offs=offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (offs,) = ctx.saved_tensors
        weight = _pop_recompute_weight(ctx.bank)
        if not ctx.needs_input_grad[0]:
            return None, None, None
        if weight is not None:
            grad_a, _ = grouped_mm_grads(
                None, weight.to(grad_output.dtype), grad_output, offs, needs_a=True, needs_b=False
            )
            return grad_a, None, None
        if ctx._use_fused_gemm and supports_fused_bank_gemm(grad_output, ctx.bank.data, ctx.bank.in_features, offs):
            with torch.profiler.record_function(f"frozen_bank.fused_gemm_bwd[{ctx.bank.quant_format}]"):
                grad_a = fused_bank_grouped_mm_bwd(
                    grad_output, ctx.bank.data, ctx.bank.scales, ctx.bank.global_scale, offs, ctx.bank.quant_format
                )
            return grad_a, None, None
        weight = ctx.bank.dequantize_linear().to(grad_output.dtype).transpose(1, 2)
        grad_a, _ = grouped_mm_grads(None, weight, grad_output, offs, needs_a=True, needs_b=False)
        return grad_a, None, None


def frozen_bank_grouped_mm(mat_a: torch.Tensor, bank: FrozenExpertBank, *, offs: torch.Tensor | None) -> torch.Tensor:
    """``[total_tokens, K]`` activations stacked by expert times the bank's ``[E, K, N]`` weights."""
    return _FrozenBankGroupedMM.apply(mat_a, offs, bank)
