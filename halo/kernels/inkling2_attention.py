"""Fused Triton FlashAttention for Inkling 2 with relative bias, online sinks, and atomic-free backward.

Reads strided ``[B, H, L, D]`` Q/K/V directly, fuses per-query sinks into online softmax, skips bias beyond
``rel_extent``, writes ``d_position_bias`` with zero atomics, and supports chunked factorized bias at large shapes."""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.hardware import is_cuda_stream_capturing, read_cuda_memory_watermarks
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_RCP_LN2 = tl.constexpr(1.4426950408889634)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_HEAD_DIM = 256
# Chunk materialized bias above 512 MiB by default (holding one 384 MiB buffer overwritten in place by dbias while
# keeping >=512 dKV CTAs per chunk). On CUDA with ample free VRAM, step the single-shot budget up to 800/1600/3200 MiB
# to skip 48 backward rel @ proj recompute GEMMs (using tighter 7.5/10 GiB floors only under no_grad, where bias dies
# before self.mlp runs, and conservative 14/22 GiB floors when grad is enabled so saved bias cannot OOM self.mlp
# recompute), and upgrade the factorized chunk budget to 800/1600 MiB when >=6/7.5(no_grad)-14(grad) GiB free so
# 16k/32k avoid under-subscribed split_g=2 chunks on 160-SM Blackwell GPUs.
_FACTORIZED_BIAS_DEFAULT_BUDGET_BYTES = 512 * 1024 * 1024
_FACTORIZED_BIAS_LOW_VRAM_BUDGET_BYTES = 256 * 1024 * 1024
_FACTORIZED_BIAS_LOW_VRAM_MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024
_FACTORIZED_BIAS_BUDGET_BYTES = _FACTORIZED_BIAS_DEFAULT_BUDGET_BYTES
_FACTORIZED_BIAS_LARGE_BUDGET_BYTES = 800 * 1024 * 1024
_FACTORIZED_BIAS_LARGE_NOGRAD_MIN_FREE_BYTES = 4 * 1024 * 1024 * 1024
_FACTORIZED_BIAS_LARGE_GRAD_MIN_FREE_BYTES = 8 * 1024 * 1024 * 1024
_FACTORIZED_BIAS_XL_BUDGET_BYTES = 1600 * 1024 * 1024
_FACTORIZED_BIAS_XL_NOGRAD_MIN_FREE_BYTES = (15 << 30) // 2
_FACTORIZED_BIAS_XL_GRAD_MIN_FREE_BYTES = 14 * 1024 * 1024 * 1024
_FACTORIZED_BIAS_XXL_BUDGET_BYTES = 3200 * 1024 * 1024
_FACTORIZED_BIAS_XXL_NOGRAD_MIN_FREE_BYTES = 10 * 1024 * 1024 * 1024
_FACTORIZED_BIAS_XXL_GRAD_MIN_FREE_BYTES = 22 * 1024 * 1024 * 1024
_BIAS_HEADROOM_POLL_INTERVAL = 512
_BIAS_POLL_ALLOC_DELTA_BYTES = 256 * 1024 * 1024
# Split dKV across GQA heads when base CTA count under-subscribes Hopper/Blackwell SMs.
_DKV_SPLIT_THRESHOLD_CTAS = 384
_DKV_TARGET_CTAS = 768
_DKV_WAVE_EFF_THRESHOLD = 0.85
_DKV_WAVE_EFF_TARGET = 0.90
_TMA_MIN_BYTES = 128 * 1024
_TRITON_ALLOC_MOD = getattr(getattr(triton, "runtime", None), "_allocation", None)
_TRITON_NULL_ALLOC = getattr(_TRITON_ALLOC_MOD, "NullAllocator", None)

_device_sm_counts: dict[int, int] = {}
_device_ccs: dict[int, int] = {}
_bias_usable_total: dict[int, int] = {}
_bias_poll_count: dict[int, int] = {}
_bias_last_poll_alloc: dict[int, int] = {}


def _device_sm_count(dev_idx: int) -> int:
    if dev_idx < 0:
        return 0
    count = _device_sm_counts.get(dev_idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _device_sm_counts[dev_idx] = count
    return count


def _device_cc(dev_idx: int) -> int:
    if dev_idx < 0:
        return 0
    cc = _device_ccs.get(dev_idx)
    if cc is None:
        props = torch.cuda.get_device_properties(dev_idx)
        cc = props.major * 10 + props.minor
        _device_ccs[dev_idx] = cc
    return cc


def _alloc_triton_scratch(size: int, alignment: int, stream: int) -> torch.Tensor:
    del alignment, stream
    return torch.empty(size, device="cuda", dtype=torch.int8)


def _current_triton_allocator():
    if _TRITON_ALLOC_MOD is None:
        return None
    raw = getattr(_TRITON_ALLOC_MOD, "_allocator", None)
    if raw is None:
        return None
    getter = getattr(raw, "get", None)
    return getter() if callable(getter) else raw


def _ensure_triton_allocator() -> None:
    cur = _current_triton_allocator()
    if _TRITON_NULL_ALLOC is not None and cur is not None:
        if isinstance(cur, _TRITON_NULL_ALLOC):
            triton.set_allocator(_alloc_triton_scratch)
        return
    triton.set_allocator(_alloc_triton_scratch)


def _resolve_tma_flags(
    dev_idx: int,
    dtype: torch.dtype,
    head_dim_padded: int,
    even_d: bool,
    even_l: bool,
    seq_len: int,
    min_block_l: int,
    align_or: int,
    min_tensor_bytes: int,
    strides_ok: bool,
    *,
    allow_warp_spec: bool = True,
) -> tuple[bool, bool]:
    """Return ``(use_tma, warp_specialize)``: TMA defaults on for Blackwell (SM100+, required for TMEM warp
    specialization) and off for Hopper (SM90, where direct async loads beat TMA on sliding and full layers), while
    ``HALO_INKLING2_ATTN_TMA`` overrides either."""
    if (
        dev_idx < 0
        or align_or != 0
        or not even_d
        or not even_l
        or not strides_ok
        or dtype not in (torch.bfloat16, torch.float16)
        or not (16 <= head_dim_padded <= 128)
        or seq_len < min_block_l
        or min_tensor_bytes < _TMA_MIN_BYTES
        or triton.knobs.runtime.interpret
    ):
        return False, False
    cc = _device_cc(dev_idx)
    if cc < 90 or not env_flag("HALO_INKLING2_ATTN_TMA", default=cc >= 100):
        return False, False
    _ensure_triton_allocator()
    warp_spec = allow_warp_spec and cc >= 100 and env_flag("HALO_INKLING2_ATTN_WARP_SPEC", default=True)
    return True, warp_spec


def _estimate_free_vram_bytes(device: torch.device, required: int) -> int:
    allocated, reserved, _, _ = read_cuda_memory_watermarks(device, need_peak_alloc=False)
    cached_free = max(0, reserved - allocated)
    if cached_free >= required:
        return cached_free
    dev = device.index if device.index is not None else torch.cuda.current_device()
    polls = _bias_poll_count.get(dev, 0) + 1
    _bias_poll_count[dev] = polls
    usable = _bias_usable_total.get(dev, 0)
    # Refresh during initial warmup polls and when allocated memory shifts inside the uncertainty band so
    # non-PyTorch workspaces cannot mask OOMs without issuing redundant cuMemGetInfo calls on the same layer.
    if usable > 0 and polls > 4 and polls % _BIAS_HEADROOM_POLL_INTERVAL != 0:
        est_free = usable - allocated
        last_alloc = _bias_last_poll_alloc.get(dev)
        if (
            est_free >= required + (2 << 30)
            or est_free < required - (1 << 30)
            or (last_alloc is not None and abs(allocated - last_alloc) < _BIAS_POLL_ALLOC_DELTA_BYTES)
        ):
            return est_free
    cuda_free, _ = torch.cuda.mem_get_info(device)
    _bias_usable_total[dev] = cuda_free + reserved
    _bias_last_poll_alloc[dev] = allocated
    return cached_free + cuda_free


def _has_bias_headroom(device: torch.device, required: int) -> bool:
    return _estimate_free_vram_bytes(device, required) >= required


class FactorizedRelativeBias(NamedTuple):
    """Unmaterialized ``[B, H, L, d_rel]`` relative states and ``[d_rel, extent]`` projection."""

    relative_states: torch.Tensor
    proj: torch.Tensor


def uses_fused_inkling2_attention() -> bool:
    return env_flag("HALO_INKLING2_TRITON_ATTN", default=True)


def should_factorize_relative_bias(
    batch: int,
    heads: int,
    seq_len: int,
    extent: int,
    elem_size: int,
    *,
    device: torch.device | None = None,
) -> bool:
    """True when materializing ``[B, H, L, extent]`` exceeds the active bias budget."""
    nbytes = batch * heads * seq_len * extent * elem_size
    if nbytes <= _FACTORIZED_BIAS_BUDGET_BYTES:
        return False
    if (
        device is None
        or device.type != "cuda"
        or _FACTORIZED_BIAS_BUDGET_BYTES < _FACTORIZED_BIAS_DEFAULT_BUDGET_BYTES
        or nbytes > _FACTORIZED_BIAS_XXL_BUDGET_BYTES
        or is_cuda_stream_capturing()
    ):
        return True
    if nbytes <= _FACTORIZED_BIAS_LARGE_BUDGET_BYTES:
        min_free = (
            _FACTORIZED_BIAS_LARGE_GRAD_MIN_FREE_BYTES
            if torch.is_grad_enabled()
            else _FACTORIZED_BIAS_LARGE_NOGRAD_MIN_FREE_BYTES
        )
    elif nbytes <= _FACTORIZED_BIAS_XL_BUDGET_BYTES:
        min_free = (
            _FACTORIZED_BIAS_XL_GRAD_MIN_FREE_BYTES
            if torch.is_grad_enabled()
            else _FACTORIZED_BIAS_XL_NOGRAD_MIN_FREE_BYTES
        )
    else:
        min_free = (
            _FACTORIZED_BIAS_XXL_GRAD_MIN_FREE_BYTES
            if torch.is_grad_enabled()
            else _FACTORIZED_BIAS_XXL_NOGRAD_MIN_FREE_BYTES
        )
    return not _has_bias_headroom(device, min_free)


def _resolve_active_factorized_budget_bytes(device: torch.device | None, *, grad_enabled: bool | None = None) -> int:
    if (
        device is not None
        and device.type == "cuda"
        and _FACTORIZED_BIAS_BUDGET_BYTES >= _FACTORIZED_BIAS_DEFAULT_BUDGET_BYTES
        and not is_cuda_stream_capturing()
    ):
        use_grad = torch.is_grad_enabled() if grad_enabled is None else grad_enabled
        large_min_free = (
            _FACTORIZED_BIAS_LARGE_GRAD_MIN_FREE_BYTES if use_grad else _FACTORIZED_BIAS_LARGE_NOGRAD_MIN_FREE_BYTES
        )
        xl_min_free = (
            _FACTORIZED_BIAS_XL_GRAD_MIN_FREE_BYTES if use_grad else _FACTORIZED_BIAS_XL_NOGRAD_MIN_FREE_BYTES
        )
        free_bytes = _estimate_free_vram_bytes(device, xl_min_free)
        if free_bytes >= xl_min_free:
            return max(_FACTORIZED_BIAS_BUDGET_BYTES, _FACTORIZED_BIAS_XL_BUDGET_BYTES)
        if large_min_free - (1 << 30) <= free_bytes < large_min_free + (2 << 30):
            if _has_bias_headroom(device, large_min_free):
                return max(_FACTORIZED_BIAS_BUDGET_BYTES, _FACTORIZED_BIAS_LARGE_BUDGET_BYTES)
        elif free_bytes >= large_min_free:
            return max(_FACTORIZED_BIAS_BUDGET_BYTES, _FACTORIZED_BIAS_LARGE_BUDGET_BYTES)
        if free_bytes < _FACTORIZED_BIAS_LOW_VRAM_MIN_FREE_BYTES:
            return min(_FACTORIZED_BIAS_BUDGET_BYTES, _FACTORIZED_BIAS_LOW_VRAM_BUDGET_BYTES)
    return _FACTORIZED_BIAS_BUDGET_BYTES


def supports_fused_inkling2_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    output_gate: torch.Tensor | None = None,
) -> bool:
    if not uses_fused_inkling2_attention():
        return False
    if not query.is_cuda:
        return False
    if any(t.ndim != 4 or t.device != query.device for t in (query, key, value, position_bias, sinks)):
        return False
    if query.dtype not in _SUPPORTED_DTYPES or key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if position_bias.dtype not in _SUPPORTED_DTYPES or sinks.dtype not in _SUPPORTED_DTYPES:
        return False
    batch, heads, seq_len, head_dim = query.shape
    kv_heads = key.shape[1]
    extent = position_bias.shape[-1]
    if key.shape != (batch, kv_heads, seq_len, head_dim) or value.shape != key.shape:
        return False
    if position_bias.shape[:3] != (batch, heads, seq_len) or sinks.shape != (batch, heads, seq_len, 1):
        return False
    if output_gate is not None and (
        output_gate.ndim != 4
        or output_gate.device != query.device
        or output_gate.dtype not in _SUPPORTED_DTYPES
        or output_gate.shape != (batch, seq_len, heads, head_dim)
    ):
        return False
    return 0 < head_dim <= _MAX_HEAD_DIM and heads > 0 and kv_heads > 0 and heads % kv_heads == 0 and extent > 0


def supports_factorized_inkling2_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    output_gate: torch.Tensor | None = None,
) -> bool:
    if not uses_fused_inkling2_attention() or not query.is_cuda:
        return False
    if any(t.ndim != 4 or t.device != query.device for t in (query, key, value, relative_states, sinks)):
        return False
    if proj.ndim != 2 or proj.device != query.device or hasattr(proj, "_local_tensor"):
        return False
    if query.dtype not in _SUPPORTED_DTYPES or key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if relative_states.dtype not in _SUPPORTED_DTYPES or proj.dtype != relative_states.dtype:
        return False
    if sinks.dtype not in _SUPPORTED_DTYPES:
        return False
    batch, heads, seq_len, head_dim = query.shape
    kv_heads = key.shape[1]
    d_rel, extent = proj.shape
    if key.shape != (batch, kv_heads, seq_len, head_dim) or value.shape != key.shape:
        return False
    if relative_states.shape != (batch, heads, seq_len, d_rel) or sinks.shape != (batch, heads, seq_len, 1):
        return False
    if output_gate is not None and (
        output_gate.ndim != 4
        or output_gate.device != query.device
        or output_gate.dtype not in _SUPPORTED_DTYPES
        or output_gate.shape != (batch, seq_len, heads, head_dim)
    ):
        return False
    return (
        0 < head_dim <= _MAX_HEAD_DIM
        and heads > 0
        and kv_heads > 0
        and heads % kv_heads == 0
        and d_rel > 0
        and extent > 0
    )


def _resolve_fwd_config(
    dtype: torch.dtype, head_dim_padded: int, use_wide_far: bool = False
) -> tuple[int, int, int, int, int]:
    """Forward tiles ``(BLOCK_M, BLOCK_N_NEAR, BLOCK_N_FAR, warps, stages)``: sliding layers stay on ``(64, 32, 4w)``
    to avoid near-loop bias register pressure; full layers with far keys widen to ``(128, 32, 64, 8w)``."""
    if dtype == torch.float32 and head_dim_padded > 128:
        return 32, 32, 32, 4, 1
    if dtype == torch.float32 or head_dim_padded > 128:
        return 32, 32, 32, 4, 2
    if use_wide_far:
        return 128, 32, 64, 8, 2
    return 64, 32, 32, 4, 3


def _resolve_bwd_dq_config(
    dtype: torch.dtype, head_dim_padded: int, use_wide_far: bool = False
) -> tuple[int, int, int, int, int]:
    """dQ+dBias tiles ``(BLOCK_M, BLOCK_N_NEAR, BLOCK_N_FAR, warps, stages)``: sliding layers stay on ``(64, 32, 4w)``;
    full layers with far keys widen to ``(128, 32, 64, 8w)`` (matching forward, halving far K/V loads)."""
    if dtype == torch.float32 and head_dim_padded > 128:
        return 32, 32, 32, 4, 1
    if dtype == torch.float32 or head_dim_padded > 128:
        return 32, 32, 32, 4, 2
    if use_wide_far:
        return 128, 32, 64, 8, 2
    return 64, 32, 32, 4, 3


def _resolve_bwd_dkv_config(dtype: torch.dtype, head_dim_padded: int, dev_idx: int = -1) -> tuple[int, int, int, int]:
    """dKV tiles ``(BLOCK_M, BLOCK_N, warps, stages)``: (128, 64, 8w, 2s) keeps full Hopper 128x64 WGMMA; SM100+ with
    TMA + transposed dKV exceeds 227 KiB SMEM at BLOCK_M=128 (279 KiB), so Blackwell uses (64, 64, 8w, 2s)."""
    if dtype == torch.float32 and head_dim_padded > 128:
        return 32, 32, 4, 1
    if dtype == torch.float32 or head_dim_padded > 128:
        return 32, 32, 4, 2
    if dev_idx >= 0 and _device_cc(dev_idx) >= 100:
        return 64, 64, 8, 2
    return 128, 64, 8, 2


def _resolve_dkv_split_g(
    batch: int,
    kv_heads: int,
    group_size: int,
    num_kv_blocks: int,
    *,
    has_far: bool = True,
    num_sms: int = 0,
) -> int:
    """Split across GQA heads when ``base_ctas`` under-subscribes SMs, or when CTA counts land in a bad partial wave
    tail on high-SM GPUs (e.g. 512 CTAs on 160-SM B300 = 3.20 waves -> split_g=2 = 91.4% eff)."""
    base_ctas = batch * kv_heads * num_kv_blocks
    if group_size <= 1 or base_ctas <= 0:
        return 1
    if base_ctas < _DKV_SPLIT_THRESHOLD_CTAS:
        target_ctas = min(_DKV_TARGET_CTAS, (num_sms * 29) // 10) if num_sms > 0 else _DKV_TARGET_CTAS
        best = 1
        for divisor in range(2, group_size + 1):
            if group_size % divisor == 0:
                best = divisor
                if base_ctas * divisor >= target_ctas:
                    break
        return best
    if num_sms > 0 and base_ctas <= 6 * num_sms:
        base_eff = base_ctas / (triton.cdiv(base_ctas, num_sms) * num_sms)
        if base_eff < _DKV_WAVE_EFF_THRESHOLD:
            for divisor in range(2, group_size + 1):
                if group_size % divisor == 0:
                    ctas = base_ctas * divisor
                    if ctas / (triton.cdiv(ctas, num_sms) * num_sms) >= _DKV_WAVE_EFF_TARGET:
                        return divisor
    return 1


def _resolve_bwd_preprocess_config(head_dim_padded: int) -> tuple[int, int]:
    """Preprocess tiles ``(BLOCK_M, warps)``: keeps all live ``o/do/do_o/g/da`` tensors (~64-80 regs/thread)
    spill-free while maximizing CTA parallelism."""
    if head_dim_padded > 128:
        return 8, 4
    return 16, 4


def _resolve_factorized_chunks(
    batch: int,
    kv_heads: int,
    group_size: int,
    seq_len: int,
    extent: int,
    elem_size: int,
    *,
    budget_bytes: int | None = None,
) -> tuple[int, int]:
    """Chunk ``(batch, kv_heads)`` so each materialized bias slice stays within ``budget_bytes``.
    Prefers keeping all ``kv_heads`` together per batch slice (zero-copy contiguous ``rel[b0:b1]`` for ``B > 1``),
    falling back to balanced KV-head chunks when a single batch row exceeds the budget."""
    budget = _FACTORIZED_BIAS_BUDGET_BYTES if budget_bytes is None else budget_bytes
    group_bytes = max(group_size * seq_len * extent * elem_size, 1)
    full_row_bytes = kv_heads * group_bytes
    if full_row_bytes <= budget:
        max_b = max(1, min(batch, budget // full_row_bytes))
        n_b = triton.cdiv(batch, max_b)
        return triton.cdiv(batch, n_b), kv_heads
    max_kv = max(1, min(kv_heads, budget // group_bytes))
    n_chunks = triton.cdiv(kv_heads, max_kv)
    return 1, triton.cdiv(kv_heads, n_chunks)


@functools.lru_cache(maxsize=64)
def resolve_inkling2_attention_block_n(dtype: torch.dtype, head_dim: int) -> int:
    head_dim_padded = max(16, triton.next_power_of_2(head_dim))
    return _resolve_bwd_dkv_config(dtype, head_dim_padded)[1]


def resolve_kv_q_end(first: torch.Tensor, block_n: int) -> torch.Tensor:
    """``[B, cdiv(L, block_n)]`` int32 exclusive upper bound on query indices reaching each key block."""
    batch, length = first.shape
    num_kv_blocks = triton.cdiv(length, block_n)
    if batch == 0 or length == 0:
        return torch.empty((batch, num_kv_blocks), device=first.device, dtype=torch.int32)
    k_ends = torch.arange(1, num_kv_blocks + 1, device=first.device, dtype=torch.int32) * block_n
    k_ends = torch.clamp(k_ends, max=length)
    return (
        torch.searchsorted(first, k_ends.unsqueeze(0).expand(batch, -1).contiguous(), right=False)
        .to(torch.int32)
        .contiguous()
    )


def _alloc_grad_matching_sinks(sinks_3d: torch.Tensor) -> torch.Tensor:
    """Match ``[B, L, H].transpose(1, 2)`` when ``sinks_3d`` carries that layout (contiguous or sliced from a packed
    projection) so ``sink_proj`` backward avoids a transpose copy."""
    batch, heads, seq_len = sinks_3d.shape
    if heads > 1 and seq_len > 1 and sinks_3d.stride(1) == 1 and sinks_3d.stride(2) >= heads:
        return torch.empty((batch, seq_len, heads), device=sinks_3d.device, dtype=sinks_3d.dtype).transpose(1, 2)
    return torch.empty((batch, heads, seq_len), device=sinks_3d.device, dtype=sinks_3d.dtype)


def _alloc_grad_matching_layout(tensor: torch.Tensor) -> torch.Tensor:
    """Match a transposed ``[B, L, H, D].transpose(1, 2)`` input so downstream projection backward stays zero-copy."""
    batch, heads, length, head_dim = tensor.shape
    if tensor.stride(1) < tensor.stride(2) and tensor.stride(3) == 1:
        return torch.empty((batch, length, heads, head_dim), device=tensor.device, dtype=tensor.dtype).transpose(1, 2)
    return torch.empty((batch, heads, length, head_dim), device=tensor.device, dtype=tensor.dtype)


@triton.jit(
    do_not_specialize=[
        "heads",
        "group_size",
        "seq_len",
        "head_dim",
        "extent",
        "scaling",
        "stride_sb",
        "stride_sh",
        "stride_sq",
        "stride_lb",
    ],
    do_not_specialize_on_alignment=["sinks_ptr"],
)
def _inkling2_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    sinks_ptr,
    gate_ptr,
    first_ptr,
    valid_ptr,
    out_ptr,
    lse_ptr,
    heads,
    group_size,
    seq_len,
    head_dim,
    extent,
    scaling,
    stride_qb,
    stride_qh,
    stride_ql,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_bb,
    stride_bh,
    stride_bq,
    stride_sb,
    stride_sh,
    stride_sq,
    stride_gb,
    stride_gh,
    stride_gl,
    stride_ob,
    stride_oh,
    stride_ol,
    stride_lb,
    HAS_PAD_MASK: tl.constexpr,
    HAS_GATE: tl.constexpr,
    HAS_FAR: tl.constexpr,
    SAVE_LSE: tl.constexpr,
    EVEN_D: tl.constexpr,
    EVEN_L: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_N_FAR: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
    USE_TMA: tl.constexpr = False,
    WARP_SPECIALIZE: tl.constexpr = False,
    SAME_KV_STRIDE: tl.constexpr = False,
):
    # Launch all heads' longest causal rows together in wave 0 (blockIdx.x = head, blockIdx.y = reversed q-block).
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_m = tl.num_programs(1) - 1 - tl.program_id(1)
    h = pid_bh % heads
    b = pid_bh // heads
    kv_h = h // group_size

    q0 = pid_m * BLOCK_M
    offs_m = q0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM_PADDED)
    if not EVEN_L:
        q_in = offs_m < seq_len
    if not EVEN_D:
        d_in = offs_d < head_dim

    q_ptrs = q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None].to(tl.int64) * stride_ql + offs_d[None, :]
    if EVEN_L and EVEN_D:
        q = tl.load(q_ptrs)
    elif EVEN_L:
        q = tl.load(q_ptrs, mask=d_in[None, :], other=0.0)
    elif EVEN_D:
        q = tl.load(q_ptrs, mask=q_in[:, None], other=0.0)
    else:
        q = tl.load(q_ptrs, mask=q_in[:, None] & d_in[None, :], other=0.0)

    first_base = first_ptr + b * seq_len
    sink_ptrs = sinks_ptr + b * stride_sb + h * stride_sh + offs_m.to(tl.int64) * stride_sq
    PEEL_NEAR: tl.constexpr = (not HAS_PAD_MASK) and EVEN_L
    if EVEN_L:
        if not PEEL_NEAR:
            first_q = tl.load(first_base + offs_m)
        sink_log2 = tl.load(sink_ptrs).to(tl.float32) * _RCP_LN2
    else:
        first_q = tl.load(first_base + offs_m, mask=q_in, other=seq_len)
        sink_log2 = tl.load(sink_ptrs, mask=q_in, other=0.0).to(tl.float32) * _RCP_LN2

    # Virtual sink column (logit=sink, value=0) initializes online softmax cleanly even for all-masked queries.
    m_i = sink_log2
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM_PADDED], dtype=tl.float32)

    k_first = tl.load(first_base + q0)
    k_start = (k_first // BLOCK_N) * BLOCK_N
    k_end = (q0 + BLOCK_M) if EVEN_L else tl.minimum(q0 + BLOCK_M, seq_len)
    if not HAS_PAD_MASK:
        first_q_max = tl.load(first_base + k_end - 1)

    k_base = k_ptr + b * stride_kb + kv_h * stride_kh
    v_base = v_ptr + b * stride_vb + kv_h * stride_vh
    bias_base = bias_ptr + b * stride_bb + h * stride_bh
    if HAS_PAD_MASK:
        valid_base = valid_ptr + b * seq_len
    if USE_TMA:
        k_desc = tl.make_tensor_descriptor(
            k_base, shape=[seq_len, HEAD_DIM_PADDED], strides=[stride_kl, 1], block_shape=[BLOCK_N, HEAD_DIM_PADDED]
        )
        v_desc = tl.make_tensor_descriptor(
            v_base, shape=[seq_len, HEAD_DIM_PADDED], strides=[stride_vl, 1], block_shape=[BLOCK_N, HEAD_DIM_PADDED]
        )
        if HAS_FAR and BLOCK_N_FAR != BLOCK_N:
            k_far_desc = tl.make_tensor_descriptor(
                k_base,
                shape=[seq_len, HEAD_DIM_PADDED],
                strides=[stride_kl, 1],
                block_shape=[BLOCK_N_FAR, HEAD_DIM_PADDED],
            )
            v_far_desc = tl.make_tensor_descriptor(
                v_base,
                shape=[seq_len, HEAD_DIM_PADDED],
                strides=[stride_vl, 1],
                block_shape=[BLOCK_N_FAR, HEAD_DIM_PADDED],
            )

    # Far keys: q - k >= extent and strictly causal (k < q0 < seq_len), so keys in tile are in-bounds and bias-free.
    scale_log2 = scaling * _RCP_LN2
    k0 = k_start
    if HAS_FAR:
        far_end = tl.minimum(q0 - extent - BLOCK_N_FAR + 2, k_end)
        fast_far_block = ((k0 >= first_q_max) & (scale_log2 > 0.0)) if not HAS_PAD_MASK else False
        if (not HAS_PAD_MASK) and fast_far_block:
            for k_i in tl.range(k0, far_end, BLOCK_N_FAR, warp_specialize=WARP_SPECIALIZE):
                if USE_TMA:
                    k = k_far_desc.load([k_i, 0]) if BLOCK_N_FAR != BLOCK_N else k_desc.load([k_i, 0])
                    v = v_far_desc.load([k_i, 0]) if BLOCK_N_FAR != BLOCK_N else v_desc.load([k_i, 0])
                else:
                    offs_n = k_i + tl.arange(0, BLOCK_N_FAR)
                    k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
                    v_off = k_off if SAME_KV_STRIDE else (offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :])
                    if EVEN_D:
                        k = tl.load(k_base + k_off)
                        v = tl.load(v_base + v_off)
                    else:
                        k = tl.load(k_base + k_off, mask=d_in[None, :], other=0.0)
                        v = tl.load(v_base + v_off, mask=d_in[None, :], other=0.0)

                qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1) * scale_log2)
                alpha = tl.math.exp2(m_i - m_ij)
                p = tl.math.exp2(qk * scale_log2 - m_ij[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
                m_i = m_ij
            if far_end > k0:
                k0 = k0 + ((far_end - k0 + BLOCK_N_FAR - 1) // BLOCK_N_FAR) * BLOCK_N_FAR
        else:
            if PEEL_NEAR:
                first_q = tl.load(first_base + offs_m)
            while k0 < far_end:
                offs_n = k0 + tl.arange(0, BLOCK_N_FAR)
                if USE_TMA:
                    k = k_far_desc.load([k0, 0]) if BLOCK_N_FAR != BLOCK_N else k_desc.load([k0, 0])
                    v = v_far_desc.load([k0, 0]) if BLOCK_N_FAR != BLOCK_N else v_desc.load([k0, 0])
                else:
                    k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
                    v_off = k_off if SAME_KV_STRIDE else (offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :])
                    if EVEN_D:
                        k = tl.load(k_base + k_off)
                        v = tl.load(v_base + v_off)
                    else:
                        k = tl.load(k_base + k_off, mask=d_in[None, :], other=0.0)
                        v = tl.load(v_base + v_off, mask=d_in[None, :], other=0.0)

                qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
                if EVEN_L:
                    valid_pair = offs_n[None, :] >= first_q[:, None]
                else:
                    valid_pair = q_in[:, None] & (offs_n[None, :] >= first_q[:, None])
                if HAS_PAD_MASK:
                    valid_k = tl.load(valid_base + offs_n) > 0
                    valid_pair = valid_pair & valid_k[None, :]
                s_log2 = tl.where(valid_pair, qk * scale_log2, float("-inf"))
                m_ij = tl.maximum(m_i, tl.max(s_log2, axis=1))
                alpha = tl.math.exp2(m_i - m_ij)
                p = tl.math.exp2(s_log2 - m_ij[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
                m_i = m_ij
                k0 += BLOCK_N_FAR

    # Near keys: without padding and under EVEN_L, peel the 88% unmasked interior into a branch-free tl.range loop
    # and handle both left/right boundaries in one masked while loop (skipping interior).
    k0_near = k0
    bias_row_ptrs = bias_base + offs_m[:, None].to(tl.int64) * (stride_bq + 1)
    if PEEL_NEAR:
        raw_int_lo = tl.maximum(tl.maximum(first_q_max, q0 + BLOCK_M - extent), k0_near)
        k_int_lo = ((raw_int_lo + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        k_int_hi = tl.maximum(tl.minimum(((q0 + 1) // BLOCK_N) * BLOCK_N, k_end), k0_near)
        k_int_lo = tl.minimum(k_int_lo, k_int_hi)
        for k_i in tl.range(k_int_lo, k_int_hi, BLOCK_N, warp_specialize=WARP_SPECIALIZE):
            offs_n = k_i + tl.arange(0, BLOCK_N)
            if USE_TMA:
                k = k_desc.load([k_i, 0])
                v = v_desc.load([k_i, 0])
            else:
                k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
                v_off = k_off if SAME_KV_STRIDE else (offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :])
                if EVEN_D:
                    k = tl.load(k_base + k_off)
                    v = tl.load(v_base + v_off)
                else:
                    k = tl.load(k_base + k_off, mask=d_in[None, :], other=0.0)
                    v = tl.load(v_base + v_off, mask=d_in[None, :], other=0.0)
            bias = tl.load(bias_row_ptrs - offs_n[None, :].to(tl.int64))
            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
            s_log2 = qk * scale_log2 + bias.to(tl.float32) * _RCP_LN2
            m_ij = tl.maximum(m_i, tl.max(s_log2, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(s_log2 - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
            m_i = m_ij

        first_q = tl.load(first_base + offs_m)
        k0 = k0_near
        if k0 == k_int_lo:
            k0 = k_int_hi
        while k0 < k_end:
            offs_n = k0 + tl.arange(0, BLOCK_N)
            if USE_TMA:
                k = k_desc.load([k0, 0])
                v = v_desc.load([k0, 0])
            else:
                k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
                v_off = k_off if SAME_KV_STRIDE else (offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :])
                if EVEN_D:
                    k = tl.load(k_base + k_off)
                    v = tl.load(v_base + v_off)
                else:
                    k = tl.load(k_base + k_off, mask=d_in[None, :], other=0.0)
                    v = tl.load(v_base + v_off, mask=d_in[None, :], other=0.0)
            if HAS_FAR:
                dist = offs_m[:, None] - offs_n[None, :]
                valid_pair = (dist >= 0) & (offs_n[None, :] >= first_q[:, None])
                bias = tl.load(
                    bias_row_ptrs - offs_n[None, :].to(tl.int64), mask=valid_pair & (dist < extent), other=0.0
                )
            else:
                valid_pair = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] >= first_q[:, None])
                bias = tl.load(bias_row_ptrs - offs_n[None, :].to(tl.int64), mask=valid_pair, other=0.0)
            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
            s_log2 = tl.where(valid_pair, qk * scale_log2 + bias.to(tl.float32) * _RCP_LN2, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(s_log2, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(s_log2 - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
            m_i = m_ij
            k0 += BLOCK_N
            if k0 == k_int_lo:
                k0 = k_int_hi
    else:
        if not HAS_FAR and not HAS_PAD_MASK:
            fast_near_lo = tl.maximum(first_q_max, q0 + BLOCK_M - extent)
            fast_near_hi = tl.where(q0 + BLOCK_M <= seq_len, q0 + 1 - BLOCK_N, -1)
        while k0 < k_end:
            offs_n = k0 + tl.arange(0, BLOCK_N)
            if USE_TMA:
                k = k_desc.load([k0, 0])
                v = v_desc.load([k0, 0])
            else:
                k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
                v_off = k_off if SAME_KV_STRIDE else (offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :])
                if EVEN_L and EVEN_D:
                    k = tl.load(k_base + k_off)
                    v = tl.load(v_base + v_off)
                elif EVEN_L:
                    k = tl.load(k_base + k_off, mask=d_in[None, :], other=0.0)
                    v = tl.load(v_base + v_off, mask=d_in[None, :], other=0.0)
                else:
                    k_in = offs_n < seq_len
                    if EVEN_D:
                        k = tl.load(k_base + k_off, mask=k_in[:, None], other=0.0)
                        v = tl.load(v_base + v_off, mask=k_in[:, None], other=0.0)
                    else:
                        k = tl.load(k_base + k_off, mask=k_in[:, None] & d_in[None, :], other=0.0)
                        v = tl.load(v_base + v_off, mask=k_in[:, None] & d_in[None, :], other=0.0)

            bias_ptrs = bias_row_ptrs - offs_n[None, :].to(tl.int64)
            if not HAS_FAR and not HAS_PAD_MASK:
                use_fast_near = (k0 >= fast_near_lo) & (k0 <= fast_near_hi)
                if use_fast_near:
                    bias = tl.load(bias_ptrs)
                else:
                    valid_pair_pre = (
                        q_in[:, None] & (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] >= first_q[:, None])
                    )
                    bias = tl.load(bias_ptrs, mask=valid_pair_pre, other=0.0)
                qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
                s_log2 = qk * scale_log2 + bias.to(tl.float32) * _RCP_LN2
                if not use_fast_near:
                    valid_pair = (
                        q_in[:, None] & (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] >= first_q[:, None])
                    )
                    s_log2 = tl.where(valid_pair, s_log2, float("-inf"))
            else:
                dist = offs_m[:, None] - offs_n[None, :]
                if EVEN_L:
                    valid_pair = (dist >= 0) & (offs_n[None, :] >= first_q[:, None])
                else:
                    valid_pair = q_in[:, None] & (dist >= 0) & (offs_n[None, :] >= first_q[:, None])
                if HAS_PAD_MASK:
                    if EVEN_L:
                        valid_k = tl.load(valid_base + offs_n) > 0
                    else:
                        valid_k = tl.load(valid_base + offs_n, mask=k_in, other=0) > 0
                    valid_pair = valid_pair & valid_k[None, :]
                bias = tl.load(bias_ptrs, mask=valid_pair & (dist < extent), other=0.0)
                qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
                s_log2 = tl.where(valid_pair, qk * scale_log2 + bias.to(tl.float32) * _RCP_LN2, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(s_log2, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(s_log2 - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision=INPUT_PRECISION)
            m_i = m_ij
            k0 += BLOCK_N

    out = acc * (1.0 / l_i)[:, None]
    if HAS_GATE:
        g_ptrs = gate_ptr + b * stride_gb + h * stride_gh + offs_m[:, None].to(tl.int64) * stride_gl + offs_d[None, :]
        if EVEN_L and EVEN_D:
            g = tl.load(g_ptrs, eviction_policy="evict_first").to(tl.float32)
        elif EVEN_L:
            g = tl.load(g_ptrs, mask=d_in[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        elif EVEN_D:
            g = tl.load(g_ptrs, mask=q_in[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        else:
            g = tl.load(g_ptrs, mask=q_in[:, None] & d_in[None, :], other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        out = out * tl.sigmoid(g)

    o_ptrs = out_ptr + b * stride_ob + h * stride_oh + offs_m[:, None].to(tl.int64) * stride_ol + offs_d[None, :]
    if EVEN_L and EVEN_D:
        tl.store(o_ptrs, out.to(out_ptr.dtype.element_ty))
    elif EVEN_L:
        tl.store(o_ptrs, out.to(out_ptr.dtype.element_ty), mask=d_in[None, :])
    elif EVEN_D:
        tl.store(o_ptrs, out.to(out_ptr.dtype.element_ty), mask=q_in[:, None])
    else:
        tl.store(o_ptrs, out.to(out_ptr.dtype.element_ty), mask=q_in[:, None] & d_in[None, :])
    if SAVE_LSE:
        lse_log2 = m_i + tl.math.log2(l_i)
        lse_ptrs = lse_ptr + b * stride_lb + h * seq_len + offs_m
        if EVEN_L:
            tl.store(lse_ptrs, lse_log2)
        else:
            tl.store(lse_ptrs, lse_log2, mask=q_in)


@triton.jit(
    do_not_specialize=[
        "heads",
        "seq_len",
        "head_dim",
        "stride_sb",
        "stride_sh",
        "stride_sq",
        "stride_dsb",
        "stride_dsh",
        "stride_dsq",
        "stride_lb",
        "stride_db_s",
    ],
    do_not_specialize_on_alignment=["sinks_ptr", "dsink_ptr"],
)
def _inkling2_attn_bwd_preprocess_kernel(
    out_ptr,
    do_ptr,
    gate_ptr,
    lse_ptr,
    sinks_ptr,
    delta_ptr,
    dsink_ptr,
    da_ptr,
    dgate_ptr,
    heads,
    seq_len,
    head_dim,
    stride_ob,
    stride_oh,
    stride_ol,
    stride_dob,
    stride_doh,
    stride_dol,
    stride_gb,
    stride_gh,
    stride_gl,
    stride_sb,
    stride_sh,
    stride_sq,
    stride_dsb,
    stride_dsh,
    stride_dsq,
    stride_dab,
    stride_dah,
    stride_dal,
    stride_dgb,
    stride_dgh,
    stride_dgl,
    stride_lb,
    stride_db_s,
    COMPUTE_DSINK: tl.constexpr,
    HAS_GATE: tl.constexpr,
    COMPUTE_DA: tl.constexpr,
    COMPUTE_DGATE: tl.constexpr,
    IN_PLACE_DGATE: tl.constexpr,
    EVEN_D: tl.constexpr,
    EVEN_L: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
):
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1)
    h = pid_bh % heads
    b = pid_bh // heads

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM_PADDED)
    if not EVEN_L:
        q_in = offs_m < seq_len
    if not EVEN_D:
        d_in = offs_d < head_dim

    o_ptrs = out_ptr + b * stride_ob + h * stride_oh + offs_m[:, None].to(tl.int64) * stride_ol + offs_d[None, :]
    do_ptrs = do_ptr + b * stride_dob + h * stride_doh + offs_m[:, None].to(tl.int64) * stride_dol + offs_d[None, :]
    if EVEN_L and EVEN_D:
        o = tl.load(o_ptrs, eviction_policy="evict_first").to(tl.float32)
        if HAS_GATE:
            do = tl.load(do_ptrs, eviction_policy="evict_first").to(tl.float32)
        else:
            do = tl.load(do_ptrs).to(tl.float32)
    else:
        if EVEN_L:
            md_mask = d_in[None, :]
        elif EVEN_D:
            md_mask = q_in[:, None]
        else:
            md_mask = q_in[:, None] & d_in[None, :]
        o = tl.load(o_ptrs, mask=md_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_GATE:
            do = tl.load(do_ptrs, mask=md_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        else:
            do = tl.load(do_ptrs, mask=md_mask, other=0.0).to(tl.float32)

    # With HAS_GATE, o = y = a * s and do = dy, so dy * y = (dy * s) * a = da * a with zero division by s.
    do_o = do * o
    delta = tl.sum(do_o, axis=1)
    delta_off = b * stride_db_s + h * seq_len + offs_m
    if EVEN_L:
        tl.store(delta_ptr + delta_off, delta)
    else:
        tl.store(delta_ptr + delta_off, delta, mask=q_in)

    if HAS_GATE and (COMPUTE_DA or COMPUTE_DGATE):
        g_ptrs = gate_ptr + b * stride_gb + h * stride_gh + offs_m[:, None].to(tl.int64) * stride_gl + offs_d[None, :]
        if EVEN_L and EVEN_D:
            g = tl.load(g_ptrs, eviction_policy="evict_first").to(tl.float32)
        else:
            g = tl.load(g_ptrs, mask=md_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if COMPUTE_DA and COMPUTE_DGATE:
            # One exp2 + one reciprocal for both sigmoid(g) and sigmoid(-g), exact at extreme |g| and NaN-preserving.
            e = tl.math.exp2(-tl.abs(g) * _RCP_LN2)
            inv = 1.0 / (1.0 + e)
            s_small = e * inv
            g_ge0 = g >= 0.0
            sig_pos = tl.where(g_ge0, inv, s_small)
            sig_neg = tl.where(g_ge0, s_small, inv)
        if COMPUTE_DA:
            da = do * (sig_pos if COMPUTE_DGATE else tl.sigmoid(g))
            da_ptrs = (
                da_ptr + b * stride_dab + h * stride_dah + offs_m[:, None].to(tl.int64) * stride_dal + offs_d[None, :]
            )
            if EVEN_L and EVEN_D:
                tl.store(da_ptrs, da.to(da_ptr.dtype.element_ty))
            else:
                tl.store(da_ptrs, da.to(da_ptr.dtype.element_ty), mask=md_mask)
        if COMPUTE_DGATE:
            dg = do_o * (sig_neg if COMPUTE_DA else tl.sigmoid(-g))
            if IN_PLACE_DGATE:
                if EVEN_L and EVEN_D:
                    tl.store(g_ptrs, dg.to(gate_ptr.dtype.element_ty), eviction_policy="evict_first")
                else:
                    tl.store(g_ptrs, dg.to(gate_ptr.dtype.element_ty), mask=md_mask, eviction_policy="evict_first")
            else:
                dg_ptrs = (
                    dgate_ptr
                    + b * stride_dgb
                    + h * stride_dgh
                    + offs_m[:, None].to(tl.int64) * stride_dgl
                    + offs_d[None, :]
                )
                if EVEN_L and EVEN_D:
                    tl.store(dg_ptrs, dg.to(dgate_ptr.dtype.element_ty), eviction_policy="evict_first")
                else:
                    tl.store(dg_ptrs, dg.to(dgate_ptr.dtype.element_ty), mask=md_mask, eviction_policy="evict_first")

    if COMPUTE_DSINK:
        lse_off = b * stride_lb + h * seq_len + offs_m
        sink_ptrs = sinks_ptr + b * stride_sb + h * stride_sh + offs_m.to(tl.int64) * stride_sq
        if EVEN_L:
            lse_log2 = tl.load(lse_ptr + lse_off)
            sink_log2 = tl.load(sink_ptrs).to(tl.float32) * _RCP_LN2
        else:
            lse_log2 = tl.load(lse_ptr + lse_off, mask=q_in, other=0.0)
            sink_log2 = tl.load(sink_ptrs, mask=q_in, other=0.0).to(tl.float32) * _RCP_LN2
        dsink = -tl.math.exp2(sink_log2 - lse_log2) * delta
        dsink_ptrs = dsink_ptr + b * stride_dsb + h * stride_dsh + offs_m.to(tl.int64) * stride_dsq
        if EVEN_L:
            tl.store(dsink_ptrs, dsink.to(dsink_ptr.dtype.element_ty))
        else:
            tl.store(dsink_ptrs, dsink.to(dsink_ptr.dtype.element_ty), mask=q_in)


@triton.jit(
    do_not_specialize=[
        "heads",
        "group_size",
        "seq_len",
        "head_dim",
        "extent",
        "scaling",
        "stride_lb",
        "stride_db_s",
    ]
)
def _inkling2_attn_bwd_dq_dbias_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    first_ptr,
    valid_ptr,
    dq_ptr,
    dbias_ptr,
    heads,
    group_size,
    seq_len,
    head_dim,
    extent,
    scaling,
    stride_qb,
    stride_qh,
    stride_ql,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_bb,
    stride_bh,
    stride_bq,
    stride_dob,
    stride_doh,
    stride_dol,
    stride_lb,
    stride_db_s,
    stride_dqb,
    stride_dqh,
    stride_dql,
    stride_dbb,
    stride_dbh,
    stride_dbq,
    HAS_PAD_MASK: tl.constexpr,
    HAS_FAR: tl.constexpr,
    COMPUTE_DQ: tl.constexpr,
    COMPUTE_DBIAS: tl.constexpr,
    IN_PLACE_DBIAS: tl.constexpr,
    EVEN_D: tl.constexpr,
    EVEN_L: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_N_FAR: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
    USE_TMA: tl.constexpr = False,
    WARP_SPECIALIZE: tl.constexpr = False,
    SAME_KV_STRIDE: tl.constexpr = False,
):
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_m = tl.num_programs(1) - 1 - tl.program_id(1)
    h = pid_bh % heads
    b = pid_bh // heads
    kv_h = h // group_size

    q0 = pid_m * BLOCK_M
    offs_m = q0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM_PADDED)
    if not EVEN_L:
        q_in = offs_m < seq_len
    if not EVEN_D:
        d_in = offs_d < head_dim

    q_ptrs = q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None].to(tl.int64) * stride_ql + offs_d[None, :]
    do_ptrs = do_ptr + b * stride_dob + h * stride_doh + offs_m[:, None].to(tl.int64) * stride_dol + offs_d[None, :]
    if EVEN_L and EVEN_D:
        q = tl.load(q_ptrs)
        do = tl.load(do_ptrs)
    elif EVEN_L:
        q = tl.load(q_ptrs, mask=d_in[None, :], other=0.0)
        do = tl.load(do_ptrs, mask=d_in[None, :], other=0.0)
    elif EVEN_D:
        q = tl.load(q_ptrs, mask=q_in[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=q_in[:, None], other=0.0)
    else:
        q = tl.load(q_ptrs, mask=q_in[:, None] & d_in[None, :], other=0.0)
        do = tl.load(do_ptrs, mask=q_in[:, None] & d_in[None, :], other=0.0)

    first_base = first_ptr + b * seq_len
    PEEL_NEAR: tl.constexpr = (not HAS_PAD_MASK) and EVEN_L
    if EVEN_L:
        lse_log2 = tl.load(lse_ptr + b * stride_lb + h * seq_len + offs_m)
        delta = tl.load(delta_ptr + b * stride_db_s + h * seq_len + offs_m)
        if HAS_FAR or (not PEEL_NEAR):
            first_q = tl.load(first_base + offs_m)
    else:
        lse_log2 = tl.load(lse_ptr + b * stride_lb + h * seq_len + offs_m, mask=q_in, other=0.0)
        delta = tl.load(delta_ptr + b * stride_db_s + h * seq_len + offs_m, mask=q_in, other=0.0)
        first_q = tl.load(first_base + offs_m, mask=q_in, other=seq_len)
    k_first = tl.load(first_base + q0)
    k_start = (k_first // BLOCK_N) * BLOCK_N
    k_end = (q0 + BLOCK_M) if EVEN_L else tl.minimum(q0 + BLOCK_M, seq_len)
    if not HAS_PAD_MASK:
        first_q_max = tl.load(first_base + k_end - 1)

    k_base = k_ptr + b * stride_kb + kv_h * stride_kh
    v_base = v_ptr + b * stride_vb + kv_h * stride_vh
    bias_base = bias_ptr + b * stride_bb + h * stride_bh
    if COMPUTE_DBIAS and not IN_PLACE_DBIAS:
        dbias_base = dbias_ptr + b * stride_dbb + h * stride_dbh
    if HAS_PAD_MASK:
        valid_base = valid_ptr + b * seq_len
    if USE_TMA:
        k_desc = tl.make_tensor_descriptor(
            k_base, shape=[seq_len, HEAD_DIM_PADDED], strides=[stride_kl, 1], block_shape=[BLOCK_N, HEAD_DIM_PADDED]
        )
        v_desc = tl.make_tensor_descriptor(
            v_base, shape=[seq_len, HEAD_DIM_PADDED], strides=[stride_vl, 1], block_shape=[BLOCK_N, HEAD_DIM_PADDED]
        )
        if HAS_FAR and BLOCK_N_FAR != BLOCK_N:
            k_far_desc = tl.make_tensor_descriptor(
                k_base,
                shape=[seq_len, HEAD_DIM_PADDED],
                strides=[stride_kl, 1],
                block_shape=[BLOCK_N_FAR, HEAD_DIM_PADDED],
            )
            v_far_desc = tl.make_tensor_descriptor(
                v_base,
                shape=[seq_len, HEAD_DIM_PADDED],
                strides=[stride_vl, 1],
                block_shape=[BLOCK_N_FAR, HEAD_DIM_PADDED],
            )

    dq = tl.zeros([BLOCK_M, HEAD_DIM_PADDED], dtype=tl.float32)

    scale_log2 = scaling * _RCP_LN2
    k0 = k_start
    if HAS_FAR:
        far_end = tl.minimum(q0 - extent - BLOCK_N_FAR + 2, k_end)
        if COMPUTE_DQ:
            fast_far_block = (k0 >= first_q_max) if not HAS_PAD_MASK else False
            if (not HAS_PAD_MASK) and fast_far_block:
                for k_i in tl.range(k0, far_end, BLOCK_N_FAR, warp_specialize=WARP_SPECIALIZE):
                    if USE_TMA:
                        k = k_far_desc.load([k_i, 0]) if BLOCK_N_FAR != BLOCK_N else k_desc.load([k_i, 0])
                        v = v_far_desc.load([k_i, 0]) if BLOCK_N_FAR != BLOCK_N else v_desc.load([k_i, 0])
                    else:
                        offs_n = k_i + tl.arange(0, BLOCK_N_FAR)
                        k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
                        v_off = (
                            k_off if SAME_KV_STRIDE else (offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :])
                        )
                        if EVEN_D:
                            k = tl.load(k_base + k_off)
                            v = tl.load(v_base + v_off)
                        else:
                            k = tl.load(k_base + k_off, mask=d_in[None, :], other=0.0)
                            v = tl.load(v_base + v_off, mask=d_in[None, :], other=0.0)

                    qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
                    dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                    p = tl.math.exp2(qk * scale_log2 - lse_log2[:, None])
                    ds = p * (dp - delta[:, None])
                    dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PRECISION)
                if far_end > k0:
                    k0 = k0 + ((far_end - k0 + BLOCK_N_FAR - 1) // BLOCK_N_FAR) * BLOCK_N_FAR
            else:
                while k0 < far_end:
                    offs_n = k0 + tl.arange(0, BLOCK_N_FAR)
                    if USE_TMA:
                        k = k_far_desc.load([k0, 0]) if BLOCK_N_FAR != BLOCK_N else k_desc.load([k0, 0])
                        v = v_far_desc.load([k0, 0]) if BLOCK_N_FAR != BLOCK_N else v_desc.load([k0, 0])
                    else:
                        k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
                        v_off = (
                            k_off if SAME_KV_STRIDE else (offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :])
                        )
                        if EVEN_D:
                            k = tl.load(k_base + k_off)
                            v = tl.load(v_base + v_off)
                        else:
                            k = tl.load(k_base + k_off, mask=d_in[None, :], other=0.0)
                            v = tl.load(v_base + v_off, mask=d_in[None, :], other=0.0)

                    qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
                    dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                    if EVEN_L:
                        valid_pair = offs_n[None, :] >= first_q[:, None]
                    else:
                        valid_pair = q_in[:, None] & (offs_n[None, :] >= first_q[:, None])
                    if HAS_PAD_MASK:
                        valid_k = tl.load(valid_base + offs_n) > 0
                        valid_pair = valid_pair & valid_k[None, :]
                    p = tl.math.exp2(tl.where(valid_pair, qk * scale_log2 - lse_log2[:, None], float("-inf")))
                    ds = p * (dp - delta[:, None])
                    dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=INPUT_PRECISION)
                    k0 += BLOCK_N_FAR
        elif far_end > k0:
            steps = (far_end - k0 + BLOCK_N_FAR - 1) // BLOCK_N_FAR
            k0 = k0 + steps * BLOCK_N_FAR

    k0_near = k0
    bias_row_ptrs = bias_base + offs_m[:, None].to(tl.int64) * (stride_bq + 1)
    if COMPUTE_DBIAS and not IN_PLACE_DBIAS:
        dbias_row_ptrs = dbias_base + offs_m[:, None].to(tl.int64) * (stride_dbq + 1)
    if PEEL_NEAR:
        raw_int_lo = tl.maximum(tl.maximum(first_q_max, q0 + BLOCK_M - extent), k0_near)
        k_int_lo = ((raw_int_lo + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        k_int_hi = tl.maximum(tl.minimum(((q0 + 1) // BLOCK_N) * BLOCK_N, k_end), k0_near)
        k_int_lo = tl.minimum(k_int_lo, k_int_hi)
        for k_i in tl.range(k_int_lo, k_int_hi, BLOCK_N, warp_specialize=WARP_SPECIALIZE):
            offs_n = k_i + tl.arange(0, BLOCK_N)
            if USE_TMA:
                k = k_desc.load([k_i, 0])
                v = v_desc.load([k_i, 0])
            else:
                k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
                v_off = k_off if SAME_KV_STRIDE else (offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :])
                if EVEN_D:
                    k = tl.load(k_base + k_off)
                    v = tl.load(v_base + v_off)
                else:
                    k = tl.load(k_base + k_off, mask=d_in[None, :], other=0.0)
                    v = tl.load(v_base + v_off, mask=d_in[None, :], other=0.0)
            bias = tl.load(bias_row_ptrs - offs_n[None, :].to(tl.int64))
            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
            p = tl.math.exp2(qk * scale_log2 + (bias.to(tl.float32) * _RCP_LN2 - lse_log2[:, None]))
            ds = p * (dp - delta[:, None])
            ds_k = ds.to(k.dtype)
            if COMPUTE_DQ:
                dq = tl.dot(ds_k, k, acc=dq, input_precision=INPUT_PRECISION)
            if COMPUTE_DBIAS:
                if IN_PLACE_DBIAS:
                    db_out = ds_k if bias_ptr.dtype.element_ty == k.dtype else ds.to(bias_ptr.dtype.element_ty)
                    tl.store(bias_row_ptrs - offs_n[None, :].to(tl.int64), db_out)
                else:
                    db_out = ds_k if dbias_ptr.dtype.element_ty == k.dtype else ds.to(dbias_ptr.dtype.element_ty)
                    tl.store(dbias_row_ptrs - offs_n[None, :].to(tl.int64), db_out)

        if not HAS_FAR:
            first_q = tl.load(first_base + offs_m)
        k0 = k0_near
        if k0 == k_int_lo:
            k0 = k_int_hi
        while k0 < k_end:
            offs_n = k0 + tl.arange(0, BLOCK_N)
            if USE_TMA:
                k = k_desc.load([k0, 0])
                v = v_desc.load([k0, 0])
            else:
                k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
                v_off = k_off if SAME_KV_STRIDE else (offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :])
                if EVEN_D:
                    k = tl.load(k_base + k_off)
                    v = tl.load(v_base + v_off)
                else:
                    k = tl.load(k_base + k_off, mask=d_in[None, :], other=0.0)
                    v = tl.load(v_base + v_off, mask=d_in[None, :], other=0.0)
            dist = offs_m[:, None] - offs_n[None, :]
            valid_pair = (dist >= 0) & (offs_n[None, :] >= first_q[:, None])
            bias_mask = (valid_pair & (dist < extent)) if HAS_FAR else valid_pair
            bias = tl.load(bias_row_ptrs - offs_n[None, :].to(tl.int64), mask=bias_mask, other=0.0)
            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
            s_shifted = qk * scale_log2 + (bias.to(tl.float32) * _RCP_LN2 - lse_log2[:, None])
            p = tl.math.exp2(tl.where(valid_pair, s_shifted, float("-inf")))
            ds = p * (dp - delta[:, None])
            ds_k = ds.to(k.dtype)
            if COMPUTE_DQ:
                dq = tl.dot(ds_k, k, acc=dq, input_precision=INPUT_PRECISION)
            if COMPUTE_DBIAS:
                store_mask = (dist >= 0) & (dist < extent)
                if IN_PLACE_DBIAS:
                    db_out = ds_k if bias_ptr.dtype.element_ty == k.dtype else ds.to(bias_ptr.dtype.element_ty)
                    tl.store(bias_row_ptrs - offs_n[None, :].to(tl.int64), db_out, mask=store_mask)
                else:
                    db_out = ds_k if dbias_ptr.dtype.element_ty == k.dtype else ds.to(dbias_ptr.dtype.element_ty)
                    tl.store(dbias_row_ptrs - offs_n[None, :].to(tl.int64), db_out, mask=store_mask)
            k0 += BLOCK_N
            if k0 == k_int_lo:
                k0 = k_int_hi
    else:
        while k0 < k_end:
            offs_n = k0 + tl.arange(0, BLOCK_N)
            if USE_TMA:
                k = k_desc.load([k0, 0])
                v = v_desc.load([k0, 0])
            else:
                k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
                v_off = k_off if SAME_KV_STRIDE else (offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :])
                if EVEN_L and EVEN_D:
                    k = tl.load(k_base + k_off)
                    v = tl.load(v_base + v_off)
                elif EVEN_L:
                    k = tl.load(k_base + k_off, mask=d_in[None, :], other=0.0)
                    v = tl.load(v_base + v_off, mask=d_in[None, :], other=0.0)
                else:
                    k_in = offs_n < seq_len
                    if EVEN_D:
                        k = tl.load(k_base + k_off, mask=k_in[:, None], other=0.0)
                        v = tl.load(v_base + v_off, mask=k_in[:, None], other=0.0)
                    else:
                        k = tl.load(k_base + k_off, mask=k_in[:, None] & d_in[None, :], other=0.0)
                        v = tl.load(v_base + v_off, mask=k_in[:, None] & d_in[None, :], other=0.0)

            if HAS_FAR:
                dist = offs_m[:, None] - offs_n[None, :]
                ge0 = dist >= 0
            else:
                ge0 = offs_m[:, None] >= offs_n[None, :]
            if EVEN_L:
                valid_pair = ge0 & (offs_n[None, :] >= first_q[:, None])
            else:
                valid_pair = q_in[:, None] & ge0 & (offs_n[None, :] >= first_q[:, None])
            if HAS_PAD_MASK:
                if EVEN_L:
                    valid_k = tl.load(valid_base + offs_n) > 0
                else:
                    valid_k = tl.load(valid_base + offs_n, mask=k_in, other=0) > 0
                valid_pair = valid_pair & valid_k[None, :]

            # Issue bias load in input dtype BEFORE both WGMMAs without keeping 64-bit bias_ptrs live across qk/dp WGMMAs.
            # On sliding layers (not HAS_FAR), offs_n >= first_q guarantees q - k < extent, deferring store_mask until after
            # both WGMMAs so neither dist nor store_mask occupies registers across qk/dp.
            bias_load_mask = (valid_pair & (dist < extent)) if HAS_FAR else valid_pair
            bias = tl.load(bias_row_ptrs - offs_n[None, :].to(tl.int64), mask=bias_load_mask, other=0.0)

            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)

            s_shifted = qk * scale_log2 + (bias.to(tl.float32) * _RCP_LN2 - lse_log2[:, None])
            p = tl.math.exp2(tl.where(valid_pair, s_shifted, float("-inf")))
            ds = p * (dp - delta[:, None])
            ds_k = ds.to(k.dtype)

            if COMPUTE_DQ:
                dq = tl.dot(ds_k, k, acc=dq, input_precision=INPUT_PRECISION)
            if COMPUTE_DBIAS:
                if HAS_FAR:
                    store_mask = (ge0 & (dist < extent)) if EVEN_L else (q_in[:, None] & ge0 & (dist < extent))
                else:
                    store_dist = offs_m[:, None] - offs_n[None, :]
                    store_mask = (
                        (store_dist >= 0) & (store_dist < extent)
                        if EVEN_L
                        else (q_in[:, None] & (store_dist >= 0) & (store_dist < extent))
                    )
                # Each (b, h, q, q - k) maps 1-to-1 to a unique (b, h, q, k): plain coalesced store, zero atomics.
                # Under store_mask (dist < extent), p=exp2(-inf)=0 wherever valid_pair is False so ds is already 0.
                if IN_PLACE_DBIAS:
                    db_out = ds_k if bias_ptr.dtype.element_ty == k.dtype else ds.to(bias_ptr.dtype.element_ty)
                    tl.store(
                        bias_row_ptrs - offs_n[None, :].to(tl.int64),
                        db_out,
                        mask=store_mask,
                    )
                else:
                    db_out = ds_k if dbias_ptr.dtype.element_ty == k.dtype else ds.to(dbias_ptr.dtype.element_ty)
                    tl.store(
                        dbias_row_ptrs - offs_n[None, :].to(tl.int64),
                        db_out,
                        mask=store_mask,
                    )
            k0 += BLOCK_N

    if COMPUTE_DBIAS:
        # Zero only unvisited tail distances d >= q - k0_near + 1 (skipped on ~95%+ of blocks where k0_near <= q0-E+1).
        unvisited_start = q0 - k0_near + 1
        if unvisited_start < extent:
            d0 = (unvisited_start // BLOCK_N) * BLOCK_N
            zeros_tile = tl.zeros(
                [BLOCK_M, BLOCK_N], dtype=bias_ptr.dtype.element_ty if IN_PLACE_DBIAS else dbias_ptr.dtype.element_ty
            )
            row_tail_start = offs_m[:, None] - k0_near + 1
            while d0 < extent:
                offs_e = d0 + tl.arange(0, BLOCK_N)
                if EVEN_L:
                    zero_mask = (offs_e[None, :] >= row_tail_start) & (offs_e[None, :] < extent)
                else:
                    zero_mask = q_in[:, None] & (offs_e[None, :] >= row_tail_start) & (offs_e[None, :] < extent)
                if IN_PLACE_DBIAS:
                    zero_ptrs = bias_base + offs_m[:, None].to(tl.int64) * stride_bq + offs_e[None, :].to(tl.int64)
                else:
                    zero_ptrs = dbias_base + offs_m[:, None].to(tl.int64) * stride_dbq + offs_e[None, :].to(tl.int64)
                tl.store(zero_ptrs, zeros_tile, mask=zero_mask)
                d0 += BLOCK_N

    if COMPUTE_DQ:
        dq = dq * scaling
        dq_ptrs = (
            dq_ptr + b * stride_dqb + h * stride_dqh + offs_m[:, None].to(tl.int64) * stride_dql + offs_d[None, :]
        )
        if EVEN_L and EVEN_D:
            tl.store(dq_ptrs, dq.to(dq_ptr.dtype.element_ty), eviction_policy="evict_first")
        elif EVEN_L:
            tl.store(dq_ptrs, dq.to(dq_ptr.dtype.element_ty), mask=d_in[None, :], eviction_policy="evict_first")
        elif EVEN_D:
            tl.store(dq_ptrs, dq.to(dq_ptr.dtype.element_ty), mask=q_in[:, None], eviction_policy="evict_first")
        else:
            tl.store(
                dq_ptrs,
                dq.to(dq_ptr.dtype.element_ty),
                mask=q_in[:, None] & d_in[None, :],
                eviction_policy="evict_first",
            )


@triton.jit(
    do_not_specialize=[
        "heads",
        "kv_heads",
        "group_size",
        "split_g",
        "group_chunk",
        "seq_len",
        "head_dim",
        "extent",
        "scaling",
        "num_kv_blocks",
        "stride_lb",
        "stride_db_s",
        "stride_dks",
        "stride_dvs",
    ]
)
def _inkling2_attn_bwd_dkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    first_ptr,
    valid_ptr,
    kv_q_end_ptr,
    dk_ptr,
    dv_ptr,
    heads,
    kv_heads,
    group_size,
    split_g,
    group_chunk,
    seq_len,
    head_dim,
    extent,
    scaling,
    num_kv_blocks,
    stride_qb,
    stride_qh,
    stride_ql,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_bb,
    stride_bh,
    stride_bq,
    stride_dob,
    stride_doh,
    stride_dol,
    stride_lb,
    stride_db_s,
    stride_dks,
    stride_dkb,
    stride_dkh,
    stride_dkl,
    stride_dvs,
    stride_dvb,
    stride_dvh,
    stride_dvl,
    HAS_PAD_MASK: tl.constexpr,
    HAS_FAR: tl.constexpr,
    COMPUTE_DK: tl.constexpr,
    COMPUTE_DV: tl.constexpr,
    EVEN_D: tl.constexpr,
    EVEN_L: tl.constexpr,
    SWAP_GRID: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
    USE_TMA: tl.constexpr = False,
    WARP_SPECIALIZE: tl.constexpr = False,
    SAME_QDO_STRIDE: tl.constexpr = False,
    TRANSPOSE_DKV: tl.constexpr = False,
):
    if SWAP_GRID:
        pid_n = tl.program_id(0)
        pid_bkvg = tl.program_id(1).to(tl.int64)
    else:
        pid_bkvg = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1)
    sg = pid_bkvg % split_g
    pid_bkv = pid_bkvg // split_g
    kv_h = pid_bkv % kv_heads
    b = pid_bkv // kv_heads
    g_start = sg * group_chunk
    g_end = g_start + group_chunk

    k0 = pid_n * BLOCK_N
    offs_n = k0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM_PADDED)
    if not EVEN_L:
        k_in = offs_n < seq_len
    if not EVEN_D:
        d_in = offs_d < head_dim

    k_ptrs = k_ptr + b * stride_kb + kv_h * stride_kh + offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
    if EVEN_L and EVEN_D:
        k = tl.load(k_ptrs)
    elif EVEN_L:
        k = tl.load(k_ptrs, mask=d_in[None, :], other=0.0)
    elif EVEN_D:
        k = tl.load(k_ptrs, mask=k_in[:, None], other=0.0)
    else:
        k = tl.load(k_ptrs, mask=k_in[:, None] & d_in[None, :], other=0.0)
    if TRANSPOSE_DKV:
        k_t = tl.trans(k)
    if COMPUTE_DK:
        v_ptrs = v_ptr + b * stride_vb + kv_h * stride_vh + offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :]
        if EVEN_L and EVEN_D:
            v = tl.load(v_ptrs)
        elif EVEN_L:
            v = tl.load(v_ptrs, mask=d_in[None, :], other=0.0)
        elif EVEN_D:
            v = tl.load(v_ptrs, mask=k_in[:, None], other=0.0)
        else:
            v = tl.load(v_ptrs, mask=k_in[:, None] & d_in[None, :], other=0.0)
        if TRANSPOSE_DKV:
            v_t = tl.trans(v)

    if HAS_PAD_MASK:
        if EVEN_L:
            k_active = tl.load(valid_ptr + b * seq_len + offs_n) > 0
        else:
            valid_k = tl.load(valid_ptr + b * seq_len + offs_n, mask=k_in, other=0) > 0
            k_active = k_in & valid_k
    elif not EVEN_L:
        k_active = k_in

    # Under EVEN_L, aligning q_start to BLOCK_M keeps every near/far Q tile 128-row-aligned and unmasked with zero
    # extra iterations on odd pid_n while letting odd/even pid_n share identical Q/dO tiles in L2.
    q_start = (k0 // BLOCK_M) * BLOCK_M if EVEN_L else k0
    q_end = tl.load(kv_q_end_ptr + b * num_kv_blocks + pid_n)
    if HAS_FAR:  # noqa: SIM108
        near_q_end = tl.minimum(q_end, k0 + BLOCK_N - 1 + extent)
    else:
        near_q_end = q_end

    # On Hopper (TRANSPOSE_DKV=False), [BLOCK_N, HEAD_DIM_PADDED] keeps do/q directly as SMEM B-operands with zero
    # p_cast/ds_cast staging; TRANSPOSE_DKV=True ([128, 64]) is reserved for Blackwell SM103 warp_specialize testing.
    if TRANSPOSE_DKV:
        dk = tl.zeros([HEAD_DIM_PADDED, BLOCK_N], dtype=tl.float32)
        dv = tl.zeros([HEAD_DIM_PADDED, BLOCK_N], dtype=tl.float32)
    else:
        dk = tl.zeros([BLOCK_N, HEAD_DIM_PADDED], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM_PADDED], dtype=tl.float32)
    first_base = first_ptr + b * seq_len
    offs_n_i64 = offs_n[None, :].to(tl.int64)
    stride_bq_p1 = stride_bq + 1
    scale_log2 = scaling * _RCP_LN2
    fast_far_block = tl.full((), False, dtype=tl.int1)
    if HAS_FAR and not HAS_PAD_MASK:  # noqa: SIM102
        if (q_end > near_q_end) if EVEN_L else ((k0 + BLOCK_N <= seq_len) & (q_end > near_q_end)):
            fast_far_block = tl.load(first_base + q_end - 1) <= k0

    PEEL_NEAR: tl.constexpr = (not HAS_PAD_MASK) and EVEN_L
    if PEEL_NEAR:
        q_int_lo = tl.maximum(((k0 + BLOCK_N + BLOCK_M - 2) // BLOCK_M) * BLOCK_M, q_start)
        q_int_hi = tl.maximum((tl.minimum(near_q_end, k0 + extent) // BLOCK_M) * BLOCK_M, q_int_lo)
        # Tighten q_int_hi so first[q_int_hi - 1] <= k0 (monotonicity of first[] guarantees every q in
        # [q_int_lo, q_int_hi) satisfies first[q] <= k0 <= k <= q and q - k < extent, even across packed docs).
        while (q_int_hi > q_int_lo) & (
            tl.load(first_base + tl.maximum(q_int_hi - 1, 0), mask=q_int_hi > q_int_lo, other=0) > k0
        ):
            q_int_hi -= BLOCK_M
    if USE_TMA:
        q_desc = tl.make_tensor_descriptor(
            q_ptr + b * stride_qb,
            shape=[heads * seq_len, HEAD_DIM_PADDED],
            strides=[stride_ql, 1],
            block_shape=[BLOCK_M, HEAD_DIM_PADDED],
        )
        do_desc = tl.make_tensor_descriptor(
            do_ptr + b * stride_dob,
            shape=[heads * seq_len, HEAD_DIM_PADDED],
            strides=[stride_dol, 1],
            block_shape=[BLOCK_M, HEAD_DIM_PADDED],
        )

    for g in range(g_start, g_end):
        h = kv_h * group_size + g
        q_base = q_ptr + b * stride_qb + h * stride_qh
        do_base = do_ptr + b * stride_dob + h * stride_doh
        bias_col_base = bias_ptr + b * stride_bb + h * stride_bh - offs_n_i64
        lse_base = b * stride_lb + h * seq_len
        delta_base = b * stride_db_s + h * seq_len
        if USE_TMA:
            row_base = (h * seq_len).to(tl.int32)

        # Near Q blocks: without padding and under EVEN_L, peel the unmasked interior into a branch-free tl.range loop
        # and visit both left/right boundaries in one masked while loop (skipping interior).
        if PEEL_NEAR:
            for q_i in tl.range(q_int_lo, q_int_hi, BLOCK_M, warp_specialize=WARP_SPECIALIZE):
                offs_m = q_i + tl.arange(0, BLOCK_M)
                if USE_TMA:
                    q = q_desc.load([row_base + q_i, 0])
                    do = do_desc.load([row_base + q_i, 0])
                else:
                    q_off = offs_m[:, None].to(tl.int64) * stride_ql + offs_d[None, :]
                    do_off = (
                        q_off if SAME_QDO_STRIDE else (offs_m[:, None].to(tl.int64) * stride_dol + offs_d[None, :])
                    )
                    if EVEN_D:
                        q = tl.load(q_base + q_off)
                        do = tl.load(do_base + do_off)
                    else:
                        q = tl.load(q_base + q_off, mask=d_in[None, :], other=0.0)
                        do = tl.load(do_base + do_off, mask=d_in[None, :], other=0.0)
                lse_log2 = tl.load(lse_ptr + lse_base + offs_m)
                if COMPUTE_DK:
                    delta = tl.load(delta_ptr + delta_base + offs_m)
                bias = tl.load(bias_col_base + offs_m[:, None].to(tl.int64) * stride_bq_p1)

                qk = tl.dot(q, k_t if TRANSPOSE_DKV else tl.trans(k), input_precision=INPUT_PRECISION)
                if COMPUTE_DK:
                    dp = tl.dot(do, v_t if TRANSPOSE_DKV else tl.trans(v), input_precision=INPUT_PRECISION)
                p = tl.math.exp2(qk * scale_log2 + (bias.to(tl.float32) * _RCP_LN2 - lse_log2[:, None]))
                if COMPUTE_DV:
                    p_cast = p.to(do.dtype)
                if COMPUTE_DK:
                    ds_cast = (p * (dp - delta[:, None])).to(q.dtype)
                if COMPUTE_DV:
                    if TRANSPOSE_DKV:
                        dv = tl.dot(tl.trans(do), p_cast, acc=dv, input_precision=INPUT_PRECISION)
                    else:
                        dv = tl.dot(tl.trans(p_cast), do, acc=dv, input_precision=INPUT_PRECISION)
                if COMPUTE_DK:
                    if TRANSPOSE_DKV:
                        dk = tl.dot(tl.trans(q), ds_cast, acc=dk, input_precision=INPUT_PRECISION)
                    else:
                        dk = tl.dot(tl.trans(ds_cast), q, acc=dk, input_precision=INPUT_PRECISION)

            q0 = q_start
            if q0 == q_int_lo:
                q0 = q_int_hi
            while q0 < near_q_end:
                offs_m = q0 + tl.arange(0, BLOCK_M)
                if USE_TMA:
                    q = q_desc.load([row_base + q0, 0])
                    do = do_desc.load([row_base + q0, 0])
                else:
                    q_off = offs_m[:, None].to(tl.int64) * stride_ql + offs_d[None, :]
                    do_off = (
                        q_off if SAME_QDO_STRIDE else (offs_m[:, None].to(tl.int64) * stride_dol + offs_d[None, :])
                    )
                    if EVEN_D:
                        q = tl.load(q_base + q_off)
                        do = tl.load(do_base + do_off)
                    else:
                        q = tl.load(q_base + q_off, mask=d_in[None, :], other=0.0)
                        do = tl.load(do_base + do_off, mask=d_in[None, :], other=0.0)
                lse_log2 = tl.load(lse_ptr + lse_base + offs_m)
                first_q = tl.load(first_base + offs_m)
                if COMPUTE_DK:
                    delta = tl.load(delta_ptr + delta_base + offs_m)
                dist = offs_m[:, None] - offs_n[None, :]
                valid_pair = (dist >= 0) & (offs_n[None, :] >= first_q[:, None])
                bias_mask = (valid_pair & (dist < extent)) if HAS_FAR else valid_pair
                bias = tl.load(bias_col_base + offs_m[:, None].to(tl.int64) * stride_bq_p1, mask=bias_mask, other=0.0)
                qk = tl.dot(q, k_t if TRANSPOSE_DKV else tl.trans(k), input_precision=INPUT_PRECISION)
                if COMPUTE_DK:
                    dp = tl.dot(do, v_t if TRANSPOSE_DKV else tl.trans(v), input_precision=INPUT_PRECISION)
                s_shifted = qk * scale_log2 + (bias.to(tl.float32) * _RCP_LN2 - lse_log2[:, None])
                p = tl.math.exp2(tl.where(valid_pair, s_shifted, float("-inf")))
                if COMPUTE_DV:
                    p_cast = p.to(do.dtype)
                if COMPUTE_DK:
                    ds_cast = (p * (dp - delta[:, None])).to(q.dtype)
                if COMPUTE_DV:
                    if TRANSPOSE_DKV:
                        dv = tl.dot(tl.trans(do), p_cast, acc=dv, input_precision=INPUT_PRECISION)
                    else:
                        dv = tl.dot(tl.trans(p_cast), do, acc=dv, input_precision=INPUT_PRECISION)
                if COMPUTE_DK:
                    if TRANSPOSE_DKV:
                        dk = tl.dot(tl.trans(q), ds_cast, acc=dk, input_precision=INPUT_PRECISION)
                    else:
                        dk = tl.dot(tl.trans(ds_cast), q, acc=dk, input_precision=INPUT_PRECISION)
                q0 += BLOCK_M
                if q0 == q_int_lo:
                    q0 = q_int_hi
        else:
            q0 = q_start
            while q0 < near_q_end:
                offs_m = q0 + tl.arange(0, BLOCK_M)
                if USE_TMA:
                    q = q_desc.load([row_base + q0, 0])
                    do = do_desc.load([row_base + q0, 0])
                else:
                    q_off = offs_m[:, None].to(tl.int64) * stride_ql + offs_d[None, :]
                    do_off = (
                        q_off if SAME_QDO_STRIDE else (offs_m[:, None].to(tl.int64) * stride_dol + offs_d[None, :])
                    )
                    if EVEN_L and EVEN_D:
                        q = tl.load(q_base + q_off)
                        do = tl.load(do_base + do_off)
                    elif EVEN_L:
                        q = tl.load(q_base + q_off, mask=d_in[None, :], other=0.0)
                        do = tl.load(do_base + do_off, mask=d_in[None, :], other=0.0)
                    else:
                        q_in = offs_m < seq_len
                        if EVEN_D:
                            q = tl.load(q_base + q_off, mask=q_in[:, None], other=0.0)
                            do = tl.load(do_base + do_off, mask=q_in[:, None], other=0.0)
                        else:
                            q = tl.load(q_base + q_off, mask=q_in[:, None] & d_in[None, :], other=0.0)
                            do = tl.load(do_base + do_off, mask=q_in[:, None] & d_in[None, :], other=0.0)

                if EVEN_L:
                    lse_log2 = tl.load(lse_ptr + lse_base + offs_m)
                    first_q = tl.load(first_base + offs_m)
                    if COMPUTE_DK:
                        delta = tl.load(delta_ptr + delta_base + offs_m)
                else:
                    lse_log2 = tl.load(lse_ptr + lse_base + offs_m, mask=q_in, other=0.0)
                    first_q = tl.load(first_base + offs_m, mask=q_in, other=seq_len)
                    if COMPUTE_DK:
                        delta = tl.load(delta_ptr + delta_base + offs_m, mask=q_in, other=0.0)

                if HAS_FAR:
                    dist = offs_m[:, None] - offs_n[None, :]
                    causal = dist >= 0
                else:
                    causal = offs_m[:, None] >= offs_n[None, :]
                if EVEN_L and not HAS_PAD_MASK:
                    valid_pair = causal & (offs_n[None, :] >= first_q[:, None])
                elif EVEN_L:
                    valid_pair = k_active[None, :] & causal & (offs_n[None, :] >= first_q[:, None])
                else:
                    valid_pair = q_in[:, None] & k_active[None, :] & causal & (offs_n[None, :] >= first_q[:, None])

                # Issue bias load in input dtype BEFORE qk WGMMA to hide HBM latency behind q/do arrival and qk math.
                bias_mask = (valid_pair & (dist < extent)) if HAS_FAR else valid_pair
                bias_ptrs = bias_col_base + offs_m[:, None].to(tl.int64) * stride_bq_p1
                bias = tl.load(bias_ptrs, mask=bias_mask, other=0.0)

                qk = tl.dot(q, k_t if TRANSPOSE_DKV else tl.trans(k), input_precision=INPUT_PRECISION)
                if COMPUTE_DK:
                    dp = tl.dot(do, v_t if TRANSPOSE_DKV else tl.trans(v), input_precision=INPUT_PRECISION)
                s_shifted = qk * scale_log2 + (bias.to(tl.float32) * _RCP_LN2 - lse_log2[:, None])
                p = tl.math.exp2(tl.where(valid_pair, s_shifted, float("-inf")))
                if COMPUTE_DV:
                    p_cast = p.to(do.dtype)
                if COMPUTE_DK:
                    ds_cast = (p * (dp - delta[:, None])).to(q.dtype)
                if COMPUTE_DV:
                    if TRANSPOSE_DKV:
                        dv = tl.dot(tl.trans(do), p_cast, acc=dv, input_precision=INPUT_PRECISION)
                    else:
                        dv = tl.dot(tl.trans(p_cast), do, acc=dv, input_precision=INPUT_PRECISION)
                if COMPUTE_DK:
                    if TRANSPOSE_DKV:
                        dk = tl.dot(tl.trans(q), ds_cast, acc=dk, input_precision=INPUT_PRECISION)
                    else:
                        dk = tl.dot(tl.trans(ds_cast), q, acc=dk, input_precision=INPUT_PRECISION)
                q0 += BLOCK_M

        # Far Q blocks: q - k >= extent and strictly causal, so no position bias is read.
        if HAS_FAR:
            if (not HAS_PAD_MASK) and fast_far_block:
                # Every q < q_end satisfies first[q] <= first[q_end - 1] <= k0 <= offs_n, and every q >= q_end
                # satisfies first[q] >= min(k0 + BLOCK_N, seq_len) > offs_n: peel full tiles so the inner loop has no
                # branch or tl.where mask, then handle the single partial tail block after the loop.
                q_full_end = q_end - BLOCK_M
                for q_i in tl.range(q0, q_full_end + 1, BLOCK_M, warp_specialize=WARP_SPECIALIZE):
                    offs_m = q_i + tl.arange(0, BLOCK_M)
                    if USE_TMA:
                        q = q_desc.load([row_base + q_i, 0])
                        do = do_desc.load([row_base + q_i, 0])
                    else:
                        q_off = offs_m[:, None].to(tl.int64) * stride_ql + offs_d[None, :]
                        do_off = (
                            q_off if SAME_QDO_STRIDE else (offs_m[:, None].to(tl.int64) * stride_dol + offs_d[None, :])
                        )
                        if EVEN_D:
                            q = tl.load(q_base + q_off)
                            do = tl.load(do_base + do_off)
                        else:
                            q = tl.load(q_base + q_off, mask=d_in[None, :], other=0.0)
                            do = tl.load(do_base + do_off, mask=d_in[None, :], other=0.0)

                    lse_log2 = tl.load(lse_ptr + lse_base + offs_m)
                    if COMPUTE_DK:
                        delta = tl.load(delta_ptr + delta_base + offs_m)

                    qk = tl.dot(q, k_t if TRANSPOSE_DKV else tl.trans(k), input_precision=INPUT_PRECISION)
                    if COMPUTE_DK:
                        dp = tl.dot(do, v_t if TRANSPOSE_DKV else tl.trans(v), input_precision=INPUT_PRECISION)
                    p = tl.math.exp2(qk * scale_log2 - lse_log2[:, None])
                    if COMPUTE_DV:
                        p_cast = p.to(do.dtype)
                    if COMPUTE_DK:
                        ds_cast = (p * (dp - delta[:, None])).to(q.dtype)
                    if COMPUTE_DV:
                        if TRANSPOSE_DKV:
                            dv = tl.dot(tl.trans(do), p_cast, acc=dv, input_precision=INPUT_PRECISION)
                        else:
                            dv = tl.dot(tl.trans(p_cast), do, acc=dv, input_precision=INPUT_PRECISION)
                    if COMPUTE_DK:
                        if TRANSPOSE_DKV:
                            dk = tl.dot(tl.trans(q), ds_cast, acc=dk, input_precision=INPUT_PRECISION)
                        else:
                            dk = tl.dot(tl.trans(ds_cast), q, acc=dk, input_precision=INPUT_PRECISION)
                if q0 <= q_full_end:
                    q0 = q0 + ((q_full_end - q0) // BLOCK_M + 1) * BLOCK_M
                if q0 < q_end:
                    offs_m = q0 + tl.arange(0, BLOCK_M)
                    if USE_TMA:
                        q = q_desc.load([row_base + q0, 0])
                        do = do_desc.load([row_base + q0, 0])
                    else:
                        q_off = offs_m[:, None].to(tl.int64) * stride_ql + offs_d[None, :]
                        do_off = (
                            q_off if SAME_QDO_STRIDE else (offs_m[:, None].to(tl.int64) * stride_dol + offs_d[None, :])
                        )
                        if EVEN_L and EVEN_D:
                            q = tl.load(q_base + q_off)
                            do = tl.load(do_base + do_off)
                        elif EVEN_L:
                            q = tl.load(q_base + q_off, mask=d_in[None, :], other=0.0)
                            do = tl.load(do_base + do_off, mask=d_in[None, :], other=0.0)
                        else:
                            q_in = offs_m < seq_len
                            if EVEN_D:
                                q = tl.load(q_base + q_off, mask=q_in[:, None], other=0.0)
                                do = tl.load(do_base + do_off, mask=q_in[:, None], other=0.0)
                            else:
                                q = tl.load(q_base + q_off, mask=q_in[:, None] & d_in[None, :], other=0.0)
                                do = tl.load(do_base + do_off, mask=q_in[:, None] & d_in[None, :], other=0.0)

                    if EVEN_L:
                        lse_log2 = tl.load(lse_ptr + lse_base + offs_m)
                        if COMPUTE_DK:
                            delta = tl.load(delta_ptr + delta_base + offs_m)
                    else:
                        lse_log2 = tl.load(lse_ptr + lse_base + offs_m, mask=q_in, other=0.0)
                        if COMPUTE_DK:
                            delta = tl.load(delta_ptr + delta_base + offs_m, mask=q_in, other=0.0)

                    qk = tl.dot(q, k_t if TRANSPOSE_DKV else tl.trans(k), input_precision=INPUT_PRECISION)
                    if COMPUTE_DK:
                        dp = tl.dot(do, v_t if TRANSPOSE_DKV else tl.trans(v), input_precision=INPUT_PRECISION)
                    p = tl.math.exp2(
                        tl.where(offs_m[:, None] < q_end, qk * scale_log2 - lse_log2[:, None], float("-inf"))
                    )
                    if COMPUTE_DV:
                        p_cast = p.to(do.dtype)
                    if COMPUTE_DK:
                        ds_cast = (p * (dp - delta[:, None])).to(q.dtype)
                    if COMPUTE_DV:
                        if TRANSPOSE_DKV:
                            dv = tl.dot(tl.trans(do), p_cast, acc=dv, input_precision=INPUT_PRECISION)
                        else:
                            dv = tl.dot(tl.trans(p_cast), do, acc=dv, input_precision=INPUT_PRECISION)
                    if COMPUTE_DK:
                        if TRANSPOSE_DKV:
                            dk = tl.dot(tl.trans(q), ds_cast, acc=dk, input_precision=INPUT_PRECISION)
                        else:
                            dk = tl.dot(tl.trans(ds_cast), q, acc=dk, input_precision=INPUT_PRECISION)
            else:
                while q0 < q_end:
                    offs_m = q0 + tl.arange(0, BLOCK_M)
                    if USE_TMA:
                        q = q_desc.load([row_base + q0, 0])
                        do = do_desc.load([row_base + q0, 0])
                    else:
                        q_off = offs_m[:, None].to(tl.int64) * stride_ql + offs_d[None, :]
                        do_off = (
                            q_off if SAME_QDO_STRIDE else (offs_m[:, None].to(tl.int64) * stride_dol + offs_d[None, :])
                        )
                        if EVEN_L and EVEN_D:
                            q = tl.load(q_base + q_off)
                            do = tl.load(do_base + do_off)
                        elif EVEN_L:
                            q = tl.load(q_base + q_off, mask=d_in[None, :], other=0.0)
                            do = tl.load(do_base + do_off, mask=d_in[None, :], other=0.0)
                        else:
                            q_in = offs_m < seq_len
                            if EVEN_D:
                                q = tl.load(q_base + q_off, mask=q_in[:, None], other=0.0)
                                do = tl.load(do_base + do_off, mask=q_in[:, None], other=0.0)
                            else:
                                q = tl.load(q_base + q_off, mask=q_in[:, None] & d_in[None, :], other=0.0)
                                do = tl.load(do_base + do_off, mask=q_in[:, None] & d_in[None, :], other=0.0)

                    if EVEN_L:
                        lse_log2 = tl.load(lse_ptr + lse_base + offs_m)
                        first_q = tl.load(first_base + offs_m)
                        if COMPUTE_DK:
                            delta = tl.load(delta_ptr + delta_base + offs_m)
                        if HAS_PAD_MASK:
                            valid_pair = k_active[None, :] & (offs_n[None, :] >= first_q[:, None])
                        else:
                            valid_pair = offs_n[None, :] >= first_q[:, None]
                    else:
                        lse_log2 = tl.load(lse_ptr + lse_base + offs_m, mask=q_in, other=0.0)
                        first_q = tl.load(first_base + offs_m, mask=q_in, other=seq_len)
                        if COMPUTE_DK:
                            delta = tl.load(delta_ptr + delta_base + offs_m, mask=q_in, other=0.0)
                        valid_pair = q_in[:, None] & k_active[None, :] & (offs_n[None, :] >= first_q[:, None])

                    qk = tl.dot(q, k_t if TRANSPOSE_DKV else tl.trans(k), input_precision=INPUT_PRECISION)
                    if COMPUTE_DK:
                        dp = tl.dot(do, v_t if TRANSPOSE_DKV else tl.trans(v), input_precision=INPUT_PRECISION)
                    p = tl.math.exp2(tl.where(valid_pair, qk * scale_log2 - lse_log2[:, None], float("-inf")))
                    if COMPUTE_DV:
                        p_cast = p.to(do.dtype)
                    if COMPUTE_DK:
                        ds_cast = (p * (dp - delta[:, None])).to(q.dtype)
                    if COMPUTE_DV:
                        if TRANSPOSE_DKV:
                            dv = tl.dot(tl.trans(do), p_cast, acc=dv, input_precision=INPUT_PRECISION)
                        else:
                            dv = tl.dot(tl.trans(p_cast), do, acc=dv, input_precision=INPUT_PRECISION)
                    if COMPUTE_DK:
                        if TRANSPOSE_DKV:
                            dk = tl.dot(tl.trans(q), ds_cast, acc=dk, input_precision=INPUT_PRECISION)
                        else:
                            dk = tl.dot(tl.trans(ds_cast), q, acc=dk, input_precision=INPUT_PRECISION)
                    q0 += BLOCK_M

    if COMPUTE_DK:
        dk_out = (dk * scaling).to(dk_ptr.dtype.element_ty)
        if TRANSPOSE_DKV:
            dk_out = tl.trans(dk_out)
        dk_ptrs = (
            dk_ptr
            + sg * stride_dks
            + b * stride_dkb
            + kv_h * stride_dkh
            + offs_n[:, None].to(tl.int64) * stride_dkl
            + offs_d[None, :]
        )
        if EVEN_L and EVEN_D:
            tl.store(dk_ptrs, dk_out)
        elif EVEN_L:
            tl.store(dk_ptrs, dk_out, mask=d_in[None, :])
        elif EVEN_D:
            tl.store(dk_ptrs, dk_out, mask=k_in[:, None])
        else:
            tl.store(dk_ptrs, dk_out, mask=k_in[:, None] & d_in[None, :])
    if COMPUTE_DV:
        dv_out = dv.to(dv_ptr.dtype.element_ty)
        if TRANSPOSE_DKV:
            dv_out = tl.trans(dv_out)
        dv_ptrs = (
            dv_ptr
            + sg * stride_dvs
            + b * stride_dvb
            + kv_h * stride_dvh
            + offs_n[:, None].to(tl.int64) * stride_dvl
            + offs_d[None, :]
        )
        if EVEN_L and EVEN_D:
            tl.store(dv_ptrs, dv_out)
        elif EVEN_L:
            tl.store(dv_ptrs, dv_out, mask=d_in[None, :])
        elif EVEN_D:
            tl.store(dv_ptrs, dv_out, mask=k_in[:, None])
        else:
            tl.store(dv_ptrs, dv_out, mask=k_in[:, None] & d_in[None, :])


@triton.jit(
    do_not_specialize=[
        "split_g",
        "kv_heads",
        "seq_len",
        "head_dim",
        "stride_dks",
        "stride_dkb",
        "stride_dkh",
        "stride_dkl",
        "stride_dvs",
        "stride_dvb",
        "stride_dvh",
        "stride_dvl",
        "stride_okb",
        "stride_okh",
        "stride_okl",
        "stride_ovb",
        "stride_ovh",
        "stride_ovl",
    ]
)
def _sum_split_g_cast_kernel(
    dk_buf_ptr,
    dv_buf_ptr,
    out_k_ptr,
    out_v_ptr,
    split_g,
    kv_heads,
    seq_len,
    head_dim,
    stride_dks,
    stride_dkb,
    stride_dkh,
    stride_dkl,
    stride_dvs,
    stride_dvb,
    stride_dvh,
    stride_dvl,
    stride_okb,
    stride_okh,
    stride_okl,
    stride_ovb,
    stride_ovh,
    stride_ovl,
    COMPUTE_DK: tl.constexpr,
    COMPUTE_DV: tl.constexpr,
    EVEN_D: tl.constexpr,
    EVEN_L: tl.constexpr,
    BLOCK_L: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
):
    """Fuse ``grad_k.copy_(dk_buf.sum(0))`` and ``grad_v.copy_(dv_buf.sum(0))`` into one cast-and-store pass."""
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_l = tl.program_id(1)
    h = pid_bh % kv_heads
    b = pid_bh // kv_heads
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    offs_d = tl.arange(0, HEAD_DIM_PADDED)
    if not EVEN_L:
        l_in = offs_l < seq_len
    if not EVEN_D:
        d_in = offs_d < head_dim
    if not (EVEN_L and EVEN_D):
        if EVEN_L:
            mask = d_in[None, :]
        elif EVEN_D:
            mask = l_in[:, None]
        else:
            mask = l_in[:, None] & d_in[None, :]

    if COMPUTE_DK:
        base = dk_buf_ptr + b * stride_dkb + h * stride_dkh
        row_off = offs_l[:, None].to(tl.int64) * stride_dkl
        step_s = tl.full((), 1, dtype=tl.int64) * stride_dks
        acc = tl.zeros([BLOCK_L, HEAD_DIM_PADDED], dtype=tl.float32)
        for s in range(split_g):
            ptrs = base + s * step_s + row_off + offs_d[None, :]
            if EVEN_L and EVEN_D:
                acc += tl.load(ptrs, eviction_policy="evict_first")
            else:
                acc += tl.load(ptrs, mask=mask, other=0.0, eviction_policy="evict_first")
        out_ptrs = (
            out_k_ptr + b * stride_okb + h * stride_okh + offs_l[:, None].to(tl.int64) * stride_okl + offs_d[None, :]
        )
        if EVEN_L and EVEN_D:
            tl.store(out_ptrs, acc.to(out_k_ptr.dtype.element_ty))
        else:
            tl.store(out_ptrs, acc.to(out_k_ptr.dtype.element_ty), mask=mask)

    if COMPUTE_DV:
        base = dv_buf_ptr + b * stride_dvb + h * stride_dvh
        row_off = offs_l[:, None].to(tl.int64) * stride_dvl
        step_s = tl.full((), 1, dtype=tl.int64) * stride_dvs
        acc = tl.zeros([BLOCK_L, HEAD_DIM_PADDED], dtype=tl.float32)
        for s in range(split_g):
            ptrs = base + s * step_s + row_off + offs_d[None, :]
            if EVEN_L and EVEN_D:
                acc += tl.load(ptrs, eviction_policy="evict_first")
            else:
                acc += tl.load(ptrs, mask=mask, other=0.0, eviction_policy="evict_first")
        out_ptrs = (
            out_v_ptr + b * stride_ovb + h * stride_ovh + offs_l[:, None].to(tl.int64) * stride_ovl + offs_d[None, :]
        )
        if EVEN_L and EVEN_D:
            tl.store(out_ptrs, acc.to(out_v_ptr.dtype.element_ty))
        else:
            tl.store(out_ptrs, acc.to(out_v_ptr.dtype.element_ty), mask=mask)


def _launch_fwd_chunk(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks_3d: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    out: torch.Tensor,
    lse_log2: torch.Tensor | None,
    scaling: float,
    head_dim_padded: int,
    even_d: bool,
    input_precision: str,
    gate: torch.Tensor | None = None,
    has_far: bool = True,
    use_wide_far: bool = False,
) -> None:
    batch, heads, seq_len, head_dim = query.shape
    kv_heads = key.shape[1]
    group_size = heads // kv_heads
    extent = position_bias.shape[-1]
    fwd_bm, fwd_bn, fwd_bn_far, fwd_warps, fwd_stages = _resolve_fwd_config(query.dtype, head_dim_padded, use_wide_far)
    even_l = seq_len % fwd_bm == 0
    g_buf = gate if gate is not None else out
    lse_buf = lse_log2 if lse_log2 is not None else out
    valid_buf = valid if valid is not None else first
    gx = batch * heads
    gy = triton.cdiv(seq_len, fwd_bm)
    sq0, sq1, sq2, _ = query.stride()
    sk0, sk1, sk2, _ = key.stride()
    sv0, sv1, sv2, _ = value.stride()
    sb0, sb1, sb2, _ = position_bias.stride()
    ss0, ss1, ss2 = sinks_3d.stride()
    sg0, sg2, sg1, _ = g_buf.stride()
    so0, so2, so1, _ = out.stride()
    sl0 = lse_buf.stride(0) if lse_log2 is not None else 0
    spec_strides_or = (
        sq0 | sq1 | sq2 | sk0 | sk1 | sk2 | sv0 | sv1 | sv2 | sb0 | sb1 | sb2 | sg0 | sg1 | sg2 | so0 | so1 | so2
    )
    all_int_or = spec_strides_or | heads | group_size | seq_len | head_dim | extent | ss0 | ss1 | ss2 | sl0
    dev_idx = query.device.index if query.device.type == "cuda" else -1
    align_or = (
        (
            query.data_ptr()
            | key.data_ptr()
            | value.data_ptr()
            | position_bias.data_ptr()
            | g_buf.data_ptr()
            | first.data_ptr()
            | valid_buf.data_ptr()
            | out.data_ptr()
            | lse_buf.data_ptr()
            | spec_strides_or
        )
        & 15
    ) | (all_int_or >> 31)
    use_tma, warp_spec = _resolve_tma_flags(
        dev_idx,
        query.dtype,
        head_dim_padded,
        even_d,
        even_l,
        seq_len,
        max(fwd_bm, fwd_bn, fwd_bn_far),
        align_or,
        min(key.numel(), value.numel()) * query.element_size(),
        key.stride(-1) == 1 and value.stride(-1) == 1 and sk2 >= head_dim and sv2 >= head_dim,
    )
    same_kv_stride = (not use_tma) and (sk2 == sv2)
    cache_key = (
        _inkling2_attn_fwd_kernel,
        dev_idx,
        query.dtype,
        key.dtype,
        value.dtype,
        position_bias.dtype,
        sinks_3d.dtype,
        g_buf.dtype,
        first.dtype,
        valid_buf.dtype,
        out.dtype,
        lse_buf.dtype,
        valid is not None,
        gate is not None,
        has_far,
        lse_log2 is not None,
        even_d,
        even_l,
        input_precision,
        fwd_bm,
        fwd_bn,
        fwd_bn_far,
        head_dim_padded,
        use_tma,
        warp_spec,
        same_kv_stride,
        fwd_warps,
        fwd_stages,
    )
    runtime_args = (
        query,
        key,
        value,
        position_bias,
        sinks_3d,
        g_buf,
        first,
        valid_buf,
        out,
        lse_buf,
        heads,
        group_size,
        seq_len,
        head_dim,
        extent,
        float(scaling),
        sq0,
        sq1,
        sq2,
        sk0,
        sk1,
        sk2,
        sv0,
        sv1,
        sv2,
        sb0,
        sb1,
        sb2,
        ss0,
        ss1,
        ss2,
        sg0,
        sg1,
        sg2,
        so0,
        so1,
        so2,
        sl0,
    )
    if not try_direct_launch(_inkling2_attn_fwd_kernel, gx, gy, 1, cache_key, dev_idx, align_or, runtime_args):
        launch_triton_kernel(
            _inkling2_attn_fwd_kernel,
            (gx, gy),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "HAS_PAD_MASK": valid is not None,
                "HAS_GATE": gate is not None,
                "HAS_FAR": has_far,
                "SAVE_LSE": lse_log2 is not None,
                "EVEN_D": even_d,
                "EVEN_L": even_l,
                "INPUT_PRECISION": input_precision,
                "BLOCK_M": fwd_bm,
                "BLOCK_N": fwd_bn,
                "BLOCK_N_FAR": fwd_bn_far,
                "HEAD_DIM_PADDED": head_dim_padded,
                "USE_TMA": use_tma,
                "WARP_SPECIALIZE": warp_spec,
                "SAME_KV_STRIDE": same_kv_stride,
                "num_warps": fwd_warps,
                "num_stages": fwd_stages,
            },
        )


def _launch_bwd_preprocess_chunk(
    out: torch.Tensor,
    grad_out: torch.Tensor,
    lse_log2: torch.Tensor,
    sinks_3d: torch.Tensor,
    delta: torch.Tensor,
    grad_sinks: torch.Tensor | None,
    head_dim_padded: int,
    even_d: bool,
    gate: torch.Tensor | None = None,
    grad_attn_out: torch.Tensor | None = None,
    grad_gate: torch.Tensor | None = None,
) -> None:
    batch, seq_len, heads, head_dim = out.shape
    prep_bm, prep_warps = _resolve_bwd_preprocess_config(head_dim_padded)
    even_l = seq_len % prep_bm == 0
    gx = batch * heads
    gy = triton.cdiv(seq_len, prep_bm)
    ds_buf = grad_sinks if grad_sinks is not None else sinks_3d
    g_buf = gate if gate is not None else out
    da_buf = grad_attn_out if grad_attn_out is not None else grad_out
    in_place_dgate = gate is not None and grad_gate is not None and gate.data_ptr() == grad_gate.data_ptr()
    dg_buf = out if (grad_gate is None or in_place_dgate) else grad_gate
    so0, so2, so1, _ = out.stride()
    sdo0, sdo2, sdo1, _ = grad_out.stride()
    sg0, sg2, sg1, _ = g_buf.stride()
    ss0, ss1, ss2 = sinks_3d.stride()
    sds0, sds1, sds2 = ds_buf.stride()
    sda0, sda2, sda1, _ = da_buf.stride()
    sdg0, sdg2, sdg1, _ = dg_buf.stride()
    sl0, sd0 = lse_log2.stride(0), delta.stride(0)
    spec_strides_or = so0 | so1 | so2 | sdo0 | sdo1 | sdo2 | sg0 | sg1 | sg2 | sda0 | sda1 | sda2 | sdg0 | sdg1 | sdg2
    all_int_or = spec_strides_or | heads | seq_len | head_dim | ss0 | ss1 | ss2 | sds0 | sds1 | sds2 | sl0 | sd0
    dev_idx = out.device.index if out.device.type == "cuda" else -1
    align_or = (
        (
            out.data_ptr()
            | grad_out.data_ptr()
            | g_buf.data_ptr()
            | lse_log2.data_ptr()
            | delta.data_ptr()
            | da_buf.data_ptr()
            | dg_buf.data_ptr()
            | spec_strides_or
        )
        & 15
    ) | (all_int_or >> 31)
    cache_key = (
        _inkling2_attn_bwd_preprocess_kernel,
        dev_idx,
        out.dtype,
        grad_out.dtype,
        g_buf.dtype,
        lse_log2.dtype,
        sinks_3d.dtype,
        delta.dtype,
        ds_buf.dtype,
        da_buf.dtype,
        dg_buf.dtype,
        grad_sinks is not None,
        gate is not None,
        grad_attn_out is not None,
        grad_gate is not None,
        in_place_dgate,
        even_d,
        even_l,
        prep_bm,
        head_dim_padded,
        prep_warps,
    )
    runtime_args = (
        out,
        grad_out,
        g_buf,
        lse_log2,
        sinks_3d,
        delta,
        ds_buf,
        da_buf,
        dg_buf,
        heads,
        seq_len,
        head_dim,
        so0,
        so1,
        so2,
        sdo0,
        sdo1,
        sdo2,
        sg0,
        sg1,
        sg2,
        ss0,
        ss1,
        ss2,
        sds0,
        sds1,
        sds2,
        sda0,
        sda1,
        sda2,
        sdg0,
        sdg1,
        sdg2,
        sl0,
        sd0,
    )
    if not try_direct_launch(
        _inkling2_attn_bwd_preprocess_kernel, gx, gy, 1, cache_key, dev_idx, align_or, runtime_args
    ):
        launch_triton_kernel(
            _inkling2_attn_bwd_preprocess_kernel,
            (gx, gy),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "COMPUTE_DSINK": grad_sinks is not None,
                "HAS_GATE": gate is not None,
                "COMPUTE_DA": grad_attn_out is not None,
                "COMPUTE_DGATE": grad_gate is not None,
                "IN_PLACE_DGATE": in_place_dgate,
                "EVEN_D": even_d,
                "EVEN_L": even_l,
                "BLOCK_M": prep_bm,
                "HEAD_DIM_PADDED": head_dim_padded,
                "num_warps": prep_warps,
            },
        )


def _launch_bwd_dq_chunk(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    grad_out: torch.Tensor,
    lse_log2: torch.Tensor,
    delta: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    grad_q: torch.Tensor | None,
    grad_bias: torch.Tensor | None,
    scaling: float,
    head_dim_padded: int,
    even_d: bool,
    input_precision: str,
    has_far: bool = True,
    use_wide_far: bool = False,
) -> None:
    batch, heads, seq_len, head_dim = query.shape
    kv_heads = key.shape[1]
    group_size = heads // kv_heads
    extent = position_bias.shape[-1]
    dq_bm, dq_bn, dq_bn_far, dq_warps, dq_stages = _resolve_bwd_dq_config(query.dtype, head_dim_padded, use_wide_far)
    even_l = seq_len % dq_bm == 0
    dq_buf = grad_q if grad_q is not None else query
    db_buf = grad_bias if grad_bias is not None else position_bias
    in_place_dbias = (
        grad_bias is not None
        and grad_bias.data_ptr() == position_bias.data_ptr()
        and grad_bias.dtype == position_bias.dtype
        and grad_bias.stride() == position_bias.stride()
    )
    valid_buf = valid if valid is not None else first
    gx = batch * heads
    gy = triton.cdiv(seq_len, dq_bm)
    sq0, sq1, sq2, _ = query.stride()
    sk0, sk1, sk2, _ = key.stride()
    sv0, sv1, sv2, _ = value.stride()
    sb0, sb1, sb2, _ = position_bias.stride()
    sdo0, sdo2, sdo1, _ = grad_out.stride()
    sl0, sd0 = lse_log2.stride(0), delta.stride(0)
    sdq0, sdq1, sdq2, _ = dq_buf.stride()
    sdb0, sdb1, sdb2, _ = db_buf.stride()
    spec_strides_or = (
        sq0
        | sq1
        | sq2
        | sk0
        | sk1
        | sk2
        | sv0
        | sv1
        | sv2
        | sb0
        | sb1
        | sb2
        | sdo0
        | sdo1
        | sdo2
        | sdq0
        | sdq1
        | sdq2
        | sdb0
        | sdb1
        | sdb2
    )
    all_int_or = spec_strides_or | heads | group_size | seq_len | head_dim | extent | sl0 | sd0
    dev_idx = query.device.index if query.device.type == "cuda" else -1
    align_or = (
        (
            query.data_ptr()
            | key.data_ptr()
            | value.data_ptr()
            | position_bias.data_ptr()
            | grad_out.data_ptr()
            | lse_log2.data_ptr()
            | delta.data_ptr()
            | first.data_ptr()
            | valid_buf.data_ptr()
            | dq_buf.data_ptr()
            | db_buf.data_ptr()
            | spec_strides_or
        )
        & 15
    ) | (all_int_or >> 31)
    use_tma, warp_spec = _resolve_tma_flags(
        dev_idx,
        query.dtype,
        head_dim_padded,
        even_d,
        even_l,
        seq_len,
        max(dq_bm, dq_bn, dq_bn_far),
        align_or,
        min(key.numel(), value.numel()) * query.element_size(),
        key.stride(-1) == 1 and value.stride(-1) == 1 and sk2 >= head_dim and sv2 >= head_dim,
    )
    same_kv_stride = (not use_tma) and (sk2 == sv2)
    cache_key = (
        _inkling2_attn_bwd_dq_dbias_kernel,
        dev_idx,
        query.dtype,
        key.dtype,
        value.dtype,
        position_bias.dtype,
        grad_out.dtype,
        lse_log2.dtype,
        delta.dtype,
        first.dtype,
        valid_buf.dtype,
        dq_buf.dtype,
        db_buf.dtype,
        valid is not None,
        has_far,
        grad_q is not None,
        grad_bias is not None,
        in_place_dbias,
        even_d,
        even_l,
        input_precision,
        dq_bm,
        dq_bn,
        dq_bn_far,
        head_dim_padded,
        use_tma,
        warp_spec,
        same_kv_stride,
        dq_warps,
        dq_stages,
    )
    runtime_args = (
        query,
        key,
        value,
        position_bias,
        grad_out,
        lse_log2,
        delta,
        first,
        valid_buf,
        dq_buf,
        db_buf,
        heads,
        group_size,
        seq_len,
        head_dim,
        extent,
        scaling,
        sq0,
        sq1,
        sq2,
        sk0,
        sk1,
        sk2,
        sv0,
        sv1,
        sv2,
        sb0,
        sb1,
        sb2,
        sdo0,
        sdo1,
        sdo2,
        sl0,
        sd0,
        sdq0,
        sdq1,
        sdq2,
        sdb0,
        sdb1,
        sdb2,
    )
    if not try_direct_launch(
        _inkling2_attn_bwd_dq_dbias_kernel, gx, gy, 1, cache_key, dev_idx, align_or, runtime_args
    ):
        launch_triton_kernel(
            _inkling2_attn_bwd_dq_dbias_kernel,
            (gx, gy),
            cache_key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "HAS_PAD_MASK": valid is not None,
                "HAS_FAR": has_far,
                "COMPUTE_DQ": grad_q is not None,
                "COMPUTE_DBIAS": grad_bias is not None,
                "IN_PLACE_DBIAS": in_place_dbias,
                "EVEN_D": even_d,
                "EVEN_L": even_l,
                "INPUT_PRECISION": input_precision,
                "BLOCK_M": dq_bm,
                "BLOCK_N": dq_bn,
                "BLOCK_N_FAR": dq_bn_far,
                "HEAD_DIM_PADDED": head_dim_padded,
                "USE_TMA": use_tma,
                "WARP_SPECIALIZE": warp_spec,
                "SAME_KV_STRIDE": same_kv_stride,
                "num_warps": dq_warps,
                "num_stages": dq_stages,
            },
        )


def _launch_bwd_dkv_chunk(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    grad_out: torch.Tensor,
    lse_log2: torch.Tensor,
    delta: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    kv_q_end: torch.Tensor,
    grad_k: torch.Tensor | None,
    grad_v: torch.Tensor | None,
    scaling: float,
    head_dim_padded: int,
    even_d: bool,
    input_precision: str,
    has_far: bool = True,
    split_g_override: int | None = None,
) -> None:
    batch, heads, seq_len, head_dim = query.shape
    kv_heads = key.shape[1]
    group_size = heads // kv_heads
    extent = position_bias.shape[-1]
    num_kv_blocks = kv_q_end.shape[1]
    dev_idx = query.device.index if query.device.type == "cuda" else -1
    dkv_bm, dkv_bn, dkv_warps, dkv_stages = _resolve_bwd_dkv_config(query.dtype, head_dim_padded, dev_idx)
    even_l = (seq_len % dkv_bm == 0) and (seq_len % dkv_bn == 0)
    split_g = (
        split_g_override
        if split_g_override is not None
        else _resolve_dkv_split_g(
            batch, kv_heads, group_size, num_kv_blocks, has_far=has_far, num_sms=_device_sm_count(dev_idx)
        )
    )
    group_chunk = group_size // split_g
    need_dk = grad_k is not None
    need_dv = grad_v is not None

    if split_g > 1:
        dk_buf = (
            torch.empty((split_g, batch, kv_heads, seq_len, head_dim), device=key.device, dtype=torch.float32)
            if need_dk
            else key
        )
        dv_buf = (
            torch.empty((split_g, batch, kv_heads, seq_len, head_dim), device=value.device, dtype=torch.float32)
            if need_dv
            else value
        )
        stride_dks = dk_buf.stride(0) if need_dk else 0
        stride_dkb, stride_dkh, stride_dkl = (
            (dk_buf.stride(1), dk_buf.stride(2), dk_buf.stride(3))
            if need_dk
            else (key.stride(0), key.stride(1), key.stride(2))
        )
        stride_dvs = dv_buf.stride(0) if need_dv else 0
        stride_dvb, stride_dvh, stride_dvl = (
            (dv_buf.stride(1), dv_buf.stride(2), dv_buf.stride(3))
            if need_dv
            else (value.stride(0), value.stride(1), value.stride(2))
        )
    else:
        dk_buf = grad_k if need_dk else key
        dv_buf = grad_v if need_dv else value
        stride_dks = 0
        stride_dkb, stride_dkh, stride_dkl = dk_buf.stride(0), dk_buf.stride(1), dk_buf.stride(2)
        stride_dvs = 0
        stride_dvb, stride_dvh, stride_dvl = dv_buf.stride(0), dv_buf.stride(1), dv_buf.stride(2)

    bkvg = batch * kv_heads * split_g
    swap_grid = (not has_far) and (bkvg <= 65535)
    gx_kv, gy_kv = (num_kv_blocks, bkvg) if swap_grid else (bkvg, num_kv_blocks)
    valid_buf = valid if valid is not None else first
    sq0, sq1, sq2, _ = query.stride()
    sk0, sk1, sk2, _ = key.stride()
    sv0, sv1, sv2, _ = value.stride()
    sb0, sb1, sb2, _ = position_bias.stride()
    sdo0, sdo2, sdo1, _ = grad_out.stride()
    sl0, sd0 = lse_log2.stride(0), delta.stride(0)
    spec_strides_or = (
        sq0
        | sq1
        | sq2
        | sk0
        | sk1
        | sk2
        | sv0
        | sv1
        | sv2
        | sb0
        | sb1
        | sb2
        | sdo0
        | sdo1
        | sdo2
        | stride_dkb
        | stride_dkh
        | stride_dkl
        | stride_dvb
        | stride_dvh
        | stride_dvl
    )
    all_int_or = (
        spec_strides_or
        | heads
        | kv_heads
        | group_size
        | split_g
        | group_chunk
        | seq_len
        | head_dim
        | extent
        | num_kv_blocks
        | sl0
        | sd0
        | stride_dks
        | stride_dvs
    )
    align_or = (
        (
            query.data_ptr()
            | key.data_ptr()
            | value.data_ptr()
            | position_bias.data_ptr()
            | grad_out.data_ptr()
            | lse_log2.data_ptr()
            | delta.data_ptr()
            | first.data_ptr()
            | valid_buf.data_ptr()
            | kv_q_end.data_ptr()
            | dk_buf.data_ptr()
            | dv_buf.data_ptr()
            | spec_strides_or
        )
        & 15
    ) | (all_int_or >> 31)
    # Triton 3.6's TritonGPUReorderInstructions fails on bwd_dkv with warp_specialize=True on SM100/103 (two 64x128
    # TMEM accumulators), so keep nested-g + TMA on SM100/103 while keeping warp_specialize on fwd and bwd_dq.
    use_tma, warp_spec = _resolve_tma_flags(
        dev_idx,
        query.dtype,
        head_dim_padded,
        even_d,
        even_l,
        seq_len,
        max(dkv_bm, dkv_bn),
        align_or,
        min(query.numel(), grad_out.numel()) * query.element_size(),
        query.stride(-1) == 1
        and grad_out.stride(-1) == 1
        and sq2 >= head_dim
        and sdo2 >= head_dim
        and sq1 == seq_len * sq2
        and sdo1 == seq_len * sdo2
        and heads * seq_len < (1 << 31),
        allow_warp_spec=False,
    )
    same_qdo_stride = (not use_tma) and (sq2 == sdo2)
    transpose_dkv = warp_spec or (dev_idx >= 0 and _device_cc(dev_idx) >= 100)
    dkv_key = (
        _inkling2_attn_bwd_dkv_kernel,
        dev_idx,
        query.dtype,
        key.dtype,
        value.dtype,
        position_bias.dtype,
        grad_out.dtype,
        lse_log2.dtype,
        delta.dtype,
        first.dtype,
        valid_buf.dtype,
        kv_q_end.dtype,
        dk_buf.dtype,
        dv_buf.dtype,
        valid is not None,
        has_far,
        need_dk,
        need_dv,
        even_d,
        even_l,
        swap_grid,
        input_precision,
        dkv_bm,
        dkv_bn,
        head_dim_padded,
        use_tma,
        warp_spec,
        same_qdo_stride,
        transpose_dkv,
        dkv_warps,
        dkv_stages,
    )
    dkv_args = (
        query,
        key,
        value,
        position_bias,
        grad_out,
        lse_log2,
        delta,
        first,
        valid_buf,
        kv_q_end,
        dk_buf,
        dv_buf,
        heads,
        kv_heads,
        group_size,
        split_g,
        group_chunk,
        seq_len,
        head_dim,
        extent,
        scaling,
        num_kv_blocks,
        sq0,
        sq1,
        sq2,
        sk0,
        sk1,
        sk2,
        sv0,
        sv1,
        sv2,
        sb0,
        sb1,
        sb2,
        sdo0,
        sdo1,
        sdo2,
        sl0,
        sd0,
        stride_dks,
        stride_dkb,
        stride_dkh,
        stride_dkl,
        stride_dvs,
        stride_dvb,
        stride_dvh,
        stride_dvl,
    )
    if not try_direct_launch(_inkling2_attn_bwd_dkv_kernel, gx_kv, gy_kv, 1, dkv_key, dev_idx, align_or, dkv_args):
        launch_triton_kernel(
            _inkling2_attn_bwd_dkv_kernel,
            (gx_kv, gy_kv),
            dkv_key,
            dev_idx,
            align_or,
            dkv_args,
            {
                "HAS_PAD_MASK": valid is not None,
                "HAS_FAR": has_far,
                "COMPUTE_DK": need_dk,
                "COMPUTE_DV": need_dv,
                "EVEN_D": even_d,
                "EVEN_L": even_l,
                "SWAP_GRID": swap_grid,
                "INPUT_PRECISION": input_precision,
                "BLOCK_M": dkv_bm,
                "BLOCK_N": dkv_bn,
                "HEAD_DIM_PADDED": head_dim_padded,
                "USE_TMA": use_tma,
                "WARP_SPECIALIZE": warp_spec,
                "SAME_QDO_STRIDE": same_qdo_stride,
                "TRANSPOSE_DKV": transpose_dkv,
                "num_warps": dkv_warps,
                "num_stages": dkv_stages,
            },
        )

    if split_g > 1 and (need_dk or need_dv):
        sum_bl = 8 if head_dim_padded > 128 else 16
        sum_even_l = seq_len % sum_bl == 0
        out_k = grad_k if need_dk else key
        out_v = grad_v if need_dv else value
        gx_sum = batch * kv_heads
        gy_sum = triton.cdiv(seq_len, sum_bl)
        ok0, ok1, ok2 = out_k.stride(0), out_k.stride(1), out_k.stride(2)
        ov0, ov1, ov2 = out_v.stride(0), out_v.stride(1), out_v.stride(2)
        sum_int_or = (
            split_g
            | kv_heads
            | seq_len
            | head_dim
            | stride_dks
            | stride_dkb
            | stride_dkh
            | stride_dkl
            | stride_dvs
            | stride_dvb
            | stride_dvh
            | stride_dvl
            | ok0
            | ok1
            | ok2
            | ov0
            | ov1
            | ov2
        )
        sum_align_or = ((dk_buf.data_ptr() | dv_buf.data_ptr() | out_k.data_ptr() | out_v.data_ptr()) & 15) | (
            sum_int_or >> 31
        )
        sum_key = (
            _sum_split_g_cast_kernel,
            dev_idx,
            dk_buf.dtype,
            dv_buf.dtype,
            out_k.dtype,
            out_v.dtype,
            need_dk,
            need_dv,
            even_d,
            sum_even_l,
            sum_bl,
            head_dim_padded,
        )
        sum_args = (
            dk_buf,
            dv_buf,
            out_k,
            out_v,
            split_g,
            kv_heads,
            seq_len,
            head_dim,
            stride_dks,
            stride_dkb,
            stride_dkh,
            stride_dkl,
            stride_dvs,
            stride_dvb,
            stride_dvh,
            stride_dvl,
            ok0,
            ok1,
            ok2,
            ov0,
            ov1,
            ov2,
        )
        if not try_direct_launch(
            _sum_split_g_cast_kernel, gx_sum, gy_sum, 1, sum_key, dev_idx, sum_align_or, sum_args
        ):
            launch_triton_kernel(
                _sum_split_g_cast_kernel,
                (gx_sum, gy_sum),
                sum_key,
                dev_idx,
                sum_align_or,
                sum_args,
                {
                    "COMPUTE_DK": need_dk,
                    "COMPUTE_DV": need_dv,
                    "EVEN_D": even_d,
                    "EVEN_L": sum_even_l,
                    "BLOCK_L": sum_bl,
                    "HEAD_DIM_PADDED": head_dim_padded,
                    "num_warps": 4,
                },
            )


def _run_inkling2_attention_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    scaling: float,
    output_gate: torch.Tensor | None,
    has_far: bool,
    *,
    save_lse: bool,
):
    if query.stride(-1) != 1:
        query = query.contiguous()
    if key.stride(-1) != 1:
        key = key.contiguous()
    if value.stride(-1) != 1:
        value = value.contiguous()
    if position_bias.stride(-1) != 1:
        position_bias = position_bias.contiguous()
    if output_gate is not None and output_gate.stride(-1) != 1:
        output_gate = output_gate.contiguous()
    sinks_3d = sinks.squeeze(-1)
    first = first.contiguous()
    if valid is not None:
        valid = valid.contiguous()

    batch, heads, seq_len, head_dim = query.shape
    out = torch.empty((batch, seq_len, heads, head_dim), device=query.device, dtype=query.dtype)
    lse_log2 = torch.empty((batch, heads, seq_len), device=query.device, dtype=torch.float32) if save_lse else None

    head_dim_padded = max(16, triton.next_power_of_2(head_dim))
    input_precision = "ieee" if query.dtype == torch.float32 else "tf32"
    even_d = head_dim == head_dim_padded
    has_far_active = bool(has_far) and seq_len > position_bias.shape[-1]
    use_wide_far = has_far_active and seq_len > position_bias.shape[-1] + 256

    if batch > 0 and seq_len > 0:
        _launch_fwd_chunk(
            query,
            key,
            value,
            position_bias,
            sinks_3d,
            first,
            valid,
            out,
            lse_log2,
            float(scaling),
            head_dim_padded,
            even_d,
            input_precision,
            gate=output_gate,
            has_far=has_far_active,
            use_wide_far=use_wide_far,
        )
    return (
        out,
        (query, key, value, position_bias, sinks_3d, out, lse_log2, first, valid, output_gate),
        (head_dim_padded, even_d, input_precision, has_far_active, use_wide_far),
    )


class _FusedInkling2Attention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        position_bias: torch.Tensor,
        sinks: torch.Tensor,
        first: torch.Tensor,
        valid: torch.Tensor | None,
        kv_q_end: torch.Tensor,
        scaling: float,
        output_gate: torch.Tensor | None = None,
        has_far: bool = True,
        overwrite_bias: bool = False,
        overwrite_gate: bool = False,
    ) -> torch.Tensor:
        save_lse = any(ctx.needs_input_grad[:5]) or (output_gate is not None and ctx.needs_input_grad[9])
        out, tensors, meta = _run_inkling2_attention_fwd(
            query, key, value, position_bias, sinks, first, valid, scaling, output_gate, has_far, save_lse=save_lse
        )
        q, k, v, pb, sinks_3d, out_t, lse_log2, first_c, valid_c, gate_c = tensors
        ctx.save_for_backward(
            q,
            k,
            v,
            pb,
            sinks_3d,
            out_t,
            lse_log2,
            first_c,
            kv_q_end if kv_q_end.is_contiguous() else kv_q_end.contiguous(),
            valid_c,
            gate_c,
        )
        ctx.scaling = float(scaling)
        ctx.meta = meta
        ctx.overwrite_bias = bool(overwrite_bias) and pb is position_bias
        ctx.overwrite_gate = (
            bool(overwrite_gate) and output_gate is not None and gate_c is output_gate and gate_c.is_contiguous()
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, position_bias, sinks_3d, out, lse_log2, first, kv_q_end, valid, output_gate = (
            ctx.saved_tensors
        )
        scaling = ctx.scaling
        head_dim_padded, even_d, input_precision, has_far_active, use_wide_far = ctx.meta

        need_dq, need_dk, need_dv, need_dbias, need_dsink = ctx.needs_input_grad[:5]
        need_dgate = output_gate is not None and ctx.needs_input_grad[9]
        need_attn_bwd = need_dq or need_dk or need_dv or need_dbias
        if not (need_attn_bwd or need_dsink or need_dgate):
            return None, None, None, None, None, None, None, None, None, None, None, None, None

        if grad_out.dtype != query.dtype:
            grad_out = grad_out.to(query.dtype)
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

        batch, heads, seq_len, head_dim = query.shape
        extent = position_bias.shape[-1]

        grad_q = _alloc_grad_matching_layout(query) if need_dq else None
        grad_k = _alloc_grad_matching_layout(key) if need_dk else None
        grad_v = _alloc_grad_matching_layout(value) if need_dv else None
        overwrite_bias = ctx.overwrite_bias and need_dbias
        if overwrite_bias:
            if getattr(ctx, "_bias_overwritten", False):
                raise RuntimeError(
                    "_FusedInkling2Attention backward with overwrite_bias=True does not support retain_graph=True: "
                    "saved position_bias was already overwritten in place."
                )
            ctx._bias_overwritten = True
            grad_bias = position_bias.detach()
        elif need_dbias:
            grad_bias = torch.empty(
                (batch, heads, seq_len, extent), device=position_bias.device, dtype=position_bias.dtype
            )
        else:
            grad_bias = None
        grad_sinks = _alloc_grad_matching_sinks(sinks_3d) if need_dsink else None
        overwrite_gate = ctx.overwrite_gate and need_dgate
        if overwrite_gate:
            if getattr(ctx, "_gate_overwritten", False):
                raise RuntimeError(
                    "_FusedInkling2Attention backward with overwrite_gate=True does not support retain_graph=True: "
                    "saved output_gate was already overwritten in place."
                )
            ctx._gate_overwritten = True
            grad_gate = output_gate.detach()
        elif need_dgate:
            grad_gate = torch.empty_like(output_gate)
        else:
            grad_gate = None

        if batch > 0 and seq_len > 0:
            delta = torch.empty((batch, heads, seq_len), device=query.device, dtype=torch.float32)
            # Head-first [B, H, L, D] transposed to [B, L, H, D] gives contiguous stride_dol=D instead of H*D (12 KB).
            grad_attn_out = (
                torch.empty((batch, heads, seq_len, head_dim), device=query.device, dtype=query.dtype).transpose(1, 2)
                if output_gate is not None and need_attn_bwd
                else None
            )
            _launch_bwd_preprocess_chunk(
                out,
                grad_out,
                lse_log2,
                sinks_3d,
                delta,
                grad_sinks,
                head_dim_padded,
                even_d,
                gate=output_gate,
                grad_attn_out=grad_attn_out,
                grad_gate=grad_gate,
            )
            attn_do = grad_attn_out if output_gate is not None else grad_out
            if overwrite_bias:
                # Run dKV before in-place dbias overwrite (each dQ CTA owns disjoint (b, h, q) rows).
                if need_dk or need_dv:
                    _launch_bwd_dkv_chunk(
                        query,
                        key,
                        value,
                        position_bias,
                        attn_do,
                        lse_log2,
                        delta,
                        first,
                        valid,
                        kv_q_end,
                        grad_k,
                        grad_v,
                        scaling,
                        head_dim_padded,
                        even_d,
                        input_precision,
                        has_far=has_far_active,
                    )
                if need_dq or need_dbias:
                    _launch_bwd_dq_chunk(
                        query,
                        key,
                        value,
                        position_bias,
                        attn_do,
                        lse_log2,
                        delta,
                        first,
                        valid,
                        grad_q,
                        grad_bias,
                        scaling,
                        head_dim_padded,
                        even_d,
                        input_precision,
                        has_far=has_far_active,
                        use_wide_far=use_wide_far,
                    )
            else:
                if need_dq or need_dbias:
                    _launch_bwd_dq_chunk(
                        query,
                        key,
                        value,
                        position_bias,
                        attn_do,
                        lse_log2,
                        delta,
                        first,
                        valid,
                        grad_q,
                        grad_bias,
                        scaling,
                        head_dim_padded,
                        even_d,
                        input_precision,
                        has_far=has_far_active,
                        use_wide_far=use_wide_far,
                    )
                if need_dk or need_dv:
                    _launch_bwd_dkv_chunk(
                        query,
                        key,
                        value,
                        position_bias,
                        attn_do,
                        lse_log2,
                        delta,
                        first,
                        valid,
                        kv_q_end,
                        grad_k,
                        grad_v,
                        scaling,
                        head_dim_padded,
                        even_d,
                        input_precision,
                        has_far=has_far_active,
                    )

        return (
            grad_q,
            grad_k,
            grad_v,
            grad_bias,
            None if grad_sinks is None else grad_sinks.unsqueeze(-1),
            None,
            None,
            None,
            None,
            grad_gate,
            None,
            None,
            None,
        )


class _FusedInkling2AttentionReplay(_FusedInkling2Attention):
    """Pass-2 recompute replay reusing Pass-1 ``(out, lse_log2, meta)`` and running only the backward kernels."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        position_bias: torch.Tensor,
        sinks: torch.Tensor,
        first: torch.Tensor,
        valid: torch.Tensor | None,
        kv_q_end: torch.Tensor,
        scaling: float,
        output_gate: torch.Tensor | None,
        has_far: bool,
        overwrite_bias: bool,
        overwrite_gate: bool,
        saved_out: torch.Tensor,
        saved_lse: torch.Tensor,
        saved_meta: tuple,
    ) -> torch.Tensor:
        q = query if query.stride(-1) == 1 else query.contiguous()
        k = key if key.stride(-1) == 1 else key.contiguous()
        v = value if value.stride(-1) == 1 else value.contiguous()
        pb = position_bias if position_bias.stride(-1) == 1 else position_bias.contiguous()
        gate_c = (
            None if output_gate is None else (output_gate if output_gate.stride(-1) == 1 else output_gate.contiguous())
        )
        sinks_3d = sinks.squeeze(-1)
        first_c = first.contiguous()
        valid_c = None if valid is None else valid.contiguous()
        saved_out_d = saved_out.detach()
        saved_lse_d = saved_lse.detach()
        ctx.save_for_backward(
            q,
            k,
            v,
            pb,
            sinks_3d,
            saved_out_d,
            saved_lse_d,
            first_c,
            kv_q_end if kv_q_end.is_contiguous() else kv_q_end.contiguous(),
            valid_c,
            gate_c,
        )
        ctx.scaling = float(scaling)
        ctx.meta = saved_meta
        ctx.overwrite_bias = bool(overwrite_bias) and pb is position_bias
        ctx.overwrite_gate = (
            bool(overwrite_gate) and output_gate is not None and gate_c is output_gate and gate_c.is_contiguous()
        )
        return saved_out_d.view_as(saved_out_d)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return (*_FusedInkling2Attention.backward(ctx, grad_out), None, None, None)


def _run_inkling2_attention_factorized_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    scaling: float,
    output_gate: torch.Tensor | None,
    has_far: bool,
    *,
    save_lse: bool,
):
    if query.stride(-1) != 1:
        query = query.contiguous()
    if key.stride(-1) != 1:
        key = key.contiguous()
    if value.stride(-1) != 1:
        value = value.contiguous()
    if output_gate is not None and output_gate.stride(-1) != 1:
        output_gate = output_gate.contiguous()
    relative_states = relative_states.contiguous()
    proj = proj.contiguous()
    sinks_3d = sinks.squeeze(-1)
    first = first.contiguous()
    if valid is not None:
        valid = valid.contiguous()

    batch, heads, seq_len, head_dim = query.shape
    kv_heads = key.shape[1]
    group_size = heads // kv_heads
    d_rel, extent = proj.shape
    out = torch.empty((batch, seq_len, heads, head_dim), device=query.device, dtype=query.dtype)
    lse_log2 = torch.empty((batch, heads, seq_len), device=query.device, dtype=torch.float32) if save_lse else None

    head_dim_padded = max(16, triton.next_power_of_2(head_dim))
    input_precision = "ieee" if query.dtype == torch.float32 else "tf32"
    even_d = head_dim == head_dim_padded
    has_far_active = bool(has_far) and seq_len > extent
    use_wide_far = has_far_active and seq_len > extent + 256

    if batch > 0 and seq_len > 0:
        b_chunk, kv_chunk = _resolve_factorized_chunks(
            batch,
            kv_heads,
            group_size,
            seq_len,
            extent,
            relative_states.element_size(),
            budget_bytes=_resolve_active_factorized_budget_bytes(relative_states.device, grad_enabled=save_lse),
        )
        max_h_chunk = kv_chunk * group_size
        bias_buf = torch.empty(
            (b_chunk * max_h_chunk * seq_len, extent),
            device=relative_states.device,
            dtype=relative_states.dtype,
        )
        for b0 in range(0, batch, b_chunk):
            b1 = min(b0 + b_chunk, batch)
            b_len = b1 - b0
            first_b = first[b0:b1]
            valid_b = None if valid is None else valid[b0:b1]
            for kv0 in range(0, kv_heads, kv_chunk):
                kv1 = min(kv0 + kv_chunk, kv_heads)
                h0, h1 = kv0 * group_size, kv1 * group_size
                h_len = h1 - h0
                rows = b_len * h_len * seq_len
                rel_c = relative_states[b0:b1, h0:h1]
                if b_len > 1 and h_len < heads:
                    rel_c = rel_c.contiguous()
                bias_2d = bias_buf[:rows]
                torch.mm(rel_c.view(rows, d_rel), proj, out=bias_2d)
                bias_c = bias_2d.view(b_len, h_len, seq_len, extent)
                _launch_fwd_chunk(
                    query[b0:b1, h0:h1],
                    key[b0:b1, kv0:kv1],
                    value[b0:b1, kv0:kv1],
                    bias_c,
                    sinks_3d[b0:b1, h0:h1],
                    first_b,
                    valid_b,
                    out[b0:b1, :, h0:h1],
                    None if lse_log2 is None else lse_log2[b0:b1, h0:h1],
                    float(scaling),
                    head_dim_padded,
                    even_d,
                    input_precision,
                    gate=None if output_gate is None else output_gate[b0:b1, :, h0:h1],
                    has_far=has_far_active,
                    use_wide_far=use_wide_far,
                )
    return (
        out,
        (query, key, value, relative_states, proj, sinks_3d, out, lse_log2, first, valid, output_gate),
        (head_dim_padded, even_d, input_precision, has_far_active, use_wide_far),
    )


class _FusedInkling2AttentionFactorized(torch.autograd.Function):
    """Chunked attention keeping ``position_bias`` factorized as ``(relative_states, proj)`` for large shapes."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        relative_states: torch.Tensor,
        proj: torch.Tensor,
        sinks: torch.Tensor,
        first: torch.Tensor,
        valid: torch.Tensor | None,
        kv_q_end: torch.Tensor,
        scaling: float,
        output_gate: torch.Tensor | None = None,
        has_far: bool = True,
        overwrite_gate: bool = False,
    ) -> torch.Tensor:
        save_lse = any(ctx.needs_input_grad[:6]) or (output_gate is not None and ctx.needs_input_grad[10])
        out, tensors, meta = _run_inkling2_attention_factorized_fwd(
            query,
            key,
            value,
            relative_states,
            proj,
            sinks,
            first,
            valid,
            scaling,
            output_gate,
            has_far,
            save_lse=save_lse,
        )
        q, k, v, rel_c, proj_c, sinks_3d, out_t, lse_log2, first_c, valid_c, gate_c = tensors
        ctx.save_for_backward(
            q,
            k,
            v,
            rel_c,
            proj_c,
            sinks_3d,
            out_t,
            lse_log2,
            first_c,
            kv_q_end if kv_q_end.is_contiguous() else kv_q_end.contiguous(),
            valid_c,
            gate_c,
        )
        ctx.scaling = float(scaling)
        ctx.meta = meta
        ctx.overwrite_gate = (
            bool(overwrite_gate) and output_gate is not None and gate_c is output_gate and gate_c.is_contiguous()
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, relative_states, proj, sinks_3d, out, lse_log2, first, kv_q_end, valid, output_gate = (
            ctx.saved_tensors
        )
        scaling = ctx.scaling
        head_dim_padded, even_d, input_precision, has_far_active, use_wide_far = ctx.meta

        need_dq, need_dk, need_dv, need_dr, need_dproj, need_dsink = ctx.needs_input_grad[:6]
        need_dgate = output_gate is not None and ctx.needs_input_grad[10]
        need_dbias = need_dr or need_dproj
        need_attn_bwd = need_dq or need_dk or need_dv or need_dbias
        if not (need_attn_bwd or need_dsink or need_dgate):
            return None, None, None, None, None, None, None, None, None, None, None, None, None

        if grad_out.dtype != query.dtype:
            grad_out = grad_out.to(query.dtype)
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

        batch, heads, seq_len, head_dim = query.shape
        kv_heads = key.shape[1]
        group_size = heads // kv_heads
        d_rel, extent = proj.shape

        grad_q = _alloc_grad_matching_layout(query) if need_dq else None
        grad_k = _alloc_grad_matching_layout(key) if need_dk else None
        grad_v = _alloc_grad_matching_layout(value) if need_dv else None
        grad_rel = (
            torch.empty(relative_states.shape, device=relative_states.device, dtype=relative_states.dtype)
            if need_dr
            else None
        )
        grad_proj_f32 = torch.zeros(proj.shape, device=proj.device, dtype=torch.float32) if need_dproj else None
        grad_sinks = _alloc_grad_matching_sinks(sinks_3d) if need_dsink else None
        overwrite_gate = ctx.overwrite_gate and need_dgate
        if overwrite_gate:
            if getattr(ctx, "_gate_overwritten", False):
                raise RuntimeError(
                    "_FusedInkling2AttentionFactorized backward with overwrite_gate=True does not support "
                    "retain_graph=True: saved output_gate was already overwritten in place."
                )
            ctx._gate_overwritten = True
            grad_gate = output_gate.detach()
        elif need_dgate:
            grad_gate = torch.empty_like(output_gate)
        else:
            grad_gate = None

        if batch > 0 and seq_len > 0:
            b_chunk, kv_chunk = _resolve_factorized_chunks(
                batch,
                kv_heads,
                group_size,
                seq_len,
                extent,
                relative_states.element_size(),
                budget_bytes=_resolve_active_factorized_budget_bytes(relative_states.device, grad_enabled=True),
            )
            max_h_chunk = kv_chunk * group_size
            # One shared buffer holds materialized bias for bwd_dkv, then is overwritten in place with dbias by bwd_dq
            # (race-free: each CTA owns disjoint (b, h, q) rows and monotonically decreasing distance slices).
            bias_buf = (
                torch.empty(
                    (b_chunk * max_h_chunk * seq_len, extent),
                    device=relative_states.device,
                    dtype=relative_states.dtype,
                )
                if need_attn_bwd
                else None
            )
            da_buf = (
                torch.empty((b_chunk * seq_len * max_h_chunk, head_dim), device=query.device, dtype=query.dtype)
                if output_gate is not None and need_attn_bwd
                else None
            )
            delta_buf = torch.empty((b_chunk * max_h_chunk * seq_len,), device=query.device, dtype=torch.float32)
            proj_t = proj.t() if need_dr else None

            for b0 in range(0, batch, b_chunk):
                b1 = min(b0 + b_chunk, batch)
                b_len = b1 - b0
                first_b = first[b0:b1]
                valid_b = None if valid is None else valid[b0:b1]
                kv_q_end_b = kv_q_end[b0:b1]
                for kv0 in range(0, kv_heads, kv_chunk):
                    kv1 = min(kv0 + kv_chunk, kv_heads)
                    h0, h1 = kv0 * group_size, kv1 * group_size
                    h_len = h1 - h0
                    delta_c = delta_buf[: b_len * h_len * seq_len].view(b_len, h_len, seq_len)

                    out_c = out[b0:b1, :, h0:h1]
                    go_c = grad_out[b0:b1, :, h0:h1]
                    lse_c = lse_log2[b0:b1, h0:h1]
                    sinks_c = sinks_3d[b0:b1, h0:h1]
                    gsinks_c = None if grad_sinks is None else grad_sinks[b0:b1, h0:h1]
                    gate_c = None if output_gate is None else output_gate[b0:b1, :, h0:h1]
                    dgate_c = None if grad_gate is None else grad_gate[b0:b1, :, h0:h1]
                    da_c = (
                        da_buf[: b_len * h_len * seq_len].view(b_len, h_len, seq_len, head_dim).transpose(1, 2)
                        if da_buf is not None
                        else None
                    )

                    _launch_bwd_preprocess_chunk(
                        out_c,
                        go_c,
                        lse_c,
                        sinks_c,
                        delta_c,
                        gsinks_c,
                        head_dim_padded,
                        even_d,
                        gate=gate_c,
                        grad_attn_out=da_c,
                        grad_gate=dgate_c,
                    )
                    if not need_attn_bwd:
                        continue

                    rows = b_len * h_len * seq_len
                    rel_c = relative_states[b0:b1, h0:h1]
                    if b_len > 1 and h_len < heads:
                        rel_c = rel_c.contiguous()
                    bias_2d = bias_buf[:rows]
                    torch.mm(rel_c.view(rows, d_rel), proj, out=bias_2d)
                    bias_c = bias_2d.view(b_len, h_len, seq_len, extent)
                    q_c = query[b0:b1, h0:h1]
                    k_c = key[b0:b1, kv0:kv1]
                    v_c = value[b0:b1, kv0:kv1]
                    attn_do_c = da_c if da_c is not None else go_c

                    if need_dk or need_dv:
                        _launch_bwd_dkv_chunk(
                            q_c,
                            k_c,
                            v_c,
                            bias_c,
                            attn_do_c,
                            lse_c,
                            delta_c,
                            first_b,
                            valid_b,
                            kv_q_end_b,
                            None if grad_k is None else grad_k[b0:b1, kv0:kv1],
                            None if grad_v is None else grad_v[b0:b1, kv0:kv1],
                            scaling,
                            head_dim_padded,
                            even_d,
                            input_precision,
                            has_far=has_far_active,
                        )
                    if need_dq or need_dbias:
                        dbias_c = bias_c if need_dbias else None
                        _launch_bwd_dq_chunk(
                            q_c,
                            k_c,
                            v_c,
                            bias_c,
                            attn_do_c,
                            lse_c,
                            delta_c,
                            first_b,
                            valid_b,
                            None if grad_q is None else grad_q[b0:b1, h0:h1],
                            dbias_c,
                            scaling,
                            head_dim_padded,
                            even_d,
                            input_precision,
                            has_far=has_far_active,
                            use_wide_far=use_wide_far,
                        )
                        if need_dr:
                            if b_len == 1 or h_len == heads:
                                torch.mm(bias_2d, proj_t, out=grad_rel[b0:b1, h0:h1].view(rows, d_rel))
                            else:
                                grad_rel[b0:b1, h0:h1].copy_(
                                    torch.mm(bias_2d, proj_t).view(b_len, h_len, seq_len, d_rel)
                                )
                        if need_dproj:
                            grad_proj_f32.addmm_(rel_c.view(rows, d_rel).float().t(), bias_2d.float())

        grad_proj = None if grad_proj_f32 is None else grad_proj_f32.to(proj.dtype)
        return (
            grad_q,
            grad_k,
            grad_v,
            grad_rel,
            grad_proj,
            None if grad_sinks is None else grad_sinks.unsqueeze(-1),
            None,
            None,
            None,
            None,
            grad_gate,
            None,
            None,
        )


class _FusedInkling2AttentionFactorizedReplay(_FusedInkling2AttentionFactorized):
    """Pass-2 recompute replay for factorized relative-bias attention reusing Pass-1 ``(out, lse_log2, meta)``."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        relative_states: torch.Tensor,
        proj: torch.Tensor,
        sinks: torch.Tensor,
        first: torch.Tensor,
        valid: torch.Tensor | None,
        kv_q_end: torch.Tensor,
        scaling: float,
        output_gate: torch.Tensor | None,
        has_far: bool,
        overwrite_gate: bool,
        saved_out: torch.Tensor,
        saved_lse: torch.Tensor,
        saved_meta: tuple,
    ) -> torch.Tensor:
        q = query if query.stride(-1) == 1 else query.contiguous()
        k = key if key.stride(-1) == 1 else key.contiguous()
        v = value if value.stride(-1) == 1 else value.contiguous()
        gate_c = (
            None if output_gate is None else (output_gate if output_gate.stride(-1) == 1 else output_gate.contiguous())
        )
        rel_c = relative_states.contiguous()
        proj_c = proj.contiguous()
        sinks_3d = sinks.squeeze(-1)
        first_c = first.contiguous()
        valid_c = None if valid is None else valid.contiguous()
        saved_out_d = saved_out.detach()
        saved_lse_d = saved_lse.detach()
        ctx.save_for_backward(
            q,
            k,
            v,
            rel_c,
            proj_c,
            sinks_3d,
            saved_out_d,
            saved_lse_d,
            first_c,
            kv_q_end if kv_q_end.is_contiguous() else kv_q_end.contiguous(),
            valid_c,
            gate_c,
        )
        ctx.scaling = float(scaling)
        ctx.meta = saved_meta
        ctx.overwrite_gate = (
            bool(overwrite_gate) and output_gate is not None and gate_c is output_gate and gate_c.is_contiguous()
        )
        return saved_out_d.view_as(saved_out_d)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return (*_FusedInkling2AttentionFactorized.backward(ctx, grad_out), None, None, None)


def fused_inkling2_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    kv_q_end: torch.Tensor,
    scaling: float,
    output_gate: torch.Tensor | None = None,
    has_far: bool = True,
    overwrite_bias: bool = False,
    overwrite_gate: bool = False,
) -> torch.Tensor:
    """Inkling 2 attention with relative bias, per-query sinks, and optional output sigmoid gate, returning contiguous
    ``[B, L, H, D]``. ``has_far=False`` requires ``first[q] >= q - position_bias.shape[-1] + 1`` when ``L > extent``."""
    if not torch.is_grad_enabled():
        return _run_inkling2_attention_fwd(
            query, key, value, position_bias, sinks, first, valid, scaling, output_gate, has_far, save_lse=False
        )[0]
    return _FusedInkling2Attention.apply(
        query,
        key,
        value,
        position_bias,
        sinks,
        first,
        valid,
        kv_q_end,
        scaling,
        output_gate,
        has_far,
        overwrite_bias,
        overwrite_gate,
    )


def fused_inkling2_attention_factorized(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    kv_q_end: torch.Tensor,
    scaling: float,
    output_gate: torch.Tensor | None = None,
    has_far: bool = True,
    overwrite_gate: bool = False,
) -> torch.Tensor:
    """Inkling 2 attention with chunked factorized relative bias and optional output sigmoid gate, returning contiguous
    ``[B, L, H, D]``. ``has_far=False`` requires ``first[q] >= q - proj.shape[1] + 1`` when ``L > proj.shape[1]``."""
    if not torch.is_grad_enabled():
        return _run_inkling2_attention_factorized_fwd(
            query,
            key,
            value,
            relative_states,
            proj,
            sinks,
            first,
            valid,
            scaling,
            output_gate,
            has_far,
            save_lse=False,
        )[0]
    return _FusedInkling2AttentionFactorized.apply(
        query,
        key,
        value,
        relative_states,
        proj,
        sinks,
        first,
        valid,
        kv_q_end,
        scaling,
        output_gate,
        has_far,
        overwrite_gate,
    )


def fused_inkling2_attention_with_lse(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    scaling: float,
    output_gate: torch.Tensor | None = None,
    has_far: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, tuple]:
    """No-grad Pass-1 forward computing ``(out, lse_log2, meta)`` for Pass-2 reentrant checkpoint replay."""
    out, tensors, meta = _run_inkling2_attention_fwd(
        query, key, value, position_bias, sinks, first, valid, scaling, output_gate, has_far, save_lse=True
    )
    return out, tensors[6], meta


def replay_inkling2_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    kv_q_end: torch.Tensor,
    scaling: float,
    saved_out: torch.Tensor,
    saved_lse: torch.Tensor,
    saved_meta: tuple,
    output_gate: torch.Tensor | None = None,
    has_far: bool = True,
    overwrite_bias: bool = False,
    overwrite_gate: bool = False,
) -> torch.Tensor:
    """Attach Pass-1 ``(saved_out, saved_lse, saved_meta)`` to Pass-2 autograd inputs, skipping the forward kernel."""
    return _FusedInkling2AttentionReplay.apply(
        query,
        key,
        value,
        position_bias,
        sinks,
        first,
        valid,
        kv_q_end,
        scaling,
        output_gate,
        has_far,
        overwrite_bias,
        overwrite_gate,
        saved_out,
        saved_lse,
        saved_meta,
    )


def fused_inkling2_attention_factorized_with_lse(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    scaling: float,
    output_gate: torch.Tensor | None = None,
    has_far: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, tuple]:
    """No-grad Pass-1 factorized forward computing ``(out, lse_log2, meta)`` for Pass-2 checkpoint replay."""
    out, tensors, meta = _run_inkling2_attention_factorized_fwd(
        query, key, value, relative_states, proj, sinks, first, valid, scaling, output_gate, has_far, save_lse=True
    )
    return out, tensors[7], meta


def replay_inkling2_attention_factorized(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    kv_q_end: torch.Tensor,
    scaling: float,
    saved_out: torch.Tensor,
    saved_lse: torch.Tensor,
    saved_meta: tuple,
    output_gate: torch.Tensor | None = None,
    has_far: bool = True,
    overwrite_gate: bool = False,
) -> torch.Tensor:
    """Attach Pass-1 factorized ``(saved_out, saved_lse, saved_meta)`` to Pass-2 autograd inputs."""
    return _FusedInkling2AttentionFactorizedReplay.apply(
        query,
        key,
        value,
        relative_states,
        proj,
        sinks,
        first,
        valid,
        kv_q_end,
        scaling,
        output_gate,
        has_far,
        overwrite_gate,
        saved_out,
        saved_lse,
        saved_meta,
    )


def warm_inkling2_attention_kernels(
    device: torch.device,
    dtype: torch.dtype,
    signatures: set[tuple[int, int, int, int, float]],
) -> None:
    """Precompile forward and backward Triton attention kernels for every ``(heads, kv_heads, head_dim, extent,
    scaling)`` signature on ``device`` (packed and padded, frozen and trainable bias/sinks, gated and ungated, split
    and unsplit dKV)."""
    if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES or not uses_fused_inkling2_attention():
        return
    # Kernel compilation specializes on (head_dim_padded, even_d, dtype) and split_g > 1 (when heads > kv_heads).
    seen: set[tuple[int, bool, bool]] = set()
    for heads, kv_heads, head_dim, extent, scaling in sorted(signatures):
        if (
            head_dim <= 0
            or head_dim > _MAX_HEAD_DIM
            or heads <= 0
            or kv_heads <= 0
            or heads % kv_heads != 0
            or extent <= 0
        ):
            continue
        padded = max(16, triton.next_power_of_2(head_dim))
        key = (padded, head_dim == padded, heads > kv_heads)
        if key in seen:
            continue
        seen.add(key)

        block_n = resolve_inkling2_attention_block_n(dtype, head_dim)
        warm_extent = min(extent, 64)
        input_precision = "ieee" if dtype == torch.float32 else "tf32"
        even_d = head_dim == padded

        for seq_len in (2 * block_n, 2 * block_n + 3):
            first = torch.zeros((1, seq_len), device=device, dtype=torch.int32)
            kv_q_end = resolve_kv_q_end(first, block_n)
            first_sliding = torch.clamp(
                torch.arange(seq_len, device=device, dtype=torch.int32) - (warm_extent - 1), min=0
            ).unsqueeze(0)
            kv_q_end_sliding = resolve_kv_q_end(first_sliding, block_n)
            valid_mask = torch.ones((1, seq_len), device=device, dtype=torch.int8)

            for valid in (None, valid_mask):
                for bias_grad, sink_grad, gated, gate_grad in (
                    (True, False, False, False),
                    (True, True, False, False),
                    (False, False, False, False),
                    (True, False, True, True),
                    (True, False, True, False),
                    (True, True, True, True),
                ):
                    q = torch.zeros((1, seq_len, heads, head_dim), device=device, dtype=dtype).transpose(1, 2)
                    k = torch.zeros((1, seq_len, kv_heads, head_dim), device=device, dtype=dtype).transpose(1, 2)
                    v = torch.zeros((1, seq_len, kv_heads, head_dim), device=device, dtype=dtype).transpose(1, 2)
                    bias = torch.zeros((1, heads, seq_len, warm_extent), device=device, dtype=dtype)
                    sinks = torch.zeros((1, heads, seq_len, 1), device=device, dtype=dtype)
                    gate = torch.zeros((1, seq_len, heads, head_dim), device=device, dtype=dtype) if gated else None
                    q.requires_grad_(True)
                    k.requires_grad_(True)
                    v.requires_grad_(True)
                    bias.requires_grad_(bias_grad)
                    sinks.requires_grad_(sink_grad)
                    if gate is not None:
                        gate.requires_grad_(gate_grad)
                    out = fused_inkling2_attention(
                        q,
                        k,
                        v,
                        bias,
                        sinks,
                        first_sliding,
                        valid,
                        kv_q_end_sliding,
                        scaling,
                        output_gate=gate,
                        has_far=False,
                    )
                    out.sum().backward()

                # Also precompile HAS_FAR=True (both narrow and wide-far) fwd/dq and (split/unsplit) dKV variants
                # with head-first contiguous Q/K/V and da0 so SM90+/SM100+ TMA/warp-specialized variants are warmed too.
                q0 = torch.zeros((1, heads, seq_len, head_dim), device=device, dtype=dtype)
                k0 = torch.zeros((1, kv_heads, seq_len, head_dim), device=device, dtype=dtype)
                v0 = torch.zeros((1, kv_heads, seq_len, head_dim), device=device, dtype=dtype)
                b0 = torch.zeros((1, heads, seq_len, warm_extent), device=device, dtype=dtype)
                s0 = torch.zeros((1, heads, seq_len), device=device, dtype=dtype)
                go0 = torch.zeros((1, seq_len, heads, head_dim), device=device, dtype=dtype)
                da0 = torch.empty((1, heads, seq_len, head_dim), device=device, dtype=dtype).transpose(1, 2)
                out0 = torch.zeros((1, seq_len, heads, head_dim), device=device, dtype=dtype)
                lse0 = torch.zeros((1, heads, seq_len), device=device, dtype=torch.float32)
                delta0 = torch.zeros((1, heads, seq_len), device=device, dtype=torch.float32)
                dq0 = _alloc_grad_matching_layout(q0)
                db0 = torch.zeros_like(b0)
                b0_ip = torch.zeros_like(b0)
                for wide_far in (False, True):
                    for gated_far in (False, True):
                        for lse_opt in (lse0, None):
                            _launch_fwd_chunk(
                                q0,
                                k0,
                                v0,
                                b0,
                                s0,
                                first,
                                valid,
                                out0,
                                lse_opt,
                                float(scaling),
                                padded,
                                even_d,
                                input_precision,
                                gate=go0 if gated_far else None,
                                has_far=True,
                                use_wide_far=wide_far,
                            )
                    for db_far in (db0, b0_ip, None):
                        _launch_bwd_dq_chunk(
                            q0,
                            k0,
                            v0,
                            b0_ip if db_far is b0_ip else b0,
                            da0,
                            lse0,
                            delta0,
                            first,
                            valid,
                            dq0,
                            db_far,
                            float(scaling),
                            padded,
                            even_d,
                            input_precision,
                            has_far=True,
                            use_wide_far=wide_far,
                        )
                g_ip = torch.zeros_like(go0)
                for ds_opt in (None, torch.zeros_like(s0)):
                    _launch_bwd_preprocess_chunk(
                        out0,
                        go0,
                        lse0,
                        s0,
                        delta0,
                        ds_opt,
                        padded,
                        even_d,
                        gate=g_ip,
                        grad_attn_out=da0,
                        grad_gate=g_ip,
                    )
                for gated_nf in (False, True):
                    for lse_nf in (None, lse0):
                        _launch_fwd_chunk(
                            q0,
                            k0,
                            v0,
                            b0,
                            s0,
                            first_sliding,
                            valid,
                            out0,
                            lse_nf,
                            float(scaling),
                            padded,
                            even_d,
                            input_precision,
                            gate=go0 if gated_nf else None,
                            has_far=False,
                            use_wide_far=False,
                        )
                _launch_bwd_dq_chunk(
                    q0,
                    k0,
                    v0,
                    b0_ip,
                    da0,
                    lse0,
                    delta0,
                    first_sliding,
                    valid,
                    dq0,
                    b0_ip,
                    float(scaling),
                    padded,
                    even_d,
                    input_precision,
                    has_far=False,
                    use_wide_far=False,
                )
                dk0 = _alloc_grad_matching_layout(k0)
                dv0 = _alloc_grad_matching_layout(v0)
                for has_far_dkv in (False, True):
                    first_dkv = first if has_far_dkv else first_sliding
                    kv_q_end_dkv = kv_q_end if has_far_dkv else kv_q_end_sliding
                    for sg_ov in (1, None):
                        for do_arg in (da0, go0):
                            _launch_bwd_dkv_chunk(
                                q0,
                                k0,
                                v0,
                                b0,
                                do_arg,
                                lse0,
                                delta0,
                                first_dkv,
                                valid,
                                kv_q_end_dkv,
                                dk0,
                                dv0,
                                float(scaling),
                                padded,
                                even_d,
                                input_precision,
                                has_far=has_far_dkv,
                                split_g_override=sg_ov,
                            )
