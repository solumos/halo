"""Sync-free integer histograms for MoE routing. ``torch.bincount`` sizes its output from the largest index, so CUDA
reads that value back to the host, a full device sync per MoE layer per forward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_MAX_PRIVATIZED_BINS = 512
_MIN_PRIVATIZED_BINS = 16
_PRIVATIZED_BLOCK_N = 4096
_SCATTER_BLOCK_N = 1024
_TRITON_OUT_DTYPES = (torch.float32, torch.int64, torch.int32)
_TRITON_INDEX_DTYPES = (torch.int16, torch.int32, torch.int64)


@triton.jit(do_not_specialize=["n_elements"])
def _privatized_histogram_kernel(
    idx_ptr,
    out_ptr,
    n_elements,
    size,
    BLOCK_N: tl.constexpr,
    NUM_BINS: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Block-local ``tl.histogram`` reduced once per CTA into ``out_ptr``, avoiding L2 atomic contention on MoE
    expert counts without copying indices to int64 or allocating a ones tensor."""
    base = tl.program_id(0).to(tl.int64) * BLOCK_N
    offs = base + tl.arange(0, BLOCK_N)
    if base + BLOCK_N <= n_elements:
        idx = tl.load(idx_ptr + offs, eviction_policy="evict_first").to(tl.int32)
        counts = tl.histogram(idx, NUM_BINS)
    else:
        mask = offs < n_elements
        idx = tl.load(idx_ptr + offs, mask=mask, other=0, eviction_policy="evict_first").to(tl.int32)
        counts = tl.histogram(idx, NUM_BINS, mask=mask)
    bins = tl.arange(0, NUM_BINS)
    tl.atomic_add(out_ptr + bins, counts.to(OUT_DTYPE), mask=bins < size)


@triton.jit(do_not_specialize=["n_elements"])
def _scatter_histogram_kernel(
    idx_ptr,
    weights_ptr,
    out_ptr,
    n_elements,
    BLOCK_N: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Single-pass atomic scatter-add over arbitrary integer indices with implicit unit weights when unweighted."""
    base = tl.program_id(0).to(tl.int64) * BLOCK_N
    offs = base + tl.arange(0, BLOCK_N)
    mask = offs < n_elements
    idx = tl.load(idx_ptr + offs, mask=mask, other=0, eviction_policy="evict_first").to(tl.int64)
    if HAS_WEIGHTS:
        vals = tl.load(weights_ptr + offs, mask=mask, other=0, eviction_policy="evict_first").to(OUT_DTYPE)
    else:
        vals = tl.full([BLOCK_N], 1, OUT_DTYPE)
    tl.atomic_add(out_ptr + idx, vals, mask=mask)


def _triton_dtype(dtype: torch.dtype):
    if dtype is torch.float32:
        return tl.float32
    if dtype is torch.int64:
        return tl.int64
    return tl.int32


def _supports_triton(indices: torch.Tensor, out: torch.Tensor, size: int, weights: torch.Tensor | None) -> bool:
    if not indices.is_cuda or not out.is_cuda or size <= 0 or not out.is_contiguous():
        return False
    if indices.dtype not in _TRITON_INDEX_DTYPES or out.dtype not in _TRITON_OUT_DTYPES:
        return False
    if weights is not None and (not weights.is_cuda or weights.numel() != indices.numel()):
        return False
    # Weighted fp32 atomic adds are non-associative; fall back in deterministic mode.
    return not (torch.are_deterministic_algorithms_enabled() and weights is not None and out.dtype.is_floating_point)


def _triton_histogram_into(
    out: torch.Tensor, indices: torch.Tensor, size: int, weights: torch.Tensor | None
) -> torch.Tensor:
    n_elements = indices.numel()
    if n_elements == 0:
        return out
    flat = indices if indices.is_contiguous() else indices.contiguous()
    tl_dtype = _triton_dtype(out.dtype)
    dev_idx = (flat.device.index or 0) if flat.is_cuda else -1
    if weights is None and size <= _MAX_PRIVATIZED_BINS:
        num_bins = max(_MIN_PRIVATIZED_BINS, triton.next_power_of_2(size))
        gx = triton.cdiv(n_elements, _PRIVATIZED_BLOCK_N)
        align_or = ((flat.data_ptr() | out.data_ptr()) & 15) | (n_elements >> 31)
        key = (_privatized_histogram_kernel, dev_idx, flat.dtype, out.dtype, size, num_bins)
        args = (flat, out, n_elements, size)
        if not try_direct_launch(_privatized_histogram_kernel, gx, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _privatized_histogram_kernel,
                (gx,),
                key,
                dev_idx,
                align_or,
                args,
                {"BLOCK_N": _PRIVATIZED_BLOCK_N, "NUM_BINS": num_bins, "OUT_DTYPE": tl_dtype, "num_warps": 4},
            )
        return out
    w_flat = flat if weights is None else (weights if weights.is_contiguous() else weights.contiguous())
    has_weights = weights is not None
    gx = triton.cdiv(n_elements, _SCATTER_BLOCK_N)
    align_or = ((flat.data_ptr() | w_flat.data_ptr() | out.data_ptr()) & 15) | (n_elements >> 31)
    key = (_scatter_histogram_kernel, dev_idx, flat.dtype, w_flat.dtype, out.dtype, has_weights)
    args = (flat, w_flat, out, n_elements)
    if not try_direct_launch(_scatter_histogram_kernel, gx, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _scatter_histogram_kernel,
            (gx,),
            key,
            dev_idx,
            align_or,
            args,
            {"BLOCK_N": _SCATTER_BLOCK_N, "HAS_WEIGHTS": has_weights, "OUT_DTYPE": tl_dtype, "num_warps": 4},
        )
    return out


def _eager_bincount(
    indices: torch.Tensor, size: int, dtype: torch.dtype, weights: torch.Tensor | None
) -> torch.Tensor:
    flat = indices.flatten().long()
    counts = torch.zeros(size, dtype=dtype, device=flat.device)
    occurrences = torch.ones_like(flat, dtype=dtype) if weights is None else weights.flatten().to(dtype)
    counts.scatter_add_(0, flat, occurrences)
    return counts


def sync_free_bincount(
    indices: torch.Tensor, size: int, *, dtype: torch.dtype = torch.float32, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """The caller filters out-of-range values, which ``scatter_add_`` would write out of bounds. ``dtype`` is fp32
    where counts feed metric math, int64 where they become offsets (integer adds are exactly associative)."""
    counts = torch.zeros(size, dtype=dtype, device=indices.device)
    if _supports_triton(indices, counts, size, weights):
        return _triton_histogram_into(counts, indices, size, weights)
    if indices.numel() == 0:
        return counts
    return _eager_bincount(indices, size, dtype, weights)


def accumulate_bincount(
    counter: torch.Tensor | None, indices: torch.Tensor, size: int, *, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """``counter`` is ``None`` until the first forward that routes and is added into in place afterwards."""
    if counter is None:
        return sync_free_bincount(indices, size, weights=weights)
    if _supports_triton(indices, counter, size, weights):
        return _triton_histogram_into(counter, indices, size, weights)
    counts = _eager_bincount(indices, size, counter.dtype, weights)
    return counter.add_(counts)
