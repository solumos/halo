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
_TRITON_MASK_DTYPES = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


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
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < n_elements
    idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int32)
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
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < n_elements
    idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
    if HAS_WEIGHTS:
        vals = tl.load(weights_ptr + offs, mask=mask, other=0).to(OUT_DTYPE)
    else:
        vals = tl.full([BLOCK_N], 1, OUT_DTYPE)
    tl.atomic_add(out_ptr + idx, vals, mask=mask)


@triton.jit(do_not_specialize=["n_elements", "num_tokens"])
def _privatized_repeated_masked_histogram_kernel(
    idx_ptr,
    mask_ptr,
    out_ptr,
    n_elements,
    num_tokens,
    top_k,
    size,
    BLOCK_N: tl.constexpr,
    NUM_BINS: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Block-local ``tl.histogram`` over ``[L, T, top_k]`` indices filtered by a length-``T`` binary mask."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    in_bounds = offs < n_elements
    tok_idx = (offs // top_k) % num_tokens
    idx = tl.load(idx_ptr + offs, mask=in_bounds, other=0).to(tl.int32)
    keep = in_bounds & (tl.load(mask_ptr + tok_idx, mask=in_bounds, other=0) != 0)
    counts = tl.histogram(idx, NUM_BINS, mask=keep)
    bins = tl.arange(0, NUM_BINS)
    tl.atomic_add(out_ptr + bins, counts.to(OUT_DTYPE), mask=bins < size)


@triton.jit(do_not_specialize=["n_elements", "num_tokens"])
def _scatter_repeated_masked_histogram_kernel(
    idx_ptr,
    mask_ptr,
    out_ptr,
    n_elements,
    num_tokens,
    top_k,
    BLOCK_N: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Single-pass atomic scatter-add over ``[L, T, top_k]`` indices filtered by a length-``T`` binary mask."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    in_bounds = offs < n_elements
    tok_idx = (offs // top_k) % num_tokens
    idx = tl.load(idx_ptr + offs, mask=in_bounds, other=0).to(tl.int64)
    keep = in_bounds & (tl.load(mask_ptr + tok_idx, mask=in_bounds, other=0) != 0)
    vals = tl.full([BLOCK_N], 1, OUT_DTYPE)
    tl.atomic_add(out_ptr + idx, vals, mask=keep)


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


def _supports_triton_masked(indices: torch.Tensor, mask: torch.Tensor, out: torch.Tensor, size: int) -> bool:
    if (
        not indices.is_cuda
        or not mask.is_cuda
        or not out.is_cuda
        or mask.device != indices.device
        or out.device != indices.device
        or size <= 0
        or not out.is_contiguous()
    ):
        return False
    return (
        indices.dtype in _TRITON_INDEX_DTYPES and mask.dtype in _TRITON_MASK_DTYPES and out.dtype in _TRITON_OUT_DTYPES
    )


def _triton_masked_histogram_into(
    out: torch.Tensor, indices: torch.Tensor, mask: torch.Tensor, size: int
) -> torch.Tensor:
    n_elements = indices.numel()
    num_tokens = mask.numel()
    if n_elements == 0 or num_tokens == 0:
        return out
    top_k = indices.shape[-1]
    flat = indices if indices.is_contiguous() else indices.contiguous()
    mask_flat = mask.reshape(-1)
    mask_flat = mask_flat if mask_flat.is_contiguous() else mask_flat.contiguous()
    # View bool masks as uint8 (zero-copy) so Triton loads an integer lane on every backend and interpreter.
    if mask_flat.dtype is torch.bool:
        mask_flat = mask_flat.view(torch.uint8)
    tl_dtype = _triton_dtype(out.dtype)
    if size <= _MAX_PRIVATIZED_BINS:
        gx = triton.cdiv(n_elements, _PRIVATIZED_BLOCK_N)
        dev_idx = (flat.device.index or 0) if flat.device.type == "cuda" else -1
        key = (
            _privatized_repeated_masked_histogram_kernel,
            dev_idx,
            flat.dtype,
            mask_flat.dtype,
            out.dtype,
            top_k,
            size,
        )
        align_or = ((flat.data_ptr() | mask_flat.data_ptr() | out.data_ptr()) & 15) | ((n_elements | num_tokens) >> 31)
        args = (flat, mask_flat, out, n_elements, num_tokens, top_k, size)
        if not try_direct_launch(_privatized_repeated_masked_histogram_kernel, gx, 1, 1, key, dev_idx, align_or, args):
            num_bins = max(_MIN_PRIVATIZED_BINS, triton.next_power_of_2(size))
            launch_triton_kernel(
                _privatized_repeated_masked_histogram_kernel,
                (gx,),
                key,
                dev_idx,
                align_or,
                args,
                {"BLOCK_N": _PRIVATIZED_BLOCK_N, "NUM_BINS": num_bins, "OUT_DTYPE": tl_dtype},
            )
        return out
    gx = triton.cdiv(n_elements, _SCATTER_BLOCK_N)
    dev_idx = (flat.device.index or 0) if flat.device.type == "cuda" else -1
    key = (_scatter_repeated_masked_histogram_kernel, dev_idx, flat.dtype, mask_flat.dtype, out.dtype, top_k)
    align_or = ((flat.data_ptr() | mask_flat.data_ptr() | out.data_ptr()) & 15) | (
        (n_elements | num_tokens | top_k) >> 31
    )
    args = (flat, mask_flat, out, n_elements, num_tokens, top_k)
    if not try_direct_launch(_scatter_repeated_masked_histogram_kernel, gx, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _scatter_repeated_masked_histogram_kernel,
            (gx,),
            key,
            dev_idx,
            align_or,
            args,
            {"BLOCK_N": _SCATTER_BLOCK_N, "OUT_DTYPE": tl_dtype},
        )
    return out


def _triton_histogram_into(
    out: torch.Tensor, indices: torch.Tensor, size: int, weights: torch.Tensor | None
) -> torch.Tensor:
    n_elements = indices.numel()
    if n_elements == 0:
        return out
    flat = indices if indices.is_contiguous() else indices.contiguous()
    tl_dtype = _triton_dtype(out.dtype)
    if weights is None and size <= _MAX_PRIVATIZED_BINS:
        gx = triton.cdiv(n_elements, _PRIVATIZED_BLOCK_N)
        dev_idx = (flat.device.index or 0) if flat.device.type == "cuda" else -1
        key = (_privatized_histogram_kernel, dev_idx, flat.dtype, out.dtype, size)
        align_or = ((flat.data_ptr() | out.data_ptr()) & 15) | (n_elements >> 31)
        args = (flat, out, n_elements, size)
        if not try_direct_launch(_privatized_histogram_kernel, gx, 1, 1, key, dev_idx, align_or, args):
            num_bins = max(_MIN_PRIVATIZED_BINS, triton.next_power_of_2(size))
            launch_triton_kernel(
                _privatized_histogram_kernel,
                (gx,),
                key,
                dev_idx,
                align_or,
                args,
                {"BLOCK_N": _PRIVATIZED_BLOCK_N, "NUM_BINS": num_bins, "OUT_DTYPE": tl_dtype},
            )
        return out
    w_flat = flat if weights is None else (weights if weights.is_contiguous() else weights.contiguous())
    gx = triton.cdiv(n_elements, _SCATTER_BLOCK_N)
    dev_idx = (flat.device.index or 0) if flat.device.type == "cuda" else -1
    has_weights = weights is not None
    key = (_scatter_histogram_kernel, dev_idx, flat.dtype, w_flat.dtype, out.dtype, has_weights)
    align_or = ((flat.data_ptr() | w_flat.data_ptr() | out.data_ptr()) & 15) | (n_elements >> 31)
    args = (flat, w_flat, out, n_elements)
    if not try_direct_launch(_scatter_histogram_kernel, gx, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _scatter_histogram_kernel,
            (gx,),
            key,
            dev_idx,
            align_or,
            args,
            {"BLOCK_N": _SCATTER_BLOCK_N, "HAS_WEIGHTS": has_weights, "OUT_DTYPE": tl_dtype},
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


def sync_free_masked_bincount(
    indices: torch.Tensor, mask: torch.Tensor, size: int, *, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Count ``indices`` of shape ``(..., top_k)`` filtered by a binary ``mask`` of ``T`` tokens repeated across the
    leading rows (e.g. ``[L * T, top_k]`` routing selections across ``L`` layers) without ``repeat_interleave``."""
    if indices.ndim < 2:
        raise ValueError(f"sync_free_masked_bincount expects indices with ndim >= 2, got shape {tuple(indices.shape)}")
    top_k = indices.shape[-1]
    num_tokens = mask.numel()
    counts = torch.zeros(size, dtype=dtype, device=indices.device)
    if indices.numel() == 0 or num_tokens == 0:
        return counts
    if top_k <= 0 or indices.numel() % (num_tokens * top_k) != 0:
        raise ValueError(
            f"sync_free_masked_bincount indices shape {tuple(indices.shape)} is not a multiple of "
            f"mask tokens ({num_tokens}) * top_k ({top_k})"
        )
    if _supports_triton_masked(indices, mask, counts, size):
        return _triton_masked_histogram_into(counts, indices, mask, size)
    flat_idx = indices.reshape(-1, top_k)
    repeats = flat_idx.shape[0] // num_tokens
    keep = (mask.reshape(-1) != 0).to(device=indices.device, dtype=dtype)
    weights = keep.repeat(repeats).repeat_interleave(top_k)
    return _eager_bincount(flat_idx, size, dtype, weights)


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
