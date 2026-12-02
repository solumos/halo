"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount

_BLOCK_H = 1024
_SEG_SUM_ROWS = 16
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16


# ``n_rows`` changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows"])
def _segmented_sum_offs_kernel(
    grad_ptr,
    offs_ptr,
    out_ptr,
    n_rows,
    width,
    BLOCK_W: tl.constexpr,
    ROWS: tl.constexpr,
):
    # One program per (expert, width tile): sums contiguous rows [start, end) into fp32 with zero atomics.
    expert = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < width
    start = tl.where(expert == 0, 0, tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)).to(tl.int64)
    end = tl.load(offs_ptr + expert).to(tl.int64)
    stride = tl.zeros((), dtype=tl.int64) + width
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    r = start
    while r < end:
        rows = r + tl.arange(0, ROWS)
        mask = (rows[:, None] < end) & col_mask[None, :]
        vals = tl.load(grad_ptr + rows[:, None] * stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(vals, axis=0)
        r += ROWS
    tl.store(out_ptr + expert * stride + cols, acc, mask=col_mask)


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    bias_ptr,
    eids_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        if HAS_BIAS:
            eid = tl.load(eids_ptr + src_row, mask=valid, other=0).to(tl.int64)
            vals = vals + tl.load(bias_ptr + eid * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    bias_ptr,
    eids_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    HAS_BIAS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    eid = tl.load(eids_ptr + row).to(tl.int64) if HAS_BIAS else tl.zeros((), dtype=tl.int64)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                y = y + tl.load(bias_ptr + eid * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


def sum_by_expert_offs(
    grad_out: torch.Tensor,
    offs: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Sum ``grad_out [N_sorted, W]`` over each expert's contiguous range ``[offs[e-1], offs[e])`` in fp32 without
    atomics or a dense one-hot matrix."""
    dtype = grad_out.dtype if out_dtype is None else out_dtype
    num_experts = offs.shape[0]
    width = grad_out.shape[-1]
    if grad_out.shape[0] == 0 or num_experts == 0:
        return torch.zeros((num_experts, width), device=grad_out.device, dtype=dtype)
    grad_2d = grad_out.contiguous().view(-1, width)
    if grad_2d.is_cuda:
        offs_i32 = offs.to(torch.int32).contiguous()
        out = torch.empty((num_experts, width), device=grad_2d.device, dtype=dtype)
        block_w = 64 if width <= 2880 else 128
        grid = (num_experts, triton.cdiv(width, block_w))
        _segmented_sum_offs_kernel[grid](
            grad_2d, offs_i32, out, grad_2d.shape[0], width, BLOCK_W=block_w, ROWS=_SEG_SUM_ROWS
        )
        return out
    out = torch.zeros((num_experts, width), device=grad_2d.device, dtype=dtype)
    accumulate = torch.promote_types(grad_2d.dtype, torch.float32)
    start = 0
    for expert, end in enumerate(offs.tolist()):
        if end > start:
            out[expert] = grad_2d[start:end].to(accumulate).sum(dim=0).to(dtype)
        start = end
    return out


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[r] = sum_k w[j] * (src[j] + bias[eids[j]])`` over ``j = inv_map[r, k] < len(src)``; ``w = 1``, ``bias = 0``
    when omitted."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    has_bias = bias is not None
    grid = (n_out, triton.cdiv(hidden, _BLOCK_H))
    _gather_reduce_kernel[grid](
        src,
        weight.contiguous() if weight is not None else src,
        inv_map.contiguous(),
        bias.contiguous() if has_bias else src,
        eids.contiguous() if has_bias else inv_map,
        out,
        src.shape[0],
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        HAS_BIAS=has_bias,
        BLOCK_H=_BLOCK_H,
    )
    return out


def padded_gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if bias is not None:
        accumulate = torch.promote_types(src.dtype, torch.float32)
        src = (src.to(accumulate) + bias.index_select(0, eids).to(accumulate)).to(src.dtype)
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally biased and weighted) through ``inv_map``."""
    if bias is not None and eids is None:
        raise ValueError("gather_reduce_rows requires eids when bias is provided.")
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight, bias=bias, eids=eids)
    return padded_gather_reduce(src, inv_map, weight, bias=bias, eids=eids)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * (expert_out[j] + bias[eids[j]])`` for ``j = inv_map[r, k]``. Numerically the eager
    ``(expert_out + bias[eids]) * w`` then padded gather-sum, without materializing the bias-added rows or intermediate
    bf16 rounding. ``expert_out`` is saved only when ``weights`` needs a gradient, the one gradient that reads it."""

    @staticmethod
    def forward(
        ctx,
        expert_out,
        weights,
        sorted_token_idx,
        inv_map,
        bias: torch.Tensor | None = None,
        eids: torch.Tensor | None = None,
        offs: torch.Tensor | None = None,
    ):
        if bias is not None and (eids is None or offs is None):
            raise ValueError("MoEWeightedUnpermute requires eids and offs when bias is provided.")
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        bias = bias.contiguous() if bias is not None else None
        eids = eids.contiguous() if eids is not None else None
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.has_bias = bias is not None
        ctx.bias_grad = ctx.has_bias and ctx.needs_input_grad[4]
        ctx.bias_dtype = bias.dtype if bias is not None else expert_out.dtype
        ctx.save_for_backward(
            expert_out if ctx.weight_grad else None,
            weights,
            sorted_token_idx.contiguous(),
            bias if (ctx.has_bias and ctx.weight_grad) else None,
            eids if (ctx.has_bias and ctx.weight_grad) else None,
            offs if ctx.bias_grad else None,
        )
        return gather_reduce_rows(expert_out, inv_map, weights, bias=bias, eids=eids)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx, bias, eids, offs = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            grad_weights = None
            if ctx.weight_grad:
                accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
                y = expert_out.to(accumulate)
                if ctx.has_bias:
                    y = y + bias.index_select(0, eids).to(accumulate)
                grad_weights = (gathered.to(accumulate) * y).sum(-1).to(weights.dtype)
            grad_bias = sum_by_expert_offs(grad_expert, offs, out_dtype=ctx.bias_dtype) if ctx.bias_grad else None
            return grad_expert, grad_weights, None, None, grad_bias, None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            has_bias_bwd = ctx.has_bias and ctx.weight_grad
            _weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                expert_out if ctx.weight_grad else grad_expert,
                weights,
                sorted_token_idx,
                bias if has_bias_bwd else grad_expert,
                eids if has_bias_bwd else sorted_token_idx,
                grad_expert,
                grad_weights,
                hidden,
                grad_out.stride(0),
                int(ctx.weight_grad),
                HAS_BIAS=has_bias_bwd,
                BLOCK_H=_BLOCK_H,
            )
        grad_bias = sum_by_expert_offs(grad_expert, offs, out_dtype=ctx.bias_dtype) if ctx.bias_grad else None
        return (
            grad_expert,
            grad_weights.to(weights.dtype) if ctx.weight_grad else None,
            None,
            None,
            grad_bias,
            None,
            None,
        )


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(
    num_tokens: int,
    hidden: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    num_experts: int = 0,
    with_bias: bool = False,
) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    if with_bias:
        experts = max(num_experts, 1)
        bias = torch.zeros((experts, hidden), device=device, dtype=dtype, requires_grad=True)
        eids = torch.zeros((n_sorted,), device=device, dtype=torch.long)
        offs = torch.full((experts,), n_sorted, device=device, dtype=torch.int32)
        unpermuted_biased = MoEWeightedUnpermute.apply(
            expert_out, weights, sorted_token_idx, inv_map, bias, eids, offs
        )
        torch.autograd.grad(unpermuted_biased.sum(), (expert_out, weights, bias))
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
