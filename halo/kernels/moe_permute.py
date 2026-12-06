"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_BLOCK_H = 1024
_SEG_SUM_BLOCK_W = 128
_SEG_SUM_ROWS = 16
_SEG_SUM_TARGET_ROWS = 256
_SEG_SUM_MAX_SPLITS = 32
# Up to 64 local experts, ``onehot(eids) @ grad`` stays small (<= a few MiB) and runs on cuBLAS tensor cores ~5x
# faster than a generic segmented reduction; larger local-expert counts fall back to the atomic-free Triton kernel.
_ONEHOT_GEMM_MAX_EXPERTS = 64
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16
# Tag attached to a zero-padded slice so DeepEP can unwrap its backing [rows, padded_hidden] buffer zero-copy.
_PADDED_WIRE_WIDTH_ATTR = "_halo_zero_padded_width"
_UNSET = object()


def _mark_padded_wire_tensor(buf: torch.Tensor, hidden: int) -> torch.Tensor:
    """Slice ``buf[:, :hidden]`` while tagging the zero-padded backing width so DeepEP can unwrap it zero-copy."""
    view = buf[:, :hidden]
    setattr(view, _PADDED_WIRE_WIDTH_ATTR, buf.shape[1])
    return view


def unwrap_padded_wire_tensor(tensor: torch.Tensor, hidden: int, padded_hidden: int) -> torch.Tensor | None:
    """Return the contiguous ``[rows, padded_hidden]`` buffer behind ``tensor`` if it was produced with verified zeros
    in ``[hidden:padded_hidden]``; else ``None``."""
    if getattr(tensor, _PADDED_WIRE_WIDTH_ATTR, None) != padded_hidden:
        return None
    if tensor.ndim != 2 or tensor.shape[1] != hidden or tensor.storage_offset() != 0:
        return None
    if tensor.stride() != (padded_hidden, 1):
        return None
    if tensor.untyped_storage().nbytes() < tensor.shape[0] * padded_hidden * tensor.element_size():
        return None
    return torch.as_strided(tensor, (tensor.shape[0], padded_hidden), (padded_hidden, 1), 0)


# ``n_rows`` and ``split_k`` change with dispatch size; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows", "split_k"])
def _segmented_sum_offs_kernel(
    grad_ptr,
    offs_ptr,
    out_ptr,
    n_rows,
    width,
    split_k,
    BLOCK_W: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Split-K over each expert's contiguous range [start, end) into fp32 partials with zero atomics.
    expert = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(2) * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < width
    start = tl.where(expert == 0, 0, tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)).to(tl.int64)
    end = tl.load(offs_ptr + expert).to(tl.int64)
    n_exp = end - start
    chunk = (n_exp + split_k - 1) // split_k
    seg_start = start + split_id * chunk
    seg_end = tl.minimum(end, seg_start + chunk)
    stride = tl.zeros((), dtype=tl.int64) + width
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    r = seg_start
    while r < seg_end:
        rows = r + tl.arange(0, ROWS)
        mask = (rows[:, None] < seg_end) & col_mask[None, :]
        vals = tl.load(grad_ptr + rows[:, None] * stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(vals, axis=0)
        r += ROWS
    out_row = expert * split_k + split_id
    tl.store(out_ptr + out_row * stride + cols, acc, mask=col_mask)


# ``n_src`` (the dispatch's sorted-row count) and ``out_cols`` (wire padding) stay unspecialized so one binary serves
# every dispatch size and padded width; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src", "out_cols"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    bias_ptr,
    eids_ptr,
    out_ptr,
    n_src,
    hidden,
    out_cols,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EVEN_H: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1) * BLOCK_H
    cols = col_start + tl.arange(0, BLOCK_H)
    out_mask = cols < out_cols
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if col_start < hidden:
        # Both build_inv_map and _place_kernel place all valid slots (< n_src) strictly before sentinels (== n_src),
        # so the first sentinel ends the row's reduction with zero warp divergence (row and src_row are CTA-uniform).
        if EVEN_H or (col_start + BLOCK_H <= hidden):
            k = 0
            while k < TOP_K:
                src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
                if src_row < n_src:
                    vals_in = tl.load(src_ptr + src_row * hidden + cols, eviction_policy="evict_first")
                    vals = vals_in.to(tl.float32)
                    if HAS_BIAS:
                        eid = tl.load(eids_ptr + src_row).to(tl.int64)
                        b_raw = tl.load(bias_ptr + eid * hidden + cols)
                        b = b_raw.to(vals_in.dtype).to(tl.float32)
                        # Match eager ``(expert_out + bias[eids])`` in input dtype before weighted accumulate.
                        vals = (vals + b).to(vals_in.dtype).to(tl.float32)
                    if HAS_WEIGHT:
                        vals = vals * tl.load(weight_ptr + src_row).to(tl.float32)
                    acc += vals
                    k += 1
                else:
                    k = TOP_K
        else:
            col_mask = cols < hidden
            k = 0
            while k < TOP_K:
                src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
                if src_row < n_src:
                    vals_in = tl.load(
                        src_ptr + src_row * hidden + cols, mask=col_mask, other=0.0, eviction_policy="evict_first"
                    )
                    vals = vals_in.to(tl.float32)
                    if HAS_BIAS:
                        eid = tl.load(eids_ptr + src_row).to(tl.int64)
                        b_raw = tl.load(bias_ptr + eid * hidden + cols, mask=col_mask, other=0.0)
                        b = b_raw.to(vals_in.dtype).to(tl.float32)
                        vals = (vals + b).to(vals_in.dtype).to(tl.float32)
                    if HAS_WEIGHT:
                        vals = vals * tl.load(weight_ptr + src_row).to(tl.float32)
                    acc += vals
                    k += 1
                else:
                    k = TOP_K
            acc = tl.where(col_mask, acc, 0.0)
    # Keep out_mask even when EVEN_H is True: padded out_cols (e.g. 2048 -> 2304) can be non-multiple of BLOCK_H.
    tl.store(out_ptr + row * out_cols + cols, acc, mask=out_mask, eviction_policy="evict_first")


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
    EVEN_H: tl.constexpr = False,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    eid = tl.load(eids_ptr + row).to(tl.int64) if HAS_BIAS else tl.zeros((), dtype=tl.int64)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        if EVEN_H or (start + BLOCK_H <= hidden):
            grad = tl.load(grad_out_ptr + token * grad_out_stride + cols).to(tl.float32)
            tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, eviction_policy="evict_first")
            if weight_grad:
                y_in = tl.load(expert_out_ptr + row * hidden + cols, eviction_policy="evict_first")
                y = y_in.to(tl.float32)
                if HAS_BIAS:
                    b = tl.load(bias_ptr + eid * hidden + cols).to(y_in.dtype).to(tl.float32)
                    y = (y + b).to(y_in.dtype).to(tl.float32)
                dot += grad * y
        else:
            mask = cols < hidden
            grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask, eviction_policy="evict_first")
            if weight_grad:
                y_in = tl.load(
                    expert_out_ptr + row * hidden + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                )
                y = y_in.to(tl.float32)
                if HAS_BIAS:
                    b = tl.load(bias_ptr + eid * hidden + cols, mask=mask, other=0.0).to(y_in.dtype).to(tl.float32)
                    y = (y + b).to(y_in.dtype).to(tl.float32)
                dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


def sum_by_expert_offs(
    grad_out: torch.Tensor,
    offs: torch.Tensor,
    *,
    eids: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Sum ``grad_out [N_sorted, W]`` over each expert's contiguous range ``[offs[e-1], offs[e])`` in fp32 without
    atomics. Uses cuBLAS ``onehot(eids) @ grad_out`` on CUDA up to ``_ONEHOT_GEMM_MAX_EXPERTS`` local experts and the
    split-K Triton segmented sum beyond that (or when ``eids`` is omitted)."""
    dtype = grad_out.dtype if out_dtype is None else out_dtype
    num_experts = offs.shape[0]
    width = grad_out.shape[-1]
    if grad_out.numel() == 0 or num_experts == 0:
        return torch.zeros((num_experts, width), device=grad_out.device, dtype=dtype)
    grad_2d = grad_out.contiguous().view(-1, width)
    if grad_2d.is_cuda:
        # Restrict cuBLAS onehot GEMM to bf16->bf16 (fp32 tensor-core accumulate): fp16 can overflow 65504,
        # bf16->fp32 would truncate to bf16 before casting, and fp32 uses TF32 under default matmul flags.
        if eids is not None and num_experts <= _ONEHOT_GEMM_MAX_EXPERTS and grad_2d.dtype == dtype == torch.bfloat16:
            with torch.profiler.record_function("expert_bias_onehot_gemm"):
                onehot = (torch.arange(num_experts, device=grad_2d.device).unsqueeze(1) == eids).to(grad_2d.dtype)
                return onehot @ grad_2d
        offs_i32 = offs.to(torch.int32).contiguous()
        n_rows = grad_2d.shape[0]
        split_k = min(_SEG_SUM_MAX_SPLITS, max(1, n_rows // max(num_experts * _SEG_SUM_TARGET_ROWS, 1)))
        # Always write fp32 partials so one compiled binary serves every split_k and bias dtype (bf16 and fp32).
        partials = torch.empty((num_experts, split_k, width), device=grad_2d.device, dtype=torch.float32)
        gz = triton.cdiv(width, _SEG_SUM_BLOCK_W)
        dev_idx = (
            -1
            if grad_2d.device.type != "cuda"
            else (torch.cuda.current_device() if grad_2d.device.index is None else grad_2d.device.index)
        )
        align_or = ((grad_2d.data_ptr() | offs_i32.data_ptr() | partials.data_ptr()) & 15) | (
            (n_rows | width | split_k) >> 31
        )
        key = (_segmented_sum_offs_kernel, dev_idx, grad_2d.dtype, width, _SEG_SUM_BLOCK_W, _SEG_SUM_ROWS)
        runtime_args = (grad_2d, offs_i32, partials, n_rows, width, split_k)
        if not try_direct_launch(
            _segmented_sum_offs_kernel, num_experts, split_k, gz, key, dev_idx, align_or, runtime_args
        ):
            launch_triton_kernel(
                _segmented_sum_offs_kernel,
                (num_experts, split_k, gz),
                key,
                dev_idx,
                align_or,
                runtime_args,
                {"BLOCK_W": _SEG_SUM_BLOCK_W, "ROWS": _SEG_SUM_ROWS},
            )
        reduced = partials.sum(dim=1) if split_k > 1 else partials.squeeze(1)
        return reduced.to(dtype)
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
    padded_hidden: int | None = None,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[r] = sum_k w[j] * (src[j] + bias[eids[j]])`` over ``j = inv_map[r, k] < len(src)``; ``w = 1``, ``bias = 0``
    when omitted. When ``padded_hidden > hidden``, allocates ``[n_out, padded_hidden]``, zeroes ``[hidden:padded_hidden]``
    in the same kernel pass, and returns the tagged ``[:, :hidden]`` view for zero-copy DeepEP wire consumption."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out_cols = padded_hidden if (padded_hidden is not None and padded_hidden > hidden) else hidden
    buf = torch.empty((n_out, out_cols), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return _mark_padded_wire_tensor(buf, hidden) if out_cols > hidden else buf
    src = src.contiguous()
    has_weight = weight is not None
    has_bias = bias is not None
    weight_c = weight.contiguous() if has_weight else src
    inv_map_c = inv_map.contiguous()
    bias_c = bias.contiguous() if has_bias else src
    eids_c = eids.contiguous() if has_bias else inv_map_c
    n_src = src.shape[0]
    gy = triton.cdiv(out_cols, _BLOCK_H)
    dev_idx = (
        -1
        if src.device.type != "cuda"
        else (torch.cuda.current_device() if src.device.index is None else src.device.index)
    )
    align_or = (
        (
            src.data_ptr()
            | weight_c.data_ptr()
            | inv_map_c.data_ptr()
            | bias_c.data_ptr()
            | eids_c.data_ptr()
            | buf.data_ptr()
        )
        & 15
    ) | ((n_src | hidden | out_cols) >> 31)
    key = (
        _gather_reduce_kernel,
        dev_idx,
        src.dtype,
        weight_c.dtype,
        inv_map_c.dtype,
        bias_c.dtype,
        eids_c.dtype,
        hidden,
        top_k,
        has_weight,
        has_bias,
        _BLOCK_H,
    )
    runtime_args = (src, weight_c, inv_map_c, bias_c, eids_c, buf, n_src, hidden, out_cols)
    if not try_direct_launch(_gather_reduce_kernel, n_out, gy, 1, key, dev_idx, align_or, runtime_args):
        launch_triton_kernel(
            _gather_reduce_kernel,
            (n_out, gy),
            key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "TOP_K": top_k,
                "HAS_WEIGHT": has_weight,
                "HAS_BIAS": has_bias,
                "BLOCK_H": _BLOCK_H,
                "EVEN_H": (hidden % _BLOCK_H) == 0,
            },
        )
    return _mark_padded_wire_tensor(buf, hidden) if out_cols > hidden else buf


def padded_gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    padded_hidden: int | None = None,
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
    out = torch.cat([src, pad], 0)[inv_map].sum(dim=1)
    hidden = src.shape[1]
    if padded_hidden is not None and padded_hidden > hidden:
        buf = out.new_zeros((out.shape[0], padded_hidden))
        buf[:, :hidden].copy_(out)
        return _mark_padded_wire_tensor(buf, hidden)
    return out


def gather_reduce_rows(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    padded_hidden: int | None = None,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally biased and weighted) through ``inv_map``."""
    if bias is not None and eids is None:
        raise ValueError("gather_reduce_rows requires eids when bias is provided.")
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight, padded_hidden=padded_hidden, bias=bias, eids=eids)
    return padded_gather_reduce(src, inv_map, weight, padded_hidden=padded_hidden, bias=bias, eids=eids)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        padded_hidden: int | None | object = _UNSET,
    ):
        ctx.save_for_backward(inv_map)
        ctx.has_padded_arg = padded_hidden is not _UNSET
        ctx.padded_hidden = padded_hidden if ctx.has_padded_arg else None
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        grad_tokens = gather_reduce_rows(grad_sorted, inv_map, padded_hidden=ctx.padded_hidden)
        if ctx.has_padded_arg:
            return grad_tokens, None, None, None
        return grad_tokens, None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * (expert_out[j] + bias[eids[j]])`` for ``j = inv_map[r, k]``, optionally emitting a
    tagged zero-padded backing buffer so DeepEP combine reads it zero-copy. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    @staticmethod
    def forward(
        ctx,
        expert_out,
        weights,
        sorted_token_idx,
        inv_map,
        padded_hidden: int | None | object = _UNSET,
        bias: torch.Tensor | None | object = _UNSET,
        eids: torch.Tensor | None | object = _UNSET,
        offs: torch.Tensor | None | object = _UNSET,
    ):
        has_padded_arg = padded_hidden is not _UNSET
        has_bias_args = bias is not _UNSET
        eff_padded = padded_hidden if has_padded_arg else None
        eff_bias = bias if has_bias_args else None
        eff_eids = eids if eids is not _UNSET else None
        eff_offs = offs if offs is not _UNSET else None
        if eff_bias is not None and (eff_eids is None or eff_offs is None):
            raise ValueError("MoEWeightedUnpermute requires eids and offs when bias is provided.")
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        eff_bias = eff_bias.contiguous() if eff_bias is not None else None
        eff_eids = eff_eids.contiguous() if eff_eids is not None else None
        ctx.hidden = expert_out.shape[-1]
        ctx.num_inputs = len(ctx.needs_input_grad)
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.has_bias = eff_bias is not None
        ctx.bias_grad = ctx.has_bias and ctx.needs_input_grad[5]
        ctx.bias_dtype = eff_bias.dtype if eff_bias is not None else expert_out.dtype
        ctx.save_for_backward(
            expert_out if ctx.weight_grad else None,
            weights,
            sorted_token_idx.contiguous(),
            eff_bias if (ctx.has_bias and ctx.weight_grad) else None,
            eff_eids if (ctx.has_bias and (ctx.weight_grad or ctx.bias_grad)) else None,
            eff_offs if ctx.bias_grad else None,
        )
        return gather_reduce_rows(expert_out, inv_map, weights, padded_hidden=eff_padded, bias=eff_bias, eids=eff_eids)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx, bias, eids, offs = ctx.saved_tensors
        hidden = ctx.hidden
        if not grad_out.is_cuda:
            grad_in = grad_out if grad_out.shape[-1] == hidden else grad_out[:, :hidden]
            gathered = grad_in.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            grad_weights = None
            if ctx.weight_grad:
                accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
                if ctx.has_bias:
                    y = (expert_out + bias.index_select(0, eids).to(expert_out.dtype)).to(accumulate)
                else:
                    y = expert_out.to(accumulate)
                grad_weights = (gathered.to(accumulate) * y).sum(-1).to(weights.dtype)
            grad_bias = (
                sum_by_expert_offs(grad_expert, offs, eids=eids, out_dtype=ctx.bias_dtype) if ctx.bias_grad else None
            )
            return (grad_expert, grad_weights, None, None, None, grad_bias, None, None)[: ctx.num_inputs]
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted = sorted_token_idx.shape[0]
        # Under EP the gradient arrives either as a row-strided view or full wire-padded buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            has_bias_bwd = ctx.has_bias and ctx.weight_grad
            # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
            exp_buf = expert_out if ctx.weight_grad else grad_expert
            bias_buf = bias if has_bias_bwd else grad_expert
            eids_buf = eids if has_bias_bwd else sorted_token_idx
            grad_out_stride = grad_out.stride(0)
            dev_idx = (
                -1
                if grad_out.device.type != "cuda"
                else (torch.cuda.current_device() if grad_out.device.index is None else grad_out.device.index)
            )
            align_or = (
                (
                    grad_out.data_ptr()
                    | exp_buf.data_ptr()
                    | weights.data_ptr()
                    | sorted_token_idx.data_ptr()
                    | bias_buf.data_ptr()
                    | eids_buf.data_ptr()
                    | grad_expert.data_ptr()
                    | grad_weights.data_ptr()
                )
                & 15
            ) | ((hidden | grad_out_stride) >> 31)
            key = (
                _weighted_unpermute_bwd_kernel,
                dev_idx,
                grad_out.dtype,
                exp_buf.dtype,
                weights.dtype,
                sorted_token_idx.dtype,
                bias_buf.dtype,
                eids_buf.dtype,
                hidden,
                has_bias_bwd,
                _BLOCK_H,
            )
            runtime_args = (
                grad_out,
                exp_buf,
                weights,
                sorted_token_idx,
                bias_buf,
                eids_buf,
                grad_expert,
                grad_weights,
                hidden,
                grad_out_stride,
                int(ctx.weight_grad),
            )
            if not try_direct_launch(
                _weighted_unpermute_bwd_kernel, n_sorted, 1, 1, key, dev_idx, align_or, runtime_args
            ):
                launch_triton_kernel(
                    _weighted_unpermute_bwd_kernel,
                    (n_sorted,),
                    key,
                    dev_idx,
                    align_or,
                    runtime_args,
                    {
                        "HAS_BIAS": has_bias_bwd,
                        "BLOCK_H": _BLOCK_H,
                        "EVEN_H": (hidden % _BLOCK_H) == 0,
                    },
                )
        grad_w = grad_weights.to(weights.dtype) if ctx.weight_grad else None
        grad_bias = (
            sum_by_expert_offs(grad_expert, offs, eids=eids, out_dtype=ctx.bias_dtype) if ctx.bias_grad else None
        )
        return (grad_expert, grad_w, None, None, None, grad_bias, None, None)[: ctx.num_inputs]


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
    padded_hidden: int | None = None,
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
    if padded_hidden is not None and padded_hidden > hidden:
        permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map, padded_hidden)
        unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map, padded_hidden)
    else:
        permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
        unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    if with_bias:
        experts = max(num_experts, 1)
        bias = torch.zeros((experts, hidden), device=device, dtype=dtype, requires_grad=True)
        eids = torch.zeros((n_sorted,), device=device, dtype=torch.long)
        offs = torch.full((experts,), n_sorted, device=device, dtype=torch.int32)
        unpermuted_biased = MoEWeightedUnpermute.apply(
            expert_out, weights, sorted_token_idx, inv_map, padded_hidden, bias, eids, offs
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
