"""Fused Triton sink scaling and ``[B, H, Q, D] -> [B, Q, H, D]`` transpose for Inkling 2's attention output.

Applies ``out * sigmoid(lse - sink)`` in fp32 registers and writes directly in token-major layout, avoiding the
intermediate fp32 tensors and separate contiguous transpose of the eager post-processing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def supports_fused_sink_scale(*tensors: torch.Tensor) -> bool:
    return all(t.is_cuda and t.dtype in _SUPPORTED_DTYPES for t in tensors)


@triton.jit(
    do_not_specialize=[
        "batch",
        "heads",
        "seq_len",
        "head_dim",
        "out_stride_b",
        "out_stride_h",
        "out_stride_q",
        "lse_stride_b",
        "lse_stride_h",
        "lse_stride_q",
        "sink_stride_b",
        "sink_stride_h",
        "sink_stride_q",
    ]
)
def _sink_scale_transpose_fwd_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    res_ptr,
    batch,
    heads,
    seq_len,
    head_dim,
    out_stride_b,
    out_stride_h,
    out_stride_q,
    lse_stride_b,
    lse_stride_h,
    lse_stride_q,
    sink_stride_b,
    sink_stride_h,
    sink_stride_q,
    BLOCK_D: tl.constexpr,
):
    bhq = tl.program_id(0).to(tl.int64)
    q = bhq % seq_len
    bh = bhq // seq_len
    h = bh % heads
    b = bh // heads

    lse = tl.load(lse_ptr + b * lse_stride_b + h * lse_stride_h + q * lse_stride_q).to(tl.float32)
    sink = tl.load(sinks_ptr + b * sink_stride_b + h * sink_stride_h + q * sink_stride_q).to(tl.float32)
    is_neg_inf = lse == float("-inf")
    share = tl.where(is_neg_inf, 0.0, tl.sigmoid(lse - sink))

    d = tl.arange(0, BLOCK_D)
    d_in = d < head_dim
    val = tl.load(out_ptr + b * out_stride_b + h * out_stride_h + q * out_stride_q + d, mask=d_in, other=0.0).to(
        tl.float32
    )
    res_off = ((b * seq_len + q) * heads + h) * head_dim + d
    scaled = tl.where(is_neg_inf, 0.0, val * share)
    tl.store(res_ptr + res_off, scaled.to(res_ptr.dtype.element_ty), mask=d_in)


@triton.jit(
    do_not_specialize=[
        "batch",
        "heads",
        "seq_len",
        "head_dim",
        "out_stride_b",
        "out_stride_h",
        "out_stride_q",
        "lse_stride_b",
        "lse_stride_h",
        "lse_stride_q",
        "sink_stride_b",
        "sink_stride_h",
        "sink_stride_q",
    ]
)
def _sink_scale_transpose_bwd_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    grad_res_ptr,
    grad_out_ptr,
    grad_lse_ptr,
    grad_sinks_ptr,
    batch,
    heads,
    seq_len,
    head_dim,
    out_stride_b,
    out_stride_h,
    out_stride_q,
    lse_stride_b,
    lse_stride_h,
    lse_stride_q,
    sink_stride_b,
    sink_stride_h,
    sink_stride_q,
    COMPUTE_DOUT: tl.constexpr,
    COMPUTE_DLSE: tl.constexpr,
    COMPUTE_DSINK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bhq = tl.program_id(0).to(tl.int64)
    q = bhq % seq_len
    bh = bhq // seq_len
    h = bh % heads
    b = bh // heads

    lse = tl.load(lse_ptr + b * lse_stride_b + h * lse_stride_h + q * lse_stride_q).to(tl.float32)
    sink = tl.load(sinks_ptr + b * sink_stride_b + h * sink_stride_h + q * sink_stride_q).to(tl.float32)
    is_neg_inf = lse == float("-inf")
    share = tl.where(is_neg_inf, 0.0, tl.sigmoid(lse - sink))

    d = tl.arange(0, BLOCK_D)
    d_in = d < head_dim
    res_off = ((b * seq_len + q) * heads + h) * head_dim + d
    dy = tl.load(grad_res_ptr + res_off, mask=d_in, other=0.0).to(tl.float32)

    if COMPUTE_DOUT:
        out_off = ((b * heads + h) * seq_len + q) * head_dim + d
        dout = tl.where(is_neg_inf, 0.0, dy * share)
        tl.store(grad_out_ptr + out_off, dout.to(grad_out_ptr.dtype.element_ty), mask=d_in)

    if COMPUTE_DLSE or COMPUTE_DSINK:
        val = tl.load(out_ptr + b * out_stride_b + h * out_stride_h + q * out_stride_q + d, mask=d_in, other=0.0).to(
            tl.float32
        )
        dot = tl.sum(dy * val, axis=0)
        ds = tl.where(is_neg_inf, 0.0, dot * share * (1.0 - share))
        scalar_off = (b * heads + h) * seq_len + q
        if COMPUTE_DLSE:
            tl.store(grad_lse_ptr + scalar_off, ds.to(grad_lse_ptr.dtype.element_ty))
        if COMPUTE_DSINK:
            tl.store(grad_sinks_ptr + scalar_off, (-ds).to(grad_sinks_ptr.dtype.element_ty))


class _FusedSinkScaleTranspose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
        batch, heads, seq_len, head_dim = out.shape
        if out.stride(-1) != 1:
            out = out.contiguous()
        sinks_3d = sinks.squeeze(-1)
        res = torch.empty((batch, seq_len, heads, head_dim), device=out.device, dtype=out.dtype)
        total = batch * heads * seq_len
        if total > 0 and head_dim > 0:
            _sink_scale_transpose_fwd_kernel[(total,)](
                out,
                lse,
                sinks_3d,
                res,
                batch,
                heads,
                seq_len,
                head_dim,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                sinks_3d.stride(0),
                sinks_3d.stride(1),
                sinks_3d.stride(2),
                BLOCK_D=triton.next_power_of_2(head_dim),
            )
        ctx.save_for_backward(out, lse, sinks_3d)
        ctx.sinks_shape = sinks.shape
        return res

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res: torch.Tensor):
        out, lse, sinks_3d = ctx.saved_tensors
        batch, heads, seq_len, head_dim = out.shape
        grad_res_c = grad_res.contiguous()
        need_dout = ctx.needs_input_grad[0]
        need_dlse = ctx.needs_input_grad[1]
        need_dsink = ctx.needs_input_grad[2]

        total = batch * heads * seq_len
        alloc_scalar = torch.empty if (total > 0 and head_dim > 0) else torch.zeros
        grad_out = (
            torch.empty((batch, heads, seq_len, head_dim), device=out.device, dtype=out.dtype) if need_dout else None
        )
        grad_lse = alloc_scalar((batch, heads, seq_len), device=lse.device, dtype=lse.dtype) if need_dlse else None
        grad_sinks = (
            alloc_scalar((batch, heads, seq_len), device=sinks_3d.device, dtype=sinks_3d.dtype) if need_dsink else None
        )

        if (need_dout or need_dlse or need_dsink) and total > 0 and head_dim > 0:
            _sink_scale_transpose_bwd_kernel[(total,)](
                out,
                lse,
                sinks_3d,
                grad_res_c,
                grad_out if grad_out is not None else out,
                grad_lse if grad_lse is not None else lse,
                grad_sinks if grad_sinks is not None else sinks_3d,
                batch,
                heads,
                seq_len,
                head_dim,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                sinks_3d.stride(0),
                sinks_3d.stride(1),
                sinks_3d.stride(2),
                COMPUTE_DOUT=need_dout,
                COMPUTE_DLSE=need_dlse,
                COMPUTE_DSINK=need_dsink,
                BLOCK_D=triton.next_power_of_2(head_dim),
            )
        return grad_out, grad_lse, None if grad_sinks is None else grad_sinks.reshape(ctx.sinks_shape)


def fused_sink_scale_transpose(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """``(out.float() * sigmoid(lse - sinks.squeeze(-1).float())).to(out.dtype).transpose(1, 2).contiguous()``."""
    return _FusedSinkScaleTranspose.apply(out, lse, sinks)
