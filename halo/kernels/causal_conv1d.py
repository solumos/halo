"""Atomic-free width-4 depthwise causal Conv1d + SiLU Triton kernels with native ``seq_idx`` isolation.
Operates directly on channel-last ``[B, L, D]`` views (including strided ``in_proj`` slices) without transposes,
supporting deterministic split-reduction parameter gradients and zero-copy strided ``dx_out`` writes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.triton_launch import launch_triton_kernel, supports_pdl, try_direct_launch

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_CONV_WIDTH = 4
_BLOCK_D = 512
_BLOCK_D_SMALL = 256
_REDUCE_BLOCK_D = 128
_BLOCK_L_FWD = 128
_BLOCK_L_FWD_SMALL = 64
_SMALL_FWD_MAX_SEQLEN = 2048
_MIN_BWD_TOKENS_PER_BLOCK = 64
_MAX_BWD_TIME_BLOCKS = 64
_SUPPORTED_ACTIVATIONS = (None, "silu", "swish")


def _resolve_block_d_warps(dim: int) -> tuple[int, int]:
    """Use ``BLOCK_D=256, 4w`` (46+ warps/SM on Hopper without bwd spills) across all widths."""
    return _BLOCK_D_SMALL, 4


def uses_fused_causal_conv1d_kernel() -> bool:
    """Read per call so tests and A/B runs can toggle the fused Triton causal conv1d without re-patching."""
    return env_flag("HALO_FUSED_CAUSAL_CONV1D", True)


def _as_channel_last_strided(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(tensor, stride_l)`` zero-copy when ``[B, L, D]`` has unit last stride and uniform batch stride."""
    if (
        tensor.ndim == 3
        and tensor.stride(2) == 1
        and (tensor.shape[0] <= 1 or tensor.stride(0) == tensor.shape[1] * tensor.stride(1))
    ):
        return tensor, tensor.stride(1)
    c = tensor.contiguous()
    return c, c.stride(1)


def _require_channel_last_out(tensor: torch.Tensor, batch: int, seqlen: int, dim: int) -> int:
    """Validate a preallocated ``[B, L, D]`` output buffer and return its token stride ``stride_l``."""
    if (
        tensor.ndim != 3
        or tensor.shape != (batch, seqlen, dim)
        or tensor.stride(2) != 1
        or (batch > 1 and tensor.stride(0) != seqlen * tensor.stride(1))
    ):
        raise ValueError(
            f"dx_out must have shape {(batch, seqlen, dim)} with unit last stride and uniform batch stride, "
            f"got shape={tuple(tensor.shape)} stride={tuple(tensor.stride())}"
        )
    return tensor.stride(1)


def _prepare_seq_idx(seq_idx: torch.Tensor | None, x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if seq_idx is None:
        return x, False
    if seq_idx.dtype == torch.int32 and seq_idx.is_contiguous():
        return seq_idx, True
    return seq_idx.to(device=x.device, dtype=torch.int32).contiguous(), True


@triton.jit
def _causal_conv1d_fwd_interior(
    x_row_ptr,
    out_row_ptr,
    t_start,
    t_end,
    stride_x_l,
    stride_out_l,
    w0,
    w1,
    w2,
    w3,
    bias,
    x_m3,
    x_m2,
    x_m1,
    mask_d,
    EVEN_D: tl.constexpr,
    HAS_SILU: tl.constexpr,
):
    """Branch-free 2-row unrolled interior pipeline for width-4 causal conv1d forward."""
    t = t_start
    while t + 1 < t_end:
        t64 = tl.zeros((), dtype=tl.int64) + t
        if EVEN_D:
            x_0 = tl.load(x_row_ptr + t64 * stride_x_l, eviction_policy="evict_first").to(tl.float32)
            x_1 = tl.load(x_row_ptr + (t64 + 1) * stride_x_l, eviction_policy="evict_first").to(tl.float32)
        else:
            x_0 = tl.load(x_row_ptr + t64 * stride_x_l, mask=mask_d, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            x_1 = tl.load(
                x_row_ptr + (t64 + 1) * stride_x_l, mask=mask_d, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        z0 = bias + w3 * x_0 + w2 * x_m1 + w1 * x_m2 + w0 * x_m3
        z1 = bias + w3 * x_1 + w2 * x_0 + w1 * x_m1 + w0 * x_m2
        y0 = z0 * tl.sigmoid(z0) if HAS_SILU else z0
        y1 = z1 * tl.sigmoid(z1) if HAS_SILU else z1
        if EVEN_D:
            tl.store(out_row_ptr + t64 * stride_out_l, y0.to(out_row_ptr.dtype.element_ty))
            tl.store(out_row_ptr + (t64 + 1) * stride_out_l, y1.to(out_row_ptr.dtype.element_ty))
        else:
            tl.store(out_row_ptr + t64 * stride_out_l, y0.to(out_row_ptr.dtype.element_ty), mask=mask_d)
            tl.store(out_row_ptr + (t64 + 1) * stride_out_l, y1.to(out_row_ptr.dtype.element_ty), mask=mask_d)
        x_m3 = x_m1
        x_m2 = x_0
        x_m1 = x_1
        t += 2
    if t < t_end:
        t64 = tl.zeros((), dtype=tl.int64) + t
        if EVEN_D:  # noqa: SIM108
            x_0 = tl.load(x_row_ptr + t64 * stride_x_l, eviction_policy="evict_first").to(tl.float32)
        else:
            x_0 = tl.load(x_row_ptr + t64 * stride_x_l, mask=mask_d, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        z0 = bias + w3 * x_0 + w2 * x_m1 + w1 * x_m2 + w0 * x_m3
        y0 = z0 * tl.sigmoid(z0) if HAS_SILU else z0
        if EVEN_D:
            tl.store(out_row_ptr + t64 * stride_out_l, y0.to(out_row_ptr.dtype.element_ty))
        else:
            tl.store(out_row_ptr + t64 * stride_out_l, y0.to(out_row_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(do_not_specialize=["seqlen", "dim", "stride_x_l", "stride_out_l"])
def _causal_conv1d_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    seq_idx_ptr,
    out_ptr,
    seqlen,
    dim,
    stride_x_l,
    stride_out_l,
    BLOCK_D: tl.constexpr,
    BLOCK_L: tl.constexpr,
    EVEN_D: tl.constexpr,
    ALIGNED: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SILU: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid_d = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    if ALIGNED:
        dim = tl.multiple_of(dim, 8)
        stride_x_l = tl.multiple_of(stride_x_l, 8)
        stride_out_l = tl.multiple_of(stride_out_l, 8)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    if EVEN_D:
        w0 = tl.load(w_ptr + offs_d * 4 + 0).to(tl.float32)
        w1 = tl.load(w_ptr + offs_d * 4 + 1).to(tl.float32)
        w2 = tl.load(w_ptr + offs_d * 4 + 2).to(tl.float32)
        w3 = tl.load(w_ptr + offs_d * 4 + 3).to(tl.float32)
        bias = tl.load(b_ptr + offs_d).to(tl.float32) if HAS_BIAS else 0.0
    else:
        mask_d = offs_d < dim
        w0 = tl.load(w_ptr + offs_d * 4 + 0, mask=mask_d, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + offs_d * 4 + 1, mask=mask_d, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + offs_d * 4 + 2, mask=mask_d, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + offs_d * 4 + 3, mask=mask_d, other=0.0).to(tl.float32)
        bias = tl.load(b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) if HAS_BIAS else 0.0

    t_start = pid_l * BLOCK_L
    t_end = tl.minimum(t_start + BLOCK_L, seqlen)
    row_base = pid_b * seqlen
    x_row_ptr = x_ptr + row_base * stride_x_l + offs_d
    out_row_ptr = out_ptr + row_base * stride_out_l + offs_d

    t_m3 = tl.maximum(t_start - 3, 0)
    t_m2 = tl.maximum(t_start - 2, 0)
    t_m1 = tl.maximum(t_start - 1, 0)
    m3 = (t_start >= 3) if EVEN_D else ((t_start >= 3) & mask_d)
    m2 = (t_start >= 2) if EVEN_D else ((t_start >= 2) & mask_d)
    m1 = (t_start >= 1) if EVEN_D else ((t_start >= 1) & mask_d)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    x_m3 = tl.load(x_row_ptr + t_m3 * stride_x_l, mask=m3, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x_m2 = tl.load(x_row_ptr + t_m2 * stride_x_l, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x_m1 = tl.load(x_row_ptr + t_m1 * stride_x_l, mask=m1, other=0.0, eviction_policy="evict_first").to(tl.float32)

    mask_d = offs_d < dim
    if not HAS_SEQ_IDX:
        _causal_conv1d_fwd_interior(
            x_row_ptr,
            out_row_ptr,
            t_start,
            t_end,
            stride_x_l,
            stride_out_l,
            w0,
            w1,
            w2,
            w3,
            bias,
            x_m3,
            x_m2,
            x_m1,
            mask_d,
            EVEN_D=EVEN_D,
            HAS_SILU=HAS_SILU,
        )
    else:
        s_m3 = tl.load(seq_idx_ptr + row_base + t_m3, mask=t_start >= 3, other=0)
        s_m2 = tl.load(seq_idx_ptr + row_base + t_m2, mask=t_start >= 2, other=0)
        s_m1 = tl.load(seq_idx_ptr + row_base + t_m1, mask=t_start >= 1, other=0)
        offs_l = tl.arange(0, BLOCK_L)
        t_tile = t_start + offs_l
        in_tile = t_tile < t_end
        s_tile = tl.load(seq_idx_ptr + row_base + t_tile, mask=in_tile, other=s_m1)
        s_min = tl.min(s_tile, axis=0)
        s_max = tl.max(s_tile, axis=0)
        is_interior = (t_start >= 3) & (s_m3 == s_m1) & (s_m2 == s_m1) & (s_min == s_m1) & (s_max == s_m1)
        if is_interior:
            _causal_conv1d_fwd_interior(
                x_row_ptr,
                out_row_ptr,
                t_start,
                t_end,
                stride_x_l,
                stride_out_l,
                w0,
                w1,
                w2,
                w3,
                bias,
                x_m3,
                x_m2,
                x_m1,
                mask_d,
                EVEN_D=EVEN_D,
                HAS_SILU=HAS_SILU,
            )
        else:
            for t in range(t_start, t_end):
                t64 = tl.zeros((), dtype=tl.int64) + t
                if EVEN_D:  # noqa: SIM108
                    x_0 = tl.load(x_row_ptr + t64 * stride_x_l, eviction_policy="evict_first").to(tl.float32)
                else:
                    x_0 = tl.load(
                        x_row_ptr + t64 * stride_x_l, mask=mask_d, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                s_0 = tl.load(seq_idx_ptr + row_base + t64)
                v1 = (t >= 1) & (s_m1 == s_0)
                v2 = v1 & (t >= 2) & (s_m2 == s_0)
                v3 = v2 & (t >= 3) & (s_m3 == s_0)
                xm1_m = tl.where(v1, x_m1, 0.0)
                xm2_m = tl.where(v2, x_m2, 0.0)
                xm3_m = tl.where(v3, x_m3, 0.0)
                s_m3 = s_m2
                s_m2 = s_m1
                s_m1 = s_0

                z = bias + w3 * x_0 + w2 * xm1_m + w1 * xm2_m + w0 * xm3_m
                y = z * tl.sigmoid(z) if HAS_SILU else z
                if EVEN_D:
                    tl.store(out_row_ptr + t64 * stride_out_l, y.to(out_ptr.dtype.element_ty))
                else:
                    tl.store(out_row_ptr + t64 * stride_out_l, y.to(out_ptr.dtype.element_ty), mask=mask_d)

                x_m3 = x_m2
                x_m2 = x_m1
                x_m1 = x_0
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _causal_conv1d_bwd_interior(
    x_row_ptr,
    dy_row_ptr,
    dx_row_ptr,
    t_warm_end,
    t_end,
    stride_x_l,
    stride_dy_l,
    stride_dx_l,
    mask_d,
    w0,
    w1,
    w2,
    w3,
    bias,
    x_m3,
    x_m2,
    x_m1,
    dx_m3,
    dx_m2,
    dx_m1,
    dw0,
    dw1,
    dw2,
    dw3,
    db,
    EVEN_D: tl.constexpr,
    HAS_SILU: tl.constexpr,
    NEEDS_DW: tl.constexpr,
    NEEDS_DB: tl.constexpr,
):
    """Branch-free 2-row unrolled interior pipeline for width-4 causal conv1d backward."""
    t = t_warm_end
    while t + 1 < t_end:
        t64 = tl.zeros((), dtype=tl.int64) + t
        if EVEN_D:
            x_0 = tl.load(x_row_ptr + t64 * stride_x_l, eviction_policy="evict_first").to(tl.float32)
            x_1 = tl.load(x_row_ptr + (t64 + 1) * stride_x_l, eviction_policy="evict_first").to(tl.float32)
            dy_0 = tl.load(dy_row_ptr + t64 * stride_dy_l, eviction_policy="evict_first").to(tl.float32)
            dy_1 = tl.load(dy_row_ptr + (t64 + 1) * stride_dy_l, eviction_policy="evict_first").to(tl.float32)
        else:
            x_0 = tl.load(x_row_ptr + t64 * stride_x_l, mask=mask_d, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            x_1 = tl.load(
                x_row_ptr + (t64 + 1) * stride_x_l, mask=mask_d, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            dy_0 = tl.load(dy_row_ptr + t64 * stride_dy_l, mask=mask_d, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dy_1 = tl.load(
                dy_row_ptr + (t64 + 1) * stride_dy_l, mask=mask_d, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)

        if HAS_SILU:
            z0 = bias + w3 * x_0 + w2 * x_m1 + w1 * x_m2 + w0 * x_m3
            z1 = bias + w3 * x_1 + w2 * x_0 + w1 * x_m1 + w0 * x_m2
            sig0 = tl.sigmoid(z0)
            sig1 = tl.sigmoid(z1)
            dz0 = dy_0 * sig0 * (1.0 + z0 * (1.0 - sig0))
            dz1 = dy_1 * sig1 * (1.0 + z1 * (1.0 - sig1))
        else:
            dz0 = dy_0
            dz1 = dy_1

        if NEEDS_DW:
            dw0 += dz0 * x_m3 + dz1 * x_m2
            dw1 += dz0 * x_m2 + dz1 * x_m1
            dw2 += dz0 * x_m1 + dz1 * x_0
            dw3 += dz0 * x_0 + dz1 * x_1
        if NEEDS_DB:
            db += dz0 + dz1

        out_m3 = dx_m3 + w0 * dz0
        out_m2 = dx_m2 + w1 * dz0 + w0 * dz1
        dx_m3 = dx_m1 + w2 * dz0 + w1 * dz1
        dx_m2 = w3 * dz0 + w2 * dz1
        dx_m1 = w3 * dz1

        if EVEN_D:
            tl.store(dx_row_ptr + (t64 - 3) * stride_dx_l, out_m3.to(dx_row_ptr.dtype.element_ty))
            tl.store(dx_row_ptr + (t64 - 2) * stride_dx_l, out_m2.to(dx_row_ptr.dtype.element_ty))
        else:
            tl.store(dx_row_ptr + (t64 - 3) * stride_dx_l, out_m3.to(dx_row_ptr.dtype.element_ty), mask=mask_d)
            tl.store(dx_row_ptr + (t64 - 2) * stride_dx_l, out_m2.to(dx_row_ptr.dtype.element_ty), mask=mask_d)

        x_m3 = x_m1
        x_m2 = x_0
        x_m1 = x_1
        t += 2

    if t < t_end:
        t64 = tl.zeros((), dtype=tl.int64) + t
        if EVEN_D:
            x_0 = tl.load(x_row_ptr + t64 * stride_x_l, eviction_policy="evict_first").to(tl.float32)
            dy_0 = tl.load(dy_row_ptr + t64 * stride_dy_l, eviction_policy="evict_first").to(tl.float32)
        else:
            x_0 = tl.load(x_row_ptr + t64 * stride_x_l, mask=mask_d, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dy_0 = tl.load(dy_row_ptr + t64 * stride_dy_l, mask=mask_d, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        if HAS_SILU:
            z = bias + w3 * x_0 + w2 * x_m1 + w1 * x_m2 + w0 * x_m3
            sig = tl.sigmoid(z)
            dz = dy_0 * sig * (1.0 + z * (1.0 - sig))
        else:
            dz = dy_0

        if NEEDS_DW:
            dw0 += dz * x_m3
            dw1 += dz * x_m2
            dw2 += dz * x_m1
            dw3 += dz * x_0
        if NEEDS_DB:
            db += dz

        dx_m3 += w0 * dz
        dx_m2 += w1 * dz
        dx_m1 += w2 * dz
        dx_0 = w3 * dz

        if EVEN_D:
            tl.store(dx_row_ptr + (t64 - 3) * stride_dx_l, dx_m3.to(dx_row_ptr.dtype.element_ty))
        else:
            tl.store(dx_row_ptr + (t64 - 3) * stride_dx_l, dx_m3.to(dx_row_ptr.dtype.element_ty), mask=mask_d)

        x_m3 = x_m2
        x_m2 = x_m1
        x_m1 = x_0
        dx_m3 = dx_m2
        dx_m2 = dx_m1
        dx_m1 = dx_0

    return x_m3, x_m2, x_m1, dx_m3, dx_m2, dx_m1, dw0, dw1, dw2, dw3, db


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "dim",
        "stride_x_l",
        "stride_dy_l",
        "stride_dx_l",
        "tokens_per_block",
        "n_l_blocks",
        "n_parts",
    ]
)
def _causal_conv1d_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    b_ptr,
    seq_idx_ptr,
    dx_ptr,
    part_ptr,
    seqlen,
    dim,
    stride_x_l,
    stride_dy_l,
    stride_dx_l,
    tokens_per_block,
    n_l_blocks,
    n_parts,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
    ALIGNED: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SILU: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    NEEDS_DW: tl.constexpr,
    NEEDS_DB: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid_d = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    if ALIGNED:
        dim = tl.multiple_of(dim, 8)
        stride_x_l = tl.multiple_of(stride_x_l, 8)
        stride_dy_l = tl.multiple_of(stride_dy_l, 8)
        stride_dx_l = tl.multiple_of(stride_dx_l, 8)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    if EVEN_D:
        w0 = tl.load(w_ptr + offs_d * 4 + 0).to(tl.float32)
        w1 = tl.load(w_ptr + offs_d * 4 + 1).to(tl.float32)
        w2 = tl.load(w_ptr + offs_d * 4 + 2).to(tl.float32)
        w3 = tl.load(w_ptr + offs_d * 4 + 3).to(tl.float32)
        bias = tl.load(b_ptr + offs_d).to(tl.float32) if HAS_BIAS else 0.0
    else:
        mask_d = offs_d < dim
        w0 = tl.load(w_ptr + offs_d * 4 + 0, mask=mask_d, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + offs_d * 4 + 1, mask=mask_d, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + offs_d * 4 + 2, mask=mask_d, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + offs_d * 4 + 3, mask=mask_d, other=0.0).to(tl.float32)
        bias = tl.load(b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) if HAS_BIAS else 0.0

    t_start = pid_l * tokens_per_block
    t_end = tl.minimum(t_start + tokens_per_block, seqlen)
    row_base = pid_b * seqlen
    x_row_ptr = x_ptr + row_base * stride_x_l + offs_d
    dy_row_ptr = dy_ptr + row_base * stride_dy_l + offs_d
    dx_row_ptr = dx_ptr + row_base * stride_dx_l + offs_d

    t_m3 = tl.maximum(t_start - 3, 0)
    t_m2 = tl.maximum(t_start - 2, 0)
    t_m1 = tl.maximum(t_start - 1, 0)
    m3 = (t_start >= 3) if EVEN_D else ((t_start >= 3) & mask_d)
    m2 = (t_start >= 2) if EVEN_D else ((t_start >= 2) & mask_d)
    m1 = (t_start >= 1) if EVEN_D else ((t_start >= 1) & mask_d)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    x_m3 = tl.load(x_row_ptr + t_m3 * stride_x_l, mask=m3, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x_m2 = tl.load(x_row_ptr + t_m2 * stride_x_l, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x_m1 = tl.load(x_row_ptr + t_m1 * stride_x_l, mask=m1, other=0.0, eviction_policy="evict_first").to(tl.float32)

    s_m3 = tl.load(seq_idx_ptr + row_base + t_m3, mask=t_start >= 3, other=0) if HAS_SEQ_IDX else 0
    s_m2 = tl.load(seq_idx_ptr + row_base + t_m2, mask=t_start >= 2, other=0) if HAS_SEQ_IDX else 0
    s_m1 = tl.load(seq_idx_ptr + row_base + t_m1, mask=t_start >= 1, other=0) if HAS_SEQ_IDX else 0

    dx_m3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dx_m2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dx_m1 = tl.zeros((BLOCK_D,), dtype=tl.float32)

    dw0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    db = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # Peel the first 3 warmup tokens so the hot main loop never checks ``t >= t_start + 3`` or ``t >= 1/2/3``.
    t_warm_end = tl.minimum(t_start + 3, t_end)
    for t in range(t_start, t_warm_end):
        t64 = tl.zeros((), dtype=tl.int64) + t
        if EVEN_D:
            x_0 = tl.load(x_row_ptr + t64 * stride_x_l, eviction_policy="evict_first").to(tl.float32)
            dy_0 = tl.load(dy_row_ptr + t64 * stride_dy_l, eviction_policy="evict_first").to(tl.float32)
        else:
            x_0 = tl.load(x_row_ptr + t64 * stride_x_l, mask=mask_d, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dy_0 = tl.load(dy_row_ptr + t64 * stride_dy_l, mask=mask_d, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        if HAS_SEQ_IDX:
            s_0 = tl.load(seq_idx_ptr + row_base + t64)
            v1 = (t >= 1) & (s_m1 == s_0)
            v2 = v1 & (t >= 2) & (s_m2 == s_0)
            v3 = v2 & (t >= 3) & (s_m3 == s_0)
            xm1_m = tl.where(v1, x_m1, 0.0)
            xm2_m = tl.where(v2, x_m2, 0.0)
            xm3_m = tl.where(v3, x_m3, 0.0)
            s_m3 = s_m2
            s_m2 = s_m1
            s_m1 = s_0
        else:
            v1 = t >= 1
            v2 = t >= 2
            v3 = t >= 3
            xm1_m = x_m1
            xm2_m = x_m2
            xm3_m = x_m3

        if HAS_SILU:
            z = bias + w3 * x_0 + w2 * xm1_m + w1 * xm2_m + w0 * xm3_m
            sig = tl.sigmoid(z)
            dz = dy_0 * sig * (1.0 + z * (1.0 - sig))
        else:
            dz = dy_0

        if NEEDS_DW:
            dw0 += dz * xm3_m
            dw1 += dz * xm2_m
            dw2 += dz * xm1_m
            dw3 += dz * x_0
        if NEEDS_DB:
            db += dz

        dx_m3 += tl.where(v3, w0 * dz, 0.0)
        dx_m2 += tl.where(v2, w1 * dz, 0.0)
        dx_m1 += tl.where(v1, w2 * dz, 0.0)
        dx_0 = w3 * dz

        x_m3 = x_m2
        x_m2 = x_m1
        x_m1 = x_0
        dx_m3 = dx_m2
        dx_m2 = dx_m1
        dx_m1 = dx_0

    # Main owned-token loop: every t in [t_warm_end, t_end) satisfies t >= t_start + 3 >= 3.
    mask_d = offs_d < dim
    if not HAS_SEQ_IDX:
        x_m3, x_m2, x_m1, dx_m3, dx_m2, dx_m1, dw0, dw1, dw2, dw3, db = _causal_conv1d_bwd_interior(
            x_row_ptr,
            dy_row_ptr,
            dx_row_ptr,
            t_warm_end,
            t_end,
            stride_x_l,
            stride_dy_l,
            stride_dx_l,
            mask_d,
            w0,
            w1,
            w2,
            w3,
            bias,
            x_m3,
            x_m2,
            x_m1,
            dx_m3,
            dx_m2,
            dx_m1,
            dw0,
            dw1,
            dw2,
            dw3,
            db,
            EVEN_D,
            HAS_SILU,
            NEEDS_DW,
            NEEDS_DB,
        )
    else:
        # Check once whether [t_warm_end - 3, t_end) all share one document id so ~96% of packed 8k tiles run
        # the mask-free interior loop while preserving s_m3==s_m2==s_m1 for the 3-token lookahead epilogue.
        is_interior = (t_warm_end >= 3) & (s_m3 == s_m1) & (s_m2 == s_m1)
        if is_interior:
            offs_64 = tl.arange(0, 64)
            for t_chk in range(t_warm_end, t_end, 64):
                t_main = t_chk + offs_64
                in_main = t_main < t_end
                s_main = tl.load(seq_idx_ptr + row_base + t_main, mask=in_main, other=s_m1)
                is_interior = is_interior & (tl.min(s_main, axis=0) == s_m1) & (tl.max(s_main, axis=0) == s_m1)
        if is_interior:
            x_m3, x_m2, x_m1, dx_m3, dx_m2, dx_m1, dw0, dw1, dw2, dw3, db = _causal_conv1d_bwd_interior(
                x_row_ptr,
                dy_row_ptr,
                dx_row_ptr,
                t_warm_end,
                t_end,
                stride_x_l,
                stride_dy_l,
                stride_dx_l,
                mask_d,
                w0,
                w1,
                w2,
                w3,
                bias,
                x_m3,
                x_m2,
                x_m1,
                dx_m3,
                dx_m2,
                dx_m1,
                dw0,
                dw1,
                dw2,
                dw3,
                db,
                EVEN_D,
                HAS_SILU,
                NEEDS_DW,
                NEEDS_DB,
            )
        else:
            for t in range(t_warm_end, t_end):
                t64 = tl.zeros((), dtype=tl.int64) + t
                if EVEN_D:
                    x_0 = tl.load(x_row_ptr + t64 * stride_x_l, eviction_policy="evict_first").to(tl.float32)
                    dy_0 = tl.load(dy_row_ptr + t64 * stride_dy_l, eviction_policy="evict_first").to(tl.float32)
                else:
                    x_0 = tl.load(
                        x_row_ptr + t64 * stride_x_l, mask=mask_d, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    dy_0 = tl.load(
                        dy_row_ptr + t64 * stride_dy_l, mask=mask_d, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                s_0 = tl.load(seq_idx_ptr + row_base + t64)
                v1 = s_m1 == s_0
                v2 = v1 & (s_m2 == s_0)
                v3 = v2 & (s_m3 == s_0)
                xm1_m = tl.where(v1, x_m1, 0.0)
                xm2_m = tl.where(v2, x_m2, 0.0)
                xm3_m = tl.where(v3, x_m3, 0.0)
                s_m3 = s_m2
                s_m2 = s_m1
                s_m1 = s_0

                if HAS_SILU:
                    z = bias + w3 * x_0 + w2 * xm1_m + w1 * xm2_m + w0 * xm3_m
                    sig = tl.sigmoid(z)
                    dz = dy_0 * sig * (1.0 + z * (1.0 - sig))
                else:
                    dz = dy_0

                if NEEDS_DW:
                    dw0 += dz * xm3_m
                    dw1 += dz * xm2_m
                    dw2 += dz * xm1_m
                    dw3 += dz * x_0
                if NEEDS_DB:
                    db += dz

                dx_m3 += tl.where(v3, w0 * dz, 0.0)
                dx_m2 += tl.where(v2, w1 * dz, 0.0)
                dx_m1 += tl.where(v1, w2 * dz, 0.0)
                dx_0 = w3 * dz

                if EVEN_D:
                    tl.store(dx_row_ptr + (t64 - 3) * stride_dx_l, dx_m3.to(dx_ptr.dtype.element_ty))
                else:
                    tl.store(dx_row_ptr + (t64 - 3) * stride_dx_l, dx_m3.to(dx_ptr.dtype.element_ty), mask=mask_d)

                x_m3 = x_m2
                x_m2 = x_m1
                x_m1 = x_0
                dx_m3 = dx_m2
                dx_m2 = dx_m1
                dx_m1 = dx_0

    # 3-token lookahead epilogue: propagates tail dx contributions into [t_end-3..t_end-1] without touching dw/db.
    for e in tl.static_range(3):
        t = t_end + e
        t64 = tl.zeros((), dtype=tl.int64) + t
        if t < seqlen:
            if EVEN_D:
                x_0 = tl.load(x_row_ptr + t64 * stride_x_l, eviction_policy="evict_first").to(tl.float32)
                dy_0 = tl.load(dy_row_ptr + t64 * stride_dy_l, eviction_policy="evict_first").to(tl.float32)
            else:
                x_0 = tl.load(x_row_ptr + t64 * stride_x_l, mask=mask_d, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                dy_0 = tl.load(
                    dy_row_ptr + t64 * stride_dy_l, mask=mask_d, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
            if HAS_SEQ_IDX:
                s_0 = tl.load(seq_idx_ptr + row_base + t64)
                v1 = (t >= 1) & (s_m1 == s_0)
                v2 = v1 & (t >= 2) & (s_m2 == s_0)
                v3 = v2 & (t >= 3) & (s_m3 == s_0)
                xm1_m = tl.where(v1, x_m1, 0.0)
                xm2_m = tl.where(v2, x_m2, 0.0)
                xm3_m = tl.where(v3, x_m3, 0.0)
                s_m3 = s_m2
                s_m2 = s_m1
                s_m1 = s_0
            else:
                v1 = t >= 1
                v2 = t >= 2
                v3 = t >= 3
                xm1_m = x_m1
                xm2_m = x_m2
                xm3_m = x_m3

            if HAS_SILU:
                z = bias + w3 * x_0 + w2 * xm1_m + w1 * xm2_m + w0 * xm3_m
                sig = tl.sigmoid(z)
                dz = dy_0 * sig * (1.0 + z * (1.0 - sig))
            else:
                dz = dy_0

            dx_m3 += tl.where(v3, w0 * dz, 0.0)
            dx_m2 += tl.where(v2, w1 * dz, 0.0)
            dx_m1 += tl.where(v1, w2 * dz, 0.0)
            dx_0 = w3 * dz

            x_m3 = x_m2
            x_m2 = x_m1
            x_m1 = x_0
        else:
            dx_0 = tl.zeros((BLOCK_D,), dtype=tl.float32)

        if t >= t_start + 3:
            if EVEN_D:
                tl.store(dx_row_ptr + (t64 - 3) * stride_dx_l, dx_m3.to(dx_ptr.dtype.element_ty))
            else:
                tl.store(dx_row_ptr + (t64 - 3) * stride_dx_l, dx_m3.to(dx_ptr.dtype.element_ty), mask=mask_d)

        dx_m3 = dx_m2
        dx_m2 = dx_m1
        dx_m1 = dx_0

    part_id = pid_b * n_l_blocks + pid_l
    part_stride = (tl.zeros((), dtype=tl.int64) + n_parts) * dim
    part_row = part_id * dim + offs_d
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    if NEEDS_DW:
        if EVEN_D:
            tl.store(part_ptr + 0 * part_stride + part_row, dw0)
            tl.store(part_ptr + 1 * part_stride + part_row, dw1)
            tl.store(part_ptr + 2 * part_stride + part_row, dw2)
            tl.store(part_ptr + 3 * part_stride + part_row, dw3)
        else:
            tl.store(part_ptr + 0 * part_stride + part_row, dw0, mask=mask_d)
            tl.store(part_ptr + 1 * part_stride + part_row, dw1, mask=mask_d)
            tl.store(part_ptr + 2 * part_stride + part_row, dw2, mask=mask_d)
            tl.store(part_ptr + 3 * part_stride + part_row, dw3, mask=mask_d)
    if NEEDS_DB:
        if EVEN_D:
            tl.store(part_ptr + 4 * part_stride + part_row, db)
        else:
            tl.store(part_ptr + 4 * part_stride + part_row, db, mask=mask_d)


def is_causal_conv1d_supported(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    activation: str | None = "silu",
) -> bool:
    """Whether the width-4 Triton causal conv1d kernel handles this CUDA layout, dtype and activation."""
    if not uses_fused_causal_conv1d_kernel():
        return False
    if (type(x) is not torch.Tensor and type(x.data) is not torch.Tensor) or (
        type(weight) is not torch.Tensor and type(weight.data) is not torch.Tensor
    ):
        return False
    if not (x.is_cuda and weight.is_cuda and x.device == weight.device):
        return False
    if x.dtype not in _SUPPORTED_DTYPES or weight.dtype not in _SUPPORTED_DTYPES:
        return False
    if activation not in _SUPPORTED_ACTIVATIONS:
        return False
    if x.ndim != 3 or weight.ndim != 2 or weight.shape != (x.shape[2], _CONV_WIDTH):
        return False
    if bias is not None and (
        (type(bias) is not torch.Tensor and type(bias.data) is not torch.Tensor)
        or not bias.is_cuda
        or bias.device != x.device
        or bias.dtype != weight.dtype
        or bias.ndim != 1
        or bias.shape[0] != x.shape[2]
    ):
        return False
    return seq_idx is None or (
        (type(seq_idx) is torch.Tensor or type(seq_idx.data) is torch.Tensor)
        and seq_idx.device == x.device
        and seq_idx.shape == x.shape[:2]
    )


@triton.jit(do_not_specialize=["n_parts", "dim", "row_stride"])
def _causal_conv1d_reduce_dw_db_kernel(
    part_ptr,
    dw_ptr,
    db_ptr,
    n_parts,
    dim,
    row_stride,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
    NEEDS_DW: tl.constexpr,
    NEEDS_DB: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Fused partial-buffer reduction + transpose + cast producing contiguous ``dw [D, 4]`` and ``db [D]`` in one pass."""
    pid_d = tl.program_id(0).to(tl.int64)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim
    if NEEDS_DW:
        a0 = tl.zeros([BLOCK_D], dtype=tl.float32)
        a1 = tl.zeros([BLOCK_D], dtype=tl.float32)
        a2 = tl.zeros([BLOCK_D], dtype=tl.float32)
        a3 = tl.zeros([BLOCK_D], dtype=tl.float32)
    if NEEDS_DB:
        ab = tl.zeros([BLOCK_D], dtype=tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    for p in range(0, n_parts):
        col_off = p * dim + offs_d
        if NEEDS_DW:
            if EVEN_D:
                a0 += tl.load(part_ptr + col_off, eviction_policy="evict_first")
                a1 += tl.load(part_ptr + row_stride + col_off, eviction_policy="evict_first")
                a2 += tl.load(part_ptr + 2 * row_stride + col_off, eviction_policy="evict_first")
                a3 += tl.load(part_ptr + 3 * row_stride + col_off, eviction_policy="evict_first")
            else:
                a0 += tl.load(part_ptr + col_off, mask=mask_d, other=0.0, eviction_policy="evict_first")
                a1 += tl.load(part_ptr + row_stride + col_off, mask=mask_d, other=0.0, eviction_policy="evict_first")
                a2 += tl.load(
                    part_ptr + 2 * row_stride + col_off, mask=mask_d, other=0.0, eviction_policy="evict_first"
                )
                a3 += tl.load(
                    part_ptr + 3 * row_stride + col_off, mask=mask_d, other=0.0, eviction_policy="evict_first"
                )
        if NEEDS_DB:
            if EVEN_D:
                ab += tl.load(part_ptr + 4 * row_stride + col_off, eviction_policy="evict_first")
            else:
                ab += tl.load(
                    part_ptr + 4 * row_stride + col_off, mask=mask_d, other=0.0, eviction_policy="evict_first"
                )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    if NEEDS_DW:
        dw_dtype = dw_ptr.dtype.element_ty
        dw_01 = tl.join(a0.to(dw_dtype), a1.to(dw_dtype))
        dw_23 = tl.join(a2.to(dw_dtype), a3.to(dw_dtype))
        dw_flat = tl.reshape(tl.permute(tl.join(dw_01, dw_23), (0, 2, 1)), (4 * BLOCK_D,))
        dw_offs = pid_d * (4 * BLOCK_D) + tl.arange(0, 4 * BLOCK_D)
        if EVEN_D:
            tl.store(dw_ptr + dw_offs, dw_flat)
        else:
            tl.store(dw_ptr + dw_offs, dw_flat, mask=dw_offs < dim * 4)
    if NEEDS_DB:
        db_dtype = db_ptr.dtype.element_ty
        if EVEN_D:
            tl.store(db_ptr + offs_d, ab.to(db_dtype))
        else:
            tl.store(db_ptr + offs_d, ab.to(db_dtype), mask=mask_d)


def causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    *,
    activation: str | None = "silu",
) -> torch.Tensor:
    """Raw width-4 depthwise causal conv1d (+ optional SiLU) forward on channel-last ``[B, L, D]``."""
    x_s, stride_x_l = _as_channel_last_strided(x)
    batch, seqlen, dim = x_s.shape
    w_c = weight.contiguous()
    has_bias = bias is not None
    b_c = bias.contiguous() if has_bias else w_c
    has_silu = activation in ("silu", "swish")
    out = torch.empty((batch, seqlen, dim), device=x_s.device, dtype=x_s.dtype)
    if batch == 0 or seqlen == 0 or dim == 0:
        return out

    seq_arg, has_seq = _prepare_seq_idx(seq_idx, x_s)
    dev_idx = x_s.device.index if x_s.is_cuda else -1
    use_pdl = supports_pdl(dev_idx)
    align_or = ((x_s.data_ptr() | w_c.data_ptr() | b_c.data_ptr() | seq_arg.data_ptr() | out.data_ptr()) & 15) | (
        (seqlen | dim | stride_x_l) >> 31
    )
    block_d, num_warps = _resolve_block_d_warps(dim)
    even_d = (dim % block_d) == 0
    aligned = (dim % 8 == 0) and (stride_x_l % 8 == 0)
    block_l = _BLOCK_L_FWD_SMALL if seqlen <= _SMALL_FWD_MAX_SEQLEN else _BLOCK_L_FWD
    gx = triton.cdiv(dim, block_d)
    gy = triton.cdiv(seqlen, block_l)
    key = (
        _causal_conv1d_fwd_kernel,
        dev_idx,
        x_s.dtype,
        w_c.dtype,
        b_c.dtype,
        block_d,
        block_l,
        even_d,
        aligned,
        has_bias,
        has_silu,
        has_seq,
        num_warps,
        use_pdl,
    )
    args = (x_s, w_c, b_c, seq_arg, out, seqlen, dim, stride_x_l, dim)
    if not try_direct_launch(_causal_conv1d_fwd_kernel, gx, gy, batch, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _causal_conv1d_fwd_kernel,
            (gx, gy, batch),
            key,
            dev_idx,
            align_or,
            args,
            {
                "BLOCK_D": block_d,
                "BLOCK_L": block_l,
                "EVEN_D": even_d,
                "ALIGNED": aligned,
                "HAS_BIAS": has_bias,
                "HAS_SILU": has_silu,
                "HAS_SEQ_IDX": has_seq,
                "USE_PDL": use_pdl,
                "num_warps": num_warps,
                "launch_pdl": use_pdl,
            },
        )
    return out


def causal_conv1d_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    *,
    activation: str | None = "silu",
    needs_dw: bool = True,
    needs_db: bool = True,
    dx_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Raw width-4 depthwise causal conv1d backward writing ``dx`` directly into ``dx_out`` when given and computing
    deterministic split-reduction ``dweight``/``dbias``."""
    x_s, stride_x_l = _as_channel_last_strided(x)
    dy_s, stride_dy_l = _as_channel_last_strided(dy)
    batch, seqlen, dim = x_s.shape
    w_c = weight.contiguous()
    has_bias = bias is not None
    b_c = bias.contiguous() if has_bias else w_c
    compute_db = has_bias and needs_db
    has_silu = activation in ("silu", "swish")

    if dx_out is not None:
        if dx_out.dtype != x_s.dtype or dx_out.device != x_s.device:
            raise ValueError(
                f"dx_out dtype/device {(dx_out.dtype, dx_out.device)} must match x {(x_s.dtype, x_s.device)}"
            )
        stride_dx_l = _require_channel_last_out(dx_out, batch, seqlen, dim)
        dx = dx_out
    else:
        dx = torch.empty((batch, seqlen, dim), device=x_s.device, dtype=x_s.dtype)
        stride_dx_l = dim

    if batch == 0 or seqlen == 0 or dim == 0:
        dw = torch.zeros_like(w_c) if needs_dw else None
        db = torch.zeros_like(b_c) if compute_db else None
        return dx, dw, db

    max_l_blocks = max(1, _MAX_BWD_TIME_BLOCKS // max(batch, 1))
    n_l_blocks = min(triton.cdiv(seqlen, _MIN_BWD_TOKENS_PER_BLOCK), max_l_blocks)
    tokens_per_block = triton.cdiv(seqlen, n_l_blocks)
    n_l_blocks = triton.cdiv(seqlen, tokens_per_block)
    n_parts = batch * n_l_blocks

    n_slots = 5 if compute_db else (4 if needs_dw else 0)
    part_buf = torch.empty((n_slots, n_parts, dim), device=x_s.device, dtype=torch.float32) if n_slots > 0 else dx

    seq_arg, has_seq = _prepare_seq_idx(seq_idx, x_s)
    dev_idx = x_s.device.index if x_s.is_cuda else -1
    use_pdl = supports_pdl(dev_idx)
    align_or = (
        (
            dy_s.data_ptr()
            | x_s.data_ptr()
            | w_c.data_ptr()
            | b_c.data_ptr()
            | seq_arg.data_ptr()
            | dx.data_ptr()
            | part_buf.data_ptr()
        )
        & 15
    ) | ((seqlen | dim | stride_x_l | stride_dy_l | stride_dx_l) >> 31)
    block_d, num_warps = _resolve_block_d_warps(dim)
    even_d = (dim % block_d) == 0
    aligned = (dim % 8 == 0) and (stride_x_l % 8 == 0) and (stride_dy_l % 8 == 0) and (stride_dx_l % 8 == 0)
    gx = triton.cdiv(dim, block_d)
    key = (
        _causal_conv1d_bwd_kernel,
        dev_idx,
        x_s.dtype,
        dy_s.dtype,
        w_c.dtype,
        b_c.dtype,
        block_d,
        even_d,
        aligned,
        has_bias,
        has_silu,
        has_seq,
        needs_dw,
        compute_db,
        num_warps,
        use_pdl,
    )
    args = (
        dy_s,
        x_s,
        w_c,
        b_c,
        seq_arg,
        dx,
        part_buf,
        seqlen,
        dim,
        stride_x_l,
        stride_dy_l,
        stride_dx_l,
        tokens_per_block,
        n_l_blocks,
        n_parts,
    )
    if not try_direct_launch(_causal_conv1d_bwd_kernel, gx, n_l_blocks, batch, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _causal_conv1d_bwd_kernel,
            (gx, n_l_blocks, batch),
            key,
            dev_idx,
            align_or,
            args,
            {
                "BLOCK_D": block_d,
                "EVEN_D": even_d,
                "ALIGNED": aligned,
                "HAS_BIAS": has_bias,
                "HAS_SILU": has_silu,
                "HAS_SEQ_IDX": has_seq,
                "NEEDS_DW": needs_dw,
                "NEEDS_DB": compute_db,
                "USE_PDL": use_pdl,
                "num_warps": num_warps,
                "launch_pdl": use_pdl,
            },
        )

    dw = torch.empty((dim, _CONV_WIDTH), device=x_s.device, dtype=w_c.dtype) if needs_dw else None
    db = torch.empty((dim,), device=x_s.device, dtype=b_c.dtype) if compute_db else None
    if needs_dw or compute_db:
        dw_arg = dw if dw is not None else part_buf
        db_arg = db if db is not None else part_buf
        even_rd = (dim % _REDUCE_BLOCK_D) == 0
        gx_rd = triton.cdiv(dim, _REDUCE_BLOCK_D)
        row_stride = n_parts * dim
        rd_align = ((part_buf.data_ptr() | dw_arg.data_ptr() | db_arg.data_ptr()) & 15) | (
            (n_parts | dim | row_stride) >> 31
        )
        rd_key = (
            _causal_conv1d_reduce_dw_db_kernel,
            dev_idx,
            dw_arg.dtype,
            db_arg.dtype,
            even_rd,
            needs_dw,
            compute_db,
            use_pdl,
        )
        rd_args = (part_buf, dw_arg, db_arg, n_parts, dim, row_stride)
        if not try_direct_launch(_causal_conv1d_reduce_dw_db_kernel, gx_rd, 1, 1, rd_key, dev_idx, rd_align, rd_args):
            launch_triton_kernel(
                _causal_conv1d_reduce_dw_db_kernel,
                (gx_rd,),
                rd_key,
                dev_idx,
                rd_align,
                rd_args,
                {
                    "BLOCK_D": _REDUCE_BLOCK_D,
                    "EVEN_D": even_rd,
                    "NEEDS_DW": needs_dw,
                    "NEEDS_DB": compute_db,
                    "USE_PDL": use_pdl,
                    "num_warps": 4,
                    "launch_pdl": use_pdl,
                },
            )
    return dx, dw, db


class _CausalConv1dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        activation: str | None,
    ) -> torch.Tensor:
        out = causal_conv1d_fwd(x, weight, bias, seq_idx, activation=activation)
        ctx.save_for_backward(x, weight, bias, seq_idx)
        ctx.activation = activation
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, bias, seq_idx = ctx.saved_tensors
        dx, dw, db = causal_conv1d_bwd(
            grad_out,
            x,
            weight,
            bias,
            seq_idx,
            activation=ctx.activation,
            needs_dw=ctx.needs_input_grad[1],
            needs_db=ctx.needs_input_grad[2],
        )
        return dx if ctx.needs_input_grad[0] else None, dw, db, None, None


@torch.compiler.disable
def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    *,
    activation: str | None = "silu",
) -> torch.Tensor:
    """Width-4 depthwise causal conv1d (+ optional SiLU) on channel-last ``[B, L, D]`` CUDA tensors."""
    if not torch.is_grad_enabled() or not (
        x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    ):
        return causal_conv1d_fwd(x, weight, bias, seq_idx, activation=activation)
    return _CausalConv1dFn.apply(x, weight, bias, seq_idx, activation)


def warm_causal_conv1d_kernels(
    device: torch.device,
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    conv_dim: int,
    *,
    has_bias: bool = True,
    activation: str | None = "silu",
) -> None:
    """Precompile forward and backward width-4 causal conv1d kernels for both plain and ``seq_idx`` calls."""
    if not uses_fused_causal_conv1d_kernel() or device.type != "cuda":
        return
    if x_dtype not in _SUPPORTED_DTYPES or weight_dtype not in _SUPPORTED_DTYPES:
        return
    if activation not in _SUPPORTED_ACTIVATIONS:
        return
    seqlen = 256
    for with_seq in (False, True):
        seq = torch.zeros((1, seqlen), device=device, dtype=torch.int32) if with_seq else None
        for param_grad in (True, False):
            x = torch.zeros((1, seqlen, conv_dim), device=device, dtype=x_dtype, requires_grad=True)
            w = torch.zeros((conv_dim, _CONV_WIDTH), device=device, dtype=weight_dtype, requires_grad=param_grad)
            b = (
                torch.zeros((conv_dim,), device=device, dtype=weight_dtype, requires_grad=param_grad)
                if has_bias
                else None
            )
            with torch.no_grad():
                causal_conv1d(x, w, b, seq, activation=activation)
            out = causal_conv1d(x, w, b, seq, activation=activation)
            out.backward(torch.zeros_like(out))
        long_len = _SMALL_FWD_MAX_SEQLEN + 1
        x_long = torch.zeros((1, long_len, conv_dim), device=device, dtype=x_dtype)
        w_long = torch.zeros((conv_dim, _CONV_WIDTH), device=device, dtype=weight_dtype)
        b_long = torch.zeros((conv_dim,), device=device, dtype=weight_dtype) if has_bias else None
        seq_long = torch.zeros((1, long_len), device=device, dtype=torch.int32) if with_seq else None
        with torch.no_grad():
            causal_conv1d_fwd(x_long, w_long, b_long, seq_long, activation=activation)
