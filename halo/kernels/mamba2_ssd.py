"""Fused Triton Mamba-2 SSD chunk scan (forward and backward) with native ``seq_idx`` document isolation.
Computes grouped B/C contractions and O(chunks) state passing without materializing ``[B, C, Q, Q, H]``
intermediates, keeping dt/decay/state accumulation in fp32 and using tensor cores for bf16/fp16 training."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import exp as _libdevice_exp

from halo.env import env_flag
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def uses_mamba2_ssd_kernel() -> bool:
    """Read per call so tests and A/B runs can toggle the Triton SSD scan without re-patching."""
    return env_flag("HALO_MAMBA2_SSD_KERNEL", True)


def _is_plain_cuda_tensor(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and (type(tensor) is torch.Tensor or type(tensor.data) is torch.Tensor)


def is_mamba2_ssd_supported(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
) -> bool:
    """Whether the Triton SSD kernel can run this call: enabled, plain CUDA tensors, supported dtypes and geometry."""
    if not uses_mamba2_ssd_kernel():
        return False
    if not all(_is_plain_cuda_tensor(t) for t in (hidden_states, dt, A, B, C)):
        return False
    if any(t is not None and not _is_plain_cuda_tensor(t) for t in (D, dt_bias, initial_states, seq_idx)):
        return False
    if (
        hidden_states.dtype not in _SUPPORTED_DTYPES
        or dt.dtype not in _SUPPORTED_DTYPES
        or A.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    if B.dtype != hidden_states.dtype or C.dtype != hidden_states.dtype:
        return False
    if hidden_states.ndim != 4 or dt.ndim != 3 or B.ndim != 4 or C.ndim != 4 or A.ndim != 1:
        return False
    nheads = hidden_states.shape[2]
    ngroups = B.shape[2]
    return chunk_size >= 1 and ngroups >= 1 and nheads % ngroups == 0


def is_mamba2_ssd_packed_supported(
    xbc: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    nheads: int,
    headdim: int,
    ngroups: int,
    dstate: int,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
) -> bool:
    """Whether the packed Triton SSD kernel can run this call directly on ``xBC [B, L, H*P + 2*G*N]``."""
    if not uses_mamba2_ssd_kernel():
        return False
    if not all(_is_plain_cuda_tensor(t) for t in (xbc, dt, A)):
        return False
    if any(t is not None and not _is_plain_cuda_tensor(t) for t in (D, dt_bias, initial_states, seq_idx)):
        return False
    if xbc.dtype not in _SUPPORTED_DTYPES or dt.dtype not in _SUPPORTED_DTYPES or A.dtype not in _SUPPORTED_DTYPES:
        return False
    if xbc.ndim != 3 or dt.ndim != 3 or A.ndim != 1:
        return False
    expected_dim = nheads * headdim + 2 * ngroups * dstate
    return (
        nheads >= 1
        and headdim >= 1
        and dstate >= 1
        and xbc.shape[:2] == dt.shape[:2]
        and xbc.shape[-1] == expected_dim
        and dt.shape[-1] == nheads
        and A.shape[0] == nheads
        and chunk_size >= 1
        and ngroups >= 1
        and nheads % ngroups == 0
    )


def _tile_dim(size: int, cap: int = 64) -> int:
    return max(16, min(cap, triton.next_power_of_2(max(size, 1))))


def _resolve_head_tile(nheads: int, heads_per_group: int, batch: int, nchunks: int) -> int:
    """Group-shared head-loop tile for S2/S5/B1/B5; aligned with ``warm_mamba2_ssd_kernels``."""
    # Empirically verified on H200: H_TILE=4 wins 1.22x on short seqs (B*C<=16) where CTA count is low,
    # while H_TILE=1 wins ~9% on long seqs (B*C>16) where SM occupancy and pipelining dominate.
    if nheads < 8 or batch * nchunks > 16:
        return 1
    if heads_per_group % 4 == 0:
        return 4
    if heads_per_group % 2 == 0:
        return 2
    return 1


def _ensure_token_strided(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(tensor, stride_l)`` without copying when inner dims are contiguous and batch stride is ``L*stride_l``."""
    if tensor.ndim == 4:
        ok = (
            tensor.stride(3) == 1
            and tensor.stride(2) == tensor.shape[3]
            and (tensor.shape[0] == 1 or tensor.stride(0) == tensor.shape[1] * tensor.stride(1))
        )
    else:
        ok = tensor.stride(2) == 1 and (tensor.shape[0] == 1 or tensor.stride(0) == tensor.shape[1] * tensor.stride(1))
    if ok:
        return tensor, tensor.stride(1)
    c = tensor.contiguous()
    return c, c.stride(1)


def _require_token_strided_out(tensor: torch.Tensor, expected_shape: tuple[int, ...], name: str) -> int:
    """Validate a preallocated token-strided output buffer and return its sequence-step stride."""
    if tuple(tensor.shape) != expected_shape or tensor.stride(-1) != 1:
        raise ValueError(
            f"{name} must have shape {expected_shape} with unit last stride, "
            f"got shape={tuple(tensor.shape)} stride={tuple(tensor.stride())}"
        )
    if tensor.ndim == 4:
        ok = tensor.stride(2) == tensor.shape[3] and (
            tensor.shape[0] == 1 or tensor.stride(0) == tensor.shape[1] * tensor.stride(1)
        )
    else:
        ok = tensor.shape[0] == 1 or tensor.stride(0) == tensor.shape[1] * tensor.stride(1)
    if not ok:
        raise ValueError(
            f"{name} must be token-strided, got shape={tuple(tensor.shape)} stride={tuple(tensor.stride())}"
        )
    return tensor.stride(1)


@triton.jit
def _seg_cumsum_combine(val_left, seg_left, val_right, seg_right):
    return tl.where(seg_left == seg_right, val_left + val_right, val_right), seg_right


@triton.jit
def _dot_pair(a, b, acc, IS_FP32: tl.constexpr):
    if IS_FP32:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), acc=acc, input_precision="ieee")
    return tl.dot(a, b, acc=acc)


@triton.jit
def _fast_exp(x, IS_FP32: tl.constexpr):
    if IS_FP32:
        return tl.exp(x)
    return tl.math.exp2(x)


@triton.jit
def _tri_coords(tri_id, CHUNK_SIZE: tl.constexpr, BLOCK: tl.constexpr):
    if CHUNK_SIZE <= 2 * BLOCK:
        pid_m = (tri_id + 1) // 2
        pid_n = tri_id - pid_m
        return pid_m, pid_n
    pid_m = ((tl.sqrt(8.0 * tri_id.to(tl.float32) + 1.0) - 1.0) * 0.5).to(tl.int32)
    pid_m = tl.where((pid_m + 1) * (pid_m + 2) // 2 <= tri_id, pid_m + 1, pid_m)
    pid_m = tl.where(pid_m * (pid_m + 1) // 2 > tri_id, pid_m - 1, pid_m)
    pid_n = tri_id - pid_m * (pid_m + 1) // 2
    return pid_m, pid_n


@triton.jit(do_not_specialize=["seqlen", "nchunks", "nheads", "dt_min", "dt_max", "stride_dt_l", "a_is_log"])
def _chunk_cumsum_fwd_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    seqlen,
    nchunks,
    nheads,
    dt_min,
    dt_max,
    stride_dt_l,
    a_is_log,
    CHUNK_SIZE: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Stage 1: dt_out [B, H, C, Q] and segmented intra-chunk cumsum dA_cs [B, H, C, Q]."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_hb = tl.program_id(2).to(tl.int64)

    offs_h = pid_hb * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_q = tl.arange(0, Q_PAD)
    offs_l = pid_c * CHUNK_SIZE + offs_q
    mask_h = offs_h < nheads
    mask_q = (offs_q < CHUNK_SIZE) & (offs_l < seqlen)
    mask_hq = mask_h[:, None] & mask_q[None, :]

    tok_l = pid_b * seqlen + offs_l
    dt_val = tl.load(
        dt_ptr + tok_l[None, :] * stride_dt_l + offs_h[:, None],
        mask=mask_hq,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    if HAS_DT_BIAS:
        dt_val = dt_val + tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)[:, None]
    if DT_SOFTPLUS:
        dt_val = tl.where(dt_val <= 20.0, tl.log(1.0 + tl.exp(tl.minimum(dt_val, 20.0))), dt_val)
    dt_val = tl.where(mask_hq, tl.minimum(tl.maximum(dt_val, dt_min), dt_max), 0.0)

    A_raw = tl.load(A_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    A_val = tl.where(a_is_log != 0, -_libdevice_exp(tl.where(a_is_log != 0, A_raw, 0.0)), A_raw)
    if IS_FP32:  # noqa: SIM108
        dA = (dt_val * A_val[:, None]).to(tl.float64)
    else:
        # Store dA_cs in base-2 log units so downstream decay sites use native single-op exp2.
        dA = dt_val * (A_val * 1.4426950408889634)[:, None]

    if HAS_SEQ_IDX:
        seg_0 = tl.load(seq_idx_ptr + pid_b * seqlen + pid_c * CHUNK_SIZE)
        seg = tl.load(seq_idx_ptr + tok_l, mask=mask_q, other=seg_0)
        if (tl.min(seg, axis=0) == seg_0) & (tl.max(seg, axis=0) == seg_0):
            dA_cs = tl.cumsum(dA, axis=1)
        else:
            seg_2d = tl.broadcast_to(seg[None, :], (BLOCK_H, Q_PAD))
            dA_cs, _ = tl.associative_scan((dA, seg_2d), axis=1, combine_fn=_seg_cumsum_combine)
    else:
        dA_cs = tl.cumsum(dA, axis=1)

    mask_store = mask_h[:, None] & (offs_q[None, :] < CHUNK_SIZE)
    out_ptrs = ((pid_b * nheads + offs_h[:, None]) * nchunks + pid_c) * CHUNK_SIZE + offs_q[None, :]
    tl.store(dt_out_ptr + out_ptrs, tl.where(mask_hq, dt_val, 0.0), mask=mask_store)
    zero_da = tl.zeros((), dtype=tl.float64) if IS_FP32 else 0.0
    tl.store(dA_cs_ptr + out_ptrs, tl.where(mask_hq, dA_cs, zero_da), mask=mask_store)


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "nheads",
        "headdim",
        "dstate",
        "heads_per_group",
        "stride_x_l",
        "stride_B_l",
    ]
)
def _chunk_state_fwd_kernel(
    x_ptr,
    B_ptr,
    dt_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    states_ptr,
    seqlen,
    nchunks,
    nheads,
    headdim,
    dstate,
    heads_per_group,
    stride_x_l,
    stride_B_l,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    H_TILE: tl.constexpr = 1,
    ALIGNED: tl.constexpr = False,
):
    """Stage 2: intra-chunk final states [B, C, H, P, N] in fp32."""
    if ALIGNED:
        headdim = tl.multiple_of(headdim, 8)
        dstate = tl.multiple_of(dstate, 8)
        stride_x_l = tl.multiple_of(stride_x_l, 8)
        stride_B_l = tl.multiple_of(stride_B_l, 8)
    pid_mn = tl.program_id(0)
    pid_bhg = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)
    n_ht = nheads // H_TILE
    pid_b = pid_bhg // n_ht
    h_base = (pid_bhg % n_ht) * H_TILE
    pid_g = h_base // heads_per_group

    num_n = tl.cdiv(dstate, BLOCK_N)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < headdim
    mask_n = offs_n < dstate

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    last_q = chunk_len - 1
    seq_last = tl.load(seq_idx_ptr + pid_b * seqlen + chunk_start + last_q) if HAS_SEQ_IDX else 0

    x_dtype = x_ptr.dtype.element_ty
    for h_sub in tl.range(0, H_TILE, num_stages=1):
        pid_h = h_base + h_sub
        dt_base = ((pid_b * nheads + pid_h) * nchunks + pid_c) * CHUNK_SIZE
        dA_cs_last = tl.load(dA_cs_ptr + dt_base + last_q)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for start_k in range(0, CHUNK_SIZE, BLOCK_K):
            offs_k = start_k + tl.arange(0, BLOCK_K)
            tok_k = pid_b * seqlen + chunk_start + offs_k
            mask_k = offs_k < chunk_len

            dA_cs_k = tl.load(dA_cs_ptr + dt_base + offs_k, mask=mask_k, other=0.0)
            dt_k = tl.load(dt_ptr + dt_base + offs_k, mask=mask_k, other=0.0)
            valid_k = mask_k
            if HAS_SEQ_IDX:
                seq_k = tl.load(seq_idx_ptr + tok_k, mask=mask_k, other=-1)
                valid_k = valid_k & (seq_k == seq_last)
            diff_k = (dA_cs_last - dA_cs_k).to(tl.float32)
            scale = tl.where(valid_k, _fast_exp(tl.where(valid_k, diff_k, 0.0), IS_FP32) * dt_k, 0.0)

            x_tile = tl.load(
                x_ptr + tok_k[:, None] * stride_x_l + pid_h * headdim + offs_m[None, :],
                mask=mask_k[:, None] & mask_m[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            B_tile = tl.load(
                B_ptr + tok_k[:, None] * stride_B_l + pid_g * dstate + offs_n[None, :],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            x_s = x_tile * scale[:, None]
            x_scaled = tl.trans(x_s if IS_FP32 else x_s.to(x_dtype))
            acc = _dot_pair(x_scaled, B_tile if IS_FP32 else B_tile.to(x_dtype), acc, IS_FP32)

        st_ptrs = (((pid_b * nchunks + pid_c) * nheads + pid_h) * headdim + offs_m[:, None]) * dstate + offs_n[None, :]
        tl.store(states_ptr + st_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "nheads",
        "headdim",
        "dstate",
        "heads_per_group",
        "stride_x_l",
        "stride_B_l",
    ]
)
def _chunk_state_passing_fwd_kernel(
    x_ptr,
    B_ptr,
    dt_ptr,
    dA_cs_ptr,
    init_ptr,
    seq_idx_ptr,
    prev_states_ptr,
    final_states_ptr,
    seqlen,
    nchunks,
    nheads,
    headdim,
    dstate,
    heads_per_group,
    stride_x_l,
    stride_B_l,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    HAS_FINAL: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    ALIGNED: tl.constexpr = False,
):
    """Fused Stages 2+3: register-resident fp32 intra-chunk MMA + inter-chunk recurrence (zero chunk_states HBM)."""
    if ALIGNED:
        headdim = tl.multiple_of(headdim, 8)
        dstate = tl.multiple_of(dstate, 8)
        stride_x_l = tl.multiple_of(stride_x_l, 8)
        stride_B_l = tl.multiple_of(stride_B_l, 8)
    pid_x = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1).to(tl.int64)

    num_m = tl.cdiv(headdim, BLOCK_M)
    num_n = tl.cdiv(dstate, BLOCK_N)
    num_mn = num_m * num_n
    pid_h = pid_x // num_mn
    pid_mn = pid_x % num_mn
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n
    pid_g = pid_h // heads_per_group

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < headdim
    mask_n = offs_n < dstate
    mask_mn = mask_m[:, None] & mask_n[None, :]

    if HAS_INITSTATES:
        init_ptrs = ((pid_b * nheads + pid_h) * headdim + offs_m[:, None]) * dstate + offs_n[None, :]
        state = tl.load(init_ptr + init_ptrs, mask=mask_mn, other=0.0).to(tl.float32)
    else:
        state = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    seq_base = pid_b * seqlen
    x_dtype = x_ptr.dtype.element_ty

    for c in range(0, nchunks):
        c64 = tl.zeros((), dtype=tl.int64) + c
        chunk_start = c64 * CHUNK_SIZE
        chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
        last_q = chunk_len - 1
        chunk_last = chunk_start + last_q

        if HAS_SEQ_IDX:
            seq_start = tl.load(seq_idx_ptr + seq_base + chunk_start)
            prev_idx = tl.maximum(chunk_start - 1, 0)
            seq_prev = tl.load(seq_idx_ptr + seq_base + prev_idx)
            state = tl.where(
                (c64 > 0) & (seq_start != seq_prev), tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32), state
            )

        st_ptrs = (((pid_b * nchunks + c64) * nheads + pid_h) * headdim + offs_m[:, None]) * dstate + offs_n[None, :]
        tl.store(
            prev_states_ptr + st_ptrs,
            state.to(prev_states_ptr.dtype.element_ty),
            mask=mask_mn,
            eviction_policy="evict_first",
        )

        dt_base = ((pid_b * nheads + pid_h) * nchunks + c64) * CHUNK_SIZE
        dA_cs_last = tl.load(dA_cs_ptr + dt_base + last_q)
        dA_cs_last_f32 = dA_cs_last.to(tl.float32)
        if HAS_SEQ_IDX:
            seq_last = tl.load(seq_idx_ptr + seq_base + chunk_last)
            same_whole = seq_last == seq_start
            carry_scale = tl.where(same_whole, _fast_exp(tl.where(same_whole, dA_cs_last_f32, 0.0), IS_FP32), 0.0)
        else:
            seq_last = 0
            carry_scale = _fast_exp(dA_cs_last_f32, IS_FP32)
        state = state * carry_scale

        for start_k in range(0, CHUNK_SIZE, BLOCK_K):
            offs_k = start_k + tl.arange(0, BLOCK_K)
            tok_k = seq_base + chunk_start + offs_k
            mask_k = offs_k < chunk_len

            dA_cs_k = tl.load(dA_cs_ptr + dt_base + offs_k, mask=mask_k, other=0.0)
            dt_k = tl.load(dt_ptr + dt_base + offs_k, mask=mask_k, other=0.0)
            valid_k = mask_k
            if HAS_SEQ_IDX:
                seq_k = tl.load(seq_idx_ptr + tok_k, mask=mask_k, other=-1)
                valid_k = valid_k & (seq_k == seq_last)
            diff_k = (dA_cs_last - dA_cs_k).to(tl.float32)
            scale_k = tl.where(valid_k, _fast_exp(tl.where(valid_k, diff_k, 0.0), IS_FP32) * dt_k, 0.0)

            x_tile = tl.load(
                x_ptr + tok_k[:, None] * stride_x_l + pid_h * headdim + offs_m[None, :],
                mask=mask_k[:, None] & mask_m[None, :],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            B_tile = tl.load(
                B_ptr + tok_k[:, None] * stride_B_l + pid_g * dstate + offs_n[None, :],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            x_s = x_tile * scale_k[:, None]
            x_scaled = tl.trans(x_s if IS_FP32 else x_s.to(x_dtype))
            state = _dot_pair(x_scaled, B_tile if IS_FP32 else B_tile.to(x_dtype), state, IS_FP32)

    if HAS_FINAL:
        fin_ptrs = ((pid_b * nheads + pid_h) * headdim + offs_m[:, None]) * dstate + offs_n[None, :]
        tl.store(final_states_ptr + fin_ptrs, state, mask=mask_mn)


@triton.jit(do_not_specialize=["seqlen", "nchunks", "nheads", "dim"])
def _state_passing_fwd_kernel(
    chunk_states_ptr,
    dA_cs_ptr,
    init_ptr,
    seq_idx_ptr,
    prev_states_ptr,
    final_states_ptr,
    seqlen,
    nchunks,
    nheads,
    dim,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    HAS_FINAL: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    ALIGNED: tl.constexpr = False,
):
    """Stage 3: O(chunks) recurrence computing prev_states [B, C, H, dim] and optional final_states [B, H, dim]."""
    if ALIGNED:
        dim = tl.multiple_of(dim, 8)
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)

    offs_d = pid_d * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_d = offs_d < dim

    bh_d_base = (pid_b * nheads + pid_h) * dim + offs_d
    if HAS_INITSTATES:
        state = tl.load(init_ptr + bh_d_base, mask=mask_d, other=0.0).to(tl.float32)
    else:
        state = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    dA_base = (pid_b * nheads + pid_h) * nchunks * CHUNK_SIZE
    seq_base = pid_b * seqlen

    for c in range(0, nchunks):
        c64 = tl.zeros((), dtype=tl.int64) + c
        chunk_start = c64 * CHUNK_SIZE
        chunk_last = tl.minimum(chunk_start + CHUNK_SIZE, seqlen) - 1
        last_q = chunk_last - chunk_start

        if HAS_SEQ_IDX:
            seq_start = tl.load(seq_idx_ptr + seq_base + chunk_start)
            prev_idx = tl.maximum(chunk_start - 1, 0)
            seq_prev = tl.load(seq_idx_ptr + seq_base + prev_idx)
            state = tl.where((c64 > 0) & (seq_start != seq_prev), tl.zeros((BLOCK_SIZE,), dtype=tl.float32), state)

        st_off = ((pid_b * nchunks + c64) * nheads + pid_h) * dim + offs_d
        tl.store(
            prev_states_ptr + st_off,
            state.to(prev_states_ptr.dtype.element_ty),
            mask=mask_d,
            eviction_policy="evict_first",
        )

        chunk_s = tl.load(chunk_states_ptr + st_off, mask=mask_d, other=0.0, eviction_policy="evict_first")
        dA_cs_last = tl.load(dA_cs_ptr + dA_base + c64 * CHUNK_SIZE + last_q).to(tl.float32)
        if HAS_SEQ_IDX:
            seq_last = tl.load(seq_idx_ptr + seq_base + chunk_last)
            same_whole = seq_last == seq_start
            scale = tl.where(same_whole, _fast_exp(tl.where(same_whole, dA_cs_last, 0.0), IS_FP32), 0.0)
            state = scale * state + chunk_s
        else:
            state = _fast_exp(dA_cs_last, IS_FP32) * state + chunk_s

    if HAS_FINAL:
        tl.store(final_states_ptr + bh_d_base, state, mask=mask_d)


@triton.jit(do_not_specialize=["seqlen", "nchunks", "ngroups", "dstate", "stride_C_l", "stride_B_l"])
def _bmm_chunk_fwd_kernel(
    C_ptr,
    B_ptr,
    CB_ptr,
    seqlen,
    nchunks,
    ngroups,
    dstate,
    stride_C_l,
    stride_B_l,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_FP32: tl.constexpr,
    EVEN_CHUNK: tl.constexpr,
    EVEN_DSTATE: tl.constexpr,
    ALIGNED: tl.constexpr = False,
):
    """Stage 4: lower-triangular grouped CB = C @ B^T [B, C, G, Q, Q] in fp32."""
    if ALIGNED:
        dstate = tl.multiple_of(dstate, 8)
        stride_C_l = tl.multiple_of(stride_C_l, 8)
        stride_B_l = tl.multiple_of(stride_B_l, 8)
    tri_id = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bg = tl.program_id(2).to(tl.int64)
    pid_b = pid_bg // ngroups
    pid_g = pid_bg % ngroups

    pid_m, pid_n = _tri_coords(tri_id, CHUNK_SIZE, BLOCK_M)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    mask_m = offs_m < chunk_len
    mask_n = offs_n < chunk_len
    tok_m = pid_b * seqlen + chunk_start + offs_m
    tok_n = pid_b * seqlen + chunk_start + offs_n

    x_dtype = C_ptr.dtype.element_ty
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for start_k in range(0, dstate, BLOCK_K):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        if EVEN_DSTATE:
            C_tile = tl.load(
                C_ptr + tok_m[:, None] * stride_C_l + pid_g * dstate + offs_k[None, :],
                mask=mask_m[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            B_tile = tl.load(
                B_ptr + tok_n[:, None] * stride_B_l + pid_g * dstate + offs_k[None, :],
                mask=mask_n[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
        else:
            mask_k = offs_k < dstate
            C_tile = tl.load(
                C_ptr + tok_m[:, None] * stride_C_l + pid_g * dstate + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            B_tile = tl.load(
                B_ptr + tok_n[:, None] * stride_B_l + pid_g * dstate + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
        B_t = tl.trans(B_tile)
        acc = _dot_pair(C_tile if IS_FP32 else C_tile.to(x_dtype), B_t if IS_FP32 else B_t.to(x_dtype), acc, IS_FP32)

    cb_ptrs = (((pid_b * nchunks + pid_c) * ngroups + pid_g) * CHUNK_SIZE + offs_m[:, None]) * CHUNK_SIZE + offs_n[
        None, :
    ]
    if EVEN_CHUNK:
        tl.store(CB_ptr + cb_ptrs, acc.to(CB_ptr.dtype.element_ty))
    else:
        tl.store(
            CB_ptr + cb_ptrs,
            acc.to(CB_ptr.dtype.element_ty),
            mask=(offs_m[:, None] < CHUNK_SIZE) & (offs_n[None, :] < CHUNK_SIZE),
        )


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "nheads",
        "ngroups",
        "headdim",
        "dstate",
        "heads_per_group",
        "stride_x_l",
        "stride_C_l",
    ]
)
def _chunk_scan_fwd_kernel(
    CB_ptr,
    x_ptr,
    dt_ptr,
    dA_cs_ptr,
    C_ptr,
    prev_states_ptr,
    D_ptr,
    seq_idx_ptr,
    out_ptr,
    seqlen,
    nchunks,
    nheads,
    ngroups,
    headdim,
    dstate,
    heads_per_group,
    stride_x_l,
    stride_C_l,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_DSTATE: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    H_TILE: tl.constexpr = 1,
    ALIGNED: tl.constexpr = False,
):
    """Stage 5: fused intra-chunk + off-diagonal + skip output [B, L, H, P]."""
    if ALIGNED:
        headdim = tl.multiple_of(headdim, 8)
        dstate = tl.multiple_of(dstate, 8)
        stride_x_l = tl.multiple_of(stride_x_l, 8)
        stride_C_l = tl.multiple_of(stride_C_l, 8)
    pid_mn = tl.program_id(0)
    pid_bhg = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)
    n_ht = nheads // H_TILE
    pid_b = pid_bhg // n_ht
    h_base = (pid_bhg % n_ht) * H_TILE
    pid_g = h_base // heads_per_group

    num_n = tl.cdiv(headdim, BLOCK_N)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    mask_m = offs_m < chunk_len
    mask_n = offs_n < headdim
    tok_m = pid_b * seqlen + chunk_start + offs_m

    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * seqlen + chunk_start)
        seq_m = tl.load(seq_idx_ptr + tok_m, mask=mask_m, other=-1)
        valid_start = mask_m & (seq_m == seq_start)
    else:
        valid_start = mask_m

    x_dtype = x_ptr.dtype.element_ty
    cb_base = ((pid_b * nchunks + pid_c) * ngroups + pid_g) * CHUNK_SIZE * CHUNK_SIZE
    k_limit = tl.minimum((pid_m + 1) * BLOCK_M, CHUNK_SIZE)

    for h_sub in tl.range(0, H_TILE, num_stages=1):
        pid_h = h_base + h_sub
        dt_base = ((pid_b * nheads + pid_h) * nchunks + pid_c) * CHUNK_SIZE
        dA_cs_m = tl.load(dA_cs_ptr + dt_base + offs_m, mask=mask_m, other=0.0)

        # 1. Off-diagonal: (C @ prev_states^T) * exp(dA_cs_m)
        acc_off = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        st_base = ((pid_b * nchunks + pid_c) * nheads + pid_h) * headdim * dstate
        for start_d in range(0, dstate, BLOCK_DSTATE):
            offs_d = start_d + tl.arange(0, BLOCK_DSTATE)
            mask_d = offs_d < dstate
            C_tile = tl.load(
                C_ptr + tok_m[:, None] * stride_C_l + pid_g * dstate + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            st_tile = tl.load(
                prev_states_ptr + st_base + offs_n[:, None] * dstate + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            st_t = tl.trans(st_tile if IS_FP32 else st_tile.to(x_dtype))
            acc_off = _dot_pair(C_tile if IS_FP32 else C_tile.to(x_dtype), st_t, acc_off, IS_FP32)

        scale_m = tl.where(valid_start, _fast_exp(tl.where(valid_start, dA_cs_m.to(tl.float32), 0.0), IS_FP32), 0.0)
        acc = acc_off * scale_m[:, None]

        # 2. Diagonal (intra-chunk): sum_{k <= m, same_doc} CB[m, k] * exp(dA_m - dA_k) * dt_k * x[k]
        if HAS_D:
            D_val = tl.load(D_ptr + pid_h).to(tl.float32)
        for start_k in range(0, k_limit, BLOCK_K):
            offs_k = start_k + tl.arange(0, BLOCK_K)
            tok_k = pid_b * seqlen + chunk_start + offs_k
            mask_k = offs_k < chunk_len

            valid_mk = mask_m[:, None] & mask_k[None, :] & (offs_m[:, None] >= offs_k[None, :])
            if HAS_SEQ_IDX:
                seq_k = tl.load(seq_idx_ptr + tok_k, mask=mask_k, other=-1)
                valid_mk = valid_mk & (seq_m[:, None] == seq_k[None, :])
            cb_tile = tl.load(
                CB_ptr + cb_base + offs_m[:, None] * CHUNK_SIZE + offs_k[None, :],
                mask=valid_mk,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            dA_cs_k = tl.load(dA_cs_ptr + dt_base + offs_k, mask=mask_k, other=0.0)
            dt_k = tl.load(dt_ptr + dt_base + offs_k, mask=mask_k, other=0.0)

            diff_mk = (dA_cs_m[:, None] - dA_cs_k[None, :]).to(tl.float32)
            decay = _fast_exp(tl.where(valid_mk, diff_mk, 0.0), IS_FP32)
            scores = tl.where(valid_mk, cb_tile * decay * dt_k[None, :], 0.0)
            x_tile = tl.load(
                x_ptr + tok_k[:, None] * stride_x_l + pid_h * headdim + offs_n[None, :],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc = _dot_pair(
                scores if IS_FP32 else scores.to(x_dtype), x_tile if IS_FP32 else x_tile.to(x_dtype), acc, IS_FP32
            )
            # When BLOCK_M == BLOCK_K, the final iteration's x_tile is bit-identical to x_m; reuse it to skip HBM reload.
            if HAS_D and BLOCK_M == BLOCK_K:  # noqa: SIM102
                if start_k == pid_m * BLOCK_M:
                    acc += x_tile.to(tl.float32) * D_val

        if HAS_D and BLOCK_M != BLOCK_K:
            x_m = tl.load(
                x_ptr + tok_m[:, None] * stride_x_l + pid_h * headdim + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            acc += x_m * D_val

        out_ptrs = (tok_m[:, None] * nheads + pid_h) * headdim + offs_n[None, :]
        tl.store(out_ptr + out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["seqlen", "nchunks", "nheads", "headdim", "dstate", "heads_per_group", "stride_C_l"])
def _chunk_scan_bwd_dstates_kernel(
    dout_ptr,
    C_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dprev_states_ptr,
    seqlen,
    nchunks,
    nheads,
    headdim,
    dstate,
    heads_per_group,
    stride_C_l,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    H_TILE: tl.constexpr = 1,
    ALIGNED: tl.constexpr = False,
):
    """B1: dprev_states [B, C, H, P, N] = sum_l dout[l] * exp(dA_cs[l]) * C[l]."""
    if ALIGNED:
        headdim = tl.multiple_of(headdim, 8)
        dstate = tl.multiple_of(dstate, 8)
        stride_C_l = tl.multiple_of(stride_C_l, 8)
    pid_mn = tl.program_id(0)
    pid_bhg = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)
    n_ht = nheads // H_TILE
    pid_b = pid_bhg // n_ht
    h_base = (pid_bhg % n_ht) * H_TILE
    pid_g = h_base // heads_per_group

    num_n = tl.cdiv(dstate, BLOCK_N)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < headdim
    mask_n = offs_n < dstate

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    seq_start = tl.load(seq_idx_ptr + pid_b * seqlen + chunk_start) if HAS_SEQ_IDX else 0

    x_dtype = dout_ptr.dtype.element_ty
    for h_sub in tl.range(0, H_TILE, num_stages=1):
        pid_h = h_base + h_sub
        dt_base = ((pid_b * nheads + pid_h) * nchunks + pid_c) * CHUNK_SIZE
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for start_k in range(0, CHUNK_SIZE, BLOCK_K):
            offs_k = start_k + tl.arange(0, BLOCK_K)
            tok_k = pid_b * seqlen + chunk_start + offs_k
            mask_k = offs_k < chunk_len

            dA_cs_k = tl.load(dA_cs_ptr + dt_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            valid_k = mask_k
            if HAS_SEQ_IDX:
                seq_k = tl.load(seq_idx_ptr + tok_k, mask=mask_k, other=-1)
                valid_k = valid_k & (seq_k == seq_start)
            scale = tl.where(valid_k, _fast_exp(tl.where(valid_k, dA_cs_k, 0.0), IS_FP32), 0.0)

            dout_tile = tl.load(
                dout_ptr + (tok_k[:, None] * nheads + pid_h) * headdim + offs_m[None, :],
                mask=mask_k[:, None] & mask_m[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            C_tile = tl.load(
                C_ptr + tok_k[:, None] * stride_C_l + pid_g * dstate + offs_n[None, :],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            dout_scaled = tl.trans(dout_tile * scale[:, None])
            acc = _dot_pair(
                dout_scaled if IS_FP32 else dout_scaled.to(x_dtype),
                C_tile if IS_FP32 else C_tile.to(x_dtype),
                acc,
                IS_FP32,
            )

        st_ptrs = (((pid_b * nchunks + pid_c) * nheads + pid_h) * headdim + offs_m[:, None]) * dstate + offs_n[None, :]
        tl.store(dprev_states_ptr + st_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["seqlen", "nchunks", "nheads", "headdim", "dstate", "heads_per_group", "stride_C_l"])
def _chunk_scan_bwd_dstates_passing_kernel(
    dout_ptr,
    C_ptr,
    prev_states_ptr,
    dA_cs_ptr,
    dfinal_ptr,
    seq_idx_ptr,
    dchunk_states_ptr,
    ddA_last_parts_ptr,
    dinit_ptr,
    seqlen,
    nchunks,
    nheads,
    headdim,
    dstate,
    heads_per_group,
    stride_C_l,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_LAST: tl.constexpr,
    HAS_DFINAL: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    ALIGNED: tl.constexpr = False,
):
    """Fused B1+B2: register-resident fp32 reverse recurrence + off-diagonal dprev MMA (zero dprev_states HBM)."""
    if ALIGNED:
        headdim = tl.multiple_of(headdim, 8)
        dstate = tl.multiple_of(dstate, 8)
        stride_C_l = tl.multiple_of(stride_C_l, 8)
    pid_x = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1).to(tl.int64)

    num_m = tl.cdiv(headdim, BLOCK_M)
    num_n = tl.cdiv(dstate, BLOCK_N)
    num_mn = num_m * num_n
    pid_h = pid_x // num_mn
    pid_mn = pid_x % num_mn
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n
    pid_g = pid_h // heads_per_group

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < headdim
    mask_n = offs_n < dstate
    mask_mn = mask_m[:, None] & mask_n[None, :]

    if HAS_DFINAL:
        dfin_ptrs = ((pid_b * nheads + pid_h) * headdim + offs_m[:, None]) * dstate + offs_n[None, :]
        dstate_acc = tl.load(dfinal_ptr + dfin_ptrs, mask=mask_mn, other=0.0).to(tl.float32)
    else:
        dstate_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    seq_base = pid_b * seqlen
    ddA_base = (pid_b * nheads + pid_h) * nchunks * K_LAST + pid_mn
    x_dtype = dout_ptr.dtype.element_ty

    for rev_i in range(0, nchunks):
        c64 = tl.zeros((), dtype=tl.int64) + (nchunks - 1 - rev_i)
        chunk_start = c64 * CHUNK_SIZE
        chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
        last_q = chunk_len - 1
        chunk_last = chunk_start + last_q

        st_ptrs = (((pid_b * nchunks + c64) * nheads + pid_h) * headdim + offs_m[:, None]) * dstate + offs_n[None, :]
        tl.store(
            dchunk_states_ptr + st_ptrs,
            dstate_acc.to(dchunk_states_ptr.dtype.element_ty),
            mask=mask_mn,
            eviction_policy="evict_first",
        )

        dt_base = ((pid_b * nheads + pid_h) * nchunks + c64) * CHUNK_SIZE
        dA_cs_last = tl.load(dA_cs_ptr + dt_base + last_q).to(tl.float32)
        if HAS_SEQ_IDX:
            seq_start = tl.load(seq_idx_ptr + seq_base + chunk_start)
            seq_last = tl.load(seq_idx_ptr + seq_base + chunk_last)
            same_whole = seq_last == seq_start
            carry_scale = tl.where(same_whole, _fast_exp(tl.where(same_whole, dA_cs_last, 0.0), IS_FP32), 0.0)
            prev_s = tl.load(
                prev_states_ptr + st_ptrs, mask=mask_mn & same_whole, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        else:
            seq_start = 0
            carry_scale = _fast_exp(dA_cs_last, IS_FP32)
            prev_s = tl.load(prev_states_ptr + st_ptrs, mask=mask_mn, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        ddA_part = tl.sum(dstate_acc * prev_s * carry_scale)
        tl.store(ddA_last_parts_ptr + ddA_base + c64 * K_LAST, ddA_part.to(ddA_last_parts_ptr.dtype.element_ty))

        dstate_acc = dstate_acc * carry_scale
        for start_k in range(0, CHUNK_SIZE, BLOCK_K):
            offs_k = start_k + tl.arange(0, BLOCK_K)
            tok_k = seq_base + chunk_start + offs_k
            mask_k = offs_k < chunk_len

            dA_cs_k = tl.load(dA_cs_ptr + dt_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            valid_k = mask_k
            if HAS_SEQ_IDX:
                seq_k = tl.load(seq_idx_ptr + tok_k, mask=mask_k, other=-1)
                valid_k = valid_k & (seq_k == seq_start)
            scale_k = tl.where(valid_k, _fast_exp(tl.where(valid_k, dA_cs_k, 0.0), IS_FP32), 0.0)

            dout_tile = tl.load(
                dout_ptr + (tok_k[:, None] * nheads + pid_h) * headdim + offs_m[None, :],
                mask=mask_k[:, None] & mask_m[None, :],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            C_tile = tl.load(
                C_ptr + tok_k[:, None] * stride_C_l + pid_g * dstate + offs_n[None, :],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            dout_scaled = tl.trans(dout_tile * scale_k[:, None])
            dstate_acc = _dot_pair(
                dout_scaled if IS_FP32 else dout_scaled.to(x_dtype),
                C_tile if IS_FP32 else C_tile.to(x_dtype),
                dstate_acc,
                IS_FP32,
            )

        if HAS_INITSTATES:
            dinit_ptrs = ((pid_b * nheads + pid_h) * headdim + offs_m[:, None]) * dstate + offs_n[None, :]
            tl.store(dinit_ptr + dinit_ptrs, dstate_acc.to(dinit_ptr.dtype.element_ty), mask=mask_mn & (c64 == 0))
        if HAS_SEQ_IDX:
            prev_idx = tl.maximum(chunk_start - 1, 0)
            seq_prev = tl.load(seq_idx_ptr + seq_base + prev_idx)
            dstate_acc = tl.where(
                (c64 > 0) & (seq_start != seq_prev), tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32), dstate_acc
            )


@triton.jit(do_not_specialize=["seqlen", "nchunks", "nheads", "dim"])
def _state_passing_bwd_kernel(
    dprev_states_ptr,
    prev_states_ptr,
    dA_cs_ptr,
    dfinal_ptr,
    seq_idx_ptr,
    dchunk_states_ptr,
    ddA_last_parts_ptr,
    dinit_ptr,
    seqlen,
    nchunks,
    nheads,
    dim,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    K_LAST: tl.constexpr,
    HAS_DFINAL: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    ALIGNED: tl.constexpr = False,
):
    """B2: reverse O(chunks) recurrence -> dchunk_states, ddA_last_parts[..., 0:n_blocks_d], optional dinit."""
    if ALIGNED:
        dim = tl.multiple_of(dim, 8)
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)

    offs_d = pid_d * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_d = offs_d < dim

    bh_d_base = (pid_b * nheads + pid_h) * dim + offs_d
    if HAS_DFINAL:
        dstate = tl.load(dfinal_ptr + bh_d_base, mask=mask_d, other=0.0).to(tl.float32)
    else:
        dstate = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    dA_base = (pid_b * nheads + pid_h) * nchunks * CHUNK_SIZE
    seq_base = pid_b * seqlen
    ddA_base = (pid_b * nheads + pid_h) * nchunks * K_LAST + pid_d

    for rev_i in range(0, nchunks):
        c64 = tl.zeros((), dtype=tl.int64) + (nchunks - 1 - rev_i)
        chunk_start = c64 * CHUNK_SIZE
        chunk_last = tl.minimum(chunk_start + CHUNK_SIZE, seqlen) - 1
        last_q = chunk_last - chunk_start

        st_off = ((pid_b * nchunks + c64) * nheads + pid_h) * dim + offs_d
        tl.store(
            dchunk_states_ptr + st_off,
            dstate.to(dchunk_states_ptr.dtype.element_ty),
            mask=mask_d,
            eviction_policy="evict_first",
        )

        dprev_from_out = tl.load(dprev_states_ptr + st_off, mask=mask_d, other=0.0, eviction_policy="evict_first")
        dA_cs_last = tl.load(dA_cs_ptr + dA_base + c64 * CHUNK_SIZE + last_q).to(tl.float32)

        if HAS_SEQ_IDX:
            seq_start = tl.load(seq_idx_ptr + seq_base + chunk_start)
            seq_last = tl.load(seq_idx_ptr + seq_base + chunk_last)
            same_whole = seq_last == seq_start
            scale = tl.where(same_whole, _fast_exp(tl.where(same_whole, dA_cs_last, 0.0), IS_FP32), 0.0)
            prev_s = tl.load(
                prev_states_ptr + st_off, mask=mask_d & same_whole, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        else:
            scale = _fast_exp(dA_cs_last, IS_FP32)
            prev_s = tl.load(prev_states_ptr + st_off, mask=mask_d, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        ddA_part = tl.sum(dstate * prev_s * scale, axis=0)
        dprev_total = dprev_from_out + scale * dstate

        tl.store(ddA_last_parts_ptr + ddA_base + c64 * K_LAST, ddA_part.to(ddA_last_parts_ptr.dtype.element_ty))

        if HAS_INITSTATES:
            tl.store(dinit_ptr + bh_d_base, dprev_total.to(dinit_ptr.dtype.element_ty), mask=mask_d & (c64 == 0))
        if HAS_SEQ_IDX:
            prev_idx = tl.maximum(chunk_start - 1, 0)
            seq_prev = tl.load(seq_idx_ptr + seq_base + prev_idx)
            dstate = tl.where(
                (c64 > 0) & (seq_start != seq_prev), tl.zeros((BLOCK_SIZE,), dtype=tl.float32), dprev_total
            )
        else:
            dstate = dprev_total


@triton.jit(do_not_specialize=["seqlen", "nchunks", "ngroups", "headdim", "heads_per_group", "stride_x_l"])
def _chunk_scan_bwd_dcb_kernel(
    dout_ptr,
    x_ptr,
    CB_ptr,
    dt_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dCB_ptr,
    ddA_cs_parts_ptr,
    ddt_parts_ptr,
    seqlen,
    nchunks,
    ngroups,
    headdim,
    heads_per_group,
    stride_x_l,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_DA: tl.constexpr,
    K_DT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    SINGLE_K: tl.constexpr = False,
    H_STAGES: tl.constexpr = 1,
    ALIGNED: tl.constexpr = False,
):
    """B3: lower-triangular dCB [B, C, G, Q, Q] and diagonal ddA_l, ddA_s, ddt_diag partials (no zero-init needed)."""
    if ALIGNED:
        headdim = tl.multiple_of(headdim, 8)
        stride_x_l = tl.multiple_of(stride_x_l, 8)
    tri_id = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bg = tl.program_id(2).to(tl.int64)
    pid_b = pid_bg // ngroups
    pid_g = pid_bg % ngroups

    pid_m, pid_n = _tri_coords(tri_id, CHUNK_SIZE, BLOCK_M)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m_chunk = offs_m < CHUNK_SIZE
    mask_n_chunk = offs_n < CHUNK_SIZE
    nheads = ngroups * heads_per_group

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    mask_m = offs_m < chunk_len
    mask_n = offs_n < chunk_len
    tok_m = pid_b * seqlen + chunk_start + offs_m
    tok_n = pid_b * seqlen + chunk_start + offs_n

    is_diag = pid_m == pid_n
    valid_mn = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] >= offs_n[None, :])
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + tok_m, mask=mask_m, other=-1)
        seq_n = seq_m if is_diag else tl.load(seq_idx_ptr + tok_n, mask=mask_n, other=-1)
        valid_mn = valid_mn & (seq_m[:, None] == seq_n[None, :])
    strict_mn = valid_mn & (offs_m[:, None] > offs_n[None, :])

    cb_ptrs = (((pid_b * nchunks + pid_c) * ngroups + pid_g) * CHUNK_SIZE + offs_m[:, None]) * CHUNK_SIZE + offs_n[
        None, :
    ]
    cb_tile = tl.load(CB_ptr + cb_ptrs, mask=valid_mn, other=0.0).to(tl.float32)

    x_dtype = x_ptr.dtype.element_ty
    dCB_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    dout_row_off = tok_m[:, None] * (nheads * headdim)
    x_row_off = tok_n[:, None] * stride_x_l

    if SINGLE_K:
        offs_k_single = tl.arange(0, BLOCK_K)
        mask_k_single = offs_k_single < headdim
    for h_off in tl.range(0, heads_per_group, num_stages=H_STAGES):
        h = pid_g * heads_per_group + h_off
        dt_base = ((pid_b * nheads + h) * nchunks + pid_c) * CHUNK_SIZE

        dA_cs_m = tl.load(dA_cs_ptr + dt_base + offs_m, mask=mask_m, other=0.0)
        dA_cs_n = dA_cs_m if is_diag else tl.load(dA_cs_ptr + dt_base + offs_n, mask=mask_n, other=0.0)
        dt_n = tl.load(dt_ptr + dt_base + offs_n, mask=mask_n, other=0.0)

        h_off_p = h * headdim
        if SINGLE_K:
            dout_tile = tl.load(
                dout_ptr + dout_row_off + h_off_p + offs_k_single[None, :],
                mask=mask_m[:, None] & mask_k_single[None, :],
                other=0.0,
            )
            x_tile = tl.load(
                x_ptr + x_row_off + h_off_p + offs_k_single[None, :],
                mask=mask_n[:, None] & mask_k_single[None, :],
                other=0.0,
            )
            x_t = tl.trans(x_tile)
            dx_dot = _dot_pair(
                dout_tile if IS_FP32 else dout_tile.to(x_dtype),
                x_t if IS_FP32 else x_t.to(x_dtype),
                tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32),
                IS_FP32,
            )
        else:
            dx_dot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for start_k in range(0, headdim, BLOCK_K):
                offs_k = start_k + tl.arange(0, BLOCK_K)
                mask_k = offs_k < headdim
                dout_tile = tl.load(
                    dout_ptr + dout_row_off + h_off_p + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                x_tile = tl.load(
                    x_ptr + x_row_off + h_off_p + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                )
                x_t = tl.trans(x_tile)
                dx_dot = _dot_pair(
                    dout_tile if IS_FP32 else dout_tile.to(x_dtype),
                    x_t if IS_FP32 else x_t.to(x_dtype),
                    dx_dot,
                    IS_FP32,
                )

        diff_mn = (dA_cs_m[:, None] - dA_cs_n[None, :]).to(tl.float32)
        decay = _fast_exp(tl.where(valid_mn, diff_mn, 0.0), IS_FP32)
        dx_decay = tl.where(valid_mn, dx_dot * decay, 0.0)
        dCB_acc += dx_decay * dt_n[None, :]

        w_mn = dx_decay * cb_tile
        ddt_n = tl.sum(w_mn, axis=0)
        # m == n has dA_cs[m] - dA_cs[n] == 0 identically; excluding it avoids (+w_mm) + (-w_mm) self-cancellation.
        ddA_mn = tl.where(strict_mn, w_mn * dt_n[None, :], 0.0) if is_diag else (w_mn * dt_n[None, :])
        if IS_FP32:
            ddA_mn64 = ddA_mn.to(tl.float64)
            ddA_l = tl.sum(ddA_mn64, axis=1)
            ddA_s = -tl.sum(ddA_mn64, axis=0)
        else:
            ddA_l = tl.sum(ddA_mn, axis=1)
            ddA_s = -tl.sum(ddA_mn, axis=0)

        # Exact n_blocks bijection: for block b, slots [0..b-1] hold ddA_l from (b, n<b), slot b holds
        # ddA_l + ddA_s from (b, b), and slots [b+1..n_blocks-1] hold ddA_s from (m>b, b).
        da_base = ((pid_b * nheads + h) * nchunks + pid_c) * K_DA * CHUNK_SIZE
        dt_pbase = ((pid_b * nheads + h) * nchunks + pid_c) * K_DT * CHUNK_SIZE
        if pid_m == pid_n:
            tl.store(
                ddA_cs_parts_ptr + da_base + pid_m * CHUNK_SIZE + offs_m,
                (ddA_l + ddA_s).to(ddA_cs_parts_ptr.dtype.element_ty),
                mask=mask_m_chunk,
            )
        else:
            tl.store(
                ddA_cs_parts_ptr + da_base + pid_n * CHUNK_SIZE + offs_m,
                ddA_l.to(ddA_cs_parts_ptr.dtype.element_ty),
                mask=mask_m_chunk,
            )
            tl.store(
                ddA_cs_parts_ptr + da_base + pid_m * CHUNK_SIZE + offs_n,
                ddA_s.to(ddA_cs_parts_ptr.dtype.element_ty),
                mask=mask_n_chunk,
            )
        tl.store(ddt_parts_ptr + dt_pbase + pid_m * CHUNK_SIZE + offs_n, ddt_n, mask=mask_n_chunk)

    tl.store(
        dCB_ptr + cb_ptrs,
        dCB_acc.to(dCB_ptr.dtype.element_ty),
        mask=mask_m_chunk[:, None] & mask_n_chunk[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "ngroups",
        "headdim",
        "dstate",
        "heads_per_group",
        "stride_B_l",
        "stride_C_l",
        "stride_dC_l",
    ]
)
def _chunk_scan_bwd_dc_kernel(
    dCB_ptr,
    B_ptr,
    C_ptr,
    dout_ptr,
    prev_states_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dC_ptr,
    ddA_cs_parts_ptr,
    seqlen,
    nchunks,
    ngroups,
    headdim,
    dstate,
    heads_per_group,
    stride_B_l,
    stride_C_l,
    stride_dC_l,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    K_DA: tl.constexpr,
    K_OFF_OFF: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    SINGLE_P: tl.constexpr = False,
    H_STAGES: tl.constexpr = 1,
    ALIGNED: tl.constexpr = False,
):
    """B4a: dC [B, L, G, N] and off-diagonal ddA_off partial."""
    if ALIGNED:
        headdim = tl.multiple_of(headdim, 8)
        dstate = tl.multiple_of(dstate, 8)
        stride_B_l = tl.multiple_of(stride_B_l, 8)
        stride_C_l = tl.multiple_of(stride_C_l, 8)
        stride_dC_l = tl.multiple_of(stride_dC_l, 8)
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bg = tl.program_id(2).to(tl.int64)
    pid_b = pid_bg // ngroups
    pid_g = pid_bg % ngroups

    num_n = tl.cdiv(dstate, BLOCK_N)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    mask_m = offs_m < chunk_len
    mask_n = offs_n < dstate
    tok_m = pid_b * seqlen + chunk_start + offs_m
    nheads = ngroups * heads_per_group

    x_dtype = B_ptr.dtype.element_ty
    dC_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # 1. Diagonal: dCB @ B (lower-triangular k <= m)
    k_limit = tl.minimum((pid_m + 1) * BLOCK_M, CHUNK_SIZE)
    dcb_base = ((pid_b * nchunks + pid_c) * ngroups + pid_g) * CHUNK_SIZE * CHUNK_SIZE
    for start_k in tl.range(0, k_limit, BLOCK_K, num_stages=1):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        tok_k = pid_b * seqlen + chunk_start + offs_k
        mask_k = offs_k < chunk_len
        valid_mk = mask_m[:, None] & mask_k[None, :] & (offs_m[:, None] >= offs_k[None, :])
        dcb_tile = tl.load(
            dCB_ptr + dcb_base + offs_m[:, None] * CHUNK_SIZE + offs_k[None, :], mask=valid_mk, other=0.0
        )
        B_tile = tl.load(
            B_ptr + tok_k[:, None] * stride_B_l + pid_g * dstate + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        dC_acc = _dot_pair(
            dcb_tile if IS_FP32 else dcb_tile.to(x_dtype), B_tile if IS_FP32 else B_tile.to(x_dtype), dC_acc, IS_FP32
        )

    # 2. Off-diagonal: sum_{h in group} (dout_h @ prev_states_h) * exp(dA_cs_m)
    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * seqlen + chunk_start)
        seq_m = tl.load(seq_idx_ptr + tok_m, mask=mask_m, other=-1)
        valid_start = mask_m & (seq_m == seq_start)
    else:
        valid_start = mask_m

    C_tile = tl.load(
        C_ptr + tok_m[:, None] * stride_C_l + pid_g * dstate + offs_n[None, :],
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    )
    dout_row_off = tok_m[:, None] * (nheads * headdim)

    if SINGLE_P:
        offs_p_single = tl.arange(0, BLOCK_P)
        mask_p_single = offs_p_single < headdim
    for h_off in tl.range(0, heads_per_group, num_stages=H_STAGES):
        h = pid_g * heads_per_group + h_off
        dt_base = ((pid_b * nheads + h) * nchunks + pid_c) * CHUNK_SIZE
        dA_cs_m = tl.load(dA_cs_ptr + dt_base + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        scale_m = tl.where(valid_start, _fast_exp(tl.where(valid_start, dA_cs_m, 0.0), IS_FP32), 0.0)

        st_base = ((pid_b * nchunks + pid_c) * nheads + h) * headdim * dstate
        h_off_p = h * headdim
        if SINGLE_P:
            dout_tile = tl.load(
                dout_ptr + dout_row_off + h_off_p + offs_p_single[None, :],
                mask=mask_m[:, None] & mask_p_single[None, :],
                other=0.0,
            )
            st_tile = tl.load(
                prev_states_ptr + st_base + offs_p_single[:, None] * dstate + offs_n[None, :],
                mask=mask_p_single[:, None] & mask_n[None, :],
                other=0.0,
            )
            dC_off_h = _dot_pair(
                dout_tile if IS_FP32 else dout_tile.to(x_dtype),
                st_tile if IS_FP32 else st_tile.to(x_dtype),
                tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32),
                IS_FP32,
            )
        else:
            dC_off_h = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for start_p in range(0, headdim, BLOCK_P):
                offs_p = start_p + tl.arange(0, BLOCK_P)
                mask_p = offs_p < headdim
                dout_tile = tl.load(
                    dout_ptr + dout_row_off + h_off_p + offs_p[None, :],
                    mask=mask_m[:, None] & mask_p[None, :],
                    other=0.0,
                )
                st_tile = tl.load(
                    prev_states_ptr + st_base + offs_p[:, None] * dstate + offs_n[None, :],
                    mask=mask_p[:, None] & mask_n[None, :],
                    other=0.0,
                )
                dC_off_h = _dot_pair(
                    dout_tile if IS_FP32 else dout_tile.to(x_dtype),
                    st_tile if IS_FP32 else st_tile.to(x_dtype),
                    dC_off_h,
                    IS_FP32,
                )

        dC_acc += dC_off_h * scale_m[:, None]
        ddA_off = tl.sum(dC_off_h * C_tile.to(tl.float32), axis=1) * scale_m
        da_base = ((pid_b * nheads + h) * nchunks + pid_c) * K_DA * CHUNK_SIZE
        tl.store(
            ddA_cs_parts_ptr + da_base + (K_OFF_OFF + pid_n) * CHUNK_SIZE + offs_m,
            ddA_off.to(ddA_cs_parts_ptr.dtype.element_ty),
            mask=offs_m < CHUNK_SIZE,
        )

    tl.store(
        dC_ptr + tok_m[:, None] * stride_dC_l + pid_g * dstate + offs_n[None, :],
        dC_acc.to(dC_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "ngroups",
        "headdim",
        "dstate",
        "heads_per_group",
        "stride_C_l",
        "stride_B_l",
        "stride_x_l",
        "stride_dB_l",
    ]
)
def _chunk_state_bwd_db_kernel(
    dCB_ptr,
    C_ptr,
    B_ptr,
    x_ptr,
    dchunk_states_ptr,
    dt_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dB_ptr,
    ddt_parts_ptr,
    ddA_cs_parts_ptr,
    ddA_last_parts_ptr,
    seqlen,
    nchunks,
    ngroups,
    headdim,
    dstate,
    heads_per_group,
    stride_C_l,
    stride_B_l,
    stride_x_l,
    stride_dB_l,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    K_DA: tl.constexpr,
    K_OFF_ST: tl.constexpr,
    K_DT: tl.constexpr,
    K_OFF_DT_ST: tl.constexpr,
    K_LAST: tl.constexpr,
    K_OFF_LAST_ST: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    SINGLE_P: tl.constexpr = False,
    H_STAGES: tl.constexpr = 1,
    ALIGNED: tl.constexpr = False,
):
    """B4b: dB [B, L, G, N] and chunk-state ddt_state, ddA_state_s, ddA_state_last partials."""
    if ALIGNED:
        headdim = tl.multiple_of(headdim, 8)
        dstate = tl.multiple_of(dstate, 8)
        stride_C_l = tl.multiple_of(stride_C_l, 8)
        stride_B_l = tl.multiple_of(stride_B_l, 8)
        stride_x_l = tl.multiple_of(stride_x_l, 8)
        stride_dB_l = tl.multiple_of(stride_dB_l, 8)
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bg = tl.program_id(2).to(tl.int64)
    pid_b = pid_bg // ngroups
    pid_g = pid_bg % ngroups

    num_n = tl.cdiv(dstate, BLOCK_N)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    last_q = chunk_len - 1
    mask_m = offs_m < chunk_len
    mask_n = offs_n < dstate
    tok_m = pid_b * seqlen + chunk_start + offs_m
    nheads = ngroups * heads_per_group

    x_dtype = C_ptr.dtype.element_ty
    dB_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # 1. Diagonal: dCB^T @ C (lower-triangular k >= m)
    k_start = (pid_m * BLOCK_M // BLOCK_K) * BLOCK_K
    dcb_base = ((pid_b * nchunks + pid_c) * ngroups + pid_g) * CHUNK_SIZE * CHUNK_SIZE
    for start_k in tl.range(k_start, CHUNK_SIZE, BLOCK_K, num_stages=1):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        tok_k = pid_b * seqlen + chunk_start + offs_k
        mask_k = offs_k < chunk_len
        valid_km = mask_k[:, None] & mask_m[None, :] & (offs_k[:, None] >= offs_m[None, :])
        dcb_km = tl.load(
            dCB_ptr + dcb_base + offs_k[:, None] * CHUNK_SIZE + offs_m[None, :],
            mask=valid_km,
            other=0.0,
        )
        dcb_t = tl.trans(dcb_km)
        C_tile = tl.load(
            C_ptr + tok_k[:, None] * stride_C_l + pid_g * dstate + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        dB_acc = _dot_pair(
            dcb_t if IS_FP32 else dcb_t.to(x_dtype), C_tile if IS_FP32 else C_tile.to(x_dtype), dB_acc, IS_FP32
        )

    # 2. Chunk-state: sum_{h in group} (x_h @ dchunk_states_h) * exp(dA_last - dA_m) * dt_m
    if HAS_SEQ_IDX:
        seq_last = tl.load(seq_idx_ptr + pid_b * seqlen + chunk_start + last_q)
        seq_m = tl.load(seq_idx_ptr + tok_m, mask=mask_m, other=-1)
        valid_last = mask_m & (seq_m == seq_last)
    else:
        valid_last = mask_m

    B_tile = tl.load(
        B_ptr + tok_m[:, None] * stride_B_l + pid_g * dstate + offs_n[None, :],
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    )
    x_row_off = tok_m[:, None] * stride_x_l
    not_last_m = offs_m < last_q

    if SINGLE_P:
        offs_p_single = tl.arange(0, BLOCK_P)
        mask_p_single = offs_p_single < headdim
    for h_off in tl.range(0, heads_per_group, num_stages=H_STAGES):
        h = pid_g * heads_per_group + h_off
        dt_base = ((pid_b * nheads + h) * nchunks + pid_c) * CHUNK_SIZE
        dA_cs_last = tl.load(dA_cs_ptr + dt_base + last_q)
        dA_cs_m = tl.load(dA_cs_ptr + dt_base + offs_m, mask=mask_m, other=0.0)
        dt_m = tl.load(dt_ptr + dt_base + offs_m, mask=mask_m, other=0.0)
        diff_last = (dA_cs_last - dA_cs_m).to(tl.float32)
        decay_m = tl.where(valid_last, _fast_exp(tl.where(valid_last, diff_last, 0.0), IS_FP32), 0.0)

        dc_base = ((pid_b * nchunks + pid_c) * nheads + h) * headdim * dstate
        h_off_p = h * headdim
        if SINGLE_P:
            x_tile = tl.load(
                x_ptr + x_row_off + h_off_p + offs_p_single[None, :],
                mask=mask_m[:, None] & mask_p_single[None, :],
                other=0.0,
            )
            dc_tile = tl.load(
                dchunk_states_ptr + dc_base + offs_p_single[:, None] * dstate + offs_n[None, :],
                mask=mask_p_single[:, None] & mask_n[None, :],
                other=0.0,
            )
            xdc = _dot_pair(
                x_tile if IS_FP32 else x_tile.to(x_dtype),
                dc_tile if IS_FP32 else dc_tile.to(x_dtype),
                tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32),
                IS_FP32,
            )
        else:
            xdc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for start_p in range(0, headdim, BLOCK_P):
                offs_p = start_p + tl.arange(0, BLOCK_P)
                mask_p = offs_p < headdim
                x_tile = tl.load(
                    x_ptr + x_row_off + h_off_p + offs_p[None, :],
                    mask=mask_m[:, None] & mask_p[None, :],
                    other=0.0,
                )
                dc_tile = tl.load(
                    dchunk_states_ptr + dc_base + offs_p[:, None] * dstate + offs_n[None, :],
                    mask=mask_p[:, None] & mask_n[None, :],
                    other=0.0,
                )
                xdc = _dot_pair(
                    x_tile if IS_FP32 else x_tile.to(x_dtype),
                    dc_tile if IS_FP32 else dc_tile.to(x_dtype),
                    xdc,
                    IS_FP32,
                )

        dB_acc += xdc * (decay_m * dt_m)[:, None]
        w_m = tl.sum(xdc * B_tile.to(tl.float32), axis=1) * decay_m
        # m == last_q has dA_cs[last_q] - dA_cs[m] == 0 identically; excluding it avoids (+ddA) + (-ddA) cancellation.
        ddA_m = tl.where(not_last_m, w_m * dt_m, 0.0)

        da_base = ((pid_b * nheads + h) * nchunks + pid_c) * K_DA * CHUNK_SIZE
        dt_pbase = ((pid_b * nheads + h) * nchunks + pid_c) * K_DT * CHUNK_SIZE
        last_base = ((pid_b * nheads + h) * nchunks + pid_c) * K_LAST
        tl.store(ddt_parts_ptr + dt_pbase + (K_OFF_DT_ST + pid_n) * CHUNK_SIZE + offs_m, w_m, mask=offs_m < CHUNK_SIZE)
        tl.store(
            ddA_cs_parts_ptr + da_base + (K_OFF_ST + pid_n) * CHUNK_SIZE + offs_m,
            (-ddA_m).to(ddA_cs_parts_ptr.dtype.element_ty),
            mask=offs_m < CHUNK_SIZE,
        )
        ddA_last_val = tl.sum(ddA_m.to(tl.float64), axis=0) if IS_FP32 else tl.sum(ddA_m, axis=0)
        tl.store(
            ddA_last_parts_ptr + last_base + K_OFF_LAST_ST + pid_mn,
            ddA_last_val.to(ddA_last_parts_ptr.dtype.element_ty),
        )

    tl.store(
        dB_ptr + tok_m[:, None] * stride_dB_l + pid_g * dstate + offs_n[None, :],
        dB_acc.to(dB_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "nheads",
        "ngroups",
        "headdim",
        "dstate",
        "heads_per_group",
        "stride_x_l",
        "stride_B_l",
        "stride_dx_l",
    ]
)
def _chunk_scan_bwd_dx_kernel(
    CB_ptr,
    dout_ptr,
    x_ptr,
    dt_ptr,
    dA_cs_ptr,
    B_ptr,
    dchunk_states_ptr,
    D_ptr,
    seq_idx_ptr,
    dx_ptr,
    dD_part_ptr,
    seqlen,
    nchunks,
    nheads,
    ngroups,
    headdim,
    dstate,
    heads_per_group,
    stride_x_l,
    stride_B_l,
    stride_dx_l,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_DSTATE: tl.constexpr,
    HAS_D: tl.constexpr,
    WRITE_DD: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    H_TILE: tl.constexpr = 1,
    ALIGNED: tl.constexpr = False,
):
    """B5: dx [B, L, H, P] (diagonal + chunk-state + skip) and partial dD [B, C, n_bm, n_bn, H]."""
    if ALIGNED:
        headdim = tl.multiple_of(headdim, 8)
        dstate = tl.multiple_of(dstate, 8)
        stride_x_l = tl.multiple_of(stride_x_l, 8)
        stride_B_l = tl.multiple_of(stride_B_l, 8)
        stride_dx_l = tl.multiple_of(stride_dx_l, 8)
    pid_mn = tl.program_id(0)
    pid_bhg = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)
    n_ht = nheads // H_TILE
    pid_b = pid_bhg // n_ht
    h_base = (pid_bhg % n_ht) * H_TILE
    pid_g = h_base // heads_per_group

    num_m = tl.cdiv(CHUNK_SIZE, BLOCK_M)
    num_n = tl.cdiv(headdim, BLOCK_N)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    last_q = chunk_len - 1
    mask_m = offs_m < chunk_len
    mask_n = offs_n < headdim
    tok_m = pid_b * seqlen + chunk_start + offs_m

    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + tok_m, mask=mask_m, other=-1)
        seq_last = tl.load(seq_idx_ptr + pid_b * seqlen + chunk_start + last_q)
        valid_last = mask_m & (seq_m == seq_last)
    else:
        valid_last = mask_m

    x_dtype = x_ptr.dtype.element_ty
    cb_base = ((pid_b * nchunks + pid_c) * ngroups + pid_g) * CHUNK_SIZE * CHUNK_SIZE
    if HAS_D and BLOCK_M == BLOCK_K:
        valid_diag = mask_m[:, None] & mask_m[None, :] & (offs_m[:, None] >= offs_m[None, :])
        if HAS_SEQ_IDX:
            valid_diag = valid_diag & (seq_m[:, None] == seq_m[None, :])
        valid_diag_mk = tl.trans(valid_diag)

    for h_sub in tl.range(0, H_TILE, num_stages=1):
        pid_h = h_base + h_sub
        dt_base = ((pid_b * nheads + pid_h) * nchunks + pid_c) * CHUNK_SIZE
        dA_cs_m = tl.load(dA_cs_ptr + dt_base + offs_m, mask=mask_m, other=0.0)
        dt_m = tl.load(dt_ptr + dt_base + offs_m, mask=mask_m, other=0.0)
        dA_cs_last = tl.load(dA_cs_ptr + dt_base + last_q)

        # 1. Chunk-state term first so only one (BLOCK_M, BLOCK_N) accumulator stays live.
        acc_st = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        dc_base = ((pid_b * nchunks + pid_c) * nheads + pid_h) * headdim * dstate
        for start_d in range(0, dstate, BLOCK_DSTATE):
            offs_d = start_d + tl.arange(0, BLOCK_DSTATE)
            mask_d = offs_d < dstate
            B_tile = tl.load(
                B_ptr + tok_m[:, None] * stride_B_l + pid_g * dstate + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            dc_tile = tl.load(
                dchunk_states_ptr + dc_base + offs_n[:, None] * dstate + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            dc_t = tl.trans(dc_tile if IS_FP32 else dc_tile.to(x_dtype))
            acc_st = _dot_pair(B_tile if IS_FP32 else B_tile.to(x_dtype), dc_t, acc_st, IS_FP32)

        diff_last = (dA_cs_last - dA_cs_m).to(tl.float32)
        decay_last = tl.where(valid_last, _fast_exp(tl.where(valid_last, diff_last, 0.0), IS_FP32), 0.0)
        acc = acc_st * decay_last[:, None]

        # 2. Diagonal: sum_{k >= m, same_doc} CB[k, m] * exp(dA_k - dA_m) * dout[k]
        if HAS_D and BLOCK_M == BLOCK_K:
            # Peel diagonal tile (start_k == pid_m * BLOCK_M) so dout_m is loaded once for diag MMA, dD, and D*dout_m.
            dout_m_raw = tl.load(
                dout_ptr + (tok_m[:, None] * nheads + pid_h) * headdim + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            cb_diag = tl.load(
                CB_ptr + cb_base + offs_m[:, None] * CHUNK_SIZE + offs_m[None, :],
                mask=valid_diag,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            cb_diag_t = tl.trans(cb_diag)
            diff_diag = (dA_cs_m[None, :] - dA_cs_m[:, None]).to(tl.float32)
            decay_diag = _fast_exp(tl.where(valid_diag_mk, diff_diag, 0.0), IS_FP32)
            scores_diag = tl.where(valid_diag_mk, cb_diag_t * decay_diag, 0.0)
            acc = _dot_pair(
                scores_diag if IS_FP32 else scores_diag.to(x_dtype),
                dout_m_raw if IS_FP32 else dout_m_raw.to(x_dtype),
                acc,
                IS_FP32,
            )
            if WRITE_DD:
                x_m = tl.load(
                    x_ptr + tok_m[:, None] * stride_x_l + pid_h * headdim + offs_n[None, :],
                    mask=mask_m[:, None] & mask_n[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                dD_off = (((pid_b * nchunks + pid_c) * num_m + pid_m) * num_n + pid_n) * nheads + pid_h
                tl.store(dD_part_ptr + dD_off, tl.sum(dout_m_raw.to(tl.float32) * x_m))
            for start_k in range(pid_m * BLOCK_M + BLOCK_K, CHUNK_SIZE, BLOCK_K):
                offs_k = start_k + tl.arange(0, BLOCK_K)
                tok_k = pid_b * seqlen + chunk_start + offs_k
                mask_k = offs_k < chunk_len
                valid_km = mask_k[:, None] & mask_m[None, :]
                if HAS_SEQ_IDX:
                    seq_k = tl.load(seq_idx_ptr + tok_k, mask=mask_k, other=-1)
                    valid_km = valid_km & (seq_k[:, None] == seq_m[None, :])
                cb_km = tl.load(
                    CB_ptr + cb_base + offs_k[:, None] * CHUNK_SIZE + offs_m[None, :],
                    mask=valid_km,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
                cb_t = tl.trans(cb_km)
                valid_mk = tl.trans(valid_km)
                dA_cs_k = tl.load(dA_cs_ptr + dt_base + offs_k, mask=mask_k, other=0.0)
                diff_km = (dA_cs_k[None, :] - dA_cs_m[:, None]).to(tl.float32)
                decay = _fast_exp(tl.where(valid_mk, diff_km, 0.0), IS_FP32)
                scores = tl.where(valid_mk, cb_t * decay, 0.0)
                dout_tile = tl.load(
                    dout_ptr + (tok_k[:, None] * nheads + pid_h) * headdim + offs_n[None, :],
                    mask=mask_k[:, None] & mask_n[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                acc = _dot_pair(
                    scores if IS_FP32 else scores.to(x_dtype),
                    dout_tile if IS_FP32 else dout_tile.to(x_dtype),
                    acc,
                    IS_FP32,
                )
            D_val = tl.load(D_ptr + pid_h).to(tl.float32)
            dx_val = acc * dt_m[:, None] + dout_m_raw.to(tl.float32) * D_val
        else:
            k_start = (pid_m * BLOCK_M // BLOCK_K) * BLOCK_K
            for start_k in range(k_start, CHUNK_SIZE, BLOCK_K):
                offs_k = start_k + tl.arange(0, BLOCK_K)
                tok_k = pid_b * seqlen + chunk_start + offs_k
                mask_k = offs_k < chunk_len
                valid_km = mask_k[:, None] & mask_m[None, :]
                if HAS_SEQ_IDX:
                    seq_k = tl.load(seq_idx_ptr + tok_k, mask=mask_k, other=-1)
                    valid_km = valid_km & (seq_k[:, None] == seq_m[None, :])
                cb_km = tl.load(
                    CB_ptr + cb_base + offs_k[:, None] * CHUNK_SIZE + offs_m[None, :],
                    mask=valid_km,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
                cb_t = tl.trans(cb_km)
                valid_mk = tl.trans(valid_km)
                dA_cs_k = tl.load(dA_cs_ptr + dt_base + offs_k, mask=mask_k, other=0.0)
                diff_km = (dA_cs_k[None, :] - dA_cs_m[:, None]).to(tl.float32)
                decay = _fast_exp(tl.where(valid_mk, diff_km, 0.0), IS_FP32)
                scores = tl.where(valid_mk, cb_t * decay, 0.0)
                dout_tile = tl.load(
                    dout_ptr + (tok_k[:, None] * nheads + pid_h) * headdim + offs_n[None, :],
                    mask=mask_k[:, None] & mask_n[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                acc = _dot_pair(
                    scores if IS_FP32 else scores.to(x_dtype),
                    dout_tile if IS_FP32 else dout_tile.to(x_dtype),
                    acc,
                    IS_FP32,
                )
            dx_val = acc * dt_m[:, None]
            if HAS_D:
                D_val = tl.load(D_ptr + pid_h).to(tl.float32)
                dout_m = tl.load(
                    dout_ptr + (tok_m[:, None] * nheads + pid_h) * headdim + offs_n[None, :],
                    mask=mask_m[:, None] & mask_n[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                dx_val += dout_m * D_val
                if WRITE_DD:
                    x_m = tl.load(
                        x_ptr + tok_m[:, None] * stride_x_l + pid_h * headdim + offs_n[None, :],
                        mask=mask_m[:, None] & mask_n[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    dD_off = (((pid_b * nchunks + pid_c) * num_m + pid_m) * num_n + pid_n) * nheads + pid_h
                    tl.store(dD_part_ptr + dD_off, tl.sum(dout_m * x_m))

        dx_ptrs = tok_m[:, None] * stride_dx_l + pid_h * headdim + offs_n[None, :]
        tl.store(dx_ptr + dx_ptrs, dx_val.to(dx_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(
    do_not_specialize=["seqlen", "nchunks", "nheads", "dt_min", "dt_max", "stride_dt_l", "stride_ddt_l", "a_is_log"]
)
def _chunk_cumsum_bwd_kernel(
    ddA_cs_parts_ptr,
    ddA_last_parts_ptr,
    ddt_parts_ptr,
    dt_raw_ptr,
    dt_out_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    dD_tile_part_ptr,
    ddt_raw_ptr,
    dA_part_ptr,
    ddt_bias_part_ptr,
    dD_part_ptr,
    seqlen,
    nchunks,
    nheads,
    dt_min,
    dt_max,
    stride_dt_l,
    stride_ddt_l,
    a_is_log,
    CHUNK_SIZE: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    K_DA: tl.constexpr,
    K_DT: tl.constexpr,
    K_DT_B3: tl.constexpr,
    BLOCK_Q3: tl.constexpr,
    K_LAST: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_DT_LIMIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_D_FOLD: tl.constexpr,
    WRITE_DA: tl.constexpr,
    WRITE_DDT_BIAS: tl.constexpr,
    N_D_TILES: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """B6: fuse partial reductions + reverse segmented cumsum + optional dD tile fold -> ddt_raw and grad_parts."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_hb = tl.program_id(2).to(tl.int64)

    offs_h = pid_hb * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_q = tl.arange(0, Q_PAD)
    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    last_q = chunk_len - 1
    offs_l = chunk_start + offs_q
    mask_h = offs_h < nheads
    mask_q = offs_q < chunk_len
    mask_hq = mask_h[:, None] & mask_q[None, :]
    tok_l = pid_b * seqlen + offs_l

    bhc = (pid_b * nheads + offs_h[:, None]) * nchunks + pid_c
    acc_dtype = tl.float64 if IS_FP32 else tl.float32
    ddA_cs = tl.zeros((BLOCK_H, Q_PAD), dtype=acc_dtype)
    for k in tl.static_range(K_DA):
        ddA_cs += tl.load(
            ddA_cs_parts_ptr + (bhc * K_DA + k) * CHUNK_SIZE + offs_q[None, :],
            mask=mask_hq,
            other=0.0,
            eviction_policy="evict_first",
        ).to(acc_dtype)

    ddA_last = tl.zeros((BLOCK_H,), dtype=acc_dtype)
    bhc_1d = (pid_b * nheads + offs_h) * nchunks + pid_c
    for start_k in range(0, K_LAST, 64):
        offs_k = start_k + tl.arange(0, 64)
        mask_hk = mask_h[:, None] & (offs_k[None, :] < K_LAST)
        vals = tl.load(
            ddA_last_parts_ptr + bhc_1d[:, None] * K_LAST + offs_k[None, :],
            mask=mask_hk,
            other=0.0,
            eviction_policy="evict_first",
        )
        ddA_last += tl.sum(vals.to(acc_dtype), axis=1)
    ddA_cs = tl.where(offs_q[None, :] == last_q, ddA_cs + ddA_last[:, None], ddA_cs)

    if HAS_SEQ_IDX:
        seg_0 = tl.load(seq_idx_ptr + pid_b * seqlen + pid_c * CHUNK_SIZE)
        seg = tl.load(seq_idx_ptr + tok_l, mask=mask_q, other=seg_0)
        if (tl.min(seg, axis=0) == seg_0) & (tl.max(seg, axis=0) == seg_0):
            ddA_raw = tl.cumsum(ddA_cs, axis=1, reverse=True)
        else:
            seg_2d = tl.broadcast_to(seg[None, :], (BLOCK_H, Q_PAD))
            ddA_raw, _ = tl.associative_scan((ddA_cs, seg_2d), axis=1, combine_fn=_seg_cumsum_combine, reverse=True)
    else:
        ddA_raw = tl.cumsum(ddA_cs, axis=1, reverse=True)
    ddA = tl.where(mask_hq, ddA_raw.to(tl.float32), 0.0)

    ddt = tl.zeros((BLOCK_H, Q_PAD), dtype=tl.float32)
    for k in tl.static_range(K_DT):
        if k < K_DT_B3:  # noqa: SIM108
            dt_mask = mask_hq & (offs_q[None, :] < (k + 1) * BLOCK_Q3)
        else:
            dt_mask = mask_hq
        ddt += tl.load(
            ddt_parts_ptr + (bhc * K_DT + k) * CHUNK_SIZE + offs_q[None, :],
            mask=dt_mask,
            other=0.0,
            eviction_policy="evict_first",
        )

    if WRITE_DA:
        dt_out = tl.load(
            dt_out_ptr + bhc * CHUNK_SIZE + offs_q[None, :], mask=mask_hq, other=0.0, eviction_policy="evict_first"
        )
    A_raw = tl.load(A_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    A_val = tl.where(a_is_log != 0, -_libdevice_exp(tl.where(a_is_log != 0, A_raw, 0.0)), A_raw)

    if WRITE_DA:
        dA_chunk = tl.sum(ddA * dt_out, axis=1)
        dA_chunk = tl.where(a_is_log != 0, dA_chunk * A_val, dA_chunk)
    ddt_clamped = ddt + ddA * A_val[:, None]

    dt_raw = tl.load(
        dt_raw_ptr + tok_l[None, :] * stride_dt_l + offs_h[:, None],
        mask=mask_hq,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    if HAS_DT_BIAS:
        dt_pre = dt_raw + tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)[:, None]
    else:
        dt_pre = dt_raw

    if HAS_DT_LIMIT:
        dt_sp = (
            tl.where(dt_pre <= 20.0, tl.log(1.0 + tl.exp(tl.minimum(dt_pre, 20.0))), dt_pre) if DT_SOFTPLUS else dt_pre
        )
        clamp_mask = (dt_sp >= dt_min) & (dt_sp <= dt_max)
        ddt_sp = tl.where(mask_hq & clamp_mask, ddt_clamped, 0.0)
    else:
        ddt_sp = tl.where(mask_hq, ddt_clamped, 0.0)
    ddt_pre = ddt_sp * tl.where(dt_pre <= 20.0, tl.sigmoid(dt_pre), 1.0) if DT_SOFTPLUS else ddt_sp

    tl.store(
        ddt_raw_ptr + tok_l[None, :] * stride_ddt_l + offs_h[:, None],
        ddt_pre.to(ddt_raw_ptr.dtype.element_ty),
        mask=mask_hq,
    )
    part_ptrs = (pid_b * nchunks + pid_c) * nheads + offs_h
    if WRITE_DA:
        tl.store(dA_part_ptr + part_ptrs, dA_chunk, mask=mask_h)
    if WRITE_DDT_BIAS:
        tl.store(ddt_bias_part_ptr + part_ptrs, tl.sum(ddt_pre, axis=1), mask=mask_h)
    if HAS_D_FOLD:
        dD_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dD_tbase = (pid_b * nchunks + pid_c) * N_D_TILES * nheads
        for t in tl.static_range(N_D_TILES):
            dD_acc += tl.load(dD_tile_part_ptr + dD_tbase + t * nheads + offs_h, mask=mask_h, other=0.0)
        tl.store(dD_part_ptr + part_ptrs, dD_acc, mask=mask_h)


@triton.jit(do_not_specialize=["n_rows", "nheads"])
def _reduce_ssd_grad_parts_kernel(
    grad_parts_ptr,
    out0_ptr,
    out1_ptr,
    out2_ptr,
    n_rows,
    nheads,
    N_PARTS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    part = tl.program_id(0)
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < nheads
    base = tl.cast(part, tl.int64) * n_rows * nheads
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for r in range(0, n_rows):
        acc += tl.load(grad_parts_ptr + base + r * nheads + offs_h, mask=mask_h, other=0.0)
    if part == 0:
        tl.store(out0_ptr + offs_h, acc.to(out0_ptr.dtype.element_ty), mask=mask_h)
    elif part == 1:
        if N_PARTS >= 2:
            tl.store(out1_ptr + offs_h, acc.to(out1_ptr.dtype.element_ty), mask=mask_h)
    else:
        if N_PARTS >= 3:
            tl.store(out2_ptr + offs_h, acc.to(out2_ptr.dtype.element_ty), mask=mask_h)


def mamba2_ssd_cb_forward(C: torch.Tensor, B: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """Compute Stage-4 lower-triangular grouped ``CB = C @ B^T`` in fp32 (shared by forward and lean replay bwd)."""
    batch, seqlen, ngroups, dstate = B.shape
    nchunks = triton.cdiv(seqlen, chunk_size)
    device = B.device
    dev_idx = device.index if device.type == "cuda" and device.index is not None else -1
    is_fp32 = B.dtype == torch.float32
    stages = 2 if is_fp32 else 3
    B_t, B_sl = _ensure_token_strided(B)
    C_t, C_sl = _ensure_token_strided(C)
    CB = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=device, dtype=torch.float32)
    bm4, bn4, bk4 = _tile_dim(chunk_size), _tile_dim(chunk_size), _tile_dim(dstate)
    even_chunk = (chunk_size % bm4 == 0) and (chunk_size % bn4 == 0)
    even_dstate = dstate % bk4 == 0
    aligned_s4 = (dstate % 8 == 0) and (C_sl % 8 == 0) and (B_sl % 8 == 0)
    n_blocks4 = triton.cdiv(chunk_size, bm4)
    n_tri4 = n_blocks4 * (n_blocks4 + 1) // 2
    g4 = (n_tri4, nchunks, batch * ngroups)
    k4 = (
        "mamba2_ssd_s4",
        dev_idx,
        C_t.dtype,
        B_t.dtype,
        CB.dtype,
        chunk_size,
        bm4,
        bn4,
        bk4,
        is_fp32,
        even_chunk,
        even_dstate,
        aligned_s4,
        stages,
    )
    a4 = ((C_t.data_ptr() | B_t.data_ptr() | CB.data_ptr()) & 15) | (
        (seqlen | nchunks | ngroups | dstate | C_sl | B_sl) >> 31
    )
    r4 = (C_t, B_t, CB, seqlen, nchunks, ngroups, dstate, C_sl, B_sl)
    if not try_direct_launch(_bmm_chunk_fwd_kernel, *g4, k4, dev_idx, a4, r4):
        launch_triton_kernel(
            _bmm_chunk_fwd_kernel,
            g4,
            k4,
            dev_idx,
            a4,
            r4,
            {
                "CHUNK_SIZE": chunk_size,
                "BLOCK_M": bm4,
                "BLOCK_N": bn4,
                "BLOCK_K": bk4,
                "IS_FP32": is_fp32,
                "EVEN_CHUNK": even_chunk,
                "EVEN_DSTATE": even_dstate,
                "ALIGNED": aligned_s4,
                "num_warps": 4,
                "num_stages": stages,
            },
        )
    return CB


def mamba2_ssd_forward(
    x: torch.Tensor,
    dt_raw: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    seq_idx: torch.Tensor | None,
    return_final_states: bool,
    *,
    a_is_log: bool = False,
):
    """Run the 5-stage Triton SSD forward pass and return ``(out, final_states, saved)``."""
    batch, seqlen, nheads, headdim = x.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    heads_per_group = nheads // ngroups
    nchunks = triton.cdiv(seqlen, chunk_size)
    device = x.device
    dev_idx = device.index if device.type == "cuda" and device.index is not None else -1
    is_fp32 = x.dtype == torch.float32
    dstate_cap = 64 if is_fp32 else 128

    x, x_sl = _ensure_token_strided(x)
    dt_raw, dt_sl = _ensure_token_strided(dt_raw)
    B, B_sl = _ensure_token_strided(B)
    C, C_sl = _ensure_token_strided(C)
    A_c = A.contiguous()
    D_c = D.contiguous() if D is not None else None
    dt_bias_c = dt_bias.contiguous() if dt_bias is not None else None
    init_c = initial_states.contiguous() if initial_states is not None else None
    seq_c = (
        (
            seq_idx
            if (seq_idx.device == device and seq_idx.dtype == torch.int32 and seq_idx.is_contiguous())
            else seq_idx.to(device=device, dtype=torch.int32).contiguous()
        )
        if seq_idx is not None
        else None
    )
    has_seq = seq_c is not None
    seq_arg = seq_c if has_seq else x
    dt_bias_arg = dt_bias_c if dt_bias_c is not None else A_c
    D_arg = D_c if D_c is not None else A_c
    a_is_log_i = 1 if a_is_log else 0
    dt_min_f = float(dt_limit[0])
    dt_max_f = float(dt_limit[1])

    # Stage 1: dt + segmented dA_cumsum (fp64 on fp32 path to avoid cancellation; fp32 log2 units on bf16/fp16).
    dt_out = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float32)
    dA_cs = torch.empty(
        (batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float64 if is_fp32 else torch.float32
    )
    q_pad = triton.next_power_of_2(chunk_size)
    block_h = (
        4
        if (nheads >= 8 and batch * nchunks * triton.cdiv(nheads, 8) < 128)
        else min(8, triton.next_power_of_2(nheads))
    )
    has_bias = dt_bias_c is not None
    g1 = (batch, nchunks, triton.cdiv(nheads, block_h))
    k1 = (
        "mamba2_ssd_s1",
        dev_idx,
        dt_raw.dtype,
        A_c.dtype,
        dt_bias_arg.dtype,
        seq_arg.dtype,
        dt_out.dtype,
        dA_cs.dtype,
        chunk_size,
        q_pad,
        block_h,
        has_bias,
        dt_softplus,
        has_seq,
        is_fp32,
    )
    a1 = (
        dt_raw.data_ptr()
        | A_c.data_ptr()
        | dt_bias_arg.data_ptr()
        | seq_arg.data_ptr()
        | dt_out.data_ptr()
        | dA_cs.data_ptr()
    ) & 15
    r1 = (
        dt_raw,
        A_c,
        dt_bias_arg,
        seq_arg,
        dt_out,
        dA_cs,
        seqlen,
        nchunks,
        nheads,
        dt_min_f,
        dt_max_f,
        dt_sl,
        a_is_log_i,
    )
    if not try_direct_launch(_chunk_cumsum_fwd_kernel, *g1, k1, dev_idx, a1, r1):
        launch_triton_kernel(
            _chunk_cumsum_fwd_kernel,
            g1,
            k1,
            dev_idx,
            a1,
            r1,
            {
                "CHUNK_SIZE": chunk_size,
                "Q_PAD": q_pad,
                "BLOCK_H": block_h,
                "HAS_DT_BIAS": has_bias,
                "DT_SOFTPLUS": dt_softplus,
                "HAS_SEQ_IDX": has_seq,
                "IS_FP32": is_fp32,
                "num_warps": 4,
            },
        )

    # Stage 2+3: fused register-resident fp32 intra-chunk MMA + inter-chunk state passing when CTA grid saturates SMs.
    ht = _resolve_head_tile(nheads, heads_per_group, batch, nchunks)
    bm_sp, bn_sp, bk_sp = _tile_dim(headdim), _tile_dim(dstate, 64), _tile_dim(chunk_size, 64)
    num_mn_sp = triton.cdiv(headdim, bm_sp) * triton.cdiv(dstate, bn_sp)
    use_fused_s23 = nchunks >= 8 and batch * nheads * num_mn_sp >= 128
    prev_states = torch.empty((batch, nchunks, nheads, headdim, dstate), device=device, dtype=x.dtype)
    final_states = (
        torch.empty((batch, nheads, headdim, dstate), device=device, dtype=torch.float32)
        if return_final_states
        else None
    )
    init_arg = init_c if init_c is not None else prev_states
    final_arg = final_states if final_states is not None else prev_states
    has_init = init_c is not None
    aligned_s2 = (headdim % 8 == 0) and (dstate % 8 == 0) and (x_sl % 8 == 0) and (B_sl % 8 == 0)
    if use_fused_s23:
        s23_stages = 2
        g23 = (nheads * num_mn_sp, batch)
        k23 = (
            "mamba2_ssd_s23",
            dev_idx,
            x.dtype,
            B.dtype,
            dt_out.dtype,
            dA_cs.dtype,
            init_arg.dtype,
            seq_arg.dtype,
            prev_states.dtype,
            final_arg.dtype,
            chunk_size,
            bm_sp,
            bn_sp,
            bk_sp,
            has_init,
            return_final_states,
            has_seq,
            is_fp32,
            s23_stages,
            aligned_s2,
        )
        a23 = (
            x.data_ptr()
            | B.data_ptr()
            | dt_out.data_ptr()
            | dA_cs.data_ptr()
            | init_arg.data_ptr()
            | seq_arg.data_ptr()
            | prev_states.data_ptr()
            | final_arg.data_ptr()
        ) & 15
        r23 = (
            x,
            B,
            dt_out,
            dA_cs,
            init_arg,
            seq_arg,
            prev_states,
            final_arg,
            seqlen,
            nchunks,
            nheads,
            headdim,
            dstate,
            heads_per_group,
            x_sl,
            B_sl,
        )
        if not try_direct_launch(_chunk_state_passing_fwd_kernel, *g23, 1, k23, dev_idx, a23, r23):
            launch_triton_kernel(
                _chunk_state_passing_fwd_kernel,
                g23,
                k23,
                dev_idx,
                a23,
                r23,
                {
                    "CHUNK_SIZE": chunk_size,
                    "BLOCK_M": bm_sp,
                    "BLOCK_N": bn_sp,
                    "BLOCK_K": bk_sp,
                    "HAS_INITSTATES": has_init,
                    "HAS_FINAL": return_final_states,
                    "HAS_SEQ_IDX": has_seq,
                    "IS_FP32": is_fp32,
                    "ALIGNED": aligned_s2,
                    "num_warps": 4,
                    "num_stages": s23_stages,
                },
            )
    else:
        chunk_states = torch.empty((batch, nchunks, nheads, headdim, dstate), device=device, dtype=torch.float32)
        bm2, bn2, bk2 = _tile_dim(headdim), _tile_dim(dstate, dstate_cap), _tile_dim(chunk_size, 64)
        s2_stages = 2
        g2 = (triton.cdiv(headdim, bm2) * triton.cdiv(dstate, bn2), batch * (nheads // ht), nchunks)
        k2 = (
            "mamba2_ssd_s2",
            dev_idx,
            x.dtype,
            B.dtype,
            dt_out.dtype,
            dA_cs.dtype,
            seq_arg.dtype,
            chunk_states.dtype,
            chunk_size,
            bm2,
            bn2,
            bk2,
            has_seq,
            is_fp32,
            s2_stages,
            ht,
            aligned_s2,
        )
        a2 = (
            x.data_ptr()
            | B.data_ptr()
            | dt_out.data_ptr()
            | dA_cs.data_ptr()
            | seq_arg.data_ptr()
            | chunk_states.data_ptr()
        ) & 15
        r2 = (
            x,
            B,
            dt_out,
            dA_cs,
            seq_arg,
            chunk_states,
            seqlen,
            nchunks,
            nheads,
            headdim,
            dstate,
            heads_per_group,
            x_sl,
            B_sl,
        )
        if not try_direct_launch(_chunk_state_fwd_kernel, *g2, k2, dev_idx, a2, r2):
            launch_triton_kernel(
                _chunk_state_fwd_kernel,
                g2,
                k2,
                dev_idx,
                a2,
                r2,
                {
                    "CHUNK_SIZE": chunk_size,
                    "BLOCK_M": bm2,
                    "BLOCK_N": bn2,
                    "BLOCK_K": bk2,
                    "HAS_SEQ_IDX": has_seq,
                    "IS_FP32": is_fp32,
                    "H_TILE": ht,
                    "ALIGNED": aligned_s2,
                    "num_warps": 4,
                    "num_stages": s2_stages,
                },
            )

        # Stage 3: inter-chunk state passing (recurrence in fp32, stored prev_states in x.dtype to halve HBM & VRAM)
        dim = headdim * dstate
        aligned_dim = (dim % 8) == 0
        block_d = min(512, triton.next_power_of_2(dim))
        g3 = (batch, nheads, triton.cdiv(dim, block_d))
        k3 = (
            "mamba2_ssd_s3",
            dev_idx,
            chunk_states.dtype,
            dA_cs.dtype,
            init_arg.dtype,
            seq_arg.dtype,
            prev_states.dtype,
            final_arg.dtype,
            chunk_size,
            block_d,
            has_init,
            return_final_states,
            has_seq,
            is_fp32,
            aligned_dim,
        )
        a3 = (
            chunk_states.data_ptr()
            | dA_cs.data_ptr()
            | init_arg.data_ptr()
            | seq_arg.data_ptr()
            | prev_states.data_ptr()
            | final_arg.data_ptr()
        ) & 15
        r3 = (chunk_states, dA_cs, init_arg, seq_arg, prev_states, final_arg, seqlen, nchunks, nheads, dim)
        if not try_direct_launch(_state_passing_fwd_kernel, *g3, k3, dev_idx, a3, r3):
            launch_triton_kernel(
                _state_passing_fwd_kernel,
                g3,
                k3,
                dev_idx,
                a3,
                r3,
                {
                    "CHUNK_SIZE": chunk_size,
                    "BLOCK_SIZE": block_d,
                    "HAS_INITSTATES": has_init,
                    "HAS_FINAL": return_final_states,
                    "HAS_SEQ_IDX": has_seq,
                    "IS_FP32": is_fp32,
                    "ALIGNED": aligned_dim,
                    "num_warps": 4,
                },
            )
        del chunk_states

    # Stage 4: grouped CB = C @ B^T (lower-triangular tiles packed tightly; fp32 preserves scan/gradient precision)
    CB = mamba2_ssd_cb_forward(C, B, chunk_size)

    # Stage 5: fused intra-chunk + off-diagonal + skip scan output (BLOCK_M=64 skips upper-triangular half).
    out = torch.empty((batch, seqlen, nheads, headdim), device=device, dtype=x.dtype)
    bm5, bn5 = _tile_dim(chunk_size, 64), _tile_dim(headdim)
    bk5, bds5 = _tile_dim(chunk_size), _tile_dim(dstate)
    has_D = D_c is not None
    s5_stages = 2
    aligned_s5 = (headdim % 8 == 0) and (dstate % 8 == 0) and (x_sl % 8 == 0) and (C_sl % 8 == 0)
    g5 = (triton.cdiv(chunk_size, bm5) * triton.cdiv(headdim, bn5), batch * (nheads // ht), nchunks)
    k5 = (
        "mamba2_ssd_s5",
        dev_idx,
        CB.dtype,
        x.dtype,
        dt_out.dtype,
        dA_cs.dtype,
        C.dtype,
        prev_states.dtype,
        D_arg.dtype,
        seq_arg.dtype,
        out.dtype,
        chunk_size,
        bm5,
        bn5,
        bk5,
        bds5,
        has_D,
        has_seq,
        is_fp32,
        s5_stages,
        ht,
        aligned_s5,
    )
    a5 = (
        CB.data_ptr()
        | x.data_ptr()
        | dt_out.data_ptr()
        | dA_cs.data_ptr()
        | C.data_ptr()
        | prev_states.data_ptr()
        | D_arg.data_ptr()
        | seq_arg.data_ptr()
        | out.data_ptr()
    ) & 15
    r5 = (
        CB,
        x,
        dt_out,
        dA_cs,
        C,
        prev_states,
        D_arg,
        seq_arg,
        out,
        seqlen,
        nchunks,
        nheads,
        ngroups,
        headdim,
        dstate,
        heads_per_group,
        x_sl,
        C_sl,
    )
    if not try_direct_launch(_chunk_scan_fwd_kernel, *g5, k5, dev_idx, a5, r5):
        launch_triton_kernel(
            _chunk_scan_fwd_kernel,
            g5,
            k5,
            dev_idx,
            a5,
            r5,
            {
                "CHUNK_SIZE": chunk_size,
                "BLOCK_M": bm5,
                "BLOCK_N": bn5,
                "BLOCK_K": bk5,
                "BLOCK_DSTATE": bds5,
                "HAS_D": has_D,
                "HAS_SEQ_IDX": has_seq,
                "IS_FP32": is_fp32,
                "H_TILE": ht,
                "ALIGNED": aligned_s5,
                "num_warps": 4,
                "num_stages": s5_stages,
            },
        )
    saved = (x, dt_raw, A_c, B, C, D_c, dt_bias_c, seq_c, dt_out, dA_cs, prev_states, CB)
    return out, final_states, saved


def mamba2_ssd_backward(
    dout: torch.Tensor,
    dfinal_states: torch.Tensor | None,
    saved: tuple[torch.Tensor | None, ...],
    chunk_size: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    has_init: bool,
    init_dtype: torch.dtype | None,
    A_dtype: torch.dtype,
    D_dtype: torch.dtype | None,
    dt_bias_dtype: torch.dtype | None,
    *,
    packed_dxbc: bool = False,
    ddt_out: torch.Tensor | None = None,
    a_is_log: bool = False,
    needs_dA: bool = True,
    needs_dD: bool = True,
    needs_ddt_bias: bool = True,
):
    """Run the 7-stage Triton SSD backward pass.

    When ``ddt_out`` is supplied, writes ``ddt`` directly into that token-strided buffer.
    When ``a_is_log`` is True, applies the ``A = -exp(A_log)`` chain rule inside B6.
    """
    x, dt_raw, A_c, B, C, D_c, dt_bias_c, seq_c, dt_out, dA_cs, prev_states, CB = saved
    assert x is not None and dt_raw is not None and A_c is not None and B is not None and C is not None
    assert dt_out is not None and dA_cs is not None and prev_states is not None and CB is not None
    # Re-derive strides from unpacked tensors so saved_tensors_hooks (e.g. save_on_cpu) that materialize contiguous
    # copies never index with stale forward strides.
    x, x_sl = _ensure_token_strided(x)
    dt_raw, dt_sl = _ensure_token_strided(dt_raw)
    B, B_sl = _ensure_token_strided(B)
    C, C_sl = _ensure_token_strided(C)
    if not A_c.is_contiguous():
        A_c = A_c.contiguous()
    if D_c is not None and not D_c.is_contiguous():
        D_c = D_c.contiguous()
    if dt_bias_c is not None and not dt_bias_c.is_contiguous():
        dt_bias_c = dt_bias_c.contiguous()

    batch, seqlen, nheads, headdim = x.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    heads_per_group = nheads // ngroups
    nchunks = triton.cdiv(seqlen, chunk_size)
    device = x.device
    dev_idx = device.index if device.type == "cuda" and device.index is not None else -1
    is_fp32 = x.dtype == torch.float32
    dstate_cap = 64 if is_fp32 else 128
    a_is_log_i = 1 if a_is_log else 0
    dt_min_f = float(dt_limit[0])
    dt_max_f = float(dt_limit[1])

    if dout.dtype != x.dtype:
        dout = dout.to(x.dtype)
    if not dout.is_contiguous():
        dout = dout.contiguous()
    dfin_c = (
        (dfinal_states if dfinal_states.is_contiguous() else dfinal_states.contiguous())
        if dfinal_states is not None
        else None
    )
    has_seq = seq_c is not None
    seq_arg = seq_c if has_seq else x

    # Pre-size combined partial buffers shared across B2, B3, B4a, B4b and reduced inside B6 (no torch.zeros).
    ht = _resolve_head_tile(nheads, heads_per_group, batch, nchunks)
    dim = headdim * dstate
    block_d = min(512, triton.next_power_of_2(dim))
    n_blocks_d = triton.cdiv(dim, block_d)
    bm3, bn3, bk3 = _tile_dim(chunk_size), _tile_dim(chunk_size), _tile_dim(headdim)
    n_bm3 = triton.cdiv(chunk_size, bm3)
    n_tri3 = n_bm3 * (n_bm3 + 1) // 2
    # Cap BLOCK_N=64 (4 warps, 1 stage) to keep B4a/B4b register-resident on Hopper without spills.
    bm4, bn4 = _tile_dim(chunk_size), _tile_dim(dstate, 64)
    bk4, bp4 = _tile_dim(chunk_size), _tile_dim(headdim)
    n_bm4, n_bn4 = triton.cdiv(chunk_size, bm4), triton.cdiv(dstate, bn4)

    bm_sp, bn_sp, bk_sp = _tile_dim(headdim), _tile_dim(dstate, 64), _tile_dim(chunk_size, 64)
    num_mn_sp = triton.cdiv(headdim, bm_sp) * triton.cdiv(dstate, bn_sp)
    use_fused_b12 = nchunks >= 8 and batch * nheads * num_mn_sp >= 128

    k_off_off = n_bm3
    k_off_st = k_off_off + n_bn4
    k_da = k_off_st + n_bn4
    k_off_dt_st = n_bm3
    k_dt = k_off_dt_st + n_bn4
    k_off_last_st = num_mn_sp if use_fused_b12 else n_blocks_d
    k_last = k_off_last_st + n_bm4 * n_bn4

    da_part_dtype = torch.float64 if is_fp32 else torch.float32
    ddA_cs_parts = torch.empty((batch, nheads, nchunks, k_da, chunk_size), device=device, dtype=da_part_dtype)
    ddt_parts = torch.empty((batch, nheads, nchunks, k_dt, chunk_size), device=device, dtype=torch.float32)
    ddA_last_parts = torch.empty((batch, nheads, nchunks, k_last), device=device, dtype=da_part_dtype)

    dchunk_states = torch.empty_like(prev_states)
    dinit = (
        torch.empty((batch, nheads, headdim, dstate), device=device, dtype=init_dtype)
        if has_init and init_dtype is not None
        else None
    )
    dfin_arg = dfin_c if dfin_c is not None else ddA_last_parts
    dinit_arg = dinit if dinit is not None else ddA_last_parts
    has_dfinal = dfin_c is not None
    has_dinit = dinit is not None
    aligned_b1 = (headdim % 8 == 0) and (dstate % 8 == 0) and (C_sl % 8 == 0)

    if use_fused_b12:
        b12_warps = 4
        b12_stages = 2
        gb12 = (nheads * num_mn_sp, batch)
        kb12 = (
            "mamba2_ssd_b12",
            dev_idx,
            dout.dtype,
            C.dtype,
            prev_states.dtype,
            dA_cs.dtype,
            dfin_arg.dtype,
            seq_arg.dtype,
            dchunk_states.dtype,
            ddA_last_parts.dtype,
            dinit_arg.dtype,
            chunk_size,
            bm_sp,
            bn_sp,
            bk_sp,
            k_last,
            has_dfinal,
            has_dinit,
            has_seq,
            is_fp32,
            b12_warps,
            b12_stages,
            aligned_b1,
        )
        ab12 = (
            dout.data_ptr()
            | C.data_ptr()
            | prev_states.data_ptr()
            | dA_cs.data_ptr()
            | dfin_arg.data_ptr()
            | seq_arg.data_ptr()
            | dchunk_states.data_ptr()
            | ddA_last_parts.data_ptr()
            | dinit_arg.data_ptr()
        ) & 15
        rb12 = (
            dout,
            C,
            prev_states,
            dA_cs,
            dfin_arg,
            seq_arg,
            dchunk_states,
            ddA_last_parts,
            dinit_arg,
            seqlen,
            nchunks,
            nheads,
            headdim,
            dstate,
            heads_per_group,
            C_sl,
        )
        if not try_direct_launch(_chunk_scan_bwd_dstates_passing_kernel, *gb12, 1, kb12, dev_idx, ab12, rb12):
            launch_triton_kernel(
                _chunk_scan_bwd_dstates_passing_kernel,
                gb12,
                kb12,
                dev_idx,
                ab12,
                rb12,
                {
                    "CHUNK_SIZE": chunk_size,
                    "BLOCK_M": bm_sp,
                    "BLOCK_N": bn_sp,
                    "BLOCK_K": bk_sp,
                    "K_LAST": k_last,
                    "HAS_DFINAL": has_dfinal,
                    "HAS_INITSTATES": has_dinit,
                    "HAS_SEQ_IDX": has_seq,
                    "IS_FP32": is_fp32,
                    "ALIGNED": aligned_b1,
                    "num_warps": b12_warps,
                    "num_stages": b12_stages,
                },
            )
    else:
        # B1: dprev_states from off-diagonal output (BLOCK_K=64, 4 warps, 2 stages matches S2: 0.184 vs 0.275 ms on H200)
        dprev_states = torch.empty(prev_states.shape, device=device, dtype=torch.float32)
        bm1, bn1, bk1 = _tile_dim(headdim), _tile_dim(dstate, dstate_cap), _tile_dim(chunk_size, 64)
        b1_warps = 4
        b1_stages = 2
        gb1 = (triton.cdiv(headdim, bm1) * triton.cdiv(dstate, bn1), batch * (nheads // ht), nchunks)
        kb1 = (
            "mamba2_ssd_b1",
            dev_idx,
            dout.dtype,
            C.dtype,
            dA_cs.dtype,
            seq_arg.dtype,
            dprev_states.dtype,
            chunk_size,
            bm1,
            bn1,
            bk1,
            has_seq,
            is_fp32,
            b1_warps,
            b1_stages,
            ht,
            aligned_b1,
        )
        ab1 = (dout.data_ptr() | C.data_ptr() | dA_cs.data_ptr() | seq_arg.data_ptr() | dprev_states.data_ptr()) & 15
        rb1 = (dout, C, dA_cs, seq_arg, dprev_states, seqlen, nchunks, nheads, headdim, dstate, heads_per_group, C_sl)
        if not try_direct_launch(_chunk_scan_bwd_dstates_kernel, *gb1, kb1, dev_idx, ab1, rb1):
            launch_triton_kernel(
                _chunk_scan_bwd_dstates_kernel,
                gb1,
                kb1,
                dev_idx,
                ab1,
                rb1,
                {
                    "CHUNK_SIZE": chunk_size,
                    "BLOCK_M": bm1,
                    "BLOCK_N": bn1,
                    "BLOCK_K": bk1,
                    "HAS_SEQ_IDX": has_seq,
                    "IS_FP32": is_fp32,
                    "H_TILE": ht,
                    "ALIGNED": aligned_b1,
                    "num_warps": b1_warps,
                    "num_stages": b1_stages,
                },
            )

        # B2: reverse inter-chunk state passing -> dchunk_states, ddA_last_parts, optional dinitial_states
        aligned_dim = (dim % 8) == 0
        gb2 = (batch, nheads, n_blocks_d)
        kb2 = (
            "mamba2_ssd_b2",
            dev_idx,
            dprev_states.dtype,
            prev_states.dtype,
            dA_cs.dtype,
            dfin_arg.dtype,
            seq_arg.dtype,
            dchunk_states.dtype,
            ddA_last_parts.dtype,
            dinit_arg.dtype,
            chunk_size,
            block_d,
            k_last,
            has_dfinal,
            has_dinit,
            has_seq,
            is_fp32,
            aligned_dim,
        )
        ab2 = (
            dprev_states.data_ptr()
            | prev_states.data_ptr()
            | dA_cs.data_ptr()
            | dfin_arg.data_ptr()
            | seq_arg.data_ptr()
            | dchunk_states.data_ptr()
            | ddA_last_parts.data_ptr()
            | dinit_arg.data_ptr()
        ) & 15
        rb2 = (
            dprev_states,
            prev_states,
            dA_cs,
            dfin_arg,
            seq_arg,
            dchunk_states,
            ddA_last_parts,
            dinit_arg,
            seqlen,
            nchunks,
            nheads,
            dim,
        )
        if not try_direct_launch(_state_passing_bwd_kernel, *gb2, kb2, dev_idx, ab2, rb2):
            launch_triton_kernel(
                _state_passing_bwd_kernel,
                gb2,
                kb2,
                dev_idx,
                ab2,
                rb2,
                {
                    "CHUNK_SIZE": chunk_size,
                    "BLOCK_SIZE": block_d,
                    "K_LAST": k_last,
                    "HAS_DFINAL": has_dfinal,
                    "HAS_INITSTATES": has_dinit,
                    "HAS_SEQ_IDX": has_seq,
                    "IS_FP32": is_fp32,
                    "ALIGNED": aligned_dim,
                    "num_warps": 4,
                },
            )
        del dprev_states

    # B3: lower-triangular dCB in x.dtype (0-ULP vs B4a/B4b casts, halves HBM/VRAM) + exact n_bm3-slot bijection.
    dCB = torch.empty_like(CB, dtype=x.dtype)
    b3_warps = 4
    single_k3 = headdim <= bk3
    b3_h_stages = (2 if is_fp32 else 3) if single_k3 else 1
    b3_stages = 1 if single_k3 else (2 if is_fp32 else 3)
    aligned_b3 = (headdim % 8 == 0) and (x_sl % 8 == 0)
    gb3 = (n_tri3, nchunks, batch * ngroups)
    kb3 = (
        "mamba2_ssd_b3",
        dev_idx,
        dout.dtype,
        x.dtype,
        CB.dtype,
        dt_out.dtype,
        dA_cs.dtype,
        seq_arg.dtype,
        dCB.dtype,
        ddA_cs_parts.dtype,
        ddt_parts.dtype,
        chunk_size,
        bm3,
        bn3,
        bk3,
        k_da,
        k_dt,
        has_seq,
        is_fp32,
        single_k3,
        b3_h_stages,
        b3_warps,
        b3_stages,
        aligned_b3,
    )
    ab3 = (
        dout.data_ptr()
        | x.data_ptr()
        | CB.data_ptr()
        | dt_out.data_ptr()
        | dA_cs.data_ptr()
        | seq_arg.data_ptr()
        | dCB.data_ptr()
        | ddA_cs_parts.data_ptr()
        | ddt_parts.data_ptr()
    ) & 15
    rb3 = (
        dout,
        x,
        CB,
        dt_out,
        dA_cs,
        seq_arg,
        dCB,
        ddA_cs_parts,
        ddt_parts,
        seqlen,
        nchunks,
        ngroups,
        headdim,
        heads_per_group,
        x_sl,
    )
    if not try_direct_launch(_chunk_scan_bwd_dcb_kernel, *gb3, kb3, dev_idx, ab3, rb3):
        launch_triton_kernel(
            _chunk_scan_bwd_dcb_kernel,
            gb3,
            kb3,
            dev_idx,
            ab3,
            rb3,
            {
                "CHUNK_SIZE": chunk_size,
                "BLOCK_M": bm3,
                "BLOCK_N": bn3,
                "BLOCK_K": bk3,
                "K_DA": k_da,
                "K_DT": k_dt,
                "HAS_SEQ_IDX": has_seq,
                "IS_FP32": is_fp32,
                "SINGLE_K": single_k3,
                "H_STAGES": b3_h_stages,
                "ALIGNED": aligned_b3,
                "num_warps": b3_warps,
                "num_stages": b3_stages,
            },
        )

    # B4a/B4b/B5 output buffers: either separate contiguous tensors or slices of one packed [B, L, H*P + 2*G*N] grad
    # buffer so callers passing fused conv1d output avoid SplitWithSizesBackward0's torch.cat HBM round-trip.
    hp = nheads * headdim
    gn = ngroups * dstate
    if packed_dxbc:
        dxbc_dim = hp + 2 * gn
        dxbc = torch.empty((batch, seqlen, dxbc_dim), device=device, dtype=x.dtype)
        dx = dxbc[:, :, :hp]
        dB = dxbc[:, :, hp : hp + gn]
        dC = dxbc[:, :, hp + gn :]
        dx_sl = dB_sl = dC_sl = dxbc_dim
    else:
        dxbc = None
        dC = torch.empty((batch, seqlen, ngroups, dstate), device=device, dtype=C.dtype)
        dB = torch.empty((batch, seqlen, ngroups, dstate), device=device, dtype=B.dtype)
        dx = torch.empty((batch, seqlen, nheads, headdim), device=device, dtype=x.dtype)
        dx_sl, dB_sl, dC_sl = hp, gn, gn

    # B4a: dC + off-diagonal ddA_off partial (SINGLE_P unlocks async pipelining across the 8/16-head h_off loop)
    b4_warps = 4
    single_p4 = headdim <= bp4
    b4_h_stages = (2 if is_fp32 else 3) if single_p4 else 1
    b4_stages = 1 if single_p4 else (2 if is_fp32 else 1)
    aligned_b4a = (headdim % 8 == 0) and (dstate % 8 == 0) and (B_sl % 8 == 0) and (C_sl % 8 == 0) and (dC_sl % 8 == 0)
    gb4 = (n_bm4 * n_bn4, nchunks, batch * ngroups)
    kb4a = (
        "mamba2_ssd_b4a",
        dev_idx,
        dCB.dtype,
        B.dtype,
        C.dtype,
        dout.dtype,
        prev_states.dtype,
        dA_cs.dtype,
        seq_arg.dtype,
        dC.dtype,
        ddA_cs_parts.dtype,
        chunk_size,
        bm4,
        bn4,
        bk4,
        bp4,
        k_da,
        k_off_off,
        has_seq,
        is_fp32,
        single_p4,
        b4_h_stages,
        b4_warps,
        b4_stages,
        aligned_b4a,
    )
    ab4a = (
        dCB.data_ptr()
        | B.data_ptr()
        | C.data_ptr()
        | dout.data_ptr()
        | prev_states.data_ptr()
        | dA_cs.data_ptr()
        | seq_arg.data_ptr()
        | dC.data_ptr()
        | ddA_cs_parts.data_ptr()
    ) & 15
    rb4a = (
        dCB,
        B,
        C,
        dout,
        prev_states,
        dA_cs,
        seq_arg,
        dC,
        ddA_cs_parts,
        seqlen,
        nchunks,
        ngroups,
        headdim,
        dstate,
        heads_per_group,
        B_sl,
        C_sl,
        dC_sl,
    )
    if not try_direct_launch(_chunk_scan_bwd_dc_kernel, *gb4, kb4a, dev_idx, ab4a, rb4a):
        launch_triton_kernel(
            _chunk_scan_bwd_dc_kernel,
            gb4,
            kb4a,
            dev_idx,
            ab4a,
            rb4a,
            {
                "CHUNK_SIZE": chunk_size,
                "BLOCK_M": bm4,
                "BLOCK_N": bn4,
                "BLOCK_K": bk4,
                "BLOCK_P": bp4,
                "K_DA": k_da,
                "K_OFF_OFF": k_off_off,
                "HAS_SEQ_IDX": has_seq,
                "IS_FP32": is_fp32,
                "SINGLE_P": single_p4,
                "H_STAGES": b4_h_stages,
                "ALIGNED": aligned_b4a,
                "num_warps": b4_warps,
                "num_stages": b4_stages,
            },
        )

    # B4b: dB + chunk-state ddt_state, ddA_state_s, ddA_state_last partials
    aligned_b4b = (
        (headdim % 8 == 0)
        and (dstate % 8 == 0)
        and (C_sl % 8 == 0)
        and (B_sl % 8 == 0)
        and (x_sl % 8 == 0)
        and (dB_sl % 8 == 0)
    )
    kb4b = (
        "mamba2_ssd_b4b",
        dev_idx,
        dCB.dtype,
        C.dtype,
        B.dtype,
        x.dtype,
        dchunk_states.dtype,
        dt_out.dtype,
        dA_cs.dtype,
        seq_arg.dtype,
        dB.dtype,
        ddt_parts.dtype,
        ddA_cs_parts.dtype,
        ddA_last_parts.dtype,
        chunk_size,
        bm4,
        bn4,
        bk4,
        bp4,
        k_da,
        k_off_st,
        k_dt,
        k_off_dt_st,
        k_last,
        k_off_last_st,
        has_seq,
        is_fp32,
        single_p4,
        b4_h_stages,
        b4_warps,
        b4_stages,
        aligned_b4b,
    )
    ab4b = (
        dCB.data_ptr()
        | C.data_ptr()
        | B.data_ptr()
        | x.data_ptr()
        | dchunk_states.data_ptr()
        | dt_out.data_ptr()
        | dA_cs.data_ptr()
        | seq_arg.data_ptr()
        | dB.data_ptr()
        | ddt_parts.data_ptr()
        | ddA_cs_parts.data_ptr()
        | ddA_last_parts.data_ptr()
    ) & 15
    rb4b = (
        dCB,
        C,
        B,
        x,
        dchunk_states,
        dt_out,
        dA_cs,
        seq_arg,
        dB,
        ddt_parts,
        ddA_cs_parts,
        ddA_last_parts,
        seqlen,
        nchunks,
        ngroups,
        headdim,
        dstate,
        heads_per_group,
        C_sl,
        B_sl,
        x_sl,
        dB_sl,
    )
    if not try_direct_launch(_chunk_state_bwd_db_kernel, *gb4, kb4b, dev_idx, ab4b, rb4b):
        launch_triton_kernel(
            _chunk_state_bwd_db_kernel,
            gb4,
            kb4b,
            dev_idx,
            ab4b,
            rb4b,
            {
                "CHUNK_SIZE": chunk_size,
                "BLOCK_M": bm4,
                "BLOCK_N": bn4,
                "BLOCK_K": bk4,
                "BLOCK_P": bp4,
                "K_DA": k_da,
                "K_OFF_ST": k_off_st,
                "K_DT": k_dt,
                "K_OFF_DT_ST": k_off_dt_st,
                "K_LAST": k_last,
                "K_OFF_LAST_ST": k_off_last_st,
                "HAS_SEQ_IDX": has_seq,
                "IS_FP32": is_fp32,
                "SINGLE_P": single_p4,
                "H_STAGES": b4_h_stages,
                "ALIGNED": aligned_b4b,
                "num_warps": b4_warps,
                "num_stages": b4_stages,
            },
        )
    del dCB

    # Fused parameter-gradient partial buffer: only allocate slots for unfrozen parameters (0 slots under LoRA).
    has_D = D_c is not None
    has_bias = dt_bias_c is not None
    want_dA = bool(needs_dA)
    want_ddt_bias = bool(has_bias and needs_ddt_bias)
    want_dD = bool(has_D and needs_dD)
    n_grad_parts = (1 if want_dA else 0) + (1 if want_ddt_bias else 0) + (1 if want_dD else 0)
    if n_grad_parts > 0:
        grad_parts = torch.empty((n_grad_parts, batch, nchunks, nheads), device=device, dtype=torch.float32)
        p_idx = 0
        if want_dA:
            dA_part = grad_parts[p_idx]
            p_idx += 1
        else:
            dA_part = A_c
        if want_ddt_bias:
            ddt_bias_part = grad_parts[p_idx]
            p_idx += 1
        else:
            ddt_bias_part = A_c
        dD_out_part = grad_parts[p_idx] if want_dD else A_c
    else:
        grad_parts = None
        dA_part = A_c
        ddt_bias_part = A_c
        dD_out_part = A_c

    # Backward stage 5: compute input gradient dx and optional skip gradient dD (BLOCK_M=64 skips lower-triangular half).
    bm5, bn5 = _tile_dim(chunk_size, 64), _tile_dim(headdim)
    bk5, bds5 = _tile_dim(chunk_size), _tile_dim(dstate)
    n_bm5, n_bn5 = triton.cdiv(chunk_size, bm5), triton.cdiv(headdim, bn5)
    n_d_tiles = n_bm5 * n_bn5
    has_d_fold = want_dD and n_d_tiles > 1
    if has_d_fold:
        dD_tile_part = torch.empty((batch, nchunks, n_bm5, n_bn5, nheads), device=device, dtype=torch.float32)
        dD_b5_arg = dD_tile_part
    elif want_dD:
        dD_tile_part = None
        dD_b5_arg = dD_out_part
    else:
        dD_tile_part = None
        dD_b5_arg = A_c
    D_arg = D_c if has_D else A_c
    b5_warps = 4
    aligned_b5 = (headdim % 8 == 0) and (dstate % 8 == 0) and (x_sl % 8 == 0) and (B_sl % 8 == 0) and (dx_sl % 8 == 0)
    gb5 = (n_d_tiles, batch * (nheads // ht), nchunks)
    kb5 = (
        "mamba2_ssd_b5",
        dev_idx,
        CB.dtype,
        dout.dtype,
        x.dtype,
        dt_out.dtype,
        dA_cs.dtype,
        B.dtype,
        dchunk_states.dtype,
        D_arg.dtype,
        seq_arg.dtype,
        dx.dtype,
        dD_b5_arg.dtype,
        chunk_size,
        bm5,
        bn5,
        bk5,
        bds5,
        has_D,
        want_dD,
        has_seq,
        is_fp32,
        b5_warps,
        ht,
        aligned_b5,
    )
    ab5 = (
        CB.data_ptr()
        | dout.data_ptr()
        | x.data_ptr()
        | dt_out.data_ptr()
        | dA_cs.data_ptr()
        | B.data_ptr()
        | dchunk_states.data_ptr()
        | D_arg.data_ptr()
        | seq_arg.data_ptr()
        | dx.data_ptr()
        | dD_b5_arg.data_ptr()
    ) & 15
    rb5 = (
        CB,
        dout,
        x,
        dt_out,
        dA_cs,
        B,
        dchunk_states,
        D_arg,
        seq_arg,
        dx,
        dD_b5_arg,
        seqlen,
        nchunks,
        nheads,
        ngroups,
        headdim,
        dstate,
        heads_per_group,
        x_sl,
        B_sl,
        dx_sl,
    )
    if not try_direct_launch(_chunk_scan_bwd_dx_kernel, *gb5, kb5, dev_idx, ab5, rb5):
        launch_triton_kernel(
            _chunk_scan_bwd_dx_kernel,
            gb5,
            kb5,
            dev_idx,
            ab5,
            rb5,
            {
                "CHUNK_SIZE": chunk_size,
                "BLOCK_M": bm5,
                "BLOCK_N": bn5,
                "BLOCK_K": bk5,
                "BLOCK_DSTATE": bds5,
                "HAS_D": has_D,
                "WRITE_DD": want_dD,
                "HAS_SEQ_IDX": has_seq,
                "IS_FP32": is_fp32,
                "H_TILE": ht,
                "ALIGNED": aligned_b5,
                "num_warps": b5_warps,
                "num_stages": 2,
            },
        )
    del dchunk_states

    # B6: fused partial reduction + reverse cumsum + dD tile fold -> ddt_raw and grad_parts
    if ddt_out is not None:
        ddt_sl = _require_token_strided_out(ddt_out, (batch, seqlen, nheads), "ddt_out")
        ddt_raw = ddt_out
    else:
        ddt_raw = torch.empty((batch, seqlen, nheads), device=device, dtype=dt_raw.dtype)
        ddt_sl = nheads
    dt_bias_arg = dt_bias_c if has_bias else A_c
    dD_tile_arg = dD_tile_part if dD_tile_part is not None else dA_part
    dD_out_arg = dD_out_part if has_d_fold else dA_part
    n_d_tiles_b6 = n_d_tiles if has_d_fold else 1
    q_pad = triton.next_power_of_2(chunk_size)
    block_h = (
        4
        if (nheads >= 8 and batch * nchunks * triton.cdiv(nheads, 8) < 128)
        else min(8, triton.next_power_of_2(nheads))
    )
    has_dt_limit = not (dt_softplus and dt_min_f <= 0.0 and math.isinf(dt_max_f) and dt_max_f > 0.0)
    gb6 = (batch, nchunks, triton.cdiv(nheads, block_h))
    kb6 = (
        "mamba2_ssd_b6",
        dev_idx,
        ddA_cs_parts.dtype,
        ddA_last_parts.dtype,
        ddt_parts.dtype,
        dt_raw.dtype,
        dt_out.dtype,
        A_c.dtype,
        dt_bias_arg.dtype,
        seq_arg.dtype,
        dD_tile_arg.dtype,
        ddt_raw.dtype,
        dA_part.dtype,
        ddt_bias_part.dtype,
        dD_out_arg.dtype,
        chunk_size,
        q_pad,
        block_h,
        k_da,
        k_dt,
        n_bm3,
        bm3,
        k_last,
        has_bias,
        dt_softplus,
        has_dt_limit,
        has_seq,
        has_d_fold,
        want_dA,
        want_ddt_bias,
        n_d_tiles_b6,
        is_fp32,
    )
    ab6 = (
        ddA_cs_parts.data_ptr()
        | ddA_last_parts.data_ptr()
        | ddt_parts.data_ptr()
        | dt_raw.data_ptr()
        | dt_out.data_ptr()
        | A_c.data_ptr()
        | dt_bias_arg.data_ptr()
        | seq_arg.data_ptr()
        | dD_tile_arg.data_ptr()
        | ddt_raw.data_ptr()
        | dA_part.data_ptr()
        | ddt_bias_part.data_ptr()
        | dD_out_arg.data_ptr()
    ) & 15
    rb6 = (
        ddA_cs_parts,
        ddA_last_parts,
        ddt_parts,
        dt_raw,
        dt_out,
        A_c,
        dt_bias_arg,
        seq_arg,
        dD_tile_arg,
        ddt_raw,
        dA_part,
        ddt_bias_part,
        dD_out_arg,
        seqlen,
        nchunks,
        nheads,
        dt_min_f,
        dt_max_f,
        dt_sl,
        ddt_sl,
        a_is_log_i,
    )
    if not try_direct_launch(_chunk_cumsum_bwd_kernel, *gb6, kb6, dev_idx, ab6, rb6):
        launch_triton_kernel(
            _chunk_cumsum_bwd_kernel,
            gb6,
            kb6,
            dev_idx,
            ab6,
            rb6,
            {
                "CHUNK_SIZE": chunk_size,
                "Q_PAD": q_pad,
                "BLOCK_H": block_h,
                "K_DA": k_da,
                "K_DT": k_dt,
                "K_DT_B3": n_bm3,
                "BLOCK_Q3": bm3,
                "K_LAST": k_last,
                "HAS_DT_BIAS": has_bias,
                "DT_SOFTPLUS": dt_softplus,
                "HAS_DT_LIMIT": has_dt_limit,
                "HAS_SEQ_IDX": has_seq,
                "HAS_D_FOLD": has_d_fold,
                "WRITE_DA": want_dA,
                "WRITE_DDT_BIAS": want_ddt_bias,
                "N_D_TILES": n_d_tiles_b6,
                "IS_FP32": is_fp32,
                "num_warps": 4,
            },
        )
    del ddA_cs_parts, ddA_last_parts, ddt_parts, dD_tile_part

    if grad_parts is None:
        dA = None
        ddt_bias = None
        dD = None
    elif (
        nheads <= 256
        and device.type == "cuda"
        and (not want_ddt_bias or dt_bias_dtype is not None)
        and (not want_dD or D_dtype is not None)
    ):
        n_rows_gp = batch * nchunks
        block_gp = triton.next_power_of_2(nheads)
        dA = torch.empty((nheads,), device=device, dtype=A_dtype) if want_dA else None
        ddt_bias = (
            torch.empty((nheads,), device=device, dtype=dt_bias_dtype)
            if (want_ddt_bias and dt_bias_dtype is not None)
            else None
        )
        dD = torch.empty((nheads,), device=device, dtype=D_dtype) if (want_dD and D_dtype is not None) else None
        outs_list = []
        if want_dA and dA is not None:
            outs_list.append(dA)
        if want_ddt_bias:
            outs_list.append(ddt_bias if ddt_bias is not None else A_c)
        if want_dD:
            outs_list.append(dD if dD is not None else A_c)
        out0 = outs_list[0]
        out1 = outs_list[1] if len(outs_list) > 1 else out0
        out2 = outs_list[2] if len(outs_list) > 2 else out0
        kgp = (
            "mamba2_ssd_reduce_gp",
            dev_idx,
            grad_parts.dtype,
            out0.dtype,
            out1.dtype,
            out2.dtype,
            n_grad_parts,
            block_gp,
        )
        agp = ((grad_parts.data_ptr() | out0.data_ptr() | out1.data_ptr() | out2.data_ptr()) & 15) | (
            (n_rows_gp | nheads) >> 31
        )
        rgp = (grad_parts, out0, out1, out2, n_rows_gp, nheads)
        if not try_direct_launch(_reduce_ssd_grad_parts_kernel, n_grad_parts, 1, 1, kgp, dev_idx, agp, rgp):
            launch_triton_kernel(
                _reduce_ssd_grad_parts_kernel,
                (n_grad_parts,),
                kgp,
                dev_idx,
                agp,
                rgp,
                {"N_PARTS": n_grad_parts, "BLOCK_H": block_gp, "num_warps": 2},
            )
    else:
        reduced = grad_parts.sum(dim=(1, 2))
        idx = 0
        if want_dA:
            dA = reduced[idx].to(A_dtype)
            idx += 1
        else:
            dA = None
        if want_ddt_bias:
            ddt_bias = reduced[idx].to(dt_bias_dtype) if dt_bias_dtype is not None else None
            idx += 1
        else:
            ddt_bias = None
        dD = reduced[idx].to(D_dtype) if (want_dD and D_dtype is not None) else None
    if packed_dxbc:
        return dxbc, ddt_raw, dA, dD, ddt_bias, dinit
    return dx, ddt_raw, dA, dB, dC, dD, ddt_bias, dinit


class _Mamba2SSDPacked(torch.autograd.Function):
    """Fused split+scan autograd function over packed ``xBC [B, L, H*P + 2*G*N]`` so backward writes ``dx``, ``dB``
    and ``dC`` directly into one contiguous ``dxBC`` buffer without ``SplitWithSizesBackward0``'s ``torch.cat``."""

    @staticmethod
    def forward(
        ctx,
        xbc: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        nheads: int,
        headdim: int,
        ngroups: int,
        dstate: int,
        chunk_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
        return_final_states: bool,
    ):
        if xbc.stride(-1) != 1:
            xbc = xbc.contiguous()
        batch, seqlen = xbc.shape[0], xbc.shape[1]
        hp = nheads * headdim
        gn = ngroups * dstate
        x = xbc[:, :, :hp].view(batch, seqlen, nheads, headdim)
        B = xbc[:, :, hp : hp + gn].view(batch, seqlen, ngroups, dstate)
        C = xbc[:, :, hp + gn :].view(batch, seqlen, ngroups, dstate)
        out, final_states, saved = mamba2_ssd_forward(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            initial_states,
            dt_softplus,
            dt_limit,
            seq_idx,
            return_final_states,
        )
        ctx.save_for_backward(*saved)
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        ctx.has_init = initial_states is not None
        ctx.init_dtype = initial_states.dtype if initial_states is not None else None
        ctx.A_dtype = A.dtype
        ctx.D_dtype = D.dtype if D is not None else None
        ctx.dt_bias_dtype = dt_bias.dtype if dt_bias is not None else None
        ctx.return_final_states = return_final_states
        if return_final_states:
            return out, final_states
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        dout = grad_outputs[0]
        if dout is None:
            dout = torch.zeros_like(ctx.saved_tensors[0])
        dfinal_states = grad_outputs[1] if ctx.return_final_states else None
        dxbc, ddt, dA, dD, ddt_bias, dinit = mamba2_ssd_backward(
            dout,
            dfinal_states,
            ctx.saved_tensors,
            ctx.chunk_size,
            ctx.dt_softplus,
            ctx.dt_limit,
            ctx.has_init and ctx.needs_input_grad[5],
            ctx.init_dtype,
            ctx.A_dtype,
            ctx.D_dtype,
            ctx.dt_bias_dtype,
            packed_dxbc=True,
        )
        return dxbc, ddt, dA, dD, ddt_bias, dinit, None, None, None, None, None, None, None, None, None


@torch.compiler.disable
def mamba2_chunk_scan_ssd_packed(
    xbc: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    *,
    nheads: int,
    headdim: int,
    ngroups: int,
    dstate: int,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None,
):
    """Fused Triton Mamba-2 SSD chunk scan over packed ``xBC [B, L, H*P + 2*G*N]``; shares the exact compiled
    binaries of :func:`mamba2_chunk_scan_ssd` while eliminating the backward ``torch.cat`` of ``[dx, dB, dC]``."""
    hp = nheads * headdim
    if xbc.shape[1] == 0:
        out = xbc[:, :, :hp].view(xbc.shape[0], 0, nheads, headdim) * 0
        if return_final_states:
            final = (
                initial_states.float().clone()
                if initial_states is not None
                else xbc.new_zeros((xbc.shape[0], nheads, headdim, dstate), dtype=torch.float32)
            )
            return out, final
        return out
    if not torch.is_grad_enabled():
        if xbc.stride(-1) != 1:
            xbc = xbc.contiguous()
        batch, seqlen = xbc.shape[0], xbc.shape[1]
        gn = ngroups * dstate
        x = xbc[:, :, :hp].view(batch, seqlen, nheads, headdim)
        B = xbc[:, :, hp : hp + gn].view(batch, seqlen, ngroups, dstate)
        C = xbc[:, :, hp + gn :].view(batch, seqlen, ngroups, dstate)
        out, final_states, _ = mamba2_ssd_forward(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            initial_states,
            dt_softplus,
            dt_limit,
            seq_idx,
            return_final_states,
        )
        return (out, final_states) if return_final_states else out
    return _Mamba2SSDPacked.apply(
        xbc,
        dt,
        A,
        D,
        dt_bias,
        initial_states,
        seq_idx,
        nheads,
        headdim,
        ngroups,
        dstate,
        chunk_size,
        dt_softplus,
        dt_limit,
        return_final_states,
    )


class _Mamba2SSD(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        chunk_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
        return_final_states: bool,
    ):
        out, final_states, saved = mamba2_ssd_forward(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            initial_states,
            dt_softplus,
            dt_limit,
            seq_idx,
            return_final_states,
        )
        ctx.save_for_backward(*saved)
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        ctx.has_init = initial_states is not None
        ctx.init_dtype = initial_states.dtype if initial_states is not None else None
        ctx.A_dtype = A.dtype
        ctx.D_dtype = D.dtype if D is not None else None
        ctx.dt_bias_dtype = dt_bias.dtype if dt_bias is not None else None
        ctx.return_final_states = return_final_states
        if return_final_states:
            return out, final_states
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        dout = grad_outputs[0]
        if dout is None:
            dout = torch.zeros_like(ctx.saved_tensors[0])
        dfinal_states = grad_outputs[1] if ctx.return_final_states else None
        dx, ddt, dA, dB, dC, dD, ddt_bias, dinit = mamba2_ssd_backward(
            dout,
            dfinal_states,
            ctx.saved_tensors,
            ctx.chunk_size,
            ctx.dt_softplus,
            ctx.dt_limit,
            ctx.has_init and ctx.needs_input_grad[7],
            ctx.init_dtype,
            ctx.A_dtype,
            ctx.D_dtype,
            ctx.dt_bias_dtype,
        )
        return dx, ddt, dA, dB, dC, dD, ddt_bias, dinit, None, None, None, None, None


@torch.compiler.disable
def mamba2_chunk_scan_ssd(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None,
):
    """Fused Triton Mamba-2 SSD chunk scan. Returns ``output`` (matching ``hidden_states.dtype``) or
    ``(output, final_states)`` when ``return_final_states`` is True."""
    if hidden_states.shape[1] == 0:
        out = hidden_states * 0
        if return_final_states:
            final = (
                initial_states.float().clone()
                if initial_states is not None
                else hidden_states.new_zeros(
                    (hidden_states.shape[0], hidden_states.shape[2], hidden_states.shape[3], B.shape[3]),
                    dtype=torch.float32,
                )
            )
            return out, final
        return out
    if not torch.is_grad_enabled():
        out, final_states, _ = mamba2_ssd_forward(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            initial_states,
            dt_softplus,
            dt_limit,
            seq_idx,
            return_final_states,
        )
        return (out, final_states) if return_final_states else out
    return _Mamba2SSD.apply(
        hidden_states,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        initial_states,
        seq_idx,
        chunk_size,
        dt_softplus,
        dt_limit,
        return_final_states,
    )


def warm_mamba2_ssd_kernels(
    device: torch.device,
    dtype: torch.dtype,
    nheads: int,
    headdim: int,
    ngroups: int,
    dstate: int,
    chunk_size: int,
) -> None:
    """Compile every forward and backward Triton SSD kernel for one model layout, with and without ``seq_idx``, and for
    both fp32 and model-dtype ``A``/``D``/``dt_bias`` so no training step compiles mid-run. Rank-local."""
    length = 2 * chunk_size
    options = {"device": device, "requires_grad": True}
    # Warm both short-seq (H_TILE=4, block_h=4), long-seq (H_TILE=1, block_h=8), and fused S2+S3/B1+B2 variants.
    warm_b8 = max(17, triton.cdiv(128, triton.cdiv(nheads, 8))) if nheads >= 8 else 1
    warm_len1 = chunk_size if nheads >= 512 else length
    warm_shapes_list = [(1, warm_len1), (warm_b8, chunk_size)] if nheads >= 8 else [(1, length)]
    num_mn_sp = triton.cdiv(headdim, _tile_dim(headdim)) * triton.cdiv(dstate, _tile_dim(dstate, 64))
    warm_b_sp = max(1, triton.cdiv(128, max(1, nheads * num_mn_sp)))
    if warm_b_sp <= 16:
        warm_shapes_list.append((warm_b_sp, 8 * chunk_size))
    warm_shapes = tuple(warm_shapes_list)
    for param_dtype in dict.fromkeys((torch.float32, dtype)):
        for with_seq_idx in (False, True):
            for warm_b, warm_len in warm_shapes:
                x = torch.zeros((warm_b, warm_len, nheads, headdim), dtype=dtype, **options)
                dt = torch.zeros((warm_b, warm_len, nheads), dtype=dtype, **options)
                A = torch.full((nheads,), -1.0, device=device, dtype=param_dtype, requires_grad=True)
                B = torch.zeros((warm_b, warm_len, ngroups, dstate), dtype=dtype, **options)
                C = torch.zeros((warm_b, warm_len, ngroups, dstate), dtype=dtype, **options)
                D = torch.ones((nheads,), device=device, dtype=param_dtype, requires_grad=True)
                dt_bias = torch.zeros((nheads,), device=device, dtype=param_dtype, requires_grad=True)
                seq_idx = torch.zeros((warm_b, warm_len), device=device, dtype=torch.int32) if with_seq_idx else None
                out = mamba2_chunk_scan_ssd(
                    x,
                    dt,
                    A,
                    B,
                    C,
                    chunk_size=chunk_size,
                    D=D,
                    dt_bias=dt_bias,
                    initial_states=None,
                    dt_softplus=True,
                    dt_limit=(0.0, float("inf")),
                    return_final_states=False,
                    seq_idx=seq_idx,
                )
                torch.autograd.grad(out, (x, dt, A, B, C, D, dt_bias), torch.ones_like(out))
