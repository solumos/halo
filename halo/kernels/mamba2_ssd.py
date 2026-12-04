"""Fused Triton Mamba-2 SSD chunk scan (forward and backward) with native ``seq_idx`` document isolation.
Computes grouped B/C contractions and O(chunks) state passing without materializing ``[B, C, Q, Q, H]``
intermediates, keeping dt/decay/state accumulation in fp32 and using tensor cores for bf16/fp16 training."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def uses_mamba2_ssd_kernel() -> bool:
    """Read per call so tests and A/B runs can toggle the Triton SSD scan without re-patching."""
    return env_flag("HALO_MAMBA2_SSD_KERNEL", True)


def _is_plain_cuda_tensor(tensor: torch.Tensor) -> bool:
    return type(tensor.data) is torch.Tensor and tensor.is_cuda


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


@triton.jit
def _seg_cumsum_combine(val_left, seg_left, val_right, seg_right):
    return tl.where(seg_left == seg_right, val_left + val_right, val_right), seg_right


@triton.jit
def _dot_pair(a, b, IS_FP32: tl.constexpr):
    if IS_FP32:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")
    return tl.dot(a, b)


@triton.jit(do_not_specialize=["seqlen", "nchunks", "nheads", "dt_min", "dt_max", "stride_dt_l"])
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
    dt_val = tl.load(dt_ptr + tok_l[None, :] * stride_dt_l + offs_h[:, None], mask=mask_hq, other=0.0).to(tl.float32)
    if HAS_DT_BIAS:
        dt_val = dt_val + tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)[:, None]
    if DT_SOFTPLUS:
        dt_val = tl.where(dt_val <= 20.0, tl.log(1.0 + tl.exp(tl.minimum(dt_val, 20.0))), dt_val)
    dt_val = tl.where(mask_hq, tl.minimum(tl.maximum(dt_val, dt_min), dt_max), 0.0)

    A_val = tl.load(A_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    dA = dt_val * A_val[:, None]
    if IS_FP32:
        dA = dA.to(tl.float64)

    if HAS_SEQ_IDX:
        seg = tl.load(seq_idx_ptr + tok_l, mask=mask_q, other=-1)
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
):
    """Stage 2: intra-chunk final states [B, C, H, P, N] in fp32."""
    pid_mn = tl.program_id(0)
    pid_bh = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)
    pid_b = pid_bh // nheads
    pid_h = pid_bh % nheads
    pid_g = pid_h // heads_per_group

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
    dt_base = ((pid_b * nheads + pid_h) * nchunks + pid_c) * CHUNK_SIZE
    dA_cs_last = tl.load(dA_cs_ptr + dt_base + last_q)
    seq_last = tl.load(seq_idx_ptr + pid_b * seqlen + chunk_start + last_q) if HAS_SEQ_IDX else 0

    x_dtype = x_ptr.dtype.element_ty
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
        scale = tl.where(valid_k, tl.exp(tl.where(valid_k, diff_k, 0.0)) * dt_k, 0.0)

        x_tile = tl.load(
            x_ptr + tok_k[:, None] * stride_x_l + pid_h * headdim + offs_m[None, :],
            mask=mask_k[:, None] & mask_m[None, :],
            other=0.0,
        ).to(tl.float32)
        B_tile = tl.load(
            B_ptr + tok_k[:, None] * stride_B_l + pid_g * dstate + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        x_scaled = tl.trans(x_tile * scale[:, None])
        acc += _dot_pair(
            x_scaled if IS_FP32 else x_scaled.to(x_dtype), B_tile if IS_FP32 else B_tile.to(x_dtype), IS_FP32
        )

    st_ptrs = (((pid_b * nchunks + pid_c) * nheads + pid_h) * headdim + offs_m[:, None]) * dstate + offs_n[None, :]
    tl.store(states_ptr + st_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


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
):
    """Stage 3: O(chunks) recurrence computing prev_states [B, C, H, dim] and optional final_states [B, H, dim]."""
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
        tl.store(prev_states_ptr + st_off, state.to(prev_states_ptr.dtype.element_ty), mask=mask_d)

        chunk_s = tl.load(chunk_states_ptr + st_off, mask=mask_d, other=0.0)
        dA_cs_last = tl.load(dA_cs_ptr + dA_base + c64 * CHUNK_SIZE + last_q).to(tl.float32)
        if HAS_SEQ_IDX:
            seq_last = tl.load(seq_idx_ptr + seq_base + chunk_last)
            same_whole = seq_last == seq_start
            scale = tl.where(same_whole, tl.exp(tl.where(same_whole, dA_cs_last, 0.0)), 0.0)
            state = scale * state + chunk_s
        else:
            state = tl.exp(dA_cs_last) * state + chunk_s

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
):
    """Stage 4: lower-triangular grouped CB = C @ B^T [B, C, G, Q, Q] in fp32."""
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bg = tl.program_id(2).to(tl.int64)
    pid_b = pid_bg // ngroups
    pid_g = pid_bg % ngroups

    num_n = tl.cdiv(CHUNK_SIZE, BLOCK_N)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n
    if pid_m * BLOCK_M + BLOCK_M - 1 < pid_n * BLOCK_N:
        return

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
        mask_k = offs_k < dstate
        C_tile = tl.load(
            C_ptr + tok_m[:, None] * stride_C_l + pid_g * dstate + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        B_tile = tl.load(
            B_ptr + tok_n[:, None] * stride_B_l + pid_g * dstate + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        B_t = tl.trans(B_tile)
        acc += _dot_pair(C_tile if IS_FP32 else C_tile.to(x_dtype), B_t if IS_FP32 else B_t.to(x_dtype), IS_FP32)

    cb_ptrs = (((pid_b * nchunks + pid_c) * ngroups + pid_g) * CHUNK_SIZE + offs_m[:, None]) * CHUNK_SIZE + offs_n[
        None, :
    ]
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
):
    """Stage 5: fused intra-chunk + off-diagonal + skip output [B, L, H, P]."""
    pid_mn = tl.program_id(0)
    pid_bh = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)
    pid_b = pid_bh // nheads
    pid_h = pid_bh % nheads
    pid_g = pid_h // heads_per_group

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

    dt_base = ((pid_b * nheads + pid_h) * nchunks + pid_c) * CHUNK_SIZE
    dA_cs_m = tl.load(dA_cs_ptr + dt_base + offs_m, mask=mask_m, other=0.0)

    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * seqlen + chunk_start)
        seq_m = tl.load(seq_idx_ptr + tok_m, mask=mask_m, other=-1)
        valid_start = mask_m & (seq_m == seq_start)
    else:
        valid_start = mask_m

    x_dtype = x_ptr.dtype.element_ty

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
        )
        st_tile = tl.load(
            prev_states_ptr + st_base + offs_n[:, None] * dstate + offs_d[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        st_t = tl.trans(st_tile)
        acc_off += _dot_pair(C_tile if IS_FP32 else C_tile.to(x_dtype), st_t if IS_FP32 else st_t.to(x_dtype), IS_FP32)

    scale_m = tl.where(valid_start, tl.exp(tl.where(valid_start, dA_cs_m.to(tl.float32), 0.0)), 0.0)
    acc = acc_off * scale_m[:, None]

    # 2. Diagonal (intra-chunk): sum_{k <= m, same_doc} CB[m, k] * exp(dA_m - dA_k) * dt_k * x[k]
    k_limit = tl.minimum((pid_m + 1) * BLOCK_M, CHUNK_SIZE)
    cb_base = ((pid_b * nchunks + pid_c) * ngroups + pid_g) * CHUNK_SIZE * CHUNK_SIZE
    for start_k in range(0, k_limit, BLOCK_K):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        tok_k = pid_b * seqlen + chunk_start + offs_k
        mask_k = offs_k < chunk_len

        valid_mk = mask_m[:, None] & mask_k[None, :] & (offs_m[:, None] >= offs_k[None, :])
        cb_tile = tl.load(
            CB_ptr + cb_base + offs_m[:, None] * CHUNK_SIZE + offs_k[None, :], mask=valid_mk, other=0.0
        ).to(tl.float32)
        dA_cs_k = tl.load(dA_cs_ptr + dt_base + offs_k, mask=mask_k, other=0.0)
        dt_k = tl.load(dt_ptr + dt_base + offs_k, mask=mask_k, other=0.0)
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + tok_k, mask=mask_k, other=-1)
            valid_mk = valid_mk & (seq_m[:, None] == seq_k[None, :])

        diff_mk = (dA_cs_m[:, None] - dA_cs_k[None, :]).to(tl.float32)
        decay = tl.where(valid_mk, tl.exp(tl.where(valid_mk, diff_mk, 0.0)), 0.0)
        scores = tl.where(valid_mk, cb_tile * decay * dt_k[None, :], 0.0)
        x_tile = tl.load(
            x_ptr + tok_k[:, None] * stride_x_l + pid_h * headdim + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc += _dot_pair(scores if IS_FP32 else scores.to(x_dtype), x_tile if IS_FP32 else x_tile.to(x_dtype), IS_FP32)

    # 3. Skip connection: D[h] * x[m]
    if HAS_D:
        D_val = tl.load(D_ptr + pid_h).to(tl.float32)
        x_m = tl.load(
            x_ptr + tok_m[:, None] * stride_x_l + pid_h * headdim + offs_n[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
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
):
    """B1: dprev_states [B, C, H, P, N] = sum_l dout[l] * exp(dA_cs[l]) * C[l]."""
    pid_mn = tl.program_id(0)
    pid_bh = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)
    pid_b = pid_bh // nheads
    pid_h = pid_bh % nheads
    pid_g = pid_h // heads_per_group

    num_n = tl.cdiv(dstate, BLOCK_N)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < headdim
    mask_n = offs_n < dstate

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    dt_base = ((pid_b * nheads + pid_h) * nchunks + pid_c) * CHUNK_SIZE
    seq_start = tl.load(seq_idx_ptr + pid_b * seqlen + chunk_start) if HAS_SEQ_IDX else 0

    x_dtype = dout_ptr.dtype.element_ty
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
        scale = tl.where(valid_k, tl.exp(tl.where(valid_k, dA_cs_k, 0.0)), 0.0)

        dout_tile = tl.load(
            dout_ptr + (tok_k[:, None] * nheads + pid_h) * headdim + offs_m[None, :],
            mask=mask_k[:, None] & mask_m[None, :],
            other=0.0,
        ).to(tl.float32)
        C_tile = tl.load(
            C_ptr + tok_k[:, None] * stride_C_l + pid_g * dstate + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        dout_scaled = tl.trans(dout_tile * scale[:, None])
        acc += _dot_pair(
            dout_scaled if IS_FP32 else dout_scaled.to(x_dtype), C_tile if IS_FP32 else C_tile.to(x_dtype), IS_FP32
        )

    st_ptrs = (((pid_b * nchunks + pid_c) * nheads + pid_h) * headdim + offs_m[:, None]) * dstate + offs_n[None, :]
    tl.store(dprev_states_ptr + st_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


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
):
    """B2: reverse O(chunks) recurrence -> dchunk_states, ddA_last_parts[..., 0:n_blocks_d], optional dinit."""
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
        tl.store(dchunk_states_ptr + st_off, dstate.to(dchunk_states_ptr.dtype.element_ty), mask=mask_d)

        dprev_from_out = tl.load(dprev_states_ptr + st_off, mask=mask_d, other=0.0)
        dA_cs_last = tl.load(dA_cs_ptr + dA_base + c64 * CHUNK_SIZE + last_q).to(tl.float32)

        if HAS_SEQ_IDX:
            seq_start = tl.load(seq_idx_ptr + seq_base + chunk_start)
            seq_last = tl.load(seq_idx_ptr + seq_base + chunk_last)
            same_whole = seq_last == seq_start
            scale = tl.where(same_whole, tl.exp(tl.where(same_whole, dA_cs_last, 0.0)), 0.0)
            prev_s = tl.load(prev_states_ptr + st_off, mask=mask_d & same_whole, other=0.0).to(tl.float32)
        else:
            scale = tl.exp(dA_cs_last)
            prev_s = tl.load(prev_states_ptr + st_off, mask=mask_d, other=0.0).to(tl.float32)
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
    K_OFF_S: tl.constexpr,
    K_DT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """B3: lower-triangular dCB [B, C, G, Q, Q] and diagonal ddA_l, ddA_s, ddt_diag partials (no zero-init needed)."""
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bg = tl.program_id(2).to(tl.int64)
    pid_b = pid_bg // ngroups
    pid_g = pid_bg % ngroups

    num_n = tl.cdiv(CHUNK_SIZE, BLOCK_N)
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m_chunk = offs_m < CHUNK_SIZE
    mask_n_chunk = offs_n < CHUNK_SIZE
    nheads = ngroups * heads_per_group

    if pid_m * BLOCK_M + BLOCK_M - 1 < pid_n * BLOCK_N:
        # Zero-fill this tile's slices in the empty partial buffers so no torch.zeros kernel is needed.
        da_dtype = ddA_cs_parts_ptr.dtype.element_ty
        z_m = tl.zeros((BLOCK_M,), dtype=da_dtype)
        z_n = tl.zeros((BLOCK_N,), dtype=da_dtype)
        z_dt = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for h_off in range(0, heads_per_group):
            h = pid_g * heads_per_group + h_off
            da_base = ((pid_b * nheads + h) * nchunks + pid_c) * K_DA * CHUNK_SIZE
            dt_pbase = ((pid_b * nheads + h) * nchunks + pid_c) * K_DT * CHUNK_SIZE
            tl.store(ddA_cs_parts_ptr + da_base + pid_n * CHUNK_SIZE + offs_m, z_m, mask=mask_m_chunk)
            tl.store(ddA_cs_parts_ptr + da_base + (K_OFF_S + pid_m) * CHUNK_SIZE + offs_n, z_n, mask=mask_n_chunk)
            tl.store(ddt_parts_ptr + dt_pbase + pid_m * CHUNK_SIZE + offs_n, z_dt, mask=mask_n_chunk)
        return

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    mask_m = offs_m < chunk_len
    mask_n = offs_n < chunk_len
    tok_m = pid_b * seqlen + chunk_start + offs_m
    tok_n = pid_b * seqlen + chunk_start + offs_n

    valid_mn = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] >= offs_n[None, :])
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + tok_m, mask=mask_m, other=-1)
        seq_n = tl.load(seq_idx_ptr + tok_n, mask=mask_n, other=-1)
        valid_mn = valid_mn & (seq_m[:, None] == seq_n[None, :])

    cb_ptrs = (((pid_b * nchunks + pid_c) * ngroups + pid_g) * CHUNK_SIZE + offs_m[:, None]) * CHUNK_SIZE + offs_n[
        None, :
    ]
    cb_tile = tl.load(CB_ptr + cb_ptrs, mask=valid_mn, other=0.0).to(tl.float32)

    x_dtype = x_ptr.dtype.element_ty
    dCB_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for h_off in range(0, heads_per_group):
        h = pid_g * heads_per_group + h_off
        dt_base = ((pid_b * nheads + h) * nchunks + pid_c) * CHUNK_SIZE

        dA_cs_m = tl.load(dA_cs_ptr + dt_base + offs_m, mask=mask_m, other=0.0)
        dA_cs_n = tl.load(dA_cs_ptr + dt_base + offs_n, mask=mask_n, other=0.0)
        dt_n = tl.load(dt_ptr + dt_base + offs_n, mask=mask_n, other=0.0)

        dx_dot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for start_k in range(0, headdim, BLOCK_K):
            offs_k = start_k + tl.arange(0, BLOCK_K)
            mask_k = offs_k < headdim
            dout_tile = tl.load(
                dout_ptr + (tok_m[:, None] * nheads + h) * headdim + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            x_tile = tl.load(
                x_ptr + tok_n[:, None] * stride_x_l + h * headdim + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            x_t = tl.trans(x_tile)
            dx_dot += _dot_pair(
                dout_tile if IS_FP32 else dout_tile.to(x_dtype), x_t if IS_FP32 else x_t.to(x_dtype), IS_FP32
            )

        diff_mn = (dA_cs_m[:, None] - dA_cs_n[None, :]).to(tl.float32)
        decay = tl.where(valid_mn, tl.exp(tl.where(valid_mn, diff_mn, 0.0)), 0.0)
        dCB_acc += tl.where(valid_mn, dx_dot * decay * dt_n[None, :], 0.0)

        w_mn = tl.where(valid_mn, dx_dot * cb_tile * decay, 0.0)
        ddt_n = tl.sum(w_mn, axis=0)
        # m == n has dA_cs[m] - dA_cs[n] == 0 identically; excluding it avoids (+w_mm) + (-w_mm) self-cancellation.
        strict_mn = valid_mn & (offs_m[:, None] > offs_n[None, :])
        ddA_mn = tl.where(strict_mn, w_mn * dt_n[None, :], 0.0)
        if IS_FP32:
            ddA_mn64 = ddA_mn.to(tl.float64)
            ddA_l = tl.sum(ddA_mn64, axis=1)
            ddA_s = -tl.sum(ddA_mn64, axis=0)
        else:
            ddA_l = tl.sum(ddA_mn, axis=1)
            ddA_s = -tl.sum(ddA_mn, axis=0)

        da_base = ((pid_b * nheads + h) * nchunks + pid_c) * K_DA * CHUNK_SIZE
        dt_pbase = ((pid_b * nheads + h) * nchunks + pid_c) * K_DT * CHUNK_SIZE
        tl.store(
            ddA_cs_parts_ptr + da_base + pid_n * CHUNK_SIZE + offs_m,
            ddA_l.to(ddA_cs_parts_ptr.dtype.element_ty),
            mask=mask_m_chunk,
        )
        tl.store(
            ddA_cs_parts_ptr + da_base + (K_OFF_S + pid_m) * CHUNK_SIZE + offs_n,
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
):
    """B4a: dC [B, L, G, N] and off-diagonal ddA_off partial."""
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
    for start_k in range(0, k_limit, BLOCK_K):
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
        dC_acc += _dot_pair(
            dcb_tile if IS_FP32 else dcb_tile.to(x_dtype), B_tile if IS_FP32 else B_tile.to(x_dtype), IS_FP32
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
    ).to(tl.float32)

    for h_off in range(0, heads_per_group):
        h = pid_g * heads_per_group + h_off
        dt_base = ((pid_b * nheads + h) * nchunks + pid_c) * CHUNK_SIZE
        dA_cs_m = tl.load(dA_cs_ptr + dt_base + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        scale_m = tl.where(valid_start, tl.exp(tl.where(valid_start, dA_cs_m, 0.0)), 0.0)

        st_base = ((pid_b * nchunks + pid_c) * nheads + h) * headdim * dstate
        dC_off_h = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for start_p in range(0, headdim, BLOCK_P):
            offs_p = start_p + tl.arange(0, BLOCK_P)
            mask_p = offs_p < headdim
            dout_tile = tl.load(
                dout_ptr + (tok_m[:, None] * nheads + h) * headdim + offs_p[None, :],
                mask=mask_m[:, None] & mask_p[None, :],
                other=0.0,
            )
            st_tile = tl.load(
                prev_states_ptr + st_base + offs_p[:, None] * dstate + offs_n[None, :],
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
            dC_off_h += _dot_pair(
                dout_tile if IS_FP32 else dout_tile.to(x_dtype), st_tile if IS_FP32 else st_tile.to(x_dtype), IS_FP32
            )

        dC_scaled = dC_off_h * scale_m[:, None]
        dC_acc += dC_scaled
        ddA_off = tl.sum(dC_scaled * C_tile, axis=1)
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
):
    """B4b: dB [B, L, G, N] and chunk-state ddt_state, ddA_state_s, ddA_state_last partials."""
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
    for start_k in range(k_start, CHUNK_SIZE, BLOCK_K):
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
        dB_acc += _dot_pair(
            dcb_t if IS_FP32 else dcb_t.to(x_dtype), C_tile if IS_FP32 else C_tile.to(x_dtype), IS_FP32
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
    ).to(tl.float32)

    for h_off in range(0, heads_per_group):
        h = pid_g * heads_per_group + h_off
        dt_base = ((pid_b * nheads + h) * nchunks + pid_c) * CHUNK_SIZE
        dA_cs_last = tl.load(dA_cs_ptr + dt_base + last_q)
        dA_cs_m = tl.load(dA_cs_ptr + dt_base + offs_m, mask=mask_m, other=0.0)
        dt_m = tl.load(dt_ptr + dt_base + offs_m, mask=mask_m, other=0.0)
        diff_last = (dA_cs_last - dA_cs_m).to(tl.float32)
        decay_m = tl.where(valid_last, tl.exp(tl.where(valid_last, diff_last, 0.0)), 0.0)

        dc_base = ((pid_b * nchunks + pid_c) * nheads + h) * headdim * dstate
        xdc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for start_p in range(0, headdim, BLOCK_P):
            offs_p = start_p + tl.arange(0, BLOCK_P)
            mask_p = offs_p < headdim
            x_tile = tl.load(
                x_ptr + tok_m[:, None] * stride_x_l + h * headdim + offs_p[None, :],
                mask=mask_m[:, None] & mask_p[None, :],
                other=0.0,
            )
            dc_tile = tl.load(
                dchunk_states_ptr + dc_base + offs_p[:, None] * dstate + offs_n[None, :],
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
            xdc += _dot_pair(
                x_tile if IS_FP32 else x_tile.to(x_dtype), dc_tile if IS_FP32 else dc_tile.to(x_dtype), IS_FP32
            )

        dB_acc += xdc * (decay_m * dt_m)[:, None]
        w_m = tl.sum(xdc * B_tile, axis=1) * decay_m
        # m == last_q has dA_cs[last_q] - dA_cs[m] == 0 identically; excluding it avoids (+ddA) + (-ddA) cancellation.
        ddA_m = tl.where(offs_m < last_q, w_m * dt_m, 0.0)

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
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """B5: dx [B, L, H, P] (diagonal + chunk-state + skip) and partial dD [B, C, n_bm, n_bn, H]."""
    pid_mn = tl.program_id(0)
    pid_bh = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)
    pid_b = pid_bh // nheads
    pid_h = pid_bh % nheads
    pid_g = pid_h // heads_per_group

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

    dt_base = ((pid_b * nheads + pid_h) * nchunks + pid_c) * CHUNK_SIZE
    dA_cs_m = tl.load(dA_cs_ptr + dt_base + offs_m, mask=mask_m, other=0.0)
    dt_m = tl.load(dt_ptr + dt_base + offs_m, mask=mask_m, other=0.0)
    dA_cs_last = tl.load(dA_cs_ptr + dt_base + last_q)

    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + tok_m, mask=mask_m, other=-1)
        seq_last = tl.load(seq_idx_ptr + pid_b * seqlen + chunk_start + last_q)
        valid_last = mask_m & (seq_m == seq_last)
    else:
        valid_last = mask_m

    x_dtype = x_ptr.dtype.element_ty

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
        )
        dc_tile = tl.load(
            dchunk_states_ptr + dc_base + offs_n[:, None] * dstate + offs_d[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        dc_t = tl.trans(dc_tile)
        acc_st += _dot_pair(B_tile if IS_FP32 else B_tile.to(x_dtype), dc_t if IS_FP32 else dc_t.to(x_dtype), IS_FP32)

    diff_last = (dA_cs_last - dA_cs_m).to(tl.float32)
    decay_last = tl.where(valid_last, tl.exp(tl.where(valid_last, diff_last, 0.0)), 0.0)
    acc = acc_st * decay_last[:, None]

    # 2. Diagonal: sum_{k >= m, same_doc} CB[k, m] * exp(dA_k - dA_m) * dout[k]
    k_start = (pid_m * BLOCK_M // BLOCK_K) * BLOCK_K
    cb_base = ((pid_b * nchunks + pid_c) * ngroups + pid_g) * CHUNK_SIZE * CHUNK_SIZE
    for start_k in range(k_start, CHUNK_SIZE, BLOCK_K):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        tok_k = pid_b * seqlen + chunk_start + offs_k
        mask_k = offs_k < chunk_len
        valid_km = mask_k[:, None] & mask_m[None, :] & (offs_k[:, None] >= offs_m[None, :])
        cb_km = tl.load(
            CB_ptr + cb_base + offs_k[:, None] * CHUNK_SIZE + offs_m[None, :], mask=valid_km, other=0.0
        ).to(tl.float32)
        cb_t = tl.trans(cb_km)
        valid_mk = tl.trans(valid_km)
        dA_cs_k = tl.load(dA_cs_ptr + dt_base + offs_k, mask=mask_k, other=0.0)
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + tok_k, mask=mask_k, other=-1)
            valid_mk = valid_mk & (seq_k[None, :] == seq_m[:, None])

        diff_km = (dA_cs_k[None, :] - dA_cs_m[:, None]).to(tl.float32)
        decay = tl.where(valid_mk, tl.exp(tl.where(valid_mk, diff_km, 0.0)), 0.0)
        scores = tl.where(valid_mk, cb_t * decay, 0.0)
        dout_tile = tl.load(
            dout_ptr + (tok_k[:, None] * nheads + pid_h) * headdim + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc += _dot_pair(
            scores if IS_FP32 else scores.to(x_dtype), dout_tile if IS_FP32 else dout_tile.to(x_dtype), IS_FP32
        )

    dx_val = acc * dt_m[:, None]

    # 3. Skip connection: D[h] * dout[m], plus dD partial
    if HAS_D:
        D_val = tl.load(D_ptr + pid_h).to(tl.float32)
        dout_m = tl.load(
            dout_ptr + (tok_m[:, None] * nheads + pid_h) * headdim + offs_n[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        x_m = tl.load(
            x_ptr + tok_m[:, None] * stride_x_l + pid_h * headdim + offs_n[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        dx_val += dout_m * D_val
        dD_off = (((pid_b * nchunks + pid_c) * num_m + pid_m) * num_n + pid_n) * nheads + pid_h
        tl.store(dD_part_ptr + dD_off, tl.sum(dout_m * x_m))

    dx_ptrs = tok_m[:, None] * stride_dx_l + pid_h * headdim + offs_n[None, :]
    tl.store(dx_ptr + dx_ptrs, dx_val.to(dx_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["seqlen", "nchunks", "nheads", "dt_min", "dt_max", "stride_dt_l"])
def _chunk_cumsum_bwd_kernel(
    ddA_cs_parts_ptr,
    ddA_last_parts_ptr,
    ddt_parts_ptr,
    dt_raw_ptr,
    dt_out_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    ddt_raw_ptr,
    dA_part_ptr,
    ddt_bias_part_ptr,
    seqlen,
    nchunks,
    nheads,
    dt_min,
    dt_max,
    stride_dt_l,
    CHUNK_SIZE: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    K_DA: tl.constexpr,
    K_DT: tl.constexpr,
    K_LAST: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """B6: fuse partial reductions + reverse segmented cumsum -> ddt_raw, dA_part, ddt_bias_part."""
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
        ).to(acc_dtype)

    ddA_last = tl.zeros((BLOCK_H,), dtype=acc_dtype)
    bhc_1d = (pid_b * nheads + offs_h) * nchunks + pid_c
    for start_k in range(0, K_LAST, 64):
        offs_k = start_k + tl.arange(0, 64)
        mask_hk = mask_h[:, None] & (offs_k[None, :] < K_LAST)
        vals = tl.load(ddA_last_parts_ptr + bhc_1d[:, None] * K_LAST + offs_k[None, :], mask=mask_hk, other=0.0)
        ddA_last += tl.sum(vals.to(acc_dtype), axis=1)
    ddA_cs = tl.where(offs_q[None, :] == last_q, ddA_cs + ddA_last[:, None], ddA_cs)

    if HAS_SEQ_IDX:
        seg = tl.load(seq_idx_ptr + tok_l, mask=mask_q, other=-1)
        seg_2d = tl.broadcast_to(seg[None, :], (BLOCK_H, Q_PAD))
        ddA_raw, _ = tl.associative_scan((ddA_cs, seg_2d), axis=1, combine_fn=_seg_cumsum_combine, reverse=True)
    else:
        ddA_raw = tl.cumsum(ddA_cs, axis=1, reverse=True)
    ddA = tl.where(mask_hq, ddA_raw.to(tl.float32), 0.0)

    ddt = tl.zeros((BLOCK_H, Q_PAD), dtype=tl.float32)
    for k in tl.static_range(K_DT):
        ddt += tl.load(
            ddt_parts_ptr + (bhc * K_DT + k) * CHUNK_SIZE + offs_q[None, :],
            mask=mask_hq,
            other=0.0,
        )

    dt_out = tl.load(dt_out_ptr + bhc * CHUNK_SIZE + offs_q[None, :], mask=mask_hq, other=0.0)
    A_val = tl.load(A_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)

    dA_chunk = tl.sum(ddA * dt_out, axis=1)
    ddt_clamped = ddt + ddA * A_val[:, None]

    dt_raw = tl.load(dt_raw_ptr + tok_l[None, :] * stride_dt_l + offs_h[:, None], mask=mask_hq, other=0.0).to(
        tl.float32
    )
    if HAS_DT_BIAS:
        dt_pre = dt_raw + tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)[:, None]
    else:
        dt_pre = dt_raw

    dt_sp = tl.where(dt_pre <= 20.0, tl.log(1.0 + tl.exp(tl.minimum(dt_pre, 20.0))), dt_pre) if DT_SOFTPLUS else dt_pre
    clamp_mask = (dt_sp >= dt_min) & (dt_sp <= dt_max)
    ddt_sp = tl.where(mask_hq & clamp_mask, ddt_clamped, 0.0)
    ddt_pre = ddt_sp * tl.where(dt_pre <= 20.0, tl.sigmoid(dt_pre), 1.0) if DT_SOFTPLUS else ddt_sp

    tl.store(
        ddt_raw_ptr + tok_l[None, :] * nheads + offs_h[:, None],
        ddt_pre.to(ddt_raw_ptr.dtype.element_ty),
        mask=mask_hq,
    )
    part_ptrs = (pid_b * nchunks + pid_c) * nheads + offs_h
    tl.store(dA_part_ptr + part_ptrs, dA_chunk, mask=mask_h)
    if HAS_DT_BIAS:
        tl.store(ddt_bias_part_ptr + part_ptrs, tl.sum(ddt_pre, axis=1), mask=mask_h)


def _ssd_forward_impl(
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
):
    batch, seqlen, nheads, headdim = x.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    heads_per_group = nheads // ngroups
    nchunks = triton.cdiv(seqlen, chunk_size)
    device = x.device
    is_fp32 = x.dtype == torch.float32
    stages = 2 if is_fp32 else 3
    dstate_cap = 64 if is_fp32 else 128
    dstate_bk_cap = 64 if is_fp32 else 32

    x, x_sl = _ensure_token_strided(x)
    dt_raw, dt_sl = _ensure_token_strided(dt_raw)
    B, B_sl = _ensure_token_strided(B)
    C, C_sl = _ensure_token_strided(C)
    A_fp32 = A.contiguous().float()
    D_fp32 = D.contiguous().float() if D is not None else None
    dt_bias_fp32 = dt_bias.contiguous().float() if dt_bias is not None else None
    init_c = initial_states.contiguous() if initial_states is not None else None
    seq_c = seq_idx.to(device=device, dtype=torch.int32).contiguous() if seq_idx is not None else None
    has_seq = seq_c is not None
    seq_arg = seq_c if has_seq else x

    # Stage 1: dt + segmented dA_cumsum (fp64 on fp32 path to avoid cancellation; fp32 on bf16/fp16 for throughput).
    dt_out = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float32)
    dA_cs = torch.empty(
        (batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float64 if is_fp32 else torch.float32
    )
    q_pad = triton.next_power_of_2(chunk_size)
    block_h = min(8, triton.next_power_of_2(nheads))
    _chunk_cumsum_fwd_kernel[(batch, nchunks, triton.cdiv(nheads, block_h))](
        dt_raw,
        A_fp32,
        dt_bias_fp32 if dt_bias_fp32 is not None else A_fp32,
        seq_arg,
        dt_out,
        dA_cs,
        seqlen,
        nchunks,
        nheads,
        float(dt_limit[0]),
        float(dt_limit[1]),
        dt_sl,
        CHUNK_SIZE=chunk_size,
        Q_PAD=q_pad,
        BLOCK_H=block_h,
        HAS_DT_BIAS=dt_bias_fp32 is not None,
        DT_SOFTPLUS=dt_softplus,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
    )

    # Stage 2: intra-chunk final states (BLOCK_K=32, 4 warps improves Hopper occupancy at dstate=128)
    chunk_states = torch.empty((batch, nchunks, nheads, headdim, dstate), device=device, dtype=torch.float32)
    bm2, bn2, bk2 = _tile_dim(headdim), _tile_dim(dstate, dstate_cap), _tile_dim(chunk_size, dstate_bk_cap)
    _chunk_state_fwd_kernel[(triton.cdiv(headdim, bm2) * triton.cdiv(dstate, bn2), batch * nheads, nchunks)](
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
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm2,
        BLOCK_N=bn2,
        BLOCK_K=bk2,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )

    # Stage 3: inter-chunk state passing (recurrence in fp32, stored prev_states in x.dtype to halve HBM & VRAM)
    dim = headdim * dstate
    prev_states = torch.empty_like(chunk_states, dtype=x.dtype)
    final_states = (
        torch.empty((batch, nheads, headdim, dstate), device=device, dtype=torch.float32)
        if return_final_states
        else None
    )
    block_d = min(256, triton.next_power_of_2(dim))
    _state_passing_fwd_kernel[(batch, nheads, triton.cdiv(dim, block_d))](
        chunk_states,
        dA_cs,
        init_c if init_c is not None else prev_states,
        seq_arg,
        prev_states,
        final_states if final_states is not None else chunk_states,
        seqlen,
        nchunks,
        nheads,
        dim,
        CHUNK_SIZE=chunk_size,
        BLOCK_SIZE=block_d,
        HAS_INITSTATES=init_c is not None,
        HAS_FINAL=return_final_states,
        HAS_SEQ_IDX=has_seq,
        num_warps=4,
    )
    del chunk_states

    # Stage 4: grouped CB = C @ B^T (lower-triangular blocks only; fp32 preserves scan/gradient precision)
    CB = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=device, dtype=torch.float32)
    bm4, bn4, bk4 = _tile_dim(chunk_size), _tile_dim(chunk_size), _tile_dim(dstate)
    _bmm_chunk_fwd_kernel[(triton.cdiv(chunk_size, bm4) * triton.cdiv(chunk_size, bn4), nchunks, batch * ngroups)](
        C,
        B,
        CB,
        seqlen,
        nchunks,
        ngroups,
        dstate,
        C_sl,
        B_sl,
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm4,
        BLOCK_N=bn4,
        BLOCK_K=bk4,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )

    # Stage 5: fused intra-chunk + off-diagonal + skip scan output (BLOCK_M=64 skips upper-triangular half).
    out = torch.empty((batch, seqlen, nheads, headdim), device=device, dtype=x.dtype)
    bm5, bn5 = _tile_dim(chunk_size, 64), _tile_dim(headdim)
    bk5, bds5 = _tile_dim(chunk_size), _tile_dim(dstate)
    _chunk_scan_fwd_kernel[(triton.cdiv(chunk_size, bm5) * triton.cdiv(headdim, bn5), batch * nheads, nchunks)](
        CB,
        x,
        dt_out,
        dA_cs,
        C,
        prev_states,
        D_fp32 if D_fp32 is not None else A_fp32,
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
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm5,
        BLOCK_N=bn5,
        BLOCK_K=bk5,
        BLOCK_DSTATE=bds5,
        HAS_D=D_fp32 is not None,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=2 if is_fp32 else 1,
    )
    saved = (x, dt_raw, A_fp32, B, C, D_fp32, dt_bias_fp32, seq_c, dt_out, dA_cs, prev_states, CB)
    return out, final_states, saved


def _ssd_backward_impl(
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
):
    x, dt_raw, A_fp32, B, C, D_fp32, dt_bias_fp32, seq_c, dt_out, dA_cs, prev_states, CB = saved
    assert x is not None and dt_raw is not None and A_fp32 is not None and B is not None and C is not None
    assert dt_out is not None and dA_cs is not None and prev_states is not None and CB is not None
    # Re-derive strides from unpacked tensors so saved_tensors_hooks (e.g. save_on_cpu) that materialize contiguous
    # copies never index with stale forward strides.
    x, x_sl = _ensure_token_strided(x)
    dt_raw, dt_sl = _ensure_token_strided(dt_raw)
    B, B_sl = _ensure_token_strided(B)
    C, C_sl = _ensure_token_strided(C)

    batch, seqlen, nheads, headdim = x.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    heads_per_group = nheads // ngroups
    nchunks = triton.cdiv(seqlen, chunk_size)
    device = x.device
    is_fp32 = x.dtype == torch.float32
    stages = 2 if is_fp32 else 3
    dstate_cap = 64 if is_fp32 else 128
    dstate_bk_cap = 64 if is_fp32 else 32

    dout = dout.to(x.dtype).contiguous()
    dfin_c = dfinal_states.contiguous() if dfinal_states is not None else None
    has_seq = seq_c is not None
    seq_arg = seq_c if has_seq else x

    # Pre-size combined partial buffers shared across B2, B3, B4a, B4b and reduced inside B6 (no torch.zeros).
    dim = headdim * dstate
    block_d = min(256, triton.next_power_of_2(dim))
    n_blocks_d = triton.cdiv(dim, block_d)
    bm3, bn3, bk3 = _tile_dim(chunk_size), _tile_dim(chunk_size), _tile_dim(headdim)
    n_bm3, n_bn3 = triton.cdiv(chunk_size, bm3), triton.cdiv(chunk_size, bn3)
    # B4a/B4b hold four (BLOCK_M, BLOCK_N) fp32 tiles concurrently across the head loop; cap BLOCK_N=64 to avoid spills.
    bm4, bn4 = _tile_dim(chunk_size), _tile_dim(dstate, 64)
    bk4, bp4 = _tile_dim(chunk_size), _tile_dim(headdim)
    n_bm4, n_bn4 = triton.cdiv(chunk_size, bm4), triton.cdiv(dstate, bn4)

    k_off_s = n_bn3
    k_off_off = n_bn3 + n_bm3
    k_off_st = k_off_off + n_bn4
    k_da = k_off_st + n_bn4
    k_off_dt_st = n_bm3
    k_dt = k_off_dt_st + n_bn4
    k_off_last_st = n_blocks_d
    k_last = k_off_last_st + n_bm4 * n_bn4

    da_part_dtype = torch.float64 if is_fp32 else torch.float32
    ddA_cs_parts = torch.empty((batch, nheads, nchunks, k_da, chunk_size), device=device, dtype=da_part_dtype)
    ddt_parts = torch.empty((batch, nheads, nchunks, k_dt, chunk_size), device=device, dtype=torch.float32)
    ddA_last_parts = torch.empty((batch, nheads, nchunks, k_last), device=device, dtype=da_part_dtype)

    # B1: dprev_states from off-diagonal output (fp32 into B2 recurrence; BLOCK_K=32, 4 warps on Hopper)
    dprev_states = torch.empty(prev_states.shape, device=device, dtype=torch.float32)
    bm1, bn1, bk1 = _tile_dim(headdim), _tile_dim(dstate, dstate_cap), _tile_dim(chunk_size, dstate_bk_cap)
    _chunk_scan_bwd_dstates_kernel[(triton.cdiv(headdim, bm1) * triton.cdiv(dstate, bn1), batch * nheads, nchunks)](
        dout,
        C,
        dA_cs,
        seq_arg,
        dprev_states,
        seqlen,
        nchunks,
        nheads,
        headdim,
        dstate,
        heads_per_group,
        C_sl,
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm1,
        BLOCK_N=bn1,
        BLOCK_K=bk1,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )

    # B2: reverse inter-chunk state passing -> dchunk_states, ddA_last_parts, optional dinitial_states
    dchunk_states = torch.empty_like(prev_states)
    dinit = (
        torch.empty((batch, nheads, headdim, dstate), device=device, dtype=init_dtype)
        if has_init and init_dtype is not None
        else None
    )
    _state_passing_bwd_kernel[(batch, nheads, n_blocks_d)](
        dprev_states,
        prev_states,
        dA_cs,
        dfin_c if dfin_c is not None else ddA_last_parts,
        seq_arg,
        dchunk_states,
        ddA_last_parts,
        dinit if dinit is not None else ddA_last_parts,
        seqlen,
        nchunks,
        nheads,
        dim,
        CHUNK_SIZE=chunk_size,
        BLOCK_SIZE=block_d,
        K_LAST=k_last,
        HAS_DFINAL=dfin_c is not None,
        HAS_INITSTATES=dinit is not None,
        HAS_SEQ_IDX=has_seq,
        num_warps=4,
    )
    del dprev_states

    # B3: dCB + diagonal ddA_l, ddA_s, ddt_diag partials
    dCB = torch.empty_like(CB)
    _chunk_scan_bwd_dcb_kernel[(n_bm3 * n_bn3, nchunks, batch * ngroups)](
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
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm3,
        BLOCK_N=bn3,
        BLOCK_K=bk3,
        K_DA=k_da,
        K_OFF_S=k_off_s,
        K_DT=k_dt,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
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

    # B4a: dC + off-diagonal ddA_off partial
    _chunk_scan_bwd_dc_kernel[(n_bm4 * n_bn4, nchunks, batch * ngroups)](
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
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm4,
        BLOCK_N=bn4,
        BLOCK_K=bk4,
        BLOCK_P=bp4,
        K_DA=k_da,
        K_OFF_OFF=k_off_off,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )

    # B4b: dB + chunk-state ddt_state, ddA_state_s, ddA_state_last partials
    _chunk_state_bwd_db_kernel[(n_bm4 * n_bn4, nchunks, batch * ngroups)](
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
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm4,
        BLOCK_N=bn4,
        BLOCK_K=bk4,
        BLOCK_P=bp4,
        K_DA=k_da,
        K_OFF_ST=k_off_st,
        K_DT=k_dt,
        K_OFF_DT_ST=k_off_dt_st,
        K_LAST=k_last,
        K_OFF_LAST_ST=k_off_last_st,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )
    del dCB

    # Backward stage 5: compute input gradient dx and skip gradient dD (BLOCK_M=64 skips lower-triangular half).
    bm5, bn5 = _tile_dim(chunk_size, 64), _tile_dim(headdim)
    bk5, bds5 = _tile_dim(chunk_size), _tile_dim(dstate)
    n_bm5, n_bn5 = triton.cdiv(chunk_size, bm5), triton.cdiv(headdim, bn5)
    has_D = D_fp32 is not None
    dD_part = (
        torch.empty((batch, nchunks, n_bm5, n_bn5, nheads), device=device, dtype=torch.float32) if has_D else A_fp32
    )
    _chunk_scan_bwd_dx_kernel[(n_bm5 * n_bn5, batch * nheads, nchunks)](
        CB,
        dout,
        x,
        dt_out,
        dA_cs,
        B,
        dchunk_states,
        D_fp32 if has_D else A_fp32,
        seq_arg,
        dx,
        dD_part,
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
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm5,
        BLOCK_N=bn5,
        BLOCK_K=bk5,
        BLOCK_DSTATE=bds5,
        HAS_D=has_D,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4 if is_fp32 else 8,
        num_stages=2,
    )
    dD = dD_part.sum(dim=(0, 1, 2, 3)).to(D_dtype) if has_D and D_dtype is not None else None
    del dchunk_states, dD_part

    # B6: fused partial reduction + reverse cumsum -> ddt_raw, dA, ddt_bias
    ddt_raw = torch.empty((batch, seqlen, nheads), device=device, dtype=dt_raw.dtype)
    has_bias = dt_bias_fp32 is not None
    if has_bias:
        dA_bias_part = torch.empty((2, batch, nchunks, nheads), device=device, dtype=torch.float32)
        dA_part, ddt_bias_part = dA_bias_part[0], dA_bias_part[1]
    else:
        dA_bias_part = None
        dA_part = torch.empty((batch, nchunks, nheads), device=device, dtype=torch.float32)
        ddt_bias_part = dA_part
    q_pad = triton.next_power_of_2(chunk_size)
    block_h = min(8, triton.next_power_of_2(nheads))
    _chunk_cumsum_bwd_kernel[(batch, nchunks, triton.cdiv(nheads, block_h))](
        ddA_cs_parts,
        ddA_last_parts,
        ddt_parts,
        dt_raw,
        dt_out,
        A_fp32,
        dt_bias_fp32 if has_bias else A_fp32,
        seq_arg,
        ddt_raw,
        dA_part,
        ddt_bias_part,
        seqlen,
        nchunks,
        nheads,
        float(dt_limit[0]),
        float(dt_limit[1]),
        dt_sl,
        CHUNK_SIZE=chunk_size,
        Q_PAD=q_pad,
        BLOCK_H=block_h,
        K_DA=k_da,
        K_DT=k_dt,
        K_LAST=k_last,
        HAS_DT_BIAS=has_bias,
        DT_SOFTPLUS=dt_softplus,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
    )
    del ddA_cs_parts, ddA_last_parts, ddt_parts
    if dA_bias_part is not None:
        reduced = dA_bias_part.sum(dim=(1, 2))
        dA = reduced[0].to(A_dtype)
        ddt_bias = reduced[1].to(dt_bias_dtype) if dt_bias_dtype is not None else None
    else:
        dA = dA_part.sum(dim=(0, 1)).to(A_dtype)
        ddt_bias = None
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
        out, final_states, saved = _ssd_forward_impl(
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
        dxbc, ddt, dA, dD, ddt_bias, dinit = _ssd_backward_impl(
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
        out, final_states, saved = _ssd_forward_impl(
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
        dx, ddt, dA, dB, dC, dD, ddt_bias, dinit = _ssd_backward_impl(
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
    """Compile every forward and backward Triton SSD kernel for one model layout, with and without ``seq_idx``, so no
    training step compiles mid-run. Rank-local."""
    length = 2 * chunk_size
    options = {"device": device, "requires_grad": True}
    for with_seq_idx in (False, True):
        x = torch.zeros((1, length, nheads, headdim), dtype=dtype, **options)
        dt = torch.zeros((1, length, nheads), dtype=dtype, **options)
        A = torch.full((nheads,), -1.0, device=device, dtype=torch.float32, requires_grad=True)
        B = torch.zeros((1, length, ngroups, dstate), dtype=dtype, **options)
        C = torch.zeros((1, length, ngroups, dstate), dtype=dtype, **options)
        D = torch.ones((nheads,), device=device, dtype=torch.float32, requires_grad=True)
        dt_bias = torch.zeros((nheads,), device=device, dtype=torch.float32, requires_grad=True)
        seq_idx = torch.zeros((1, length), device=device, dtype=torch.int32) if with_seq_idx else None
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
