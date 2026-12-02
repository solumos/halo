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


def _tile_dim(size: int, cap: int = 64) -> int:
    return max(16, min(cap, triton.next_power_of_2(max(size, 1))))


@triton.jit
def _seg_cumsum_combine(val_left, seg_left, val_right, seg_right):
    return tl.where(seg_left == seg_right, val_left + val_right, val_right), seg_right


@triton.jit
def _dot_pair(a, b, IS_FP32: tl.constexpr):
    if IS_FP32:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")
    return tl.dot(a, b)


@triton.jit(
    do_not_specialize=[
        "batch",
        "seqlen",
        "nchunks",
        "nheads",
        "dt_min",
        "dt_max",
        "stride_dt_b",
        "stride_dt_l",
        "stride_dt_h",
        "stride_seq_b",
        "stride_seq_l",
        "stride_out_b",
        "stride_out_h",
        "stride_out_c",
        "stride_out_q",
    ]
)
def _chunk_cumsum_fwd_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    batch,
    seqlen,
    nchunks,
    nheads,
    dt_min,
    dt_max,
    stride_dt_b,
    stride_dt_l,
    stride_dt_h,
    stride_seq_b,
    stride_seq_l,
    stride_out_b,
    stride_out_h,
    stride_out_c,
    stride_out_q,
    CHUNK_SIZE: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_h = tl.program_id(2).to(tl.int64)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_q = tl.arange(0, Q_PAD)
    offs_l = pid_c * CHUNK_SIZE + offs_q

    mask_h = offs_h < nheads
    mask_q = offs_q < CHUNK_SIZE
    mask_l = (offs_l < seqlen) & mask_q
    mask = mask_h[:, None] & mask_l[None, :]

    dt_ptrs = dt_ptr + pid_b * stride_dt_b + offs_l[None, :] * stride_dt_l + offs_h[:, None] * stride_dt_h
    dt_val = tl.load(dt_ptrs, mask=mask, other=0.0).to(tl.float32)

    if HAS_DT_BIAS:
        bias = tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        dt_val = dt_val + bias[:, None]
    if DT_SOFTPLUS:
        dt_val = tl.where(dt_val <= 20.0, tl.log(1.0 + tl.exp(dt_val)), dt_val)
    dt_val = tl.minimum(tl.maximum(dt_val, dt_min), dt_max)
    dt_val = tl.where(mask, dt_val, 0.0)

    A_val = tl.load(A_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    dA = tl.where(mask, dt_val * A_val[:, None], 0.0)

    if HAS_SEQ_IDX:
        seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + offs_l * stride_seq_l, mask=mask_l, other=-1)
        segs = tl.broadcast_to(seq[None, :], (BLOCK_H, Q_PAD))
        dA_cs, _ = tl.associative_scan((dA, segs), axis=1, combine_fn=_seg_cumsum_combine)
    else:
        dA_cs = tl.cumsum(dA, axis=1)

    out_mask = mask_h[:, None] & mask_q[None, :]
    out_ptrs = (
        pid_b * stride_out_b + offs_h[:, None] * stride_out_h + pid_c * stride_out_c + offs_q[None, :] * stride_out_q
    )
    tl.store(dt_out_ptr + out_ptrs, dt_val, mask=out_mask)
    tl.store(dA_cs_ptr + out_ptrs, dA_cs, mask=out_mask)


@triton.jit(
    do_not_specialize=[
        "batch",
        "seqlen",
        "nchunks",
        "nheads",
        "headdim",
        "dstate",
        "heads_per_group",
        "stride_x_b",
        "stride_x_l",
        "stride_x_h",
        "stride_x_p",
        "stride_B_b",
        "stride_B_l",
        "stride_B_g",
        "stride_B_n",
        "stride_dt_b",
        "stride_dt_h",
        "stride_dt_c",
        "stride_dt_q",
        "stride_seq_b",
        "stride_seq_l",
        "stride_st_b",
        "stride_st_c",
        "stride_st_h",
        "stride_st_p",
        "stride_st_n",
    ]
)
def _chunk_state_fwd_kernel(
    x_ptr,
    B_ptr,
    dt_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    states_ptr,
    batch,
    seqlen,
    nchunks,
    nheads,
    headdim,
    dstate,
    heads_per_group,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_seq_b,
    stride_seq_l,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bh = tl.program_id(2).to(tl.int64)

    pid_b = pid_bh // nheads
    pid_h = pid_bh % nheads
    pid_g = pid_h // heads_per_group

    num_pid_n = tl.cdiv(dstate, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < headdim
    mask_n = offs_n < dstate

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    last_q = chunk_len - 1

    dt_base = pid_b * stride_dt_b + pid_h * stride_dt_h + pid_c * stride_dt_c
    dA_cs_last = tl.load(dA_cs_ptr + dt_base + last_q * stride_dt_q)

    if HAS_SEQ_IDX:
        seq_last = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (chunk_start + last_q) * stride_seq_l)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    x_dtype = x_ptr.dtype.element_ty

    for start_k in range(0, CHUNK_SIZE, BLOCK_K):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        offs_l = chunk_start + offs_k
        mask_k = offs_k < chunk_len

        dA_cs_k = tl.load(dA_cs_ptr + dt_base + offs_k * stride_dt_q, mask=mask_k, other=0.0)
        dt_k = tl.load(dt_ptr + dt_base + offs_k * stride_dt_q, mask=mask_k, other=0.0)

        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + offs_l * stride_seq_l, mask=mask_k, other=-1)
            valid_k = mask_k & (seq_k == seq_last)
        else:
            valid_k = mask_k

        scale_k = tl.where(valid_k, tl.exp(tl.where(valid_k, dA_cs_last - dA_cs_k, 0.0)) * dt_k, 0.0)

        x_ptrs = (
            x_ptr
            + pid_b * stride_x_b
            + offs_l[None, :] * stride_x_l
            + pid_h * stride_x_h
            + offs_m[:, None] * stride_x_p
        )
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & valid_k[None, :], other=0.0).to(tl.float32)
        x_scaled = x_tile * scale_k[None, :]

        B_ptrs = (
            B_ptr
            + pid_b * stride_B_b
            + offs_l[:, None] * stride_B_l
            + pid_g * stride_B_g
            + offs_n[None, :] * stride_B_n
        )
        B_tile = tl.load(B_ptrs, mask=valid_k[:, None] & mask_n[None, :], other=0.0)

        if IS_FP32:
            acc += _dot_pair(x_scaled, B_tile, True)
        else:
            acc += _dot_pair(x_scaled.to(x_dtype), B_tile.to(x_dtype), False)

    st_ptrs = (
        states_ptr
        + pid_b * stride_st_b
        + pid_c * stride_st_c
        + pid_h * stride_st_h
        + offs_m[:, None] * stride_st_p
        + offs_n[None, :] * stride_st_n
    )
    tl.store(st_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(
    do_not_specialize=[
        "batch",
        "seqlen",
        "nchunks",
        "nheads",
        "dim",
        "stride_st_b",
        "stride_st_c",
        "stride_st_h",
        "stride_st_d",
        "stride_dA_b",
        "stride_dA_h",
        "stride_dA_c",
        "stride_dA_q",
        "stride_init_b",
        "stride_init_h",
        "stride_init_d",
        "stride_seq_b",
        "stride_seq_l",
        "stride_out_b",
        "stride_out_c",
        "stride_out_h",
        "stride_out_d",
        "stride_fin_b",
        "stride_fin_h",
        "stride_fin_d",
    ]
)
def _state_passing_fwd_kernel(
    states_ptr,
    dA_cs_ptr,
    init_ptr,
    seq_idx_ptr,
    out_ptr,
    final_ptr,
    batch,
    seqlen,
    nchunks,
    nheads,
    dim,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_d,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_init_b,
    stride_init_h,
    stride_init_d,
    stride_seq_b,
    stride_seq_l,
    stride_out_b,
    stride_out_c,
    stride_out_h,
    stride_out_d,
    stride_fin_b,
    stride_fin_h,
    stride_fin_d,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)

    offs_d = pid_d * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_d = offs_d < dim

    if HAS_INITSTATES:
        state = tl.load(
            init_ptr + pid_b * stride_init_b + pid_h * stride_init_h + offs_d * stride_init_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
    else:
        state = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    st_base = states_ptr + pid_b * stride_st_b + pid_h * stride_st_h + offs_d * stride_st_d
    out_base = out_ptr + pid_b * stride_out_b + pid_h * stride_out_h + offs_d * stride_out_d
    dA_base = dA_cs_ptr + pid_b * stride_dA_b + pid_h * stride_dA_h
    seq_base = seq_idx_ptr + pid_b * stride_seq_b

    for c in range(0, nchunks):
        c64 = tl.zeros((), dtype=tl.int64) + c
        chunk_start = c64 * CHUNK_SIZE
        chunk_last = tl.minimum(chunk_start + CHUNK_SIZE, seqlen) - 1
        last_q = chunk_last - chunk_start

        if HAS_SEQ_IDX:
            seq_start = tl.load(seq_base + chunk_start * stride_seq_l)
            prev_idx = tl.maximum(chunk_start - 1, 0)
            seq_prev = tl.load(seq_base + prev_idx * stride_seq_l)
            state = tl.where((c > 0) & (seq_start != seq_prev), tl.zeros((BLOCK_SIZE,), dtype=tl.float32), state)

        tl.store(out_base + c64 * stride_out_c, state, mask=mask_d)

        new_state = tl.load(st_base + c64 * stride_st_c, mask=mask_d, other=0.0)
        dA_cs_last = tl.load(dA_base + c64 * stride_dA_c + last_q * stride_dA_q)

        if HAS_SEQ_IDX:
            seq_last = tl.load(seq_base + chunk_last * stride_seq_l)
            state = tl.where(seq_last == seq_start, tl.exp(dA_cs_last) * state + new_state, new_state)
        else:
            state = tl.exp(dA_cs_last) * state + new_state

    tl.store(final_ptr + pid_b * stride_fin_b + pid_h * stride_fin_h + offs_d * stride_fin_d, state, mask=mask_d)


@triton.jit(
    do_not_specialize=[
        "batch",
        "seqlen",
        "nchunks",
        "ngroups",
        "dstate",
        "stride_C_b",
        "stride_C_l",
        "stride_C_g",
        "stride_C_n",
        "stride_B_b",
        "stride_B_l",
        "stride_B_g",
        "stride_B_n",
        "stride_cb_b",
        "stride_cb_c",
        "stride_cb_g",
        "stride_cb_m",
        "stride_cb_n",
    ]
)
def _bmm_chunk_fwd_kernel(
    C_ptr,
    B_ptr,
    CB_ptr,
    batch,
    seqlen,
    nchunks,
    ngroups,
    dstate,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_n,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bg = tl.program_id(2).to(tl.int64)

    num_pid_n = tl.cdiv(CHUNK_SIZE, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    if pid_m * BLOCK_M + BLOCK_M - 1 < pid_n * BLOCK_N:
        return

    pid_b = pid_bg // ngroups
    pid_g = pid_bg % ngroups

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_lm = chunk_start + offs_m
    offs_ln = chunk_start + offs_n
    mask_m = offs_m < chunk_len
    mask_n = offs_n < chunk_len

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    c_dtype = C_ptr.dtype.element_ty

    for start_k in range(0, dstate, BLOCK_K):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < dstate
        C_ptrs = (
            C_ptr
            + pid_b * stride_C_b
            + offs_lm[:, None] * stride_C_l
            + pid_g * stride_C_g
            + offs_k[None, :] * stride_C_n
        )
        B_ptrs = (
            B_ptr
            + pid_b * stride_B_b
            + offs_ln[None, :] * stride_B_l
            + pid_g * stride_B_g
            + offs_k[:, None] * stride_B_n
        )
        C_tile = tl.load(C_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        B_tile = tl.load(B_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        if IS_FP32:
            acc += _dot_pair(C_tile, B_tile, True)
        else:
            acc += _dot_pair(C_tile.to(c_dtype), B_tile.to(c_dtype), False)

    cb_ptrs = (
        CB_ptr
        + pid_b * stride_cb_b
        + pid_c * stride_cb_c
        + pid_g * stride_cb_g
        + offs_m[:, None] * stride_cb_m
        + offs_n[None, :] * stride_cb_n
    )
    out_mask = (offs_m[:, None] < CHUNK_SIZE) & (offs_n[None, :] < CHUNK_SIZE)
    tl.store(cb_ptrs, acc, mask=out_mask)


@triton.jit(
    do_not_specialize=[
        "batch",
        "seqlen",
        "nchunks",
        "nheads",
        "headdim",
        "dstate",
        "heads_per_group",
        "stride_cb_b",
        "stride_cb_c",
        "stride_cb_g",
        "stride_cb_m",
        "stride_cb_n",
        "stride_x_b",
        "stride_x_l",
        "stride_x_h",
        "stride_x_p",
        "stride_dt_b",
        "stride_dt_h",
        "stride_dt_c",
        "stride_dt_q",
        "stride_C_b",
        "stride_C_l",
        "stride_C_g",
        "stride_C_n",
        "stride_st_b",
        "stride_st_c",
        "stride_st_h",
        "stride_st_p",
        "stride_st_n",
        "stride_seq_b",
        "stride_seq_l",
        "stride_out_b",
        "stride_out_l",
        "stride_out_h",
        "stride_out_p",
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
    batch,
    seqlen,
    nchunks,
    nheads,
    headdim,
    dstate,
    heads_per_group,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_n,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_out_b,
    stride_out_l,
    stride_out_h,
    stride_out_p,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_DSTATE: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bh = tl.program_id(2).to(tl.int64)

    pid_b = pid_bh // nheads
    pid_h = pid_bh % nheads
    pid_g = pid_h // heads_per_group

    num_pid_n = tl.cdiv(headdim, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_lm = chunk_start + offs_m
    mask_m = offs_m < chunk_len
    mask_n = offs_n < headdim

    dt_base = pid_b * stride_dt_b + pid_h * stride_dt_h + pid_c * stride_dt_c
    dA_cs_m = tl.load(dA_cs_ptr + dt_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)

    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + chunk_start * stride_seq_l)
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + offs_lm * stride_seq_l, mask=mask_m, other=-1)
        valid_start = mask_m & (seq_m == seq_start)
    else:
        valid_start = mask_m

    x_dtype = x_ptr.dtype.element_ty

    # 1. Off-diagonal (inter-chunk) contribution: C @ prev_states^T * exp(dA_cs_m).
    acc_off = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_s in range(0, dstate, BLOCK_DSTATE):
        offs_s = start_s + tl.arange(0, BLOCK_DSTATE)
        mask_s = offs_s < dstate
        C_ptrs = (
            C_ptr
            + pid_b * stride_C_b
            + offs_lm[:, None] * stride_C_l
            + pid_g * stride_C_g
            + offs_s[None, :] * stride_C_n
        )
        st_ptrs = (
            prev_states_ptr
            + pid_b * stride_st_b
            + pid_c * stride_st_c
            + pid_h * stride_st_h
            + offs_n[None, :] * stride_st_p
            + offs_s[:, None] * stride_st_n
        )
        C_tile = tl.load(C_ptrs, mask=valid_start[:, None] & mask_s[None, :], other=0.0)
        st_tile = tl.load(st_ptrs, mask=mask_s[:, None] & mask_n[None, :], other=0.0)
        if IS_FP32:
            acc_off += _dot_pair(C_tile, st_tile, True)
        else:
            acc_off += _dot_pair(C_tile.to(x_dtype), st_tile.to(x_dtype), False)

    scale_m = tl.where(valid_start, tl.exp(tl.where(valid_start, dA_cs_m, 0.0)), 0.0)
    acc = acc_off * scale_m[:, None]

    # 2. Diagonal (intra-chunk) contribution: sum_{k <= m, same_doc} CB[m, k] * exp(dA_m - dA_k) * dt_k * x[k].
    k_limit = tl.minimum((pid_m + 1) * BLOCK_M, CHUNK_SIZE)
    cb_base = CB_ptr + pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g

    for start_k in range(0, k_limit, BLOCK_K):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        offs_lk = chunk_start + offs_k
        mask_k = offs_k < chunk_len

        cb_tile = tl.load(
            cb_base + offs_m[:, None] * stride_cb_m + offs_k[None, :] * stride_cb_n,
            mask=mask_m[:, None] & mask_k[None, :] & (offs_m[:, None] >= offs_k[None, :]),
            other=0.0,
        )
        dA_cs_k = tl.load(dA_cs_ptr + dt_base + offs_k * stride_dt_q, mask=mask_k, other=0.0)
        dt_k = tl.load(dt_ptr + dt_base + offs_k * stride_dt_q, mask=mask_k, other=0.0)

        valid_mk = mask_m[:, None] & mask_k[None, :] & (offs_m[:, None] >= offs_k[None, :])
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + offs_lk * stride_seq_l, mask=mask_k, other=-1)
            valid_mk = valid_mk & (seq_m[:, None] == seq_k[None, :])

        decay = tl.where(valid_mk, tl.exp(tl.where(valid_mk, dA_cs_m[:, None] - dA_cs_k[None, :], 0.0)), 0.0)
        scores = tl.where(valid_mk, cb_tile * decay * dt_k[None, :], 0.0)

        x_ptrs = (
            x_ptr
            + pid_b * stride_x_b
            + offs_lk[:, None] * stride_x_l
            + pid_h * stride_x_h
            + offs_n[None, :] * stride_x_p
        )
        x_tile = tl.load(x_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)

        if IS_FP32:
            acc += _dot_pair(scores, x_tile, True)
        else:
            acc += _dot_pair(scores.to(x_dtype), x_tile.to(x_dtype), False)

    # 3. Skip connection: D[h] * x[m].
    if HAS_D:
        D_val = tl.load(D_ptr + pid_h).to(tl.float32)
        x_m = tl.load(
            x_ptr
            + pid_b * stride_x_b
            + offs_lm[:, None] * stride_x_l
            + pid_h * stride_x_h
            + offs_n[None, :] * stride_x_p,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += x_m * D_val

    out_ptrs = (
        out_ptr
        + pid_b * stride_out_b
        + offs_lm[:, None] * stride_out_l
        + pid_h * stride_out_h
        + offs_n[None, :] * stride_out_p
    )
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(
    do_not_specialize=[
        "batch",
        "seqlen",
        "nchunks",
        "nheads",
        "headdim",
        "dstate",
        "heads_per_group",
        "stride_do_b",
        "stride_do_l",
        "stride_do_h",
        "stride_do_p",
        "stride_C_b",
        "stride_C_l",
        "stride_C_g",
        "stride_C_n",
        "stride_dA_b",
        "stride_dA_h",
        "stride_dA_c",
        "stride_dA_q",
        "stride_seq_b",
        "stride_seq_l",
        "stride_ds_b",
        "stride_ds_c",
        "stride_ds_h",
        "stride_ds_p",
        "stride_ds_n",
    ]
)
def _chunk_scan_bwd_dstates_kernel(
    dout_ptr,
    C_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dprev_states_ptr,
    batch,
    seqlen,
    nchunks,
    nheads,
    headdim,
    dstate,
    heads_per_group,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_seq_b,
    stride_seq_l,
    stride_ds_b,
    stride_ds_c,
    stride_ds_h,
    stride_ds_p,
    stride_ds_n,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bh = tl.program_id(2).to(tl.int64)

    pid_b = pid_bh // nheads
    pid_h = pid_bh % nheads
    pid_g = pid_h // heads_per_group

    num_pid_n = tl.cdiv(dstate, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < headdim
    mask_n = offs_n < dstate

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    dA_base = pid_b * stride_dA_b + pid_h * stride_dA_h + pid_c * stride_dA_c

    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + chunk_start * stride_seq_l)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    do_dtype = dout_ptr.dtype.element_ty

    for start_k in range(0, CHUNK_SIZE, BLOCK_K):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        offs_l = chunk_start + offs_k
        mask_k = offs_k < chunk_len

        dA_cs_k = tl.load(dA_cs_ptr + dA_base + offs_k * stride_dA_q, mask=mask_k, other=0.0)
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + offs_l * stride_seq_l, mask=mask_k, other=-1)
            valid_k = mask_k & (seq_k == seq_start)
        else:
            valid_k = mask_k

        scale_k = tl.where(valid_k, tl.exp(tl.where(valid_k, dA_cs_k, 0.0)), 0.0)

        do_ptrs = (
            dout_ptr
            + pid_b * stride_do_b
            + offs_l[None, :] * stride_do_l
            + pid_h * stride_do_h
            + offs_m[:, None] * stride_do_p
        )
        do_tile = tl.load(do_ptrs, mask=mask_m[:, None] & valid_k[None, :], other=0.0).to(tl.float32)
        do_scaled = do_tile * scale_k[None, :]

        C_ptrs = (
            C_ptr
            + pid_b * stride_C_b
            + offs_l[:, None] * stride_C_l
            + pid_g * stride_C_g
            + offs_n[None, :] * stride_C_n
        )
        C_tile = tl.load(C_ptrs, mask=valid_k[:, None] & mask_n[None, :], other=0.0)

        if IS_FP32:
            acc += _dot_pair(do_scaled, C_tile, True)
        else:
            acc += _dot_pair(do_scaled.to(do_dtype), C_tile.to(do_dtype), False)

    ds_ptrs = (
        dprev_states_ptr
        + pid_b * stride_ds_b
        + pid_c * stride_ds_c
        + pid_h * stride_ds_h
        + offs_m[:, None] * stride_ds_p
        + offs_n[None, :] * stride_ds_n
    )
    tl.store(ds_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(
    do_not_specialize=[
        "batch",
        "seqlen",
        "nchunks",
        "nheads",
        "dim",
        "stride_st_b",
        "stride_st_c",
        "stride_st_h",
        "stride_st_d",
        "stride_dA_b",
        "stride_dA_h",
        "stride_dA_c",
        "stride_dA_q",
        "stride_fin_b",
        "stride_fin_h",
        "stride_fin_d",
        "stride_seq_b",
        "stride_seq_l",
        "stride_ddA_b",
        "stride_ddA_h",
        "stride_ddA_c",
        "stride_ddA_k",
        "stride_init_b",
        "stride_init_h",
        "stride_init_d",
    ]
)
def _state_passing_bwd_kernel(
    dprev_states_ptr,
    prev_states_ptr,
    dA_cs_ptr,
    dfinal_ptr,
    seq_idx_ptr,
    dchunk_states_ptr,
    ddA_last_part_ptr,
    dinit_ptr,
    batch,
    seqlen,
    nchunks,
    nheads,
    dim,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_d,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_fin_b,
    stride_fin_h,
    stride_fin_d,
    stride_seq_b,
    stride_seq_l,
    stride_ddA_b,
    stride_ddA_h,
    stride_ddA_c,
    stride_ddA_k,
    stride_init_b,
    stride_init_h,
    stride_init_d,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_DFINAL: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)

    offs_d = pid_d * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_d = offs_d < dim

    if HAS_DFINAL:
        dstate = tl.load(
            dfinal_ptr + pid_b * stride_fin_b + pid_h * stride_fin_h + offs_d * stride_fin_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
    else:
        dstate = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    dp_base = dprev_states_ptr + pid_b * stride_st_b + pid_h * stride_st_h + offs_d * stride_st_d
    ps_base = prev_states_ptr + pid_b * stride_st_b + pid_h * stride_st_h + offs_d * stride_st_d
    dc_base = dchunk_states_ptr + pid_b * stride_st_b + pid_h * stride_st_h + offs_d * stride_st_d
    dA_base = dA_cs_ptr + pid_b * stride_dA_b + pid_h * stride_dA_h
    seq_base = seq_idx_ptr + pid_b * stride_seq_b
    ddA_base = ddA_last_part_ptr + pid_b * stride_ddA_b + pid_h * stride_ddA_h + pid_d * stride_ddA_k

    for rev_i in range(0, nchunks):
        c64 = tl.zeros((), dtype=tl.int64) + (nchunks - 1 - rev_i)
        chunk_start = c64 * CHUNK_SIZE
        chunk_last = tl.minimum(chunk_start + CHUNK_SIZE, seqlen) - 1
        last_q = chunk_last - chunk_start

        tl.store(dc_base + c64 * stride_st_c, dstate, mask=mask_d)

        dprev_from_out = tl.load(dp_base + c64 * stride_st_c, mask=mask_d, other=0.0)
        dA_cs_last = tl.load(dA_base + c64 * stride_dA_c + last_q * stride_dA_q)

        if HAS_SEQ_IDX:
            seq_start = tl.load(seq_base + chunk_start * stride_seq_l)
            seq_last = tl.load(seq_base + chunk_last * stride_seq_l)
            same_whole = seq_last == seq_start
            scale = tl.where(same_whole, tl.exp(tl.where(same_whole, dA_cs_last, 0.0)), 0.0)
            prev_s = tl.load(ps_base + c64 * stride_st_c, mask=mask_d & same_whole, other=0.0)
        else:
            scale = tl.exp(dA_cs_last)
            prev_s = tl.load(ps_base + c64 * stride_st_c, mask=mask_d, other=0.0)
        ddA_part = tl.sum(dstate * prev_s * scale, axis=0)
        dprev_total = dprev_from_out + scale * dstate

        tl.store(ddA_base + c64 * stride_ddA_c, ddA_part)

        if HAS_INITSTATES:
            tl.store(
                dinit_ptr + pid_b * stride_init_b + pid_h * stride_init_h + offs_d * stride_init_d,
                dprev_total.to(dinit_ptr.dtype.element_ty),
                mask=mask_d & (c64 == 0),
            )
        if HAS_SEQ_IDX:
            prev_idx = tl.maximum(chunk_start - 1, 0)
            seq_prev = tl.load(seq_base + prev_idx * stride_seq_l)
            dstate = tl.where(
                (c64 > 0) & (seq_start != seq_prev), tl.zeros((BLOCK_SIZE,), dtype=tl.float32), dprev_total
            )
        else:
            dstate = dprev_total


@triton.jit(
    do_not_specialize=[
        "batch",
        "seqlen",
        "nchunks",
        "ngroups",
        "headdim",
        "heads_per_group",
        "stride_do_b",
        "stride_do_l",
        "stride_do_h",
        "stride_do_p",
        "stride_x_b",
        "stride_x_l",
        "stride_x_h",
        "stride_x_p",
        "stride_cb_b",
        "stride_cb_c",
        "stride_cb_g",
        "stride_cb_m",
        "stride_cb_n",
        "stride_dt_b",
        "stride_dt_h",
        "stride_dt_c",
        "stride_dt_q",
        "stride_seq_b",
        "stride_seq_l",
        "stride_part_b",
        "stride_part_h",
        "stride_part_c",
        "stride_part_k",
        "stride_part_q",
    ]
)
def _chunk_scan_bwd_dcb_kernel(
    dout_ptr,
    x_ptr,
    CB_ptr,
    dt_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dCB_ptr,
    ddA_l_part_ptr,
    ddA_s_part_ptr,
    ddt_part_ptr,
    batch,
    seqlen,
    nchunks,
    ngroups,
    headdim,
    heads_per_group,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_seq_b,
    stride_seq_l,
    stride_part_b,
    stride_part_h,
    stride_part_c,
    stride_part_k,
    stride_part_q,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bg = tl.program_id(2).to(tl.int64)

    num_pid_n = tl.cdiv(CHUNK_SIZE, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    if pid_m * BLOCK_M + BLOCK_M - 1 < pid_n * BLOCK_N:
        return

    pid_b = pid_bg // ngroups
    pid_g = pid_bg % ngroups

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_lm = chunk_start + offs_m
    offs_ln = chunk_start + offs_n
    mask_m = offs_m < chunk_len
    mask_n = offs_n < chunk_len

    valid_mn = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] >= offs_n[None, :])
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + offs_lm * stride_seq_l, mask=mask_m, other=-1)
        seq_n = tl.load(seq_idx_ptr + pid_b * stride_seq_b + offs_ln * stride_seq_l, mask=mask_n, other=-1)
        valid_mn = valid_mn & (seq_m[:, None] == seq_n[None, :])

    cb_ptrs = (
        CB_ptr
        + pid_b * stride_cb_b
        + pid_c * stride_cb_c
        + pid_g * stride_cb_g
        + offs_m[:, None] * stride_cb_m
        + offs_n[None, :] * stride_cb_n
    )
    cb_tile = tl.load(cb_ptrs, mask=valid_mn, other=0.0)

    dCB_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    x_dtype = x_ptr.dtype.element_ty
    h_start = pid_g * heads_per_group

    for h_off in range(0, heads_per_group):
        h = h_start + h_off
        p_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for start_k in range(0, headdim, BLOCK_K):
            offs_k = start_k + tl.arange(0, BLOCK_K)
            mask_k = offs_k < headdim
            do_ptrs = (
                dout_ptr
                + pid_b * stride_do_b
                + offs_lm[:, None] * stride_do_l
                + h * stride_do_h
                + offs_k[None, :] * stride_do_p
            )
            x_ptrs = (
                x_ptr
                + pid_b * stride_x_b
                + offs_ln[None, :] * stride_x_l
                + h * stride_x_h
                + offs_k[:, None] * stride_x_p
            )
            do_tile = tl.load(do_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            x_tile = tl.load(x_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            if IS_FP32:
                p_acc += _dot_pair(do_tile, x_tile, True)
            else:
                p_acc += _dot_pair(do_tile.to(x_dtype), x_tile.to(x_dtype), False)

        dt_base = pid_b * stride_dt_b + h * stride_dt_h + pid_c * stride_dt_c
        dA_m = tl.load(dA_cs_ptr + dt_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)
        dA_n = tl.load(dA_cs_ptr + dt_base + offs_n * stride_dt_q, mask=mask_n, other=0.0)
        dt_n = tl.load(dt_ptr + dt_base + offs_n * stride_dt_q, mask=mask_n, other=0.0)

        decay = tl.where(valid_mn, tl.exp(tl.where(valid_mn, dA_m[:, None] - dA_n[None, :], 0.0)), 0.0)
        p_decay = p_acc * decay
        dCB_acc += p_decay * dt_n[None, :]

        p_cb_decay = p_decay * cb_tile
        dm = p_cb_decay * dt_n[None, :]

        part_base = pid_b * stride_part_b + h * stride_part_h + pid_c * stride_part_c
        tl.store(
            ddA_l_part_ptr + part_base + pid_n * stride_part_k + offs_m * stride_part_q,
            tl.sum(dm, axis=1),
            mask=mask_m,
        )
        tl.store(
            ddA_s_part_ptr + part_base + pid_m * stride_part_k + offs_n * stride_part_q,
            -tl.sum(dm, axis=0),
            mask=mask_n,
        )
        tl.store(
            ddt_part_ptr + part_base + pid_m * stride_part_k + offs_n * stride_part_q,
            tl.sum(p_cb_decay, axis=0),
            mask=mask_n,
        )

    dcb_ptrs = (
        dCB_ptr
        + pid_b * stride_cb_b
        + pid_c * stride_cb_c
        + pid_g * stride_cb_g
        + offs_m[:, None] * stride_cb_m
        + offs_n[None, :] * stride_cb_n
    )
    out_mask = (offs_m[:, None] < CHUNK_SIZE) & (offs_n[None, :] < CHUNK_SIZE)
    tl.store(dcb_ptrs, tl.where(valid_mn, dCB_acc, 0.0), mask=out_mask)


@triton.jit(
    do_not_specialize=[
        "batch",
        "seqlen",
        "nchunks",
        "ngroups",
        "headdim",
        "dstate",
        "heads_per_group",
        "stride_cb_b",
        "stride_cb_c",
        "stride_cb_g",
        "stride_cb_m",
        "stride_cb_n",
        "stride_B_b",
        "stride_B_l",
        "stride_B_g",
        "stride_B_n",
        "stride_C_b",
        "stride_C_l",
        "stride_C_g",
        "stride_C_n",
        "stride_do_b",
        "stride_do_l",
        "stride_do_h",
        "stride_do_p",
        "stride_st_b",
        "stride_st_c",
        "stride_st_h",
        "stride_st_p",
        "stride_st_n",
        "stride_dA_b",
        "stride_dA_h",
        "stride_dA_c",
        "stride_dA_q",
        "stride_seq_b",
        "stride_seq_l",
        "stride_part_b",
        "stride_part_h",
        "stride_part_c",
        "stride_part_k",
        "stride_part_q",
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
    ddA_off_part_ptr,
    batch,
    seqlen,
    nchunks,
    ngroups,
    headdim,
    dstate,
    heads_per_group,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_n,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_seq_b,
    stride_seq_l,
    stride_part_b,
    stride_part_h,
    stride_part_c,
    stride_part_k,
    stride_part_q,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bg = tl.program_id(2).to(tl.int64)

    pid_b = pid_bg // ngroups
    pid_g = pid_bg % ngroups

    num_pid_n = tl.cdiv(dstate, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_lm = chunk_start + offs_m
    mask_m = offs_m < chunk_len
    mask_n = offs_n < dstate

    c_dtype = C_ptr.dtype.element_ty

    # 1. Intra-chunk term: dC_diag = sum_{k <= m} dCB[m, k] @ B[k].
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_limit = tl.minimum((pid_m + 1) * BLOCK_M, CHUNK_SIZE)
    dcb_base = dCB_ptr + pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g

    for start_k in range(0, k_limit, BLOCK_K):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        offs_lk = chunk_start + offs_k
        mask_k = offs_k < chunk_len
        dcb_tile = tl.load(
            dcb_base + offs_m[:, None] * stride_cb_m + offs_k[None, :] * stride_cb_n,
            mask=mask_m[:, None] & mask_k[None, :] & (offs_m[:, None] >= offs_k[None, :]),
            other=0.0,
        )
        B_tile = tl.load(
            B_ptr
            + pid_b * stride_B_b
            + offs_lk[:, None] * stride_B_l
            + pid_g * stride_B_g
            + offs_n[None, :] * stride_B_n,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if IS_FP32:
            acc += _dot_pair(dcb_tile, B_tile, True)
        else:
            acc += _dot_pair(dcb_tile.to(c_dtype), B_tile.to(c_dtype), False)

    # 2. Off-diagonal term: sum_{h in g} exp(dA_cs_m) * (dout_h @ prev_states_h), plus ddA_off.
    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + chunk_start * stride_seq_l)
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + offs_lm * stride_seq_l, mask=mask_m, other=-1)
        valid_start = mask_m & (seq_m == seq_start)
    else:
        valid_start = mask_m

    C_tile = tl.load(
        C_ptr + pid_b * stride_C_b + offs_lm[:, None] * stride_C_l + pid_g * stride_C_g + offs_n[None, :] * stride_C_n,
        mask=valid_start[:, None] & mask_n[None, :],
        other=0.0,
    ).to(tl.float32)

    h_start = pid_g * heads_per_group
    for h_off in range(0, heads_per_group):
        h = h_start + h_off
        dc_h = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for start_p in range(0, headdim, BLOCK_P):
            offs_p = start_p + tl.arange(0, BLOCK_P)
            mask_p = offs_p < headdim
            do_tile = tl.load(
                dout_ptr
                + pid_b * stride_do_b
                + offs_lm[:, None] * stride_do_l
                + h * stride_do_h
                + offs_p[None, :] * stride_do_p,
                mask=valid_start[:, None] & mask_p[None, :],
                other=0.0,
            )
            st_tile = tl.load(
                prev_states_ptr
                + pid_b * stride_st_b
                + pid_c * stride_st_c
                + h * stride_st_h
                + offs_p[:, None] * stride_st_p
                + offs_n[None, :] * stride_st_n,
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
            if IS_FP32:
                dc_h += _dot_pair(do_tile, st_tile, True)
            else:
                dc_h += _dot_pair(do_tile.to(c_dtype), st_tile.to(c_dtype), False)

        dA_m = tl.load(
            dA_cs_ptr + pid_b * stride_dA_b + h * stride_dA_h + pid_c * stride_dA_c + offs_m * stride_dA_q,
            mask=valid_start,
            other=0.0,
        )
        scale_m = tl.where(valid_start, tl.exp(tl.where(valid_start, dA_m, 0.0)), 0.0)
        dc_h_scaled = dc_h * scale_m[:, None]
        acc += dc_h_scaled

        ddA_off = tl.sum(dc_h_scaled * C_tile, axis=1)
        tl.store(
            ddA_off_part_ptr
            + pid_b * stride_part_b
            + h * stride_part_h
            + pid_c * stride_part_c
            + pid_n * stride_part_k
            + offs_m * stride_part_q,
            ddA_off,
            mask=mask_m,
        )

    dC_ptrs = (
        dC_ptr + pid_b * stride_C_b + offs_lm[:, None] * stride_C_l + pid_g * stride_C_g + offs_n[None, :] * stride_C_n
    )
    tl.store(dC_ptrs, acc.to(dC_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(
    do_not_specialize=[
        "batch",
        "seqlen",
        "nchunks",
        "ngroups",
        "headdim",
        "dstate",
        "heads_per_group",
        "stride_cb_b",
        "stride_cb_c",
        "stride_cb_g",
        "stride_cb_m",
        "stride_cb_n",
        "stride_C_b",
        "stride_C_l",
        "stride_C_g",
        "stride_C_n",
        "stride_B_b",
        "stride_B_l",
        "stride_B_g",
        "stride_B_n",
        "stride_x_b",
        "stride_x_l",
        "stride_x_h",
        "stride_x_p",
        "stride_st_b",
        "stride_st_c",
        "stride_st_h",
        "stride_st_p",
        "stride_st_n",
        "stride_dt_b",
        "stride_dt_h",
        "stride_dt_c",
        "stride_dt_q",
        "stride_seq_b",
        "stride_seq_l",
        "stride_part_b",
        "stride_part_h",
        "stride_part_c",
        "stride_part_k",
        "stride_part_q",
        "stride_last_b",
        "stride_last_h",
        "stride_last_c",
        "stride_last_m",
        "stride_last_n",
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
    ddt_state_part_ptr,
    ddA_state_s_part_ptr,
    ddA_state_last_part_ptr,
    batch,
    seqlen,
    nchunks,
    ngroups,
    headdim,
    dstate,
    heads_per_group,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_n,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_seq_b,
    stride_seq_l,
    stride_part_b,
    stride_part_h,
    stride_part_c,
    stride_part_k,
    stride_part_q,
    stride_last_b,
    stride_last_h,
    stride_last_c,
    stride_last_m,
    stride_last_n,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bg = tl.program_id(2).to(tl.int64)

    pid_b = pid_bg // ngroups
    pid_g = pid_bg % ngroups

    num_pid_n = tl.cdiv(dstate, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    last_q = chunk_len - 1

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_lm = chunk_start + offs_m
    mask_m = offs_m < chunk_len
    mask_n = offs_n < dstate

    b_dtype = B_ptr.dtype.element_ty

    # 1. Intra-chunk term: dB_diag[s] = sum_{l >= s} dCB[l, s] @ C[l].
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    dcb_base = dCB_ptr + pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g

    for start_k in range(pid_m * BLOCK_M, CHUNK_SIZE, BLOCK_K):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        offs_lk = chunk_start + offs_k
        mask_k = offs_k < chunk_len
        # Transpose read: dCB[offs_k, offs_m] -> [BLOCK_M, BLOCK_K].
        dcb_t = tl.load(
            dcb_base + offs_k[None, :] * stride_cb_m + offs_m[:, None] * stride_cb_n,
            mask=mask_m[:, None] & mask_k[None, :] & (offs_k[None, :] >= offs_m[:, None]),
            other=0.0,
        )
        C_tile = tl.load(
            C_ptr
            + pid_b * stride_C_b
            + offs_lk[:, None] * stride_C_l
            + pid_g * stride_C_g
            + offs_n[None, :] * stride_C_n,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if IS_FP32:
            acc += _dot_pair(dcb_t, C_tile, True)
        else:
            acc += _dot_pair(dcb_t.to(b_dtype), C_tile.to(b_dtype), False)

    # 2. Chunk-state term: sum_{h in g} exp(dA_last - dA_m) * dt_m * (x_h @ dchunk_states_h).
    if HAS_SEQ_IDX:
        seq_last = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (chunk_start + last_q) * stride_seq_l)
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + offs_lm * stride_seq_l, mask=mask_m, other=-1)
        valid_last = mask_m & (seq_m == seq_last)
    else:
        valid_last = mask_m

    B_tile = tl.load(
        B_ptr + pid_b * stride_B_b + offs_lm[:, None] * stride_B_l + pid_g * stride_B_g + offs_n[None, :] * stride_B_n,
        mask=valid_last[:, None] & mask_n[None, :],
        other=0.0,
    ).to(tl.float32)

    h_start = pid_g * heads_per_group
    for h_off in range(0, heads_per_group):
        h = h_start + h_off
        db_h = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for start_p in range(0, headdim, BLOCK_P):
            offs_p = start_p + tl.arange(0, BLOCK_P)
            mask_p = offs_p < headdim
            x_tile = tl.load(
                x_ptr
                + pid_b * stride_x_b
                + offs_lm[:, None] * stride_x_l
                + h * stride_x_h
                + offs_p[None, :] * stride_x_p,
                mask=valid_last[:, None] & mask_p[None, :],
                other=0.0,
            )
            ds_tile = tl.load(
                dchunk_states_ptr
                + pid_b * stride_st_b
                + pid_c * stride_st_c
                + h * stride_st_h
                + offs_p[:, None] * stride_st_p
                + offs_n[None, :] * stride_st_n,
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
            if IS_FP32:
                db_h += _dot_pair(x_tile, ds_tile, True)
            else:
                db_h += _dot_pair(x_tile.to(b_dtype), ds_tile.to(b_dtype), False)

        dt_base = pid_b * stride_dt_b + h * stride_dt_h + pid_c * stride_dt_c
        dA_last = tl.load(dA_cs_ptr + dt_base + last_q * stride_dt_q)
        dA_m = tl.load(dA_cs_ptr + dt_base + offs_m * stride_dt_q, mask=valid_last, other=0.0)
        dt_m = tl.load(dt_ptr + dt_base + offs_m * stride_dt_q, mask=valid_last, other=0.0)

        decay_m = tl.where(valid_last, tl.exp(tl.where(valid_last, dA_last - dA_m, 0.0)), 0.0)
        acc += db_h * (decay_m * dt_m)[:, None]

        dot_b = tl.sum(db_h * B_tile, axis=1)
        ddt_s = decay_m * dot_b
        ddA_s = ddt_s * dt_m

        part_base = pid_b * stride_part_b + h * stride_part_h + pid_c * stride_part_c + pid_n * stride_part_k
        tl.store(ddt_state_part_ptr + part_base + offs_m * stride_part_q, ddt_s, mask=mask_m)
        tl.store(ddA_state_s_part_ptr + part_base + offs_m * stride_part_q, -ddA_s, mask=mask_m)
        tl.store(
            ddA_state_last_part_ptr
            + pid_b * stride_last_b
            + h * stride_last_h
            + pid_c * stride_last_c
            + pid_m * stride_last_m
            + pid_n * stride_last_n,
            tl.sum(ddA_s, axis=0),
        )

    dB_ptrs = (
        dB_ptr + pid_b * stride_B_b + offs_lm[:, None] * stride_B_l + pid_g * stride_B_g + offs_n[None, :] * stride_B_n
    )
    tl.store(dB_ptrs, acc.to(dB_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(
    do_not_specialize=[
        "batch",
        "seqlen",
        "nchunks",
        "nheads",
        "headdim",
        "dstate",
        "heads_per_group",
        "stride_cb_b",
        "stride_cb_c",
        "stride_cb_g",
        "stride_cb_m",
        "stride_cb_n",
        "stride_do_b",
        "stride_do_l",
        "stride_do_h",
        "stride_do_p",
        "stride_x_b",
        "stride_x_l",
        "stride_x_h",
        "stride_x_p",
        "stride_dt_b",
        "stride_dt_h",
        "stride_dt_c",
        "stride_dt_q",
        "stride_B_b",
        "stride_B_l",
        "stride_B_g",
        "stride_B_n",
        "stride_st_b",
        "stride_st_c",
        "stride_st_h",
        "stride_st_p",
        "stride_st_n",
        "stride_seq_b",
        "stride_seq_l",
        "stride_dx_b",
        "stride_dx_l",
        "stride_dx_h",
        "stride_dx_p",
        "stride_dD_b",
        "stride_dD_c",
        "stride_dD_m",
        "stride_dD_n",
        "stride_dD_h",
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
    batch,
    seqlen,
    nchunks,
    nheads,
    headdim,
    dstate,
    heads_per_group,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_n,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_dx_b,
    stride_dx_l,
    stride_dx_h,
    stride_dx_p,
    stride_dD_b,
    stride_dD_c,
    stride_dD_m,
    stride_dD_n,
    stride_dD_h,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_DSTATE: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_bh = tl.program_id(2).to(tl.int64)

    pid_b = pid_bh // nheads
    pid_h = pid_bh % nheads
    pid_g = pid_h // heads_per_group

    num_pid_n = tl.cdiv(headdim, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    last_q = chunk_len - 1

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_lm = chunk_start + offs_m
    mask_m = offs_m < chunk_len
    mask_n = offs_n < headdim

    dt_base = pid_b * stride_dt_b + pid_h * stride_dt_h + pid_c * stride_dt_c
    dA_cs_last = tl.load(dA_cs_ptr + dt_base + last_q * stride_dt_q)
    dA_cs_m = tl.load(dA_cs_ptr + dt_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)
    dt_m = tl.load(dt_ptr + dt_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)

    if HAS_SEQ_IDX:
        seq_last = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (chunk_start + last_q) * stride_seq_l)
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + offs_lm * stride_seq_l, mask=mask_m, other=-1)
        valid_last = mask_m & (seq_m == seq_last)
    else:
        valid_last = mask_m

    do_dtype = dout_ptr.dtype.element_ty

    # 1. Chunk-state term: exp(dA_last - dA_m) * (B[m] @ dchunk_states^T).
    acc_st = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_s in range(0, dstate, BLOCK_DSTATE):
        offs_s = start_s + tl.arange(0, BLOCK_DSTATE)
        mask_s = offs_s < dstate
        B_tile = tl.load(
            B_ptr
            + pid_b * stride_B_b
            + offs_lm[:, None] * stride_B_l
            + pid_g * stride_B_g
            + offs_s[None, :] * stride_B_n,
            mask=valid_last[:, None] & mask_s[None, :],
            other=0.0,
        )
        ds_tile = tl.load(
            dchunk_states_ptr
            + pid_b * stride_st_b
            + pid_c * stride_st_c
            + pid_h * stride_st_h
            + offs_n[None, :] * stride_st_p
            + offs_s[:, None] * stride_st_n,
            mask=mask_s[:, None] & mask_n[None, :],
            other=0.0,
        )
        if IS_FP32:
            acc_st += _dot_pair(B_tile, ds_tile, True)
        else:
            acc_st += _dot_pair(B_tile.to(do_dtype), ds_tile.to(do_dtype), False)

    decay_last = tl.where(valid_last, tl.exp(tl.where(valid_last, dA_cs_last - dA_cs_m, 0.0)), 0.0)
    acc = acc_st * decay_last[:, None]

    # 2. Intra-chunk term: sum_{l >= m, same_doc} CB[l, m] * exp(dA_l - dA_m) * dout[l].
    cb_base = CB_ptr + pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g

    for start_k in range(pid_m * BLOCK_M, CHUNK_SIZE, BLOCK_K):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        offs_lk = chunk_start + offs_k
        mask_k = offs_k < chunk_len

        valid_mk = mask_m[:, None] & mask_k[None, :] & (offs_k[None, :] >= offs_m[:, None])
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + offs_lk * stride_seq_l, mask=mask_k, other=-1)
            valid_mk = valid_mk & (seq_k[None, :] == seq_m[:, None])

        cb_t = tl.load(
            cb_base + offs_k[None, :] * stride_cb_m + offs_m[:, None] * stride_cb_n,
            mask=valid_mk,
            other=0.0,
        )
        dA_cs_k = tl.load(dA_cs_ptr + dt_base + offs_k * stride_dt_q, mask=mask_k, other=0.0)
        decay = tl.where(valid_mk, tl.exp(tl.where(valid_mk, dA_cs_k[None, :] - dA_cs_m[:, None], 0.0)), 0.0)
        scores = tl.where(valid_mk, cb_t * decay, 0.0)

        do_tile = tl.load(
            dout_ptr
            + pid_b * stride_do_b
            + offs_lk[:, None] * stride_do_l
            + pid_h * stride_do_h
            + offs_n[None, :] * stride_do_p,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if IS_FP32:
            acc += _dot_pair(scores, do_tile, True)
        else:
            acc += _dot_pair(scores.to(do_dtype), do_tile.to(do_dtype), False)

    acc = acc * dt_m[:, None]

    # 3. Skip connection: dx += D[h] * dout[m], dD[h] += sum(dout[m] * x[m]).
    if HAS_D:
        D_val = tl.load(D_ptr + pid_h).to(tl.float32)
        do_m = tl.load(
            dout_ptr
            + pid_b * stride_do_b
            + offs_lm[:, None] * stride_do_l
            + pid_h * stride_do_h
            + offs_n[None, :] * stride_do_p,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        x_m = tl.load(
            x_ptr
            + pid_b * stride_x_b
            + offs_lm[:, None] * stride_x_l
            + pid_h * stride_x_h
            + offs_n[None, :] * stride_x_p,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += D_val * do_m
        tl.store(
            dD_part_ptr
            + pid_b * stride_dD_b
            + pid_c * stride_dD_c
            + pid_m * stride_dD_m
            + pid_n * stride_dD_n
            + pid_h * stride_dD_h,
            tl.sum(do_m * x_m),
        )

    dx_ptrs = (
        dx_ptr
        + pid_b * stride_dx_b
        + offs_lm[:, None] * stride_dx_l
        + pid_h * stride_dx_h
        + offs_n[None, :] * stride_dx_p
    )
    tl.store(dx_ptrs, acc.to(dx_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(
    do_not_specialize=[
        "batch",
        "seqlen",
        "nchunks",
        "nheads",
        "dt_min",
        "dt_max",
        "stride_dt_b",
        "stride_dt_l",
        "stride_dt_h",
        "stride_cs_b",
        "stride_cs_h",
        "stride_cs_c",
        "stride_cs_q",
        "stride_last_b",
        "stride_last_h",
        "stride_last_c",
        "stride_seq_b",
        "stride_seq_l",
        "stride_red_b",
        "stride_red_c",
        "stride_red_h",
    ]
)
def _chunk_cumsum_bwd_kernel(
    ddA_cs_ptr,
    ddA_last_extra_ptr,
    ddt_ptr,
    dt_raw_ptr,
    dt_out_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    ddt_raw_ptr,
    dA_part_ptr,
    ddt_bias_part_ptr,
    batch,
    seqlen,
    nchunks,
    nheads,
    dt_min,
    dt_max,
    stride_dt_b,
    stride_dt_l,
    stride_dt_h,
    stride_cs_b,
    stride_cs_h,
    stride_cs_c,
    stride_cs_q,
    stride_last_b,
    stride_last_h,
    stride_last_c,
    stride_seq_b,
    stride_seq_l,
    stride_red_b,
    stride_red_c,
    stride_red_h,
    CHUNK_SIZE: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_h = tl.program_id(2).to(tl.int64)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_q = tl.arange(0, Q_PAD)
    chunk_start = pid_c * CHUNK_SIZE
    chunk_len = tl.minimum(CHUNK_SIZE, seqlen - chunk_start)
    last_q = chunk_len - 1
    offs_l = chunk_start + offs_q

    mask_h = offs_h < nheads
    mask_l = offs_q < chunk_len
    mask = mask_h[:, None] & mask_l[None, :]

    cs_ptrs = pid_b * stride_cs_b + offs_h[:, None] * stride_cs_h + pid_c * stride_cs_c + offs_q[None, :] * stride_cs_q
    ddA_cs = tl.load(ddA_cs_ptr + cs_ptrs, mask=mask, other=0.0)
    ddA_last = tl.load(
        ddA_last_extra_ptr + pid_b * stride_last_b + offs_h * stride_last_h + pid_c * stride_last_c,
        mask=mask_h,
        other=0.0,
    )
    ddA_cs = tl.where(offs_q[None, :] == last_q, ddA_cs + ddA_last[:, None], ddA_cs)
    ddA_cs = tl.where(mask, ddA_cs, 0.0)

    if HAS_SEQ_IDX:
        seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + offs_l * stride_seq_l, mask=mask_l, other=-1)
        segs = tl.broadcast_to(seq[None, :], (BLOCK_H, Q_PAD))
        ddA, _ = tl.associative_scan((ddA_cs, segs), axis=1, combine_fn=_seg_cumsum_combine, reverse=True)
    else:
        ddA = tl.cumsum(ddA_cs, axis=1, reverse=True)
    ddA = tl.where(mask, ddA, 0.0)

    dt_clamped = tl.load(dt_out_ptr + cs_ptrs, mask=mask, other=0.0)
    ddt_val = tl.load(ddt_ptr + cs_ptrs, mask=mask, other=0.0)
    A_val = tl.load(A_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)

    dA_part = tl.sum(ddA * dt_clamped, axis=1)
    ddt_total = tl.where(mask, ddt_val + ddA * A_val[:, None], 0.0)

    dt_raw_ptrs = dt_raw_ptr + pid_b * stride_dt_b + offs_l[None, :] * stride_dt_l + offs_h[:, None] * stride_dt_h
    dt_pre = tl.load(dt_raw_ptrs, mask=mask, other=0.0).to(tl.float32)
    if HAS_DT_BIAS:
        bias = tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        dt_pre = dt_pre + bias[:, None]
    dt_sp = tl.where(dt_pre <= 20.0, tl.log(1.0 + tl.exp(dt_pre)), dt_pre) if DT_SOFTPLUS else dt_pre

    in_range = (dt_sp >= dt_min) & (dt_sp <= dt_max)
    ddt_sp = tl.where(mask & in_range, ddt_total, 0.0)
    ddt_pre = ddt_sp * tl.sigmoid(dt_pre) if DT_SOFTPLUS else ddt_sp
    ddt_pre = tl.where(mask, ddt_pre, 0.0)

    ddt_raw_ptrs = ddt_raw_ptr + pid_b * stride_dt_b + offs_l[None, :] * stride_dt_l + offs_h[:, None] * stride_dt_h
    tl.store(ddt_raw_ptrs, ddt_pre.to(ddt_raw_ptr.dtype.element_ty), mask=mask)

    red_ptrs = pid_b * stride_red_b + pid_c * stride_red_c + offs_h * stride_red_h
    tl.store(dA_part_ptr + red_ptrs, dA_part, mask=mask_h)
    if HAS_DT_BIAS:
        tl.store(ddt_bias_part_ptr + red_ptrs, tl.sum(ddt_pre, axis=1), mask=mask_h)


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
):
    batch, seqlen, nheads, headdim = x.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    heads_per_group = nheads // ngroups
    nchunks = triton.cdiv(seqlen, chunk_size)
    device = x.device
    is_fp32 = x.dtype == torch.float32
    stages = 2 if is_fp32 else 3

    x = x.contiguous()
    dt_raw = dt_raw.contiguous()
    A_fp32 = A.contiguous().float()
    B = B.contiguous()
    C = C.contiguous()
    D_fp32 = D.contiguous().float() if D is not None else None
    dt_bias_fp32 = dt_bias.contiguous().float() if dt_bias is not None else None
    init_c = initial_states.contiguous() if initial_states is not None else None
    seq_c = seq_idx.to(device=device, dtype=torch.int32).contiguous() if seq_idx is not None else None

    has_seq = seq_c is not None
    seq_arg = seq_c if has_seq else x
    seq_sb, seq_sl = (seq_c.stride(0), seq_c.stride(1)) if has_seq else (0, 0)

    # Stage 1: dt + dA_cumsum
    dt_out = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float32)
    dA_cs = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float32)
    q_pad = triton.next_power_of_2(chunk_size)
    block_h = min(8, triton.next_power_of_2(nheads))
    _chunk_cumsum_fwd_kernel[(batch, nchunks, triton.cdiv(nheads, block_h))](
        dt_raw,
        A_fp32,
        dt_bias_fp32 if dt_bias_fp32 is not None else A_fp32,
        seq_arg,
        dt_out,
        dA_cs,
        batch,
        seqlen,
        nchunks,
        nheads,
        float(dt_limit[0]),
        float(dt_limit[1]),
        dt_raw.stride(0),
        dt_raw.stride(1),
        dt_raw.stride(2),
        seq_sb,
        seq_sl,
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        CHUNK_SIZE=chunk_size,
        Q_PAD=q_pad,
        BLOCK_H=block_h,
        HAS_DT_BIAS=dt_bias_fp32 is not None,
        DT_SOFTPLUS=dt_softplus,
        HAS_SEQ_IDX=has_seq,
        num_warps=4,
    )

    # Stage 2: intra-chunk final states
    chunk_states = torch.empty((batch, nchunks, nheads, headdim, dstate), device=device, dtype=torch.float32)
    bm2, bn2, bk2 = _tile_dim(headdim), _tile_dim(dstate), _tile_dim(chunk_size)
    grid2 = (triton.cdiv(headdim, bm2) * triton.cdiv(dstate, bn2), nchunks, batch * nheads)
    _chunk_state_fwd_kernel[grid2](
        x,
        B,
        dt_out,
        dA_cs,
        seq_arg,
        chunk_states,
        batch,
        seqlen,
        nchunks,
        nheads,
        headdim,
        dstate,
        heads_per_group,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        B.stride(3),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        seq_sb,
        seq_sl,
        chunk_states.stride(0),
        chunk_states.stride(1),
        chunk_states.stride(2),
        chunk_states.stride(3),
        chunk_states.stride(4),
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm2,
        BLOCK_N=bn2,
        BLOCK_K=bk2,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )

    # Stage 3: inter-chunk state passing
    dim = headdim * dstate
    prev_states = torch.empty_like(chunk_states)
    final_states = torch.empty((batch, nheads, headdim, dstate), device=device, dtype=torch.float32)
    block_d = min(128, triton.next_power_of_2(dim))
    cs_flat = chunk_states.view(batch, nchunks, nheads, dim)
    ps_flat = prev_states.view(batch, nchunks, nheads, dim)
    fin_flat = final_states.view(batch, nheads, dim)
    init_flat = init_c.view(batch, nheads, dim) if init_c is not None else fin_flat
    _state_passing_fwd_kernel[(batch, nheads, triton.cdiv(dim, block_d))](
        cs_flat,
        dA_cs,
        init_flat,
        seq_arg,
        ps_flat,
        fin_flat,
        batch,
        seqlen,
        nchunks,
        nheads,
        dim,
        cs_flat.stride(0),
        cs_flat.stride(1),
        cs_flat.stride(2),
        cs_flat.stride(3),
        dA_cs.stride(0),
        dA_cs.stride(1),
        dA_cs.stride(2),
        dA_cs.stride(3),
        init_flat.stride(0),
        init_flat.stride(1),
        init_flat.stride(2),
        seq_sb,
        seq_sl,
        ps_flat.stride(0),
        ps_flat.stride(1),
        ps_flat.stride(2),
        ps_flat.stride(3),
        fin_flat.stride(0),
        fin_flat.stride(1),
        fin_flat.stride(2),
        CHUNK_SIZE=chunk_size,
        BLOCK_SIZE=block_d,
        HAS_INITSTATES=init_c is not None,
        HAS_SEQ_IDX=has_seq,
        num_warps=4,
    )
    del chunk_states, cs_flat, ps_flat, fin_flat, init_flat

    # Stage 4: grouped CB = C @ B^T (lower-triangular blocks only)
    CB = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=device, dtype=torch.float32)
    bm4, bn4, bk4 = _tile_dim(chunk_size), _tile_dim(chunk_size), _tile_dim(dstate)
    grid4 = (triton.cdiv(chunk_size, bm4) * triton.cdiv(chunk_size, bn4), nchunks, batch * ngroups)
    _bmm_chunk_fwd_kernel[grid4](
        C,
        B,
        CB,
        batch,
        seqlen,
        nchunks,
        ngroups,
        dstate,
        C.stride(0),
        C.stride(1),
        C.stride(2),
        C.stride(3),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        B.stride(3),
        CB.stride(0),
        CB.stride(1),
        CB.stride(2),
        CB.stride(3),
        CB.stride(4),
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm4,
        BLOCK_N=bn4,
        BLOCK_K=bk4,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )

    # Stage 5: fused intra-chunk + off-diagonal + skip scan output
    out = torch.empty_like(x)
    bm5, bn5 = _tile_dim(chunk_size), _tile_dim(headdim)
    bk5, bds5 = _tile_dim(chunk_size), _tile_dim(dstate)
    grid5 = (triton.cdiv(chunk_size, bm5) * triton.cdiv(headdim, bn5), nchunks, batch * nheads)
    _chunk_scan_fwd_kernel[grid5](
        CB,
        x,
        dt_out,
        dA_cs,
        C,
        prev_states,
        D_fp32 if D_fp32 is not None else A_fp32,
        seq_arg,
        out,
        batch,
        seqlen,
        nchunks,
        nheads,
        headdim,
        dstate,
        heads_per_group,
        CB.stride(0),
        CB.stride(1),
        CB.stride(2),
        CB.stride(3),
        CB.stride(4),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        C.stride(0),
        C.stride(1),
        C.stride(2),
        C.stride(3),
        prev_states.stride(0),
        prev_states.stride(1),
        prev_states.stride(2),
        prev_states.stride(3),
        prev_states.stride(4),
        seq_sb,
        seq_sl,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm5,
        BLOCK_N=bn5,
        BLOCK_K=bk5,
        BLOCK_DSTATE=bds5,
        HAS_D=D_fp32 is not None,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )
    return out, final_states, (x, dt_raw, A_fp32, B, C, D_fp32, dt_bias_fp32, seq_c, dt_out, dA_cs, prev_states, CB)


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
):
    x, dt_raw, A_fp32, B, C, D_fp32, dt_bias_fp32, seq_c, dt_out, dA_cs, prev_states, CB = saved
    assert x is not None and dt_raw is not None and A_fp32 is not None and B is not None and C is not None
    assert dt_out is not None and dA_cs is not None and prev_states is not None and CB is not None

    batch, seqlen, nheads, headdim = x.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    heads_per_group = nheads // ngroups
    nchunks = triton.cdiv(seqlen, chunk_size)
    device = x.device
    is_fp32 = x.dtype == torch.float32
    stages = 2 if is_fp32 else 3

    dout = dout.to(x.dtype).contiguous()
    dfin_c = dfinal_states.contiguous() if dfinal_states is not None else None
    has_seq = seq_c is not None
    seq_arg = seq_c if has_seq else x
    seq_sb, seq_sl = (seq_c.stride(0), seq_c.stride(1)) if has_seq else (0, 0)

    # B1: dprev_states from off-diagonal output
    dprev_states = torch.empty_like(prev_states)
    bm1, bn1, bk1 = _tile_dim(headdim), _tile_dim(dstate), _tile_dim(chunk_size)
    grid1 = (triton.cdiv(headdim, bm1) * triton.cdiv(dstate, bn1), nchunks, batch * nheads)
    _chunk_scan_bwd_dstates_kernel[grid1](
        dout,
        C,
        dA_cs,
        seq_arg,
        dprev_states,
        batch,
        seqlen,
        nchunks,
        nheads,
        headdim,
        dstate,
        heads_per_group,
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dout.stride(3),
        C.stride(0),
        C.stride(1),
        C.stride(2),
        C.stride(3),
        dA_cs.stride(0),
        dA_cs.stride(1),
        dA_cs.stride(2),
        dA_cs.stride(3),
        seq_sb,
        seq_sl,
        dprev_states.stride(0),
        dprev_states.stride(1),
        dprev_states.stride(2),
        dprev_states.stride(3),
        dprev_states.stride(4),
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm1,
        BLOCK_N=bn1,
        BLOCK_K=bk1,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )

    # B2: reverse inter-chunk state passing -> dchunk_states, ddA_passing_last, dinitial_states
    dim = headdim * dstate
    block_d = min(128, triton.next_power_of_2(dim))
    n_blocks_d = triton.cdiv(dim, block_d)
    dchunk_states = torch.empty_like(prev_states)
    ddA_pass_part = torch.empty((batch, nheads, nchunks, n_blocks_d), device=device, dtype=torch.float32)
    dinit = (
        torch.empty((batch, nheads, headdim, dstate), device=device, dtype=init_dtype)
        if has_init and init_dtype is not None
        else None
    )
    dp_flat = dprev_states.view(batch, nchunks, nheads, dim)
    ps_flat = prev_states.view(batch, nchunks, nheads, dim)
    dc_flat = dchunk_states.view(batch, nchunks, nheads, dim)
    dfin_flat = dfin_c.view(batch, nheads, dim) if dfin_c is not None else ddA_pass_part
    dinit_flat = dinit.view(batch, nheads, dim) if dinit is not None else ddA_pass_part
    dfin_s = (dfin_flat.stride(0), dfin_flat.stride(1), dfin_flat.stride(2)) if dfin_c is not None else (0, 0, 0)
    dinit_s = (dinit_flat.stride(0), dinit_flat.stride(1), dinit_flat.stride(2)) if dinit is not None else (0, 0, 0)
    _state_passing_bwd_kernel[(batch, nheads, n_blocks_d)](
        dp_flat,
        ps_flat,
        dA_cs,
        dfin_flat,
        seq_arg,
        dc_flat,
        ddA_pass_part,
        dinit_flat,
        batch,
        seqlen,
        nchunks,
        nheads,
        dim,
        dp_flat.stride(0),
        dp_flat.stride(1),
        dp_flat.stride(2),
        dp_flat.stride(3),
        dA_cs.stride(0),
        dA_cs.stride(1),
        dA_cs.stride(2),
        dA_cs.stride(3),
        dfin_s[0],
        dfin_s[1],
        dfin_s[2],
        seq_sb,
        seq_sl,
        ddA_pass_part.stride(0),
        ddA_pass_part.stride(1),
        ddA_pass_part.stride(2),
        ddA_pass_part.stride(3),
        dinit_s[0],
        dinit_s[1],
        dinit_s[2],
        CHUNK_SIZE=chunk_size,
        BLOCK_SIZE=block_d,
        HAS_DFINAL=dfin_c is not None,
        HAS_INITSTATES=dinit is not None,
        HAS_SEQ_IDX=has_seq,
        num_warps=4,
    )
    ddA_last_extra = ddA_pass_part.sum(dim=-1)
    del dprev_states, dp_flat, ps_flat, dfin_flat, dinit_flat, ddA_pass_part

    # B3: dCB + diagonal ddA_l, ddA_s, ddt_diag
    bm3, bn3, bk3 = _tile_dim(chunk_size), _tile_dim(chunk_size), _tile_dim(headdim)
    n_bm3, n_bn3 = triton.cdiv(chunk_size, bm3), triton.cdiv(chunk_size, bn3)
    assert n_bm3 == n_bn3
    dCB = torch.empty_like(CB)
    ddA_l_part = torch.zeros((batch, nheads, nchunks, n_bn3, chunk_size), device=device, dtype=torch.float32)
    ddA_s_part = torch.zeros((batch, nheads, nchunks, n_bm3, chunk_size), device=device, dtype=torch.float32)
    ddt_diag_part = torch.zeros((batch, nheads, nchunks, n_bm3, chunk_size), device=device, dtype=torch.float32)
    _chunk_scan_bwd_dcb_kernel[(n_bm3 * n_bn3, nchunks, batch * ngroups)](
        dout,
        x,
        CB,
        dt_out,
        dA_cs,
        seq_arg,
        dCB,
        ddA_l_part,
        ddA_s_part,
        ddt_diag_part,
        batch,
        seqlen,
        nchunks,
        ngroups,
        headdim,
        heads_per_group,
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dout.stride(3),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        CB.stride(0),
        CB.stride(1),
        CB.stride(2),
        CB.stride(3),
        CB.stride(4),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        seq_sb,
        seq_sl,
        ddA_l_part.stride(0),
        ddA_l_part.stride(1),
        ddA_l_part.stride(2),
        ddA_l_part.stride(3),
        ddA_l_part.stride(4),
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm3,
        BLOCK_N=bn3,
        BLOCK_K=bk3,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )
    ddA_cs_total = ddA_l_part.sum(dim=3) + ddA_s_part.sum(dim=3)
    ddt_total = ddt_diag_part.sum(dim=3)
    del ddA_l_part, ddA_s_part, ddt_diag_part

    # B4a: dC + off-diagonal ddA_off
    bm4, bn4 = _tile_dim(chunk_size), _tile_dim(dstate)
    bk4, bp4 = _tile_dim(chunk_size), _tile_dim(headdim)
    n_bm4, n_bn4 = triton.cdiv(chunk_size, bm4), triton.cdiv(dstate, bn4)
    dC = torch.empty_like(C)
    ddA_off_part = torch.zeros((batch, nheads, nchunks, n_bn4, chunk_size), device=device, dtype=torch.float32)
    _chunk_scan_bwd_dc_kernel[(n_bm4 * n_bn4, nchunks, batch * ngroups)](
        dCB,
        B,
        C,
        dout,
        prev_states,
        dA_cs,
        seq_arg,
        dC,
        ddA_off_part,
        batch,
        seqlen,
        nchunks,
        ngroups,
        headdim,
        dstate,
        heads_per_group,
        dCB.stride(0),
        dCB.stride(1),
        dCB.stride(2),
        dCB.stride(3),
        dCB.stride(4),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        B.stride(3),
        C.stride(0),
        C.stride(1),
        C.stride(2),
        C.stride(3),
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dout.stride(3),
        prev_states.stride(0),
        prev_states.stride(1),
        prev_states.stride(2),
        prev_states.stride(3),
        prev_states.stride(4),
        dA_cs.stride(0),
        dA_cs.stride(1),
        dA_cs.stride(2),
        dA_cs.stride(3),
        seq_sb,
        seq_sl,
        ddA_off_part.stride(0),
        ddA_off_part.stride(1),
        ddA_off_part.stride(2),
        ddA_off_part.stride(3),
        ddA_off_part.stride(4),
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm4,
        BLOCK_N=bn4,
        BLOCK_K=bk4,
        BLOCK_P=bp4,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )
    ddA_cs_total = ddA_cs_total + ddA_off_part.sum(dim=3)
    del ddA_off_part

    # B4b: dB + chunk-state ddt_state, ddA_state_s, ddA_state_last
    dB = torch.empty_like(B)
    ddt_state_part = torch.zeros((batch, nheads, nchunks, n_bn4, chunk_size), device=device, dtype=torch.float32)
    ddA_state_s_part = torch.zeros((batch, nheads, nchunks, n_bn4, chunk_size), device=device, dtype=torch.float32)
    ddA_state_last_part = torch.zeros((batch, nheads, nchunks, n_bm4, n_bn4), device=device, dtype=torch.float32)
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
        ddt_state_part,
        ddA_state_s_part,
        ddA_state_last_part,
        batch,
        seqlen,
        nchunks,
        ngroups,
        headdim,
        dstate,
        heads_per_group,
        dCB.stride(0),
        dCB.stride(1),
        dCB.stride(2),
        dCB.stride(3),
        dCB.stride(4),
        C.stride(0),
        C.stride(1),
        C.stride(2),
        C.stride(3),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        B.stride(3),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        dchunk_states.stride(0),
        dchunk_states.stride(1),
        dchunk_states.stride(2),
        dchunk_states.stride(3),
        dchunk_states.stride(4),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        seq_sb,
        seq_sl,
        ddt_state_part.stride(0),
        ddt_state_part.stride(1),
        ddt_state_part.stride(2),
        ddt_state_part.stride(3),
        ddt_state_part.stride(4),
        ddA_state_last_part.stride(0),
        ddA_state_last_part.stride(1),
        ddA_state_last_part.stride(2),
        ddA_state_last_part.stride(3),
        ddA_state_last_part.stride(4),
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm4,
        BLOCK_N=bn4,
        BLOCK_K=bk4,
        BLOCK_P=bp4,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )
    ddA_cs_total = (ddA_cs_total + ddA_state_s_part.sum(dim=3)).contiguous()
    ddA_last_extra = (ddA_last_extra + ddA_state_last_part.sum(dim=(3, 4))).contiguous()
    ddt_total = (ddt_total + ddt_state_part.sum(dim=3)).contiguous()
    del dCB, ddt_state_part, ddA_state_s_part, ddA_state_last_part

    # Backward stage 5: compute input gradient dx and skip gradient dD.
    bm5, bn5 = _tile_dim(chunk_size), _tile_dim(headdim)
    bk5, bds5 = _tile_dim(chunk_size), _tile_dim(dstate)
    n_bm5, n_bn5 = triton.cdiv(chunk_size, bm5), triton.cdiv(headdim, bn5)
    dx = torch.empty_like(x)
    has_D = D_fp32 is not None
    dD_part = (
        torch.zeros((batch, nchunks, n_bm5, n_bn5, nheads), device=device, dtype=torch.float32) if has_D else A_fp32
    )
    dD_s = (
        (dD_part.stride(0), dD_part.stride(1), dD_part.stride(2), dD_part.stride(3), dD_part.stride(4))
        if has_D
        else (0, 0, 0, 0, 0)
    )
    _chunk_scan_bwd_dx_kernel[(n_bm5 * n_bn5, nchunks, batch * nheads)](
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
        batch,
        seqlen,
        nchunks,
        nheads,
        headdim,
        dstate,
        heads_per_group,
        CB.stride(0),
        CB.stride(1),
        CB.stride(2),
        CB.stride(3),
        CB.stride(4),
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dout.stride(3),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        dt_out.stride(0),
        dt_out.stride(1),
        dt_out.stride(2),
        dt_out.stride(3),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        B.stride(3),
        dchunk_states.stride(0),
        dchunk_states.stride(1),
        dchunk_states.stride(2),
        dchunk_states.stride(3),
        dchunk_states.stride(4),
        seq_sb,
        seq_sl,
        dx.stride(0),
        dx.stride(1),
        dx.stride(2),
        dx.stride(3),
        dD_s[0],
        dD_s[1],
        dD_s[2],
        dD_s[3],
        dD_s[4],
        CHUNK_SIZE=chunk_size,
        BLOCK_M=bm5,
        BLOCK_N=bn5,
        BLOCK_K=bk5,
        BLOCK_DSTATE=bds5,
        HAS_D=has_D,
        HAS_SEQ_IDX=has_seq,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=stages,
    )
    dD = dD_part.sum(dim=(0, 1, 2, 3)).to(D_dtype) if has_D and D_dtype is not None else None
    del dchunk_states, dc_flat, dD_part

    # B6: reverse cumsum -> ddt_raw, dA, ddt_bias
    ddt_raw = torch.empty_like(dt_raw)
    dA_part = torch.empty((batch, nchunks, nheads), device=device, dtype=torch.float32)
    has_bias = dt_bias_fp32 is not None
    ddt_bias_part = torch.empty((batch, nchunks, nheads), device=device, dtype=torch.float32) if has_bias else dA_part
    q_pad = triton.next_power_of_2(chunk_size)
    block_h = min(8, triton.next_power_of_2(nheads))
    _chunk_cumsum_bwd_kernel[(batch, nchunks, triton.cdiv(nheads, block_h))](
        ddA_cs_total,
        ddA_last_extra,
        ddt_total,
        dt_raw,
        dt_out,
        A_fp32,
        dt_bias_fp32 if has_bias else A_fp32,
        seq_arg,
        ddt_raw,
        dA_part,
        ddt_bias_part,
        batch,
        seqlen,
        nchunks,
        nheads,
        float(dt_limit[0]),
        float(dt_limit[1]),
        dt_raw.stride(0),
        dt_raw.stride(1),
        dt_raw.stride(2),
        ddA_cs_total.stride(0),
        ddA_cs_total.stride(1),
        ddA_cs_total.stride(2),
        ddA_cs_total.stride(3),
        ddA_last_extra.stride(0),
        ddA_last_extra.stride(1),
        ddA_last_extra.stride(2),
        seq_sb,
        seq_sl,
        dA_part.stride(0),
        dA_part.stride(1),
        dA_part.stride(2),
        CHUNK_SIZE=chunk_size,
        Q_PAD=q_pad,
        BLOCK_H=block_h,
        HAS_DT_BIAS=has_bias,
        DT_SOFTPLUS=dt_softplus,
        HAS_SEQ_IDX=has_seq,
        num_warps=4,
    )
    dA = dA_part.sum(dim=(0, 1)).to(A_dtype)
    ddt_bias = ddt_bias_part.sum(dim=(0, 1)).to(dt_bias_dtype) if has_bias and dt_bias_dtype is not None else None
    return dx, ddt_raw, dA, dB, dC, dD, ddt_bias, dinit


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
