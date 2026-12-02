"""Fused Triton FlashAttention for Inkling 2 with relative position bias, online sinks, and atomic-free backward.

Reads strided ``[B, H, L, D]`` Q/K/V directly (zero QKV transpose copies), fuses per-query sink logits into online
softmax, skips bias loads/stores beyond ``rel_extent``, and writes ``d_position_bias`` via coalesced stores with zero
atomics."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_RCP_LN2 = tl.constexpr(1.4426950408889634)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_HEAD_DIM = 256


def uses_fused_inkling2_attention() -> bool:
    return env_flag("HALO_INKLING2_TRITON_ATTN", default=True)


def supports_fused_inkling2_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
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
    return 0 < head_dim <= _MAX_HEAD_DIM and heads > 0 and kv_heads > 0 and heads % kv_heads == 0 and extent > 0


def _resolve_fwd_config(dtype: torch.dtype, head_dim_padded: int) -> tuple[int, int, int, int]:
    """Forward tile sizes kept <= 112 KiB shared memory per CTA so SM90 and SM100 both sustain 2 CTAs/SM."""
    if dtype == torch.float32 and head_dim_padded > 128:
        return 32, 32, 4, 1
    if dtype == torch.float32 or head_dim_padded > 128:
        return 32, 32, 4, 2
    return 128, 64, 8, 2


def _resolve_bwd_dq_config(dtype: torch.dtype, head_dim_padded: int) -> tuple[int, int, int, int]:
    if dtype == torch.float32 and head_dim_padded > 128:
        return 32, 32, 4, 1
    if dtype == torch.float32 or head_dim_padded > 128:
        return 32, 32, 4, 2
    return 64, 64, 4, 2


def _resolve_bwd_dkv_config(dtype: torch.dtype, head_dim_padded: int) -> tuple[int, int, int, int]:
    """8 warps on bf16/fp16 D<=128 halves per-thread register pressure for dual dK/dV accumulators."""
    if dtype == torch.float32 and head_dim_padded > 128:
        return 32, 32, 4, 1
    if dtype == torch.float32 or head_dim_padded > 128:
        return 32, 32, 4, 2
    return 64, 64, 8, 2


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
    ]
)
def _inkling2_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    sinks_ptr,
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
    stride_ob,
    stride_oh,
    stride_ol,
    HAS_PAD_MASK: tl.constexpr,
    EVEN_D: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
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
    q_in = offs_m < seq_len
    d_in = offs_d < head_dim

    q_ptrs = q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None].to(tl.int64) * stride_ql + offs_d[None, :]
    if EVEN_D:
        q = tl.load(q_ptrs, mask=q_in[:, None], other=0.0)
    else:
        q = tl.load(q_ptrs, mask=q_in[:, None] & d_in[None, :], other=0.0)

    first_base = first_ptr + b * seq_len
    first_q = tl.load(first_base + offs_m, mask=q_in, other=seq_len)
    sink_ptrs = sinks_ptr + b * stride_sb + h * stride_sh + offs_m.to(tl.int64) * stride_sq
    sink_log2 = tl.load(sink_ptrs, mask=q_in, other=0.0).to(tl.float32) * _RCP_LN2

    # Virtual sink column (logit=sink, value=0) initializes online softmax cleanly even for all-masked queries.
    m_i = sink_log2
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM_PADDED], dtype=tl.float32)

    k_first = tl.load(first_base + q0)
    k_start = (k_first // BLOCK_N) * BLOCK_N
    k_end = tl.minimum(q0 + BLOCK_M, seq_len)
    far_end = tl.minimum(q0 - extent - BLOCK_N + 2, k_end)

    k_base = k_ptr + b * stride_kb + kv_h * stride_kh
    v_base = v_ptr + b * stride_vb + kv_h * stride_vh
    bias_base = bias_ptr + b * stride_bb + h * stride_bh
    if HAS_PAD_MASK:
        valid_base = valid_ptr + b * seq_len
    scale_log2 = scaling * _RCP_LN2

    # Far keys: q - k >= extent and strictly causal (k < q), so no position bias is read.
    k0 = k_start
    while k0 < far_end:
        offs_n = k0 + tl.arange(0, BLOCK_N)
        k_in = offs_n < seq_len
        k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
        v_off = offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :]
        if EVEN_D:
            k = tl.load(k_base + k_off, mask=k_in[:, None], other=0.0)
            v = tl.load(v_base + v_off, mask=k_in[:, None], other=0.0)
        else:
            k = tl.load(k_base + k_off, mask=k_in[:, None] & d_in[None, :], other=0.0)
            v = tl.load(v_base + v_off, mask=k_in[:, None] & d_in[None, :], other=0.0)

        qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
        valid_pair = q_in[:, None] & k_in[None, :] & (offs_n[None, :] >= first_q[:, None])
        if HAS_PAD_MASK:
            valid_k = tl.load(valid_base + offs_n, mask=k_in, other=0) > 0
            valid_pair = valid_pair & valid_k[None, :]

        s_log2 = tl.where(valid_pair, qk * scale_log2, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(s_log2, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(s_log2 - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=INPUT_PRECISION)
        m_i = m_ij
        k0 += BLOCK_N

    # Near keys: overlap 0 <= q - k < extent and/or causal diagonal.
    offs_j = tl.arange(0, BLOCK_N)
    while k0 < k_end:
        offs_n = k0 + offs_j
        k_in = offs_n < seq_len
        k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
        v_off = offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :]
        if EVEN_D:
            k = tl.load(k_base + k_off, mask=k_in[:, None], other=0.0)
            v = tl.load(v_base + v_off, mask=k_in[:, None], other=0.0)
        else:
            k = tl.load(k_base + k_off, mask=k_in[:, None] & d_in[None, :], other=0.0)
            v = tl.load(v_base + v_off, mask=k_in[:, None] & d_in[None, :], other=0.0)

        qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
        dist = offs_m[:, None] - offs_n[None, :]
        valid_pair = q_in[:, None] & k_in[None, :] & (dist >= 0) & (offs_n[None, :] >= first_q[:, None])
        if HAS_PAD_MASK:
            valid_k = tl.load(valid_base + offs_n, mask=k_in, other=0) > 0
            valid_pair = valid_pair & valid_k[None, :]

        # Read position_bias along ascending distance (+1 stride) for coalesced loads, then flip in registers.
        d_inc = offs_m[:, None] - (k0 + BLOCK_N - 1) + offs_j[None, :]
        bias_inc_mask = q_in[:, None] & (d_inc >= 0) & (d_inc < extent)
        bias_ptrs = bias_base + offs_m[:, None].to(tl.int64) * stride_bq + d_inc.to(tl.int64)
        bias_inc = tl.load(bias_ptrs, mask=bias_inc_mask, other=0.0, eviction_policy="evict_first")
        bias = tl.flip(bias_inc, dim=1).to(tl.float32)

        s_log2 = tl.where(valid_pair, (qk * scaling + bias) * _RCP_LN2, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(s_log2, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(s_log2 - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=INPUT_PRECISION)
        m_i = m_ij
        k0 += BLOCK_N

    out = acc / l_i[:, None]
    lse_log2 = m_i + tl.math.log2(l_i)

    o_ptrs = out_ptr + b * stride_ob + h * stride_oh + offs_m[:, None].to(tl.int64) * stride_ol + offs_d[None, :]
    if EVEN_D:
        tl.store(o_ptrs, out.to(out_ptr.dtype.element_ty), mask=q_in[:, None])
    else:
        tl.store(o_ptrs, out.to(out_ptr.dtype.element_ty), mask=q_in[:, None] & d_in[None, :])
    lse_ptrs = lse_ptr + (b * heads + h) * seq_len + offs_m
    tl.store(lse_ptrs, lse_log2, mask=q_in)


@triton.jit(
    do_not_specialize=[
        "heads",
        "seq_len",
        "head_dim",
        "stride_sb",
        "stride_sh",
        "stride_sq",
    ]
)
def _inkling2_attn_bwd_preprocess_kernel(
    out_ptr,
    do_ptr,
    lse_ptr,
    sinks_ptr,
    delta_ptr,
    dsink_ptr,
    heads,
    seq_len,
    head_dim,
    stride_ob,
    stride_oh,
    stride_ol,
    stride_dob,
    stride_doh,
    stride_dol,
    stride_sb,
    stride_sh,
    stride_sq,
    COMPUTE_DSINK: tl.constexpr,
    EVEN_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
):
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1)
    h = pid_bh % heads
    b = pid_bh // heads

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM_PADDED)
    q_in = offs_m < seq_len
    d_in = offs_d < head_dim

    o_ptrs = out_ptr + b * stride_ob + h * stride_oh + offs_m[:, None].to(tl.int64) * stride_ol + offs_d[None, :]
    do_ptrs = do_ptr + b * stride_dob + h * stride_doh + offs_m[:, None].to(tl.int64) * stride_dol + offs_d[None, :]
    if EVEN_D:
        o = tl.load(o_ptrs, mask=q_in[:, None], other=0.0).to(tl.float32)
        do = tl.load(do_ptrs, mask=q_in[:, None], other=0.0).to(tl.float32)
    else:
        o = tl.load(o_ptrs, mask=q_in[:, None] & d_in[None, :], other=0.0).to(tl.float32)
        do = tl.load(do_ptrs, mask=q_in[:, None] & d_in[None, :], other=0.0).to(tl.float32)

    delta = tl.sum(do * o, axis=1)
    scalar_off = (b * heads + h) * seq_len + offs_m
    tl.store(delta_ptr + scalar_off, delta, mask=q_in)

    if COMPUTE_DSINK:
        lse_log2 = tl.load(lse_ptr + scalar_off, mask=q_in, other=0.0)
        sink_ptrs = sinks_ptr + b * stride_sb + h * stride_sh + offs_m.to(tl.int64) * stride_sq
        sink_log2 = tl.load(sink_ptrs, mask=q_in, other=0.0).to(tl.float32) * _RCP_LN2
        dsink = -tl.math.exp2(sink_log2 - lse_log2) * delta
        tl.store(dsink_ptr + scalar_off, dsink.to(dsink_ptr.dtype.element_ty), mask=q_in)


@triton.jit(
    do_not_specialize=[
        "heads",
        "group_size",
        "seq_len",
        "head_dim",
        "extent",
        "scaling",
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
    stride_dqb,
    stride_dqh,
    stride_dql,
    stride_dbb,
    stride_dbh,
    stride_dbq,
    HAS_PAD_MASK: tl.constexpr,
    COMPUTE_DQ: tl.constexpr,
    COMPUTE_DBIAS: tl.constexpr,
    EVEN_D: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
):
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_m = tl.num_programs(1) - 1 - tl.program_id(1)
    h = pid_bh % heads
    b = pid_bh // heads
    kv_h = h // group_size

    q0 = pid_m * BLOCK_M
    offs_m = q0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM_PADDED)
    q_in = offs_m < seq_len
    d_in = offs_d < head_dim

    q_ptrs = q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None].to(tl.int64) * stride_ql + offs_d[None, :]
    do_ptrs = do_ptr + b * stride_dob + h * stride_doh + offs_m[:, None].to(tl.int64) * stride_dol + offs_d[None, :]
    if EVEN_D:
        q = tl.load(q_ptrs, mask=q_in[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=q_in[:, None], other=0.0)
    else:
        q = tl.load(q_ptrs, mask=q_in[:, None] & d_in[None, :], other=0.0)
        do = tl.load(do_ptrs, mask=q_in[:, None] & d_in[None, :], other=0.0)

    scalar_off = (b * heads + h) * seq_len + offs_m
    lse_log2 = tl.load(lse_ptr + scalar_off, mask=q_in, other=0.0)
    delta = tl.load(delta_ptr + scalar_off, mask=q_in, other=0.0)

    first_base = first_ptr + b * seq_len
    first_q = tl.load(first_base + offs_m, mask=q_in, other=seq_len)
    k_first = tl.load(first_base + q0)
    k_start = (k_first // BLOCK_N) * BLOCK_N
    k_end = tl.minimum(q0 + BLOCK_M, seq_len)
    far_end = tl.minimum(q0 - extent - BLOCK_N + 2, k_end)

    k_base = k_ptr + b * stride_kb + kv_h * stride_kh
    v_base = v_ptr + b * stride_vb + kv_h * stride_vh
    bias_base = bias_ptr + b * stride_bb + h * stride_bh
    if COMPUTE_DBIAS:
        dbias_base = dbias_ptr + b * stride_dbb + h * stride_dbh
    if HAS_PAD_MASK:
        valid_base = valid_ptr + b * seq_len

    dq = tl.zeros([BLOCK_M, HEAD_DIM_PADDED], dtype=tl.float32)
    scale_log2 = scaling * _RCP_LN2

    k0 = k_start
    if COMPUTE_DQ:
        while k0 < far_end:
            offs_n = k0 + tl.arange(0, BLOCK_N)
            k_in = offs_n < seq_len
            k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
            v_off = offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :]
            if EVEN_D:
                k = tl.load(k_base + k_off, mask=k_in[:, None], other=0.0)
                v = tl.load(v_base + v_off, mask=k_in[:, None], other=0.0)
            else:
                k = tl.load(k_base + k_off, mask=k_in[:, None] & d_in[None, :], other=0.0)
                v = tl.load(v_base + v_off, mask=k_in[:, None] & d_in[None, :], other=0.0)

            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
            valid_pair = q_in[:, None] & k_in[None, :] & (offs_n[None, :] >= first_q[:, None])
            if HAS_PAD_MASK:
                valid_k = tl.load(valid_base + offs_n, mask=k_in, other=0) > 0
                valid_pair = valid_pair & valid_k[None, :]

            p = tl.math.exp2(tl.where(valid_pair, qk * scale_log2 - lse_log2[:, None], float("-inf")))
            dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
            ds = tl.where(valid_pair, p * (dp - delta[:, None]), 0.0)
            dq += tl.dot(ds.to(k.dtype), k, input_precision=INPUT_PRECISION)
            k0 += BLOCK_N
    elif far_end > k0:
        steps = (far_end - k0 + BLOCK_N - 1) // BLOCK_N
        k0 = k0 + steps * BLOCK_N

    k0_near = k0
    offs_j = tl.arange(0, BLOCK_N)
    while k0 < k_end:
        offs_n = k0 + offs_j
        k_in = offs_n < seq_len
        k_off = offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
        v_off = offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :]
        if EVEN_D:
            k = tl.load(k_base + k_off, mask=k_in[:, None], other=0.0)
            v = tl.load(v_base + v_off, mask=k_in[:, None], other=0.0)
        else:
            k = tl.load(k_base + k_off, mask=k_in[:, None] & d_in[None, :], other=0.0)
            v = tl.load(v_base + v_off, mask=k_in[:, None] & d_in[None, :], other=0.0)

        qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
        dist = offs_m[:, None] - offs_n[None, :]
        valid_pair = q_in[:, None] & k_in[None, :] & (dist >= 0) & (offs_n[None, :] >= first_q[:, None])
        if HAS_PAD_MASK:
            valid_k = tl.load(valid_base + offs_n, mask=k_in, other=0) > 0
            valid_pair = valid_pair & valid_k[None, :]

        d_inc = offs_m[:, None] - (k0 + BLOCK_N - 1) + offs_j[None, :]
        bias_inc_mask = q_in[:, None] & (d_inc >= 0) & (d_inc < extent)
        bias_ptrs = bias_base + offs_m[:, None].to(tl.int64) * stride_bq + d_inc.to(tl.int64)
        bias_inc = tl.load(bias_ptrs, mask=bias_inc_mask, other=0.0, eviction_policy="evict_first")
        bias = tl.flip(bias_inc, dim=1).to(tl.float32)

        s_log2 = (qk * scaling + bias) * _RCP_LN2
        p = tl.math.exp2(tl.where(valid_pair, s_log2 - lse_log2[:, None], float("-inf")))
        dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
        ds = tl.where(valid_pair, p * (dp - delta[:, None]), 0.0)

        if COMPUTE_DBIAS:
            # Flip in registers so stores run along ascending distance (+1 stride) with zero atomics and no memset.
            db_val = tl.where(valid_pair & (dist < extent), ds, 0.0).to(dbias_ptr.dtype.element_ty)
            db_inc = tl.flip(db_val, dim=1)
            dbias_ptrs = dbias_base + offs_m[:, None].to(tl.int64) * stride_dbq + d_inc.to(tl.int64)
            tl.store(dbias_ptrs, db_inc, mask=bias_inc_mask, eviction_policy="evict_first")
        if COMPUTE_DQ:
            dq += tl.dot(ds.to(k.dtype), k, input_precision=INPUT_PRECISION)
        k0 += BLOCK_N

    if COMPUTE_DBIAS:
        # Zero only unvisited tail distances d >= q - k0_near + 1 (skipped on ~95%+ of blocks where k0_near <= q0-E+1).
        unvisited_start = q0 - k0_near + 1
        if unvisited_start < extent:
            d0 = (unvisited_start // BLOCK_N) * BLOCK_N
            zeros_tile = tl.zeros([BLOCK_M, BLOCK_N], dtype=dbias_ptr.dtype.element_ty)
            row_tail_start = offs_m[:, None] - k0_near + 1
            while d0 < extent:
                offs_e = d0 + offs_j
                zero_mask = q_in[:, None] & (offs_e[None, :] >= row_tail_start) & (offs_e[None, :] < extent)
                zero_ptrs = dbias_base + offs_m[:, None].to(tl.int64) * stride_dbq + offs_e[None, :].to(tl.int64)
                tl.store(zero_ptrs, zeros_tile, mask=zero_mask, eviction_policy="evict_first")
                d0 += BLOCK_N

    if COMPUTE_DQ:
        dq = dq * scaling
        dq_ptrs = (
            dq_ptr + b * stride_dqb + h * stride_dqh + offs_m[:, None].to(tl.int64) * stride_dql + offs_d[None, :]
        )
        if EVEN_D:
            tl.store(dq_ptrs, dq.to(dq_ptr.dtype.element_ty), mask=q_in[:, None])
        else:
            tl.store(dq_ptrs, dq.to(dq_ptr.dtype.element_ty), mask=q_in[:, None] & d_in[None, :])


@triton.jit(
    do_not_specialize=[
        "heads",
        "kv_heads",
        "group_size",
        "seq_len",
        "head_dim",
        "extent",
        "scaling",
        "num_kv_blocks",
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
    stride_dkb,
    stride_dkh,
    stride_dkl,
    stride_dvb,
    stride_dvh,
    stride_dvl,
    HAS_PAD_MASK: tl.constexpr,
    COMPUTE_DK: tl.constexpr,
    COMPUTE_DV: tl.constexpr,
    EVEN_D: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
):
    pid_bkv = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    kv_h = pid_bkv % kv_heads
    b = pid_bkv // kv_heads

    k0 = pid_n * BLOCK_N
    offs_n = k0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM_PADDED)
    k_in = offs_n < seq_len
    d_in = offs_d < head_dim

    k_ptrs = k_ptr + b * stride_kb + kv_h * stride_kh + offs_n[:, None].to(tl.int64) * stride_kl + offs_d[None, :]
    v_ptrs = v_ptr + b * stride_vb + kv_h * stride_vh + offs_n[:, None].to(tl.int64) * stride_vl + offs_d[None, :]
    if EVEN_D:
        k = tl.load(k_ptrs, mask=k_in[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=k_in[:, None], other=0.0)
    else:
        k = tl.load(k_ptrs, mask=k_in[:, None] & d_in[None, :], other=0.0)
        v = tl.load(v_ptrs, mask=k_in[:, None] & d_in[None, :], other=0.0)

    if HAS_PAD_MASK:
        valid_k = tl.load(valid_ptr + b * seq_len + offs_n, mask=k_in, other=0) > 0
        k_active = k_in & valid_k
    else:
        k_active = k_in

    q_start = (k0 // BLOCK_M) * BLOCK_M
    q_end = tl.load(kv_q_end_ptr + b * num_kv_blocks + pid_n)
    near_q_end = tl.minimum(q_end, k0 + BLOCK_N - 1 + extent)

    dk = tl.zeros([BLOCK_N, HEAD_DIM_PADDED], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM_PADDED], dtype=tl.float32)
    first_base = first_ptr + b * seq_len
    scale_log2 = scaling * _RCP_LN2

    for g in range(0, group_size):
        h = kv_h * group_size + g
        q_base = q_ptr + b * stride_qb + h * stride_qh
        do_base = do_ptr + b * stride_dob + h * stride_doh
        bias_base = bias_ptr + b * stride_bb + h * stride_bh
        bh_scalar_base = (b * heads + h) * seq_len

        # Near Q blocks: overlap 0 <= q - k < extent and/or causal diagonal.
        q0 = q_start
        offs_j = tl.arange(0, BLOCK_N)
        while q0 < near_q_end:
            offs_m = q0 + tl.arange(0, BLOCK_M)
            q_in = offs_m < seq_len
            q_off = offs_m[:, None].to(tl.int64) * stride_ql + offs_d[None, :]
            do_off = offs_m[:, None].to(tl.int64) * stride_dol + offs_d[None, :]
            if EVEN_D:
                q = tl.load(q_base + q_off, mask=q_in[:, None], other=0.0)
                do = tl.load(do_base + do_off, mask=q_in[:, None], other=0.0)
            else:
                q = tl.load(q_base + q_off, mask=q_in[:, None] & d_in[None, :], other=0.0)
                do = tl.load(do_base + do_off, mask=q_in[:, None] & d_in[None, :], other=0.0)

            lse_log2 = tl.load(lse_ptr + bh_scalar_base + offs_m, mask=q_in, other=0.0)
            first_q = tl.load(first_base + offs_m, mask=q_in, other=seq_len)

            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
            dist = offs_m[:, None] - offs_n[None, :]
            valid_pair = q_in[:, None] & k_active[None, :] & (dist >= 0) & (offs_n[None, :] >= first_q[:, None])

            d_inc = offs_m[:, None] - (k0 + BLOCK_N - 1) + offs_j[None, :]
            bias_inc_mask = q_in[:, None] & (d_inc >= 0) & (d_inc < extent)
            bias_ptrs = bias_base + offs_m[:, None].to(tl.int64) * stride_bq + d_inc.to(tl.int64)
            bias_inc = tl.load(bias_ptrs, mask=bias_inc_mask, other=0.0, eviction_policy="evict_first")
            bias = tl.flip(bias_inc, dim=1).to(tl.float32)

            s_log2 = (qk * scaling + bias) * _RCP_LN2
            p = tl.math.exp2(tl.where(valid_pair, s_log2 - lse_log2[:, None], float("-inf")))
            if COMPUTE_DV:
                dv += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision=INPUT_PRECISION)
            if COMPUTE_DK:
                delta = tl.load(delta_ptr + bh_scalar_base + offs_m, mask=q_in, other=0.0)
                dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                ds = tl.where(valid_pair, p * (dp - delta[:, None]), 0.0)
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision=INPUT_PRECISION)
            q0 += BLOCK_M

        # Far Q blocks: q - k >= extent and strictly causal, so no position bias is read.
        while q0 < q_end:
            offs_m = q0 + tl.arange(0, BLOCK_M)
            q_in = offs_m < seq_len
            q_off = offs_m[:, None].to(tl.int64) * stride_ql + offs_d[None, :]
            do_off = offs_m[:, None].to(tl.int64) * stride_dol + offs_d[None, :]
            if EVEN_D:
                q = tl.load(q_base + q_off, mask=q_in[:, None], other=0.0)
                do = tl.load(do_base + do_off, mask=q_in[:, None], other=0.0)
            else:
                q = tl.load(q_base + q_off, mask=q_in[:, None] & d_in[None, :], other=0.0)
                do = tl.load(do_base + do_off, mask=q_in[:, None] & d_in[None, :], other=0.0)

            lse_log2 = tl.load(lse_ptr + bh_scalar_base + offs_m, mask=q_in, other=0.0)
            first_q = tl.load(first_base + offs_m, mask=q_in, other=seq_len)

            qk = tl.dot(q, tl.trans(k), input_precision=INPUT_PRECISION)
            valid_pair = q_in[:, None] & k_active[None, :] & (offs_n[None, :] >= first_q[:, None])

            p = tl.math.exp2(tl.where(valid_pair, qk * scale_log2 - lse_log2[:, None], float("-inf")))
            if COMPUTE_DV:
                dv += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision=INPUT_PRECISION)
            if COMPUTE_DK:
                delta = tl.load(delta_ptr + bh_scalar_base + offs_m, mask=q_in, other=0.0)
                dp = tl.dot(do, tl.trans(v), input_precision=INPUT_PRECISION)
                ds = tl.where(valid_pair, p * (dp - delta[:, None]), 0.0)
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision=INPUT_PRECISION)
            q0 += BLOCK_M

    if COMPUTE_DK:
        dk = dk * scaling
        dk_ptrs = (
            dk_ptr + b * stride_dkb + kv_h * stride_dkh + offs_n[:, None].to(tl.int64) * stride_dkl + offs_d[None, :]
        )
        if EVEN_D:
            tl.store(dk_ptrs, dk.to(dk_ptr.dtype.element_ty), mask=k_in[:, None])
        else:
            tl.store(dk_ptrs, dk.to(dk_ptr.dtype.element_ty), mask=k_in[:, None] & d_in[None, :])
    if COMPUTE_DV:
        dv_ptrs = (
            dv_ptr + b * stride_dvb + kv_h * stride_dvh + offs_n[:, None].to(tl.int64) * stride_dvl + offs_d[None, :]
        )
        if EVEN_D:
            tl.store(dv_ptrs, dv.to(dv_ptr.dtype.element_ty), mask=k_in[:, None])
        else:
            tl.store(dv_ptrs, dv.to(dv_ptr.dtype.element_ty), mask=k_in[:, None] & d_in[None, :])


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
    ) -> torch.Tensor:
        if query.stride(-1) != 1:
            query = query.contiguous()
        if key.stride(-1) != 1:
            key = key.contiguous()
        if value.stride(-1) != 1:
            value = value.contiguous()
        if position_bias.stride(-1) != 1:
            position_bias = position_bias.contiguous()
        sinks_3d = sinks.squeeze(-1)
        first = first.contiguous()
        kv_q_end = kv_q_end.contiguous()
        if valid is not None:
            valid = valid.contiguous()

        batch, heads, seq_len, head_dim = query.shape
        kv_heads = key.shape[1]
        extent = position_bias.shape[-1]
        out = torch.empty((batch, seq_len, heads, head_dim), device=query.device, dtype=query.dtype)
        lse_log2 = torch.empty((batch, heads, seq_len), device=query.device, dtype=torch.float32)

        head_dim_padded = max(16, triton.next_power_of_2(head_dim))
        fwd_bm, fwd_bn, fwd_warps, fwd_stages = _resolve_fwd_config(query.dtype, head_dim_padded)
        input_precision = "ieee" if query.dtype == torch.float32 else "tf32"
        even_d = head_dim == head_dim_padded

        if batch > 0 and seq_len > 0:
            grid = (batch * heads, triton.cdiv(seq_len, fwd_bm))
            _inkling2_attn_fwd_kernel[grid](
                query,
                key,
                value,
                position_bias,
                sinks_3d,
                first,
                valid if valid is not None else first,
                out,
                lse_log2,
                heads,
                heads // kv_heads,
                seq_len,
                head_dim,
                extent,
                float(scaling),
                query.stride(0),
                query.stride(1),
                query.stride(2),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                position_bias.stride(0),
                position_bias.stride(1),
                position_bias.stride(2),
                sinks_3d.stride(0),
                sinks_3d.stride(1),
                sinks_3d.stride(2),
                out.stride(0),
                out.stride(2),
                out.stride(1),
                HAS_PAD_MASK=valid is not None,
                EVEN_D=even_d,
                INPUT_PRECISION=input_precision,
                BLOCK_M=fwd_bm,
                BLOCK_N=fwd_bn,
                HEAD_DIM_PADDED=head_dim_padded,
                num_warps=fwd_warps,
                num_stages=fwd_stages,
            )

        ctx.save_for_backward(query, key, value, position_bias, sinks_3d, out, lse_log2, first, kv_q_end, valid)
        ctx.sinks_shape = sinks.shape
        ctx.scaling = float(scaling)
        ctx.meta = (head_dim_padded, even_d, input_precision)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, position_bias, sinks_3d, out, lse_log2, first, kv_q_end, valid = ctx.saved_tensors
        scaling = ctx.scaling
        head_dim_padded, even_d, input_precision = ctx.meta

        need_dq, need_dk, need_dv, need_dbias, need_dsink = ctx.needs_input_grad[:5]
        if not (need_dq or need_dk or need_dv or need_dbias or need_dsink):
            return None, None, None, None, None, None, None, None, None

        if grad_out.dtype != query.dtype:
            grad_out = grad_out.to(query.dtype)
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

        batch, heads, seq_len, head_dim = query.shape
        kv_heads = key.shape[1]
        group_size = heads // kv_heads
        extent = position_bias.shape[-1]

        dq_bm, dq_bn, dq_warps, dq_stages = _resolve_bwd_dq_config(query.dtype, head_dim_padded)
        dkv_bm, dkv_bn, dkv_warps, dkv_stages = _resolve_bwd_dkv_config(query.dtype, head_dim_padded)

        grad_q = _alloc_grad_matching_layout(query) if need_dq else None
        grad_k = _alloc_grad_matching_layout(key) if need_dk else None
        grad_v = _alloc_grad_matching_layout(value) if need_dv else None
        grad_bias = (
            torch.empty((batch, heads, seq_len, extent), device=position_bias.device, dtype=position_bias.dtype)
            if need_dbias
            else None
        )
        grad_sinks = (
            torch.empty((batch, heads, seq_len), device=sinks_3d.device, dtype=sinks_3d.dtype) if need_dsink else None
        )

        if batch > 0 and seq_len > 0:
            delta = torch.empty((batch, heads, seq_len), device=query.device, dtype=torch.float32)
            grid_q = (batch * heads, triton.cdiv(seq_len, dq_bm))
            _inkling2_attn_bwd_preprocess_kernel[grid_q](
                out,
                grad_out,
                lse_log2,
                sinks_3d,
                delta,
                grad_sinks if grad_sinks is not None else sinks_3d,
                heads,
                seq_len,
                head_dim,
                out.stride(0),
                out.stride(2),
                out.stride(1),
                grad_out.stride(0),
                grad_out.stride(2),
                grad_out.stride(1),
                sinks_3d.stride(0),
                sinks_3d.stride(1),
                sinks_3d.stride(2),
                COMPUTE_DSINK=need_dsink,
                EVEN_D=even_d,
                BLOCK_M=dq_bm,
                HEAD_DIM_PADDED=head_dim_padded,
                num_warps=dq_warps,
            )

            if need_dq or need_dbias:
                dq_buf = grad_q if grad_q is not None else query
                db_buf = grad_bias if grad_bias is not None else position_bias
                _inkling2_attn_bwd_dq_dbias_kernel[grid_q](
                    query,
                    key,
                    value,
                    position_bias,
                    grad_out,
                    lse_log2,
                    delta,
                    first,
                    valid if valid is not None else first,
                    dq_buf,
                    db_buf,
                    heads,
                    group_size,
                    seq_len,
                    head_dim,
                    extent,
                    scaling,
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    position_bias.stride(0),
                    position_bias.stride(1),
                    position_bias.stride(2),
                    grad_out.stride(0),
                    grad_out.stride(2),
                    grad_out.stride(1),
                    dq_buf.stride(0),
                    dq_buf.stride(1),
                    dq_buf.stride(2),
                    db_buf.stride(0),
                    db_buf.stride(1),
                    db_buf.stride(2),
                    HAS_PAD_MASK=valid is not None,
                    COMPUTE_DQ=need_dq,
                    COMPUTE_DBIAS=need_dbias,
                    EVEN_D=even_d,
                    INPUT_PRECISION=input_precision,
                    BLOCK_M=dq_bm,
                    BLOCK_N=dq_bn,
                    HEAD_DIM_PADDED=head_dim_padded,
                    num_warps=dq_warps,
                    num_stages=dq_stages,
                )

            if need_dk or need_dv:
                num_kv_blocks = kv_q_end.shape[1]
                dk_buf = grad_k if grad_k is not None else key
                dv_buf = grad_v if grad_v is not None else value
                grid_kv = (batch * kv_heads, num_kv_blocks)
                _inkling2_attn_bwd_dkv_kernel[grid_kv](
                    query,
                    key,
                    value,
                    position_bias,
                    grad_out,
                    lse_log2,
                    delta,
                    first,
                    valid if valid is not None else first,
                    kv_q_end,
                    dk_buf,
                    dv_buf,
                    heads,
                    kv_heads,
                    group_size,
                    seq_len,
                    head_dim,
                    extent,
                    scaling,
                    num_kv_blocks,
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    position_bias.stride(0),
                    position_bias.stride(1),
                    position_bias.stride(2),
                    grad_out.stride(0),
                    grad_out.stride(2),
                    grad_out.stride(1),
                    dk_buf.stride(0),
                    dk_buf.stride(1),
                    dk_buf.stride(2),
                    dv_buf.stride(0),
                    dv_buf.stride(1),
                    dv_buf.stride(2),
                    HAS_PAD_MASK=valid is not None,
                    COMPUTE_DK=need_dk,
                    COMPUTE_DV=need_dv,
                    EVEN_D=even_d,
                    INPUT_PRECISION=input_precision,
                    BLOCK_M=dkv_bm,
                    BLOCK_N=dkv_bn,
                    HEAD_DIM_PADDED=head_dim_padded,
                    num_warps=dkv_warps,
                    num_stages=dkv_stages,
                )

        return (
            grad_q,
            grad_k,
            grad_v,
            grad_bias,
            None if grad_sinks is None else grad_sinks.reshape(ctx.sinks_shape),
            None,
            None,
            None,
            None,
        )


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
) -> torch.Tensor:
    """Inkling 2 attention with relative bias and per-query sinks, returning contiguous ``[B, L, H, D]``."""
    return _FusedInkling2Attention.apply(
        query, key, value, position_bias, sinks, first, valid, kv_q_end, scaling
    )


def warm_inkling2_attention_kernels(
    device: torch.device,
    dtype: torch.dtype,
    signatures: set[tuple[int, int, int, int, float]],
) -> None:
    """Precompile forward and backward Triton attention kernels for every ``(heads, kv_heads, head_dim, extent,
    scaling)`` signature on ``device`` (both packed and padded, frozen and trainable bias/sinks)."""
    if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES or not uses_fused_inkling2_attention():
        return
    # Kernel compilation specializes only on (head_dim_padded, even_d, dtype), not heads/kv_heads/extent/scaling.
    seen: set[tuple[int, bool]] = set()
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
        key = (padded, head_dim == padded)
        if key in seen:
            continue
        seen.add(key)

        block_n = resolve_inkling2_attention_block_n(dtype, head_dim)
        warm_extent = min(extent, 64)
        seq_len = 2 * block_n + 3
        first = torch.zeros((1, seq_len), device=device, dtype=torch.int32)
        kv_q_end = resolve_kv_q_end(first, block_n)
        valid_mask = torch.ones((1, seq_len), device=device, dtype=torch.int8)

        for valid in (None, valid_mask):
            for bias_grad, sink_grad in ((True, False), (True, True), (False, False)):
                q = torch.zeros((1, seq_len, heads, head_dim), device=device, dtype=dtype).transpose(1, 2)
                k = torch.zeros((1, seq_len, kv_heads, head_dim), device=device, dtype=dtype).transpose(1, 2)
                v = torch.zeros((1, seq_len, kv_heads, head_dim), device=device, dtype=dtype).transpose(1, 2)
                bias = torch.zeros((1, heads, seq_len, warm_extent), device=device, dtype=dtype)
                sinks = torch.zeros((1, heads, seq_len, 1), device=device, dtype=dtype)
                q.requires_grad_(True)
                k.requires_grad_(True)
                v.requires_grad_(True)
                bias.requires_grad_(bias_grad)
                sinks.requires_grad_(sink_grad)
                out = fused_inkling2_attention(q, k, v, bias, sinks, first, valid, kv_q_end, scaling)
                out.sum().backward()
