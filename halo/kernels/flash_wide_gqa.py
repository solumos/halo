"""Single-pass Split-D (256+256) Triton FlashAttention for wide-head (``head_dim == 512``) GQA causal and
packed-document attention. Eliminates HBM score materialization in forward and runs deterministic zero-atomic
``bwd_dq`` + GQA-grouped ``bwd_dkv`` backward passes within Hopper/Blackwell SRAM and register budgets."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import to_autocast_dtype
from halo.kernels.tiled_gqa_causal_attention import compute_attention_delta

_WIDE_HEAD_DIM = 512
_D_HALF = 256
_LOG2E = 1.4426950408889634
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

_FWD_BM = 64
_FWD_BN = 64
_FWD_WARPS = 8
_FWD_STAGES = 2

_DQ_BM = 32
_DQ_BN = 64
_DQ_WARPS = 8
_DQ_STAGES = 2

_DKV_BN = 32
_DKV_BM = 32
_DKV_WARPS = 8
_DKV_STAGES = 1


def supports_flash_wide_gqa(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, doc_ids: torch.Tensor | None = None
) -> bool:
    """Whether ``(query, key, value)`` qualifies for the Split-D ``head_dim == 512`` Triton FlashAttention kernel."""
    if not (query.is_cuda and key.is_cuda and value.is_cuda):
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return False
    if query.dtype not in _SUPPORTED_DTYPES or key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if query.shape[-1] != _WIDE_HEAD_DIM or key.shape[-1] != _WIDE_HEAD_DIM or value.shape[-1] != _WIDE_HEAD_DIM:
        return False
    if query.shape[0] != key.shape[0] or query.shape[0] != value.shape[0]:
        return False
    if query.shape[2] != key.shape[2] or query.shape[2] != value.shape[2]:
        return False
    if key.shape[1] != value.shape[1] or query.shape[1] % key.shape[1] != 0:
        return False
    if doc_ids is not None and (
        not doc_ids.is_cuda or doc_ids.ndim != 2 or doc_ids.shape != (query.shape[0], query.shape[2])
    ):
        return False
    return query.shape[2] > 0


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "heads",
        "group",
        "scale_log2",
        "q_sb",
        "q_sh",
        "q_ss",
        "k_sb",
        "k_sh",
        "k_ss",
        "v_sb",
        "v_sh",
        "v_ss",
        "o_sb",
        "o_ss",
        "o_sh",
        "d_sb",
    ]
)
def _flash_wide_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    lse_ptr,
    docs_ptr,
    seq_len,
    heads,
    group,
    scale_log2,
    q_sb,
    q_sh,
    q_ss,
    k_sb,
    k_sh,
    k_ss,
    v_sb,
    v_sh,
    v_ss,
    o_sb,
    o_ss,
    o_sh,
    d_sb,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_HALF: tl.constexpr,
    HAS_DOCS: tl.constexpr,
):
    pid_m = (tl.num_programs(0) - 1 - tl.program_id(0)).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // heads
    h = pid_bh % heads
    kv_h = h // group

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D_HALF)
    q_mask = offs_m < seq_len

    q_base = q_ptr + b * q_sb + h * q_sh
    k_base = k_ptr + b * k_sb + kv_h * k_sh
    v_base = v_ptr + b * v_sb + kv_h * v_sh

    q0 = tl.load(q_base + offs_m[:, None] * q_ss + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    q1 = tl.load(q_base + offs_m[:, None] * q_ss + D_HALF + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    q_ty = q0.dtype

    if HAS_DOCS:
        q_doc = tl.load(docs_ptr + b * d_sb + offs_m, mask=q_mask, other=-1)
        q_doc_min = tl.min(tl.where(q_mask, q_doc, 2147483647), axis=0)
    else:
        q_doc = tl.zeros((BLOCK_M,), dtype=tl.int32)
        q_doc_min = 0

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, D_HALF), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, D_HALF), dtype=tl.float32)

    kv_end = tl.minimum(q_start + BLOCK_M, seq_len)
    full_end = q_start if not HAS_DOCS else 0

    # Unmasked interior tiles (pure causal only): zero mask construction or branch overhead.
    for kv_start in range(0, full_end, BLOCK_N):
        offs_n = kv_start + tl.arange(0, BLOCK_N)
        k0 = tl.load(k_base + offs_n[:, None] * k_ss + offs_d[None, :])
        s = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
        k1 = tl.load(k_base + offs_n[:, None] * k_ss + D_HALF + offs_d[None, :])
        s = tl.dot(q1, tl.trans(k1), acc=s, out_dtype=tl.float32)
        s = s * scale_log2

        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        p = tl.math.exp2(s - m_ij[:, None])
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_ij))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        p_cast = p.to(q_ty)
        v0 = tl.load(v_base + offs_n[:, None] * v_ss + offs_d[None, :])
        acc0 = tl.dot(p_cast, v0, acc=acc0, out_dtype=tl.float32)
        v1 = tl.load(v_base + offs_n[:, None] * v_ss + D_HALF + offs_d[None, :])
        acc1 = tl.dot(p_cast, v1, acc=acc1, out_dtype=tl.float32)
        m_i = m_ij

    # Masked tiles: diagonal block for pure causal, or all causal tiles for packed documents.
    for kv_start in range(full_end, kv_end, BLOCK_N):
        offs_n = kv_start + tl.arange(0, BLOCK_N)
        k_mask = offs_n < seq_len
        if HAS_DOCS:
            k_doc = tl.load(docs_ptr + b * d_sb + offs_n, mask=k_mask, other=-2)
            k_doc_max = tl.max(tl.where(k_mask, k_doc, -2147483648), axis=0)
            do_tile = k_doc_max >= q_doc_min
        else:
            k_doc = tl.zeros((BLOCK_N,), dtype=tl.int32)
            do_tile = True

        if do_tile:
            k0 = tl.load(k_base + offs_n[:, None] * k_ss + offs_d[None, :], mask=k_mask[:, None], other=0.0)
            s = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
            k1 = tl.load(k_base + offs_n[:, None] * k_ss + D_HALF + offs_d[None, :], mask=k_mask[:, None], other=0.0)
            s = tl.dot(q1, tl.trans(k1), acc=s, out_dtype=tl.float32)
            s = s * scale_log2

            valid = (offs_n[None, :] <= offs_m[:, None]) & k_mask[None, :]
            if HAS_DOCS:
                valid = valid & (q_doc[:, None] == k_doc[None, :])
            s = tl.where(valid, s, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(s, axis=1))
            has_val = m_ij != -float("inf")
            m_safe = tl.where(has_val, m_ij, 0.0)
            p = tl.where(has_val[:, None], tl.math.exp2(s - m_safe[:, None]), 0.0)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_safe))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            p_cast = p.to(q_ty)
            v0 = tl.load(v_base + offs_n[:, None] * v_ss + offs_d[None, :], mask=k_mask[:, None], other=0.0)
            acc0 = tl.dot(p_cast, v0, acc=acc0, out_dtype=tl.float32)
            v1 = tl.load(v_base + offs_n[:, None] * v_ss + D_HALF + offs_d[None, :], mask=k_mask[:, None], other=0.0)
            acc1 = tl.dot(p_cast, v1, acc=acc1, out_dtype=tl.float32)
            m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o_base = out_ptr + b * o_sb + h * o_sh
    tl.store(
        o_base + offs_m[:, None] * o_ss + offs_d[None, :],
        (acc0 * inv_l[:, None]).to(out_ptr.dtype.element_ty),
        mask=q_mask[:, None],
    )
    tl.store(
        o_base + offs_m[:, None] * o_ss + D_HALF + offs_d[None, :],
        (acc1 * inv_l[:, None]).to(out_ptr.dtype.element_ty),
        mask=q_mask[:, None],
    )
    lse = m_i + tl.math.log2(l_i)
    tl.store(lse_ptr + pid_bh * seq_len + offs_m, lse, mask=q_mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "heads",
        "group",
        "scale",
        "scale_log2",
        "q_sb",
        "q_sh",
        "q_ss",
        "k_sb",
        "k_sh",
        "k_ss",
        "v_sb",
        "v_sh",
        "v_ss",
        "do_sb",
        "do_ss",
        "do_sh",
        "dq_sb",
        "dq_sh",
        "dq_ss",
        "d_sb",
    ]
)
def _flash_wide_bwd_dq_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dq_ptr,
    docs_ptr,
    seq_len,
    heads,
    group,
    scale,
    scale_log2,
    q_sb,
    q_sh,
    q_ss,
    k_sb,
    k_sh,
    k_ss,
    v_sb,
    v_sh,
    v_ss,
    do_sb,
    do_ss,
    do_sh,
    dq_sb,
    dq_sh,
    dq_ss,
    d_sb,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_HALF: tl.constexpr,
    HAS_DOCS: tl.constexpr,
):
    pid_m = (tl.num_programs(0) - 1 - tl.program_id(0)).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // heads
    h = pid_bh % heads
    kv_h = h // group

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D_HALF)
    q_mask = offs_m < seq_len

    q_base = q_ptr + b * q_sb + h * q_sh
    do_base = do_ptr + b * do_sb + h * do_sh
    k_base = k_ptr + b * k_sb + kv_h * k_sh
    v_base = v_ptr + b * v_sb + kv_h * v_sh

    q0 = tl.load(q_base + offs_m[:, None] * q_ss + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    q1 = tl.load(q_base + offs_m[:, None] * q_ss + D_HALF + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    do0 = tl.load(do_base + offs_m[:, None] * do_ss + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    do1 = tl.load(do_base + offs_m[:, None] * do_ss + D_HALF + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    lse = tl.load(lse_ptr + pid_bh * seq_len + offs_m, mask=q_mask, other=0.0)
    delta = tl.load(delta_ptr + pid_bh * seq_len + offs_m, mask=q_mask, other=0.0)
    q_ty = q0.dtype

    if HAS_DOCS:
        q_doc = tl.load(docs_ptr + b * d_sb + offs_m, mask=q_mask, other=-1)
        q_doc_min = tl.min(tl.where(q_mask, q_doc, 2147483647), axis=0)
    else:
        q_doc = tl.zeros((BLOCK_M,), dtype=tl.int32)
        q_doc_min = 0

    dq0 = tl.zeros((BLOCK_M, D_HALF), dtype=tl.float32)
    dq1 = tl.zeros((BLOCK_M, D_HALF), dtype=tl.float32)

    kv_end = tl.minimum(q_start + BLOCK_M, seq_len)
    full_end = q_start if not HAS_DOCS else 0

    for kv_start in range(0, full_end, BLOCK_N):
        offs_n = kv_start + tl.arange(0, BLOCK_N)
        k0 = tl.load(k_base + offs_n[:, None] * k_ss + offs_d[None, :])
        s = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
        k1 = tl.load(k_base + offs_n[:, None] * k_ss + D_HALF + offs_d[None, :])
        s = tl.dot(q1, tl.trans(k1), acc=s, out_dtype=tl.float32)
        p = tl.math.exp2(s * scale_log2 - lse[:, None])

        v0 = tl.load(v_base + offs_n[:, None] * v_ss + offs_d[None, :])
        dp = tl.dot(do0, tl.trans(v0), out_dtype=tl.float32)
        v1 = tl.load(v_base + offs_n[:, None] * v_ss + D_HALF + offs_d[None, :])
        dp = tl.dot(do1, tl.trans(v1), acc=dp, out_dtype=tl.float32)

        ds = (p * (dp - delta[:, None]) * scale).to(q_ty)
        dq0 = tl.dot(ds, k0, acc=dq0, out_dtype=tl.float32)
        dq1 = tl.dot(ds, k1, acc=dq1, out_dtype=tl.float32)

    for kv_start in range(full_end, kv_end, BLOCK_N):
        offs_n = kv_start + tl.arange(0, BLOCK_N)
        k_mask = offs_n < seq_len
        if HAS_DOCS:
            k_doc = tl.load(docs_ptr + b * d_sb + offs_n, mask=k_mask, other=-2)
            k_doc_max = tl.max(tl.where(k_mask, k_doc, -2147483648), axis=0)
            do_tile = k_doc_max >= q_doc_min
        else:
            k_doc = tl.zeros((BLOCK_N,), dtype=tl.int32)
            do_tile = True

        if do_tile:
            k0 = tl.load(k_base + offs_n[:, None] * k_ss + offs_d[None, :], mask=k_mask[:, None], other=0.0)
            s = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
            k1 = tl.load(k_base + offs_n[:, None] * k_ss + D_HALF + offs_d[None, :], mask=k_mask[:, None], other=0.0)
            s = tl.dot(q1, tl.trans(k1), acc=s, out_dtype=tl.float32)

            valid = (offs_n[None, :] <= offs_m[:, None]) & k_mask[None, :] & q_mask[:, None]
            if HAS_DOCS:
                valid = valid & (q_doc[:, None] == k_doc[None, :])
            p = tl.where(valid, tl.math.exp2(s * scale_log2 - lse[:, None]), 0.0)

            v0 = tl.load(v_base + offs_n[:, None] * v_ss + offs_d[None, :], mask=k_mask[:, None], other=0.0)
            dp = tl.dot(do0, tl.trans(v0), out_dtype=tl.float32)
            v1 = tl.load(v_base + offs_n[:, None] * v_ss + D_HALF + offs_d[None, :], mask=k_mask[:, None], other=0.0)
            dp = tl.dot(do1, tl.trans(v1), acc=dp, out_dtype=tl.float32)

            ds = (p * (dp - delta[:, None]) * scale).to(q_ty)
            dq0 = tl.dot(ds, k0, acc=dq0, out_dtype=tl.float32)
            dq1 = tl.dot(ds, k1, acc=dq1, out_dtype=tl.float32)

    dq_base = dq_ptr + b * dq_sb + h * dq_sh
    tl.store(
        dq_base + offs_m[:, None] * dq_ss + offs_d[None, :],
        dq0.to(dq_ptr.dtype.element_ty),
        mask=q_mask[:, None],
    )
    tl.store(
        dq_base + offs_m[:, None] * dq_ss + D_HALF + offs_d[None, :],
        dq1.to(dq_ptr.dtype.element_ty),
        mask=q_mask[:, None],
    )


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "heads",
        "kv_heads",
        "group",
        "scale",
        "scale_log2",
        "q_sb",
        "q_sh",
        "q_ss",
        "k_sb",
        "k_sh",
        "k_ss",
        "v_sb",
        "v_sh",
        "v_ss",
        "do_sb",
        "do_ss",
        "do_sh",
        "dk_sb",
        "dk_sh",
        "dk_ss",
        "dv_sb",
        "dv_sh",
        "dv_ss",
        "d_sb",
    ]
)
def _flash_wide_bwd_dkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dk_ptr,
    dv_ptr,
    docs_ptr,
    seq_len,
    heads,
    kv_heads,
    group,
    scale,
    scale_log2,
    q_sb,
    q_sh,
    q_ss,
    k_sb,
    k_sh,
    k_ss,
    v_sb,
    v_sh,
    v_ss,
    do_sb,
    do_ss,
    do_sh,
    dk_sb,
    dk_sh,
    dk_ss,
    dv_sb,
    dv_sh,
    dv_ss,
    d_sb,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    D_HALF: tl.constexpr,
    HAS_DOCS: tl.constexpr,
    COMPUTE_DK: tl.constexpr,
    COMPUTE_DV: tl.constexpr,
):
    """One CTA per ``(kv_block, batch, kv_head)`` loops across all ``group`` query heads with K/V resident."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_bkv = tl.program_id(1).to(tl.int64)
    b = pid_bkv // kv_heads
    kv_h = pid_bkv % kv_heads

    kv_start = pid_n * BLOCK_N
    offs_n = kv_start + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D_HALF)
    k_mask = offs_n < seq_len

    k_base = k_ptr + b * k_sb + kv_h * k_sh
    v_base = v_ptr + b * v_sb + kv_h * v_sh
    k0 = tl.load(k_base + offs_n[:, None] * k_ss + offs_d[None, :], mask=k_mask[:, None], other=0.0)
    k1 = tl.load(k_base + offs_n[:, None] * k_ss + D_HALF + offs_d[None, :], mask=k_mask[:, None], other=0.0)
    v0 = tl.load(v_base + offs_n[:, None] * v_ss + offs_d[None, :], mask=k_mask[:, None], other=0.0)
    v1 = tl.load(v_base + offs_n[:, None] * v_ss + D_HALF + offs_d[None, :], mask=k_mask[:, None], other=0.0)
    kv_ty = k0.dtype

    if HAS_DOCS:
        k_doc = tl.load(docs_ptr + b * d_sb + offs_n, mask=k_mask, other=-2)
        k_doc_min = tl.min(tl.where(k_mask, k_doc, 2147483647), axis=0)
        k_doc_max = tl.max(tl.where(k_mask, k_doc, -2147483648), axis=0)
    else:
        k_doc = tl.zeros((BLOCK_N,), dtype=tl.int32)
        k_doc_min = 0
        k_doc_max = 0

    dk0 = tl.zeros((BLOCK_N, D_HALF), dtype=tl.float32)
    dk1 = tl.zeros((BLOCK_N, D_HALF), dtype=tl.float32)
    dv0 = tl.zeros((BLOCK_N, D_HALF), dtype=tl.float32)
    dv1 = tl.zeros((BLOCK_N, D_HALF), dtype=tl.float32)

    q_start_lo = (kv_start // BLOCK_M) * BLOCK_M
    full_start = ((kv_start + BLOCK_N + BLOCK_M - 1) // BLOCK_M) * BLOCK_M

    for g in range(group):
        h = kv_h * group + g
        bh = b * heads + h
        q_base = q_ptr + b * q_sb + h * q_sh
        do_base = do_ptr + b * do_sb + h * do_sh

        for q_start in range(q_start_lo, seq_len, BLOCK_M):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            q_mask = offs_m < seq_len
            if HAS_DOCS:
                q_doc = tl.load(docs_ptr + b * d_sb + offs_m, mask=q_mask, other=-1)
                q_doc_min = tl.min(tl.where(q_mask, q_doc, 2147483647), axis=0)
                q_doc_max = tl.max(tl.where(q_mask, q_doc, -2147483648), axis=0)
                do_tile = (q_doc_min <= k_doc_max) & (q_doc_max >= k_doc_min)
            else:
                q_doc = tl.zeros((BLOCK_M,), dtype=tl.int32)
                do_tile = True

            if do_tile:
                q0 = tl.load(q_base + offs_m[:, None] * q_ss + offs_d[None, :], mask=q_mask[:, None], other=0.0)
                s = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
                q1 = tl.load(
                    q_base + offs_m[:, None] * q_ss + D_HALF + offs_d[None, :], mask=q_mask[:, None], other=0.0
                )
                s = tl.dot(q1, tl.trans(k1), acc=s, out_dtype=tl.float32)

                lse = tl.load(lse_ptr + bh * seq_len + offs_m, mask=q_mask, other=0.0)
                if HAS_DOCS or q_start < full_start:
                    valid = (offs_n[None, :] <= offs_m[:, None]) & q_mask[:, None] & k_mask[None, :]
                    if HAS_DOCS:
                        valid = valid & (q_doc[:, None] == k_doc[None, :])
                    p = tl.where(valid, tl.math.exp2(s * scale_log2 - lse[:, None]), 0.0)
                else:
                    p = tl.where(
                        q_mask[:, None] & k_mask[None, :], tl.math.exp2(s * scale_log2 - lse[:, None]), 0.0
                    )

                do0 = tl.load(do_base + offs_m[:, None] * do_ss + offs_d[None, :], mask=q_mask[:, None], other=0.0)
                do1 = tl.load(
                    do_base + offs_m[:, None] * do_ss + D_HALF + offs_d[None, :], mask=q_mask[:, None], other=0.0
                )
                if COMPUTE_DV:
                    p_t = tl.trans(p.to(kv_ty))
                    dv0 = tl.dot(p_t, do0, acc=dv0, out_dtype=tl.float32)
                    dv1 = tl.dot(p_t, do1, acc=dv1, out_dtype=tl.float32)
                if COMPUTE_DK:
                    delta = tl.load(delta_ptr + bh * seq_len + offs_m, mask=q_mask, other=0.0)
                    dp = tl.dot(do0, tl.trans(v0), out_dtype=tl.float32)
                    dp = tl.dot(do1, tl.trans(v1), acc=dp, out_dtype=tl.float32)
                    ds_t = tl.trans((p * (dp - delta[:, None]) * scale).to(kv_ty))
                    dk0 = tl.dot(ds_t, q0, acc=dk0, out_dtype=tl.float32)
                    dk1 = tl.dot(ds_t, q1, acc=dk1, out_dtype=tl.float32)

    if COMPUTE_DK:
        dk_base = dk_ptr + b * dk_sb + kv_h * dk_sh
        tl.store(
            dk_base + offs_n[:, None] * dk_ss + offs_d[None, :],
            dk0.to(dk_ptr.dtype.element_ty),
            mask=k_mask[:, None],
        )
        tl.store(
            dk_base + offs_n[:, None] * dk_ss + D_HALF + offs_d[None, :],
            dk1.to(dk_ptr.dtype.element_ty),
            mask=k_mask[:, None],
        )
    if COMPUTE_DV:
        dv_base = dv_ptr + b * dv_sb + kv_h * dv_sh
        tl.store(
            dv_base + offs_n[:, None] * dv_ss + offs_d[None, :],
            dv0.to(dv_ptr.dtype.element_ty),
            mask=k_mask[:, None],
        )
        tl.store(
            dv_base + offs_n[:, None] * dv_ss + D_HALF + offs_d[None, :],
            dv1.to(dv_ptr.dtype.element_ty),
            mask=k_mask[:, None],
        )


class _FlashWideGQACausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        doc_ids: torch.Tensor | None,
        scale: float,
    ) -> torch.Tensor:
        batch, heads, seq_len, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        records_grad = any(ctx.needs_input_grad[:3])

        q_c = query if query.stride(-1) == 1 else query.contiguous()
        k_c = key if key.stride(-1) == 1 else key.contiguous()
        v_c = value if value.stride(-1) == 1 else value.contiguous()
        docs_c = None if doc_ids is None else doc_ids.to(torch.int32).contiguous()

        out = torch.empty((batch, seq_len, heads, dim), dtype=q_c.dtype, device=q_c.device)
        lse = torch.empty((batch, heads, seq_len), dtype=torch.float32, device=q_c.device)
        scale_log2 = float(scale) * _LOG2E

        grid = (triton.cdiv(seq_len, _FWD_BM), batch * heads)
        _flash_wide_fwd_kernel[grid](
            q_c,
            k_c,
            v_c,
            out,
            lse,
            docs_c if docs_c is not None else lse,
            seq_len,
            heads,
            group,
            scale_log2,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            docs_c.stride(0) if docs_c is not None else 0,
            BLOCK_M=_FWD_BM,
            BLOCK_N=_FWD_BN,
            D_HALF=_D_HALF,
            HAS_DOCS=docs_c is not None,
            num_warps=_FWD_WARPS,
            num_stages=_FWD_STAGES,
        )

        if records_grad:
            ctx.save_for_backward(q_c, k_c, v_c, out, lse, docs_c)
            ctx.scale = float(scale)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        q_c, k_c, v_c, out, lse, docs_c = ctx.saved_tensors
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        batch, heads, seq_len, dim = q_c.shape
        kv_heads = k_c.shape[1]
        group = heads // kv_heads
        scale = ctx.scale
        scale_log2 = scale * _LOG2E

        grad_c = grad.to(q_c.dtype).contiguous()
        needs_delta = needs_q or needs_k
        delta = compute_attention_delta(grad_c, out, torch.float32) if needs_delta else lse

        d_q = torch.empty((batch, heads, seq_len, dim), dtype=q_c.dtype, device=q_c.device) if needs_q else None
        if d_q is not None:
            dq_grid = (triton.cdiv(seq_len, _DQ_BM), batch * heads)
            _flash_wide_bwd_dq_kernel[dq_grid](
                q_c,
                k_c,
                v_c,
                grad_c,
                lse,
                delta,
                d_q,
                docs_c if docs_c is not None else lse,
                seq_len,
                heads,
                group,
                scale,
                scale_log2,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                grad_c.stride(0),
                grad_c.stride(1),
                grad_c.stride(2),
                d_q.stride(0),
                d_q.stride(1),
                d_q.stride(2),
                docs_c.stride(0) if docs_c is not None else 0,
                BLOCK_M=_DQ_BM,
                BLOCK_N=_DQ_BN,
                D_HALF=_D_HALF,
                HAS_DOCS=docs_c is not None,
                num_warps=_DQ_WARPS,
                num_stages=_DQ_STAGES,
            )

        d_k = torch.empty((batch, kv_heads, seq_len, dim), dtype=k_c.dtype, device=k_c.device) if needs_k else None
        d_v = torch.empty((batch, kv_heads, seq_len, dim), dtype=v_c.dtype, device=v_c.device) if needs_v else None
        if d_k is not None or d_v is not None:
            dkv_grid = (triton.cdiv(seq_len, _DKV_BN), batch * kv_heads)
            _flash_wide_bwd_dkv_kernel[dkv_grid](
                q_c,
                k_c,
                v_c,
                grad_c,
                lse,
                delta,
                d_k if d_k is not None else k_c,
                d_v if d_v is not None else v_c,
                docs_c if docs_c is not None else lse,
                seq_len,
                heads,
                kv_heads,
                group,
                scale,
                scale_log2,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                grad_c.stride(0),
                grad_c.stride(1),
                grad_c.stride(2),
                d_k.stride(0) if d_k is not None else 0,
                d_k.stride(1) if d_k is not None else 0,
                d_k.stride(2) if d_k is not None else 0,
                d_v.stride(0) if d_v is not None else 0,
                d_v.stride(1) if d_v is not None else 0,
                d_v.stride(2) if d_v is not None else 0,
                docs_c.stride(0) if docs_c is not None else 0,
                BLOCK_N=_DKV_BN,
                BLOCK_M=_DKV_BM,
                D_HALF=_D_HALF,
                HAS_DOCS=docs_c is not None,
                COMPUTE_DK=d_k is not None,
                COMPUTE_DV=d_v is not None,
                num_warps=_DKV_WARPS,
                num_stages=_DKV_STAGES,
            )

        return d_q, d_k, d_v, None, None


def flash_wide_gqa_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float | None = None,
    *,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass Split-D (256+256) Triton FlashAttention for ``[B, H, S, 512]`` queries and ``[B, H_kv, S, 512]``
    keys/values (accepts strided inputs directly). Returns contiguous ``[B, S, H, 512]``."""
    scale = (1.0 / math.sqrt(query.shape[-1])) if scaling is None else float(scaling)
    query, key, value = to_autocast_dtype(query, key, value)
    with torch.autocast(query.device.type, enabled=False):
        return _FlashWideGQACausalAttention.apply(query, key, value, doc_ids, scale)


def warm_flash_wide_gqa_kernels(*, dtype: torch.dtype, device: torch.device | None = None) -> None:
    """Compile forward and backward Split-D wide-head FlashAttention variants at load so no rank compiles mid-step."""
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if dtype not in _SUPPORTED_DTYPES:
        return
    docs = torch.zeros((1, 64), dtype=torch.int32, device=device)
    for doc_ids in (None, docs):
        q = torch.zeros((1, 2, 64, _WIDE_HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        k = torch.zeros((1, 1, 64, _WIDE_HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        v = torch.zeros((1, 1, 64, _WIDE_HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        flash_wide_gqa_causal_attention(q, k, v, 1.0, doc_ids=doc_ids).sum().backward()
