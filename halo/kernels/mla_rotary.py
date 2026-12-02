"""Triton kernels for MLA query rotary + llama-4 logarithmic scale and KV rotary + head expansion. Each program owns
disjoint output elements with no atomics, so runs stay deterministic, and token counts are unspecialized so one
warm-up compiles the binary every sequence length uses."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


_KV_HEAD_TILE = 4


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "num_heads",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
        "pos_b_stride",
        "pos_s_stride",
    ]
)
def _mla_q_rope_scale_fwd_kernel(
    q_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_ptr,
    n_tokens,
    seq_len,
    num_heads,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    pos_b_stride,
    pos_s_stride,
    d_nope,
    d_rope,
    beta,
    orig_max_pe,
    INTERLEAVE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE_HALF: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    token = pid // num_heads
    if token >= n_tokens:
        return
    batch_idx = token // seq_len
    seq_idx = token - batch_idx * seq_len
    d_q = d_nope + d_rope
    half_rope = d_rope // 2
    q_row = pid * d_q
    cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
    sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride
    pos_off = batch_idx * pos_b_stride + seq_idx * pos_s_stride
    out_dtype = out_ptr.dtype.element_ty

    pos_val = tl.load(pos_ptr + pos_off).to(tl.float32)
    scale = (1.0 + beta * tl.math.log(1.0 + tl.math.floor(pos_val / orig_max_pe))).to(out_dtype).to(tl.float32)

    nope_off = tl.arange(0, BLOCK_NOPE)
    nope_mask = nope_off < d_nope
    q_nope = tl.load(q_ptr + q_row + nope_off, mask=nope_mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + q_row + nope_off, (q_nope * scale).to(out_dtype), mask=nope_mask)

    j = tl.arange(0, BLOCK_ROPE_HALF)
    j_mask = j < half_rope
    if INTERLEAVE:
        q1 = tl.load(q_ptr + q_row + d_nope + 2 * j, mask=j_mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + q_row + d_nope + 2 * j + 1, mask=j_mask, other=0.0).to(tl.float32)
        c = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        r1 = (q1 * c - q2 * s).to(out_dtype).to(tl.float32)
        r2 = (q2 * c + q1 * s).to(out_dtype).to(tl.float32)
    else:
        q1 = tl.load(q_ptr + q_row + d_nope + j, mask=j_mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + q_row + d_nope + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        r1 = (q1 * c1 - q2 * s1).to(out_dtype).to(tl.float32)
        r2 = (q2 * c2 + q1 * s2).to(out_dtype).to(tl.float32)
    tl.store(out_ptr + q_row + d_nope + j, (r1 * scale).to(out_dtype), mask=j_mask)
    tl.store(out_ptr + q_row + d_nope + half_rope + j, (r2 * scale).to(out_dtype), mask=j_mask)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "num_heads",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
        "pos_b_stride",
        "pos_s_stride",
    ]
)
def _mla_q_rope_scale_bwd_kernel(
    dy_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dq_ptr,
    n_tokens,
    seq_len,
    num_heads,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    pos_b_stride,
    pos_s_stride,
    d_nope,
    d_rope,
    beta,
    orig_max_pe,
    INTERLEAVE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE_HALF: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    token = pid // num_heads
    if token >= n_tokens:
        return
    batch_idx = token // seq_len
    seq_idx = token - batch_idx * seq_len
    d_q = d_nope + d_rope
    half_rope = d_rope // 2
    q_row = pid * d_q
    cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
    sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride
    pos_off = batch_idx * pos_b_stride + seq_idx * pos_s_stride
    out_dtype = dq_ptr.dtype.element_ty

    pos_val = tl.load(pos_ptr + pos_off).to(tl.float32)
    scale = (1.0 + beta * tl.math.log(1.0 + tl.math.floor(pos_val / orig_max_pe))).to(out_dtype).to(tl.float32)

    nope_off = tl.arange(0, BLOCK_NOPE)
    nope_mask = nope_off < d_nope
    dy_nope = tl.load(dy_ptr + q_row + nope_off, mask=nope_mask, other=0.0).to(tl.float32)
    tl.store(dq_ptr + q_row + nope_off, (dy_nope * scale).to(out_dtype), mask=nope_mask)

    j = tl.arange(0, BLOCK_ROPE_HALF)
    j_mask = j < half_rope
    dy1 = (tl.load(dy_ptr + q_row + d_nope + j, mask=j_mask, other=0.0).to(tl.float32) * scale).to(out_dtype)
    dy2 = (tl.load(dy_ptr + q_row + d_nope + half_rope + j, mask=j_mask, other=0.0).to(tl.float32) * scale).to(
        out_dtype
    )
    dy1_f, dy2_f = dy1.to(tl.float32), dy2.to(tl.float32)
    if INTERLEAVE:
        c = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        dq1 = (dy1_f * c + dy2_f * s).to(out_dtype)
        dq2 = (-dy1_f * s + dy2_f * c).to(out_dtype)
        tl.store(dq_ptr + q_row + d_nope + 2 * j, dq1, mask=j_mask)
        tl.store(dq_ptr + q_row + d_nope + 2 * j + 1, dq2, mask=j_mask)
    else:
        c1 = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        dq1 = (dy1_f * c1 + dy2_f * s2).to(out_dtype)
        dq2 = (-dy1_f * s1 + dy2_f * c2).to(out_dtype)
        tl.store(dq_ptr + q_row + d_nope + j, dq1, mask=j_mask)
        tl.store(dq_ptr + q_row + d_nope + half_rope + j, dq2, mask=j_mask)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "num_heads",
        "kr_b_stride",
        "kr_s_stride",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
    ]
)
def _mla_kv_rope_expand_fwd_kernel(
    kv_b_ptr,
    k_rot_ptr,
    cos_ptr,
    sin_ptr,
    k_out_ptr,
    v_out_ptr,
    n_tokens,
    seq_len,
    num_heads,
    kr_b_stride,
    kr_s_stride,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    d_nope,
    d_rope,
    d_v,
    INTERLEAVE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE_HALF: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head_start = tl.program_id(1).to(tl.int64) * HEAD_TILE
    if token >= n_tokens or head_start >= num_heads:
        return
    batch_idx = token // seq_len
    seq_idx = token - batch_idx * seq_len
    half_rope = d_rope // 2
    d_kv = d_nope + d_v
    d_k = d_nope + d_rope
    kr_row = batch_idx * kr_b_stride + seq_idx * kr_s_stride
    cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
    sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride
    out_dtype = k_out_ptr.dtype.element_ty

    j = tl.arange(0, BLOCK_ROPE_HALF)
    j_mask = j < half_rope
    if INTERLEAVE:
        k1 = tl.load(k_rot_ptr + kr_row + 2 * j, mask=j_mask, other=0.0).to(tl.float32)
        k2 = tl.load(k_rot_ptr + kr_row + 2 * j + 1, mask=j_mask, other=0.0).to(tl.float32)
        c = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        kr1 = (k1 * c - k2 * s).to(out_dtype)
        kr2 = (k2 * c + k1 * s).to(out_dtype)
    else:
        k1 = tl.load(k_rot_ptr + kr_row + j, mask=j_mask, other=0.0).to(tl.float32)
        k2 = tl.load(k_rot_ptr + kr_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        kr1 = (k1 * c1 - k2 * s1).to(out_dtype)
        kr2 = (k2 * c2 + k1 * s2).to(out_dtype)

    nope_off = tl.arange(0, BLOCK_NOPE)
    nope_mask = nope_off < d_nope
    v_off = tl.arange(0, BLOCK_V)
    v_mask = v_off < d_v

    head_end = tl.minimum(head_start + HEAD_TILE, num_heads)
    head_base = token * num_heads
    for h in range(head_start, head_end):
        idx = head_base + h
        kv_row = idx * d_kv
        k_row = idx * d_k
        v_row = idx * d_v
        k_nope = tl.load(kv_b_ptr + kv_row + nope_off, mask=nope_mask)
        tl.store(k_out_ptr + k_row + nope_off, k_nope, mask=nope_mask)
        tl.store(k_out_ptr + k_row + d_nope + j, kr1, mask=j_mask)
        tl.store(k_out_ptr + k_row + d_nope + half_rope + j, kr2, mask=j_mask)
        v_vals = tl.load(kv_b_ptr + kv_row + d_nope + v_off, mask=v_mask)
        tl.store(v_out_ptr + v_row + v_off, v_vals, mask=v_mask)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "num_heads",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
    ]
)
def _mla_kv_rope_expand_bwd_kernel(
    dk_ptr,
    dv_ptr,
    cos_ptr,
    sin_ptr,
    dkv_b_ptr,
    dk_rot_ptr,
    n_tokens,
    seq_len,
    num_heads,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    d_nope,
    d_rope,
    d_v,
    INTERLEAVE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE_HALF: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    if token >= n_tokens:
        return
    batch_idx = token // seq_len
    seq_idx = token - batch_idx * seq_len
    half_rope = d_rope // 2
    d_kv = d_nope + d_v
    d_k = d_nope + d_rope
    cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
    sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride
    dk_rot_row = token * d_rope
    out_dtype = dk_rot_ptr.dtype.element_ty

    nope_off = tl.arange(0, BLOCK_NOPE)
    nope_mask = nope_off < d_nope
    j = tl.arange(0, BLOCK_ROPE_HALF)
    j_mask = j < half_rope
    v_off = tl.arange(0, BLOCK_V)
    v_mask = v_off < d_v

    acc1 = tl.zeros((BLOCK_ROPE_HALF,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_ROPE_HALF,), dtype=tl.float32)

    head_base = token * num_heads
    for h in range(0, num_heads):
        idx = head_base + h
        kv_row = idx * d_kv
        k_row = idx * d_k
        v_row = idx * d_v
        dk_nope = tl.load(dk_ptr + k_row + nope_off, mask=nope_mask)
        tl.store(dkv_b_ptr + kv_row + nope_off, dk_nope, mask=nope_mask)
        dv_vals = tl.load(dv_ptr + v_row + v_off, mask=v_mask)
        tl.store(dkv_b_ptr + kv_row + d_nope + v_off, dv_vals, mask=v_mask)
        acc1 += tl.load(dk_ptr + k_row + d_nope + j, mask=j_mask, other=0.0).to(tl.float32)
        acc2 += tl.load(dk_ptr + k_row + d_nope + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)

    if INTERLEAVE:
        c = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        dk1 = (acc1 * c + acc2 * s).to(out_dtype)
        dk2 = (-acc1 * s + acc2 * c).to(out_dtype)
        tl.store(dk_rot_ptr + dk_rot_row + 2 * j, dk1, mask=j_mask)
        tl.store(dk_rot_ptr + dk_rot_row + 2 * j + 1, dk2, mask=j_mask)
    else:
        c1 = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + sin_row + half_rope + j, mask=j_mask, other=0.0).to(tl.float32)
        dk1 = (acc1 * c1 + acc2 * s2).to(out_dtype)
        dk2 = (-acc1 * s1 + acc2 * c2).to(out_dtype)
        tl.store(dk_rot_ptr + dk_rot_row + j, dk1, mask=j_mask)
        tl.store(dk_rot_ptr + dk_rot_row + half_rope + j, dk2, mask=j_mask)


def _prepare_bs_strides(tensor: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Keep a ``[B_or_1, S, ...]`` tensor zero-copy when its inner dim is contiguous, returning ``(tensor, b_stride,
    s_stride)`` with ``b_stride=0`` for broadcast batch-1 inputs."""
    t = tensor if tensor.stride(-1) == 1 else tensor.contiguous()
    if t.ndim == 1:
        return t, 0, t.stride(0)
    return t, (0 if t.shape[0] == 1 else t.stride(0)), t.stride(1)


class _MlaQRopeScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        d_nope: int,
        d_rope: int,
        beta: float,
        orig_max_pe: int,
        interleave: bool,
    ) -> torch.Tensor:
        batch_size, seq_len, num_heads, _ = q.shape
        n_tokens = batch_size * seq_len
        q_c = q.contiguous()
        cos_t, cos_b_s, cos_s_s = _prepare_bs_strides(cos)
        sin_t, sin_b_s, sin_s_s = _prepare_bs_strides(sin)
        pos_t, pos_b_s, pos_s_s = _prepare_bs_strides(position_ids)
        out = torch.empty_like(q_c)
        _mla_q_rope_scale_fwd_kernel[(n_tokens * num_heads,)](
            q_c,
            cos_t,
            sin_t,
            pos_t,
            out,
            n_tokens,
            seq_len,
            num_heads,
            cos_b_s,
            cos_s_s,
            sin_b_s,
            sin_s_s,
            pos_b_s,
            pos_s_s,
            d_nope,
            d_rope,
            float(beta),
            float(orig_max_pe),
            INTERLEAVE=interleave,
            BLOCK_NOPE=triton.next_power_of_2(d_nope),
            BLOCK_ROPE_HALF=triton.next_power_of_2(d_rope // 2),
            num_warps=2,
        )
        ctx.save_for_backward(cos_t, sin_t, pos_t)
        ctx.strides = (cos_b_s, cos_s_s, sin_b_s, sin_s_s, pos_b_s, pos_s_s)
        ctx.dims = (d_nope, d_rope, float(beta), float(orig_max_pe), interleave)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        cos_t, sin_t, pos_t = ctx.saved_tensors
        cos_b_s, cos_s_s, sin_b_s, sin_s_s, pos_b_s, pos_s_s = ctx.strides
        d_nope, d_rope, beta, orig_max_pe, interleave = ctx.dims
        batch_size, seq_len, num_heads, _ = grad_out.shape
        n_tokens = batch_size * seq_len
        dy = grad_out.contiguous()
        dq = torch.empty_like(dy)
        _mla_q_rope_scale_bwd_kernel[(n_tokens * num_heads,)](
            dy,
            cos_t,
            sin_t,
            pos_t,
            dq,
            n_tokens,
            seq_len,
            num_heads,
            cos_b_s,
            cos_s_s,
            sin_b_s,
            sin_s_s,
            pos_b_s,
            pos_s_s,
            d_nope,
            d_rope,
            beta,
            orig_max_pe,
            INTERLEAVE=interleave,
            BLOCK_NOPE=triton.next_power_of_2(d_nope),
            BLOCK_ROPE_HALF=triton.next_power_of_2(d_rope // 2),
            num_warps=2,
        )
        return dq, None, None, None, None, None, None, None, None


class _MlaKvRopeExpand(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        kv_b: torch.Tensor,
        k_rot: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        d_nope: int,
        d_rope: int,
        d_v: int,
        interleave: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, num_heads, _ = kv_b.shape
        n_tokens = batch_size * seq_len
        kv_b_c = kv_b.contiguous()
        k_rot_t, kr_b_s, kr_s_s = _prepare_bs_strides(k_rot)
        cos_t, cos_b_s, cos_s_s = _prepare_bs_strides(cos)
        sin_t, sin_b_s, sin_s_s = _prepare_bs_strides(sin)
        k_out = kv_b_c.new_empty(batch_size, seq_len, num_heads, d_nope + d_rope)
        v_out = kv_b_c.new_empty(batch_size, seq_len, num_heads, d_v)
        _mla_kv_rope_expand_fwd_kernel[(n_tokens, triton.cdiv(num_heads, _KV_HEAD_TILE))](
            kv_b_c,
            k_rot_t,
            cos_t,
            sin_t,
            k_out,
            v_out,
            n_tokens,
            seq_len,
            num_heads,
            kr_b_s,
            kr_s_s,
            cos_b_s,
            cos_s_s,
            sin_b_s,
            sin_s_s,
            d_nope,
            d_rope,
            d_v,
            INTERLEAVE=interleave,
            HEAD_TILE=_KV_HEAD_TILE,
            BLOCK_NOPE=triton.next_power_of_2(d_nope),
            BLOCK_ROPE_HALF=triton.next_power_of_2(d_rope // 2),
            BLOCK_V=triton.next_power_of_2(d_v),
            num_warps=2,
        )
        ctx.save_for_backward(cos_t, sin_t)
        ctx.strides = (cos_b_s, cos_s_s, sin_b_s, sin_s_s)
        ctx.dims = (d_nope, d_rope, d_v, interleave)
        ctx.k_rot_shape = k_rot.shape
        return k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_k: torch.Tensor, grad_v: torch.Tensor):
        cos_t, sin_t = ctx.saved_tensors
        cos_b_s, cos_s_s, sin_b_s, sin_s_s = ctx.strides
        d_nope, d_rope, d_v, interleave = ctx.dims
        batch_size, seq_len, num_heads, _ = grad_k.shape
        n_tokens = batch_size * seq_len
        dk = grad_k.contiguous()
        dv = grad_v.contiguous()
        dkv_b = dk.new_empty(batch_size, seq_len, num_heads, d_nope + d_v)
        dk_rot = dk.new_empty(n_tokens, d_rope)
        _mla_kv_rope_expand_bwd_kernel[(n_tokens,)](
            dk,
            dv,
            cos_t,
            sin_t,
            dkv_b,
            dk_rot,
            n_tokens,
            seq_len,
            num_heads,
            cos_b_s,
            cos_s_s,
            sin_b_s,
            sin_s_s,
            d_nope,
            d_rope,
            d_v,
            INTERLEAVE=interleave,
            BLOCK_NOPE=triton.next_power_of_2(d_nope),
            BLOCK_ROPE_HALF=triton.next_power_of_2(d_rope // 2),
            BLOCK_V=triton.next_power_of_2(d_v),
            num_warps=4,
        )
        return dkv_b, dk_rot.view(ctx.k_rot_shape), None, None, None, None, None, None


def mla_q_rope_scale(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    d_nope: int,
    d_rope: int,
    beta: float,
    orig_max_pe: int,
    interleave: bool,
) -> torch.Tensor:
    """Apply MLA rotary embedding to ``q[..., d_nope:]`` and llama-4 log scale across all channels in one BSHD pass."""
    return _MlaQRopeScale.apply(q, cos, sin, position_ids, d_nope, d_rope, beta, orig_max_pe, interleave)


def mla_kv_rope_expand(
    kv_b: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    d_nope: int,
    d_rope: int,
    d_v: int,
    interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate shared ``k_rot`` once per token and assemble contiguous BSHD ``(K, V)`` from ``kv_b``."""
    return _MlaKvRopeExpand.apply(kv_b, k_rot, cos, sin, d_nope, d_rope, d_v, interleave)


def warm_mla_rotary_kernels(
    device: torch.device,
    dtype: torch.dtype,
    num_heads: int,
    d_nope: int,
    d_rope: int,
    d_v: int,
    interleave: bool,
) -> None:
    """Compile forward and backward MLA rotary kernels for one token so no training step triggers JIT. Rank-local."""
    q = torch.zeros(1, 1, num_heads, d_nope + d_rope, device=device, dtype=dtype, requires_grad=True)
    kv_b = torch.zeros(1, 1, num_heads, d_nope + d_v, device=device, dtype=dtype, requires_grad=True)
    k_rot = torch.zeros(1, 1, d_rope, device=device, dtype=dtype, requires_grad=True)
    cos = torch.ones(1, 1, d_rope, device=device, dtype=dtype)
    sin = torch.zeros(1, 1, d_rope, device=device, dtype=dtype)
    pos = torch.zeros(1, 1, device=device, dtype=torch.long)
    q_out = mla_q_rope_scale(
        q, cos, sin, pos, d_nope=d_nope, d_rope=d_rope, beta=0.1, orig_max_pe=16384, interleave=interleave
    )
    k_out, v_out = mla_kv_rope_expand(
        kv_b, k_rot, cos, sin, d_nope=d_nope, d_rope=d_rope, d_v=d_v, interleave=interleave
    )
    loss = q_out.sum() + k_out.sum() + v_out.sum()
    torch.autograd.grad(loss, (q, kv_b, k_rot))
