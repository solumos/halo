"""Fused BSHD half-width rotary embedding Triton kernel for Q and K in one launch. Emits contiguous BSHD so
``.transpose(1, 2)`` presents BHSD to attention interfaces and flash kernels recover contiguous BSHD zero-copy
in both forward and backward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_HEAD_TILE = 16
_MAX_HALF_DIM = 256


@triton.jit
def _rotate_bshd_tile(
    in_ptr,
    out_ptr,
    token,
    head_start,
    num_heads,
    half_dim,
    c,
    s,
    IS_BACKWARD: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    heads = head_start + tl.arange(0, HEAD_TILE)
    h_mask = heads < num_heads
    d_head = half_dim * 2
    rows = (token * num_heads + heads) * d_head
    j = tl.arange(0, BLOCK_HALF)
    if EVEN_HALF:
        mask = tl.broadcast_to(h_mask[:, None], (HEAD_TILE, BLOCK_HALF))
    else:
        mask = h_mask[:, None] & (j < half_dim)[None, :]
    out_dtype = out_ptr.dtype.element_ty

    x1 = tl.load(in_ptr + rows[:, None] + j[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    x2 = tl.load(
        in_ptr + rows[:, None] + half_dim + j[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)

    if IS_BACKWARD:
        y1 = x1 * c[None, :] + x2 * s[None, :]
        y2 = x2 * c[None, :] - x1 * s[None, :]
    else:
        y1 = x1 * c[None, :] - x2 * s[None, :]
        y2 = x2 * c[None, :] + x1 * s[None, :]

    tl.store(out_ptr + rows[:, None] + j[None, :], y1.to(out_dtype), mask=mask, eviction_policy="evict_first")
    tl.store(
        out_ptr + rows[:, None] + half_dim + j[None, :], y2.to(out_dtype), mask=mask, eviction_policy="evict_first"
    )


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "n_heads_q",
        "n_heads_k",
        "q_tiles",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
    ]
)
def _bshd_rotary_qk_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    n_tokens,
    seq_len,
    n_heads_q,
    n_heads_k,
    q_tiles,
    half_dim,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    IS_BACKWARD: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    if token >= n_tokens:
        return
    batch_idx = token // seq_len
    seq_idx = token - batch_idx * seq_len
    cos_row = batch_idx * cos_b_stride + seq_idx * cos_s_stride
    sin_row = batch_idx * sin_b_stride + seq_idx * sin_s_stride

    j = tl.arange(0, BLOCK_HALF)
    if EVEN_HALF:
        c = tl.load(cos_ptr + cos_row + j).to(tl.float32)
        s = tl.load(sin_ptr + sin_row + j).to(tl.float32)
    else:
        j_mask = j < half_dim
        c = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0).to(tl.float32)

    if tile < q_tiles:
        _rotate_bshd_tile(
            q_ptr,
            q_out_ptr,
            token,
            tile * HEAD_TILE,
            n_heads_q,
            half_dim,
            c,
            s,
            IS_BACKWARD=IS_BACKWARD,
            EVEN_HALF=EVEN_HALF,
            HEAD_TILE=HEAD_TILE,
            BLOCK_HALF=BLOCK_HALF,
        )
    else:
        _rotate_bshd_tile(
            k_ptr,
            k_out_ptr,
            token,
            (tile - q_tiles) * HEAD_TILE,
            n_heads_k,
            half_dim,
            c,
            s,
            IS_BACKWARD=IS_BACKWARD,
            EVEN_HALF=EVEN_HALF,
            HEAD_TILE=HEAD_TILE,
            BLOCK_HALF=BLOCK_HALF,
        )


def _normalize_cos_sin(cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int]:
    if cos.ndim == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    if cos.stride(-1) != 1:
        cos = cos.contiguous()
    if sin.stride(-1) != 1:
        sin = sin.contiguous()
    cos_b_stride = 0 if cos.shape[0] == 1 else cos.stride(0)
    sin_b_stride = 0 if sin.shape[0] == 1 else sin.stride(0)
    return cos, sin, cos_b_stride, cos.stride(1), sin_b_stride, sin.stride(1)


def _ensure_contiguous_bshd(x: torch.Tensor) -> torch.Tensor:
    if x.is_contiguous() and 0 not in x.stride():
        return x
    return x.contiguous()


def _launch_bshd_rotary_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    is_backward: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    q = _ensure_contiguous_bshd(q)
    k = _ensure_contiguous_bshd(k)
    cos, sin, cos_b_stride, cos_s_stride, sin_b_stride, sin_s_stride = _normalize_cos_sin(cos, sin)

    batch, seq_len, n_heads_q, d_head = q.shape
    n_heads_k = k.shape[2]
    half_dim = d_head // 2
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)

    n_tokens = batch * seq_len
    if n_tokens == 0 or (n_heads_q == 0 and n_heads_k == 0):
        return q_out, k_out

    block_half = triton.next_power_of_2(half_dim)
    q_tiles = triton.cdiv(n_heads_q, _HEAD_TILE) if n_heads_q > 0 else 0
    k_tiles = triton.cdiv(n_heads_k, _HEAD_TILE) if n_heads_k > 0 else 0
    num_warps = 4 if block_half <= 64 else 8

    _bshd_rotary_qk_kernel[(n_tokens, q_tiles + k_tiles)](
        q,
        k,
        cos,
        sin,
        q_out,
        k_out,
        n_tokens,
        seq_len,
        n_heads_q,
        n_heads_k,
        q_tiles,
        half_dim,
        cos_b_stride,
        cos_s_stride,
        sin_b_stride,
        sin_s_stride,
        IS_BACKWARD=is_backward,
        EVEN_HALF=(half_dim == block_half),
        HEAD_TILE=_HEAD_TILE,
        BLOCK_HALF=block_half,
        num_warps=num_warps,
    )
    return q_out, k_out


class _BSHDHalfRotaryQK(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_out, k_out = _launch_bshd_rotary_qk(q, k, cos, sin, is_backward=False)
        ctx.save_for_backward(cos, sin)
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, dq: torch.Tensor | None, dk: torch.Tensor | None):
        if dq is None and dk is None:
            return None, None, None, None
        cos, sin = ctx.saved_tensors
        if dq is not None and dk is not None:
            dq_in, dk_in = _launch_bshd_rotary_qk(dq, dk, cos, sin, is_backward=True)
            return dq_in, dk_in, None, None
        if dq is not None:
            empty_k = dq.new_empty((dq.shape[0], dq.shape[1], 0, dq.shape[3]))
            dq_in, _ = _launch_bshd_rotary_qk(dq, empty_k, cos, sin, is_backward=True)
            return dq_in, None, None, None
        empty_q = dk.new_empty((dk.shape[0], dk.shape[1], 0, dk.shape[3]))
        _, dk_in = _launch_bshd_rotary_qk(empty_q, dk, cos, sin, is_backward=True)
        return None, dk_in, None, None


def supports_bshd_half_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    """True when ``q`` and ``k`` (contiguous-friendly BSHD) and ``cos``/``sin`` satisfy the fused kernel contract."""
    if torch.compiler.is_compiling():
        return False
    if q.ndim != 4 or k.ndim != 4 or cos.ndim not in (2, 3) or sin.shape != cos.shape:
        return False
    if q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        return False
    d_head = q.shape[-1]
    half_dim = d_head // 2
    if d_head <= 0 or d_head % 2 != 0 or half_dim > _MAX_HALF_DIM:
        return False
    if cos.shape[-1] not in (half_dim, d_head):
        return False
    if cos.ndim == 2:
        if cos.shape[0] != q.shape[1]:
            return False
    elif cos.shape[0] not in (1, q.shape[0]) or cos.shape[1] != q.shape[1]:
        return False
    if q.dtype != k.dtype or q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if cos.dtype not in (torch.bfloat16, torch.float16, torch.float32) or sin.dtype != cos.dtype:
        return False
    if q.device != k.device or cos.device != q.device or sin.device != q.device:
        return False
    return not (cos.requires_grad or sin.requires_grad)


def bshd_half_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply half-width rotary embedding to BSHD ``q`` and ``k`` in one Triton launch, returning contiguous BSHD."""
    if not torch.is_grad_enabled() or not (q.requires_grad or k.requires_grad):
        return _launch_bshd_rotary_qk(q, k, cos, sin, is_backward=False)
    return _BSHDHalfRotaryQK.apply(q, k, cos, sin)
