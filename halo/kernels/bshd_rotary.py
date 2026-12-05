"""In-place BSHD half-width rotary embedding Triton kernel for Q and K in one launch. Computes in ``cos.dtype``
(native bf16 when ``cos`` is bf16) to match Liger/upstream bf16 rounding while keeping contiguous BSHD layout for
zero-copy FlashAttention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_HEAD_TILE = 16
_MAX_HALF_DIM = 256


@triton.jit
def _rotate_bshd_tile_inplace(
    ptr,
    token,
    stride_t,
    col_offset,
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
    rows = token * stride_t + col_offset + heads * d_head
    j = tl.arange(0, BLOCK_HALF)
    if EVEN_HALF:
        mask = tl.broadcast_to(h_mask[:, None], (HEAD_TILE, BLOCK_HALF))
    else:
        mask = h_mask[:, None] & (j < half_dim)[None, :]
    out_dtype = ptr.dtype.element_ty

    p1 = ptr + rows[:, None] + j[None, :]
    p2 = ptr + rows[:, None] + half_dim + j[None, :]
    c_dtype = c.dtype
    c_f = c.to(tl.float32)
    s_f = s.to(tl.float32)
    x1 = tl.load(p1, mask=mask, other=0.0, eviction_policy="evict_first").to(c_dtype).to(tl.float32)
    x2 = tl.load(p2, mask=mask, other=0.0, eviction_policy="evict_first").to(c_dtype).to(tl.float32)

    # Match LigerRopeFunction's native cos.dtype rounding (round each product before add/sub) to avoid bf16 routing
    # flips while staying portable across CUDA PTX and TRITON_INTERPRET.
    p_x1c = (x1 * c_f[None, :]).to(c_dtype).to(tl.float32)
    p_x2s = (x2 * s_f[None, :]).to(c_dtype).to(tl.float32)
    p_x2c = (x2 * c_f[None, :]).to(c_dtype).to(tl.float32)
    p_x1s = (x1 * s_f[None, :]).to(c_dtype).to(tl.float32)

    if IS_BACKWARD:
        y1 = (p_x1c + p_x2s).to(c_dtype)
        y2 = (p_x2c - p_x1s).to(c_dtype)
    else:
        y1 = (p_x1c - p_x2s).to(c_dtype)
        y2 = (p_x2c + p_x1s).to(c_dtype)

    tl.store(p1, y1.to(out_dtype), mask=mask, eviction_policy="evict_first")
    tl.store(p2, y2.to(out_dtype), mask=mask, eviction_policy="evict_first")


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "n_heads_q",
        "n_heads_k",
        "q_tiles",
        "q_stride_t",
        "k_stride_t",
        "k_col_offset",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
    ]
)
def _bshd_rotary_qk_inplace_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    n_tokens,
    seq_len,
    n_heads_q,
    n_heads_k,
    q_tiles,
    q_stride_t,
    k_stride_t,
    k_col_offset,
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
        c = tl.load(cos_ptr + cos_row + j)
        s = tl.load(sin_ptr + sin_row + j)
    else:
        j_mask = j < half_dim
        c = tl.load(cos_ptr + cos_row + j, mask=j_mask, other=0.0)
        s = tl.load(sin_ptr + sin_row + j, mask=j_mask, other=0.0)

    if tile < q_tiles:
        _rotate_bshd_tile_inplace(
            q_ptr,
            token,
            q_stride_t,
            0,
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
        _rotate_bshd_tile_inplace(
            k_ptr,
            token,
            k_stride_t,
            k_col_offset,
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


def _ensure_mutable_contiguous(x: torch.Tensor) -> torch.Tensor:
    if x.is_contiguous() and 0 not in x.stride():
        return x
    return x.contiguous()


def _launch_inplace(
    q_buf: torch.Tensor,
    k_buf: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    batch: int,
    seq_len: int,
    n_heads_q: int,
    n_heads_k: int,
    d_head: int,
    q_stride_t: int,
    k_stride_t: int,
    k_col_offset: int,
    is_backward: bool,
) -> None:
    n_tokens = batch * seq_len
    if n_tokens == 0 or (n_heads_q == 0 and n_heads_k == 0):
        return
    cos, sin, cos_b_stride, cos_s_stride, sin_b_stride, sin_s_stride = _normalize_cos_sin(cos, sin)
    half_dim = d_head // 2
    block_half = triton.next_power_of_2(half_dim)
    q_tiles = triton.cdiv(n_heads_q, _HEAD_TILE) if n_heads_q > 0 else 0
    k_tiles = triton.cdiv(n_heads_k, _HEAD_TILE) if n_heads_k > 0 else 0
    num_warps = 4 if block_half <= 64 else 8

    _bshd_rotary_qk_inplace_kernel[(n_tokens, q_tiles + k_tiles)](
        q_buf,
        k_buf,
        cos,
        sin,
        n_tokens,
        seq_len,
        n_heads_q,
        n_heads_k,
        q_tiles,
        q_stride_t,
        k_stride_t,
        k_col_offset,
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


class _BSHDQKVHalfRotaryInPlace(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        n_heads_q: int,
        n_heads_k: int,
        head_dim: int,
    ) -> torch.Tensor:
        qkv = _ensure_mutable_contiguous(qkv)
        batch, seq_len, total_dim = qkv.shape
        _launch_inplace(
            qkv,
            qkv,
            cos,
            sin,
            batch=batch,
            seq_len=seq_len,
            n_heads_q=n_heads_q,
            n_heads_k=n_heads_k,
            d_head=head_dim,
            q_stride_t=total_dim,
            k_stride_t=total_dim,
            k_col_offset=n_heads_q * head_dim,
            is_backward=False,
        )
        ctx.save_for_backward(cos, sin)
        ctx.n_heads_q = n_heads_q
        ctx.n_heads_k = n_heads_k
        ctx.head_dim = head_dim
        ctx.mark_dirty(qkv)
        return qkv

    @staticmethod
    @once_differentiable
    def backward(ctx, dqkv: torch.Tensor | None):
        if dqkv is None:
            return None, None, None, None, None, None
        cos, sin = ctx.saved_tensors
        dqkv = _ensure_mutable_contiguous(dqkv)
        batch, seq_len, total_dim = dqkv.shape
        _launch_inplace(
            dqkv,
            dqkv,
            cos,
            sin,
            batch=batch,
            seq_len=seq_len,
            n_heads_q=ctx.n_heads_q,
            n_heads_k=ctx.n_heads_k,
            d_head=ctx.head_dim,
            q_stride_t=total_dim,
            k_stride_t=total_dim,
            k_col_offset=ctx.n_heads_q * ctx.head_dim,
            is_backward=True,
        )
        return dqkv, None, None, None, None, None


class _BSHDQKHalfRotaryInPlace(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = _ensure_mutable_contiguous(q)
        k = _ensure_mutable_contiguous(k)
        batch, seq_len, n_heads_q, d_head = q.shape
        n_heads_k = k.shape[2]
        _launch_inplace(
            q,
            k,
            cos,
            sin,
            batch=batch,
            seq_len=seq_len,
            n_heads_q=n_heads_q,
            n_heads_k=n_heads_k,
            d_head=d_head,
            q_stride_t=n_heads_q * d_head,
            k_stride_t=n_heads_k * d_head,
            k_col_offset=0,
            is_backward=False,
        )
        ctx.save_for_backward(cos, sin)
        ctx.mark_dirty(q, k)
        return q, k

    @staticmethod
    @once_differentiable
    def backward(ctx, dq: torch.Tensor | None, dk: torch.Tensor | None):
        if dq is None and dk is None:
            return None, None, None, None
        cos, sin = ctx.saved_tensors
        if dq is not None and dk is not None:
            dq = _ensure_mutable_contiguous(dq)
            dk = _ensure_mutable_contiguous(dk)
            batch, seq_len, n_heads_q, d_head = dq.shape
            n_heads_k = dk.shape[2]
            _launch_inplace(
                dq,
                dk,
                cos,
                sin,
                batch=batch,
                seq_len=seq_len,
                n_heads_q=n_heads_q,
                n_heads_k=n_heads_k,
                d_head=d_head,
                q_stride_t=n_heads_q * d_head,
                k_stride_t=n_heads_k * d_head,
                k_col_offset=0,
                is_backward=True,
            )
            return dq, dk, None, None
        if dq is not None:
            dq = _ensure_mutable_contiguous(dq)
            batch, seq_len, n_heads_q, d_head = dq.shape
            _launch_inplace(
                dq,
                dq,
                cos,
                sin,
                batch=batch,
                seq_len=seq_len,
                n_heads_q=n_heads_q,
                n_heads_k=0,
                d_head=d_head,
                q_stride_t=n_heads_q * d_head,
                k_stride_t=0,
                k_col_offset=0,
                is_backward=True,
            )
            return dq, None, None, None
        dk = _ensure_mutable_contiguous(dk)
        batch, seq_len, n_heads_k, d_head = dk.shape
        _launch_inplace(
            dk,
            dk,
            cos,
            sin,
            batch=batch,
            seq_len=seq_len,
            n_heads_q=0,
            n_heads_k=n_heads_k,
            d_head=d_head,
            q_stride_t=0,
            k_stride_t=n_heads_k * d_head,
            k_col_offset=0,
            is_backward=True,
        )
        return None, dk, None, None


def _supports_cos_sin(
    batch: int,
    seq_len: int,
    d_head: int,
    device: torch.device,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    half_dim = d_head // 2
    if d_head <= 0 or d_head % 2 != 0 or half_dim > _MAX_HALF_DIM:
        return False
    if cos.ndim not in (2, 3) or sin.shape != cos.shape:
        return False
    if cos.shape[-1] not in (half_dim, d_head):
        return False
    if cos.ndim == 2:
        if cos.shape[0] != seq_len:
            return False
    elif cos.shape[0] not in (1, batch) or cos.shape[1] != seq_len:
        return False
    if cos.dtype not in (torch.bfloat16, torch.float16, torch.float32) or sin.dtype != cos.dtype:
        return False
    if cos.device != device or sin.device != device:
        return False
    return not (cos.requires_grad or sin.requires_grad)


def supports_bshd_qkv_rotary(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads_q: int,
    n_heads_k: int,
    head_dim: int,
) -> bool:
    """True when packed BSHD ``qkv`` and ``cos``/``sin`` satisfy the in-place fused QKV rotary contract."""
    if torch.compiler.is_compiling() or qkv.ndim != 3:
        return False
    if qkv.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if n_heads_q < 0 or n_heads_k < 0 or (n_heads_q + n_heads_k) * head_dim > qkv.shape[-1]:
        return False
    return _supports_cos_sin(qkv.shape[0], qkv.shape[1], head_dim, qkv.device, cos, sin)


def supports_bshd_qk_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    """True when separate BSHD ``q``/``k`` and ``cos``/``sin`` satisfy the in-place Q+K rotary contract."""
    if torch.compiler.is_compiling() or q.ndim != 4 or k.ndim != 4:
        return False
    if q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        return False
    if q.dtype != k.dtype or q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if q.device != k.device:
        return False
    return _supports_cos_sin(q.shape[0], q.shape[1], q.shape[-1], q.device, cos, sin)


def bshd_qkv_half_rotary_inplace(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads_q: int,
    n_heads_k: int,
    head_dim: int,
) -> torch.Tensor:
    """Rotate Q and K slices of packed ``[B, S, (H_q+H_k+H_v)*D]`` ``qkv`` in-place in one launch."""
    if not torch.is_grad_enabled() or not qkv.requires_grad:
        qkv = _ensure_mutable_contiguous(qkv)
        batch, seq_len, total_dim = qkv.shape
        _launch_inplace(
            qkv,
            qkv,
            cos,
            sin,
            batch=batch,
            seq_len=seq_len,
            n_heads_q=n_heads_q,
            n_heads_k=n_heads_k,
            d_head=head_dim,
            q_stride_t=total_dim,
            k_stride_t=total_dim,
            k_col_offset=n_heads_q * head_dim,
            is_backward=False,
        )
        return qkv
    return _BSHDQKVHalfRotaryInPlace.apply(qkv, cos, sin, n_heads_q, n_heads_k, head_dim)


def bshd_qk_half_rotary_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate BSHD ``q`` and ``k`` in-place in one launch, preserving contiguous BSHD layout."""
    if not torch.is_grad_enabled() or not (q.requires_grad or k.requires_grad):
        q = _ensure_mutable_contiguous(q)
        k = _ensure_mutable_contiguous(k)
        batch, seq_len, n_heads_q, d_head = q.shape
        n_heads_k = k.shape[2]
        _launch_inplace(
            q,
            k,
            cos,
            sin,
            batch=batch,
            seq_len=seq_len,
            n_heads_q=n_heads_q,
            n_heads_k=n_heads_k,
            d_head=d_head,
            q_stride_t=n_heads_q * d_head,
            k_stride_t=n_heads_k * d_head,
            k_col_offset=0,
            is_backward=False,
        )
        return q, k
    return _BSHDQKHalfRotaryInPlace.apply(q, k, cos, sin)
