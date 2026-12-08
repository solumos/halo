"""Single-launch Triton rotary position embeddings supporting full, leading-partial, half-width cos/sin (GptOss), and
interleaved-in ``rotate_half`` layouts for single-tensor (Gemma 4) and fused Q/K pairs while preserving BSHD memory
layout for zero-copy FlashAttention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_MAX_ROTARY_DIM = 512
_MAX_HEAD_DIM = 1024
_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MULTI_TOKEN_MIN_TOKENS = 2048
_MULTI_TOKEN_FACTOR = 4


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_tokens",
        "h_q",
        "h_k",
        "q_blocks",
        "q_sb",
        "q_sh",
        "q_ss",
        "oq_sb",
        "oq_sh",
        "oq_ss",
        "k_sb",
        "k_sh",
        "k_ss",
        "ok_sb",
        "ok_sh",
        "ok_ss",
        "cos_sb",
        "cos_ss",
        "sin_sb",
        "sin_ss",
    ]
)
def _rotary_qk_kernel(
    q_ptr,
    k_ptr,
    out_q_ptr,
    out_k_ptr,
    cos_ptr,
    sin_ptr,
    seq_len,
    n_tokens,
    h_q,
    h_k,
    q_blocks,
    q_sb,
    q_sh,
    q_ss,
    oq_sb,
    oq_sh,
    oq_ss,
    k_sb,
    k_sh,
    k_ss,
    ok_sb,
    ok_sh,
    ok_ss,
    cos_sb,
    cos_ss,
    sin_sb,
    sin_ss,
    rotary_half: tl.constexpr,
    pass_dim: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    TOKENS_PER_CTA: tl.constexpr,
    HAS_K: tl.constexpr,
    HAS_PASS: tl.constexpr,
    INTERLEAVED_IN: tl.constexpr,
    HALF_COS: tl.constexpr,
    IS_BWD: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    EVEN_H: tl.constexpr,
    EVEN_TOKENS: tl.constexpr,
    CONTIG_FULL: tl.constexpr,
):
    """Applies forward or backward ``rotate_half`` (split-half or coalesced interleaved-in) over
    ``[0, 2*rotary_half)`` and copies ``[2*rotary_half, head_dim)`` in one 2-D head/token-tiled pass."""
    bs0 = tl.program_id(0).to(tl.int64) * TOKENS_PER_CTA
    pid_h = tl.program_id(1)
    b = bs0 // seq_len
    s = bs0 - b * seq_len

    half_cols = tl.arange(0, BLOCK_HALF)
    if not EVEN_HALF:
        half_mask = half_cols < rotary_half

    is_q = (not HAS_K) or (pid_h < q_blocks)
    if is_q:
        in_ptr = q_ptr
        out_ptr = out_q_ptr
        h_base = pid_h * HEADS_PER_CTA
        h_lim = h_q
        in_sb = q_sb
        in_sh = q_sh
        in_ss = q_ss
        out_sb = oq_sb
        out_sh = oq_sh
        out_ss = oq_ss
    else:
        in_ptr = k_ptr
        out_ptr = out_k_ptr
        h_base = (pid_h - q_blocks) * HEADS_PER_CTA
        h_lim = h_k
        in_sb = k_sb
        in_sh = k_sh
        in_ss = k_ss
        out_sb = ok_sb
        out_sh = ok_sh
        out_ss = ok_ss

    heads = h_base + tl.arange(0, HEADS_PER_CTA)
    heads_i64 = heads[:, None].to(tl.int64)
    head_in_off = heads_i64 * in_sh
    head_out_off = heads_i64 * out_sh
    if (not EVEN_H) or (not EVEN_HALF) or HAS_PASS:
        h_mask = heads < h_lim
    if INTERLEAVED_IN or CONTIG_FULL:
        rot_cols = tl.arange(0, 2 * BLOCK_HALF)
    if HAS_PASS:
        rot_dim = 2 * rotary_half
        pass_cols = tl.arange(0, BLOCK_PASS)
        pass_mask_2d = h_mask[:, None] & (pass_cols < pass_dim)[None, :]

    for t in tl.static_range(TOKENS_PER_CTA):
        bs = bs0 + t
        if EVEN_TOKENS or (bs < n_tokens):
            cos_base = b * cos_sb + s * cos_ss
            sin_base = b * sin_sb + s * sin_ss
            if EVEN_HALF:
                cos1 = tl.load(cos_ptr + cos_base + half_cols).to(tl.float32)
                sin1 = tl.load(sin_ptr + sin_base + half_cols).to(tl.float32)
                if INTERLEAVED_IN or HALF_COS:
                    cos2 = cos1
                    sin2 = sin1
                else:
                    cos2 = tl.load(cos_ptr + cos_base + rotary_half + half_cols).to(tl.float32)
                    sin2 = tl.load(sin_ptr + sin_base + rotary_half + half_cols).to(tl.float32)
            else:
                cos1 = tl.load(cos_ptr + cos_base + half_cols, mask=half_mask, other=1.0).to(tl.float32)
                sin1 = tl.load(sin_ptr + sin_base + half_cols, mask=half_mask, other=0.0).to(tl.float32)
                if INTERLEAVED_IN or HALF_COS:
                    cos2 = cos1
                    sin2 = sin1
                else:
                    cos2 = tl.load(cos_ptr + cos_base + rotary_half + half_cols, mask=half_mask, other=1.0).to(
                        tl.float32
                    )
                    sin2 = tl.load(sin_ptr + sin_base + rotary_half + half_cols, mask=half_mask, other=0.0).to(
                        tl.float32
                    )

            rows_in = (b * in_sb + s * in_ss) + head_in_off
            rows_out = (b * out_sb + s * out_ss) + head_out_off

            if INTERLEAVED_IN and (not IS_BWD):
                if EVEN_HALF and EVEN_H:
                    x_pair = tl.load(in_ptr + rows_in + rot_cols[None, :], eviction_policy="evict_first")
                elif EVEN_HALF:
                    x_pair = tl.load(
                        in_ptr + rows_in + rot_cols[None, :],
                        mask=h_mask[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                else:
                    rot_mask_2d = h_mask[:, None] & (rot_cols < 2 * rotary_half)[None, :]
                    x_pair = tl.load(
                        in_ptr + rows_in + rot_cols[None, :],
                        mask=rot_mask_2d,
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                x1_raw, x2_raw = tl.split(tl.reshape(x_pair, (HEADS_PER_CTA, BLOCK_HALF, 2)))
                x1 = x1_raw.to(tl.float32)
                x2 = x2_raw.to(tl.float32)
            elif CONTIG_FULL:
                if EVEN_H:
                    x_full = tl.load(in_ptr + rows_in + rot_cols[None, :], eviction_policy="evict_first")
                else:
                    x_full = tl.load(
                        in_ptr + rows_in + rot_cols[None, :],
                        mask=h_mask[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                x1_raw, x2_raw = tl.split(tl.permute(tl.reshape(x_full, (HEADS_PER_CTA, 2, BLOCK_HALF)), (0, 2, 1)))
                x1 = x1_raw.to(tl.float32)
                x2 = x2_raw.to(tl.float32)
            elif EVEN_HALF and EVEN_H:
                x1 = tl.load(in_ptr + rows_in + half_cols[None, :], eviction_policy="evict_first").to(tl.float32)
                x2 = tl.load(in_ptr + rows_in + rotary_half + half_cols[None, :], eviction_policy="evict_first").to(
                    tl.float32
                )
            elif EVEN_HALF:
                x1 = tl.load(
                    in_ptr + rows_in + half_cols[None, :],
                    mask=h_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                x2 = tl.load(
                    in_ptr + rows_in + rotary_half + half_cols[None, :],
                    mask=h_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                half_mask_2d = h_mask[:, None] & (half_cols < rotary_half)[None, :]
                x1 = tl.load(
                    in_ptr + rows_in + half_cols[None, :], mask=half_mask_2d, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                x2 = tl.load(
                    in_ptr + rows_in + rotary_half + half_cols[None, :],
                    mask=half_mask_2d,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)

            if IS_BWD:
                y1 = x1 * cos1[None, :] + x2 * sin2[None, :]
                y2 = x2 * cos2[None, :] - x1 * sin1[None, :]
            else:
                y1 = x1 * cos1[None, :] - x2 * sin1[None, :]
                y2 = x2 * cos2[None, :] + x1 * sin2[None, :]

            y1_out = y1.to(out_ptr.dtype.element_ty)
            y2_out = y2.to(out_ptr.dtype.element_ty)
            if INTERLEAVED_IN and IS_BWD:
                y_pair = tl.reshape(tl.join(y1_out, y2_out), (HEADS_PER_CTA, 2 * BLOCK_HALF))
                if EVEN_HALF and EVEN_H:
                    tl.store(out_ptr + rows_out + rot_cols[None, :], y_pair, eviction_policy="evict_first")
                elif EVEN_HALF:
                    tl.store(
                        out_ptr + rows_out + rot_cols[None, :],
                        y_pair,
                        mask=h_mask[:, None],
                        eviction_policy="evict_first",
                    )
                else:
                    rot_mask_2d = h_mask[:, None] & (rot_cols < 2 * rotary_half)[None, :]
                    tl.store(
                        out_ptr + rows_out + rot_cols[None, :],
                        y_pair,
                        mask=rot_mask_2d,
                        eviction_policy="evict_first",
                    )
            elif CONTIG_FULL:
                y_full = tl.reshape(tl.permute(tl.join(y1_out, y2_out), (0, 2, 1)), (HEADS_PER_CTA, 2 * BLOCK_HALF))
                if EVEN_H:
                    tl.store(out_ptr + rows_out + rot_cols[None, :], y_full, eviction_policy="evict_first")
                else:
                    tl.store(
                        out_ptr + rows_out + rot_cols[None, :],
                        y_full,
                        mask=h_mask[:, None],
                        eviction_policy="evict_first",
                    )
            elif EVEN_HALF and EVEN_H:
                tl.store(out_ptr + rows_out + half_cols[None, :], y1_out, eviction_policy="evict_first")
                tl.store(out_ptr + rows_out + rotary_half + half_cols[None, :], y2_out, eviction_policy="evict_first")
            elif EVEN_HALF:
                tl.store(
                    out_ptr + rows_out + half_cols[None, :],
                    y1_out,
                    mask=h_mask[:, None],
                    eviction_policy="evict_first",
                )
                tl.store(
                    out_ptr + rows_out + rotary_half + half_cols[None, :],
                    y2_out,
                    mask=h_mask[:, None],
                    eviction_policy="evict_first",
                )
            else:
                half_mask_2d = h_mask[:, None] & (half_cols < rotary_half)[None, :]
                tl.store(
                    out_ptr + rows_out + half_cols[None, :],
                    y1_out,
                    mask=half_mask_2d,
                    eviction_policy="evict_first",
                )
                tl.store(
                    out_ptr + rows_out + rotary_half + half_cols[None, :],
                    y2_out,
                    mask=half_mask_2d,
                    eviction_policy="evict_first",
                )

            if HAS_PASS:
                xp = tl.load(
                    in_ptr + rows_in + rot_dim + pass_cols[None, :],
                    mask=pass_mask_2d,
                    other=0.0,
                    eviction_policy="evict_first",
                )
                tl.store(
                    out_ptr + rows_out + rot_dim + pass_cols[None, :],
                    xp.to(out_ptr.dtype.element_ty),
                    mask=pass_mask_2d,
                    eviction_policy="evict_first",
                )

        if t + 1 < TOKENS_PER_CTA:
            next_s = s + 1
            wrap_i = (next_s == seq_len).to(tl.int64)
            b = b + wrap_i
            s = next_s - wrap_i * seq_len


def _rotate_half_eager(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _eager_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    rot_dim = cos_u.shape[-1]
    if rot_dim == x.shape[-1]:
        return (x * cos_u) + (_rotate_half_eager(x) * sin_u)
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    return torch.cat([(x_rot * cos_u) + (_rotate_half_eager(x_rot) * sin_u), x_pass], dim=-1)


def _eager_half_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    rot_dim = cos_u.shape[-1] * 2
    if rot_dim == x.shape[-1]:
        first_half, second_half = torch.chunk(x, 2, dim=-1)
        return torch.cat((first_half * cos_u - second_half * sin_u, second_half * cos_u + first_half * sin_u), dim=-1)
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    first_half, second_half = torch.chunk(x_rot, 2, dim=-1)
    rot = torch.cat((first_half * cos_u - second_half * sin_u, second_half * cos_u + first_half * sin_u), dim=-1)
    return torch.cat((rot, x_pass), dim=-1)


def _eager_interleave_single(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int
) -> torch.Tensor:
    half = cos.shape[-1] // 2
    cos_h = cos[..., :half].unsqueeze(unsqueeze_dim)
    sin_h = sin[..., :half].unsqueeze(unsqueeze_dim)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.cat([x1 * cos_h - x2 * sin_h, x2 * cos_h + x1 * sin_h], dim=-1)


def _prepare_4d(t: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
    if unsqueeze_dim == 2:
        t = t.transpose(1, 2)
    return t if t.stride(-1) == 1 else t.contiguous()


def _alloc_matching_4d(ref: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Match ``ref``'s ``(H, S)`` memory order so BSHD-transposed inputs stay BSHD-contiguous (coalesced across heads
    inside the kernel and zero-copy in FlashAttention's ``transpose(1, 2).contiguous()``)."""
    bsz, n_heads, seq_len, head_dim = ref.shape
    if n_heads > 1 and seq_len > 1 and ref.stride(1) < ref.stride(2):
        return torch.empty((bsz, seq_len, n_heads, head_dim), device=ref.device, dtype=dtype).transpose(1, 2)
    return torch.empty((bsz, n_heads, seq_len, head_dim), device=ref.device, dtype=dtype)


def _launch_rotary(
    q: torch.Tensor,
    k: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    out_q_dtype: torch.dtype,
    out_k_dtype: torch.dtype | None,
    interleaved_in: bool = False,
    half_cos: bool = False,
    is_bwd: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    bsz, h_q, seq_len, head_dim = q.shape
    has_k = k is not None
    h_k = k.shape[1] if has_k else 0
    rotary_half = cos.shape[-1] if half_cos else cos.shape[-1] // 2
    rot_dim = 2 * rotary_half
    pass_dim = head_dim - rot_dim
    has_pass = pass_dim > 0
    block_half = max(16, triton.next_power_of_2(rotary_half))
    block_pass = max(16, triton.next_power_of_2(pass_dim)) if has_pass else 16
    tile_cols = max(block_half, block_pass)
    # Target ~512 elements per CTA so narrow head_dim (D=64/128) reuses cos/sin across 8-16 heads; drop to 8 when
    # h_q or h_k is an odd multiple of 8 (e.g. GptOss h_q=64, h_k=8) so EVEN_H stays unmasked with zero wasted lanes.
    if tile_cols <= 32:
        if (h_q % 16 != 0 or (has_k and h_k % 16 != 0)) and h_q % 8 == 0 and (not has_k or h_k % 8 == 0):
            heads_per_cta = 8
        else:
            heads_per_cta = 16
    elif tile_cols <= 64:
        heads_per_cta = 8
    elif tile_cols <= 128:
        heads_per_cta = 4
    else:
        heads_per_cta = 2
    even_half = rotary_half == block_half
    even_h = (h_q % heads_per_cta == 0) and (not has_k or h_k % heads_per_cta == 0)
    contig_full = even_half and (not interleaved_in) and (block_half <= 64)
    n_tokens = bsz * seq_len
    tokens_per_cta = _MULTI_TOKEN_FACTOR if n_tokens >= _MULTI_TOKEN_MIN_TOKENS else 1
    even_tokens = (n_tokens % tokens_per_cta) == 0
    if heads_per_cta * tile_cols <= 256:
        num_warps = 2
    elif heads_per_cta * tile_cols <= 512:
        num_warps = 4
    else:
        num_warps = 8

    out_q = _alloc_matching_4d(q, out_q_dtype)
    q_blocks = triton.cdiv(h_q, heads_per_cta)
    if has_k:
        out_k = _alloc_matching_4d(k, out_k_dtype)
        k_blocks = triton.cdiv(h_k, heads_per_cta)
        k_sb, k_sh, k_ss, _ = k.stride()
        ok_sb, ok_sh, ok_ss, _ = out_k.stride()
    else:
        out_k = out_q
        k_blocks = 0
        k_sb = k_sh = k_ss = ok_sb = ok_sh = ok_ss = 0

    cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
    sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
    cos_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
    sin_sb = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
    cos_ss = cos_c.stride(1)
    sin_ss = sin_c.stride(1)
    k_arg = k if has_k else q
    q_sb, q_sh, q_ss = q.stride(0), q.stride(1), q.stride(2)
    oq_sb, oq_sh, oq_ss = out_q.stride(0), out_q.stride(1), out_q.stride(2)
    gx = triton.cdiv(n_tokens, tokens_per_cta)
    gy = q_blocks + k_blocks
    dev_idx = q.device.index if q.is_cuda and q.device.index is not None else -1
    max_int = max(
        seq_len,
        n_tokens,
        h_q,
        h_k,
        q_blocks,
        q_sb,
        q_sh,
        q_ss,
        oq_sb,
        oq_sh,
        oq_ss,
        k_sb,
        k_sh,
        k_ss,
        ok_sb,
        ok_sh,
        ok_ss,
        cos_sb,
        cos_ss,
        sin_sb,
        sin_ss,
    )
    ptr_align = (
        (q.data_ptr() | k_arg.data_ptr() | out_q.data_ptr() | out_k.data_ptr() | cos_c.data_ptr() | sin_c.data_ptr())
        & 15
    ) | (max_int >> 31)
    cache_key = (
        "rotary_qk",
        dev_idx,
        q.dtype,
        k_arg.dtype,
        out_q.dtype,
        out_k.dtype,
        cos_c.dtype,
        sin_c.dtype,
        rotary_half,
        pass_dim,
        block_half,
        block_pass,
        heads_per_cta,
        tokens_per_cta,
        has_k,
        has_pass,
        interleaved_in,
        half_cos,
        is_bwd,
        even_half,
        even_h,
        even_tokens,
        contig_full,
        num_warps,
    )
    runtime_args = (
        q,
        k_arg,
        out_q,
        out_k,
        cos_c,
        sin_c,
        seq_len,
        n_tokens,
        h_q,
        h_k,
        q_blocks,
        q_sb,
        q_sh,
        q_ss,
        oq_sb,
        oq_sh,
        oq_ss,
        k_sb,
        k_sh,
        k_ss,
        ok_sb,
        ok_sh,
        ok_ss,
        cos_sb,
        cos_ss,
        sin_sb,
        sin_ss,
    )
    if not try_direct_launch(_rotary_qk_kernel, gx, gy, 1, cache_key, dev_idx, ptr_align, runtime_args):
        launch_triton_kernel(
            _rotary_qk_kernel,
            (gx, gy),
            cache_key,
            dev_idx,
            ptr_align,
            runtime_args,
            {
                "rotary_half": rotary_half,
                "pass_dim": pass_dim,
                "BLOCK_HALF": block_half,
                "BLOCK_PASS": block_pass,
                "HEADS_PER_CTA": heads_per_cta,
                "TOKENS_PER_CTA": tokens_per_cta,
                "HAS_K": has_k,
                "HAS_PASS": has_pass,
                "INTERLEAVED_IN": interleaved_in,
                "HALF_COS": half_cos,
                "IS_BWD": is_bwd,
                "EVEN_HALF": even_half,
                "EVEN_H": even_h,
                "EVEN_TOKENS": even_tokens,
                "CONTIG_FULL": contig_full,
                "num_warps": num_warps,
            },
        )
    return out_q, (out_k if has_k else None)


class _FusedRotarySingle(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
        x4 = _prepare_4d(x, unsqueeze_dim)
        out_dtype = torch.promote_types(x4.dtype, cos.dtype)
        out, _ = _launch_rotary(x4, None, cos, sin, out_q_dtype=out_dtype, out_k_dtype=None, is_bwd=False)
        ctx.save_for_backward(cos, sin)
        ctx.unsqueeze_dim = unsqueeze_dim
        ctx.in_dtype = x4.dtype
        return out.transpose(1, 2) if unsqueeze_dim == 2 else out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        dy4 = _prepare_4d(grad_out, ctx.unsqueeze_dim)
        dx, _ = _launch_rotary(dy4, None, cos, sin, out_q_dtype=ctx.in_dtype, out_k_dtype=None, is_bwd=True)
        return (dx.transpose(1, 2) if ctx.unsqueeze_dim == 2 else dx), None, None, None


class _FusedRotaryQK(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int,
        interleaved_in: bool,
        half_cos: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q4 = _prepare_4d(q, unsqueeze_dim)
        k4 = _prepare_4d(k, unsqueeze_dim)
        out_q_dtype = torch.promote_types(q4.dtype, cos.dtype)
        out_k_dtype = torch.promote_types(k4.dtype, cos.dtype)
        out_q, out_k = _launch_rotary(
            q4,
            k4,
            cos,
            sin,
            out_q_dtype=out_q_dtype,
            out_k_dtype=out_k_dtype,
            interleaved_in=interleaved_in,
            half_cos=half_cos,
            is_bwd=False,
        )
        ctx.save_for_backward(cos, sin)
        ctx.unsqueeze_dim = unsqueeze_dim
        ctx.interleaved_in = interleaved_in
        ctx.half_cos = half_cos
        ctx.q_dtype = q4.dtype
        ctx.k_dtype = k4.dtype
        if unsqueeze_dim == 2:
            return out_q.transpose(1, 2), out_k.transpose(1, 2)
        return out_q, out_k

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        cos, sin = ctx.saved_tensors
        need_q, need_k = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if need_q and need_k:
            dq4 = _prepare_4d(grad_q, ctx.unsqueeze_dim)
            dk4 = _prepare_4d(grad_k, ctx.unsqueeze_dim)
            dq, dk = _launch_rotary(
                dq4,
                dk4,
                cos,
                sin,
                out_q_dtype=ctx.q_dtype,
                out_k_dtype=ctx.k_dtype,
                interleaved_in=ctx.interleaved_in,
                half_cos=ctx.half_cos,
                is_bwd=True,
            )
        elif need_q:
            dq4 = _prepare_4d(grad_q, ctx.unsqueeze_dim)
            dq, dk = _launch_rotary(
                dq4,
                None,
                cos,
                sin,
                out_q_dtype=ctx.q_dtype,
                out_k_dtype=None,
                interleaved_in=ctx.interleaved_in,
                half_cos=ctx.half_cos,
                is_bwd=True,
            )
        elif need_k:
            dk4 = _prepare_4d(grad_k, ctx.unsqueeze_dim)
            dk, dq = _launch_rotary(
                dk4,
                None,
                cos,
                sin,
                out_q_dtype=ctx.k_dtype,
                out_k_dtype=None,
                interleaved_in=ctx.interleaved_in,
                half_cos=ctx.half_cos,
                is_bwd=True,
            )
        else:
            dq = dk = None
        if ctx.unsqueeze_dim == 2:
            dq = None if dq is None else dq.transpose(1, 2)
            dk = None if dk is None else dk.transpose(1, 2)
        return dq, dk, None, None, None, None, None


def supports_fused_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int, *, half_cos: bool = False
) -> bool:
    """Plain 4-D CUDA tensor with 3-D non-grad ``cos``/``sin`` within the single-block rotary and head ceilings."""
    if not (
        unsqueeze_dim in (1, 2)
        and x.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and type(x) is torch.Tensor
        and type(cos) is torch.Tensor
        and type(sin) is torch.Tensor
        and x.ndim == 4
        and cos.ndim == 3
        and sin.shape == cos.shape
        and not cos.requires_grad
        and not sin.requires_grad
        and x.dtype in _TRITON_DTYPES
        and cos.dtype in _TRITON_DTYPES
        and sin.dtype == cos.dtype
        and x.numel() > 0
    ):
        return False
    seq_axis = 2 if unsqueeze_dim == 1 else 1
    rot_dim = cos.shape[-1] * 2 if half_cos else cos.shape[-1]
    head_dim = x.shape[-1]
    return (
        cos.shape[0] in (1, x.shape[0])
        and cos.shape[1] == x.shape[seq_axis]
        and 0 < rot_dim <= head_dim <= _MAX_HEAD_DIM
        and rot_dim <= _MAX_ROTARY_DIM
        and rot_dim % 2 == 0
    )


def supports_fused_rotary_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int,
    *,
    half_cos: bool = False,
) -> bool:
    """True when a Q/K pair meets all constraints for single-launch fused Triton RoPE."""
    return (
        supports_fused_rotary(q, cos, sin, unsqueeze_dim, half_cos=half_cos)
        and supports_fused_rotary(k, cos, sin, unsqueeze_dim, half_cos=half_cos)
        and q.shape[0] == k.shape[0]
        and q.shape[-1] == k.shape[-1]
        and q.shape[2 if unsqueeze_dim == 1 else 1] == k.shape[2 if unsqueeze_dim == 1 else 1]
    )


def fused_rotary_pos_emb_single(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> torch.Tensor:
    """Single-tensor ``(x * cos) + (rotate_half(x) * sin)`` (full or leading-partial), matching Gemma 4's
    ``apply_rotary_pos_emb``."""
    if supports_fused_rotary(x, cos, sin, unsqueeze_dim):
        if not torch.is_grad_enabled() or not x.requires_grad:
            x4 = _prepare_4d(x, unsqueeze_dim)
            out, _ = _launch_rotary(
                x4,
                None,
                cos,
                sin,
                out_q_dtype=torch.promote_types(x4.dtype, cos.dtype),
                out_k_dtype=None,
                is_bwd=False,
            )
            return out.transpose(1, 2) if unsqueeze_dim == 2 else out
        return _FusedRotarySingle.apply(x, cos, sin, unsqueeze_dim)
    return _eager_single(x, cos, sin, unsqueeze_dim)


def fused_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q/K ``rotate_half`` RoPE (full or leading-partial) in one Triton launch, matching Qwen3.5, Qwen3-Next,
    Zaya, Laguna, Mistral 4, and GLM-4.7-Flash's ``apply_rotary_pos_emb``."""
    if supports_fused_rotary_pair(q, k, cos, sin, unsqueeze_dim):
        if not torch.is_grad_enabled() or not (q.requires_grad or k.requires_grad):
            q4 = _prepare_4d(q, unsqueeze_dim)
            k4 = _prepare_4d(k, unsqueeze_dim)
            out_q, out_k = _launch_rotary(
                q4,
                k4,
                cos,
                sin,
                out_q_dtype=torch.promote_types(q4.dtype, cos.dtype),
                out_k_dtype=torch.promote_types(k4.dtype, cos.dtype),
                interleaved_in=False,
                is_bwd=False,
            )
            if unsqueeze_dim == 2:
                return out_q.transpose(1, 2), out_k.transpose(1, 2)
            return out_q, out_k
        return _FusedRotaryQK.apply(q, k, cos, sin, unsqueeze_dim, False, False)
    return _eager_single(q, cos, sin, unsqueeze_dim), _eager_single(k, cos, sin, unsqueeze_dim)


def fused_rotary_pos_emb_half(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q/K half-width ``cos``/``sin`` RoPE in one Triton launch, matching GptOss's ``apply_rotary_pos_emb``."""
    if supports_fused_rotary_pair(q, k, cos, sin, unsqueeze_dim, half_cos=True):
        if not torch.is_grad_enabled() or not (q.requires_grad or k.requires_grad):
            q4 = _prepare_4d(q, unsqueeze_dim)
            k4 = _prepare_4d(k, unsqueeze_dim)
            out_q, out_k = _launch_rotary(
                q4,
                k4,
                cos,
                sin,
                out_q_dtype=torch.promote_types(q4.dtype, cos.dtype),
                out_k_dtype=torch.promote_types(k4.dtype, cos.dtype),
                interleaved_in=False,
                half_cos=True,
                is_bwd=False,
            )
            if unsqueeze_dim == 2:
                return out_q.transpose(1, 2), out_k.transpose(1, 2)
            return out_q, out_k
        return _FusedRotaryQK.apply(q, k, cos, sin, unsqueeze_dim, False, True)
    return _eager_half_single(q, cos, sin, unsqueeze_dim), _eager_half_single(k, cos, sin, unsqueeze_dim)


def fused_rotary_pos_emb_interleave(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids=None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q/K interleaved-in de-interleaving RoPE in one Triton launch, matching Mistral 4 and GLM-4.7-Flash's
    ``apply_rotary_pos_emb_interleave``."""
    del position_ids
    if supports_fused_rotary_pair(q, k, cos, sin, unsqueeze_dim) and cos.shape[-1] == q.shape[-1]:
        if not torch.is_grad_enabled() or not (q.requires_grad or k.requires_grad):
            q4 = _prepare_4d(q, unsqueeze_dim)
            k4 = _prepare_4d(k, unsqueeze_dim)
            out_q, out_k = _launch_rotary(
                q4,
                k4,
                cos,
                sin,
                out_q_dtype=torch.promote_types(q4.dtype, cos.dtype),
                out_k_dtype=torch.promote_types(k4.dtype, cos.dtype),
                interleaved_in=True,
                half_cos=False,
                is_bwd=False,
            )
            if unsqueeze_dim == 2:
                return out_q.transpose(1, 2), out_k.transpose(1, 2)
            return out_q, out_k
        return _FusedRotaryQK.apply(q, k, cos, sin, unsqueeze_dim, True, False)
    return _eager_interleave_single(q, cos, sin, unsqueeze_dim), _eager_interleave_single(k, cos, sin, unsqueeze_dim)
