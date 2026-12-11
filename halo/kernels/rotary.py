"""Single-launch Triton rotary position embeddings supporting full, leading-partial, half-width cos/sin (GptOss), and
interleaved-in ``rotate_half`` layouts for single-tensor (Gemma 4) and fused Q/K pairs while preserving BSHD memory
layout for zero-copy FlashAttention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.hardware import device_sm_count
from halo.kernels.rms_norm import reduce_dw_part
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_MAX_ROTARY_DIM = 512
_MAX_HEAD_DIM = 1024
_PACKED_QKV_HEADS_PER_CTA = 8
_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "seq_shift",
        "seq_mask",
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
    seq_shift,
    seq_mask,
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
    SINGLE_BATCH: tl.constexpr,
    POW2_SEQ: tl.constexpr,
    HAS_K: tl.constexpr,
    HAS_PASS: tl.constexpr,
    INTERLEAVED_IN: tl.constexpr,
    HALF_COS: tl.constexpr,
    IS_BWD: tl.constexpr,
    EVEN_HALF: tl.constexpr,
    EVEN_H: tl.constexpr,
    EVEN_HQ: tl.constexpr = False,
):
    """Applies forward or backward ``rotate_half`` (split-half or coalesced interleaved-in) over
    ``[0, 2*rotary_half)`` and copies ``[2*rotary_half, head_dim)`` in one 2-D head-tiled pass."""
    bs = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    if SINGLE_BATCH:
        b = tl.zeros((), dtype=tl.int64)
        s = bs
    elif POW2_SEQ:
        b = bs >> seq_shift
        s = bs & seq_mask
    else:
        b = bs // seq_len
        s = bs - b * seq_len

    half_cols = tl.arange(0, BLOCK_HALF)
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
        half_mask = half_cols < rotary_half
        cos1 = tl.load(cos_ptr + cos_base + half_cols, mask=half_mask, other=1.0).to(tl.float32)
        sin1 = tl.load(sin_ptr + sin_base + half_cols, mask=half_mask, other=0.0).to(tl.float32)
        if INTERLEAVED_IN or HALF_COS:
            cos2 = cos1
            sin2 = sin1
        else:
            cos2 = tl.load(cos_ptr + cos_base + rotary_half + half_cols, mask=half_mask, other=1.0).to(tl.float32)
            sin2 = tl.load(sin_ptr + sin_base + rotary_half + half_cols, mask=half_mask, other=0.0).to(tl.float32)

    is_q = (not HAS_K) or (pid_h < q_blocks)
    if is_q:
        in_ptr = q_ptr
        out_ptr = out_q_ptr
        h_base = pid_h * HEADS_PER_CTA
        h_lim = h_q
        in_base = b * q_sb + s * q_ss
        out_base = b * oq_sb + s * oq_ss
        in_sh = q_sh
        out_sh = oq_sh
    else:
        in_ptr = k_ptr
        out_ptr = out_k_ptr
        h_base = (pid_h - q_blocks) * HEADS_PER_CTA
        h_lim = h_k
        in_base = b * k_sb + s * k_ss
        out_base = b * ok_sb + s * ok_ss
        in_sh = k_sh
        out_sh = ok_sh

    heads = h_base + tl.arange(0, HEADS_PER_CTA)
    rows_in = in_base + heads[:, None] * in_sh
    rows_out = out_base + heads[:, None] * out_sh

    if INTERLEAVED_IN and (not IS_BWD):
        rot_cols = tl.arange(0, 2 * BLOCK_HALF)
        if EVEN_HALF and EVEN_H:
            x_pair = tl.load(in_ptr + rows_in + rot_cols[None, :], eviction_policy="evict_first").to(tl.float32)
        elif EVEN_HALF and EVEN_HQ:
            if is_q:
                x_pair = tl.load(in_ptr + rows_in + rot_cols[None, :], eviction_policy="evict_first").to(tl.float32)
            else:
                h_mask = heads < h_lim
                x_pair = tl.load(
                    in_ptr + rows_in + rot_cols[None, :],
                    mask=h_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
        elif EVEN_HALF:
            h_mask = heads < h_lim
            x_pair = tl.load(
                in_ptr + rows_in + rot_cols[None, :], mask=h_mask[:, None], other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        else:
            h_mask = heads < h_lim
            rot_mask_2d = h_mask[:, None] & (rot_cols < 2 * rotary_half)[None, :]
            x_pair = tl.load(
                in_ptr + rows_in + rot_cols[None, :], mask=rot_mask_2d, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        x1, x2 = tl.split(tl.reshape(x_pair, (HEADS_PER_CTA, BLOCK_HALF, 2)))
    elif EVEN_HALF and EVEN_H:
        x1 = tl.load(in_ptr + rows_in + half_cols[None, :], eviction_policy="evict_first").to(tl.float32)
        x2 = tl.load(in_ptr + rows_in + rotary_half + half_cols[None, :], eviction_policy="evict_first").to(tl.float32)
    elif EVEN_HALF and EVEN_HQ:
        if is_q:
            x1 = tl.load(in_ptr + rows_in + half_cols[None, :], eviction_policy="evict_first").to(tl.float32)
            x2 = tl.load(in_ptr + rows_in + rotary_half + half_cols[None, :], eviction_policy="evict_first").to(
                tl.float32
            )
        else:
            h_mask = heads < h_lim
            x1 = tl.load(
                in_ptr + rows_in + half_cols[None, :], mask=h_mask[:, None], other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x2 = tl.load(
                in_ptr + rows_in + rotary_half + half_cols[None, :],
                mask=h_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
    elif EVEN_HALF:
        h_mask = heads < h_lim
        x1 = tl.load(
            in_ptr + rows_in + half_cols[None, :], mask=h_mask[:, None], other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        x2 = tl.load(
            in_ptr + rows_in + rotary_half + half_cols[None, :],
            mask=h_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
    else:
        h_mask = heads < h_lim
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

    if INTERLEAVED_IN and IS_BWD:
        rot_cols = tl.arange(0, 2 * BLOCK_HALF)
        y_pair = tl.reshape(tl.join(y1, y2), (HEADS_PER_CTA, 2 * BLOCK_HALF))
        if EVEN_HALF and EVEN_H:
            tl.store(out_ptr + rows_out + rot_cols[None, :], y_pair.to(out_ptr.dtype.element_ty))
        elif EVEN_HALF and EVEN_HQ:
            if is_q:
                tl.store(out_ptr + rows_out + rot_cols[None, :], y_pair.to(out_ptr.dtype.element_ty))
            else:
                h_mask = heads < h_lim
                tl.store(
                    out_ptr + rows_out + rot_cols[None, :], y_pair.to(out_ptr.dtype.element_ty), mask=h_mask[:, None]
                )
        elif EVEN_HALF:
            h_mask = heads < h_lim
            tl.store(out_ptr + rows_out + rot_cols[None, :], y_pair.to(out_ptr.dtype.element_ty), mask=h_mask[:, None])
        else:
            h_mask = heads < h_lim
            rot_mask_2d = h_mask[:, None] & (rot_cols < 2 * rotary_half)[None, :]
            tl.store(out_ptr + rows_out + rot_cols[None, :], y_pair.to(out_ptr.dtype.element_ty), mask=rot_mask_2d)
    elif EVEN_HALF and EVEN_H:
        tl.store(out_ptr + rows_out + half_cols[None, :], y1.to(out_ptr.dtype.element_ty))
        tl.store(out_ptr + rows_out + rotary_half + half_cols[None, :], y2.to(out_ptr.dtype.element_ty))
    elif EVEN_HALF and EVEN_HQ:
        if is_q:
            tl.store(out_ptr + rows_out + half_cols[None, :], y1.to(out_ptr.dtype.element_ty))
            tl.store(out_ptr + rows_out + rotary_half + half_cols[None, :], y2.to(out_ptr.dtype.element_ty))
        else:
            h_mask = heads < h_lim
            tl.store(out_ptr + rows_out + half_cols[None, :], y1.to(out_ptr.dtype.element_ty), mask=h_mask[:, None])
            tl.store(
                out_ptr + rows_out + rotary_half + half_cols[None, :],
                y2.to(out_ptr.dtype.element_ty),
                mask=h_mask[:, None],
            )
    elif EVEN_HALF:
        h_mask = heads < h_lim
        tl.store(out_ptr + rows_out + half_cols[None, :], y1.to(out_ptr.dtype.element_ty), mask=h_mask[:, None])
        tl.store(
            out_ptr + rows_out + rotary_half + half_cols[None, :],
            y2.to(out_ptr.dtype.element_ty),
            mask=h_mask[:, None],
        )
    else:
        h_mask = heads < h_lim
        half_mask_2d = h_mask[:, None] & (half_cols < rotary_half)[None, :]
        tl.store(out_ptr + rows_out + half_cols[None, :], y1.to(out_ptr.dtype.element_ty), mask=half_mask_2d)
        tl.store(
            out_ptr + rows_out + rotary_half + half_cols[None, :], y2.to(out_ptr.dtype.element_ty), mask=half_mask_2d
        )

    if HAS_PASS:
        rot_dim = 2 * rotary_half
        pass_cols = tl.arange(0, BLOCK_PASS)
        h_mask = heads < h_lim
        pass_mask_2d = h_mask[:, None] & (pass_cols < pass_dim)[None, :]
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
        )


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


def _can_inplace_rotary_4d(t: torch.Tensor, out_dtype: torch.dtype, *others: torch.Tensor | None) -> bool:
    """True when ``t`` is a unique non-broadcast no-grad BHSD/BSHD tensor whose storage does not alias ``others``."""
    if (
        t.dtype != out_dtype
        or t.requires_grad
        or t.is_inference()
        or t.stride(-1) != 1
        or not (t.is_contiguous() or t.transpose(1, 2).is_contiguous())
    ):
        return False
    t_stor = t.untyped_storage().data_ptr()
    return all(o is None or t_stor != o.untyped_storage().data_ptr() for o in others)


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
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    bsz, h_q, seq_len, head_dim = q.shape
    rotary_half = cos.shape[-1] if half_cos else cos.shape[-1] // 2
    rot_dim = 2 * rotary_half
    pass_dim = head_dim - rot_dim
    has_pass = pass_dim > 0
    block_half = max(16, triton.next_power_of_2(rotary_half))
    block_pass = max(16, triton.next_power_of_2(pass_dim)) if has_pass else 16
    tile_cols = max(block_half, block_pass)
    # Target ~512 elements per CTA (2 warps x 128-bit vectorized loads) so narrow head_dim (D=64/128) reuses cos/sin
    # across 8-16 heads instead of launching 4x-8x tiny CTAs per token.
    if tile_cols <= 32:
        heads_per_cta = 16
    elif tile_cols <= 64:
        heads_per_cta = 8
    elif tile_cols <= 128:
        heads_per_cta = 4
    else:
        heads_per_cta = 2
    num_warps = 2 if heads_per_cta * tile_cols <= 512 else (4 if heads_per_cta * tile_cols <= 1024 else 8)

    allow_inplace = inplace and not is_bwd and not interleaved_in and not torch.is_anomaly_enabled()
    out_q = (
        q
        if (allow_inplace and _can_inplace_rotary_4d(q, out_q_dtype, k, cos, sin))
        else _alloc_matching_4d(q, out_q_dtype)
    )
    q_blocks = triton.cdiv(h_q, heads_per_cta)
    if k is not None:
        h_k = k.shape[1]
        assert out_k_dtype is not None
        out_k = (
            k
            if (allow_inplace and _can_inplace_rotary_4d(k, out_k_dtype, q, cos, sin))
            else _alloc_matching_4d(k, out_k_dtype)
        )
        k_blocks = triton.cdiv(h_k, heads_per_cta)
        k_sb, k_sh, k_ss, _ = k.stride()
        ok_sb, ok_sh, ok_ss, _ = out_k.stride()
        has_k = True
    else:
        h_k = 0
        out_k = out_q
        k_blocks = 0
        k_sb = k_sh = k_ss = ok_sb = ok_sh = ok_ss = 0
        has_k = False

    cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
    sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
    cos_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
    sin_sb = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
    cos_ss = cos_c.stride(1)
    sin_ss = sin_c.stride(1)
    k_arg = k if has_k else q
    q_sb, q_sh, q_ss = q.stride(0), q.stride(1), q.stride(2)
    oq_sb, oq_sh, oq_ss = out_q.stride(0), out_q.stride(1), out_q.stride(2)
    gx = bsz * seq_len
    gy = q_blocks + k_blocks
    dev_idx = q.device.index if q.is_cuda and q.device.index is not None else -1
    single_batch = bsz == 1
    pow2_seq = not single_batch and seq_len > 0 and (seq_len & (seq_len - 1)) == 0
    seq_shift = seq_len.bit_length() - 1 if pow2_seq else 0
    seq_mask = seq_len - 1 if pow2_seq else 0
    max_int = max(
        seq_len,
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
    even_half = rotary_half == block_half
    even_hq = h_q % heads_per_cta == 0
    even_h = even_hq and (not has_k or h_k % heads_per_cta == 0)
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
        single_batch,
        pow2_seq,
        has_k,
        has_pass,
        interleaved_in,
        half_cos,
        is_bwd,
        even_half,
        even_h,
        even_hq,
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
        seq_shift,
        seq_mask,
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
                "SINGLE_BATCH": single_batch,
                "POW2_SEQ": pow2_seq,
                "HAS_K": has_k,
                "HAS_PASS": has_pass,
                "INTERLEAVED_IN": interleaved_in,
                "HALF_COS": half_cos,
                "IS_BWD": is_bwd,
                "EVEN_HALF": even_half,
                "EVEN_H": even_h,
                "EVEN_HQ": even_hq,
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
    *,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q/K half-width ``cos``/``sin`` RoPE in one Triton launch, matching GptOss's ``apply_rotary_pos_emb``.

    When ``q_bias`` or ``k_bias`` is supplied on BSHD (``unsqueeze_dim=2``), forward runs the exact 16-head/CTA kernel
    and backward accumulates ``dq.sum(0)`` / ``dk.sum(0)`` in registers without packing ``dqkv`` or touching ``grad_v``.
    ``inplace=True`` mutates uniquely owned no-grad ``(q, k)`` in-place when dtypes match."""
    has_bias_grad = torch.is_grad_enabled() and (
        (q_bias is not None and q_bias.requires_grad) or (k_bias is not None and k_bias.requires_grad)
    )
    if supports_fused_rotary_pair(q, k, cos, sin, unsqueeze_dim, half_cos=True):
        if not torch.is_grad_enabled() or not (q.requires_grad or k.requires_grad or has_bias_grad):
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
                inplace=inplace,
            )
            if unsqueeze_dim == 2:
                return out_q.transpose(1, 2), out_k.transpose(1, 2)
            return out_q, out_k
        if has_bias_grad:
            hd = q.shape[-1]
            if (
                unsqueeze_dim == 2
                and q.dtype == k.dtype
                and hd >= 16
                and (hd & (hd - 1)) == 0
                and hd == cos.shape[-1] * 2
                and q.shape[2] % _PACKED_QKV_HEADS_PER_CTA == 0
                and k.shape[2] % _PACKED_QKV_HEADS_PER_CTA == 0
            ):
                return _FusedRotaryQKHalfWithBiasGrad.apply(q, k, cos, sin, q_bias, k_bias)
            raise ValueError(
                "fused_rotary_pos_emb_half with requires_grad q_bias/k_bias requires BSHD (unsqueeze_dim=2), "
                "matching q/k dtypes, power-of-2 head_dim >= 16 matching 2*cos.shape[-1], and head counts divisible "
                f"by {_PACKED_QKV_HEADS_PER_CTA}; got unsqueeze_dim={unsqueeze_dim}, q.shape={tuple(q.shape)}, "
                f"k.shape={tuple(k.shape)}, cos.shape={tuple(cos.shape)}."
            )
        return _FusedRotaryQK.apply(q, k, cos, sin, unsqueeze_dim, False, True)
    if has_bias_grad:
        raise ValueError(
            "fused_rotary_pos_emb_half with requires_grad q_bias/k_bias requires supports_fused_rotary_pair; "
            "refusing to silently drop bias gradients on the eager fallback."
        )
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


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "seq_shift",
        "seq_mask",
        "rows_per_cta",
        "q_blocks",
        "kv_blocks",
        "dq",
        "dk",
        "total_dim",
        "cos_sb",
        "cos_ss",
        "sin_sb",
        "sin_ss",
    ]
)
def _packed_qkv_half_rope_bwd_kernel(
    gq_ptr,
    gk_ptr,
    gv_ptr,
    cos_ptr,
    sin_ptr,
    dqkv_ptr,
    db_part_ptr,
    n_tokens,
    seq_len,
    seq_shift,
    seq_mask,
    rows_per_cta,
    q_blocks,
    kv_blocks,
    dq,
    dk,
    total_dim,
    cos_sb,
    cos_ss,
    sin_sb,
    sin_ss,
    BLOCK_HALF: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    POW2_SEQ: tl.constexpr,
    HAS_GQ: tl.constexpr,
    HAS_GK: tl.constexpr,
    HAS_GV: tl.constexpr,
    NEEDS_DQKV: tl.constexpr,
    NEEDS_DB: tl.constexpr,
):
    """2-D column-tiled persistent inverse half-cos RoPE + V gather into contiguous ``dqkv`` with fused ``d_bias``."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    head_dim = 2 * BLOCK_HALF
    half_cols = tl.arange(0, BLOCK_HALF)
    heads = tl.arange(0, HEADS_PER_CTA)
    out_ty = dqkv_ptr.dtype.element_ty

    is_q = pid_h < q_blocks
    is_v = pid_h >= q_blocks + kv_blocks
    has_grad = tl.where(is_q, HAS_GQ, tl.where(is_v, HAS_GV, HAS_GK))
    if is_q:
        h_base = pid_h * HEADS_PER_CTA
        col_base = h_base * head_dim
        in_stride = dq
        in_ptr = gq_ptr
    elif not is_v:
        h_base = (pid_h - q_blocks) * HEADS_PER_CTA
        col_base = dq + h_base * head_dim
        in_stride = dk
        in_ptr = gk_ptr
    else:
        h_base = (pid_h - q_blocks - kv_blocks) * HEADS_PER_CTA
        col_base = dq + dk + h_base * head_dim
        in_stride = dk
        in_ptr = gv_ptr

    h_offs = (h_base + heads[:, None]) * head_dim
    out_col_offs = col_base + heads[:, None] * head_dim
    db1 = tl.zeros((HEADS_PER_CTA, BLOCK_HALF), dtype=tl.float32)
    db2 = tl.zeros((HEADS_PER_CTA, BLOCK_HALF), dtype=tl.float32)
    t_start = pid_t * rows_per_cta

    for r_idx in range(0, rows_per_cta):
        t = t_start + r_idx
        if t < n_tokens:
            if has_grad:
                in_rows = t * in_stride + h_offs
                g1 = tl.load(in_ptr + in_rows + half_cols[None, :], eviction_policy="evict_first").to(tl.float32)
                g2 = tl.load(in_ptr + in_rows + BLOCK_HALF + half_cols[None, :], eviction_policy="evict_first").to(
                    tl.float32
                )
                if is_v:
                    dx1 = g1.to(out_ty)
                    dx2 = g2.to(out_ty)
                else:
                    if SINGLE_BATCH:
                        b = tl.zeros((), dtype=tl.int64)
                        s = t
                    elif POW2_SEQ:
                        b = t >> seq_shift
                        s = t & seq_mask
                    else:
                        b = t // seq_len
                        s = t - b * seq_len
                    cos1 = tl.load(cos_ptr + b * cos_sb + s * cos_ss + half_cols).to(tl.float32)
                    sin1 = tl.load(sin_ptr + b * sin_sb + s * sin_ss + half_cols).to(tl.float32)
                    dx1 = (g1 * cos1[None, :] + g2 * sin1[None, :]).to(out_ty)
                    dx2 = (g2 * cos1[None, :] - g1 * sin1[None, :]).to(out_ty)
                if NEEDS_DQKV:
                    out_rows = t * total_dim + out_col_offs
                    tl.store(dqkv_ptr + out_rows + half_cols[None, :], dx1)
                    tl.store(dqkv_ptr + out_rows + BLOCK_HALF + half_cols[None, :], dx2)
                if NEEDS_DB:
                    db1 += dx1.to(tl.float32)
                    db2 += dx2.to(tl.float32)
            elif NEEDS_DQKV:
                out_rows = t * total_dim + out_col_offs
                z = tl.zeros((HEADS_PER_CTA, BLOCK_HALF), dtype=out_ty)
                tl.store(dqkv_ptr + out_rows + half_cols[None, :], z)
                tl.store(dqkv_ptr + out_rows + BLOCK_HALF + half_cols[None, :], z)

    if NEEDS_DB:
        db_rows = pid_t * total_dim + out_col_offs
        tl.store(db_part_ptr + db_rows + half_cols[None, :], db1)
        tl.store(db_part_ptr + db_rows + BLOCK_HALF + half_cols[None, :], db2)


def supports_packed_qkv_half_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
) -> bool:
    """True when ``(x, cos, sin)`` matches the unmasked packed-QKV half-cos BSHD Triton kernel geometry."""
    return (
        x.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and type(x) is torch.Tensor
        and type(cos) is torch.Tensor
        and type(sin) is torch.Tensor
        and not cos.requires_grad
        and not sin.requires_grad
        and x.device == cos.device == sin.device
        and x.ndim == 3
        and x.numel() > 0
        and x.dtype in _TRITON_DTYPES
        and cos.dtype == x.dtype
        and sin.dtype == x.dtype
        and cos.ndim == 3
        and sin.ndim == 3
        and cos.shape == sin.shape
        and cos.shape[0] in (1, x.shape[0])
        and cos.shape[1] == x.shape[1]
        and 16 <= head_dim <= _MAX_ROTARY_DIM
        and (head_dim & (head_dim - 1)) == 0
        and cos.shape[2] == head_dim // 2
        and q_heads > 0
        and kv_heads > 0
        and q_heads % _PACKED_QKV_HEADS_PER_CTA == 0
        and kv_heads % _PACKED_QKV_HEADS_PER_CTA == 0
    )


def packed_qkv_half_rope_bwd(
    grad_q: torch.Tensor | None,
    grad_k: torch.Tensor | None,
    grad_v: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    out_dtype: torch.dtype,
    need_dqkv: bool,
    need_db: bool,
    bias_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Inverse half-cos RoPE on ``(grad_q, grad_k)`` plus ``grad_v`` gather into ``[B*S, total_dim]`` and ``d_bias``."""
    ref = grad_q if grad_q is not None else (grad_k if grad_k is not None else grad_v)
    assert ref is not None
    batch, seq_len = ref.shape[0], ref.shape[1]
    n_tokens = batch * seq_len
    dq = q_heads * head_dim
    dk = kv_heads * head_dim
    total_dim = dq + 2 * dk
    device = ref.device
    gq = (grad_q if grad_q.dtype == out_dtype else grad_q.to(out_dtype)).contiguous() if grad_q is not None else None
    gk = (grad_k if grad_k.dtype == out_dtype else grad_k.to(out_dtype)).contiguous() if grad_k is not None else None
    gv = (grad_v if grad_v.dtype == out_dtype else grad_v.to(out_dtype)).contiguous() if grad_v is not None else None
    dummy_g = gq if gq is not None else (gk if gk is not None else gv)
    assert dummy_g is not None
    gq_p = gq if gq is not None else dummy_g
    gk_p = gk if gk is not None else dummy_g
    gv_p = gv if gv is not None else dummy_g
    cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
    sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
    q_blocks = q_heads // _PACKED_QKV_HEADS_PER_CTA
    kv_blocks = kv_heads // _PACKED_QKV_HEADS_PER_CTA
    total_blocks = q_blocks + 2 * kv_blocks
    dev_idx = device.index
    sm_count = device_sm_count(dev_idx)
    n_tok_ctas = min(n_tokens, max(1, triton.cdiv(sm_count * 4, total_blocks)))
    rows_per_cta = triton.cdiv(n_tokens, n_tok_ctas)
    dqkv = torch.empty((n_tokens, total_dim), dtype=out_dtype, device=device) if need_dqkv else dummy_g
    db_part = torch.empty((n_tok_ctas, total_dim), dtype=torch.float32, device=device) if need_db else cos_c
    cos_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
    sin_sb = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
    block_half = head_dim // 2
    has_gq, has_gk, has_gv = gq is not None, gk is not None, gv is not None
    single_batch = batch == 1
    pow2_seq = not single_batch and seq_len > 0 and (seq_len & (seq_len - 1)) == 0
    seq_shift = seq_len.bit_length() - 1 if pow2_seq else 0
    seq_mask = seq_len - 1 if pow2_seq else 0
    key = (
        "rotary_packed_qkv_half_bwd",
        dev_idx,
        out_dtype,
        cos_c.dtype,
        sin_c.dtype,
        block_half,
        single_batch,
        pow2_seq,
        has_gq,
        has_gk,
        has_gv,
        need_dqkv,
        need_db,
    )
    max_int = max(n_tokens, seq_len, rows_per_cta, total_dim, cos_sb, cos_c.stride(1), sin_sb, sin_c.stride(1))
    align = (
        (
            gq_p.data_ptr()
            | gk_p.data_ptr()
            | gv_p.data_ptr()
            | cos_c.data_ptr()
            | sin_c.data_ptr()
            | dqkv.data_ptr()
            | db_part.data_ptr()
        )
        & 15
    ) | (max_int >> 31)
    args = (
        gq_p,
        gk_p,
        gv_p,
        cos_c,
        sin_c,
        dqkv,
        db_part,
        n_tokens,
        seq_len,
        seq_shift,
        seq_mask,
        rows_per_cta,
        q_blocks,
        kv_blocks,
        dq,
        dk,
        total_dim,
        cos_sb,
        cos_c.stride(1),
        sin_sb,
        sin_c.stride(1),
    )
    if not try_direct_launch(_packed_qkv_half_rope_bwd_kernel, n_tok_ctas, total_blocks, 1, key, dev_idx, align, args):
        launch_triton_kernel(
            _packed_qkv_half_rope_bwd_kernel,
            (n_tok_ctas, total_blocks),
            key,
            dev_idx,
            align,
            args,
            {
                "BLOCK_HALF": block_half,
                "HEADS_PER_CTA": _PACKED_QKV_HEADS_PER_CTA,
                "SINGLE_BATCH": single_batch,
                "POW2_SEQ": pow2_seq,
                "HAS_GQ": has_gq,
                "HAS_GK": has_gk,
                "HAS_GV": has_gv,
                "NEEDS_DQKV": need_dqkv,
                "NEEDS_DB": need_db,
                "num_warps": 4,
            },
        )
    db_cat = reduce_dw_part(db_part, bias_dtype or torch.float32) if need_db else None
    return (dqkv if need_dqkv else None), db_cat


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "rows_per_cta",
        "q_blocks",
        "dq",
        "dk",
        "db_dim",
        "cos_sb",
        "cos_ss",
        "sin_sb",
        "sin_ss",
    ]
)
def _rotary_qk_half_bwd_db_kernel(
    gq_ptr,
    gk_ptr,
    cos_ptr,
    sin_ptr,
    dq_ptr,
    dk_ptr,
    db_part_ptr,
    n_tokens,
    seq_len,
    rows_per_cta,
    q_blocks,
    dq,
    dk,
    db_dim,
    cos_sb,
    cos_ss,
    sin_sb,
    sin_ss,
    BLOCK_HALF: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    HAS_GQ: tl.constexpr,
    HAS_GK: tl.constexpr,
    NEEDS_DQ: tl.constexpr,
    NEEDS_DK: tl.constexpr,
    NEEDS_DB_Q: tl.constexpr,
    NEEDS_DB_K: tl.constexpr,
):
    """2-D column-tiled persistent inverse half-cos RoPE writing separate contiguous ``dq``/``dk`` with fused
    ``db_q``/``db_k`` accumulation in registers (zero packed ``dqkv`` allocation and zero ``grad_v`` copy)."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    head_dim = 2 * BLOCK_HALF
    half_cols = tl.arange(0, BLOCK_HALF)
    heads = tl.arange(0, HEADS_PER_CTA)
    out_ty = dq_ptr.dtype.element_ty

    is_q = pid_h < q_blocks
    has_grad = HAS_GQ if is_q else HAS_GK
    need_out = NEEDS_DQ if is_q else NEEDS_DK
    need_db = NEEDS_DB_Q if is_q else NEEDS_DB_K
    if is_q:
        h_base = pid_h * HEADS_PER_CTA
        col_base = h_base * head_dim
        stride = dq
        in_ptr = gq_ptr
        out_ptr = dq_ptr
    else:
        h_base = (pid_h - q_blocks) * HEADS_PER_CTA
        col_base = dq + h_base * head_dim
        stride = dk
        in_ptr = gk_ptr
        out_ptr = dk_ptr

    h_offs = (h_base + heads[:, None]) * head_dim
    db_col_offs = col_base + heads[:, None] * head_dim
    db1 = tl.zeros((HEADS_PER_CTA, BLOCK_HALF), dtype=tl.float32)
    db2 = tl.zeros((HEADS_PER_CTA, BLOCK_HALF), dtype=tl.float32)
    t_start = pid_t * rows_per_cta

    for r_idx in range(0, rows_per_cta):
        t = t_start + r_idx
        if t < n_tokens and has_grad and (need_out or need_db):
            rows = t * stride + h_offs
            g1 = tl.load(in_ptr + rows + half_cols[None, :], eviction_policy="evict_first").to(tl.float32)
            g2 = tl.load(in_ptr + rows + BLOCK_HALF + half_cols[None, :], eviction_policy="evict_first").to(tl.float32)
            b = t // seq_len
            s = t - b * seq_len
            cos1 = tl.load(cos_ptr + b * cos_sb + s * cos_ss + half_cols).to(tl.float32)
            sin1 = tl.load(sin_ptr + b * sin_sb + s * sin_ss + half_cols).to(tl.float32)
            dx1 = (g1 * cos1[None, :] + g2 * sin1[None, :]).to(out_ty)
            dx2 = (g2 * cos1[None, :] - g1 * sin1[None, :]).to(out_ty)
            if need_out:
                tl.store(out_ptr + rows + half_cols[None, :], dx1, eviction_policy="evict_first")
                tl.store(out_ptr + rows + BLOCK_HALF + half_cols[None, :], dx2, eviction_policy="evict_first")
            if need_db:
                db1 += dx1.to(tl.float32)
                db2 += dx2.to(tl.float32)

    if need_db:
        db_rows = pid_t * db_dim + db_col_offs
        tl.store(db_part_ptr + db_rows + half_cols[None, :], db1)
        tl.store(db_part_ptr + db_rows + BLOCK_HALF + half_cols[None, :], db2)


def rotary_qk_half_bwd_with_db(
    grad_q: torch.Tensor | None,
    grad_k: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    out_dtype: torch.dtype,
    need_dq: bool,
    need_dk: bool,
    need_db_q: bool,
    need_db_k: bool,
    q_bias_dtype: torch.dtype | None = None,
    k_bias_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Separate-output inverse half-cos BSHD RoPE producing contiguous ``(dq, dk)`` and fused ``(db_q, db_k)``."""
    ref = grad_q if grad_q is not None else grad_k
    if ref is None or not (need_dq or need_dk or need_db_q or need_db_k):
        return None, None, None, None
    batch, seq_len = ref.shape[0], ref.shape[1]
    n_tokens = batch * seq_len
    dq_dim = q_heads * head_dim
    dk_dim = kv_heads * head_dim
    db_dim = dq_dim + dk_dim
    device = ref.device
    gq = (grad_q if grad_q.dtype == out_dtype else grad_q.to(out_dtype)).contiguous() if grad_q is not None else None
    gk = (grad_k if grad_k.dtype == out_dtype else grad_k.to(out_dtype)).contiguous() if grad_k is not None else None
    dummy_g = gq if gq is not None else gk
    assert dummy_g is not None
    has_gq, has_gk = gq is not None, gk is not None
    eff_need_dq = need_dq and has_gq
    eff_need_dk = need_dk and has_gk
    eff_need_db_q = need_db_q and has_gq
    eff_need_db_k = need_db_k and has_gk
    if not (eff_need_dq or eff_need_dk or eff_need_db_q or eff_need_db_k):
        return None, None, None, None
    if n_tokens == 0:
        dq_empty = (
            torch.empty((batch, seq_len, q_heads, head_dim), dtype=out_dtype, device=device) if eff_need_dq else None
        )
        dk_empty = (
            torch.empty((batch, seq_len, kv_heads, head_dim), dtype=out_dtype, device=device) if eff_need_dk else None
        )
        db_q_empty = (
            torch.zeros((dq_dim,), dtype=out_dtype if q_bias_dtype is None else q_bias_dtype, device=device)
            if eff_need_db_q
            else None
        )
        db_k_empty = (
            torch.zeros((dk_dim,), dtype=out_dtype if k_bias_dtype is None else k_bias_dtype, device=device)
            if eff_need_db_k
            else None
        )
        return dq_empty, dk_empty, db_q_empty, db_k_empty
    gq_p = gq if has_gq else dummy_g
    gk_p = gk if has_gk else dummy_g
    cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
    sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
    q_blocks = q_heads // _PACKED_QKV_HEADS_PER_CTA
    kv_blocks = kv_heads // _PACKED_QKV_HEADS_PER_CTA
    total_blocks = q_blocks + kv_blocks
    dev_idx = device.index
    sm_count = device_sm_count(dev_idx)
    n_tok_ctas = min(n_tokens, max(1, triton.cdiv(sm_count * 4, total_blocks)))
    rows_per_cta = triton.cdiv(n_tokens, n_tok_ctas)
    dq_out = (
        torch.empty((batch, seq_len, q_heads, head_dim), dtype=out_dtype, device=device) if eff_need_dq else dummy_g
    )
    dk_out = (
        torch.empty((batch, seq_len, kv_heads, head_dim), dtype=out_dtype, device=device) if eff_need_dk else dummy_g
    )
    need_any_db = eff_need_db_q or eff_need_db_k
    db_part = torch.empty((n_tok_ctas, db_dim), dtype=torch.float32, device=device) if need_any_db else cos_c
    cos_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
    sin_sb = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
    block_half = head_dim // 2
    key = (
        "rotary_qk_half_bwd_db",
        dev_idx,
        out_dtype,
        cos_c.dtype,
        sin_c.dtype,
        block_half,
        has_gq,
        has_gk,
        eff_need_dq,
        eff_need_dk,
        eff_need_db_q,
        eff_need_db_k,
    )
    max_int = max(n_tokens, seq_len, rows_per_cta, db_dim, cos_sb, cos_c.stride(1), sin_sb, sin_c.stride(1))
    align = (
        (
            gq_p.data_ptr()
            | gk_p.data_ptr()
            | cos_c.data_ptr()
            | sin_c.data_ptr()
            | dq_out.data_ptr()
            | dk_out.data_ptr()
            | db_part.data_ptr()
        )
        & 15
    ) | (max_int >> 31)
    args = (
        gq_p,
        gk_p,
        cos_c,
        sin_c,
        dq_out,
        dk_out,
        db_part,
        n_tokens,
        seq_len,
        rows_per_cta,
        q_blocks,
        dq_dim,
        dk_dim,
        db_dim,
        cos_sb,
        cos_c.stride(1),
        sin_sb,
        sin_c.stride(1),
    )
    if not try_direct_launch(_rotary_qk_half_bwd_db_kernel, n_tok_ctas, total_blocks, 1, key, dev_idx, align, args):
        launch_triton_kernel(
            _rotary_qk_half_bwd_db_kernel,
            (n_tok_ctas, total_blocks),
            key,
            dev_idx,
            align,
            args,
            {
                "BLOCK_HALF": block_half,
                "HEADS_PER_CTA": _PACKED_QKV_HEADS_PER_CTA,
                "HAS_GQ": has_gq,
                "HAS_GK": has_gk,
                "NEEDS_DQ": eff_need_dq,
                "NEEDS_DK": eff_need_dk,
                "NEEDS_DB_Q": eff_need_db_q,
                "NEEDS_DB_K": eff_need_db_k,
                "num_warps": 4,
            },
        )
    db_q = db_k = None
    if need_any_db:
        if eff_need_db_q and eff_need_db_k:
            db_sum = db_part.sum(dim=0)
            dt_q = out_dtype if q_bias_dtype is None else q_bias_dtype
            dt_k = out_dtype if k_bias_dtype is None else k_bias_dtype
            db_q = db_sum[:dq_dim].to(dt_q) if dt_q != torch.float32 else db_sum[:dq_dim]
            db_k = db_sum[dq_dim:].to(dt_k) if dt_k != torch.float32 else db_sum[dq_dim:]
        elif eff_need_db_q:
            db_sum_q = db_part[:, :dq_dim].sum(dim=0)
            dt_q = out_dtype if q_bias_dtype is None else q_bias_dtype
            db_q = db_sum_q.to(dt_q) if dt_q != torch.float32 else db_sum_q
        elif eff_need_db_k:
            db_sum_k = db_part[:, dq_dim:].sum(dim=0)
            dt_k = out_dtype if k_bias_dtype is None else k_bias_dtype
            db_k = db_sum_k.to(dt_k) if dt_k != torch.float32 else db_sum_k
    return (dq_out if eff_need_dq else None), (dk_out if eff_need_dk else None), db_q, db_k


class _FusedRotaryQKHalfWithBiasGrad(torch.autograd.Function):
    """Exact 16-head/CTA half-cos BSHD RoPE forward with separate-output persistent backward fusing ``db_q``/``db_k``."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_bias: torch.Tensor | None,
        k_bias: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q4 = _prepare_4d(q, 2)
        k4 = _prepare_4d(k, 2)
        out_q_dtype = torch.promote_types(q4.dtype, cos.dtype)
        out_k_dtype = torch.promote_types(k4.dtype, cos.dtype)
        out_q, out_k = _launch_rotary(
            q4,
            k4,
            cos,
            sin,
            out_q_dtype=out_q_dtype,
            out_k_dtype=out_k_dtype,
            interleaved_in=False,
            half_cos=True,
            is_bwd=False,
        )
        ctx.save_for_backward(cos, sin)
        ctx.q_dtype = q4.dtype
        ctx.q_heads = q.shape[2]
        ctx.kv_heads = k.shape[2]
        ctx.head_dim = q.shape[3]
        ctx.q_bias_dtype = q_bias.dtype if q_bias is not None else q4.dtype
        ctx.k_bias_dtype = k_bias.dtype if k_bias is not None else k4.dtype
        return out_q.transpose(1, 2), out_k.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None):
        cos, sin = ctx.saved_tensors
        dq, dk, db_q, db_k = rotary_qk_half_bwd_with_db(
            grad_q,
            grad_k,
            cos,
            sin,
            ctx.q_heads,
            ctx.kv_heads,
            ctx.head_dim,
            out_dtype=ctx.q_dtype,
            need_dq=ctx.needs_input_grad[0],
            need_dk=ctx.needs_input_grad[1],
            need_db_q=ctx.needs_input_grad[4],
            need_db_k=ctx.needs_input_grad[5],
            q_bias_dtype=ctx.q_bias_dtype,
            k_bias_dtype=ctx.k_bias_dtype,
        )
        return dq, dk, None, None, db_q, db_k


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "seq_shift",
        "seq_mask",
        "rows_per_cta",
        "q_blocks",
        "kv_blocks",
        "dq",
        "dk",
        "dkv",
        "db_dim",
        "cos_sb",
        "cos_ss",
        "sin_sb",
        "sin_ss",
    ]
)
def _rotary_qkv_half_bwd_packed_kv_kernel(
    gq_ptr,
    gk_ptr,
    gv_ptr,
    cos_ptr,
    sin_ptr,
    dq_ptr,
    dkv_ptr,
    db_part_ptr,
    n_tokens,
    seq_len,
    seq_shift,
    seq_mask,
    rows_per_cta,
    q_blocks,
    kv_blocks,
    dq,
    dk,
    dkv,
    db_dim,
    cos_sb,
    cos_ss,
    sin_sb,
    sin_ss,
    BLOCK_HALF: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    POW2_SEQ: tl.constexpr,
    HAS_GQ: tl.constexpr,
    HAS_GK: tl.constexpr,
    HAS_GV: tl.constexpr,
    NEEDS_DQ: tl.constexpr,
    NEEDS_DK: tl.constexpr,
    NEEDS_DV: tl.constexpr,
    NEEDS_DB_Q: tl.constexpr,
    NEEDS_DB_K: tl.constexpr,
    NEEDS_DB_V: tl.constexpr,
):
    """2-D column-tiled persistent inverse half-cos RoPE writing ``dq`` (in-place when safe) and compact packed
    ``dkv = [dk, dv]`` while accumulating ``(db_q, db_k, db_v)`` in registers."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    head_dim = 2 * BLOCK_HALF
    half_cols = tl.arange(0, BLOCK_HALF)
    heads = tl.arange(0, HEADS_PER_CTA)
    out_ty = dq_ptr.dtype.element_ty

    is_q = pid_h < q_blocks
    is_k = (pid_h >= q_blocks) & (pid_h < q_blocks + kv_blocks)
    if is_q:
        has_grad = HAS_GQ
        need_out = NEEDS_DQ
        need_db = NEEDS_DB_Q
        h_base = pid_h * HEADS_PER_CTA
        col_base = h_base * head_dim
        in_stride = dq
        out_stride = dq
        out_col_off = col_base
        in_ptr = gq_ptr
        out_ptr = dq_ptr
    elif is_k:
        has_grad = HAS_GK
        need_out = NEEDS_DK
        need_db = NEEDS_DB_K
        h_base = (pid_h - q_blocks) * HEADS_PER_CTA
        col_base = dq + h_base * head_dim
        in_stride = dk
        out_stride = dkv
        out_col_off = h_base * head_dim
        in_ptr = gk_ptr
        out_ptr = dkv_ptr
    else:
        has_grad = HAS_GV
        need_out = NEEDS_DV
        need_db = NEEDS_DB_V
        h_base = (pid_h - q_blocks - kv_blocks) * HEADS_PER_CTA
        col_base = dq + dk + h_base * head_dim
        in_stride = dk
        out_stride = dkv
        out_col_off = dk + h_base * head_dim
        in_ptr = gv_ptr
        out_ptr = dkv_ptr

    in_h_offs = (h_base + heads[:, None]) * head_dim
    out_h_offs = out_col_off + heads[:, None] * head_dim
    db_col_offs = col_base + heads[:, None] * head_dim
    db1 = tl.zeros((HEADS_PER_CTA, BLOCK_HALF), dtype=tl.float32)
    db2 = tl.zeros((HEADS_PER_CTA, BLOCK_HALF), dtype=tl.float32)
    t_start = pid_t * rows_per_cta

    for r_idx in range(0, rows_per_cta):
        t = t_start + r_idx
        if t < n_tokens and has_grad and (need_out or need_db):
            in_rows = t * in_stride + in_h_offs
            out_rows = t * out_stride + out_h_offs
            g1 = tl.load(in_ptr + in_rows + half_cols[None, :], eviction_policy="evict_first").to(tl.float32)
            g2 = tl.load(in_ptr + in_rows + BLOCK_HALF + half_cols[None, :], eviction_policy="evict_first").to(
                tl.float32
            )
            if is_q or is_k:
                if SINGLE_BATCH:
                    b = 0
                    s = t
                elif POW2_SEQ:
                    b = t >> seq_shift
                    s = t & seq_mask
                else:
                    b = t // seq_len
                    s = t - b * seq_len
                cos1 = tl.load(cos_ptr + b * cos_sb + s * cos_ss + half_cols).to(tl.float32)
                sin1 = tl.load(sin_ptr + b * sin_sb + s * sin_ss + half_cols).to(tl.float32)
                dx1 = (g1 * cos1[None, :] + g2 * sin1[None, :]).to(out_ty)
                dx2 = (g2 * cos1[None, :] - g1 * sin1[None, :]).to(out_ty)
            else:
                dx1 = g1.to(out_ty)
                dx2 = g2.to(out_ty)
            if need_out:
                tl.store(out_ptr + out_rows + half_cols[None, :], dx1)
                tl.store(out_ptr + out_rows + BLOCK_HALF + half_cols[None, :], dx2)
            if need_db:
                db1 += dx1.to(tl.float32)
                db2 += dx2.to(tl.float32)

    if need_db:
        db_rows = pid_t * db_dim + db_col_offs
        tl.store(db_part_ptr + db_rows + half_cols[None, :], db1)
        tl.store(db_part_ptr + db_rows + BLOCK_HALF + half_cols[None, :], db2)


def rotary_qkv_half_bwd_inplace_dq_packed_dkv(
    grad_q: torch.Tensor | None,
    grad_k: torch.Tensor | None,
    grad_v: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    out_dtype: torch.dtype,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_db_q: bool,
    need_db_k: bool,
    need_db_v: bool,
    q_bias_dtype: torch.dtype | None = None,
    k_bias_dtype: torch.dtype | None = None,
    v_bias_dtype: torch.dtype | None = None,
    inplace_dq: bool = False,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Inverse half-cos BSHD RoPE producing 2-D ``dq`` (optionally in-place on ``grad_q`` when ``inplace_dq=True``
    and uniquely owned), compact packed 2-D ``dkv = [dk, dv]`` (only halves whose ``need_dk``/``need_dv`` and input
    grad are both present are populated), and fused ``(db_q, db_k, db_v)``."""
    if (
        q_heads <= 0
        or kv_heads <= 0
        or q_heads % _PACKED_QKV_HEADS_PER_CTA != 0
        or kv_heads % _PACKED_QKV_HEADS_PER_CTA != 0
        or head_dim <= 0
        or head_dim % 2 != 0
        or (head_dim & (head_dim - 1)) != 0
    ):
        raise ValueError(
            f"rotary_qkv_half_bwd_inplace_dq_packed_dkv requires head counts divisible by "
            f"{_PACKED_QKV_HEADS_PER_CTA} and power-of-2 even head_dim; got "
            f"q_heads={q_heads}, kv_heads={kv_heads}, head_dim={head_dim}"
        )
    ref = grad_q if grad_q is not None else (grad_k if grad_k is not None else grad_v)
    if ref is None or not (need_dq or need_dk or need_dv or need_db_q or need_db_k or need_db_v):
        return None, None, None, None, None
    batch, seq_len = ref.shape[0], ref.shape[1]
    n_tokens = batch * seq_len
    dq_dim = q_heads * head_dim
    dk_dim = kv_heads * head_dim
    dkv_dim = 2 * dk_dim
    db_dim = dq_dim + dkv_dim
    device = ref.device
    gq_stor = grad_q.untyped_storage().data_ptr() if grad_q is not None else 0
    can_inplace_q = (
        inplace_dq
        and not torch.is_anomaly_enabled()
        and grad_q is not None
        and type(grad_q) is torch.Tensor
        and grad_q.dtype == out_dtype
        and grad_q.is_contiguous()
        and grad_q._base is None
        and not grad_q.requires_grad
        and (grad_k is None or gq_stor != grad_k.untyped_storage().data_ptr())
        and (grad_v is None or gq_stor != grad_v.untyped_storage().data_ptr())
        and gq_stor != cos.untyped_storage().data_ptr()
        and gq_stor != sin.untyped_storage().data_ptr()
    )
    gq = (
        grad_q
        if can_inplace_q
        else (
            (grad_q if grad_q.dtype == out_dtype else grad_q.to(out_dtype)).contiguous()
            if grad_q is not None
            else None
        )
    )
    gk = (grad_k if grad_k.dtype == out_dtype else grad_k.to(out_dtype)).contiguous() if grad_k is not None else None
    gv = (grad_v if grad_v.dtype == out_dtype else grad_v.to(out_dtype)).contiguous() if grad_v is not None else None
    dummy_g = gq if gq is not None else (gk if gk is not None else gv)
    assert dummy_g is not None
    has_gq, has_gk, has_gv = gq is not None, gk is not None, gv is not None
    eff_need_dq = need_dq and has_gq
    eff_need_dk = need_dk and has_gk
    eff_need_dv = need_dv and has_gv
    eff_need_db_q = need_db_q and has_gq
    eff_need_db_k = need_db_k and has_gk
    eff_need_db_v = need_db_v and has_gv
    need_any_dkv = eff_need_dk or eff_need_dv
    need_any_db = eff_need_db_q or eff_need_db_k or eff_need_db_v
    if not (eff_need_dq or need_any_dkv or need_any_db):
        return None, None, None, None, None
    dt_q = out_dtype if q_bias_dtype is None else q_bias_dtype
    dt_k = out_dtype if k_bias_dtype is None else k_bias_dtype
    dt_v = out_dtype if v_bias_dtype is None else v_bias_dtype
    if n_tokens == 0:
        return (
            torch.empty((0, dq_dim), dtype=out_dtype, device=device) if eff_need_dq else None,
            torch.empty((0, dkv_dim), dtype=out_dtype, device=device) if need_any_dkv else None,
            torch.zeros((dq_dim,), dtype=dt_q, device=device) if eff_need_db_q else None,
            torch.zeros((dk_dim,), dtype=dt_k, device=device) if eff_need_db_k else None,
            torch.zeros((dk_dim,), dtype=dt_v, device=device) if eff_need_db_v else None,
        )
    gq_p = gq if has_gq else dummy_g
    gk_p = gk if has_gk else dummy_g
    gv_p = gv if has_gv else dummy_g
    cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
    sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
    q_blocks = q_heads // _PACKED_QKV_HEADS_PER_CTA
    kv_blocks = kv_heads // _PACKED_QKV_HEADS_PER_CTA
    total_blocks = q_blocks + 2 * kv_blocks
    dev_idx = device.index
    sm_count = device_sm_count(dev_idx)
    block_half = head_dim // 2
    if n_tokens >= 4096:
        num_warps = 1 if block_half <= 32 else (2 if block_half <= 64 else 4)
        ctas_per_sm = 12 if num_warps == 1 else (8 if num_warps == 2 else 4)
    else:
        num_warps = 4
        ctas_per_sm = 4
    n_tok_ctas = min(n_tokens, max(1, triton.cdiv(sm_count * ctas_per_sm, total_blocks)))
    rows_per_cta = triton.cdiv(n_tokens, n_tok_ctas)
    if eff_need_dq:
        dq_out = (
            gq.view(n_tokens, dq_dim)
            if can_inplace_q
            else torch.empty((n_tokens, dq_dim), dtype=out_dtype, device=device)
        )
    else:
        dq_out = dummy_g
    dkv_out = torch.empty((n_tokens, dkv_dim), dtype=out_dtype, device=device) if need_any_dkv else dummy_g
    db_part = torch.empty((n_tok_ctas, db_dim), dtype=torch.float32, device=device) if need_any_db else cos_c
    cos_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
    sin_sb = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
    single_batch = batch == 1
    pow2_seq = not single_batch and seq_len > 0 and (seq_len & (seq_len - 1)) == 0
    seq_shift = seq_len.bit_length() - 1 if pow2_seq else 0
    seq_mask = seq_len - 1 if pow2_seq else 0
    key = (
        "rotary_qkv_half_bwd_packed_kv",
        dev_idx,
        out_dtype,
        cos_c.dtype,
        sin_c.dtype,
        block_half,
        single_batch,
        pow2_seq,
        has_gq,
        has_gk,
        has_gv,
        eff_need_dq,
        eff_need_dk,
        eff_need_dv,
        eff_need_db_q,
        eff_need_db_k,
        eff_need_db_v,
        num_warps,
    )
    max_int = max(n_tokens, seq_len, rows_per_cta, db_dim, cos_sb, cos_c.stride(1), sin_sb, sin_c.stride(1))
    align = (
        (
            gq_p.data_ptr()
            | gk_p.data_ptr()
            | gv_p.data_ptr()
            | cos_c.data_ptr()
            | sin_c.data_ptr()
            | dq_out.data_ptr()
            | dkv_out.data_ptr()
            | db_part.data_ptr()
        )
        & 15
    ) | (max_int >> 31)
    args = (
        gq_p,
        gk_p,
        gv_p,
        cos_c,
        sin_c,
        dq_out,
        dkv_out,
        db_part,
        n_tokens,
        seq_len,
        seq_shift,
        seq_mask,
        rows_per_cta,
        q_blocks,
        kv_blocks,
        dq_dim,
        dk_dim,
        dkv_dim,
        db_dim,
        cos_sb,
        cos_c.stride(1),
        sin_sb,
        sin_c.stride(1),
    )
    if not try_direct_launch(
        _rotary_qkv_half_bwd_packed_kv_kernel, n_tok_ctas, total_blocks, 1, key, dev_idx, align, args
    ):
        launch_triton_kernel(
            _rotary_qkv_half_bwd_packed_kv_kernel,
            (n_tok_ctas, total_blocks),
            key,
            dev_idx,
            align,
            args,
            {
                "BLOCK_HALF": block_half,
                "HEADS_PER_CTA": _PACKED_QKV_HEADS_PER_CTA,
                "SINGLE_BATCH": single_batch,
                "POW2_SEQ": pow2_seq,
                "HAS_GQ": has_gq,
                "HAS_GK": has_gk,
                "HAS_GV": has_gv,
                "NEEDS_DQ": eff_need_dq,
                "NEEDS_DK": eff_need_dk,
                "NEEDS_DV": eff_need_dv,
                "NEEDS_DB_Q": eff_need_db_q,
                "NEEDS_DB_K": eff_need_db_k,
                "NEEDS_DB_V": eff_need_db_v,
                "num_warps": num_warps,
            },
        )
    db_q = db_k = db_v = None
    if need_any_db:
        if eff_need_db_q and eff_need_db_k and eff_need_db_v and dt_q == dt_k == dt_v:
            db_all = reduce_dw_part(db_part, dt_q)
            db_q, db_k, db_v = db_all.split((dq_dim, dk_dim, dk_dim), dim=0)
        else:
            if eff_need_db_q:
                s_q = db_part[:, :dq_dim].sum(dim=0)
                db_q = s_q.to(dt_q) if dt_q != torch.float32 else s_q
            if eff_need_db_k:
                s_k = db_part[:, dq_dim : dq_dim + dk_dim].sum(dim=0)
                db_k = s_k.to(dt_k) if dt_k != torch.float32 else s_k
            if eff_need_db_v:
                s_v = db_part[:, dq_dim + dk_dim :].sum(dim=0)
                db_v = s_v.to(dt_v) if dt_v != torch.float32 else s_v
    return (dq_out if eff_need_dq else None), (dkv_out if need_any_dkv else None), db_q, db_k, db_v


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "seq_shift",
        "seq_mask",
        "rows_per_cta",
        "q_blocks",
        "kv_blocks",
        "h_q",
        "h_k",
        "dq_dim",
        "dk_dim",
        "qkv_dim",
        "cos_sb",
        "cos_ss",
        "sin_sb",
        "sin_ss",
    ]
)
def _rotary_qkv_half_fwd_kernel(
    qkv_ptr,
    cos_ptr,
    sin_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    n_tokens,
    seq_len,
    seq_shift,
    seq_mask,
    rows_per_cta,
    q_blocks,
    kv_blocks,
    h_q,
    h_k,
    dq_dim,
    dk_dim,
    qkv_dim,
    cos_sb,
    cos_ss,
    sin_sb,
    sin_ss,
    BLOCK_HALF: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    EVEN_H: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    POW2_SEQ: tl.constexpr,
):
    """Fused 1-warp BSHD half-cos Q/K RoPE + V contiguous extract directly from stacked ``[B, S, dq+dk+dv]``."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    row_start = pid_t * rows_per_cta
    if row_start >= n_tokens:
        return
    row_end = tl.minimum(row_start + rows_per_cta, n_tokens)
    full_cols = tl.arange(0, 2 * BLOCK_HALF)
    half_cols = tl.arange(0, BLOCK_HALF)
    out_dtype = out_q_ptr.dtype.element_ty

    if pid_h >= q_blocks + kv_blocks:
        h_offs = (pid_h - q_blocks - kv_blocks) * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
        in_col_base = dq_dim + dk_dim + h_offs[:, None] * (2 * BLOCK_HALF) + full_cols[None, :]
        out_col_base = h_offs[:, None] * (2 * BLOCK_HALF) + full_cols[None, :]
        if EVEN_H:
            for row in range(row_start, row_end):
                v = tl.load(qkv_ptr + row * qkv_dim + in_col_base, eviction_policy="evict_first")
                tl.store(out_v_ptr + row * dk_dim + out_col_base, v)
        else:
            h_mask = h_offs < h_k
            for row in range(row_start, row_end):
                v = tl.load(
                    qkv_ptr + row * qkv_dim + in_col_base,
                    mask=h_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                tl.store(out_v_ptr + row * dk_dim + out_col_base, v, mask=h_mask[:, None])
        return

    is_q = pid_h < q_blocks
    if is_q:
        h_offs = pid_h * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
        h_lim = h_q
        in_offset = 0
        out_ptr = out_q_ptr
        out_row_stride = dq_dim
    else:
        h_offs = (pid_h - q_blocks) * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
        h_lim = h_k
        in_offset = dq_dim
        out_ptr = out_k_ptr
        out_row_stride = dk_dim

    in_col_base = in_offset + h_offs[:, None] * (2 * BLOCK_HALF) + full_cols[None, :]
    out_col_base = h_offs[:, None] * (2 * BLOCK_HALF) + full_cols[None, :]
    if not EVEN_H:
        h_mask = h_offs < h_lim

    for row in range(row_start, row_end):
        if SINGLE_BATCH:
            b = 0
            s = row
        elif POW2_SEQ:
            b = row >> seq_shift
            s = row & seq_mask
        else:
            b = row // seq_len
            s = row - b * seq_len
        c = tl.load(cos_ptr + b * cos_sb + s * cos_ss + half_cols, eviction_policy="evict_last").to(tl.float32)
        sn = tl.load(sin_ptr + b * sin_sb + s * sin_ss + half_cols, eviction_policy="evict_last").to(tl.float32)
        if EVEN_H:
            x_full = tl.load(qkv_ptr + row * qkv_dim + in_col_base, eviction_policy="evict_first")
        else:
            x_full = tl.load(
                qkv_ptr + row * qkv_dim + in_col_base, mask=h_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
        x1_raw, x2_raw = tl.split(tl.permute(tl.reshape(x_full, (HEADS_PER_CTA, 2, BLOCK_HALF)), (0, 2, 1)))
        x1, x2 = x1_raw.to(tl.float32), x2_raw.to(tl.float32)
        y1 = (x1 * c[None, :] - x2 * sn[None, :]).to(out_dtype)
        y2 = (x2 * c[None, :] + x1 * sn[None, :]).to(out_dtype)
        y_full = tl.reshape(tl.permute(tl.join(y1, y2), (0, 2, 1)), (HEADS_PER_CTA, 2 * BLOCK_HALF))
        if EVEN_H:
            tl.store(out_ptr + row * out_row_stride + out_col_base, y_full)
        else:
            tl.store(out_ptr + row * out_row_stride + out_col_base, y_full, mask=h_mask[:, None])


def fused_rotary_qkv_half_fwd(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dq: int,
    dk: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused BSHD half-cos Q/K RoPE + V contiguous extract directly from stacked ``qkv`` ``[B, S, dq+dk+dv]``."""
    hidden_shape = (*qkv.shape[:-1], -1, head_dim)
    dv = qkv.shape[-1] - dq - dk
    bsz, seq_len = (qkv.shape[0], qkv.shape[1]) if qkv.ndim == 3 else (0, 0)
    if (
        not qkv.is_cuda
        or not qkv.is_contiguous()
        or qkv.ndim != 3
        or qkv.dtype not in _TRITON_DTYPES
        or dq <= 0
        or dk <= 0
        or dk != dv
        or head_dim not in (64, 128)
        or dq % head_dim != 0
        or dk % head_dim != 0
        or cos.shape[-1] != head_dim // 2
        or sin.shape[-1] != head_dim // 2
        or cos.device != qkv.device
        or sin.device != qkv.device
        or cos.ndim != 3
        or sin.ndim != 3
        or cos.shape[0] not in (1, bsz)
        or sin.shape[0] not in (1, bsz)
        or cos.shape[1] != seq_len
        or sin.shape[1] != seq_len
    ):
        q_raw = qkv[..., :dq].view(hidden_shape)
        k_raw = qkv[..., dq : dq + dk].view(hidden_shape)
        v_out = qkv[..., dq + dk :].contiguous().view(hidden_shape)
        q_out, k_out = fused_rotary_pos_emb_half(q_raw, k_raw, cos, sin, unsqueeze_dim=2)
        return q_out, k_out, v_out

    bsz, seq_len, qkv_dim = qkv.shape
    h_q = dq // head_dim
    h_k = dk // head_dim
    n_tokens = bsz * seq_len
    out_q = torch.empty((bsz, seq_len, h_q, head_dim), device=qkv.device, dtype=qkv.dtype)
    out_k = torch.empty((bsz, seq_len, h_k, head_dim), device=qkv.device, dtype=qkv.dtype)
    out_v = torch.empty((bsz, seq_len, h_k, head_dim), device=qkv.device, dtype=qkv.dtype)
    if n_tokens == 0:
        return out_q, out_k, out_v

    cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
    sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
    cos_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
    sin_sb = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
    single_batch = bsz == 1
    pow2_seq = (not single_batch) and seq_len > 0 and (seq_len & (seq_len - 1)) == 0
    seq_shift = (seq_len.bit_length() - 1) if pow2_seq else 0
    seq_mask = (seq_len - 1) if pow2_seq else 0

    block_half = head_dim // 2
    heads_per_cta = _PACKED_QKV_HEADS_PER_CTA
    q_blocks = triton.cdiv(h_q, heads_per_cta)
    kv_blocks = triton.cdiv(h_k, heads_per_cta)
    total_blocks = q_blocks + 2 * kv_blocks
    even_h = (h_q % heads_per_cta == 0) and (h_k % heads_per_cta == 0)
    rows_per_cta = 4 if n_tokens >= 4096 else 1
    n_tok_ctas = triton.cdiv(n_tokens, rows_per_cta)
    num_warps = 1 if block_half <= 32 else 2

    dev_idx = qkv.device.index or 0
    key = (
        _rotary_qkv_half_fwd_kernel,
        dev_idx,
        qkv.dtype,
        cos_c.dtype,
        sin_c.dtype,
        block_half,
        heads_per_cta,
        even_h,
        single_batch,
        pow2_seq,
        num_warps,
    )
    max_int = (
        n_tokens
        | seq_len
        | rows_per_cta
        | q_blocks
        | kv_blocks
        | h_q
        | h_k
        | dq
        | dk
        | qkv_dim
        | cos_sb
        | cos_c.stride(1)
        | sin_sb
        | sin_c.stride(1)
    )
    align = (
        (qkv.data_ptr() | cos_c.data_ptr() | sin_c.data_ptr() | out_q.data_ptr() | out_k.data_ptr() | out_v.data_ptr())
        & 15
    ) | (max_int >> 31)
    args = (
        qkv,
        cos_c,
        sin_c,
        out_q,
        out_k,
        out_v,
        n_tokens,
        seq_len,
        seq_shift,
        seq_mask,
        rows_per_cta,
        q_blocks,
        kv_blocks,
        h_q,
        h_k,
        dq,
        dk,
        qkv_dim,
        cos_sb,
        cos_c.stride(1),
        sin_sb,
        sin_c.stride(1),
    )
    if not try_direct_launch(_rotary_qkv_half_fwd_kernel, n_tok_ctas, total_blocks, 1, key, dev_idx, align, args):
        launch_triton_kernel(
            _rotary_qkv_half_fwd_kernel,
            (n_tok_ctas, total_blocks),
            key,
            dev_idx,
            align,
            args,
            {
                "BLOCK_HALF": block_half,
                "HEADS_PER_CTA": heads_per_cta,
                "EVEN_H": even_h,
                "SINGLE_BATCH": single_batch,
                "POW2_SEQ": pow2_seq,
                "num_warps": num_warps,
            },
        )
    return out_q, out_k, out_v
