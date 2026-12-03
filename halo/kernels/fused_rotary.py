"""Bit-exact single-pass 2-D tiled Triton rotary embedding with fused ``[B, S, H, D] -> [B, H, S, D]`` layout.

Matches eager ``(x * cos.unsqueeze(2)) + (rotate_half(x) * sin.unsqueeze(2))`` bit-for-bit in both forward and
backward for bfloat16 and float16 by rounding each product to the operand dtype before summing, eliminating
``rotate_half`` allocations and the downstream transpose copy."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_MAX_HEAD_DIM = 512
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


def supports_fused_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    """Whether ``(x, cos, sin)`` qualifies for the bit-exact Triton rotary kernel."""
    if not (x.is_cuda and cos.is_cuda and sin.is_cuda):
        return False
    if x.ndim != 4 or cos.ndim != 3 or sin.ndim != 3:
        return False
    head_dim = x.shape[-1]
    if head_dim < 2 or head_dim > _MAX_HEAD_DIM or head_dim % 2 != 0:
        return False
    if cos.shape != sin.shape or cos.shape[-1] != head_dim or cos.shape[1] != x.shape[1]:
        return False
    if cos.shape[0] not in (1, x.shape[0]):
        return False
    if x.dtype not in _SUPPORTED_DTYPES or cos.dtype != x.dtype or sin.dtype != x.dtype:
        return False
    if x.stride(-1) != 1 or cos.stride(-1) != 1 or sin.stride(-1) != 1:
        return False
    return not cos.requires_grad and not sin.requires_grad


def _tile_shape(head_dim: int) -> tuple[int, int, int, int]:
    """``(half_dim, block_half, block_m, num_warps)`` targeting ~1,024 elements per half per CTA."""
    half_dim = head_dim // 2
    block_half = triton.next_power_of_2(half_dim)
    block_m = 4 if block_half >= 256 else (8 if block_half >= 128 else 16)
    return half_dim, block_half, block_m, 4


@triton.jit
def _mul_rn(a, b):
    """Non-contracting IEEE fp32 multiply matching PyTorch's CUDA elementwise kernel without FMA fusion."""
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _add_rn(a, b):
    """Non-contracting IEEE fp32 add matching PyTorch's CUDA elementwise kernel without FMA fusion."""
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "seq_len",
        "num_heads",
        "x_sb",
        "x_ss",
        "x_sh",
        "o_sb",
        "o_ss",
        "o_sh",
        "cs_sb",
        "cs_ss",
    ]
)
def _rotary_exact_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    n_rows,
    seq_len,
    num_heads,
    x_sb,
    x_ss,
    x_sh,
    o_sb,
    o_ss,
    o_sh,
    cs_sb,
    cs_ss,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    COS_B_IS_ONE: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BLOCK_HALF)
    col_mask = cols < HALF_DIM
    mask = row_mask[:, None] & col_mask[None, :]

    s = rows % seq_len
    bh = rows // seq_len
    h = bh % num_heads
    b = bh // num_heads

    x_base = x_ptr + (b * x_sb + s * x_ss + h * x_sh)[:, None]
    x1 = tl.load(x_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    cs_off = (s * cs_ss) if COS_B_IS_ONE else (b * cs_sb + s * cs_ss)
    c1 = tl.load(cos_ptr + cs_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cs_off[:, None] + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + cs_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + cs_off[:, None] + HALF_DIM + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    out_ty = out_ptr.dtype.element_ty
    # Non-contracting mul.rn.f32 / add.rn.f32 prevents ptxas from fusing mul+add into fma.rn.bf16/f16, preserving
    # bit-for-bit parity with eager (x * cos) + (rotate_half(x) * sin).
    if BACKWARD:
        p1 = _mul_rn(x1, c1).to(out_ty)
        q1 = _mul_rn(x2, s2).to(out_ty)
        o1 = _add_rn(p1.to(tl.float32), q1.to(tl.float32)).to(out_ty)
        p2 = _mul_rn(x2, c2).to(out_ty)
        q2 = (-_mul_rn(x1, s1)).to(out_ty)
        o2 = _add_rn(p2.to(tl.float32), q2.to(tl.float32)).to(out_ty)
    else:
        p1 = _mul_rn(x1, c1).to(out_ty)
        q1 = _mul_rn(-x2, s1).to(out_ty)
        o1 = _add_rn(p1.to(tl.float32), q1.to(tl.float32)).to(out_ty)
        p2 = _mul_rn(x2, c2).to(out_ty)
        q2 = _mul_rn(x1, s2).to(out_ty)
        o2 = _add_rn(p2.to(tl.float32), q2.to(tl.float32)).to(out_ty)

    o_base = out_ptr + (b * o_sb + s * o_ss + h * o_sh)[:, None]
    tl.store(o_base + cols[None, :], o1, mask=mask)
    tl.store(o_base + HALF_DIM + cols[None, :], o2, mask=mask)


def _launch_rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out: torch.Tensor,
    *,
    x_strides_bsh: tuple[int, int, int],
    o_strides_bsh: tuple[int, int, int],
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    backward: bool,
) -> None:
    n_rows = batch * num_heads * seq_len
    if n_rows == 0:
        return
    half_dim, block_half, block_m, num_warps = _tile_shape(head_dim)
    _rotary_exact_kernel[(triton.cdiv(n_rows, block_m),)](
        x,
        cos,
        sin,
        out,
        n_rows,
        seq_len,
        num_heads,
        x_strides_bsh[0],
        x_strides_bsh[1],
        x_strides_bsh[2],
        o_strides_bsh[0],
        o_strides_bsh[1],
        o_strides_bsh[2],
        cos.stride(0),
        cos.stride(1),
        HALF_DIM=half_dim,
        BLOCK_HALF=block_half,
        BLOCK_M=block_m,
        COS_B_IS_ONE=cos.shape[0] == 1,
        BACKWARD=backward,
        num_warps=num_warps,
    )


class _FusedRotaryBSHDToBHSD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, seq_len, num_heads, head_dim = x.shape
        out = torch.empty((batch, num_heads, seq_len, head_dim), dtype=x.dtype, device=x.device)
        _launch_rotary(
            x,
            cos,
            sin,
            out,
            x_strides_bsh=(x.stride(0), x.stride(1), x.stride(2)),
            o_strides_bsh=(out.stride(0), out.stride(2), out.stride(1)),
            batch=batch,
            seq_len=seq_len,
            num_heads=num_heads,
            head_dim=head_dim,
            backward=False,
        )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(cos, sin)
            ctx.x_dtype = x.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (cos, sin) = ctx.saved_tensors
        if dy.dtype != ctx.x_dtype:
            dy = dy.to(ctx.x_dtype)
        if dy.stride(-1) != 1:
            dy = dy.contiguous()
        batch, num_heads, seq_len, head_dim = dy.shape
        dx = torch.empty((batch, seq_len, num_heads, head_dim), dtype=ctx.x_dtype, device=dy.device)
        _launch_rotary(
            dy,
            cos,
            sin,
            dx,
            x_strides_bsh=(dy.stride(0), dy.stride(2), dy.stride(1)),
            o_strides_bsh=(dx.stride(0), dx.stride(1), dx.stride(2)),
            batch=batch,
            seq_len=seq_len,
            num_heads=num_heads,
            head_dim=head_dim,
            backward=True,
        )
        return dx, None, None


def _rotary_torch_bshd_to_bhsd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return ((x * cos.unsqueeze(2)) + (rot * sin.unsqueeze(2))).transpose(1, 2)


def fused_rotary_bshd_to_bhsd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Bit-exact rotary embedding on ``[B, S, H, D]`` returning contiguous ``[B, H, S, D]`` on CUDA."""
    if supports_fused_rotary(x, cos, sin):
        return _FusedRotaryBSHDToBHSD.apply(x, cos, sin)
    return _rotary_torch_bshd_to_bhsd(x, cos, sin)


def warm_fused_rotary_kernels(
    head_dims: tuple[int, ...], *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile forward and backward Triton rotary kernels for ``head_dims`` at load so no rank compiles mid-step."""
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if dtype not in _SUPPORTED_DTYPES:
        return
    for head_dim in sorted(set(head_dims)):
        if head_dim < 2 or head_dim > _MAX_HEAD_DIM or head_dim % 2 != 0:
            continue
        for cos_b in (1, 2):
            x = torch.zeros((2, 4, 2, head_dim), dtype=dtype, device=device, requires_grad=True)
            cos = torch.ones((cos_b, 4, head_dim), dtype=dtype, device=device)
            sin = torch.zeros((cos_b, 4, head_dim), dtype=dtype, device=device)
            fused_rotary_bshd_to_bhsd(x, cos, sin).sum().backward()
