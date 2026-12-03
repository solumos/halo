"""Fused Triton dequantization of a block-scaled expert bank (NVFP4 or MXFP8) to bf16: one kernel reads the packed
weights and their block scales once and writes the bf16 weights, bit-identical to the eager
:func:`~halo.kernels.lowp.quantization.dequantize`."""

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN

# Output elements per tile along K: a multiple of both formats' block sizes (16, 32) that divides 2304 and 4608.
FUSED_DEQUANT_BLOCK = 256
# Rows processed per CTA: widens HBM transactions and cuts CTA launch count 16x while staying exact on odd row counts.
_DEQUANT_BLOCK_M = 16
# A kernel reads a module-level value only as a constexpr.
_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)


@triton.jit
def _decode_e2m1(code):
    """fp32 value of each e2m1 code (bit 3 the sign): 0, 0.5, 1, 1.5, 2, 3, 4, 6 (code 8 is -0.0)."""
    c = code.to(tl.int32)
    mag = c & 7
    bits = tl.where(mag == 0, 0, tl.where(mag == 1, 0x3F000000, 0x3F000000 + (mag << 22)))
    bits = bits | ((c & 8) << 28)
    return bits.to(tl.float32, bitcast=True)


# One binary per ``K``: K is a multiple of 256 so ``data_ptr`` and ``scales_ptr`` stay 16-byte aligned for every
# slice (enabling 128-bit vectorized loads), while ``rows_per_expert``, ``global_ptr``, and ``offs_ptr`` may vary.
@triton.jit(
    do_not_specialize=["rows_per_expert", "has_offs"],
    do_not_specialize_on_alignment=["global_ptr", "offs_ptr"],
)
def _nvfp4_bank_kernel(
    data_ptr,
    scales_ptr,
    global_ptr,
    offs_ptr,
    out_ptr,
    rows_per_expert,
    has_offs,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Tile ``[BLOCK_M, BLOCK_K]`` of expert ``expert``: low nibble first, a fp8 scale per 16 elements times the
    expert's fp32 global scale, bit-identical to eager. Skips experts with zero routed rows when ``has_offs != 0``."""
    expert = tl.program_id(0).to(tl.int64)
    if has_offs != 0:
        end = tl.load(offs_ptr + expert)
        start = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
        if end == start:
            return
    row_off = tl.program_id(1).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = row_off < rows_per_expert
    rows = expert * rows_per_expert + row_off
    col0 = tl.program_id(2).to(tl.int64) * BLOCK_K

    half_cols = col0 // 2 + tl.arange(0, BLOCK_K // 2)
    packed = tl.load(
        data_ptr + rows[:, None] * (K // 2) + half_cols[None, :],
        mask=row_mask[:, None],
        other=0,
    ).to(tl.int32)
    elements = tl.reshape(
        tl.join(_decode_e2m1(packed & 0x0F), _decode_e2m1(packed >> 4)), [BLOCK_M, BLOCK_K // 16, 16]
    )

    scale_cols = col0 // 16 + tl.arange(0, BLOCK_K // 16)
    scales = tl.load(
        scales_ptr + rows[:, None] * (K // 16) + scale_cols[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    g_scale = tl.load(global_ptr + expert)
    scales = mul_rn(scales, g_scale)
    out = tl.reshape(mul_rn(elements, scales[:, :, None]), [BLOCK_M, BLOCK_K])
    out_cols = col0 + tl.arange(0, BLOCK_K)
    tl.store(out_ptr + rows[:, None] * K + out_cols[None, :], out.to(tl.bfloat16), mask=row_mask[:, None])


# ``data_ptr`` stays 16-byte aligned (K % 256 == 0); a one-expert slice's scales start at a multiple of 8 bytes,
# off 16-byte alignment at an odd row count.
@triton.jit(
    do_not_specialize=["rows_per_expert", "has_offs"],
    do_not_specialize_on_alignment=["scales_ptr", "offs_ptr"],
)
def _mxfp8_bank_kernel(
    data_ptr,
    scales_ptr,
    offs_ptr,
    out_ptr,
    rows_per_expert,
    has_offs,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Tile ``[BLOCK_M, BLOCK_K]`` of expert ``expert``: e4m3 elements times an e8m0 power-of-two scale per 32, NaN for
    code 255. Skips experts with zero routed rows when ``has_offs != 0``."""
    expert = tl.program_id(0).to(tl.int64)
    if has_offs != 0:
        end = tl.load(offs_ptr + expert)
        start = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
        if end == start:
            return
    row_off = tl.program_id(1).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = row_off < rows_per_expert
    rows = expert * rows_per_expert + row_off
    col0 = tl.program_id(2).to(tl.int64) * BLOCK_K

    out_cols = col0 + tl.arange(0, BLOCK_K)
    elements = tl.load(
        data_ptr + rows[:, None] * K + out_cols[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    scale_cols = col0 // 32 + tl.arange(0, BLOCK_K // 32)
    codes = tl.load(
        scales_ptr + rows[:, None] * (K // 32) + scale_cols[None, :],
        mask=row_mask[:, None],
        other=0,
    ).to(tl.int32)
    scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
    out = tl.reshape(
        mul_rn(tl.reshape(elements, [BLOCK_M, BLOCK_K // 32, 32]), scales[:, :, None]), [BLOCK_M, BLOCK_K]
    )
    tl.store(out_ptr + rows[:, None] * K + out_cols[None, :], out.to(tl.bfloat16), mask=row_mask[:, None])


def supports_fused_dequant(data: torch.Tensor, in_features: int) -> bool:
    """Whether :func:`dequantize_bank_triton` takes a bank of packed ``data`` and ``in_features`` (``K``) columns:
    on CUDA, at a positive ``K`` multiple of :data:`FUSED_DEQUANT_BLOCK`."""
    return data.is_cuda and in_features > 0 and in_features % FUSED_DEQUANT_BLOCK == 0


def dequantize_bank_triton(
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    quant_format: str,
    *,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """bf16 ``[E, N, K]`` of a bank's contiguous CUDA ``data`` (``[E, N, K/2]`` nibbles or ``[E, N, K]`` e4m3) and
    ``scales`` (one per block along ``K``); NVFP4 takes its per-expert ``global_scale`` ``[E]``. When int32 cumulative
    token counts ``offs`` ``[E]`` are supplied, empty experts are skipped on GPU without a host sync."""
    if quant_format not in ("nvfp4", "mxfp8"):
        raise ValueError(f"the fused dequant takes nvfp4 or mxfp8, got {quant_format!r}")
    num_experts, rows_per_expert = data.shape[:2]
    in_features = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if not supports_fused_dequant(data, in_features):
        raise ValueError(
            f"the fused dequant takes a CUDA bank at K a multiple of {FUSED_DEQUANT_BLOCK}, got K={in_features} on "
            f"{data.device}"
        )
    if quant_format == "nvfp4" and global_scale is None:
        raise ValueError("nvfp4 fused dequant requires a per-expert global_scale tensor")
    out = torch.empty((num_experts, rows_per_expert, in_features), dtype=torch.bfloat16, device=data.device)
    if out.numel() == 0:
        return out
    use_offs = offs is not None and offs.is_cuda and offs.numel() == num_experts
    offs_arg = offs.to(torch.int32).contiguous() if use_offs else data.new_empty((1,), dtype=torch.int32)
    has_offs = 1 if use_offs else 0
    grid = (num_experts, triton.cdiv(rows_per_expert, _DEQUANT_BLOCK_M), in_features // FUSED_DEQUANT_BLOCK)
    if quant_format == "nvfp4":
        _nvfp4_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            global_scale.float().contiguous(),
            offs_arg,
            out,
            rows_per_expert,
            has_offs,
            K=in_features,
            BLOCK_M=_DEQUANT_BLOCK_M,
            BLOCK_K=FUSED_DEQUANT_BLOCK,
        )
    else:
        _mxfp8_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            offs_arg,
            out,
            rows_per_expert,
            has_offs,
            K=in_features,
            BLOCK_M=_DEQUANT_BLOCK_M,
            BLOCK_K=FUSED_DEQUANT_BLOCK,
        )
    return out
