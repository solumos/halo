"""Fused Triton dequantization of a block-scaled expert bank (NVFP4 or MXFP8) to bf16: one kernel reads the packed
weights and their block scales once and writes the bf16 weights, bit-identical to the eager
:func:`~halo.kernels.lowp.quantization.dequantize`."""

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.lowp.quantization import E8M0_NAN
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

# Output elements per K-axis alignment requirement: divides 2304 and 4608 and aligns 16- and 32-element scale blocks.
FUSED_DEQUANT_BLOCK = 256
# Contiguous elements per tile along each flattened expert bank: keeps NVFP4/MXFP8 scale loads 128B-coalesced with
# zero 32B sector waste, while coarsening 8 tiles/CTA cuts grid launch overhead 8x on large banks.
_DEQUANT_BLOCK_ELEMS = 2048
_DEQUANT_BLOCKS_PER_CTA = 8
_DEQUANT_NUM_WARPS = 4
# A kernel reads a module-level value only as a constexpr.
_E8M0_NAN = tl.constexpr(E8M0_NAN)

_dummy_offs_by_device: dict[int, torch.Tensor] = {}


def ensure_dequant_dummy_offs(device: torch.device) -> torch.Tensor:
    """Return (allocating once on the caller's stream) the 1-element dummy ``offs`` tensor for ``device``."""
    dev = -1 if device.type != "cuda" else (device.index if device.index is not None else torch.cuda.current_device())
    buf = _dummy_offs_by_device.get(dev)
    if buf is None:
        buf = torch.empty((1,), dtype=torch.int32, device=device)
        _dummy_offs_by_device[dev] = buf
    return buf


@triton.jit
def _decode_e2m1(code):
    """Subnormal-free bit-exact fp32 value of each e2m1 code: 0, 0.5, 1, 1.5, 2, 3, 4, 6 (code 8 is -0.0)."""
    c = code.to(tl.int32)
    sign = (c & 8) << 28
    mag = c & 7
    body = tl.where(mag == 0, 0, tl.where(mag == 1, 0x3F000000, (((mag >> 1) + 126) << 23) | ((mag & 1) << 22)))
    return (sign | body).to(tl.float32, bitcast=True)


# One binary per ``K``: K is a multiple of 256 so ``data_ptr`` and ``scales_ptr`` stay 16-byte aligned for every
# expert slice (enabling 128-bit vectorized loads), while ``rows_per_expert``, ``rows_per_scale``, ``scale_groups``,
# ``global_ptr``, and ``offs_ptr`` vary.
@triton.jit(
    do_not_specialize=["rows_per_expert", "rows_per_scale", "scale_groups", "has_offs"],
    do_not_specialize_on_alignment=["global_ptr", "offs_ptr"],
)
def _nvfp4_bank_kernel(
    data_ptr,
    scales_ptr,
    global_ptr,
    offs_ptr,
    out_ptr,
    rows_per_expert,
    rows_per_scale,
    scale_groups,
    has_offs,
    K: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
    BLOCKS_PER_CTA: tl.constexpr = 1,
    EVEN_ELEMS: tl.constexpr = False,
    EVICT_OUT: tl.constexpr = False,
    GLOBAL_MODE: tl.constexpr = 3,
    INT32_EXPERT_OFFS: tl.constexpr = False,
):
    """Contiguous ``BLOCKS_PER_CTA * BLOCK_ELEMS`` slice of flattened expert ``expert``: low nibble first, a fp8 scale
    per 16 elements times the fp32 global scale of the row's group (``rows_per_scale`` rows each, contiguous ``[E, G]``),
    bit-identical to eager. Skips empty experts when ``has_offs != 0``."""
    expert = tl.program_id(1).to(tl.int64)
    if has_offs != 0:
        end = tl.load(offs_ptr + expert)
        start = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
        if end == start:
            return
    elems_per_expert_i64 = tl.full([], K, tl.int64) * rows_per_expert
    expert_elem_base = expert * elems_per_expert_i64
    data_base = data_ptr + (expert_elem_base // 2)
    scales_base = scales_ptr + (expert_elem_base // 16)
    out_base = out_ptr + expert_elem_base

    if INT32_EXPERT_OFFS:
        block0 = tl.program_id(0) * BLOCKS_PER_CTA
        elems_per_expert = rows_per_expert * K
    else:
        block0 = tl.program_id(0).to(tl.int64) * BLOCKS_PER_CTA
        elems_per_expert = elems_per_expert_i64

    if GLOBAL_MODE == 0:
        g_scale_const = tl.load(global_ptr + expert)
    elif GLOBAL_MODE == 1 or GLOBAL_MODE == 2:
        if INT32_EXPERT_OFFS:
            blocks_per_group = (rows_per_scale * (K // 256)) // (BLOCK_ELEMS // 256)
        else:
            blocks_per_group = (tl.full([], K // 256, tl.int64) * rows_per_scale) // (BLOCK_ELEMS // 256)
    else:
        if INT32_EXPERT_OFFS:
            scales_per_group = rows_per_scale * (K // 16)
        else:
            scales_per_group = tl.full([], K // 16, tl.int64) * rows_per_scale

    half_range = tl.arange(0, BLOCK_ELEMS // 2)
    scale_range = tl.arange(0, BLOCK_ELEMS // 16)
    out_range = tl.arange(0, BLOCK_ELEMS)
    for step in tl.static_range(BLOCKS_PER_CTA):
        block_id = block0 + step
        elem0 = block_id * BLOCK_ELEMS
        half_offs = (elem0 // 2) + half_range
        if EVEN_ELEMS:
            packed = tl.load(data_base + half_offs, eviction_policy="evict_first").to(tl.int32)
        else:
            packed = tl.load(
                data_base + half_offs,
                mask=half_offs < (elems_per_expert // 2),
                other=0,
                eviction_policy="evict_first",
            ).to(tl.int32)
        elements = tl.reshape(
            tl.join(_decode_e2m1(packed & 0x0F), _decode_e2m1(packed >> 4)),
            [BLOCK_ELEMS // 16, 16],
        )

        scale_offs = (elem0 // 16) + scale_range
        if EVEN_ELEMS:
            scales = tl.load(scales_base + scale_offs, eviction_policy="evict_first").to(tl.float32)
        else:
            scales = tl.load(
                scales_base + scale_offs,
                mask=scale_offs < (elems_per_expert // 16),
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
        if GLOBAL_MODE == 0:
            scales = mul_rn(scales, g_scale_const)
        elif GLOBAL_MODE == 1:
            g0 = tl.where(block_id >= blocks_per_group, 1, 0)
            scales = mul_rn(scales, tl.load(global_ptr + expert * 2 + g0))
        elif GLOBAL_MODE == 2:
            g0 = tl.minimum(block_id // blocks_per_group, scale_groups - 1)
            scales = mul_rn(scales, tl.load(global_ptr + expert * scale_groups + g0))
        else:
            g0 = (elem0 // 16) // scales_per_group
            g1 = tl.minimum(((elem0 + BLOCK_ELEMS - 1) // 16) // scales_per_group, scale_groups - 1)
            if g0 == g1:
                scales = mul_rn(scales, tl.load(global_ptr + expert * scale_groups + g0))
            else:
                g_idx = tl.minimum(scale_offs // scales_per_group, scale_groups - 1)
                scales = mul_rn(scales, tl.load(global_ptr + expert * scale_groups + g_idx))
        out = tl.reshape(mul_rn(elements, scales[:, None]), [BLOCK_ELEMS])
        out_offs = elem0 + out_range
        if EVEN_ELEMS:
            if EVICT_OUT:
                tl.store(out_base + out_offs, out.to(tl.bfloat16), eviction_policy="evict_first")
            else:
                tl.store(out_base + out_offs, out.to(tl.bfloat16))
        elif EVICT_OUT:
            tl.store(
                out_base + out_offs,
                out.to(tl.bfloat16),
                mask=out_offs < elems_per_expert,
                eviction_policy="evict_first",
            )
        else:
            tl.store(
                out_base + out_offs,
                out.to(tl.bfloat16),
                mask=out_offs < elems_per_expert,
            )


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
    BLOCK_ELEMS: tl.constexpr,
    BLOCKS_PER_CTA: tl.constexpr = 1,
    EVEN_ELEMS: tl.constexpr = False,
    EVICT_OUT: tl.constexpr = False,
    INT32_EXPERT_OFFS: tl.constexpr = False,
):
    """Contiguous ``BLOCKS_PER_CTA * BLOCK_ELEMS`` slice of flattened expert ``expert``: e4m3 elements times an e8m0
    power-of-two scale per 32, NaN for code 255. Skips empty experts when ``has_offs != 0``."""
    expert = tl.program_id(1).to(tl.int64)
    if has_offs != 0:
        end = tl.load(offs_ptr + expert)
        start = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
        if end == start:
            return
    elems_per_expert_i64 = tl.full([], K, tl.int64) * rows_per_expert
    expert_elem_base = expert * elems_per_expert_i64
    data_base = data_ptr + expert_elem_base
    scales_base = scales_ptr + (expert_elem_base // 32)
    out_base = out_ptr + expert_elem_base

    if INT32_EXPERT_OFFS:
        block0 = tl.program_id(0) * BLOCKS_PER_CTA
        elems_per_expert = rows_per_expert * K
    else:
        block0 = tl.program_id(0).to(tl.int64) * BLOCKS_PER_CTA
        elems_per_expert = elems_per_expert_i64

    out_range = tl.arange(0, BLOCK_ELEMS)
    scale_range = tl.arange(0, BLOCK_ELEMS // 32)
    for step in tl.static_range(BLOCKS_PER_CTA):
        elem0 = (block0 + step) * BLOCK_ELEMS
        out_offs = elem0 + out_range
        scale_offs = (elem0 // 32) + scale_range
        if EVEN_ELEMS:
            elements = tl.load(data_base + out_offs, eviction_policy="evict_first").to(tl.float32)
            codes = tl.load(scales_base + scale_offs, eviction_policy="evict_first").to(tl.int32)
        else:
            elem_mask = out_offs < elems_per_expert
            elements = tl.load(
                data_base + out_offs,
                mask=elem_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            codes = tl.load(
                scales_base + scale_offs,
                mask=scale_offs < (elems_per_expert // 32),
                other=0,
                eviction_policy="evict_first",
            ).to(tl.int32)
        scale_bits = tl.where(codes == 0, 0x00400000, codes << 23)
        scales = tl.where(codes == _E8M0_NAN, float("nan"), scale_bits.to(tl.float32, bitcast=True))
        out = tl.reshape(mul_rn(tl.reshape(elements, [BLOCK_ELEMS // 32, 32]), scales[:, None]), [BLOCK_ELEMS])
        if EVEN_ELEMS:
            if EVICT_OUT:
                tl.store(out_base + out_offs, out.to(tl.bfloat16), eviction_policy="evict_first")
            else:
                tl.store(out_base + out_offs, out.to(tl.bfloat16))
        elif EVICT_OUT:
            tl.store(
                out_base + out_offs,
                out.to(tl.bfloat16),
                mask=elem_mask,
                eviction_policy="evict_first",
            )
        else:
            tl.store(
                out_base + out_offs,
                out.to(tl.bfloat16),
                mask=elem_mask,
            )


def supports_fused_dequant(data: torch.Tensor, in_features: int) -> bool:
    """Whether :func:`dequantize_bank_triton` takes a bank of packed ``data`` and ``in_features`` (``K``) columns:
    on CUDA, at a positive ``K`` multiple of :data:`FUSED_DEQUANT_BLOCK`."""
    return data.is_cuda and in_features > 0 and in_features % FUSED_DEQUANT_BLOCK == 0


def is_even_dequant_bank(rows_per_expert: int, in_features: int) -> bool:
    """Whether one expert's ``rows_per_expert * in_features`` elements divide the fused kernel's tile cleanly."""
    return (rows_per_expert * in_features) % _DEQUANT_BLOCK_ELEMS == 0


def resolve_dequant_blocks_per_cta(rows_per_expert: int, in_features: int) -> int:
    """Tiles per CTA along one flattened expert bank: 8 when cleanly divisible, else 1."""
    elems_per_expert = rows_per_expert * in_features
    if elems_per_expert % (_DEQUANT_BLOCK_ELEMS * _DEQUANT_BLOCKS_PER_CTA) == 0:
        return _DEQUANT_BLOCKS_PER_CTA
    return 1


def dequantize_bank_triton(
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    quant_format: str,
    *,
    offs: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    evict_out: bool = False,
) -> torch.Tensor:
    """bf16 ``[E, N, K]`` of a bank's contiguous CUDA ``data`` (``[E, N, K/2]`` nibbles or ``[E, N, K]`` e4m3) and
    ``scales`` (one per block along ``K``); NVFP4 takes its ``global_scale``, ``[E]`` or ``[E, G]`` over ``G`` equal
    row groups. When int32 cumulative token counts ``offs`` ``[E]`` are supplied, empty experts are skipped on GPU
    without a host sync. Raises off :func:`supports_fused_dequant`."""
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
    expected_shape = (num_experts, rows_per_expert, in_features)
    if out is None:
        out = torch.empty(expected_shape, dtype=torch.bfloat16, device=data.device)
    elif (
        tuple(out.shape) != expected_shape
        or out.dtype != torch.bfloat16
        or out.device != data.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            f"dequantize_bank_triton out buffer must be contiguous bf16 {expected_shape} on {data.device}, got "
            f"{tuple(out.shape)} {out.dtype} on {out.device}"
        )
    if out.numel() == 0:
        return out
    use_offs = offs is not None and offs.is_cuda and offs.numel() == num_experts
    if use_offs:
        offs_arg = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
    else:
        offs_arg = ensure_dequant_dummy_offs(data.device)
    has_offs = 1 if use_offs else 0
    data_c = data if data.is_contiguous() else data.contiguous()
    scales_c = scales if scales.is_contiguous() else scales.contiguous()
    even_elems = is_even_dequant_bank(rows_per_expert, in_features)
    elems_per_expert = rows_per_expert * in_features
    n_blocks = triton.cdiv(elems_per_expert, _DEQUANT_BLOCK_ELEMS)
    blocks_per_cta = resolve_dequant_blocks_per_cta(rows_per_expert, in_features)
    int32_expert_offs = (elems_per_expert + blocks_per_cta * _DEQUANT_BLOCK_ELEMS) < (1 << 31)
    gx = triton.cdiv(n_blocks, blocks_per_cta)
    dev_idx = data_c.device.index if data_c.device.type == "cuda" else -1
    if quant_format == "nvfp4":
        if global_scale.dim() not in (1, 2) or global_scale.shape[0] != num_experts:
            raise ValueError(
                f"nvfp4 global_scale must have shape [{num_experts}] or [{num_experts}, G], "
                f"got {list(global_scale.shape)}"
            )
        scale_groups = global_scale.shape[1] if global_scale.dim() == 2 else 1
        if scale_groups <= 0 or rows_per_expert % scale_groups != 0:
            raise ValueError(
                f"nvfp4 global_scale groups ({scale_groups}) must divide rows_per_expert ({rows_per_expert})"
            )
        rows_per_scale = rows_per_expert // scale_groups
        elems_per_group = rows_per_scale * in_features
        if scale_groups == 1:
            global_mode = 0
        elif elems_per_group % _DEQUANT_BLOCK_ELEMS == 0:
            global_mode = 1 if scale_groups == 2 else 2
        else:
            global_mode = 3
        int_hi = (rows_per_expert | rows_per_scale | scale_groups | has_offs) >> 31
        global_c = (
            global_scale
            if (global_scale.dtype == torch.float32 and global_scale.is_contiguous())
            else global_scale.float().contiguous()
        )
        align_or = ((data_c.data_ptr() | scales_c.data_ptr() | out.data_ptr()) & 15) | int_hi
        key = (
            _nvfp4_bank_kernel,
            dev_idx,
            data_c.dtype,
            scales_c.dtype,
            global_c.dtype,
            offs_arg.dtype,
            out.dtype,
            in_features,
            _DEQUANT_BLOCK_ELEMS,
            blocks_per_cta,
            even_elems,
            evict_out,
            global_mode,
            int32_expert_offs,
            _DEQUANT_NUM_WARPS,
        )
        args = (data_c, scales_c, global_c, offs_arg, out, rows_per_expert, rows_per_scale, scale_groups, has_offs)
        if not try_direct_launch(_nvfp4_bank_kernel, gx, num_experts, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _nvfp4_bank_kernel,
                (gx, num_experts),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "K": in_features,
                    "BLOCK_ELEMS": _DEQUANT_BLOCK_ELEMS,
                    "BLOCKS_PER_CTA": blocks_per_cta,
                    "EVEN_ELEMS": even_elems,
                    "EVICT_OUT": evict_out,
                    "GLOBAL_MODE": global_mode,
                    "INT32_EXPERT_OFFS": int32_expert_offs,
                    "num_warps": _DEQUANT_NUM_WARPS,
                },
            )
    else:
        int_hi = (rows_per_expert | has_offs) >> 31
        align_or = ((data_c.data_ptr() | out.data_ptr()) & 15) | int_hi
        key = (
            _mxfp8_bank_kernel,
            dev_idx,
            data_c.dtype,
            scales_c.dtype,
            offs_arg.dtype,
            out.dtype,
            in_features,
            _DEQUANT_BLOCK_ELEMS,
            blocks_per_cta,
            even_elems,
            evict_out,
            int32_expert_offs,
            _DEQUANT_NUM_WARPS,
        )
        args = (data_c, scales_c, offs_arg, out, rows_per_expert, has_offs)
        if not try_direct_launch(_mxfp8_bank_kernel, gx, num_experts, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _mxfp8_bank_kernel,
                (gx, num_experts),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "K": in_features,
                    "BLOCK_ELEMS": _DEQUANT_BLOCK_ELEMS,
                    "BLOCKS_PER_CTA": blocks_per_cta,
                    "EVEN_ELEMS": even_elems,
                    "EVICT_OUT": evict_out,
                    "INT32_EXPERT_OFFS": int32_expert_offs,
                    "num_warps": _DEQUANT_NUM_WARPS,
                },
            )
    return out
