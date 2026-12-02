"""Fused in-register Triton grouped GEMM over frozen NVFP4/MXFP8 expert banks: dequantizes each weight tile in
registers inside the GEMM loop without materializing the full bf16 expert bank to HBM, for both forward
(``X @ W^T``) and input-gradient backward (``dY @ W``)."""

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.dequant_triton import FUSED_DEQUANT_BLOCK, decode_e2m1
from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN

# Tile geometry shared by forward and backward: BLOCK_M=128 processes typical 1k-2k per-expert loads in 1-2 tiles so
# each expert's packed weights are decoded once; BLOCK_K=64 divides FUSED_DEQUANT_BLOCK (256) and both block sizes.
_BLOCK_M = 128
_BLOCK_N = 64
_BLOCK_K = 64
_NUM_WARPS = 8
_NUM_STAGES = 3
# Persistent grid cap: 2 CTAs per SM keeps both Tensor Cores and HBM load pipelines occupied without oversubscribing.
_CTAS_PER_SM = 2
_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)

_device_sm_counts: dict[int, int] = {}


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _device_sm_counts.get(idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _device_sm_counts[idx] = count
    return count


@triton.jit
def _dequant_nvfp4_tile(
    data_ptr,
    scales_ptr,
    g_scale,
    w_rows,
    k0,
    K_half,
    K_scale,
    n_mask,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Dequantize one ``[BLOCK_N, BLOCK_K]`` NVFP4 tile to bf16 in registers, bit-identical to the standalone kernel."""
    half_cols = (k0 // 2) + tl.arange(0, BLOCK_K // 2).to(tl.int64)
    packed = tl.load(
        data_ptr + w_rows[:, None] * K_half + half_cols[None, :],
        mask=n_mask[:, None],
        other=0,
    ).to(tl.int32)
    elements = tl.reshape(
        tl.join(decode_e2m1(packed & 0x0F), decode_e2m1(packed >> 4)),
        [BLOCK_N, BLOCK_K // 16, 16],
    )
    scale_cols = (k0 // 16) + tl.arange(0, BLOCK_K // 16).to(tl.int64)
    scales = tl.load(
        scales_ptr + w_rows[:, None] * K_scale + scale_cols[None, :],
        mask=n_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    scales = mul_rn(scales, g_scale)
    return tl.reshape(mul_rn(elements, scales[:, :, None]), [BLOCK_N, BLOCK_K]).to(tl.bfloat16)


@triton.jit
def _dequant_mxfp8_tile(
    data_ptr,
    scales_ptr,
    w_rows,
    k0,
    K64,
    K_scale,
    n_mask,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Dequantize one ``[BLOCK_N, BLOCK_K]`` MXFP8 tile to bf16 in registers, bit-identical to the standalone kernel."""
    k_cols = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
    elements = tl.load(
        data_ptr + w_rows[:, None] * K64 + k_cols[None, :],
        mask=n_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    scale_cols = (k0 // 32) + tl.arange(0, BLOCK_K // 32).to(tl.int64)
    codes = tl.load(
        scales_ptr + w_rows[:, None] * K_scale + scale_cols[None, :],
        mask=n_mask[:, None],
        other=0,
    ).to(tl.int32)
    scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
    return tl.reshape(
        mul_rn(tl.reshape(elements, [BLOCK_N, BLOCK_K // 32, 32]), scales[:, :, None]),
        [BLOCK_N, BLOCK_K],
    ).to(tl.bfloat16)


# One binary per quant format: all runtime shapes, grid count and pointer alignments stay unspecialized so warmup
# compiles once at load and dynamic per-step token counts never recompile.
@triton.jit(
    do_not_specialize=["num_experts", "N", "K", "num_pids"],
    do_not_specialize_on_alignment=["a_ptr", "data_ptr", "scales_ptr", "global_ptr", "offs_ptr", "out_ptr"],
)
def _fused_bank_grouped_fwd_kernel(
    a_ptr,
    data_ptr,
    scales_ptr,
    global_ptr,
    offs_ptr,
    out_ptr,
    num_experts,
    N,
    K,
    num_pids,
    IS_NVFP4: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Persistent grouped GEMM ``out = a @ W^T`` with ``W`` decoded in registers along ``K``."""
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    N64 = tl.full([], 0, tl.int64) + N
    K64 = tl.full([], 0, tl.int64) + K
    K_half = K64 // 2
    K_scale = K64 // (16 if IS_NVFP4 else 32)

    tile_idx = tl.program_id(0).to(tl.int32)
    tile_offset = tl.full([], 0, tl.int32)
    prev_end = tl.full([], 0, tl.int32)

    for e in range(num_experts):
        cur_end = tl.load(offs_ptr + e).to(tl.int32)
        m_e = cur_end - prev_end
        num_m_tiles = tl.where(m_e > 0, tl.cdiv(m_e, BLOCK_M), 0)
        num_tiles_e = num_m_tiles * num_n_tiles
        tile_end = tile_offset + num_tiles_e

        if tile_idx < tile_end:
            e64 = tl.full([], 0, tl.int64) + e
            g_scale = tl.load(global_ptr + e64) if IS_NVFP4 else 1.0
            start_m = prev_end.to(tl.int64)
            while tile_idx < tile_end:
                local_tile = tile_idx - tile_offset
                # Inner m_tile ordering lets concurrent CTAs share W[e, n_tile] in L2.
                n_tile = local_tile // num_m_tiles
                m_tile = local_tile % num_m_tiles

                m_off = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
                m_mask = m_off < m_e
                g_m = start_m + m_off.to(tl.int64)

                n_off = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
                n_mask = n_off < N
                w_rows = e64 * N64 + n_off.to(tl.int64)

                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k0 in range(0, K, BLOCK_K):
                    k_cols = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                    x = tl.load(a_ptr + g_m[:, None] * K64 + k_cols[None, :], mask=m_mask[:, None], other=0.0)
                    if IS_NVFP4:
                        w = _dequant_nvfp4_tile(
                            data_ptr, scales_ptr, g_scale, w_rows, k0, K_half, K_scale, n_mask, BLOCK_N, BLOCK_K
                        )
                    else:
                        w = _dequant_mxfp8_tile(
                            data_ptr, scales_ptr, w_rows, k0, K64, K_scale, n_mask, BLOCK_N, BLOCK_K
                        )
                    acc = tl.dot(x, tl.trans(w), acc)

                tl.store(
                    out_ptr + g_m[:, None] * N64 + n_off.to(tl.int64)[None, :],
                    acc.to(tl.bfloat16),
                    mask=m_mask[:, None] & n_mask[None, :],
                )
                tile_idx += num_pids

        tile_offset = tile_end
        prev_end = cur_end


@triton.jit(
    do_not_specialize=["num_experts", "N", "K", "num_pids"],
    do_not_specialize_on_alignment=["dy_ptr", "data_ptr", "scales_ptr", "global_ptr", "offs_ptr", "dx_ptr"],
)
def _fused_bank_grouped_bwd_kernel(
    dy_ptr,
    data_ptr,
    scales_ptr,
    global_ptr,
    offs_ptr,
    dx_ptr,
    num_experts,
    N,
    K,
    num_pids,
    IS_NVFP4: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Persistent grouped GEMM ``dx = dy @ W`` reducing over ``N`` while keeping coalesced ``K``-contiguous loads of
    ``W`` and its block scales."""
    num_k_tiles = K // BLOCK_K
    N64 = tl.full([], 0, tl.int64) + N
    K64 = tl.full([], 0, tl.int64) + K
    K_half = K64 // 2
    K_scale = K64 // (16 if IS_NVFP4 else 32)

    tile_idx = tl.program_id(0).to(tl.int32)
    tile_offset = tl.full([], 0, tl.int32)
    prev_end = tl.full([], 0, tl.int32)

    for e in range(num_experts):
        cur_end = tl.load(offs_ptr + e).to(tl.int32)
        m_e = cur_end - prev_end
        num_m_tiles = tl.where(m_e > 0, tl.cdiv(m_e, BLOCK_M), 0)
        num_tiles_e = num_m_tiles * num_k_tiles
        tile_end = tile_offset + num_tiles_e

        if tile_idx < tile_end:
            e64 = tl.full([], 0, tl.int64) + e
            g_scale = tl.load(global_ptr + e64) if IS_NVFP4 else 1.0
            start_m = prev_end.to(tl.int64)
            while tile_idx < tile_end:
                local_tile = tile_idx - tile_offset
                k_tile = local_tile // num_m_tiles
                m_tile = local_tile % num_m_tiles

                m_off = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
                m_mask = m_off < m_e
                g_m = start_m + m_off.to(tl.int64)

                k0 = k_tile * BLOCK_K
                k_cols = k0 + tl.arange(0, BLOCK_K).to(tl.int64)

                acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
                for n0 in range(0, N, BLOCK_N):
                    n_off = n0 + tl.arange(0, BLOCK_N)
                    n_mask = n_off < N
                    dy = tl.load(
                        dy_ptr + g_m[:, None] * N64 + n_off.to(tl.int64)[None, :],
                        mask=m_mask[:, None] & n_mask[None, :],
                        other=0.0,
                    )
                    w_rows = e64 * N64 + n_off.to(tl.int64)
                    if IS_NVFP4:
                        w = _dequant_nvfp4_tile(
                            data_ptr, scales_ptr, g_scale, w_rows, k0, K_half, K_scale, n_mask, BLOCK_N, BLOCK_K
                        )
                    else:
                        w = _dequant_mxfp8_tile(
                            data_ptr, scales_ptr, w_rows, k0, K64, K_scale, n_mask, BLOCK_N, BLOCK_K
                        )
                    acc = tl.dot(dy, w, acc)

                tl.store(dx_ptr + g_m[:, None] * K64 + k_cols[None, :], acc.to(tl.bfloat16), mask=m_mask[:, None])
                tile_idx += num_pids

        tile_offset = tile_end
        prev_end = cur_end


def supports_fused_bank_gemm(
    activations: torch.Tensor, data: torch.Tensor, in_features: int, offs: torch.Tensor | None
) -> bool:
    """Whether the fused in-register grouped GEMM handles this call: real CUDA bf16 2D activations, grouped ``offs``
    on the same device, and ``in_features`` a multiple of :data:`FUSED_DEQUANT_BLOCK`."""
    return (
        activations.device.type == "cuda"
        and data.device.type == "cuda"
        and activations.device == data.device
        and activations.dtype == torch.bfloat16
        and activations.ndim == 2
        and offs is not None
        and offs.device == activations.device
        and in_features % FUSED_DEQUANT_BLOCK == 0
    )


def _validate_fused_bank_args(
    activations: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    offs: torch.Tensor,
    quant_format: str,
    *,
    expected_cols: int,
    in_features: int,
) -> None:
    if quant_format not in ("nvfp4", "mxfp8"):
        raise ValueError(f"fused_bank_grouped_mm expects quant_format 'nvfp4' or 'mxfp8', got {quant_format!r}")
    if not supports_fused_bank_gemm(activations, data, in_features, offs):
        raise ValueError(
            f"fused_bank_grouped_mm requires CUDA bf16 2D activations, same-device offs, and K a multiple of "
            f"{FUSED_DEQUANT_BLOCK}, got dtype={activations.dtype}, K={in_features}, device={activations.device}"
        )
    num_experts = data.shape[0]
    if activations.shape[1] != expected_cols:
        raise ValueError(f"expected activations trailing dim {expected_cols}, got {activations.shape[1]}")
    if offs.ndim != 1 or offs.shape[0] != num_experts:
        raise ValueError(f"expected offs of shape ({num_experts},), got {tuple(offs.shape)}")
    if scales.device != data.device:
        raise ValueError(f"scales device {scales.device} must match data device {data.device}")
    if quant_format == "nvfp4" and (
        global_scale is None or global_scale.shape != (num_experts,) or global_scale.device != data.device
    ):
        raise ValueError(
            f"nvfp4 fused_bank_grouped_mm requires global_scale of shape ({num_experts},) on {data.device}"
        )


def _launch_num_pids(total_tokens: int, num_experts: int, num_out_tiles: int, device: torch.device) -> int:
    max_m_tiles = (total_tokens // _BLOCK_M) + num_experts
    max_total_tiles = max(1, max_m_tiles * num_out_tiles)
    return min(max_total_tiles, _get_sm_count(device) * _CTAS_PER_SM)


def fused_bank_grouped_mm_fwd(
    mat_a: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    offs: torch.Tensor,
    quant_format: str,
) -> torch.Tensor:
    """Grouped ``mat_a @ W^T`` in bf16 with on-the-fly in-register dequantization of ``data``."""
    num_experts, out_features = data.shape[:2]
    in_features = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    _validate_fused_bank_args(
        mat_a, data, scales, global_scale, offs, quant_format, expected_cols=in_features, in_features=in_features
    )
    out = torch.empty((mat_a.shape[0], out_features), dtype=mat_a.dtype, device=mat_a.device)
    if mat_a.shape[0] == 0:
        return out
    is_nvfp4 = quant_format == "nvfp4"
    scales_c = scales.contiguous()
    global_c = global_scale.float().contiguous() if is_nvfp4 else scales_c
    num_out_tiles = triton.cdiv(out_features, _BLOCK_N)
    num_pids = _launch_num_pids(mat_a.shape[0], num_experts, num_out_tiles, mat_a.device)
    _fused_bank_grouped_fwd_kernel[(num_pids,)](
        mat_a.contiguous(),
        data.contiguous(),
        scales_c,
        global_c,
        offs.to(torch.int32).contiguous(),
        out,
        num_experts,
        out_features,
        in_features,
        num_pids,
        IS_NVFP4=is_nvfp4,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    return out


def fused_bank_grouped_mm_bwd(
    grad_output: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    offs: torch.Tensor,
    quant_format: str,
) -> torch.Tensor:
    """Grouped input gradient ``grad_output @ W`` in bf16 with on-the-fly in-register dequantization of ``data``."""
    num_experts, out_features = data.shape[:2]
    in_features = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    _validate_fused_bank_args(
        grad_output,
        data,
        scales,
        global_scale,
        offs,
        quant_format,
        expected_cols=out_features,
        in_features=in_features,
    )
    dx = torch.empty((grad_output.shape[0], in_features), dtype=grad_output.dtype, device=grad_output.device)
    if grad_output.shape[0] == 0:
        return dx
    is_nvfp4 = quant_format == "nvfp4"
    scales_c = scales.contiguous()
    global_c = global_scale.float().contiguous() if is_nvfp4 else scales_c
    num_out_tiles = in_features // _BLOCK_K
    num_pids = _launch_num_pids(grad_output.shape[0], num_experts, num_out_tiles, grad_output.device)
    _fused_bank_grouped_bwd_kernel[(num_pids,)](
        grad_output.contiguous(),
        data.contiguous(),
        scales_c,
        global_c,
        offs.to(torch.int32).contiguous(),
        dx,
        num_experts,
        out_features,
        in_features,
        num_pids,
        IS_NVFP4=is_nvfp4,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    return dx


def warm_fused_bank_gemm_kernels(
    data: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor | None, quant_format: str
) -> None:
    """Compile both forward and backward fused GEMM binaries for ``quant_format`` on a 1-expert, 1-token dummy input."""
    in_features = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if data.device.type != "cuda" or in_features % FUSED_DEQUANT_BLOCK != 0:
        return
    out_features = data.shape[1]
    offs = torch.ones((1,), dtype=torch.int32, device=data.device)
    g_slice = None if global_scale is None else global_scale[:1]
    dummy_x = torch.zeros((1, in_features), dtype=torch.bfloat16, device=data.device)
    dummy_dy = torch.zeros((1, out_features), dtype=torch.bfloat16, device=data.device)
    fused_bank_grouped_mm_fwd(dummy_x, data[:1], scales[:1], g_slice, offs, quant_format)
    fused_bank_grouped_mm_bwd(dummy_dy, data[:1], scales[:1], g_slice, offs, quant_format)
