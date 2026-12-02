#!/usr/bin/env python
"""The fused Triton dequant of a frozen expert bank equals the eager oracle bit for bit, for NVFP4 and MXFP8 banks at
Inkling 2's expert widths, on every e2m1 code, the NaN and smallest e8m0 scales and subnormal fp8 scales; a bank's
expert slices take the same kernel with their own scales, on the binaries the warm-up compiles; and it times both paths
on a real bank."""

import torch
import torch.nn.functional as F

from halo.kernels.lowp import frozen_bank
from halo.kernels.lowp.dequant_triton import (
    _mxfp8_bank_kernel,
    _nvfp4_bank_kernel,
    dequantize_bank_triton,
    supports_fused_dequant,
)
from halo.kernels.lowp.frozen_bank import (
    _FUSED_GEMM_MAX_MEAN_ROWS,
    FrozenExpertBank,
    frozen_bank_grouped_mm,
    warm_fused_dequant_kernels,
)
from halo.kernels.lowp.frozen_bank_gemm import (
    _fused_bank_grouped_bwd_kernel,
    _fused_bank_grouped_fwd_kernel,
    fused_bank_grouped_mm_bwd,
    fused_bank_grouped_mm_fwd,
)
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor, dequantize
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# Inkling-2-Small's expert projections: gate/up [2I, H] and down [H, I], H 4608, I 2304.
SHAPES = ((4608, 4608), (4608, 2304))
# An odd row count at one block of columns: a one-expert slice's MXFP8 scales start off 16-byte alignment.
ODD_ROWS_SHAPE = (3, 256)


def _eager(data, scales, global_scale, quant_format) -> torch.Tensor:
    packed = quant_format == "nvfp4"
    return dequantize(
        BlockScaledTensor(
            data=data,
            scales=scales,
            block_size=FORMAT_BLOCK_SIZE[quant_format],
            axis=-1,
            packed=packed,
            pow2_scale=not packed,
            global_scale=None if global_scale is None else global_scale.view(-1, 1, 1),
        )
    )


def _bank(quant_format: str, experts: int, n: int, k: int, generator: torch.Generator):
    """Random bank whose first rows hold the edge values: every e2m1 code, e8m0 codes 0 and 255, subnormal and zero fp8
    scales."""
    block = FORMAT_BLOCK_SIZE[quant_format]
    if quant_format == "nvfp4":
        data = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, device=DEV, generator=generator)
        data[0, 0, :8] = torch.arange(0, 256, 32, dtype=torch.uint8) | torch.arange(8, dtype=torch.uint8)
        data[0, 1, :16] = torch.arange(16, dtype=torch.uint8) * 17
        scale_values = torch.rand((experts, n, k // block), device=DEV, generator=generator) * 448
        scale_values[0, 0, :4] = torch.tensor([0.0, 2.0**-9, 2.0**-7, 448.0])
        scales = scale_values.to(torch.float8_e4m3fn)
        global_scale = torch.rand(experts, device=DEV, generator=generator) * 1e-3 + 1e-6
        return data, scales, global_scale
    values = (torch.randn((experts, n, k), device=DEV, generator=generator) * 100).clamp(-448, 448)
    data = values.to(torch.float8_e4m3fn)
    scales = torch.randint(100, 140, (experts, n, k // block), dtype=torch.uint8, device=DEV, generator=generator)
    scales[0, 0, :4] = torch.tensor([0, 1, 254, 255], dtype=torch.uint8)
    return data, scales, None


def check_bitwise() -> None:
    generator = torch.Generator(device=DEV).manual_seed(0)
    for quant_format in ("nvfp4", "mxfp8"):
        for n, k in SHAPES:
            data, scales, global_scale = _bank(quant_format, 3, n, k, generator)
            fused = dequantize_bank_triton(data, scales, global_scale, quant_format)
            eager = _eager(data, scales, global_scale, quant_format)
            same = torch.equal(fused.view(torch.int16), eager.view(torch.int16))
            assert same, (
                f"{quant_format} [{n}, {k}]: {int((fused.view(torch.int16) != eager.view(torch.int16)).sum())} bits differ"
            )
            assert torch.isnan(fused).any() == (quant_format == "mxfp8"), f"{quant_format}: the NaN scale code is lost"
            log(f"  {quant_format} [{n}, {k}]: bit-identical to eager")


def _bitwise_difference(actual: torch.Tensor, expected: torch.Tensor) -> int:
    assert actual.shape == expected.shape, f"shape {list(actual.shape)} against {list(expected.shape)}"
    return int((actual.view(torch.int16) != expected.view(torch.int16)).sum())


def check_bank_slices() -> None:
    """``FrozenExpertBank.dequantize_linear(start, end)``, the call the expert GEMM and the per-expert loop make: each
    expert range equals eager on its own rows of data, block scales and global scale."""
    generator = torch.Generator(device=DEV).manual_seed(2)
    experts = 5
    for quant_format in ("nvfp4", "mxfp8"):
        for n, k in SHAPES:
            data, scales, global_scale = _bank(quant_format, experts, n, k, generator)
            bank = FrozenExpertBank(quant_format, data, scales, global_scale)
            assert supports_fused_dequant(bank.data, bank.in_features), f"{quant_format} K={k} is off the fused path"
            if global_scale is not None:
                assert global_scale.unique().numel() == experts, "premise: every expert has its own global scale"
            for start, end in ((0, experts), (1, 4), (3, experts), (2, 3), (experts - 1, experts)):
                fused = bank.dequantize_linear(start, end)
                eager = _eager(
                    data[start:end],
                    scales[start:end],
                    None if global_scale is None else global_scale[start:end],
                    quant_format,
                )
                differing = _bitwise_difference(fused, eager)
                assert differing == 0, f"{quant_format} [{n}, {k}] experts [{start}, {end}): {differing} bits differ"
            log(f"  {quant_format} [{n}, {k}]: every expert range is bit-identical to eager")


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(kernel.device_caches[device][0]) for kernel in (_nvfp4_bank_kernel, _mxfp8_bank_kernel))


def check_warm_up_leaves_no_compile() -> None:
    """The load-time warm-up launches one expert per format and ``K``; a whole bank and every one-expert slice, whose
    global scale (NVFP4) or block scales (MXFP8 at an odd row count) sit off 16-byte alignment, run on those
    binaries."""
    generator = torch.Generator(device=DEV).manual_seed(3)
    experts = 5
    banks = [
        FrozenExpertBank(quant_format, *_bank(quant_format, experts, n, k, generator))
        for quant_format in ("nvfp4", "mxfp8")
        for n, k in (*SHAPES, ODD_ROWS_SHAPE)
    ]
    for kernel in (_nvfp4_bank_kernel, _mxfp8_bank_kernel):
        kernel.device_caches.clear()
    warm_fused_dequant_kernels(banks)
    warmed = _compiled_binaries()
    assert warmed == len(banks), f"{warmed} binaries for {len(banks)} format and K pairs"
    for bank in banks:
        bank.dequantize_linear()
        for expert in range(experts):
            bank.dequantize_linear(expert, expert + 1)
    after = _compiled_binaries()
    log(f"  [warm-up] {warmed} binaries, {after} after every bank and one-expert slice")
    assert after == warmed, f"{after - warmed} binaries compiled after the warm-up"


def check_speed() -> None:
    """A 16-expert NVFP4 gate/up bank, the eager path in its 4-expert chunks as the bank runs it."""
    generator = torch.Generator(device=DEV).manual_seed(1)
    data, scales, global_scale = _bank("nvfp4", 16, *SHAPES[0], generator)

    def eager_bank():
        for lo in range(0, 16, 4):
            _eager(data[lo : lo + 4], scales[lo : lo + 4], global_scale[lo : lo + 4], "nvfp4")

    def fused_bank():
        dequantize_bank_triton(data, scales, global_scale, "nvfp4")

    times = {}
    for name, fn in (("eager", eager_bank), ("fused", fused_bank)):
        fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            fn()
        end.record()
        end.synchronize()
        times[name] = start.elapsed_time(end) / 5
    gbytes = 16 * SHAPES[0][0] * SHAPES[0][1] * 2.5 / 1e9  # half a byte read and two written per element
    log(
        f"  16-expert [4608, 4608] NVFP4 bank: eager {times['eager']:.1f} ms, fused {times['fused']:.2f} ms "
        f"({gbytes / times['fused'] * 1e3:.0f} GB/s), {times['eager'] / times['fused']:.0f}x"
    )
    assert times["fused"] < times["eager"], "the fused dequant is slower than eager"


def _finite_bank(quant_format: str, experts: int, n: int, k: int, generator: torch.Generator) -> FrozenExpertBank:
    """Finite random bank with realistic scale distributions for GEMM numerical parity and speed checks."""
    block = FORMAT_BLOCK_SIZE[quant_format]
    if quant_format == "nvfp4":
        data = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, device=DEV, generator=generator)
        scales = (torch.rand((experts, n, k // block), device=DEV, generator=generator) * 3.0 + 0.25).to(
            torch.float8_e4m3fn
        )
        global_scale = torch.rand(experts, device=DEV, generator=generator) * 0.01 + 0.002
        return FrozenExpertBank("nvfp4", data, scales, global_scale)
    values = (torch.randn((experts, n, k), device=DEV, generator=generator) * 20).clamp(-448, 448)
    data = values.to(torch.float8_e4m3fn)
    scales = torch.randint(118, 127, (experts, n, k // block), dtype=torch.uint8, device=DEV, generator=generator)
    return FrozenExpertBank("mxfp8", data, scales)


def _gemm_compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(
        len(kernel.device_caches[device][0])
        for kernel in (_fused_bank_grouped_fwd_kernel, _fused_bank_grouped_bwd_kernel)
    )


def check_fused_gemm_parity() -> None:
    """Fused in-register NVFP4/MXFP8 grouped GEMM matches dequant + F.grouped_mm on forward and grad_a across
    Inkling-2-Small widths, odd N, empty experts, and zero-token inputs."""
    generator = torch.Generator(device=DEV).manual_seed(11)
    for quant_format in ("nvfp4", "mxfp8"):
        for n, k in (*SHAPES, ODD_ROWS_SHAPE):
            bank = _finite_bank(quant_format, 5, n, k, generator)
            rows = (17, 0, 143, 64, 5)
            offs = torch.tensor(rows, dtype=torch.int32, device=DEV).cumsum(0).to(torch.int32)
            x = (torch.randn((sum(rows), k), device=DEV, generator=generator) * 0.25).to(torch.bfloat16)
            dy = (torch.randn((sum(rows), n), device=DEV, generator=generator) * 0.25).to(torch.bfloat16)

            weight = bank.dequantize_linear().transpose(1, 2)
            x_ref = x.clone().requires_grad_(True)
            out_ref = F.grouped_mm(x_ref, weight, offs=offs)
            out_ref.backward(dy)

            out_fused = fused_bank_grouped_mm_fwd(x, bank.data, bank.scales, bank.global_scale, offs, quant_format)
            dx_fused = fused_bank_grouped_mm_bwd(dy, bank.data, bank.scales, bank.global_scale, offs, quant_format)
            torch.testing.assert_close(out_fused, out_ref, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(dx_fused, x_ref.grad, rtol=2e-2, atol=2e-2)

            # End-to-end autograd path through frozen_bank_grouped_mm (small mean_M -> fused GEMM, zero dequants).
            dequant_calls = 0
            original_dequant = frozen_bank.dequantize_bank_triton

            def counted_dequant(*args, **kwargs):
                nonlocal dequant_calls
                dequant_calls += 1
                return original_dequant(*args, **kwargs)

            frozen_bank.dequantize_bank_triton = counted_dequant
            try:
                x_ag = x.clone().requires_grad_(True)
                out_ag = frozen_bank_grouped_mm(x_ag, bank, offs=offs)
                out_ag.backward(dy)
                assert dequant_calls == 0, f"expected fused GEMM path with 0 dequants, got {dequant_calls}"
                # Also exercise zero-stride broadcast grad_output (out.sum().backward()).
                x_sum = x.clone().requires_grad_(True)
                frozen_bank_grouped_mm(x_sum, bank, offs=offs).sum().backward()
                assert dequant_calls == 0
            finally:
                frozen_bank.dequantize_bank_triton = original_dequant
            torch.testing.assert_close(out_ag, out_ref, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(x_ag.grad, x_ref.grad, rtol=2e-2, atol=2e-2)
            x_sum_ref = x.clone().requires_grad_(True)
            F.grouped_mm(x_sum_ref, weight, offs=offs).sum().backward()
            torch.testing.assert_close(x_sum.grad, x_sum_ref.grad, rtol=2e-2, atol=2e-2)

            # Zero-token edge case.
            empty_x = torch.empty((0, k), dtype=torch.bfloat16, device=DEV, requires_grad=True)
            empty_offs = torch.zeros((5,), dtype=torch.int32, device=DEV)
            empty_out = frozen_bank_grouped_mm(empty_x, bank, offs=empty_offs)
            assert empty_out.shape == (0, n)
            empty_out.backward(torch.empty((0, n), dtype=torch.bfloat16, device=DEV))
            assert empty_x.grad.shape == (0, k)
            log(f"  [fused_gemm] {quant_format} [{n}, {k}]: fwd + bwd parity OK")


def check_fused_gemm_warm_up() -> None:
    """``warm_fused_dequant_kernels`` compiles one fwd + one bwd binary per format; varying shapes, expert counts,
    and dynamic token counts trigger zero further compiles."""
    generator = torch.Generator(device=DEV).manual_seed(13)
    banks = [
        _finite_bank(quant_format, 4, n, k, generator)
        for quant_format in ("nvfp4", "mxfp8")
        for n, k in (*SHAPES, ODD_ROWS_SHAPE)
    ]
    for kernel in (_fused_bank_grouped_fwd_kernel, _fused_bank_grouped_bwd_kernel):
        kernel.device_caches.clear()
    warm_fused_dequant_kernels(banks)
    warmed = _gemm_compiled_binaries()
    assert warmed == 4, f"expected 4 fused GEMM binaries (2 formats x fwd/bwd), got {warmed}"
    for bank in banks:
        for tokens in (1, 13, 197):
            offs = torch.tensor([tokens, tokens, tokens, tokens], dtype=torch.int32, device=DEV)
            x = torch.randn((tokens, bank.in_features), dtype=torch.bfloat16, device=DEV)
            dy = torch.randn((tokens, bank.out_features), dtype=torch.bfloat16, device=DEV)
            fused_bank_grouped_mm_fwd(x, bank.data, bank.scales, bank.global_scale, offs, bank.quant_format)
            fused_bank_grouped_mm_bwd(dy, bank.data, bank.scales, bank.global_scale, offs, bank.quant_format)
    after = _gemm_compiled_binaries()
    log(f"  [fused_gemm warm-up] {warmed} binaries, {after} after all shapes and token counts")
    assert after == warmed, f"{after - warmed} binaries compiled after warm-up"


def check_recompute_reuse() -> None:
    """Above the fused GEMM threshold, reentrant checkpoint recompute keeps the dequantized bf16 weight for the
    immediate backward, cutting CUDA dequant launches from 3 to 2 while matching eager bit-for-bit."""
    generator = torch.Generator(device=DEV).manual_seed(17)
    experts = 4
    n, k = 512, 512
    bank = _finite_bank("nvfp4", experts, n, k, generator)
    rows_per_expert = _FUSED_GEMM_MAX_MEAN_ROWS + 64
    total_tokens = experts * rows_per_expert
    offs = torch.arange(1, experts + 1, dtype=torch.int32, device=DEV) * rows_per_expert
    x = (torch.randn((total_tokens, k), device=DEV, generator=generator) * 0.25).to(torch.bfloat16)
    dy = (torch.randn((total_tokens, n), device=DEV, generator=generator) * 0.25).to(torch.bfloat16)

    weight = bank.dequantize_linear().transpose(1, 2)
    x_ref = x.clone().requires_grad_(True)
    out_ref = F.grouped_mm(x_ref, weight, offs=offs)
    out_ref.backward(dy)

    dequant_calls = 0
    original = frozen_bank.dequantize_bank_triton

    def counted(*args, **kwargs):
        nonlocal dequant_calls
        dequant_calls += 1
        return original(*args, **kwargs)

    frozen_bank.dequantize_bank_triton = counted
    try:
        x_gc = x.clone().requires_grad_(True)
        out_gc = torch.utils.checkpoint.checkpoint(
            lambda t: frozen_bank_grouped_mm(t, bank, offs=offs), x_gc, use_reentrant=True
        )
        assert dequant_calls == 1, f"expected 1 Pass-1 dequant, got {dequant_calls}"
        out_gc.backward(dy)
        assert dequant_calls == 2, f"expected 2 total dequants (Pass 1 + recompute reuse), got {dequant_calls}"
    finally:
        frozen_bank.dequantize_bank_triton = original

    torch.testing.assert_close(out_gc, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(x_gc.grad, x_ref.grad, rtol=0, atol=0)
    log("  [recompute_reuse] CUDA reentrant GC: 2 dequants (down from 3), bit-identical fwd + bwd")


def check_fused_gemm_speed() -> None:
    """Sweep mean rows/expert (85, 171, 341, 683 = 1k..8k batch=1 on Inkling-2-Small EP4) on 32-expert banks to
    verify fused GEMM wins at small M and report the crossover against widened dequant + F.grouped_mm."""
    generator = torch.Generator(device=DEV).manual_seed(19)
    experts = 32
    n, k = SHAPES[0]

    def _bench(fn, iters: int = 8) -> float:
        fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / iters

    for quant_format in ("nvfp4", "mxfp8"):
        bank = _finite_bank(quant_format, experts, n, k, generator)
        for mean_m in (85, 171, 341, 683):
            total_tokens = experts * mean_m
            offs = torch.arange(1, experts + 1, dtype=torch.int32, device=DEV) * mean_m
            x = torch.randn((total_tokens, k), dtype=torch.bfloat16, device=DEV)
            dy = torch.randn((total_tokens, n), dtype=torch.bfloat16, device=DEV)

            def dequant_fwd_bwd():
                w = bank.dequantize_linear().transpose(1, 2)
                F.grouped_mm(x, w, offs=offs)
                F.grouped_mm(dy, w.transpose(1, 2), offs=offs)

            def fused_fwd_bwd():
                fused_bank_grouped_mm_fwd(x, bank.data, bank.scales, bank.global_scale, offs, quant_format)
                fused_bank_grouped_mm_bwd(dy, bank.data, bank.scales, bank.global_scale, offs, quant_format)

            t_deq = _bench(dequant_fwd_bwd)
            t_fus = _bench(fused_fwd_bwd)
            log(
                f"  [speed] {quant_format} 32x[{n},{k}] mean_M={mean_m}: "
                f"dequant+grouped_mm(reused) {t_deq:.2f} ms vs fused_gemm {t_fus:.2f} ms ({t_deq / t_fus:.2f}x)"
            )
            if mean_m == 85:
                assert t_fus < t_deq, f"{quant_format} fused GEMM slower than dequant+grouped_mm at mean_M=85"


@gpu_test_main(exact_world_size=1, prefix="frozen_bank_fused_dequant", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "bitwise", check_bitwise)
    record_check(checks, "bank_slices", check_bank_slices)
    record_check(checks, "warm_up_leaves_no_compile", check_warm_up_leaves_no_compile)
    record_check(checks, "speed", check_speed)
    record_check(checks, "fused_gemm_parity", check_fused_gemm_parity)
    record_check(checks, "fused_gemm_warm_up", check_fused_gemm_warm_up)
    record_check(checks, "recompute_reuse", check_recompute_reuse)
    record_check(checks, "fused_gemm_speed", check_fused_gemm_speed)
    return {"checks": checks}


if __name__ == "__main__":
    run()
