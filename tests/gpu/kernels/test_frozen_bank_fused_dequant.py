#!/usr/bin/env python
"""The fused Triton dequant of a frozen expert bank equals the eager oracle bit for bit, for NVFP4 and MXFP8 banks at
Inkling 2's expert widths, on every e2m1 code, the NaN and smallest e8m0 scales and subnormal fp8 scales, and for
NVFP4 banks at Muse Spark's widths with a global scale per expert and gate/up half; a bank's expert slices take the
same kernel with their own scales, on the binaries the warm-up compiles; and it times both paths on a real bank and
the fused one on Spark's banks at EP8 and EP4."""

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
    FrozenExpertBank,
    clear_persistent_bank_cache,
    frozen_bank_grouped_mm,
    warm_fused_dequant_kernels,
)
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor, dequantize
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# Inkling-2-Small's expert projections: gate/up [2I, H] and down [H, I], H 4608, I 2304.
SHAPES = ((4608, 4608), (4608, 2304))
# An odd row count at one block of columns: a one-expert slice's MXFP8 scales start off 16-byte alignment.
ODD_ROWS_SHAPE = (3, 256)
# Muse Spark's: gate/up [2M, H_moe] with one global scale per half, down [H_moe, M], at 4096 each; (N, K, groups).
SPARK_SHAPES = ((8192, 4096, 2), (4096, 4096, 1))
# Local experts of the release's 256 at EP8 and EP4.
SPARK_LOCAL_EXPERTS = (32, 64)


def _eager(data, scales, global_scale, quant_format) -> torch.Tensor:
    """The block-scaled oracle, a global of ``[E]`` or ``[E, G]`` broadcast to each row's group."""
    packed = quant_format == "nvfp4"
    if global_scale is not None:
        per_expert = global_scale.reshape(data.shape[0], -1)
        global_scale = per_expert.repeat_interleave(data.shape[1] // per_expert.shape[1], dim=1)[..., None]
    return dequantize(
        BlockScaledTensor(
            data=data,
            scales=scales,
            block_size=FORMAT_BLOCK_SIZE[quant_format],
            axis=-1,
            packed=packed,
            pow2_scale=not packed,
            global_scale=global_scale,
        )
    )


def _bank(quant_format: str, experts: int, n: int, k: int, generator: torch.Generator, groups: int = 0):
    """Random bank whose first rows hold the edge values: every e2m1 code, e8m0 codes 0 and 255, subnormal and zero fp8
    scales; an NVFP4 global per expert, or with ``groups`` per expert and row group."""
    block = FORMAT_BLOCK_SIZE[quant_format]
    if quant_format == "nvfp4":
        data = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, device=DEV, generator=generator)
        data[0, 0, :8] = torch.arange(0, 256, 32, dtype=torch.uint8) | torch.arange(8, dtype=torch.uint8)
        data[0, 1, :16] = torch.arange(16, dtype=torch.uint8) * 17
        scale_values = torch.rand((experts, n, k // block), device=DEV, generator=generator) * 448
        scale_values[0, 0, :4] = torch.tensor([0.0, 2.0**-9, 2.0**-7, 448.0])
        scales = scale_values.to(torch.float8_e4m3fn)
        shape = (experts, groups) if groups else (experts,)
        global_scale = torch.rand(shape, device=DEV, generator=generator) * 1e-3 + 1e-6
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


def check_per_half_global_bitwise() -> None:
    """Muse Spark's banks: each half of a gate/up row reads its own global, on the whole bank and on expert slices."""
    generator = torch.Generator(device=DEV).manual_seed(4)
    experts = 5
    for n, k, groups in (*SPARK_SHAPES, (8, 256, 2), (6, 256, 2)):
        data, scales, global_scale = _bank("nvfp4", experts, n, k, generator, groups=groups)
        if groups > 1:
            assert (global_scale[:, 0] != global_scale[:, 1]).all(), "premise: the halves' globals differ"
        bank = FrozenExpertBank("nvfp4", data, scales, global_scale)
        assert supports_fused_dequant(bank.data, bank.in_features), f"K={k} is off the fused path"
        for start, end in ((0, experts), (1, 4), (experts - 1, experts)):
            fused = bank.dequantize_linear(start, end)
            eager = _eager(data[start:end], scales[start:end], global_scale[start:end], "nvfp4")
            differing = _bitwise_difference(fused, eager)
            assert differing == 0, f"[{n}, {k}] x {groups} groups, experts [{start}, {end}): {differing} bits differ"
        if groups > 1:
            swapped = _eager(data, scales, global_scale.flip(1), "nvfp4")
            assert _bitwise_difference(bank.dequantize_linear(), swapped) > 0, "control: swapped halves still match"
        log(f"  nvfp4 [{n}, {k}] x {groups} global groups: bit-identical to eager")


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
    # Spark's gate/up: a one-expert slice hands in its own two globals and the row count of one half.
    n, k, groups = SPARK_SHAPES[0]
    banks.append(FrozenExpertBank("nvfp4", *_bank("nvfp4", experts, n, k, generator, groups=groups)))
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


def check_recompute_reuse() -> None:
    """Under CUDA reentrant checkpointing, Pass 2 recompute keeps the dequantized bf16 weight for the immediate
    backward, cutting CUDA dequant launches from 3 to 2 while matching eager bit-for-bit."""
    generator = torch.Generator(device=DEV).manual_seed(17)
    experts = 4
    n, k = 512, 512
    bank = _finite_bank("nvfp4", experts, n, k, generator)
    rows_per_expert = 64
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


def check_persistent_cache() -> None:
    """Across multi-step CUDA training with spare VRAM, warmup steps run uncached (2 dequants/step via recompute
    reuse), the next step pins the dequantized weight (1 dequant), and the following step runs with 0 dequants while
    staying bitwise identical."""
    clear_persistent_bank_cache()
    generator = torch.Generator(device=DEV).manual_seed(29)
    experts = 4
    n, k = 512, 512
    bank = _finite_bank("nvfp4", experts, n, k, generator)
    rows_per_expert = 64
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

    warmup_steps = frozen_bank._PERSISTENT_CACHE_MIN_COMPLETED_STEPS
    frozen_bank.dequantize_bank_triton = counted
    schedule = []
    try:
        for _step in range(warmup_steps + 2):
            dequant_calls = 0
            x_gc = x.clone().requires_grad_(True)
            out_gc = torch.utils.checkpoint.checkpoint(
                lambda t: frozen_bank_grouped_mm(t, bank, offs=offs), x_gc, use_reentrant=True
            )
            out_gc.backward(dy)
            torch.testing.assert_close(out_gc, out_ref, rtol=0, atol=0)
            torch.testing.assert_close(x_gc.grad, x_ref.grad, rtol=0, atol=0)
            schedule.append(dequant_calls)
    finally:
        frozen_bank.dequantize_bank_triton = original
        clear_persistent_bank_cache()

    expected = [2] * warmup_steps + [1, 0]
    assert schedule == expected, f"expected CUDA dequant schedule {expected}, got {schedule}"
    log(f"  [persistent_cache] CUDA multi-step GC dequant schedule: {schedule} (bit-identical fwd + bwd)")


def check_dead_expert_skip() -> None:
    """Passing ``offs`` with empty experts (including expert 0) matches dense ``F.grouped_mm`` bit-for-bit in
    forward and backward across both NVFP4 and MXFP8 without compiling an extra binary."""
    clear_persistent_bank_cache()
    generator = torch.Generator(device=DEV).manual_seed(37)
    n, k = 512, 512
    counts = (0, 48, 0, 32, 0, 16)
    offs = torch.tensor(counts, dtype=torch.int32, device=DEV).cumsum(0, dtype=torch.int32)
    total_tokens = sum(counts)
    x = (torch.randn((total_tokens, k), device=DEV, generator=generator) * 0.25).to(torch.bfloat16)
    dy = (torch.randn((total_tokens, n), device=DEV, generator=generator) * 0.25).to(torch.bfloat16)

    for quant_format in ("nvfp4", "mxfp8"):
        bank = _finite_bank(quant_format, len(counts), n, k, generator)
        weight_full = bank.dequantize_linear().transpose(1, 2)
        x_ref = x.clone().requires_grad_(True)
        out_ref = F.grouped_mm(x_ref, weight_full, offs=offs)
        out_ref.backward(dy)

        # Warm on one expert with offs=None, then verify offs!=None adds zero binaries.
        warm_fused_dequant_kernels([bank])
        before = _compiled_binaries()
        x_got = x.clone().requires_grad_(True)
        out_got = frozen_bank_grouped_mm(x_got, bank, offs=offs)
        out_got.backward(dy)
        after = _compiled_binaries()
        assert after == before, f"{quant_format}: offs!=None compiled {after - before} extra binaries"
        torch.testing.assert_close(out_got, out_ref, rtol=0, atol=0)
        torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=0, atol=0)
    clear_persistent_bank_cache()
    log("  [dead_expert_skip] NVFP4 & MXFP8 with empty experts (incl. e=0): bitwise exact fwd+bwd, 0 extra binaries")


def check_spark_speed(metrics: dict[str, float]) -> None:
    """One layer's banks at EP8 and EP4: gate/up and down, fused, as one expert GEMM's forward dequantizes them."""
    generator = torch.Generator(device=DEV).manual_seed(5)
    for experts in SPARK_LOCAL_EXPERTS:
        layer_ms = 0.0
        for n, k, groups in SPARK_SHAPES:
            bank = FrozenExpertBank("nvfp4", *_bank("nvfp4", experts, n, k, generator, groups=groups))
            bank.dequantize_linear()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(5):
                bank.dequantize_linear()
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end) / 5
            layer_ms += ms
            metrics[f"spark_{experts}x{n}x{k}_ms"] = ms
            gbytes = experts * n * k * 2.5 / 1e9
            log(f"  Spark {experts} experts [{n}, {k}] x {groups} groups: {ms:.2f} ms ({gbytes / ms * 1e3:.0f} GB/s)")
            del bank
            torch.cuda.empty_cache()
        metrics[f"spark_{experts}_experts_layer_ms"] = layer_ms
        log(f"  Spark layer at {experts} local experts: {layer_ms:.2f} ms per dequant of both banks")


@gpu_test_main(exact_world_size=1, prefix="frozen_bank_fused_dequant", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    record_check(checks, "bitwise", check_bitwise)
    record_check(checks, "bank_slices", check_bank_slices)
    record_check(checks, "per_half_global_bitwise", check_per_half_global_bitwise)
    record_check(checks, "warm_up_leaves_no_compile", check_warm_up_leaves_no_compile)
    record_check(checks, "speed", check_speed)
    record_check(checks, "recompute_reuse", check_recompute_reuse)
    record_check(checks, "persistent_cache", check_persistent_cache)
    record_check(checks, "dead_expert_skip", check_dead_expert_skip)
    record_check(checks, "spark_speed", lambda: check_spark_speed(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
