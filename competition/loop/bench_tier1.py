#!/usr/bin/env python3
"""Tier 1 single-GPU microbenchmarks for Halo Competition optimizations.

Runs inside a Halo container on any single Hopper/Blackwell GPU with zero model downloads.
Emits machine-readable ``BENCH_RESULT {...}`` lines consumed by ``competition/loop/runner.py``.
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16, _tensors_per_launch


def _time_cuda(fn, *, warmup: int = 5, reps: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end))
    return statistics.median(times_ms)


def bench_adamw_fp32(*, num_tensors: int = 256, numel_per_tensor: int = 131_072) -> dict:
    """Compare fused multi-tensor Triton FP32 AdamW vs eager FP32 loop on realistic sharded shapes."""
    device = torch.device("cuda", 0)
    gpu_name = torch.cuda.get_device_name(device)
    cap = torch.cuda.get_device_capability(device)

    gen = torch.Generator(device=device).manual_seed(0)
    shapes = [(numel_per_tensor,) if i % 16 else (numel_per_tensor + 17,) for i in range(num_tensors)]
    base_params = [torch.randn(s, generator=gen, device=device, dtype=torch.float32) * 0.02 for s in shapes]
    base_grads = [torch.randn(s, generator=gen, device=device, dtype=torch.float32) for s in shapes]

    def build(use_triton: bool):
        params = [nn.Parameter(t.clone()) for t in base_params]
        for p, g in zip(params, base_grads, strict=True):
            p.grad = g.clone()
        opt = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-4, weight_decay=0.1, use_triton=use_triton)
        return params, opt

    params_eager, opt_eager = build(use_triton=False)
    params_fused, opt_fused = build(use_triton=True)

    # Correctness: 3 steps (unscaled, scaled, skipped with NaN/Inf).
    max_abs_diff = 0.0
    for step in (1, 2):
        if step == 2:
            scale = torch.tensor(0.5, device=device, dtype=torch.float32)
            opt_eager.defer_grad_scale(scale)
            opt_fused.defer_grad_scale(scale)
        opt_eager.step()
        opt_fused.step()
        for pe, pf in zip(params_eager, params_fused, strict=True):
            max_abs_diff = max(max_abs_diff, (pe.detach() - pf.detach()).abs().max().item())

    before_skip = [p.detach().clone() for p in params_fused]
    params_fused[0].grad.view(-1)[0] = float("nan")
    params_fused[-1].grad.view(-1)[-1] = float("inf")
    opt_fused.skip_next_step_if(torch.tensor(True, device=device, dtype=torch.bool))
    opt_fused.step()
    opt_fused.settle_step(skipped=True)
    skip_exact = all(torch.equal(b, p.detach()) for b, p in zip(before_skip, params_fused, strict=True))
    # Restore finite grads before timing.
    for p, g in zip(params_fused, base_grads, strict=True):
        p.grad = g.clone()

    eager_ms = _time_cuda(opt_eager.step)
    fused_ms = _time_cuda(opt_fused.step)
    total_elems = sum(p.numel() for p in params_fused)
    # 4 reads (p, grad, ea, easq) + 3 writes (p, ea, easq) in fp32 = 28 bytes/param.
    total_bytes = total_elems * 28
    fused_gbps = total_bytes / (fused_ms * 1e-3) / 1e9

    result = {
        "name": "adamw-fp32",
        "gpu": gpu_name,
        "sm": f"{cap[0]}{cap[1]}",
        "tensors_per_launch": _tensors_per_launch(device),
        "num_tensors": num_tensors,
        "total_params_m": round(total_elems / 1e6, 2),
        "eager_ms": round(eager_ms, 3),
        "fused_ms": round(fused_ms, 3),
        "speedup": round(eager_ms / fused_ms, 3),
        "fused_gbps": round(fused_gbps, 1),
        "max_abs_diff": float(f"{max_abs_diff:.3e}"),
        "skip_exact": skip_exact,
    }
    print(f"BENCH_RESULT {json.dumps(result)}")
    if not skip_exact or max_abs_diff > 1e-6:
        raise SystemExit(f"Correctness check failed: max_abs_diff={max_abs_diff:.3e}, skip_exact={skip_exact}")
    return result


def bench_adamw_bf16(*, num_tensors: int = 256, numel_per_tensor: int = 131_072) -> dict:
    """Measure fused multi-tensor Triton BF16 AdamW step throughput on the current GPU."""
    device = torch.device("cuda", 0)
    gpu_name = torch.cuda.get_device_name(device)
    cap = torch.cuda.get_device_capability(device)

    gen = torch.Generator(device=device).manual_seed(1)
    params = [
        nn.Parameter(torch.randn(numel_per_tensor, generator=gen, device=device, dtype=torch.bfloat16) * 0.02)
        for _ in range(num_tensors)
    ]
    for p in params:
        p.grad = torch.randn(numel_per_tensor, generator=gen, device=device, dtype=torch.bfloat16)

    opt = AdamWBF16([(f"b{i}", p) for i, p in enumerate(params)], lr=1e-4, weight_decay=0.1, use_triton=True)
    fused_ms = _time_cuda(opt.step)
    total_elems = num_tensors * numel_per_tensor
    # 4 reads + 3 writes in bf16 = 14 bytes/param.
    fused_gbps = (total_elems * 14) / (fused_ms * 1e-3) / 1e9

    result = {
        "name": "adamw-bf16",
        "gpu": gpu_name,
        "sm": f"{cap[0]}{cap[1]}",
        "tensors_per_launch": _tensors_per_launch(device),
        "num_tensors": num_tensors,
        "total_params_m": round(total_elems / 1e6, 2),
        "fused_ms": round(fused_ms, 3),
        "fused_gbps": round(fused_gbps, 1),
    }
    print(f"BENCH_RESULT {json.dumps(result)}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier 1 single-GPU microbenchmarks.")
    parser.add_argument("--target", required=True, choices=("adamw-fp32", "adamw-bf16", "all"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for Tier 1 microbenchmarks.")
    if args.target in ("adamw-fp32", "all"):
        bench_adamw_fp32()
    if args.target in ("adamw-bf16", "all"):
        bench_adamw_bf16()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
