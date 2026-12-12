# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @solumos
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

Fuses Muse Glimmer 30B and Muse Spark 816B centered/input-scaled norms, residual gates, BTHD QK-RoPE, and post-expert norm+unpermute; eliminates 202k-vocab softcapped logit spikes via single-pass frozen-head FLCE (-14.3 GiB peak VRAM at 32k on Muse Glimmer 30B, -20.46 GiB projected on Muse Spark 816B); adds 0-ULP non-reentrant Pass-2 replay, per-layer adaptive checkpointing, deferred AdamWBF16 gradient clipping, and 3.96 TB/s SM90+ PDL NVFP4 expert dequantization.

## Result

Headline `tokens per second per GPU` in `tokens/s/GPU`: baseline `3929.7` to optimized `8230.2` (**`2.094x`**).
Conditions: 1x NVIDIA B200 (180 GiB, Blackwell SM100), LoRA r64 on all 7 LM projections, GC=true, Liger off, official compare.py protocol (25 steps, measured steps 6-25, 1 repeat/side; 5-pt GM = 1.755x / +75.5% / 43.0% step-time cut, 100% PASS on finite_loss, batch_digests, order, data, step1_loss, and loss_band; at 32k delivers 1.461x speedup AND -14.3 GiB lower peak VRAM: 165.9 -> 151.6 GiB). Same branch also ships the full Muse Spark Open 816B stack (Spark 4L Full-SFT 1.938x @4k, 3.96 TB/s PDL NVFP4 dequant, SM100 test_muse_spark_kernels & test_muse_glimmer_kernels 100% PASS).

Measured points:
- `seq 1k, batch 1`: baseline `2897.5` to optimized `5998.8`, speedup `2.070x`
- `seq 4k, batch 1`: baseline `3929.7` to optimized `8230.2`, speedup `2.094x`
- `seq 8k, batch 1`: baseline `4056.3` to optimized `6897.9`, speedup `1.701x`
- `seq 16k, batch 1`: baseline `4078.7` to optimized `6298.1`, speedup `1.544x`
- `seq 32k, batch 1`: baseline `3973.2` to optimized `5806.5`, speedup `1.461x`

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Requires `1` B200 GPU(s) and about `8.0` minutes from a cold cache inside the stock Halo 1.3.0 container. Full writeup and platforms used: https://huggingface.co/spaces/tmh2790/halo-competition-dashboard

## What it builds on

- https://github.com/whitecircle/halo (Halo 1.3.0 competition base)
- https://github.com/linkedin/Liger-Kernel (Liger Kernel fused ops baseline)
- https://github.com/Dao-AILab/flash-attention (FlashAttention-2/3/4)
- https://github.com/deepseek-ai/DeepEP (DeepEP expert-parallel dispatch/combine)
- https://github.com/triton-lang/triton (OpenAI Triton compiler)

## Limits

Adaptive checkpointing trades available B200 VRAM headroom at 1k-16k for 1.54x-2.09x throughput and automatically switches to memory-saving mode at 32k (151.6 GiB vs 165.9 GiB baseline). Muse Spark Open 816B full EP8 sweep requires 8xB300 (288 GiB/GPU) with the 1.53 TiB snapshot pre-staged.

## Acknowledgment

- Rules read and accepted by: @solumos, 2026-12-02
