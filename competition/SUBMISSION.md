# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: modal
- Team lead: @solumos
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

Replaces eager FP32 Mamba-2 chunk scans (58% of baseline step time), depthwise causal conv1d backward, and grouped gated RMSNorm with fused 128-bit vectorized Triton kernels supporting document resets and SM100-safe 2D TMEM reductions. Combines FSDP2-safe Pass-2 terminal skipping, 23-layer 0-ULP MoE replay, dedicated-stream shared-expert overlap (<=16k tokens), byte-gated MoE ReLU2-down, sync-free FLCE, and per-layer adaptive checkpointing across shared Halo modules.

## Result

Headline `tokens per second per GPU` in `tokens/s/GPU`: baseline `10660.8` to optimized `24296.2` (**`2.279x`**).
Conditions: 8x NVIDIA B200 (180 GiB, Blackwell SM100), EP=8, BF16, official compare.py protocol (25 steps, measured steps 6-25, 1 repeat/side per updated 1-repeat rule; 3-pt GM = 2.110x, mean loss delta 0.000%-0.006%). Also verified 2.062x 3-pt GM on 4xH200 EP4 including 8192x6 (-1.2 GiB vs base).

Measured points:
- `seq 1k, batch 1`: baseline `1983.7` to optimized `4047.6`, speedup `2.040x`
- `seq 4k, batch 1`: baseline `8035.3` to optimized `16234.2`, speedup `2.020x`
- `seq 8k, batch 1`: baseline `10660.8` to optimized `24296.2`, speedup `2.279x`

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

Requires `8` B200 GPU(s) and about `8.0` minutes from a cold cache inside the stock Halo 1.3.0 container. Full writeup and platforms used: https://huggingface.co/spaces/tmh2790/halo-competition-dashboard

## What it builds on

- https://github.com/whitecircle/halo (Halo 1.3.0 competition base)
- https://github.com/linkedin/Liger-Kernel (Liger Kernel fused ops baseline)
- https://github.com/Dao-AILab/flash-attention (FlashAttention-2/3/4)
- https://github.com/deepseek-ai/DeepEP (DeepEP expert-parallel dispatch/combine)
- https://github.com/triton-lang/triton (OpenAI Triton compiler)

## Limits

Shared-expert side-stream overlap is capped at <=16,384 tokens/rank to avoid cross-stream allocator fragmentation at 8192x6 (49k tokens). Full 8192x6 base comparison hit a 20m job timeout on 8xB200 (HEAD completed at 27,098 tok/s, 145.0 GiB); 4xH200 EP4 verified 8192x6 at 2.051x (-1.2 GiB vs base).

## Acknowledgment

- Rules read and accepted by: @solumos, 2026-12-02
