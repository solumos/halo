# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-small-sft-lora-ep4
- Best-use tracks: modal
- Team lead: @solumos
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Replaces eager 8.02 GiB FP32 Block/Message Attention Residual stacks with register-cached Triton kernels, replaces FlexAttention over factorized relative-position biases and query sinks with an atomic-free Triton FlashAttention kernel (SM90 128x64 and SM100 64x64 dKV), accelerates frozen NVFP4/MXFP8 expert bank dequantization on high-priority prefetch streams with SM90+ PDL and persistent pinning, solves a sub-block MCKP for per-layer attention/MLP checkpointing, and captures single-GPU Mini loop trunks in CUDA Graphs.

## Result

Headline `tokens per second per GPU` in `tokens/s/GPU`: baseline `1325.0` to optimized `4450.5` (**`3.359x`**).
Conditions: 4x NVIDIA B200 (180 GiB, Blackwell SM100), EP=4, LoRA r16 over frozen NVFP4/MXFP8 experts, official compare.py protocol (25 steps, measured steps 6-25, 1 repeat/side; 4-pt GM = 3.016x / +201.6% / 66.8% step-time cut, 100% PASS on finite_loss, batch_digests, order, data, step1_loss, loss_band, and update; faster time-to-first-step than baseline: 91.4s -> 72.2s at 8k via 10.1s trimmed warmup). Wider validation: 4xH200 EP4 3-pt GM = 2.763x (s1=0.000%, mean<=0.093%); Inkling-2-Mini 1xH200 4-pt GM = 4.092x (5.485x @1k via whole-trunk CUDA Graph).

Measured points:
- `seq 1k, batch 1`: baseline `612.0` to optimized `1596.8`, speedup `2.609x`
- `seq 2k, batch 1`: baseline `967.5` to optimized `3066.7`, speedup `3.170x`
- `seq 4k, batch 1`: baseline `1325.0` to optimized `4450.5`, speedup `3.359x`
- `seq 8k, batch 1`: baseline `1565.0` to optimized `4660.8`, speedup `2.978x`

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-sft-lora-ep4 --point 4096x1
```

Requires `4` B200 GPU(s) and about `12.0` minutes from a cold cache inside the stock Halo 1.3.0 container. Full writeup and platforms used: https://huggingface.co/spaces/tmh2790/halo-competition-dashboard

## What it builds on

- https://github.com/whitecircle/halo (Halo 1.3.0 competition base)
- https://github.com/linkedin/Liger-Kernel (Liger Kernel fused ops baseline)
- https://github.com/Dao-AILab/flash-attention (FlashAttention-2/3/4)
- https://github.com/deepseek-ai/DeepEP (DeepEP expert-parallel dispatch/combine)
- https://github.com/triton-lang/triton (OpenAI Triton compiler)

## Limits

Whole-trunk CUDA Graph capture applies to single-GPU uncheckpointed looped trunks (Mini <=4k tokens) and automatically falls back to eager mode above 4k tokens or under low VRAM.

## Acknowledgment

- Rules read and accepted by: @solumos, 2026-12-02
