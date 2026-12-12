# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep8
- Best-use tracks: modal
- Team lead: @solumos
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

Replaces O(S^2) boolean sliding masks with analytic O(S) BlockMasks, fuses 262k-vocab softcapped FLCE with high-priority async compaction and deterministic FP32-segmented BF16 dW, accelerates wide-head global attention via saved-probs tiled GQA and SM100 TMEM-safe FlashGQA512 (BLOCK_Q=4/4w on SM100), fuses split-tile Gemma 4 norms, overlaps the parallel dense MLP on a dedicated CUDA stream, and drops large MoE GeGLU intermediates for -17.4 to -19.5 GiB peak VRAM savings.

## Result

Headline `tokens per second per GPU` in `tokens/s/GPU`: baseline `8988.0` to optimized `17038.2` (**`1.896x`**).
Conditions: 8x NVIDIA B200 (180 GiB, Blackwell SM100), EP=8, BF16, GC=false, official compare.py protocol (25 steps, measured steps 6-25, 1 repeat/side; 3-pt GM = 1.360x, 8k = 1.896x, -17.4 GiB VRAM). Also verified 1.680x 3-pt GM on 4xH200 EP4 (1k=1.556x, 4k=1.563x, 8k=1.949x, -19.54 GiB).

Measured points:
- `seq 1k, batch 1`: baseline `3318.3` to optimized `3390.3`, speedup `1.022x`
- `seq 4k, batch 1`: baseline `9398.9` to optimized `12206.8`, speedup `1.299x`
- `seq 8k, batch 1`: baseline `8988.0` to optimized `17038.2`, speedup `1.896x`

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep8 --point 8192x1
```

Requires `8` B200 GPU(s) and about `8.0` minutes from a cold cache inside the stock Halo 1.3.0 container. Full writeup and platforms used: https://huggingface.co/spaces/tmh2790/halo-competition-dashboard

## What it builds on

- https://github.com/whitecircle/halo (Halo 1.3.0 competition base)
- https://github.com/linkedin/Liger-Kernel (Liger Kernel fused ops baseline)
- https://github.com/Dao-AILab/flash-attention (FlashAttention-2/3/4)
- https://github.com/deepseek-ai/DeepEP (DeepEP expert-parallel dispatch/combine)
- https://github.com/triton-lang/triton (OpenAI Triton compiler)

## Limits

8192x6 (49k tokens) OOMs on both baseline and head on 180 GiB B200 under GC=false. On 8xB200 at 1k batch=1 (launch-bound), speedup is modest (1.022x) and grows steeply with context (1.299x @4k, 1.896x @8k).

## Acknowledgment

- Rules read and accepted by: @solumos, 2026-12-02
