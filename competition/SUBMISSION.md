# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-ep8
- Best-use tracks: modal
- Team lead: @solumos
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

Eliminates 201k-vocab logit spikes with sync-free FLCE compaction, drops large MoE interleaved GLU and FP32 router intermediates (-21.7 GiB @16k, unlocking 32768x1 on 180 GiB B200 where baseline OOMs), chains inter-layer residual+RMSNorm, scales rotary tiling to 16 heads/CTA, batches AdamWBF16 to 1,024 tensors/launch with evict_first hints, and routes small local expert banks through slice_mm.

## Result

Headline `tokens per second per GPU` in `tokens/s/GPU`: baseline `17280.0` to optimized `23878.9` (**`1.382x`**).
Conditions: 8x NVIDIA B200 (180 GiB, Blackwell SM100), EP=8, BF16, GC=false, official compare.py protocol (25 steps, measured steps 6-25, 1 repeat/side; 4-pt GM = 1.121x; 16k = 1.382x with -21.67 GiB; 32768x1 fits on head at 129.4 GiB / 21,295 tok/s where baseline OOMs). Also verified 1.297x 3-pt GM on 4xH200 EP4.

Measured points:
- `seq 1k, batch 1`: baseline `4276.3` to optimized `4045.7`, speedup `0.946x`
- `seq 4k, batch 1`: baseline `15698.2` to optimized `15661.7`, speedup `0.998x`
- `seq 8k, batch 1`: baseline `18632.5` to optimized `22546.0`, speedup `1.210x`
- `seq 16k, batch 1`: baseline `17280.0` to optimized `23878.9`, speedup `1.382x`

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep8 --point 16384x1
```

Requires `8` B200 GPU(s) and about `6.0` minutes from a cold cache inside the stock Halo 1.3.0 container. Full writeup and platforms used: https://huggingface.co/spaces/tmh2790/halo-competition-dashboard

## What it builds on

- https://github.com/whitecircle/halo (Halo 1.3.0 competition base)
- https://github.com/linkedin/Liger-Kernel (Liger Kernel fused ops baseline)
- https://github.com/Dao-AILab/flash-attention (FlashAttention-2/3/4)
- https://github.com/deepseek-ai/DeepEP (DeepEP expert-parallel dispatch/combine)
- https://github.com/triton-lang/triton (OpenAI Triton compiler)

## Limits

On 8xB200 at short launch-bound 1024x1 (240 ms/step, GC=false), head measured 0.946x (+13.6 ms) before turning strongly positive at 8k (1.210x, -10.2 GiB), 16k (1.382x, -21.7 GiB), and 32k (baseline OOM -> head fits).

## Acknowledgment

- Rules read and accepted by: @solumos, 2026-12-02
