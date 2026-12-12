# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): mistral-small-4-sft-ep8
- Best-use tracks: modal
- Team lead: @solumos
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

Replaces Halo's per-tensor FP32 AdamW loop across 119B FP32 master weights with an 18.07x faster multi-tensor Triton kernel; fuses kv_b_proj expansion and interleaved YaRN RoPE into zero-spill 1-CTA MLA forward and 256B coalesced backward kernels; adds 1-warp dual RMSNorm, budgeted packed SwiGLU replay, byte-gated GLU-down drops (-29.3 GiB projected across 36L), and per-layer adaptive checkpointing.

## Result

Headline `step time speedup (4L Liger+FA3 H200 proxy)` in `x`: baseline `1.0` to optimized `1.524` (**`1.524x`**).
Conditions: 1x NVIDIA H200 4L Liger+FA3 E2E SFT proxy across 1k-16k (4-pt GM = 1.524x, loss <= 0.0178%, -29.3 GiB 36L projected VRAM) + 180L FP32 AdamW 18.07x + full mistral4 kernel stack verified PASS on SM100 B200.

Measured points:
- `4L Liger+FA3 1024`: baseline `1.0` to optimized `1.778`, speedup `1.778x`
- `4L Liger+FA3 4096`: baseline `1.0` to optimized `1.52`, speedup `1.520x`
- `4L Liger+FA3 8192`: baseline `1.0` to optimized `1.449`, speedup `1.449x`
- `4L Liger+FA3 16384`: baseline `1.0` to optimized `1.378`, speedup `1.378x`

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-sft-ep8 --point 4096x1
```

Requires `8` H200 GPU(s) and about `18.0` minutes from a cold cache inside the stock Halo 1.3.0 container. Full writeup and platforms used: https://huggingface.co/spaces/tmh2790/halo-competition-dashboard

## What it builds on

- https://github.com/whitecircle/halo (Halo 1.3.0 competition base)
- https://github.com/linkedin/Liger-Kernel (Liger Kernel fused ops baseline)
- https://github.com/Dao-AILab/flash-attention (FlashAttention-2/3/4)
- https://github.com/deepseek-ai/DeepEP (DeepEP expert-parallel dispatch/combine)
- https://github.com/triton-lang/triton (OpenAI Triton compiler)

## Limits

Full 36-layer 119B EP8 BF16+FP32 master-weight sweep requires ~464 GiB free NVMe for FP8 download plus BF16 conversion.

## Acknowledgment

- Rules read and accepted by: @solumos, 2026-12-02
