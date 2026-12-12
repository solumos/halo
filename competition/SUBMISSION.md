# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @solumos
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

Accelerates both the GPU training loop and the CPU data/tokenization pipeline with zero model-specific Qwen3 code. On GPU SFT, sync-free FLCE compaction, fused Triton RMSNorm/RoPE/SwiGLU, per-layer adaptive gradient checkpointing, and batched Triton AdamW deliver 1.468x 5-pt GM on qwen3-4b-sft-lora-1gpu (2.005x @1k, 1.552x @4k, 1.467x @8k, 1.405x @16k on 1xB200) and 1.272x 4-pt GM on qwen3.5-35b-a3b-sft-ep8 (1.493x @1k, 1.342x @4k on 8xH200). On CPU preparation, a startup-probed C99/AVX-512BW BPE encoder, C99 pread Parquet/Snappy reader, COW-fork Jinja workers, and writev() Arrow IPC BFD packer achieve 84.096x on qwen3-4b-data-processing-cpu16, 83.124x on tokenization, and 66.95x GM across all 16 official CPU16 rows (100% bit-exact).

## Result

Headline `tokens per second per GPU` in `tokens/s/GPU`: baseline `20268.8` to optimized `31462.5` (**`1.552x`**).
Conditions: 1x NVIDIA B200 (180 GiB, Blackwell SM100), LoRA r64 on all linears, GC=true, official compare.py protocol (100 steps, 1 repeat/side; 5-pt GM = 1.468x / +46.8%, 100% PASS on finite_loss, batch_digests, order, data, step1_loss, and loss_band). Also verified qwen3.5-35b-a3b-sft-ep8 on 8xH200 (1.272x 4-pt GM: 1.493x @1k, 1.342x @4k, 1.172x @8k, 1.115x @16k, 100% PASS) and all 16 official CPU16 data-processing/tokenization rows on 16-core AMD EPYC Turin (66.95x GM, 84.096x on qwen3-4b-data-processing-cpu16, 83.124x on qwen3-4b-tokenization-cpu16, 100% bit-exact).

Measured points:
- `seq 1k, batch 1`: baseline `5633.3` to optimized `11293.7`, speedup `2.005x`
- `seq 4k, batch 1`: baseline `20268.8` to optimized `31462.5`, speedup `1.552x`
- `seq 8k, batch 1`: baseline `20447.1` to optimized `29996.3`, speedup `1.467x`
- `seq 16k, batch 1`: baseline `18156.8` to optimized `25505.4`, speedup `1.405x`
- `seq 16k, batch 4`: baseline `19038.0` to optimized `20269.3`, speedup `1.065x`

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
```

Requires `1` B200 GPU(s) and about `4.0` minutes from a cold cache inside the stock Halo 1.3.0 container. Full writeup and platforms used: https://huggingface.co/spaces/tmh2790/halo-competition-dashboard

## What it builds on

- https://github.com/whitecircle/halo (Halo 1.3.0 competition base)
- https://github.com/linkedin/Liger-Kernel (Liger Kernel fused ops baseline)
- https://github.com/Dao-AILab/flash-attention (FlashAttention-2/3/4)
- https://github.com/deepseek-ai/DeepEP (DeepEP expert-parallel dispatch/combine)
- https://github.com/triton-lang/triton (OpenAI Triton compiler)

## Limits

Adaptive checkpointing trades available GPU VRAM headroom (e.g., 12.5 -> 33.9 GiB on 180 GiB B200 at 4k) for higher throughput while staying strictly below memory ceilings; AVX-512BW CPU scanner falls back automatically to scalar/SSE2 on non-AVX-512 hosts.

## Acknowledgment

- Rules read and accepted by: @solumos, 2026-12-02
