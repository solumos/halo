# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-ep8
- Best-use tracks: modal
- Team lead: @solumos
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

The expert path keeps `gate_up_proj` interleaved and fuses both expert biases into the Triton GLU and unpermute kernels (`halo/kernels/fused_glu.py`, `halo/kernels/moe_permute.py`). Each biased sum rounds to bf16 first, so top-4 routing matches `base_commit`. The EP layer drops intermediates early, overlaps router sync, uses `_foreach_copy_` scatter-back, and defers power-of-2 expert scaling into `AdamWBF16`. Wide local experts (`E <= 4` from `4,096` sorted rows, or `E <= 16` above `max(16384, 3072 * E)`) run as contiguous cuBLASLt `torch.mm` slices instead of grouped GEMM (`halo/kernels/grouped_mm.py`).

Neutralized attention sinks take the sink-less FlashAttention kernel directly on unmasked batches (`halo/models/families/gpt_oss.py`). `GptOssDecoderLayer` and `GptOssModel` chain fused 4-row Gemma residual-add RMSNorm from `20 MiB` (`halo/kernels/rms_norm.py`), and the auxiliary load-balancing loss runs in one fused Triton pass (`halo/kernels/moe_routing.py`). The 201,088-token head runs sync-free fused linear cross-entropy with hoisted async `-100` compaction, 2-bit flash-mask memoization, folded backward scaling, segmented `dW`, and `5 GiB` H200 / `8 GiB` B300 chunk tiers (`halo/model_loading/liger/`). Hot Triton kernels use a cached `CompiledKernel` C launcher (`halo/kernels/triton_launch.py`), `AdamWBF16` batches up to 1,024 tensors at 48 registers with fast `zero_grad`, and loading/data paths use Direct-to-CUDA `preadv` plus C99 O200K BPE and Parquet readers.

## Result

The official 8x H200 `compare.py run gpt-oss-20b-sft-ep8` against `base_commit`, 12 points at 3 repeats per side, is in progress. Its `result:` block goes into the manifest and this section in one commit when it finishes.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep8 --point 16384x1
```

It needs 8 GPUs on one node, inside the Halo image. Measured on H200; the run time goes here with the result.

## What it builds on

Nothing beyond upstream Halo at `base_commit` and its pinned dependencies (PyTorch, Triton, FlashAttention, Liger Kernel, DeepEP).

## Limits

Row compaction helps only when `train_on_completions_only` masks prompt tokens. Sink-less and direct FlashAttention apply only with `reset_sinks` under FA3 or FA4 on unmasked dense batches, so live-sink RL and packed varlen batches keep the upstream path. The slice-GEMM path needs wide `E <= 4` experts from `4,096` sorted rows or `E <= 16` above `max(16384, 3072 * E)` rows. Same-dtype Gemma residual-add RMSNorm engages from `20 MiB` (`T >= 4096` at `H = 2880`), keeping smaller batches on native fp32 `F.rms_norm`. The Triton launcher falls back on unaligned pointers, `TRITON_INTERPRET`, `torch.compile` or active Triton hooks. Multi-node runs, gpt-oss-120b and non-SFT methods are not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @solumos, 2026-12-02
