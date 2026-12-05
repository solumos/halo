# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-ep8
- Best-use tracks: none
- Team lead: @solumos
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

The expert path keeps `gate_up_proj` interleaved and fuses both expert biases into the Triton GLU and unpermute kernels (`halo/kernels/fused_glu.py`, `halo/kernels/moe_permute.py`). Each biased sum rounds to bf16 first, so top-4 routing matches the base commit. With at most 8 local experts and enough rows, expert GEMMs run as contiguous cuBLASLt `torch.mm` slices instead of grouped GEMM (`halo/kernels/grouped_mm.py`). Neutralized attention sinks take the sink-less FlashAttention kernel, called directly on unmasked batches, and the auxiliary load-balancing loss runs batched with a sync-free histogram (`halo/models/families/gpt_oss.py`). The 201,088-token head uses a sync-free fused linear cross-entropy that drops `-100` rows before the head GEMM, with label shifting and row selection moved ahead of the backbone (`halo/model_loading/liger/`). Hot Triton kernels launch through a cached `CompiledKernel` C launcher (`halo/kernels/triton_launch.py`), and `AdamWBF16` caches its step plan.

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

Row compaction helps only when `train_on_completions_only` masks prompt tokens. Sink-less and direct FlashAttention apply only with `reset_sinks` under FA3 or FA4 on unmasked dense batches, so live-sink RL and packed varlen batches keep the upstream path. The slice-GEMM path needs at most 8 local experts and at least `max(16384, 4096 * E)` rows. The Triton launcher falls back on unaligned pointers, `TRITON_INTERPRET`, `torch.compile` or active Triton hooks. Multi-node runs, gpt-oss-120b and non-SFT methods are not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @solumos, 2026-12-02
