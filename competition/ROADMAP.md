# Halo Competition Optimization Roadmap (`opt-*` Tracks)

Private working plan for all 7 `opt-*` tracks starting from Halo 1.3.0 (`base_commit: e4048dd7cbbfbc71dacf58281fa0f9063675af9f`). All targets preserve strict numerical and bit-for-bit equivalence (`batch_digests`, `step1_loss`, `loss_band`, `loss_mean`), require zero new pip dependencies, and avoid Halo's documented dead ends (simulated FP8/FP4, `torch.compile` on EP MoE, sub-bf16 masters).

Note: This file lives on the private `work` branch for coordination and device handoff. Keep the individual `opt-*` submission branches focused strictly on each track's code, tests, `competition/submission.yaml`, and `competition/SUBMISSION.md`.

---

## 1. Branches & Target Tracks

All 8 branches are pushed to `solumos/halo-private` and descend from `competition` (`e4048dd7cbbf`):

| Branch | Track ID | Default Target Model | Notes |
|---|---|---|---|
| `work` | *(shared base)* | — | Rules acknowledgment (`@solumos, 2026-12-02`) + this roadmap |
| `opt-gpt-oss` | `opt-gpt-oss` | `openai/gpt-oss-20b` | Full reference suite (SFT, SMPO/DPO/GRPO, weight-sync, CPU prep) |
| `opt-gemma` | `opt-gemma` | `google/gemma-4-26B-A4B-it` | Full reference suite (SFT EP2/EP8, SMPO/DPO/GRPO, CPU prep) |
| `opt-mistral` | `opt-mistral` | `mistralai/Mistral-Small-4-119B-2603` | SFT EP8 + Offline GRPO EP8 + CPU prep (~450 GiB disk for FP8-to-BF16) |
| `opt-inkling` | `opt-inkling` | `thinkingmachines/Inkling-2-Small` | SFT LoRA (1-GPU Mini / EP4 Small) + CPU prep |
| `opt-nemotron` | `opt-nemotron` | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | SFT full/LoRA EP8, SMPO/DPO/Offline GRPO, CPU prep |
| `opt-hf` | `opt-hf` | `Qwen/Qwen3.5-35B-A3B` | Qwen3-4B/8B, Qwen3.5-9B/35B-A3B, and HF abstractions in Halo |
| `opt-meta` | `opt-meta` | `meta-models/Muse-Glimmer-30B` | Not in Halo's matrix yet; requires adding model support + custom benchmark |

---

## 2. Resuming on a New Device (GPU / 16-CPU Host)

1. Clone the private copy on `work` and add the upstream `halo` remote:
   ```bash
   git clone -b work https://github.com/solumos/halo-private
   cd halo-private
   git remote add halo https://github.com/whitecircle/halo.git
   git fetch origin
   ```
2. Check out whichever track branch you are working on (or create worktrees outside the container mount — note `whitehalo` mounts only the checkout directory at `/workspace`, so run `compare.py` from a full clone or pass `--mount` for the parent `.git` dir):
   ```bash
   git checkout opt-nemotron
   ```
3. Set up the Halo 1.3.0 container image on an x86_64 Linux machine with NVIDIA Hopper/Blackwell GPUs:
   ```bash
   pip install whitehalo==1.3.0
   whitehalo doctor
   whitehalo setup
   export HALO_SCRATCH=/path/to/large/volume
   ```
4. Run reference benchmarks from the checkout root inside the image:
   ```bash
   whitehalo shell --scratch "$HALO_SCRATCH" -- \
     python scripts/benchmarks/reference/compare.py run <row> --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f
   ```
5. Check `.github/sensitive-paths` before editing any listed file (items marked **[sensitive]** below require explicit review of mechanism and matrix blast radius before modifying).

---

## 3. Tier 1: Cross-Track Multipliers

### T1.1 CPU `tokenization` & `data-processing` Overhaul (3-8x, all 6 supported `opt-*` tracks)
- **Paths (non-sensitive):** [tokenization.py](../halo/data/preprocessed/tokenization.py) (L217-255), [text_rows.py](../halo/data/pipeline/text_rows.py) (L155-182), [coordinated_map.py](../halo/data/pipeline/coordinated_map.py) (L45-68, L426-477), [map_cache_key.py](../halo/data/pipeline/map_cache_key.py) (L81-111), [loading.py](../halo/data/sources/loading.py) (L88-96), [preparation.py](../halo/data/preprocessed/preparation.py) (L121-183)
- **Reference rows:** All 12 `*-tokenization-cpu16` and `*-data-processing-cpu16` rows (16 pinned CPUs, no GPU required; exact `batch_digests` over `input_ids` and `seq_lengths`).
- **Bottlenecks & plan:**
  1. Replace unbatched per-row `coordinated_map` (`100,000` single-string Python tokenizer calls + `[1] * len(ids)` + `int64` Arrow + 2nd full `coordinated_filter` pass) with a 16-worker `fork` pool (`TOKENIZERS_PARALLELISM=false`, `RAYON_NUM_THREADS=1` per worker) calling `backend_tokenizer.encode_batch_fast` (verified by a tiny equivalence probe against `tokenizer(...)`), inline rejection filtering, and `int32` Arrow output (explicitly bit-exact under `scripts/benchmarks/reference/preparation.py`). Omit `attention_mask` when packing if CPU tests allow.
  2. Skip 10-25 MB `tokenizer.json` JSON parse/re-serialize in `map_cache_key.py` during throwaway `scratch_dataset_maps` runs (saves ~0.4-1.0s per map).
  3. Replace TRL's pure-Python Arrow-to-Python-to-Arrow `_pack_bfd` with a vectorized NumPy/PyArrow exact BFD packer matching TRL 1.14.2's 1,000-row batch boundaries, descending sort/tie-breaks, and overflow modes bit-for-bit.
  4. Use multi-threaded `pyarrow.parquet.read_table(..., use_threads=True)` for local `.parquet` inputs and keep the `int32` table in memory between tokenize and pack so disk is written once (~400 MB instead of ~4.4 GB).

### T1.2 Fused SFT Logits Metrics Skipping `-100` (`sft-step-time`, 5+ tracks) **[sensitive: `halo/trainers/**`]**
- **Paths:** [sft.py](../halo/trainers/sft.py) (L72-92)
- **Bottleneck:** Most reference SFT configs run with `fused_linear_cross_entropy: false` and `train_on_completions_only: true` (50-85% `-100` labels). Every micro-batch, `_record_loss_metrics` runs `shift_logits.argmax(-1)` plus TRL's eager `entropy_from_logits(shift_logits)` over all `[B, S-1, V]` tokens (`V = 128k-262k`), allocating a 2-16+ GiB FP32 logits temporary at peak forward memory before masking `-100`.
- **Plan:** Replace with a single `@torch.no_grad()` Triton kernel over `(shift_logits, shift_labels)` that early-exits on `label == -100` and computes both `argmax == label` and exact online-logsumexp entropy in one HBM pass with zero FP32 `[B, S, V]` allocation. Pre-warm before step 1. Zero impact on `loss` or gradients.

### T1.3 Fused Multi-Tensor Triton FP32 AdamW + SM90/SM120 Multi-Tensor Launch (`sft-step-time`)
- **Paths (non-sensitive):** [adamw_bf16.py](../halo/optimizers/adamw_bf16.py) (L61, L482-503)
- **Bottleneck:** Both `mistral-small-4-sft-ep8` (119B) and `qwen3.5-35b-a3b-sft-ep8` (35B) set `fp32_router: true`, `fp32_experts: true`, and `fp32_non_ep_params: true`, sending 100% of parameters into an unfused per-parameter Python loop launching 9-11 eager CUDA kernels per tensor (~5-6x HBM traffic). In addition, `_MULTI_TENSOR_LAUNCH_CAPABILITIES` restricts BF16 multi-tensor launches to Blackwell `(10, 0)` / `(10, 3)`, excluding Hopper H100/H200 and RTX 6000 PRO.
- **Plan:** Add a fused multi-tensor Triton FP32 AdamW kernel reusing `_launch_tables`, `_program_blocks`, `HAS_GRAD_SCALE`, and `HAS_SKIP` (preserving float64-derived `1 - beta` and select-based non-finite skip). Benchmark and enable multi-tensor launch on SM90/SM120.

### T1.4 EP MoE Core: Wire-Pad Fusion, Host Capacity Reduce, Single-Group Expert Grad Fold & Metric Coalescing **[sensitive: `halo/distributed/**`, `halo/kernels/moe_permute.py`, `halo/trainers/**`]**
- **Paths:** [backends.py](../halo/distributed/expert_parallel/deepep/backends.py) (L309-409), [dispatcher.py](../halo/distributed/expert_parallel/deepep/dispatcher.py) (L54-97), [moe_permute.py](../halo/kernels/moe_permute.py) (L29-190), [grad_sync.py](../halo/trainers/parallelism/grad_sync.py) (L178-185), [grad_clipping.py](../halo/trainers/parallelism/grad_clipping.py) (L165-199), [efficiency.py](../halo/callbacks/efficiency.py) (L276-298), [moe_metrics.py](../halo/callbacks/moe_metrics.py) (L354-380)
- **Plan:**
  1. Fuse `_ElasticBackend._pad` (4x/layer on `hidden_dim % 256 != 0` MoEs: `gpt-oss`, `gemma4`, `nemotron`) into `_gather_reduce_kernel`, and make `MoEGatherPermute` stride-aware with `int32` indices (removing `.contiguous()` copies).
  2. Move `_resolve_capacity` (reducing a host-known Python `int`) off CUDA NCCL onto a lightweight host/Gloo reduction to remove a mid-forward GPU stall.
  3. On single-group EP8, fold power-of-2 `1 / expert_divisor` into `grad_clipping` + `AdamWBF16`'s `defer_grad_scale` (or `_foreach_mul_`) to avoid tens of GB of `grad.div_` HBM traffic.
  4. Coalesce per-step scalar all-reduces/syncs across `EfficiencyCallback`, `MoEMetricsCallback`, and `WorldMetrics` under `logging_steps: 1`.

### T1.5 Non-SFT `other` Tracks: `chunked_head_logprobs` & Offline GRPO `_packed_logps` **[sensitive: `halo/trainers/**`]**
- **Paths:** [dpo.py](../halo/trainers/preference/dpo.py) (L103-107), [smpo.py](../halo/trainers/preference/smpo.py) (L125-126), [logprob_scoring.py](../halo/trainers/grpo/logprob_scoring.py) (L351-470), [head_logprobs.py](../halo/kernels/head_logprobs.py)
- **Plan:** Wire existing `chunked_head_logprobs` into DPO/SMPO/KTO (eliminates 16-32 GiB logits plane, e.g. Gemma 4 DPO's 262.7 GiB peak) and enable existing `_packed_logps` on Offline GRPO where varlen segment markers are supported (collapsing 8 sequential batch-1 forwards into 1 packed forward for a 2-4x gain).

---

## 4. Tier 2: Track-Specific Targets

### `opt-nemotron` (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`)
1. **Fused Triton Mamba-2 SSD (`chunk_scan_combined`) with native `seq_idx` resets (non-sensitive):** [nemotron_h.py](../halo/models/families/nemotron_h.py) (L70-203) spends **58.0% of total step time** in eager pure-FP32 PyTorch `_grouped_chunk_scan` (~69 TFLOP/s CUDA cores vs 1,400 TFLOP/s BF16 tensor cores, plus ~5.23 GiB/layer intermediates). Keeping `in_proj`/`out_proj` separate preserves PEFT LoRA while delivering a potential **2-3x end-to-end SFT speedup**.
2. **Fused Triton `NemotronHRMSNormGated` + fused `relu2` expert activation:** [family_specs.py](../halo/model_loading/liger/family_specs.py) (L184-196, non-sensitive) and [nemotron_h.py](../halo/distributed/expert_parallel/families/nemotron_h.py) (L45-52) **[sensitive]**.

### `opt-gemma` (`google/gemma-4-26B-A4B-it`)
1. **Eliminate `O(S^2)` dense boolean masks + per-row FlexAttention loop + host `.item()` syncs (non-sensitive):** [sdpa_flex_sliding.py](../halo/models/attention/sdpa_flex_sliding.py) (L81-275). Build `BlockMask` and `cu_seqlens` directly from `position_ids` in `O(S)` (saving 2 GiB of dense masks at 32k), batch `_compiled_flex` across `B` in one call, and add a tiled Triton GQA `head_dim=512` kernel exploiting `attention_k_eq_v=True` (eliminating 8x KV `repeat_interleave` and fp32 `[B, 16, S, S]` score materialization).
2. **Enable 262k-vocab FLCE on `Gemma4ForConditionalGeneration` (non-sensitive):** [dispatch.py](../halo/model_loading/liger/dispatch.py) (L286-298), [cross_entropy.py](../halo/model_loading/liger/cross_entropy.py) (L238-268) — route through `fused_head_ce_sum` (already supports `softcap`) to drop 16 GiB bf16 + 32 GiB fp32 logits at 32k.
3. **Side-stream overlap for dense `Gemma4TextMLP` beside `EPGemma4MoELayer`:** [gemma4.py](../halo/distributed/expert_parallel/families/gemma4.py) (L12-39) **[sensitive]**.

### `opt-inkling` (`thinkingmachines/Inkling-2-Small` / `Inkling-2-Mini`)
1. **Fused Triton `BlockAttentionResidual` / `MessageAttentionResidual` (non-sensitive):** [inkling2.py](../halo/models/families/inkling2.py) (L48-91, L238-274) allocates an **8.02 GiB** fp32 tensor and takes **14.6 ms/call** across 96 calls/pass; fuse RMSNorm + attention over `<=8` blocks directly in bf16/fp32 registers (plus fuse `DynamicShortConvolution` and map `Inkling2UnweightedRMSNorm` to `F.rms_norm(..., weight=None)`).
2. **Fused Triton `GluCombine.softcapped_silu`:** [fused_glu.py](../halo/kernels/fused_glu.py) (L119-206) & [inkling2.py](../halo/distributed/expert_parallel/families/inkling2.py) (L40-44) **[sensitive]** — eliminates the eager fp32 GLU intermediates causing OOMs on Inkling-2-Mini.
3. **Avoid 3x/layer 7.6 GiB `FrozenExpertBank` bf16 materialization (non-sensitive):** [frozen_bank.py](../halo/kernels/lowp/frozen_bank.py) (L71-156), [dequant_triton.py](../halo/kernels/lowp/dequant_triton.py) (L32-96) — fuse dequant+transpose / skip zero-token experts or move to fused W4A16/W8A16 grouped GEMM.

### `opt-gpt-oss` (`openai/gpt-oss-20b`)
1. **Pack `gate_up_proj` into 2 grouped GEMMs instead of 3** (de-interleave once at load into contiguous `[gate | up]`, reuse `GluCombine.gptoss.packed()`): [gpt_oss.py](../halo/distributed/expert_parallel/families/gpt_oss.py) (L30-49, L139-151) **[sensitive]**.
2. **Replace `MoEExpertBiasGather` dense `[E, N_sorted]` one-hot GEMM** (96.9% zeros at EP1, 3x/layer) with bias fused into `GluCombine` + segmented Triton reduction over `offs`: [moe_permute.py](../halo/kernels/moe_permute.py) (L192-209) **[sensitive]**.
3. **`weight-sync` (`gpt-oss-20b-weight-sync-ep2`, ~1.8-3x speedup) **[sensitive: `halo/weight_sync/**`, `halo/runtime/**`, `halo/trainers/**`]**:**
   - Replace 64 MiB zero-fill SUM-reduce in [collectives.py](../halo/runtime/collectives.py) (L196-230) with direct `dist.broadcast` for `ep_size == 2` (halves NVLink bytes).
   - Pass `owned=True` for freshly gathered/materialized bf16 tensors in [weight_push.py](../halo/trainers/grpo/rollout/weight_push.py) (L473-481) (eliminates 41.8 GB redundant GPU copy).
   - Run `interleave_gate_up` locally on the gather side stream before gather (halves EP collectives for gate/up).
   - Remove per-chunk `complete_snapshots()` GPU sync stall on chunks `1..N`, use 2 GiB chunks to engage double-buffered `broadcast_packed`, reuse a 2-slot send buffer ring, and use a persistent HTTP `Session` for `retry=False`.

### `opt-mistral` (`mistralai/Mistral-Small-4-119B-2603`)
1. **Fused multi-tensor Triton FP32 AdamW (T1.3)** — hits 100% of 119B params in `mistral-small-4-sft-ep8`.
2. **Flip `mistral4` to `rms_norm_kernel="native"` (non-sensitive):** [family_specs.py](../halo/model_loading/liger/family_specs.py) (L123-131).
3. **Eliminate double routing (`_linear_router_logits`) + fuse `_group_limited_topk`:** [mistral4.py](../halo/distributed/expert_parallel/families/mistral4.py) (L11-17), [shared_experts_layer.py](../halo/distributed/expert_parallel/moe_layer/shared_experts_layer.py) (L118-139) **[sensitive]**.
4. **Fused Triton MLA interleaved YaRN RoPE + Llama-4 log query scale** + composite-wrapper FLCE for `Mistral3ForConditionalGeneration` (131k vocab) + `text_only_layout`.

### `opt-hf` (`Qwen3-4B`, `Qwen3-8B`, `Qwen3.5-35B-A3B`, `Qwen3.5-9B`, & HF Abstractions)
1. **Fused multi-tensor Triton FP32 AdamW (T1.3)** — hits 100% of `qwen3.5-35b-a3b-sft-ep8`.
2. **Dense `qwen3` `rms_norm_kernel="native"` + remove Liger FLCE per-forward `.item()` host sync (non-sensitive):** [family_specs.py](../halo/model_loading/liger/family_specs.py) (L237-246), [cross_entropy.py](../halo/model_loading/liger/cross_entropy.py) (L33-93), [throughput-benchmarks.md](../agent-docs/optimization/throughput-benchmarks.md) (L17).
3. **Qwen3.5 fixes:** Default `HALO_FLA_L2NORM_FIXED_NB=1` and extend constant-`NB` patching to `FusedRMSNormGated` ([fla_launch.py](../halo/kernels/fla_launch.py) L44-84, non-sensitive); fuse partial-RoPE + output sigmoid gate; switch `QWEN3` from `SEPARATE_GLU` to `FUSED_SPLIT_PER_EXPERT` (3-to-2 GEMMs) and default `HALO_EP_SHARED_OVERLAP=1` for `ep_size > 1` **[sensitive]**.
4. **Qwen3.5-9B TP:** Vocab-parallel fused CE under TP + head-sharded GDN TP (removing 5 all-gathers/layer from HF's `colwise_gather_output`).

### `opt-meta` (`meta-models/Muse-Glimmer-30B` / `Muse-Spark-Open`)
- Add clean Halo model registration following [adding-a-model.md](../agent-docs/models/adding-a-model.md) (model config/modeling if absent in Transformers 5.24, `registration.py`, `model_preparation.py`, `LigerFamilySpec`, attention predicates/patches, tests, and a reproducible single-node benchmark).
- **Single-node target:** **Muse Glimmer 30B** (dense multimodal, ~60 GB bf16, fits 8x B300/H200 FSDP2 ZeRO-2 + `AdamWBF16`) with `rms_norm_kernel="native"`, composite-wrapper FLCE, FA4 varlen across text+vision, and `fsdp_defer_grad_sync: true`.

---

## 5. Execution Order on the Next Device

1. **Quick cross-track validation:** Build & benchmark **T1.1 (`tokenization` + `data-processing`)** on any 16-CPU container (validates across all 6 supported `opt-*` tracks with zero GPU cost).
2. **Cross-track GPU baseline multipliers:** Implement & verify **T1.3 (Triton FP32 AdamW)** and **T1.2 (fused SFT logits metrics, after sensitive-path review)** + `rms_norm_kernel="native"` for `mistral4` / dense `qwen3`.
3. **High-leverage track winners:** Prioritize **Nemotron Mamba-2 Triton SSD**, **Gemma 4 `sdpa_flex_sliding` + 262k FLCE**, **Inkling 2 `BlockAttentionResidual` + `softcapped_silu`**, **GPT-OSS 2-GEMM + `weight-sync`**, and **Meta Muse Glimmer 30B** support.
4. **Before Dec 10, 11:59 PM CET cutoff:** Run `bash competition/setup.sh` (without `--no-fork`) to create `solumos/halo`, verify every track branch with `compare.py run` + `compare.py report`, set `final_review: true` + `writeup`, and push each track branch to `public`.
