# Halo Competition Iteration Loop (`competition/loop/`)

Shared `research -> implement -> measure -> assess -> iterate` harness for the `work` branch and all `opt-*` worktrees.

> **Keep submission branches clean:** This folder lives on `work`. Every `opt-*` worktree can run it directly via `/home/ubuntu/halo-worktrees/work/competition/loop/runner.py` (or pull it temporarily on another host via `git checkout work -- competition/loop`) without committing it to any `opt-*` public submission branch.

---

## 1. One-Time Local Setup (Outside Git)

Store your RunPod SSH target and Hugging Face bucket in `~/.config/halo-loop.env` (outside the repo, so hostnames, ports, and secrets never enter git history):

```bash
cat > ~/.config/halo-loop.env <<'EOF'
RUNPOD_SSH=root@<pod-ip>
RUNPOD_SSH_PORT=<pod-port>
RUNPOD_SSH_KEY=~/.ssh/id_ed25519
RUNPOD_REPO_DIR=/workspace/halo-private
RUNPOD_SCRATCH=/workspace/scratch
HF_BUCKET=solumos/halo-runs
EOF
chmod 600 ~/.config/halo-loop.env
```

Recommended RunPod dev pod for Gate A + Gate B:
- **Image:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`1×` or `2× H100/H200` — prefer Hopper over RTX PRO 6000 because RTX PRO 6000 lacks FA4 and NVLink/DeepEP).
- **Network Volume:** 200–500 GB mounted at `/workspace/scratch` (persists `HF_HOME`, `HF_DATASETS_CACHE`, and benchmark outputs across pod restarts).

Bootstrap the pod once:

```bash
python3 /home/ubuntu/halo-worktrees/work/competition/loop/runner.py config --check-ssh
python3 /home/ubuntu/halo-worktrees/work/competition/loop/runner.py bootstrap-pod
```

---

## 2. The 5-Stage Loop

Run every command below **from inside the active worktree** (e.g. `/home/ubuntu/halo-worktrees/work` or `/home/ubuntu/halo-worktrees/opt-nemotron`). `runner.py` automatically detects the current worktree's branch, `HEAD` SHA, `base_commit`, and changed files.

### Stage 1 — Research (local, $0)
1. Read the owning `agent-docs/` page, reference row config (`scripts/benchmarks/reference/rows.yaml`), and target source files in full.
2. Check `.github/sensitive-paths` and get explicit approval before editing any listed file.
3. State the exact bottleneck, expected gain, and numerical equivalence invariant before editing.

### Stage 2 — Implement (local, $0)
1. Make one small, atomic, cherry-pickable commit with a failing-if-broken unit/interpreted test.
2. Push to `origin/<branch>` (also triggered automatically by `runner.py`).

### Stage 3 — Measure (progressive gates)

- **Gate A — Correctness & Conventions (CPU / `TRITON_INTERPRET=1`):**
  ```bash
  python3 /home/ubuntu/halo-worktrees/work/competition/loop/runner.py gate-a \
    --tests tests/cpu/optimizers/test_adamw_bf16_fused_launch.py
  ```
  Runs `ruff check` on changed `.py` files, `pytest -m cpu tests/cpu/conventions`, and targeted CPU tests (including offline PTX compilation and `TRITON_INTERPRET=1`).

- **Gate B — Kernel / Small-Scale GPU (`1×` or `2× H100/H200` RunPod pod):**
  ```bash
  # Tier 1 kernel microbenchmark (zero model download)
  python3 /home/ubuntu/halo-worktrees/work/competition/loop/runner.py gate-b --tier1-bench adamw-fp32

  # GPU test (2-GPU FSDP2 fused optimizer test)
  python3 /home/ubuntu/halo-worktrees/work/competition/loop/runner.py gate-b \
    --gpu-test tests/gpu/optimizers/test_adamw_bf16_fused.py --nproc 2

  # Fast single-point reference check
  python3 /home/ubuntu/halo-worktrees/work/competition/loop/runner.py gate-b \
    --measure-row qwen3-4b-sft-lora --point 4096x1
  ```

- **Gate C — Full 8× GPU Reference Benchmark (only after Gate A + Gate B are green):**
  ```bash
  # On an 8x H200 / B200 RunPod pod:
  python3 /home/ubuntu/halo-worktrees/work/competition/loop/runner.py gate-c \
    --ssh root@<8gpu-pod-ip> --port <port> --row qwen3.5-35b-a3b-sft-ep8

  # Or preview / submit on Hugging Face Jobs (clones our private commit SHA so it tests our code, not baked 1.3.0):
  python3 /home/ubuntu/halo-worktrees/work/competition/loop/runner.py gate-c \
    --hf-flavor h200x8 --row qwen3.5-35b-a3b-sft-ep8
  ```

### Stage 4 — Assess (`experiments.jsonl`)
Every Gate A/B/C run appends automatically to `competition/loop/experiments.jsonl`. View the table or log a manual keep/iterate/revert verdict:

```bash
python3 /home/ubuntu/halo-worktrees/work/competition/loop/runner.py assess --last 20

python3 /home/ubuntu/halo-worktrees/work/competition/loop/runner.py assess --record \
  --gate B --hardware H200 --workload adamw-fp32 \
  --base-val 4.82 --change-val 0.91 --unit ms --speedup 5.30 \
  --equiv pass --verdict keep --notes "Fused FP32 AdamW matches eager <=1e-7"
```

### Stage 5 — Iterate / Promote
- **Fail or regression at any point:** fix on the same branch and re-run Gate A -> B before touching 8× GPUs.
- **Verified win on `work`:** cherry-pick the clean feature commit (e.g. `git cherry-pick <sha>`) onto the target `opt-*` worktree(s) and run Gate C for that track's reference row.
