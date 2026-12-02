#!/usr/bin/env python3
"""Research -> implement -> measure -> assess -> iterate runner for Halo Competition worktrees.

Runs on the local host using Python 3.12 stdlib only. Pushes the active worktree branch to
``origin``, syncs a remote RunPod GPU/CPU container (or prepares an HF Jobs submission) to the
exact ``HEAD`` commit, runs progressive Gate A / B / C checks, and logs structured results to
``experiments.jsonl``.

Configuration lives outside the repo in ``~/.config/halo-loop.env`` (or env vars / CLI flags)
so hostnames, ports, and secrets are never committed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

_CONFIG_PATH = Path.home() / ".config" / "halo-loop.env"
_DEFAULT_LEDGER = Path(__file__).resolve().parent / "experiments.jsonl"
_BENCH_RESULT_PREFIX = "BENCH_RESULT "
_DEFAULT_REPO_DIR = "/workspace/halo-private"
_DEFAULT_SCRATCH = "/workspace/scratch"
_DEFAULT_UPSTREAM = "https://github.com/whitecircle/halo.git"


def _load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _cfg(key: str, default: str = "") -> str:
    if key in os.environ and os.environ[key]:
        return os.environ[key]
    return _load_env_file(_CONFIG_PATH).get(key, default)


def _git(*args: str, cwd: Path | None = None) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def _repo_context() -> dict[str, str]:
    root = Path(_git("rev-parse", "--show-toplevel"))
    branch = _git("rev-parse", "--abbrev-ref", "HEAD", cwd=root)
    sha = _git("rev-parse", "HEAD", cwd=root)
    short_sha = _git("rev-parse", "--short=8", "HEAD", cwd=root)
    origin = _git("remote", "get-url", "origin", cwd=root)
    dirty = bool(_git("status", "--porcelain", cwd=root))
    manifest = root / "competition" / "submission.yaml"
    base_commit = ""
    if manifest.is_file():
        match = re.search(r'^base_commit:\s*"([0-9a-f]{40})"', manifest.read_text(encoding="utf-8"), re.M)
        if match:
            base_commit = match.group(1)
    return {
        "root": str(root),
        "branch": branch,
        "sha": sha,
        "short_sha": short_sha,
        "origin": origin,
        "dirty": "1" if dirty else "",
        "base_commit": base_commit,
    }


def _changed_python_files(root: Path, base_commit: str) -> list[str]:
    if not base_commit:
        return []
    out = _git("diff", "--name-only", "--diff-filter=ACMR", f"{base_commit}..HEAD", cwd=root)
    return [line for line in out.splitlines() if line.endswith(".py") and not line.startswith("competition/")]


def _ssh_base_cmd(ssh_target: str, port: str, key: str) -> list[str]:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"]
    if port:
        cmd.extend(["-p", port])
    if key:
        cmd.extend(["-i", os.path.expanduser(key)])
    cmd.append(ssh_target)
    return cmd


def _run_remote(
    ssh_target: str,
    port: str,
    key: str,
    script: str,
    *,
    capture: bool = False,
) -> tuple[int, str]:
    cmd = _ssh_base_cmd(ssh_target, port, key) + ["bash -lc " + shlex.quote(script)]
    if not capture:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)
        return proc.wait(), "".join(lines)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return res.returncode, res.stdout + res.stderr


def _run_local(script: str, cwd: Path) -> tuple[int, str]:
    proc = subprocess.Popen(
        ["bash", "-lc", script],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    return proc.wait(), "".join(lines)


def _sync_remote_prefix(repo_dir: str, scratch: str, branch: str, sha: str) -> str:
    return "\n".join(
        [
            "set -euo pipefail",
            f"REPO={shlex.quote(repo_dir)}",
            f"SCRATCH={shlex.quote(scratch)}",
            'mkdir -p "$SCRATCH/hf/datasets" "$SCRATCH/tmp"',
            'export HF_HOME="$SCRATCH/hf"',
            'export HF_DATASETS_CACHE="$SCRATCH/hf/datasets"',
            'export TMPDIR="$SCRATCH/tmp"',
            'export HALO_DATA_ROOT="$SCRATCH"',
            'export HALO_SCRATCH="$SCRATCH"',
            'export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"',
            'cd "$REPO"',
            f"git fetch origin {shlex.quote(branch)} --quiet",
            f"git checkout --detach {shlex.quote(sha)} --quiet",
        ]
    )


def _push_if_needed(ctx: dict[str, str], *, no_push: bool, local: bool) -> None:
    if local or no_push:
        return
    if ctx["dirty"]:
        raise SystemExit(
            "Working tree has uncommitted changes. Commit first so the exact SHA is reproducible "
            "(or pass --local / --no-push)."
        )
    print(f"[loop] Pushing {ctx['branch']} ({ctx['short_sha']}) to origin...", flush=True)
    subprocess.run(["git", "push", "origin", ctx["branch"]], cwd=ctx["root"], check=True)


def _extract_bench_results(output: str) -> list[dict]:
    parsed: list[dict] = []
    for line in output.splitlines():
        if line.startswith(_BENCH_RESULT_PREFIX):
            payload = line[len(_BENCH_RESULT_PREFIX) :].strip()
            try:
                parsed.append(json.loads(payload))
            except json.JSONDecodeError:
                pass
    return parsed


def _append_ledger(ledger: Path, record: dict) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def _resolve_ssh(args: argparse.Namespace) -> tuple[str, str, str, str, str]:
    ssh_target = args.ssh or _cfg("RUNPOD_SSH")
    port = args.port or _cfg("RUNPOD_SSH_PORT")
    key = args.key or _cfg("RUNPOD_SSH_KEY")
    repo_dir = args.repo_dir or _cfg("RUNPOD_REPO_DIR", _DEFAULT_REPO_DIR)
    scratch = args.scratch or _cfg("RUNPOD_SCRATCH", _DEFAULT_SCRATCH)
    return ssh_target, port, key, repo_dir, scratch


def cmd_config(args: argparse.Namespace) -> int:
    ctx = _repo_context()
    ssh_target, port, key, repo_dir, scratch = _resolve_ssh(args)
    print(f"config_file:  {_CONFIG_PATH} ({'exists' if _CONFIG_PATH.is_file() else 'not created yet'})")
    print(f"worktree:     {ctx['root']}")
    print(f"branch:       {ctx['branch']} @ {ctx['short_sha']} ({'dirty' if ctx['dirty'] else 'clean'})")
    print(f"base_commit:  {ctx['base_commit'] or '(unset)'}")
    print(f"RUNPOD_SSH:   {ssh_target or '(unset)'}" + (f" (port {port})" if port else ""))
    print(f"RUNPOD_REPO:  {repo_dir}")
    print(f"RUNPOD_SCRATCH: {scratch}")
    print(f"HF_BUCKET:    {_cfg('HF_BUCKET') or '(unset)'}")
    print(f"ledger:       {args.ledger}")
    if args.check_ssh:
        if not ssh_target:
            print("ERROR: RUNPOD_SSH not set.", file=sys.stderr)
            return 1
        rc, out = _run_remote(
            ssh_target,
            port,
            key,
            "hostname && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'no GPU'",
            capture=True,
        )
        print(out.strip())
        return rc
    return 0


def cmd_bootstrap_pod(args: argparse.Namespace) -> int:
    ctx = _repo_context()
    ssh_target, port, key, repo_dir, scratch = _resolve_ssh(args)
    if not ssh_target:
        raise SystemExit("Set --ssh or RUNPOD_SSH in ~/.config/halo-loop.env first.")
    script = "\n".join(
        [
            "set -euo pipefail",
            f"REPO={shlex.quote(repo_dir)}",
            f"SCRATCH={shlex.quote(scratch)}",
            f"ORIGIN={shlex.quote(ctx['origin'])}",
            f"UPSTREAM={shlex.quote(_DEFAULT_UPSTREAM)}",
            'echo "=== Host & GPU ==="',
            "hostname && nproc && free -h",
            "nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv || echo 'No GPU detected'",
            'echo "=== Disk ==="',
            "df -h / /workspace 2>/dev/null || df -h /",
            'mkdir -p "$SCRATCH/hf/datasets" "$SCRATCH/tmp"',
            'if [ ! -d "$REPO/.git" ]; then',
            '  if ! git clone "$ORIGIN" "$REPO"; then',
            '    echo "ERROR: git clone failed (halo-private is private). Authenticate GitHub on the pod first (e.g. gh auth login && gh auth setup-git, or SSH key) and re-run bootstrap-pod." >&2',
            "    exit 1",
            "  fi",
            "fi",
            'cd "$REPO"',
            'git remote get-url halo >/dev/null 2>&1 || git remote add halo "$UPSTREAM"',
            "git fetch origin --prune",
            "git fetch halo competition",
            'echo "=== Python / Halo import check ==="',
            'PYTHONPATH="$REPO" python -c "import torch, triton, halo; '
            "print('torch', torch.__version__, 'triton', triton.__version__, "
            "'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())\"",
            'echo "Bootstrap OK: $REPO (scratch: $SCRATCH)"',
        ]
    )
    rc, _ = _run_remote(ssh_target, port, key, script)
    return rc


def cmd_gate_a(args: argparse.Namespace) -> int:
    ctx = _repo_context()
    _push_if_needed(ctx, no_push=args.no_push, local=args.local)
    changed_py = _changed_python_files(Path(ctx["root"]), ctx["base_commit"])

    checks: list[str] = []
    if changed_py:
        quoted = " ".join(shlex.quote(p) for p in changed_py)
        checks.append(f'echo "=== [Gate A] ruff check ({len(changed_py)} files) ==="')
        checks.append(f"ruff check {quoted}")
    else:
        checks.append('echo "=== [Gate A] ruff check (no changed halo/test .py files) ==="')

    if not args.skip_conventions:
        checks.append('echo "=== [Gate A] pytest tests/cpu/conventions ==="')
        checks.append("pytest -m cpu tests/cpu/conventions -q")

    if args.tests:
        quoted_tests = " ".join(shlex.quote(t) for t in args.tests)
        checks.append(f'echo "=== [Gate A] pytest {quoted_tests} ==="')
        checks.append(f"pytest -m cpu {quoted_tests} -v")

    t0 = time.monotonic()
    if args.local:
        script = "set -euo pipefail\n" + "\n".join(checks)
        rc, out = _run_local(script, Path(ctx["root"]))
        target_label = "local"
    else:
        ssh_target, port, key, repo_dir, scratch = _resolve_ssh(args)
        if not ssh_target:
            raise SystemExit("Set --ssh or RUNPOD_SSH in ~/.config/halo-loop.env (or pass --local).")
        script = _sync_remote_prefix(repo_dir, scratch, ctx["branch"], ctx["sha"]) + "\n" + "\n".join(checks)
        rc, out = _run_remote(ssh_target, port, key, script)
        target_label = ssh_target

    elapsed = round(time.monotonic() - t0, 2)
    record = {
        "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "branch": ctx["branch"],
        "sha": ctx["short_sha"],
        "base_commit": ctx["base_commit"][:8],
        "gate": "A",
        "target": target_label,
        "tests": args.tests or [],
        "status": "pass" if rc == 0 else "fail",
        "seconds": elapsed,
        "notes": args.notes or "",
    }
    _append_ledger(args.ledger, record)
    print(f"[loop] Gate A {'PASS' if rc == 0 else 'FAIL'} in {elapsed}s (logged to {args.ledger})")
    return rc


def cmd_gate_b(args: argparse.Namespace) -> int:
    ctx = _repo_context()
    _push_if_needed(ctx, no_push=args.no_push, local=args.local)

    if args.tier1_bench:
        target_q = shlex.quote(args.tier1_bench)
        body = (
            f"if [ -f competition/loop/bench_tier1.py ]; then "
            f"python competition/loop/bench_tier1.py --target {target_q}; "
            f"else git fetch origin work --quiet && "
            f"git show origin/work:competition/loop/bench_tier1.py | python - --target {target_q}; fi"
        )
        label = f"bench:{args.tier1_bench}"
    elif args.gpu_test:
        if args.nproc > 1:
            body = f"torchrun --nproc_per_node={args.nproc} {shlex.quote(args.gpu_test)}"
        else:
            body = f"python {shlex.quote(args.gpu_test)}"
        label = f"gpu_test:{args.gpu_test}"
    elif args.measure_row:
        point_arg = f" --point {shlex.quote(args.point)}" if args.point else ""
        body = f"python scripts/benchmarks/reference/compare.py measure {shlex.quote(args.measure_row)}{point_arg}"
        label = f"measure:{args.measure_row}" + (f"@{args.point}" if args.point else "")
    elif args.cmd:
        body = args.cmd
        label = "cmd"
    else:
        raise SystemExit("Pass one of --tier1-bench, --gpu-test, --measure-row, or --cmd.")

    t0 = time.monotonic()
    if args.local:
        script = f"set -euo pipefail\n{body}"
        rc, out = _run_local(script, Path(ctx["root"]))
        target_label = "local"
    else:
        ssh_target, port, key, repo_dir, scratch = _resolve_ssh(args)
        if not ssh_target:
            raise SystemExit("Set --ssh or RUNPOD_SSH in ~/.config/halo-loop.env (or pass --local).")
        env_prefix = ""
        if args.env:
            env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in (item.split("=", 1) for item in args.env)) + " "
        script = (
            _sync_remote_prefix(repo_dir, scratch, ctx["branch"], ctx["sha"])
            + "\n"
            + 'GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 || echo unknown)\n'
            + 'echo "[loop] Running on $GPU_NAME ('
            + label
            + ')"\n'
            + env_prefix
            + body
        )
        rc, out = _run_remote(ssh_target, port, key, script)
        target_label = ssh_target

    elapsed = round(time.monotonic() - t0, 2)
    bench_results = _extract_bench_results(out)
    record = {
        "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "branch": ctx["branch"],
        "sha": ctx["short_sha"],
        "base_commit": ctx["base_commit"][:8],
        "gate": "B",
        "target": target_label,
        "workload": label,
        "status": "pass" if rc == 0 else "fail",
        "seconds": elapsed,
        "bench_results": bench_results,
        "notes": args.notes or "",
    }
    _append_ledger(args.ledger, record)
    print(f"[loop] Gate B {'PASS' if rc == 0 else 'FAIL'} in {elapsed}s (logged to {args.ledger})")
    return rc


def cmd_gate_c(args: argparse.Namespace) -> int:
    ctx = _repo_context()
    if not ctx["base_commit"]:
        raise SystemExit("competition/submission.yaml is missing a 40-char base_commit.")
    _push_if_needed(ctx, no_push=args.no_push, local=False)

    if args.hf_flavor:
        bucket = args.hf_bucket or _cfg("HF_BUCKET")
        if not bucket:
            raise SystemExit("Pass --hf-bucket <user/bucket> or set HF_BUCKET in ~/.config/halo-loop.env.")
        image = (
            "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
            if "rtx" in args.hf_flavor or "b200" in args.hf_flavor
            else "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
        )
        # Clone our private branch inside the HF Job so it tests our code, never the image's baked Halo 1.3.0.
        inner = (
            "set -euo pipefail; "
            "mkdir -p /outputs/hf/datasets /outputs/tmp /tmp/halo-work; "
            'git clone "https://x-access-token:${GH_TOKEN}@github.com/solumos/halo-private.git" /tmp/halo-work; '
            f"cd /tmp/halo-work && git checkout --detach {ctx['sha']}; "
            f"export PYTHONPATH=/tmp/halo-work HALO_SCRATCH=/outputs HALO_DATA_ROOT=/outputs "
            "HF_HOME=/outputs/hf HF_DATASETS_CACHE=/outputs/hf/datasets TMPDIR=/outputs/tmp; "
            f"python scripts/benchmarks/reference/compare.py run {shlex.quote(args.row)} --base {ctx['base_commit']} "
            f"--root /outputs/ref-{ctx['short_sha']}; "
            f"python scripts/benchmarks/reference/compare.py report /outputs/ref-{ctx['short_sha']}/results/{shlex.quote(args.row)}"
        )
        hf_cmd = [
            "hf",
            "jobs",
            "run",
            "--detach" if args.submit else "--dry-run",
            "--name",
            f"halo-{args.row[:32]}-{ctx['short_sha']}",
            "--flavor",
            args.hf_flavor,
            "--timeout",
            args.timeout,
            "--secrets",
            "HF_TOKEN",
            "--secrets",
            "GH_TOKEN",
            "-e",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "-v",
            f"hf://buckets/{bucket}:/outputs",
            image,
            "--",
            "bash",
            "-lc",
            inner,
        ]
        print("[loop] HF Jobs command:\n  " + " ".join(shlex.quote(c) for c in hf_cmd))
        if not args.submit:
            print("[loop] Dry-run only. Re-run with --submit (with HF_TOKEN and GH_TOKEN exported) to launch.")
            return 0
        return subprocess.run(hf_cmd, check=False).returncode

    ssh_target, port, key, repo_dir, scratch = _resolve_ssh(args)
    if not ssh_target:
        raise SystemExit("Set --ssh / RUNPOD_SSH or pass --hf-flavor for Gate C.")

    root_dir = f"$SCRATCH/ref-{ctx['short_sha']}"
    env_prefix = ""
    if args.env:
        env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in (item.split("=", 1) for item in args.env)) + " "
    script = "\n".join(
        [
            _sync_remote_prefix(repo_dir, scratch, ctx["branch"], ctx["sha"]),
            f"REF_ROOT={root_dir}",
            f"{env_prefix}python scripts/benchmarks/reference/compare.py run {shlex.quote(args.row)} "
            f"--base {ctx['base_commit']} --root \"$REF_ROOT\"",
            f'python scripts/benchmarks/reference/compare.py report "$REF_ROOT/results/{args.row}"',
        ]
    )
    t0 = time.monotonic()
    rc, _ = _run_remote(ssh_target, port, key, script)
    elapsed = round(time.monotonic() - t0, 2)
    record = {
        "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "branch": ctx["branch"],
        "sha": ctx["short_sha"],
        "base_commit": ctx["base_commit"][:8],
        "gate": "C",
        "target": ssh_target,
        "workload": f"ref:{args.row}",
        "status": "pass" if rc == 0 else "fail",
        "seconds": elapsed,
        "notes": args.notes or "",
    }
    _append_ledger(args.ledger, record)
    print(f"[loop] Gate C {'PASS' if rc == 0 else 'FAIL'} in {elapsed}s (logged to {args.ledger})")
    return rc


def cmd_assess(args: argparse.Namespace) -> int:
    if args.record:
        ctx = _repo_context()
        entry = {
            "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "branch": ctx["branch"],
            "sha": ctx["short_sha"],
            "base_commit": ctx["base_commit"][:8],
            "gate": args.gate,
            "hardware": args.hardware,
            "workload": args.workload,
            "base_val": args.base_val,
            "change_val": args.change_val,
            "unit": args.unit,
            "speedup": args.speedup,
            "peak_gib": args.peak_gib,
            "equiv": args.equiv,
            "verdict": args.verdict,
            "notes": args.notes or "",
        }
        _append_ledger(args.ledger, entry)
        print(f"[loop] Recorded assessment ({args.verdict}) to {args.ledger}")
        return 0

    if not args.ledger.is_file():
        print(f"No experiments logged yet in {args.ledger}.")
        return 0

    rows = [json.loads(line) for line in args.ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.branch:
        rows = [r for r in rows if r.get("branch") == args.branch]
    if args.last:
        rows = rows[-args.last :]
    if not rows:
        print("No matching experiment records.")
        return 0

    print("| Time (UTC) | Branch | SHA | Gate | Workload | Status/Verdict | Metric / Notes |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        workload = r.get("workload") or ",".join(r.get("tests") or []) or "conventions"
        outcome = r.get("verdict") or r.get("status") or "-"
        summary_parts = []
        if r.get("speedup"):
            summary_parts.append(f"{r['speedup']}x")
        if r.get("base_val") and r.get("change_val"):
            summary_parts.append(f"{r['base_val']} -> {r['change_val']} {r.get('unit', '')}".strip())
        if r.get("bench_results"):
            for br in r["bench_results"]:
                if "name" in br and "speedup" in br:
                    summary_parts.append(f"{br['name']}: {br['speedup']:.2f}x")
        if r.get("notes"):
            summary_parts.append(r["notes"])
        print(
            f"| {r.get('ts', '')} | `{r.get('branch', '')}` | `{r.get('sha', '')}` | "
            f"{r.get('gate', '')} | {workload} | {outcome} | {'; '.join(summary_parts)} |"
        )
    return 0


def _add_remote_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ssh", default="", help="SSH target (overrides RUNPOD_SSH)")
    p.add_argument("--port", default="", help="SSH port (overrides RUNPOD_SSH_PORT)")
    p.add_argument("--key", default="", help="SSH key path (overrides RUNPOD_SSH_KEY)")
    p.add_argument("--repo-dir", default="", help=f"Remote repo dir (default: {_DEFAULT_REPO_DIR})")
    p.add_argument("--scratch", default="", help=f"Remote scratch dir (default: {_DEFAULT_SCRATCH})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Halo Competition research-implement-measure-assess loop runner.")
    parser.add_argument(
        "--ledger",
        type=Path,
        default=_DEFAULT_LEDGER,
        help=f"JSONL experiment ledger path (default: {_DEFAULT_LEDGER})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cfg = sub.add_parser("config", help="Show resolved runner config and optionally verify SSH")
    _add_remote_flags(p_cfg)
    p_cfg.add_argument("--check-ssh", action="store_true", help="Test SSH connectivity and query remote GPUs")
    p_cfg.set_defaults(func=cmd_config)

    p_boot = sub.add_parser("bootstrap-pod", help="One-time setup on a fresh RunPod Halo container")
    _add_remote_flags(p_boot)
    p_boot.set_defaults(func=cmd_bootstrap_pod)

    p_a = sub.add_parser("gate-a", help="Tier 0: ruff + conventions + targeted CPU / TRITON_INTERPRET tests")
    _add_remote_flags(p_a)
    p_a.add_argument("--local", action="store_true", help="Run locally instead of over SSH")
    p_a.add_argument("--no-push", action="store_true", help="Skip git push before remote sync")
    p_a.add_argument("--skip-conventions", action="store_true", help="Skip tests/cpu/conventions")
    p_a.add_argument("--tests", nargs="*", help="Extra pytest paths to run under -m cpu")
    p_a.add_argument("--notes", default="", help="Optional ledger note")
    p_a.set_defaults(func=cmd_gate_a)

    p_b = sub.add_parser("gate-b", help="Tier 1: 1-2 GPU microbenchmarks, GPU tests, or single-point measure")
    _add_remote_flags(p_b)
    p_b.add_argument("--local", action="store_true", help="Run locally instead of over SSH")
    p_b.add_argument("--no-push", action="store_true", help="Skip git push before remote sync")
    p_b.add_argument("--tier1-bench", default="", help="Target for competition/loop/bench_tier1.py")
    p_b.add_argument("--gpu-test", default="", help="GPU test script under tests/gpu/")
    p_b.add_argument("--nproc", type=int, default=1, help="Process count for --gpu-test")
    p_b.add_argument("--measure-row", default="", help="Reference row for compare.py measure")
    p_b.add_argument("--point", default="", help="Optional <seq>x<batch> point for --measure-row")
    p_b.add_argument("--cmd", default="", help="Arbitrary remote command")
    p_b.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env vars for the run")
    p_b.add_argument("--notes", default="", help="Optional ledger note")
    p_b.set_defaults(func=cmd_gate_b)

    p_c = sub.add_parser("gate-c", help="Tier 2: full 8-GPU compare.py run + report (RunPod SSH or HF Jobs)")
    _add_remote_flags(p_c)
    p_c.add_argument("--row", required=True, help="Reference benchmark row ID")
    p_c.add_argument("--no-push", action="store_true", help="Skip git push before launch")
    p_c.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env vars for compare.py")
    p_c.add_argument("--hf-flavor", default="", help="Submit via HF Jobs (e.g. h200x8) instead of RunPod SSH")
    p_c.add_argument("--hf-bucket", default="", help="Private HF bucket (overrides HF_BUCKET)")
    p_c.add_argument("--timeout", default="2h", help="HF Jobs timeout (default: 2h)")
    p_c.add_argument("--submit", action="store_true", help="Actually submit HF Job (otherwise dry-run)")
    p_c.add_argument("--notes", default="", help="Optional ledger note")
    p_c.set_defaults(func=cmd_gate_c)

    p_assess = sub.add_parser("assess", help="View or append structured assessment records in experiments.jsonl")
    p_assess.add_argument("--record", action="store_true", help="Append a manual assessment record")
    p_assess.add_argument("--gate", default="B", choices=("A", "B", "C"))
    p_assess.add_argument("--hardware", default="")
    p_assess.add_argument("--workload", default="")
    p_assess.add_argument("--base-val", default="")
    p_assess.add_argument("--change-val", default="")
    p_assess.add_argument("--unit", default="ms")
    p_assess.add_argument("--speedup", default="")
    p_assess.add_argument("--peak-gib", default="")
    p_assess.add_argument("--equiv", default="pass", choices=("pass", "fail", "unchecked"))
    p_assess.add_argument("--verdict", default="iterate", choices=("keep", "iterate", "revert"))
    p_assess.add_argument("--notes", default="")
    p_assess.add_argument("--branch", default="", help="Filter summary table to one branch")
    p_assess.add_argument("--last", type=int, default=25, help="Show last N entries (default: 25)")
    p_assess.set_defaults(func=cmd_assess)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
