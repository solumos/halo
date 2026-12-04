"""Standalone Muse Spark Open reference-protocol benchmark driver (12-point SFT sweep on 8x B300).

Reuses scripts/benchmarks/reference/{compare,data,judging,launching,provenance,rows}.py verbatim so
scripts/benchmarks/reference/* stays byte-identical to base_commit while running the exact canonical
UltraChat data, interleaved base/head repeats, warm-up, OOM handling and correctness checks.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.reference.compare import (  # noqa: E402
    BASE_ENV,
    LAUNCH_TIMEOUT_S,
    MEASURE_RESULT,
    RESULT_PREFIX,
    launch_count,
    launch_plan,
)
from scripts.benchmarks.reference.judging import (  # noqa: E402
    MIN_REPEATS,
    SIDES,
    build_measurement,
    build_result_block,
    judge_point,
    judge_row,
    report_text,
    result_block_problems,
)
from scripts.benchmarks.reference.launching import (  # noqa: E402
    FAILED,
    FITS,
    TIMED_OUT,
    Job,
    launch,
    launch_overrides,
    log_tail,
    require_gpus,
    resolve_warm_up,
    search_max_batch,
)
from scripts.benchmarks.reference.provenance import (  # noqa: E402
    KIT_FILES,
    KIT_PATH,
    create_base_tree,
    ensure_git_trusts_checkout,
    file_sha256,
    head_state,
    kit_fingerprint,
    require_data,
    tree_changes,
    tree_file_digests,
)
from scripts.benchmarks.reference.rows import (  # noqa: E402
    ROOT_HELP,
    Point,
    load_rows,
    resolve_points,
    resolve_root,
    resolve_row_points,
    row_point_label,
    select_points,
)
from tests.common.equivalence.revisions import resolve_commit  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent
ROW_FILE = BENCH_DIR / "row.yaml"
DATA_BUILD_SCRIPT = BENCH_DIR / "build_data.py"
ROW_ID = "muse-spark-open-sft-lora-ep8"
SUBMISSION_YAML = REPO_ROOT / "competition" / "submission.yaml"
CUSTOM_KIT_FILES = (
    "scripts/benchmarks/muse_spark/row.yaml",
    "scripts/benchmarks/muse_spark/muse-spark-open-sft-lora-ep8.yaml",
    "scripts/benchmarks/muse_spark/build_data.py",
    "scripts/benchmarks/muse_spark/run_compare.py",
)


def load_muse_spark_row() -> dict:
    """Validate and return the Muse Spark benchmark row."""
    return load_rows(ROW_FILE, REPO_ROOT)[ROW_ID]


def resolve_default_base(given: str | None, environ: Mapping[str, str]) -> str:
    """Resolve the base commit from --base, $REF_BASE, or competition/submission.yaml."""
    requested = given or environ.get(BASE_ENV)
    if not requested and SUBMISSION_YAML.is_file():
        requested = (yaml.safe_load(SUBMISSION_YAML.read_text()) or {}).get("base_commit")
    if not requested:
        raise SystemExit(f"no base commit: pass --base <commit> or set {BASE_ENV}")
    return resolve_commit(REPO_ROOT, str(requested))


def _open_root(given: str | None) -> Path:
    root, source = resolve_root(given)
    root.mkdir(parents=True, exist_ok=True)
    print(f"[muse-bench] scratch root {root} (from {source})", flush=True)
    return root


def build_data(root: Path, row: Mapping, lengths: Sequence[int]) -> dict[str, str]:
    """Build canonical UltraChat rows under ``root`` with no GPU visible and verify their sha256s."""
    command = [
        sys.executable,
        str(DATA_BUILD_SCRIPT),
        f"--root={root}",
        *(f"--seq={n}" for n in lengths),
    ]
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    if code := subprocess.run(command, cwd=REPO_ROOT, env=environment, check=False).returncode:
        raise SystemExit(f"building the data of {row['id']} failed with exit status {code}; its output is above")
    return require_data(root, row, lengths)


def ensure_data(root: Path, row: Mapping, lengths: Sequence[int]) -> dict[str, str]:
    """Return verified canonical data sha256s, building missing lengths first."""
    try:
        return require_data(root, row, lengths)
    except FileNotFoundError:
        return build_data(root, row, lengths)


def _same_in_every_launch(recordings: Sequence[Mapping], key: str):
    values = {json.dumps(recording.get(key), sort_keys=True) for recording in recordings}
    if len(values) > 1:
        raise ValueError(f"the launches of one run report different {key}: {sorted(values)}")
    return json.loads(values.pop()) if values else None


def _base_tree_and_kit(base_commit: str, root: Path) -> tuple[Path, dict[str, dict[str, str | None]]]:
    """Export ``base_commit`` and verify every stock reference-kit file exists in it."""
    base_tree = create_base_tree(REPO_ROOT, base_commit, root / "trees" / base_commit)
    if missing := [path for path in KIT_FILES if (REPO_ROOT / path).is_file() and not (base_tree / path).is_file()]:
        raise SystemExit(
            f"the base commit {base_commit[:12]} lacks {', '.join(missing)}: the base commit must contain {KIT_PATH}"
        )
    return base_tree, kit_fingerprint(REPO_ROOT, base_tree, KIT_FILES)


def _plan_summary(row: Mapping, points: Sequence[Point], repeats: int) -> str:
    measured, probes = launch_count(points, repeats, row["max_batch_probe"])
    warm_ups = len(SIDES) * (len(points) if resolve_warm_up(row) == "point" else 1)
    probing = f", up to {probes} largest-batch probes" if probes else ""
    return (
        f"{measured} measured launches{probing} and {warm_ups} discarded warm-up launches, "
        f"each a model load and {row['steps']} steps"
    )


def _measure(job: Job, point: Point, side: str, repeat: int) -> dict | None:
    run_dir = job.out / point.key / f"{side}-{repeat + 1}"
    outcome, recording = launch(job, point, side, run_dir)
    if outcome == TIMED_OUT:
        raise RuntimeError(
            f"{run_dir}: the launch ran past {job.timeout:.0f} s and was stopped; raise --timeout or "
            f"look for a hang. Rerun the same command to resume:\n{log_tail(run_dir / 'launch.log')}"
        )
    if outcome == FAILED:
        raise RuntimeError(
            f"{run_dir}: the launch failed with no out-of-memory error. Fix it and rerun the same "
            f"command to resume:\n{log_tail(run_dir / 'launch.log')}"
        )
    return recording


def _resolve_max_batch(job: Job, point: Point, history: list[dict]) -> Point:
    probes = []

    def fits(batch: int) -> bool:
        probe = Point(point.seq, batch)
        run_dir = job.out / "max-batch" / probe.key
        outcome, _ = launch(replace(job, warm_up=""), probe, "base", run_dir)
        probes.append({"batch": batch, "outcome": outcome, "dir": str(run_dir)})
        return outcome == FITS

    tokens, start = job.row.get("max_batch_tokens"), job.row.get("min_batch", 1)
    limit = None if tokens is None else tokens // point.seq
    found = search_max_batch(fits, job.row["max_batch_probe"], limit, start)
    print(f"[muse-bench] {point.label}: the base fits batch {found or f'- (not even {start})'}", flush=True)
    history.append({"seq": point.seq, "found": found, "max_batch_tokens": tokens, "probes": probes})
    return Point(point.seq, max(found, start))


def _inputs_changed(
    root: Path,
    row: Mapping,
    lengths: Sequence[int],
    data_sha256: Mapping[str, str],
    base_tree: Path,
    exported: Mapping[str, str],
) -> list[str]:
    problems = [f"the base tree changed during the run: {change}" for change in tree_changes(base_tree, exported)]
    try:
        after = require_data(root, row, lengths)
    except (OSError, ValueError) as error:
        return [*problems, f"the row's data changed during the run: {error}"]
    if after != data_sha256:
        problems.append(f"the row's data changed during the run: sha256 {data_sha256} before, {after} after")
    return problems


def _print_result(result: Mapping) -> int:
    print(report_text(result))
    print()
    if problems := result_block_problems(result):
        print("No result block:\n" + "\n".join(f"- {problem}" for problem in problems))
        return 1
    print(build_result_block(result))
    return 0


def run(args) -> int:
    started = time.monotonic()
    if args.repeats < MIN_REPEATS:
        raise SystemExit(f"--repeats is at least {MIN_REPEATS}, got {args.repeats}")
    row = load_muse_spark_row()
    require_gpus(row)
    base_commit = resolve_default_base(args.base, os.environ)
    root = _open_root(args.root)
    out = Path(args.out).absolute() if args.out else root / "results" / row["id"]
    row_points = resolve_row_points(row)
    selected = select_points(row, args.points)
    print(
        f"[muse-bench] {row['id']}: {_plan_summary(row, selected, args.repeats)}. "
        "A launch an earlier run of the same base, head and kit finished is read back.",
        flush=True,
    )
    lengths = sorted({point.seq for point in selected})
    data_sha256 = ensure_data(root, row, lengths)
    base_tree, kit = _base_tree_and_kit(base_commit, root)
    custom_kit = {path: file_sha256(REPO_ROOT / path) for path in CUSTOM_KIT_FILES}
    exported = tree_file_digests(base_tree)
    head = head_state(REPO_ROOT, exclude=(root, out))
    template = (REPO_ROOT / row["config"]).read_text()
    job = Job(
        row=row,
        template=template,
        overrides=tuple(launch_overrides(row, yaml.safe_load(template))),
        trees={"base": base_tree, "head": REPO_ROOT},
        root=root,
        out=out,
        timeout=args.timeout,
        identity=json.dumps({"base": base_commit, "head": head, "kit": kit, "custom_kit": custom_kit}, sort_keys=True),
        repo=REPO_ROOT,
        head=head,
        model_dir=None,
        warm_up=resolve_warm_up(row),
    )
    max_batch: list[dict] = []
    resolved = resolve_points(selected, functools.partial(_resolve_max_batch, job, history=max_batch))
    points = list(dict.fromkeys(resolved.values()))
    launches: dict[tuple[str, str], list[dict | None]] = {}
    for point, side, repeat in launch_plan(points, args.repeats):
        launches.setdefault((point.key, side), []).append(_measure(job, point, side, repeat))
    judged = [
        judge_point(p, launches[p.key, "base"], launches[p.key, "head"], row["checks"], row["unit"]) for p in points
    ]
    verdict = judge_row(judged)
    changed = head_state(REPO_ROOT, exclude=(root, out)) != head
    inputs_changed = _inputs_changed(root, row, lengths, data_sha256, base_tree, exported)
    if changed or inputs_changed:
        failed = [*verdict["failed"], *(["the checkout changed during the run"] if changed else []), *inputs_changed]
        verdict = verdict | {"failed": failed, "pass": False}
    recordings = [recording for results in launches.values() for recording in results if recording is not None]
    world_size = _same_in_every_launch(recordings, "world_size")
    if world_size not in (None, row["nproc"]):
        raise ValueError(f"the launches ran on {world_size} ranks, the row on {row['nproc']}")
    data_parallel_size = _same_in_every_launch(recordings, "data_parallel_size")
    if data_parallel_size not in (None, row["dp"]):
        raise ValueError(f"the launches report {data_parallel_size} data-parallel ranks, the row has dp {row['dp']}")
    row_keys, selected_keys = [p.key for p in row_points], [p.key for p in selected]
    result = {
        "row": row["id"],
        "method": row["method"],
        "launcher": row["launcher"],
        "unit": row["unit"],
        "model": row["model"],
        "cpus_pinned": None,
        "warm_up": job.warm_up,
        "base_commit": base_commit,
        "head_commit": head["commit"],
        "head": head,
        "head_changed_during_run": changed,
        "config": row["config"],
        "kit": kit,
        "custom_kit": custom_kit,
        "kit_modified": any(sha["head"] != sha["base"] for sha in kit.values()),
        "gpu_name": _same_in_every_launch(recordings, "gpu_name"),
        "world_size": world_size,
        "versions": _same_in_every_launch(recordings, "versions"),
        "data_sha256": data_sha256,
        "repeats": args.repeats,
        "steps": row["steps"],
        "seed": yaml.safe_load(template).get("seed"),
        "points_complete": set(row_keys) == set(selected_keys),
        "points_missing": [key for key in row_keys if key not in selected_keys],
        "points_outside_row": [key for key in selected_keys if key not in row_keys],
        "row_points": [
            {"key": key, "measured": resolved[key].key, "label": row_point_label(point, resolved[key])}
            for key, point in zip(selected_keys, selected, strict=True)
        ],
        "max_batch": max_batch,
        "points": judged,
        "verdict": verdict,
        "wall_seconds": round(time.monotonic() - started, 1),
        "launch_seconds": round(sum(job.seconds), 1),
        "launches": len(job.seconds),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(report_text(result))
    if not result_block_problems(result):
        print()
        print(build_result_block(result))
    print(f"[muse-bench] wrote {out / 'result.json'}", flush=True)
    return 0 if result["verdict"]["pass"] else 1


def measure(args) -> int:
    """Measure one fixed point on the current checkout, writing measure.json and printing REFERENCE_RESULT."""
    row = load_muse_spark_row()
    if args.point is None or args.point == "all" or "," in args.point:
        lengths = sorted({point.seq for point in resolve_row_points(row)})
        raise SystemExit(f"{row['id']} needs one --point <seq>x<batch>, at one of its lengths {lengths}")
    try:
        (point,) = select_points(row, args.point)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if point.batch == "max":
        raise SystemExit(f"--point {args.point}: give a fixed batch")
    require_gpus(row)
    root = _open_root(args.root)
    out = Path(args.out).absolute() if args.out else root / "measure" / row["id"] / point.key
    (out / MEASURE_RESULT).unlink(missing_ok=True)
    data_sha256 = ensure_data(root, row, [point.seq])
    template = (REPO_ROOT / row["config"]).read_text()
    job = Job(
        row=row,
        template=template,
        overrides=tuple(launch_overrides(row, yaml.safe_load(template))),
        trees={"tree": REPO_ROOT},
        root=root,
        out=out,
        timeout=args.timeout,
        identity="measure",
        repo=REPO_ROOT,
        head=None,
        model_dir=None,
        resume=False,
    )
    log = out / "launch.log"
    print(f"[muse-bench] launch log {log}", flush=True)
    outcome, recording = launch(job, point, "tree", out)
    if outcome != FITS:
        raise SystemExit(f"{row['id']} {point.label}: the launch {outcome}. The end of {log}:\n{log_tail(log)}")
    kit = {path: file_sha256(REPO_ROOT / path) for path in (*KIT_FILES, *CUSTOM_KIT_FILES)}
    result = build_measurement(row, point, recording, job.seconds[-1], data_sha256, kit)
    (out / MEASURE_RESULT).write_text(json.dumps(result, indent=1) + "\n")
    print(RESULT_PREFIX + json.dumps(result, separators=(",", ":")), flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ensure_git_trusts_checkout(REPO_ROOT)
    parser = argparse.ArgumentParser(description="Muse Spark Open 8x B300 reference-protocol benchmark driver.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("show", help="print the Muse Spark benchmark row and launch count")
    data_cmd = commands.add_parser("data", help="build canonical UltraChat data for the Muse Spark row")
    data_cmd.add_argument("--root", help=ROOT_HELP)
    data_cmd.add_argument("--seq", type=int, action="append", help="sequence length(s) to build (default: all 6)")
    both = commands.add_parser("run", help="measure base_commit and this checkout, interleaved")
    both.add_argument("--base", help=f"base commit (default: ${BASE_ENV} or competition/submission.yaml)")
    both.add_argument(
        "--repeats", type=int, default=MIN_REPEATS, help=f"launches per side per point (>= {MIN_REPEATS})"
    )
    both.add_argument("--points", default="all", help="all, or comma-separated <seq>x<batch> keys")
    both.add_argument("--out", help="result directory (default: <root>/results/muse-spark-open-sft-lora-ep8)")
    both.add_argument("--root", help=ROOT_HELP)
    both.add_argument("--timeout", type=float, default=LAUNCH_TIMEOUT_S, help="seconds per launch")
    one = commands.add_parser("measure", help="one launch of this checkout at one fixed point")
    one.add_argument("--point", required=True, help="<seq>x<batch> with a fixed batch")
    one.add_argument("--root", help=ROOT_HELP)
    one.add_argument("--out", help="launch directory")
    one.add_argument("--timeout", type=float, default=LAUNCH_TIMEOUT_S, help="seconds for the launch")
    commands.add_parser("report", help="print table and YAML result block from a saved result.json").add_argument("dir")
    args = parser.parse_args(argv)
    if args.command == "show":
        row = load_muse_spark_row()
        print(yaml.safe_dump(dict(row), sort_keys=False, width=120))
        print(f"A full run at {MIN_REPEATS} repeats is {_plan_summary(row, resolve_row_points(row), MIN_REPEATS)}.")
        return 0
    if args.command == "data":
        row = load_muse_spark_row()
        lengths = args.seq or sorted({point.seq for point in resolve_row_points(row)})
        for name, sha in build_data(_open_root(args.root), row, lengths).items():
            print(f"[muse-bench] {row['id']} {name}: sha256 {sha}")
        return 0
    if args.command == "run":
        return run(args)
    if args.command == "measure":
        return measure(args)
    result_path = Path(args.dir) / "result.json"
    if not result_path.is_file():
        raise SystemExit(f"{result_path} does not exist")
    return _print_result(json.loads(result_path.read_text()))


if __name__ == "__main__":
    raise SystemExit(main())
