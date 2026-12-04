"""Build canonical UltraChat data for the Muse Spark Open reference-protocol benchmark row."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.reference.data import build_row  # noqa: E402
from scripts.benchmarks.reference.rows import ROOT_HELP, load_rows, resolve_root  # noqa: E402

ROW_FILE = Path(__file__).resolve().parent / "row.yaml"
ROW_ID = "muse-spark-open-sft-lora-ep8"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build canonical UltraChat rows for the Muse Spark benchmark.")
    parser.add_argument("--root", help=ROOT_HELP)
    parser.add_argument("--seq", type=int, action="append", help="sequence length(s) to build (default: all 6)")
    args = parser.parse_args(argv)
    root, _ = resolve_root(args.root)
    root.mkdir(parents=True, exist_ok=True)
    row = load_rows(ROW_FILE, REPO_ROOT)[ROW_ID]
    build_row(row, root, args.seq)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
