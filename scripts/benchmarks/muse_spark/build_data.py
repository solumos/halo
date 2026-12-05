"""Build canonical UltraChat data for the Muse Spark Open reference-protocol benchmark row."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.reference import data as ref_data  # noqa: E402
from scripts.benchmarks.reference.rows import ROOT_HELP, load_rows, resolve_root  # noqa: E402

ROW_FILE = Path(__file__).resolve().parent / "row.yaml"
ROW_ID = "muse-spark-open-sft-lora-ep8"
_JINJA_COMMENT = re.compile(r"\{#.*?#\}", re.DOTALL)
_ORIG_LOAD_ROW_TOKENIZER = ref_data.load_row_tokenizer


def strip_jinja_comments(template: str) -> str:
    """Remove Jinja ``{# ... #}`` comment blocks before checking for clock-dependent calls."""
    return _JINJA_COMMENT.sub("", template)


def _load_row_tokenizer_comment_safe(row: Mapping, run_config: Mapping, seq: int, renders_template: bool = True):
    """Preserve ``muse-spark-fixed-date.jinja`` verbatim for metadata parity while ignoring ``strftime_now`` inside
    its explanatory Jinja comment."""
    tokenizer, model_path = _ORIG_LOAD_ROW_TOKENIZER(row, run_config, seq, renders_template=False)
    if renders_template and "strftime_now" in strip_jinja_comments(tokenizer.chat_template or ""):
        raise ValueError(
            f"{row['id']}: the chat template of {row['model']['id']} renders today's date; "
            "set chat_template in the row config to a fixed-date template."
        )
    return tokenizer, model_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build canonical UltraChat rows for the Muse Spark benchmark.")
    parser.add_argument("--root", help=ROOT_HELP)
    parser.add_argument("--seq", type=int, action="append", help="sequence length(s) to build (default: all 6)")
    args = parser.parse_args(argv)
    root, _ = resolve_root(args.root)
    root.mkdir(parents=True, exist_ok=True)
    row = load_rows(ROW_FILE, REPO_ROOT)[ROW_ID]
    ref_data.load_row_tokenizer = _load_row_tokenizer_comment_safe
    try:
        ref_data.build_row(row, root, args.seq)
    finally:
        ref_data.load_row_tokenizer = _ORIG_LOAD_ROW_TOKENIZER
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
