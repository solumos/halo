"""Validate the standalone Muse Spark Open 8x B300 reference-protocol benchmark driver and config."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from transformers import TrainingArguments

import halo.distributed.parallelism_config as parallelism_config_module
from halo.configs.parallelism_arguments import ParallelismArguments, parallelism_config_from_args
from halo.model_loading.parallel.peft_setup import split_expert_lora_targets
from halo.trainers.sft import DistributedSFTTrainer
from scripts.benchmarks.muse_spark import build_data, run_compare
from scripts.benchmarks.reference import judging, launching
from scripts.benchmarks.reference.rows import KIT_DIR, REPO_ROOT, Point, resolve_row_points
from tests.cpu.config.test_examples_parse import (
    _bf16_capable,  # noqa: F401
    parser_for,
)

EXPECTED_POINTS = [
    Point(1024, 1),
    Point(1024, "max"),
    Point(2048, 1),
    Point(2048, "max"),
    Point(4096, 1),
    Point(4096, "max"),
    Point(8192, 1),
    Point(8192, "max"),
    Point(16384, 1),
    Point(16384, "max"),
    Point(32768, 1),
    Point(32768, "max"),
]


def _render_config(tmp_path: Path, extra: str = "") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    row = run_compare.load_muse_spark_row()
    values = launching.launch_env(tmp_path / "ref", row, Point(4096, 1), row["steps"], tmp_path / "run")
    rendered = launching.render_config((REPO_ROOT / row["config"]).read_text(), values)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(rendered + extra)
    return config_path


def test_muse_spark_row_definition_and_12_points():
    row = run_compare.load_muse_spark_row()
    assert row["id"] == "muse-spark-open-sft-lora-ep8"
    assert row["category"] == "step-time"
    assert row["method"] == "sft"
    assert row["nproc"] == 8
    assert row["dp"] == 8
    assert row["steps"] == 25
    assert row["max_batch_tokens"] == 49152
    assert row["env"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert row["model"]["id"] == "unsloth/Muse-Spark-Open-816B-A42B"
    assert row["model"]["revision"] == "49cade7b0c6ed297f0434229ac67eea5f9ae1220"
    assert row["dataset"]["id"] == "HuggingFaceH4/ultrachat_200k"
    assert row["dataset"]["revision"] == "8049631c405ae6576f93f445c6b8166f76f5505a"
    assert resolve_row_points(row) == EXPECTED_POINTS


def test_muse_spark_config_matches_reference_protocol_and_parses_strictly(tmp_path: Path, monkeypatch):
    row = run_compare.load_muse_spark_row()
    ours_text = (REPO_ROOT / row["config"]).read_text()
    ref_text = (KIT_DIR / "configs" / "inkling2-small-sft-lora-ep4.yaml").read_text()
    marker = "# --- Protocol:"
    assert marker in ours_text
    assert ours_text[ours_text.index(marker) :] == ref_text[ref_text.index(marker) :]

    config_path = _render_config(tmp_path)
    parser = parser_for("sft.py")
    parsed = parser.parse_yaml_file(str(config_path))
    parallel_args = next(arg for arg in parsed if isinstance(arg, ParallelismArguments))
    training_args = next(arg for arg in parsed if isinstance(arg, TrainingArguments))
    model_args = next(arg for arg in parsed if hasattr(arg, "lora_target_modules"))
    script_args = next(arg for arg in parsed if hasattr(arg, "chat_template"))
    monkeypatch.setattr(parallelism_config_module, "get_global_world_size", lambda: row["nproc"])
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(row["nproc"]))
    monkeypatch.delenv("NVLINK_DOMAIN_SIZE", raising=False)
    parallelism = parallelism_config_from_args(
        parallel_args,
        training_config=training_args,
        trainer_cls=DistributedSFTTrainer,
        expert_lora=split_expert_lora_targets(model_args),
        supports_init_from_scratch=True,
    )
    assert parallelism.data_parallel_size == 8
    assert (training_args.gradient_checkpointing_kwargs or {}).get("use_reentrant") is True
    assert (REPO_ROOT / script_args.chat_template).is_file()
    template_text = (REPO_ROOT / script_args.chat_template).read_text(encoding="utf-8")
    assert "strftime_now" not in build_data.strip_jinja_comments(template_text)

    bad_config = _render_config(tmp_path / "bad", extra="\nnonexistent_custom_key: 123\n")
    with pytest.raises(ValueError, match="nonexistent_custom_key"):
        parser.parse_yaml_file(str(bad_config))


def test_run_compare_show_and_base_oom_verdict(capsys):
    assert run_compare.main(["show"]) == 0
    out = capsys.readouterr().out
    assert "muse-spark-open-sft-lora-ep8" in out
    assert "72 measured launches" in out

    base_fit = [
        {
            "tokens_per_second_per_gpu": rate,
            "peak_mem_allocated_gib": 258.0,
            "peak_mem_reserved_gib": 265.0,
            "time_to_first_step_s": 82.0,
            "losses": [2.0 - 0.02 * s for s in range(25)],
            "batch_digests": {"0": ["abcd1234"]},
            "launch_dir": "/tmp/base",
        }
        for rate in (1000.0, 1005.0, 998.0)
    ]
    head_fit = [
        {
            "tokens_per_second_per_gpu": rate,
            "peak_mem_allocated_gib": 215.0,
            "peak_mem_reserved_gib": 222.0,
            "time_to_first_step_s": 44.0,
            "losses": [2.0 - 0.02 * s for s in range(25)],
            "batch_digests": {"0": ["abcd1234"]},
            "launch_dir": "/tmp/head",
        }
        for rate in (1650.0, 1660.0, 1655.0)
    ]
    checks = ["batch_digests", "step1_loss", "loss_band", "loss_mean"]
    p4k = judging.judge_point(Point(4096, 1), base_fit, head_fit, checks)
    p8k = judging.judge_point(Point(8192, 1), [None, None, None], head_fit, checks)
    verdict = judging.judge_row([p4k, p8k])
    assert verdict["pass"] is True
    assert verdict["points_measured"] == 1
    assert verdict["points_fit_on_head_only"] == ["seq 8k, batch 1"]
    assert verdict["gain"] > 1.6

    clean_env = {k: v for k, v in os.environ.items() if k != "REF_BASE"}
    base_sha = run_compare.resolve_default_base(None, clean_env)
    assert len(base_sha) == 40


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
