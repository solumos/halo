"""CPU parity tests for streaming BF16 conversion, streaming vocab patching, and parallel sink reset."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM

from halo.checkpoint.reading import iter_checkpoint_tensors
from halo.checkpoint.tools import bf16_conversion, offline_export, sink_reset, vocab_patch
from halo.models.attention.gpt_oss_sinks import neutralized_sink_value
from tests.common.tiny_models import word_level_tokenizer

_TINY_CFG = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "vocab_size": 32,
}


def _make_checkpoint(path: Path, *, tie_word_embeddings: bool = False, with_tokenizer: bool = True) -> Path:
    torch.manual_seed(7)
    cfg = AutoConfig.for_model("qwen3", **_TINY_CFG, tie_word_embeddings=tie_word_embeddings)
    model = AutoModelForCausalLM.from_config(cfg)
    model.save_pretrained(str(path), max_shard_size="20KB")
    if with_tokenizer:
        word_level_tokenizer([f"tok{i}" for i in range(28)]).save_pretrained(str(path))
    return path


def _load_all_tensors(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    return dict(iter_checkpoint_tensors(str(checkpoint_dir)))


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_streaming_bf16_conversion_matches_full_model_load_bit_for_bit(tmp_path, monkeypatch, tie_word_embeddings):
    src = _make_checkpoint(tmp_path / "src", tie_word_embeddings=tie_word_embeddings)
    out_stream = tmp_path / "out_stream"
    out_legacy = tmp_path / "out_legacy"

    # Prove streaming path executes (returns True) and never touches full-model from_pretrained_verified.
    stream_results: list[bool] = []
    orig_stream = bf16_conversion._try_convert_checkpoint_to_bf16_streaming

    def _spy_stream(*args, **kwargs):
        ran = orig_stream(*args, **kwargs)
        stream_results.append(ran)
        return ran

    def _forbid_full_load(*_args, **_kwargs):
        raise AssertionError("streaming BF16 conversion unexpectedly fell back to full-model load")

    monkeypatch.setattr(bf16_conversion, "_try_convert_checkpoint_to_bf16_streaming", _spy_stream)
    monkeypatch.setattr(offline_export, "from_pretrained_verified", _forbid_full_load)
    bf16_conversion.convert_to_bf16(str(src), str(out_stream), "causal_lm", verify=True, max_shard_size="20KB")
    assert stream_results == [True]

    monkeypatch.undo()
    monkeypatch.setattr(bf16_conversion, "_try_convert_checkpoint_to_bf16_streaming", lambda *a, **k: False)
    bf16_conversion.convert_to_bf16(str(src), str(out_legacy), "causal_lm", verify=True, max_shard_size="20KB")

    stream_tensors = _load_all_tensors(out_stream)
    legacy_tensors = _load_all_tensors(out_legacy)
    assert set(stream_tensors) == set(legacy_tensors)
    for key, expected in legacy_tensors.items():
        got = stream_tensors[key]
        assert got.dtype == expected.dtype, f"dtype mismatch on {key}: {got.dtype} vs {expected.dtype}"
        assert torch.equal(got, expected), f"value mismatch on {key}"

    stream_cfg = json.loads((out_stream / "config.json").read_text())
    legacy_cfg = json.loads((out_legacy / "config.json").read_text())
    assert stream_cfg.get("dtype", stream_cfg.get("torch_dtype")) == legacy_cfg.get(
        "dtype", legacy_cfg.get("torch_dtype")
    )
    assert stream_cfg.get("architectures") == legacy_cfg.get("architectures")


def test_streaming_plan_bails_out_on_quantized_missing_or_duplicate_tied_keys(tmp_path):
    src = _make_checkpoint(tmp_path / "src")
    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "fp8"}
    (src / "config.json").write_text(json.dumps(cfg))
    assert (
        offline_export.build_streaming_checkpoint_plan(
            str(src), task="causal_lm", target_dtype=torch.bfloat16, trust_remote_code=False
        )
        is None
    )

    # Missing required key -> must return None so full path raises its exact coverage error.
    src2 = tmp_path / "src2"
    AutoModelForCausalLM.from_config(
        AutoConfig.for_model("qwen3", **_TINY_CFG, tie_word_embeddings=False)
    ).save_pretrained(str(src2))
    state = load_file(str(src2 / "model.safetensors"))
    state.pop("lm_head.weight")
    save_file(state, str(src2 / "model.safetensors"), metadata={"format": "pt"})
    assert (
        offline_export.build_streaming_checkpoint_plan(
            str(src2), task="causal_lm", target_dtype=torch.bfloat16, trust_remote_code=False
        )
        is None
    )

    # Tied checkpoint storing BOTH embed_tokens.weight and lm_head.weight -> must bail out to let HF deduplicate.
    src3 = tmp_path / "src3"
    AutoModelForCausalLM.from_config(
        AutoConfig.for_model("qwen3", **_TINY_CFG, tie_word_embeddings=True)
    ).save_pretrained(str(src3))
    state3 = load_file(str(src3 / "model.safetensors"))
    state3["lm_head.weight"] = state3["model.embed_tokens.weight"].clone()
    save_file(state3, str(src3 / "model.safetensors"), metadata={"format": "pt"})
    assert (
        offline_export.build_streaming_checkpoint_plan(
            str(src3), task="causal_lm", target_dtype=torch.bfloat16, trust_remote_code=False
        )
        is None
    )


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
@pytest.mark.parametrize(
    "patterns",
    [
        ["tok0 tok1", "tok2 tok3"],  # Padding reuse: 28 + 2 = 30 <= 32 rows.
        ["tok0 tok1", "tok2 tok3", "tok4 tok5", "tok6 tok7", "tok8 tok9"],  # Grows 32 -> 33 rows.
    ],
    ids=["reuse_padding", "grow_rows"],
)
def test_streaming_vocab_patch_matches_full_model_load_bit_for_bit(
    tmp_path, monkeypatch, tie_word_embeddings, patterns
):
    src = _make_checkpoint(tmp_path / "src", tie_word_embeddings=tie_word_embeddings)
    out_stream = tmp_path / "out_stream"
    out_legacy = tmp_path / "out_legacy"

    stream_results: list[bool] = []
    orig_stream = vocab_patch._try_patch_vocabulary_streaming

    def _spy_stream(*args, **kwargs):
        ran = orig_stream(*args, **kwargs)
        stream_results.append(ran)
        return ran

    monkeypatch.setattr(vocab_patch, "_try_patch_vocabulary_streaming", _spy_stream)
    vocab_patch.patch_vocabulary(str(src), str(out_stream), patterns=patterns, dtype="bfloat16", max_shard_size="20KB")
    assert stream_results == [True]

    monkeypatch.undo()
    monkeypatch.setattr(vocab_patch, "_try_patch_vocabulary_streaming", lambda *a, **k: False)
    vocab_patch.patch_vocabulary(str(src), str(out_legacy), patterns=patterns, dtype="bfloat16", max_shard_size="20KB")

    stream_tensors = _load_all_tensors(out_stream)
    legacy_tensors = _load_all_tensors(out_legacy)
    assert set(stream_tensors) == set(legacy_tensors)
    for key, expected in legacy_tensors.items():
        got = stream_tensors[key]
        assert got.dtype == expected.dtype, f"dtype mismatch on {key}: {got.dtype} vs {expected.dtype}"
        assert got.shape == expected.shape, f"shape mismatch on {key}: {got.shape} vs {expected.shape}"
        assert torch.equal(got, expected), f"value mismatch on {key}"

    stream_cfg = json.loads((out_stream / "config.json").read_text())
    legacy_cfg = json.loads((out_legacy / "config.json").read_text())
    assert stream_cfg["vocab_size"] == legacy_cfg["vocab_size"]
    assert stream_cfg.get("architectures") == legacy_cfg.get("architectures")


def test_streaming_vocab_patch_preserves_fp32_pins_and_refuses_reset_sinks_on_sinkless(tmp_path, monkeypatch):
    src = _make_checkpoint(tmp_path / "src", tie_word_embeddings=False)
    out = tmp_path / "out"

    # Pin input_layernorm in fp32 via fp32_pinned_names -> streaming patch must keep it fp32, not cast to bf16.
    orig_pins = offline_export.fp32_pinned_names
    monkeypatch.setattr(
        offline_export,
        "fp32_pinned_names",
        lambda model, *, include_buffers=False: orig_pins(model, include_buffers=include_buffers)
        | frozenset({"model.layers.0.input_layernorm.weight"}),
    )
    vocab_patch.patch_vocabulary(str(src), str(out), patterns=[], dtype="bfloat16")
    tensors = _load_all_tensors(out)
    assert tensors["model.layers.0.input_layernorm.weight"].dtype == torch.float32
    assert tensors["model.layers.0.self_attn.q_proj.weight"].dtype == torch.bfloat16

    with pytest.raises(ValueError, match="carries no attention sinks"):
        vocab_patch.patch_vocabulary(str(src), str(tmp_path / "out_sink"), patterns=[], reset_sinks=True)


def test_parallel_sink_reset_multi_shard_and_failure_cleanup(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    weight_map = {}
    for i in range(6):
        shard_name = f"model-0000{i + 1}-of-00006.safetensors"
        sink_key = f"model.layers.{i}.self_attn.sinks"
        other_key = f"model.layers.{i}.self_attn.q_proj.weight"
        save_file(
            {
                sink_key: torch.ones(4, dtype=torch.bfloat16),
                other_key: torch.full((4, 4), float(i), dtype=torch.bfloat16),
            },
            str(src / shard_name),
            metadata={"format": "pt"},
        )
        weight_map[sink_key] = shard_name
        weight_map[other_key] = shard_name
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))

    out = tmp_path / "out"
    count = sink_reset.reset_sinks(str(src), output_dir=str(out))
    assert count == 6
    expected_min = neutralized_sink_value(torch.bfloat16)
    for i in range(6):
        state = load_file(str(out / f"model-0000{i + 1}-of-00006.safetensors"))
        assert (state[f"model.layers.{i}.self_attn.sinks"] == expected_min).all()
        assert (state[f"model.layers.{i}.self_attn.q_proj.weight"] == float(i)).all()

    # Failure during staging must clean up all staged files and leave no temp artifacts behind.
    out_fail = tmp_path / "out_fail"
    out_fail.mkdir()
    orig_stage = sink_reset._stage_reset_shard

    def _boom_on_third(shard, keys, out_dir):
        if os.path.basename(shard) == "model-00003-of-00006.safetensors":
            raise RuntimeError("injected staging fault")
        return orig_stage(shard, keys, out_dir)

    monkeypatch.setattr(sink_reset, "_stage_reset_shard", _boom_on_third)
    sink_keys = {
        str(src / f"model-0000{i + 1}-of-00006.safetensors"): [f"model.layers.{i}.self_attn.sinks"] for i in range(6)
    }
    with pytest.raises(RuntimeError, match="injected staging fault"):
        sink_reset._publish_reset_shards(sink_keys, out_fail, workers=4)
    assert list(out_fail.iterdir()) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
