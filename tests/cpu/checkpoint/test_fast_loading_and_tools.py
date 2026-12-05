#!/usr/bin/env python3
"""Parity and safety tests for parallel safetensors loading, single-pass meta-shell repair, block-FP8 dequant, and
streaming LoRA/model merges."""

from __future__ import annotations

import json
import math

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

from halo.checkpoint.reading import load_full_state_dict, resolve_checkpoint_weights
from halo.checkpoint.tools.adapter_stream_merge import _LinearAdapter, _linear_folds, _lora_layer
from halo.checkpoint.tools.fp8_dequant import dequantize_block_fp8
from halo.checkpoint.tools.model_merge import _merge_linear, _merge_task_arithmetic, _merge_ties
from halo.model_loading.lazy_safetensors import meta_shell
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader, WeightAction, WeightPlan
from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
from halo.models.peft_adapters import lora_folded


def _ref_dequantize_block_fp8(
    weight: torch.Tensor, scale_inv: torch.Tensor, block_shape: tuple[int, int]
) -> torch.Tensor:
    rows, cols = weight.shape
    br, bc = block_shape
    scales = scale_inv.float().repeat_interleave(br, dim=0)[:rows]
    scales = scales.repeat_interleave(bc, dim=1)[:, :cols]
    return (weight.float() * scales).to(torch.bfloat16)


@pytest.mark.parametrize(
    ("shape", "block_shape"),
    [
        ((256, 256), (128, 128)),
        ((135, 256), (128, 128)),
        ((256, 141), (128, 128)),
        ((135, 141), (128, 128)),
        ((17, 19), (128, 128)),
    ],
)
def test_dequantize_block_fp8_matches_repeat_interleave_and_preserves_input(
    shape: tuple[int, int], block_shape: tuple[int, int]
) -> None:
    torch.manual_seed(0)
    rows, cols = shape
    br, bc = block_shape
    grid = (math.ceil(rows / br), math.ceil(cols / bc))
    scale_inv = torch.rand(grid, dtype=torch.float32) * 0.5 + 0.25

    w_fp8 = torch.randn(shape, dtype=torch.float32).to(torch.float8_e4m3fn)
    got_fp8 = dequantize_block_fp8(w_fp8, scale_inv, block_shape, "w")
    ref_fp8 = _ref_dequantize_block_fp8(w_fp8, scale_inv, block_shape)
    assert torch.equal(got_fp8, ref_fp8)

    # Passing an fp32 tensor must not mutate the caller's input in place.
    w_fp32 = torch.randn(shape, dtype=torch.float32)
    w_fp32_orig = w_fp32.clone()
    got_fp32 = dequantize_block_fp8(w_fp32, scale_inv, block_shape, "w")
    ref_fp32 = _ref_dequantize_block_fp8(w_fp32_orig, scale_inv, block_shape)
    assert torch.equal(w_fp32, w_fp32_orig), "dequantize_block_fp8 mutated fp32 input tensor"
    assert torch.equal(got_fp32, ref_fp32)


def test_parallel_safetensors_loader_and_full_state_dict_match_exact_tensors(tmp_path) -> None:
    torch.manual_seed(42)
    num_shards = 4
    weight_map: dict[str, str] = {}
    expected: dict[str, torch.Tensor] = {}

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(16, 16, bias=True) for _ in range(12)])
            self.register_buffer("scale_buf", torch.ones(16, dtype=torch.float32))

    with torch.device("meta"):
        model = _ToyModel()

    all_keys = [name for name, _ in model.named_parameters()] + ["scale_buf"]
    for shard_idx in range(num_shards):
        shard_name = f"model-{shard_idx + 1:05d}-of-{num_shards:05d}.safetensors"
        shard_tensors: dict[str, torch.Tensor] = {}
        for key in all_keys[shard_idx::num_shards]:
            t = (
                torch.randn(16, 16, dtype=torch.float32)
                if key.endswith("weight")
                else torch.randn(16, dtype=torch.float32)
            )
            shard_tensors[key] = t
            expected[key] = t
            weight_map[key] = shard_name
        save_file(shard_tensors, str(tmp_path / shard_name))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    # 1. Parallel load_full_state_dict with both str and torch.device("cpu").
    for dev in ("cpu", torch.device("cpu")):
        loaded = load_full_state_dict(str(tmp_path), device=dev)
        assert loaded is not None and set(loaded) == set(expected)
        for key, ref in expected.items():
            assert torch.equal(loaded[key], ref)

    # 2. Parallel shard-grouped SafetensorsWeightLoader with bf16 cast + keep_fp32 master.
    keep_fp32 = frozenset({"layers.0.weight"})
    plans = [
        WeightPlan(action=WeightAction.REPLICATE, shard_file=weight_map[k], disk_key=k, model_key=k)
        for k in reversed(all_keys)
    ]
    loader = SafetensorsWeightLoader(str(tmp_path), resolve_checkpoint_weights(str(tmp_path)).weight_map, device="cpu")
    loader.load_into_model(model, plans, dtype=torch.bfloat16, keep_fp32=keep_fp32)
    for name, param in model.named_parameters():
        ref = expected[name].to(torch.float32 if name in keep_fp32 else torch.bfloat16)
        assert param.dtype == ref.dtype
        assert torch.equal(param.data, ref)
    assert model.scale_buf.dtype == torch.float32
    assert torch.equal(model.scale_buf, expected["scale_buf"])


def test_meta_shell_repairs_standard_rotary_locally_without_config_twin(tmp_path, monkeypatch) -> None:
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    torch.manual_seed(0)
    ref_model = LlamaForCausalLM(cfg)
    ref_model.save_pretrained(tmp_path, safe_serialization=True)

    twin_calls = 0
    orig_twin = meta_shell._instantiate_from_config_on_meta

    def _spy_twin(*args, **kwargs):
        nonlocal twin_calls
        twin_calls += 1
        return orig_twin(*args, **kwargs)

    monkeypatch.setattr(meta_shell, "_instantiate_from_config_on_meta", _spy_twin)
    shell = instantiate_on_meta(str(tmp_path), LlamaForCausalLM, cfg, dtype=torch.bfloat16, trust_remote_code=False)
    assert twin_calls == 0, "standard Llama rotary should repair locally without instantiating a full config twin"
    assert not shell.model.rotary_emb.inv_freq.is_meta
    assert torch.allclose(shell.model.rotary_emb.inv_freq, ref_model.model.rotary_emb.inv_freq)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("use_rslora", [False, True])
def test_direct_linear_lora_fold_matches_peft_lora_folded_bit_exact(dtype: torch.dtype, use_rslora: bool) -> None:
    torch.manual_seed(7)
    cfg = {"lora_alpha": 16, "use_rslora": use_rslora, "use_dora": False}
    adapter = _LinearAdapter(
        a=torch.randn(4, 32, dtype=torch.float32),
        b=torch.randn(24, 4, dtype=torch.float32),
        b_bias=torch.randn(24, dtype=torch.float32),
    )
    weight = torch.randn(24, 32, dtype=dtype)
    bias = torch.randn(24, dtype=dtype)
    folds = _linear_folds(cfg, "model.layers.0.self_attn.q_proj", adapter)

    layer = _lora_layer(cfg, "model.layers.0.self_attn.q_proj", adapter, weight.clone(), bias.clone())
    ref_w = lora_folded(layer.get_base_layer().weight, [layer])
    ref_b = lora_folded(layer.get_base_layer().bias, [layer])

    got_w = folds["model.layers.0.self_attn.q_proj.weight"](weight)
    got_b = folds["model.layers.0.self_attn.q_proj.bias"](bias)
    assert torch.equal(got_w, ref_w)
    assert torch.equal(got_b, ref_b)


def test_model_merge_ops_do_not_mutate_fp32_inputs() -> None:
    torch.manual_seed(3)
    base = torch.randn(32, 32, dtype=torch.float32)
    t0 = torch.randn(32, 32, dtype=torch.float32)
    t1 = torch.randn(32, 32, dtype=torch.float32)
    base_orig, t0_orig, t1_orig = base.clone(), t0.clone(), t1.clone()

    lin = _merge_linear([t0, t1], [0.25, 0.75])
    ta = _merge_task_arithmetic(base, [t0, t1], [0.5, 0.5])
    ties = _merge_ties(base, [t0, t1], [1.0, 1.0], density=0.5, lambda_=0.8)

    assert torch.equal(base, base_orig)
    assert torch.equal(t0, t0_orig)
    assert torch.equal(t1, t1_orig)
    assert torch.allclose(lin, 0.25 * t0_orig + 0.75 * t1_orig)
    assert torch.allclose(ta, base_orig + 0.5 * (t0_orig - base_orig) + 0.5 * (t1_orig - base_orig))
    assert ties.shape == base.shape


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
