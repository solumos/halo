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
from torch.distributed.tensor import DTensor
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    DistributedConfig,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.core_model_loading import Inkling2LoopDequantizeExperts

from halo.checkpoint.reading import load_full_state_dict, resolve_checkpoint_weights
from halo.checkpoint.tools.adapter_stream_merge import _linear_folds, _LinearAdapter, _lora_layer
from halo.checkpoint.tools.fp8_dequant import _dequantize_static_fp8, dequantize_block_fp8
from halo.checkpoint.tools.model_merge import _merge_linear, _merge_slerp, _merge_task_arithmetic, _merge_ties
from halo.distributed.tensor_parallel.hf_plan import finish_hf_tp_load, toolkit_tp_plan
from halo.kernels.lowp.block_fp8 import BLOCK, quantize_block_fp8
from halo.model_loading.checkpoint_coverage import _try_fast_sharded_cpu_load
from halo.model_loading.lazy_safetensors import meta_shell
from halo.model_loading.lazy_safetensors.conversion import DequantizeLoopExperts
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader, WeightAction, WeightPlan
from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
from halo.model_loading.parallel import tp as tp_loading
from halo.models.peft_adapters import lora_folded
from tests.common.distributed import fake_process_group_mesh
from tests.common.tiny_models import TINY_DENSE_FAMILIES, build_tiny_family_checkpoint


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
    slerp = _merge_slerp(t0, t1, 0.4)
    ta = _merge_task_arithmetic(base, [t0, t1], [0.5, 0.5])
    ties = _merge_ties(base, [t0, t1], [1.0, 1.0], density=0.5, lambda_=0.8)

    assert torch.equal(base, base_orig)
    assert torch.equal(t0, t0_orig)
    assert torch.equal(t1, t1_orig)
    assert torch.allclose(lin, 0.25 * t0_orig + 0.75 * t1_orig)
    assert slerp.shape == base.shape
    # Obtuse angle with large magnitude must not overflow s0 * scale to inf/NaN.
    obt_a = torch.tensor([3.0e38, 1.0e38], dtype=torch.float32)
    obt_b = torch.tensor([-3.0e38, 1.0e38], dtype=torch.float32)
    obt_got = _merge_slerp(obt_a, obt_b, 0.5)
    assert torch.isfinite(obt_got).all()
    assert torch.allclose(obt_got, torch.tensor([0.0, math.sqrt(10.0) * 1.0e38], dtype=torch.float32), rtol=1e-5)
    # Colinear fallback must not flush small entries to zero via div_(scale).
    colin = torch.tensor([3.0e38, 1.0e-8], dtype=torch.float32)
    assert torch.equal(_merge_slerp(colin, colin, 0.5), colin)
    assert torch.allclose(ta, base_orig + 0.5 * (t0_orig - base_orig) + 0.5 * (t1_orig - base_orig))
    # Task arithmetic overflow guard on extreme finite magnitudes (neutralized GptOss sinks) across amp > 1 regimes.
    sink = torch.tensor([-3.38953139e38, 1.5], dtype=torch.bfloat16)
    for sink_weights in ([1.0, 1.0, 1.0], [1.5, -0.5], [0.5, -0.5], [1.0, -0.5]):
        ta_sink = _merge_task_arithmetic(sink, [sink] * len(sink_weights), sink_weights)
        assert torch.isfinite(ta_sink).all(), f"overflow on sink_weights={sink_weights}"
        assert torch.allclose(ta_sink, sink.float())
    assert ties.shape == base.shape

    # Verify in-place TIES matches reference stacked implementation across densities and dtypes.
    for dtype in (torch.bfloat16, torch.float32):
        b = base_orig.to(dtype)
        ms = [t0_orig.to(dtype), t1_orig.to(dtype)]
        got_ties = _merge_ties(b, ms, [0.7, 1.3], density=0.6, lambda_=0.9)
        ref_deltas = []
        for m_i, w_i in zip(ms, [0.7, 1.3], strict=True):
            d = (m_i.float() - b.float()) * w_i
            k = max(1, round(0.6 * d.numel()))
            th = d.abs().flatten().kthvalue(d.numel() - k + 1).values
            ref_deltas.append(torch.where(d.abs() >= th, d, torch.zeros_like(d)))
        stacked = torch.stack(ref_deltas, dim=0)
        elected = torch.sign(stacked.sum(dim=0))
        agree = (torch.sign(stacked) == elected) & (elected != 0)
        ref_ties = b.float() + 0.9 * ((stacked * agree).sum(dim=0) / agree.sum(dim=0).clamp(min=1))
        assert torch.allclose(got_ties, ref_ties, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("shape", [(256, 256), (135, 141), (2, 256, 256), (2, 130, 131)])
def test_quantize_block_fp8_in_place_matches_reference_and_preserves_fp32_input(shape: tuple[int, ...]) -> None:
    torch.manual_seed(11)
    w_fp32 = torch.randn(shape, dtype=torch.float32) * 3.0
    w_orig = w_fp32.clone()
    q_got, s_got = quantize_block_fp8(w_fp32)
    assert torch.equal(w_fp32, w_orig), "quantize_block_fp8 mutated fp32 input"

    # Reference implementation with explicit padding and out-of-place ops.
    n, k = w_orig.shape[-2:]
    padded = torch.nn.functional.pad(w_orig, (0, -k % BLOCK, 0, -n % BLOCK))
    blocks = padded.reshape(*padded.shape[:-2], padded.shape[-2] // BLOCK, BLOCK, padded.shape[-1] // BLOCK, BLOCK)
    amax = blocks.abs().amax(dim=(-3, -1), keepdim=True).clamp_min(1e-12)
    mantissa, exp = torch.frexp(amax / 448.0)
    s_ref = torch.ldexp(torch.ones_like(amax), exp - (mantissa == 0.5).to(exp.dtype))
    q_ref = (
        (blocks / s_ref).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(padded.shape)[..., :n, :k].contiguous()
    )
    assert torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_got, s_ref[..., 0, :, 0].contiguous())


def test_static_fp8_and_loop_expert_dequant_preserve_inputs_and_match_reference() -> None:
    torch.manual_seed(19)
    w_fp32 = torch.randn(2, 16, 32, dtype=torch.float32)
    w_orig = w_fp32.clone()
    sc_per_exp = torch.tensor([0.5, 1.25], dtype=torch.float32)
    got_static = _dequantize_static_fp8(w_fp32, sc_per_exp, "w")
    assert torch.equal(w_fp32, w_orig)
    assert torch.equal(got_static, (w_orig * sc_per_exp.view(-1, 1, 1)).to(torch.bfloat16))

    # MXFP8 DequantizeLoopExperts
    op_mx = DequantizeLoopExperts(siblings=("scale",))
    mx_w = torch.randn(2, 4, 64, dtype=torch.float32).to(torch.float8_e4m3fn)
    mx_s = torch.randint(120, 134, (2, 4, 2), dtype=torch.uint8)
    got_mx = op_mx.combine(mx_w, [mx_s])
    ref_mx = (mx_w.float().view(2, 4, 2, 32) * torch.exp2(mx_s.float() - 127)[..., None]).reshape(2, 4, 64)
    assert torch.equal(got_mx, ref_mx)

    # NVFP4 DequantizeLoopExperts
    op_nv = DequantizeLoopExperts(siblings=("scale", "amax", "denom"))
    nv_w = torch.randint(0, 256, (2, 4, 16), dtype=torch.uint8)
    nv_s = torch.rand(2, 4, 2, dtype=torch.float32)
    nv_amax = torch.rand(2, dtype=torch.float32) + 0.1
    nv_denom = torch.tensor([6.0, 6.0], dtype=torch.float32)
    got_nv = op_nv.combine(nv_w, [nv_s, nv_amax, nv_denom])
    e2m1 = torch.tensor(Inkling2LoopDequantizeExperts.E2M1_VALUES)
    byte = torch.arange(256)
    lut = torch.stack((e2m1[byte & 0xF], e2m1[byte >> 4]), dim=-1)
    ref_nv = (
        lut[nv_w.long()].view(2, 4, 2, 16) * nv_s[..., None] * (nv_amax / nv_denom)[:, None, None, None]
    ).reshape(2, 4, 32)
    assert torch.equal(got_nv, ref_nv)

    # Signed int8 input under default_dtype=bfloat16 must still decode to exact float32.
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        got_nv_i8 = op_nv.combine(nv_w.view(torch.int8), [nv_s, nv_amax, nv_denom])
    finally:
        torch.set_default_dtype(old_dtype)
    assert got_nv_i8.dtype == torch.float32
    assert torch.equal(got_nv_i8, ref_nv)


def test_fast_sharded_tp_loader_matches_stock_from_pretrained_bit_for_bit(tmp_path, monkeypatch) -> None:
    """Fast sharded TP loader reproduces stock ``from_pretrained(..., distributed_config=...)`` across Shard(0),
    Shard(1), tied & untied embeddings, ``replicated_with_grad_allreduce`` (Qwen3), composite VLMs (Muse Glimmer),
    buffers, ``install_forward`` hooks, ``_device_mesh``, RNG stability, and ``finish_hf_tp_load`` on both TP ranks."""
    monkeypatch.setattr(tp_loading, "current_device", lambda: torch.device("cpu"))
    dist_cfg = DistributedConfig(tp_plan="auto", tp_size=2)

    cases: list[tuple[str, type, object, object]] = []
    # 1. Tied Llama
    llama_tied_dir = tmp_path / "llama_tied"
    llama_tied_cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    torch.manual_seed(17)
    LlamaForCausalLM(llama_tied_cfg).save_pretrained(llama_tied_dir, safe_serialization=True, max_shard_size="8KB")
    cases.append(("llama_tied", LlamaForCausalLM, llama_tied_cfg, llama_tied_dir))

    # 2. Untied Llama (embed_tokens -> replicate via toolkit_tp_plan)
    llama_untied_dir = tmp_path / "llama_untied"
    llama_untied_cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    torch.manual_seed(18)
    LlamaForCausalLM(llama_untied_cfg).save_pretrained(llama_untied_dir, safe_serialization=True, max_shard_size="8KB")
    cases.append(("llama_untied", LlamaForCausalLM, llama_untied_cfg, llama_untied_dir))

    # 3. Qwen3 (replicated_with_grad_allreduce on q_norm/k_norm -> tests retarget_hf_replicated_grad_hooks)
    qwen3_dir = tmp_path / "qwen3"
    qwen3_cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    torch.manual_seed(19)
    Qwen3ForCausalLM(qwen3_cfg).save_pretrained(qwen3_dir, safe_serialization=True, max_shard_size="8KB")
    cases.append(("qwen3", Qwen3ForCausalLM, qwen3_cfg, qwen3_dir))

    # 4. Composite Muse Glimmer VLM (sharded via max_shard_size)
    glimmer_raw_dir = tmp_path / "glimmer_raw"
    glimmer_dir = tmp_path / "glimmer_sharded"
    build_tiny_family_checkpoint(TINY_DENSE_FAMILIES["muse_glimmer"], str(glimmer_raw_dir))
    glimmer_cfg = AutoConfig.from_pretrained(str(glimmer_raw_dir))
    AutoModelForImageTextToText.from_pretrained(str(glimmer_raw_dir), dtype=torch.float32).save_pretrained(
        glimmer_dir, safe_serialization=True, max_shard_size="32KB"
    )
    cases.append(("muse_glimmer", AutoModelForImageTextToText, glimmer_cfg, glimmer_dir))

    # Without _toolkit_tp_mesh hook, fast TP loader must cleanly fall back (return None).
    assert (
        _try_fast_sharded_cpu_load(
            LlamaForCausalLM,
            str(llama_tied_dir),
            {"config": llama_tied_cfg, "distributed_config": dist_cfg, "dtype": torch.float32},
        )
        is None
    )

    for label, model_cls, cfg, ckpt_dir in cases:
        assert (ckpt_dir / "model.safetensors.index.json").is_file(), label
        for rank in (0, 1):
            with (
                fake_process_group_mesh(rank, 2) as mesh,
                toolkit_tp_plan(model_cls, cfg),
                tp_loading._toolkit_tp_mesh(mesh, mesh),
            ):
                rng_before = torch.get_rng_state()
                fast = _try_fast_sharded_cpu_load(
                    model_cls,
                    str(ckpt_dir),
                    {"config": cfg, "distributed_config": dist_cfg, "dtype": torch.float32},
                )
                assert torch.equal(torch.get_rng_state(), rng_before), f"{label} rank {rank} mutated CPU RNG"
                assert fast is not None, f"fast TP loader unexpectedly returned None on {label} rank {rank}"
                ref = model_cls.from_pretrained(
                    str(ckpt_dir), config=cfg, distributed_config=dist_cfg, dtype=torch.float32
                )
                assert fast._tp_plan == ref._tp_plan, label
                assert fast._device_mesh is mesh, label
                if getattr(getattr(cfg, "text_config", cfg), "tie_word_embeddings", False):
                    assert fast.get_output_embeddings().weight is fast.get_input_embeddings().weight, label

                fast_params = dict(fast.named_parameters(remove_duplicate=False))
                ref_params = dict(ref.named_parameters(remove_duplicate=False))
                assert set(fast_params) == set(ref_params), label
                saw_shard0 = False
                saw_shard1 = False
                for name, fp in fast_params.items():
                    rp = ref_params[name]
                    assert isinstance(fp, DTensor) == isinstance(rp, DTensor), f"{label}:{name}"
                    if isinstance(fp, DTensor):
                        assert fp.placements == rp.placements, f"{label}:{name}"
                        assert fp.shape == rp.shape, f"{label}:{name}"
                        assert fp.stride() == rp.stride(), f"{label}:{name}"
                        assert torch.equal(fp.to_local(), rp.to_local()), f"{label}:{name} rank {rank}"
                        if fp.placements[0].is_shard(0):
                            saw_shard0 = True
                        elif fp.placements[0].is_shard(1):
                            saw_shard1 = True
                    else:
                        assert torch.equal(fp.data, rp.data), f"{label}:{name} rank {rank}"
                assert saw_shard0 and saw_shard1, f"{label}: test must cover both Shard(0) and Shard(1)"

                fast_bufs = dict(fast.named_buffers(remove_duplicate=False))
                ref_bufs = dict(ref.named_buffers(remove_duplicate=False))
                assert set(fast_bufs) == set(ref_bufs), label
                for bname, fb in fast_bufs.items():
                    assert torch.equal(fb, ref_bufs[bname]), f"{label} buffer {bname}"

                fast_fwd_wrapped = {n for n, m in fast.named_modules() if "forward" in vars(m)}
                ref_fwd_wrapped = {n for n, m in ref.named_modules() if "forward" in vars(m)}
                assert fast_fwd_wrapped == ref_fwd_wrapped, f"{label} forward wrappers differ"

                finish_hf_tp_load(fast, mesh, 2)
                finish_hf_tp_load(ref, mesh, 2)
                ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
                with torch.no_grad():
                    out_fast = fast(input_ids=ids, use_cache=False).logits
                    out_ref = ref(input_ids=ids, use_cache=False).logits
                assert torch.equal(out_fast, out_ref), f"{label} rank {rank} logits mismatch"


def test_fast_sharded_cpu_loader_honors_fp32_pinned_persistent_buffers(tmp_path) -> None:
    """A sharded checkpoint storing a ``_keep_in_fp32_modules_strict`` persistent buffer in bf16 must load it in fp32,
    matching stock ``from_pretrained`` bit-for-bit."""

    class _PinnedBufLlama(LlamaForCausalLM):
        _keep_in_fp32_modules_strict = ["e_score_correction_bias"]

        def __init__(self, cfg):
            super().__init__(cfg)
            self.register_buffer("e_score_correction_bias", torch.arange(4, dtype=torch.bfloat16), persistent=True)

    cfg = LlamaConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
        tie_word_embeddings=True,
        dtype=torch.bfloat16,
    )
    src = _PinnedBufLlama(cfg).to(torch.bfloat16)
    src.e_score_correction_bias = src.e_score_correction_bias.to(torch.bfloat16)
    src.save_pretrained(tmp_path, safe_serialization=True, max_shard_size="1KB")
    stock = _PinnedBufLlama.from_pretrained(str(tmp_path), dtype=torch.bfloat16)
    loaded = _try_fast_sharded_cpu_load(_PinnedBufLlama, str(tmp_path), {"dtype": torch.bfloat16})
    assert loaded is not None
    assert stock.e_score_correction_bias.dtype == torch.float32
    assert loaded.e_score_correction_bias.dtype == stock.e_score_correction_bias.dtype
    assert torch.equal(loaded.e_score_correction_bias, stock.e_score_correction_bias)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
