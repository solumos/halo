#!/usr/bin/env python
"""CPU contract for Muse Spark's kernel dispatch: patch installation, ``HALO_MUSE_SPARK_KERNELS`` knob toggle,
non-CUDA/hook/DTensor fallbacks, and load-time warmup registration."""

from __future__ import annotations

import copy
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import save_file
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_spark import modeling_muse_spark
from transformers.models.muse_spark.configuration_muse_spark import MuseSparkTextConfig
from transformers.models.muse_spark.modeling_muse_spark import (
    MuseSparkResidualGate,
    MuseSparkRMSNorm,
    MuseSparkTextAttention,
    MuseSparkTextCenteredRMSNorm,
    MuseSparkTextDecoderLayer,
    MuseSparkTextInputScaledRMSNorm,
    MuseSparkTextModel,
)

from halo.checkpoint.reading import parse_safetensors_header
from halo.kernels import muse_spark as ms_kernels
from halo.kernels.lowp import frozen_bank as fb
from halo.model_loading.lazy_safetensors.materialization import (
    WeightAction,
    WeightPlan,
    _shard_header_meta,
    _shard_readahead_ranges,
)
from halo.models import kernel_warmups
from halo.models.attention import backend_setup
from halo.models.attention.backend_setup import (
    _fa4_bwd_packable,
    mark_all_ones_mask,
    warm_fa4_kernels,
)
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy
from halo.models.families import muse_spark as family
from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func
from halo.models.kernel_warmups import warmup_hints_scope
from tests.common.attention_stubs import install_compile_counting_cute
from tests.common.models import TINY_MUSE_SPARK_TEXT_CONFIG
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_MUSE_SPARK_KERNELS"


def test_apply_patches_is_idempotent_and_registers_warmup():
    family.apply_muse_spark_patches()
    family.apply_muse_spark_patches()
    assert family._collect_muse_spark_warmup_units in kernel_warmups._warmup_unit_collectors


def test_knob_toggles_dispatch_and_cpu_preserves_fp32_residual_gate(monkeypatch):
    family.apply_muse_spark_patches()
    config = MuseSparkTextConfig(**TINY_MUSE_SPARK_TEXT_CONFIG)
    torch.manual_seed(0)
    gate_fp32 = MuseSparkResidualGate(config).float()
    gate_bf16 = MuseSparkResidualGate(config).to(torch.bfloat16)
    with torch.no_grad():
        gate_fp32.gate.normal_(std=0.5)
        gate_bf16.gate.copy_(gate_fp32.gate.to(torch.bfloat16))
        gate_fp32.gate.copy_(gate_bf16.gate.float())
    residual = torch.randn(2, 8, config.hidden_size, dtype=torch.bfloat16)
    hidden = torch.randn(2, 8, config.hidden_size, dtype=torch.bfloat16)

    monkeypatch.setenv(KNOB, "0")
    assert family.uses_muse_spark_kernels() is False
    out_off = gate_bf16(residual, hidden)

    monkeypatch.setenv(KNOB, "1")
    assert family.uses_muse_spark_kernels() is True
    out_on_cpu = gate_bf16(residual, hidden)

    ref = family.UPSTREAM_RESIDUAL_GATE_FORWARD(gate_fp32, residual, hidden)
    assert torch.equal(out_off, ref)
    assert torch.equal(out_on_cpu, ref)


def test_centered_and_input_scaled_norms_fall_back_exact_on_cpu(monkeypatch):
    family.apply_muse_spark_patches()
    monkeypatch.setenv(KNOB, "1")
    torch.manual_seed(1)
    x = torch.randn(2, 8, 64, dtype=torch.bfloat16)

    centered = MuseSparkTextCenteredRMSNorm(64, eps=1e-5).to(torch.bfloat16)
    input_scaled = MuseSparkTextInputScaledRMSNorm(64, eps=1e-8).to(torch.bfloat16)
    with torch.no_grad():
        centered.weight.normal_(std=0.2)
        input_scaled.weight.normal_(std=0.2)

    assert torch.equal(centered(x), family.UPSTREAM_CENTERED_RMS_NORM_FORWARD(centered, x))
    assert torch.equal(input_scaled(x), family.UPSTREAM_INPUT_SCALED_RMS_NORM_FORWARD(input_scaled, x))


def test_hooked_and_dtensor_like_modules_are_marked_unfusable():
    norm = MuseSparkTextCenteredRMSNorm(16, eps=1e-5)
    x = torch.randn(2, 16)
    handle = norm.register_forward_hook(lambda _m, _inp, out: out)
    try:
        assert family._norm_unfusable_reason(norm, x) == "forward or backward hooks on a norm module"
    finally:
        handle.remove()

    class _FakeDTensor(nn.Parameter):
        _local_tensor = True

    norm.weight = _FakeDTensor(torch.zeros(16))
    assert "DTensor" in (family._norm_unfusable_reason(norm, x) or "")


def test_fused_attn_lora_matches_peft_and_rejects_unsupported_variants():
    torch.manual_seed(3)
    cfg = MuseSparkTextConfig(**TINY_MUSE_SPARK_TEXT_CONFIG)
    attn = MuseSparkTextAttention(cfg, layer_idx=0).float()
    lora_cfg = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"]
    )
    peft_attn = inject_adapter_in_model(lora_cfg, attn)
    for name, param in peft_attn.named_parameters():
        param.requires_grad_("lora_" in name)
    for proj in (peft_attn.q_proj, peft_attn.k_proj, peft_attn.v_proj, peft_attn.gate_proj, peft_attn.o_proj):
        with torch.no_grad():
            proj.lora_B["default"].weight.normal_(std=0.2)

    for req_x in (True, False):
        x_ref = torch.randn(2, 7, cfg.hidden_size, requires_grad=req_x)
        x_fus = x_ref.detach().clone().requires_grad_(req_x)
        q_r, k_r, v_r, g_r = (
            peft_attn.q_proj(x_ref),
            peft_attn.k_proj(x_ref),
            peft_attn.v_proj(x_ref),
            peft_attn.gate_proj(x_ref),
        )
        cotangents = tuple(torch.randn_like(t) for t in (q_r, k_r, v_r, g_r))
        peft_attn.zero_grad()
        sum((o * c).sum() for o, c in zip((q_r, k_r, v_r, g_r), cotangents, strict=True)).backward()
        ref_grads = {n: p.grad.clone() for n, p in peft_attn.named_parameters() if p.grad is not None}
        ref_dx = x_ref.grad.clone() if req_x else None

        peft_attn.zero_grad()
        q_f, k_f, v_f, g_f = family._project_qkv_gate(peft_attn, x_fus)
        sum((o * c).sum() for o, c in zip((q_f, k_f, v_f, g_f), cotangents, strict=True)).backward()
        for out_f, out_r in zip((q_f, k_f, v_f, g_f), (q_r, k_r, v_r, g_r), strict=True):
            torch.testing.assert_close(out_f, out_r, rtol=1e-5, atol=1e-5)
        if req_x:
            torch.testing.assert_close(x_fus.grad, ref_dx, rtol=1e-5, atol=1e-5)
        for name, ref_g in ref_grads.items():
            param = dict(peft_attn.named_parameters())[name]
            torch.testing.assert_close(param.grad, ref_g, rtol=1e-5, atol=1e-5)

        o_in_ref = torch.randn(2, 7, peft_attn.o_proj.in_features, requires_grad=req_x)
        o_in_fus = o_in_ref.detach().clone().requires_grad_(req_x)
        o_r = peft_attn.o_proj(o_in_ref)
        o_cot = torch.randn_like(o_r)
        peft_attn.zero_grad()
        (o_r * o_cot).sum().backward()
        ref_o_grads = {n: p.grad.clone() for n, p in peft_attn.o_proj.named_parameters() if p.grad is not None}
        ref_o_dx = o_in_ref.grad.clone() if req_x else None

        peft_attn.zero_grad()
        o_f = family._project_single_lora(peft_attn.o_proj, o_in_fus)
        (o_f * o_cot).sum().backward()
        torch.testing.assert_close(o_f, o_r, rtol=1e-5, atol=1e-5)
        if req_x:
            torch.testing.assert_close(o_in_fus.grad, ref_o_dx, rtol=1e-5, atol=1e-5)
        for name, ref_g in ref_o_grads.items():
            param = dict(peft_attn.o_proj.named_parameters())[name]
            torch.testing.assert_close(param.grad, ref_g, rtol=1e-5, atol=1e-5)

    # Dropout > 0 and unfrozen base weights must decline fusion.
    peft_attn.q_proj.lora_dropout["default"] = nn.Dropout(0.1)
    assert family._extract_fusable_lora_proj(peft_attn.q_proj) is None
    peft_attn.q_proj.lora_dropout["default"] = nn.Identity()
    assert family._extract_fusable_lora_proj(peft_attn.q_proj) is not None
    peft_attn.q_proj.base_layer.weight.requires_grad_(True)
    assert family._extract_fusable_lora_proj(peft_attn.q_proj) is None


def test_recompute_scope_grad_enabled_distinguishes_reentrant_pass1():
    """Verify the Pass-1 grad-mode invariant EPMuseSparkMoELayer relies on to gate Pass-2 replay off under
    ``use_reentrant=False`` (PP / non-reentrant GC)."""
    seen = []

    def _fn(x):
        scope = active_recompute_scope()
        seen.append((scope.is_recompute, scope.grad_enabled, torch.is_grad_enabled()))
        return (x * x).sin()

    for reentrant, expected_pass1_grad in ((True, False), (False, True)):
        seen.clear()
        ckpt = scoped_checkpoint_func(partial(checkpoint, use_reentrant=reentrant))
        x = torch.randn(2, 4, requires_grad=True)
        ckpt(_fn, x).sum().backward()
        assert seen == [(False, True, expected_pass1_grad), (True, True, True)]


def test_apply_muse_spark_patches_is_idempotent_on_decoder_layer():
    """Calling apply_muse_spark_patches() twice must not re-wrap MuseSparkTextDecoderLayer/Model.forward."""
    family.apply_muse_spark_patches()
    first_forward = MuseSparkTextDecoderLayer.forward
    first_model_forward = MuseSparkTextModel.forward
    family.apply_muse_spark_patches()
    assert MuseSparkTextDecoderLayer.forward is first_forward
    assert MuseSparkTextModel.forward is first_model_forward


def test_muse_spark_text_model_forward_bypass_rotary_and_rng_free_ckpt(monkeypatch):
    """Patched MuseSparkTextModel.forward caches synthesized rotary, bypasses causal+sliding mask builders on
    memoized all-ones Flash masks, and installs RNG-free GC cleanly with _ep_scoped and deterministic FSDP hooks."""
    family.apply_muse_spark_patches()
    monkeypatch.setenv(KNOB, "1")
    torch.manual_seed(19)
    model = tiny_family_model(TINY_MOE_FAMILIES["muse_spark"]).float().train()
    backbone = model.model.language_model
    vocab = model.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (2, 10))
    labels = ids.clone()

    rotary_calls = 0
    orig_rotary = backbone.rotary_emb.forward

    def _count_rotary(*args, **kwargs):
        nonlocal rotary_calls
        rotary_calls += 1
        return orig_rotary(*args, **kwargs)

    monkeypatch.setattr(backbone.rotary_emb, "forward", _count_rotary)
    with torch.no_grad():
        out1 = backbone(input_ids=ids, use_cache=False)
        out2 = backbone(input_ids=ids, use_cache=False)
        out_short = backbone(input_ids=ids[:, :6], use_cache=False)
    assert rotary_calls == 1
    assert torch.equal(out1.last_hidden_state, out2.last_hidden_state)
    with torch.no_grad():
        backbone(input_ids=torch.cat([ids, ids], dim=1), use_cache=False)
    assert rotary_calls == 2
    assert out_short.last_hidden_state.shape == (2, 6, model.config.text_config.hidden_size)

    orig_impl = backbone.config._attn_implementation
    backbone.config._attn_implementation = "flash_attention_4"
    mask_calls = 0

    def _count_mask(**_kw):
        nonlocal mask_calls
        mask_calls += 1
        return None

    monkeypatch.setattr(modeling_muse_spark, "create_causal_mask", _count_mask)
    monkeypatch.setattr(modeling_muse_spark, "create_sliding_window_causal_mask", _count_mask)
    seen_masks = []
    for layer in backbone.layers:
        monkeypatch.setattr(
            layer,
            "forward",
            lambda hs, *a, attention_mask=None, **kw: (seen_masks.append(attention_mask), hs)[1],
        )
    all_ones = torch.ones_like(ids)
    mark_all_ones_mask(all_ones)
    with torch.no_grad():
        backbone(input_ids=ids, attention_mask=all_ones, use_cache=False)
    assert mask_calls == 0
    assert seen_masks == [None] * len(backbone.layers)

    padded = torch.ones_like(ids)
    padded[0, -1] = 0
    with torch.no_grad():
        backbone(input_ids=ids, attention_mask=padded, use_cache=False)
    assert mask_calls == 2
    backbone.config._attn_implementation = orig_impl
    monkeypatch.undo()
    monkeypatch.setenv(KNOB, "1")

    # RNG-free GC preserves _ep_scoped, tolerates deterministic halo.distributed.fsdp hooks, and matches knob=0.
    m_on = tiny_family_model(TINY_MOE_FAMILIES["muse_spark"]).float().train()
    m_off = copy.deepcopy(m_on)
    m_on.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    m_off.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

    def _fake_fsdp_hook(_m, _i, o):
        return o

    _fake_fsdp_hook.__module__ = "halo.distributed.fsdp"
    fsdp_handles = []
    for layer in m_on.model.language_model.layers:
        layer._gradient_checkpointing_func = scoped_checkpoint_func(layer._gradient_checkpointing_func)
        fsdp_handles.append(layer.register_forward_hook(_fake_fsdp_hook))
    try:
        monkeypatch.setenv(KNOB, "0")
        ref_out = m_off(input_ids=ids, labels=labels, use_cache=False)
        ref_out.loss.backward()

        monkeypatch.setenv(KNOB, "1")
        got_out = m_on(input_ids=ids, labels=labels, use_cache=False)
        got_out.loss.backward()
    finally:
        for h in fsdp_handles:
            h.remove()

    for layer in m_on.model.language_model.layers:
        assert getattr(layer._gradient_checkpointing_func, family._NO_RNG_CKPT_ATTR, False) is True
        assert getattr(layer._gradient_checkpointing_func, "_ep_scoped", False) is True
    assert torch.equal(got_out.loss, ref_out.loss)
    ref_grads = dict(m_off.named_parameters())
    for name, param in m_on.named_parameters():
        if ref_grads[name].grad is None:
            assert param.grad is None, name
        else:
            assert torch.equal(param.grad, ref_grads[name].grad), name

    # Non-deterministic user hook must decline RNG-free GC.
    m_hook = tiny_family_model(TINY_MOE_FAMILIES["muse_spark"]).float().train()
    m_hook.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    l0 = m_hook.model.language_model.layers[0]
    h = l0.register_forward_hook(lambda _m, _i, o: o)
    try:
        family._install_rng_free_ckpt(l0)
        assert getattr(l0._gradient_checkpointing_func, family._NO_RNG_CKPT_ATTR, False) is False
    finally:
        h.remove()


def test_select_o_lora_split_h_policy():
    assert ms_kernels._select_o_lora_split_h(1024, 128) == 4
    assert ms_kernels._select_o_lora_split_h(2048, 128) == 4
    assert ms_kernels._select_o_lora_split_h(4096, 128) == 4
    assert ms_kernels._select_o_lora_split_h(8192, 128) == 2
    assert ms_kernels._select_o_lora_split_h(1024, 24) == 1
    assert ms_kernels._select_o_lora_split_h(1024, 48) == 2


def test_fused_attn_proj_lora_cat_cast_out(monkeypatch):
    monkeypatch.setattr(family, "_resolve_lora_dtype", lambda _x, _d: torch.bfloat16)
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    wq = torch.randn(16, 16, dtype=torch.bfloat16)
    wk = torch.randn(8, 16, dtype=torch.bfloat16)
    wv = torch.randn(8, 16, dtype=torch.bfloat16)
    wg = torch.randn(16, 16, dtype=torch.bfloat16)
    qa, ka, va, ga = (torch.randn(4, 16, dtype=torch.float32) for _ in range(4))
    qb = torch.randn(16, 4, dtype=torch.float32)
    kb = torch.randn(8, 4, dtype=torch.float32)
    vb = torch.randn(8, 4, dtype=torch.float32)
    gb = torch.randn(16, 4, dtype=torch.float32)
    outs, _, _, a_cat, _, _, _, _, _ = family._fused_attn_proj_lora_fwd_impl(
        x, wq, wk, wv, wg, None, None, None, None, qa, ka, va, ga, qb, kb, vb, gb, (2.0, 2.0, 2.0, 2.0)
    )
    assert a_cat.dtype == torch.bfloat16
    assert torch.equal(a_cat, torch.cat((qa, ka, va, ga), dim=0).to(torch.bfloat16))
    assert len(outs) == 4 and outs[0].shape == (2, 4, 16)


def test_fa4_warmup_skips_unreachable_muse_spark_towers_and_rotates_by_local_rank(monkeypatch):
    """Muse Spark refuses image rows, so FA4 warmup skips its non-causal towers; rotating by LOCAL_RANK covers the
    exact same kernel set while starting different ranks on distinct variants."""
    assert _fa4_bwd_packable(128, 8, 128, has_sink=False) is True
    assert _fa4_bwd_packable(16, 16, 128, has_sink=False) is False
    assert _fa4_bwd_packable(128, 8, 128, has_sink=True) is False
    assert _fa4_bwd_packable(128, 8, 256, has_sink=False) is False

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "2")
    assert kernel_warmups.rotate_units_for_local_rank([0, 1, 2, 3, 4, 5, 6, 7]) == [2, 6, 3, 7, 0, 4, 1, 5]
    assert ms_kernels._rotated_for_local_rank([0, 1, 2, 3]) == [2, 3, 0, 1]

    model = tiny_family_model(TINY_MOE_FAMILIES["muse_spark"]).to(torch.bfloat16).train()
    model.config._attn_implementation = "flash_attention_4"
    for module in model.modules():
        if hasattr(module, "config") and hasattr(module.config, "_attn_implementation"):
            module.config._attn_implementation = "flash_attention_4"

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "0")
    cute_r0 = install_compile_counting_cute(monkeypatch)
    warm_fa4_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert cute_r0.compiled and not any(not key.causal for key in cute_r0.compiled)

    monkeypatch.setenv("LOCAL_RANK", "2")
    cute_r2 = install_compile_counting_cute(monkeypatch)
    warm_fa4_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert cute_r2.compiled == cute_r0.compiled
    assert cute_r2.calls[0] != cute_r0.calls[0]

    # Trainable sinks strip learnable_sink inside _with_sink_grad and still run pack_gqa=0/1.
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    cute_sinks = install_compile_counting_cute(monkeypatch)
    gpt_model = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"]).to(torch.bfloat16).train()
    apply_sinks_policy(
        gpt_model, gpt_model.config, policy=SinksPolicy.TRAINABLE, attn_implementation="flash_attention_4"
    )
    gpt_model.config._attn_implementation = "flash_attention_4"
    warm_fa4_kernels(gpt_model, dtype=torch.bfloat16, device=torch.device("cpu"))
    dlse_packed = {key.packed_kv_heads for key in cute_sinks.compiled if key.backward and key.dlse}
    assert 0 in dlse_packed and any(h > 0 for h in dlse_packed)


def test_safetensors_header_byte_range_matches_direct_pread_layout(tmp_path):
    """Safetensors header parsing and slice-exact readahead ranges match on-disk expert slices."""
    experts = torch.arange(8 * 4 * 6, dtype=torch.bfloat16).reshape(8, 4, 6)
    bias = torch.randn(12, dtype=torch.float32)
    shard = tmp_path / "shard.safetensors"
    save_file({"experts": experts, "bias": bias}, str(shard))

    header = parse_safetensors_header(str(shard))
    assert header is not None
    assert "bias" in header.entries and "experts" in header.entries
    bias_entry = header.entries["bias"]
    assert bias_entry[3] - bias_entry[2] == bias.numel() * 4

    data_start, meta_map = _shard_header_meta(str(shard))
    spans = {k: (v[2], v[3]) for k, v in meta_map.items()}
    dim0_plan = WeightPlan(
        WeightAction.EXPERT_SHARD,
        "shard.safetensors",
        "experts",
        "experts",
        shard_dim=0,
        shard_start=2,
        shard_end=5,
        shard_total=8,
    )
    ranges = _shard_readahead_ranges(data_start, spans, [dim0_plan])
    assert ranges is not None and len(ranges) == 1
    off, nbytes = ranges[0]
    assert nbytes == 3 * 4 * 6 * 2
    raw = shard.read_bytes()[off : off + nbytes]
    got = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(3, 4, 6)
    assert torch.equal(got, experts[2:5])


def test_muse_spark_rms_norm_patch_and_fa4_window_pruning(monkeypatch):
    """``MuseSparkRMSNorm`` patches idempotently with exact CPU fallback, and ``warm_fa4_kernels`` prunes
    unreachable ``window >= 128`` single-block compiles and windows ``>= max_seq_len``."""
    family.apply_muse_spark_patches()
    first_rms_fwd = MuseSparkRMSNorm.forward
    family.apply_muse_spark_patches()
    assert MuseSparkRMSNorm.forward is first_rms_fwd

    torch.manual_seed(11)
    x = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    for with_scale in (False, True):
        norm = MuseSparkRMSNorm(32 if with_scale else None, eps=1e-6, with_scale=with_scale).to(torch.bfloat16)
        if with_scale:
            with torch.no_grad():
                norm.weight.normal_(std=0.2)
        monkeypatch.setenv(KNOB, "1")
        out_on = norm(x)
        monkeypatch.setenv(KNOB, "0")
        out_off = norm(x)
        ref = family.UPSTREAM_RMS_NORM_FORWARD(norm, x)
        assert torch.equal(out_on, ref)
        assert torch.equal(out_off, ref)

    # Muse Spark sliding_window=2048 >= 128: single-block (length=128) with window is unreachable and skipped;
    # max_seq_len=2048 skips the sliding-window family completely.
    model = tiny_family_model(TINY_MOE_FAMILIES["muse_spark"], overrides={"sliding_window": 256}).to(torch.bfloat16)
    model.config._attn_implementation = "flash_attention_4"
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")

    cute_all = install_compile_counting_cute(monkeypatch)
    warm_fa4_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert any(key.window and not key.single_block for key in cute_all.compiled)
    assert not any(key.window and key.single_block for key in cute_all.compiled)

    cute_short = install_compile_counting_cute(monkeypatch)
    with warmup_hints_scope(max_seq_len=256):
        warm_fa4_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert cute_short.compiled
    assert not any(key.window for key in cute_short.compiled)


def test_muse_spark_replay_lora_and_step2_replay_budget_parity(monkeypatch):
    """``_ReplayAttnProjLoRA`` and ``_ReplaySingleProjLoRA`` match forward/backward gradients of their fused
    counterparts (including Layer-0 frozen ``x``), and ``reserve_recompute_replay_bytes`` holds Steps 1-2 at the
    conservative 1/16 cap before expanding on Step 3+."""
    torch.manual_seed(23)
    b, s, h, dq, dk, dv, dg, r = 2, 5, 16, 16, 8, 8, 16, 4
    wq = torch.randn(dq, h)
    wk = torch.randn(dk, h)
    wv = torch.randn(dv, h)
    wg = torch.randn(dg, h)
    qa0, ka0, va0, ga0 = (torch.randn(r, h) for _ in range(4))
    qb0, kb0, vb0, gb0 = (torch.randn(d, r) for d in (dq, dk, dv, dg))
    scales = (0.5, 0.5, 0.5, 0.5)
    gq = torch.randn(b, s, 2, dq // 2)
    gk = torch.randn(b, s, 1, dk)
    gv = torch.randn(b, s, dv)
    gg = torch.randn(b, s, dg)

    for req_x in (True, False):
        x0 = torch.randn(b, s, h)
        xr = x0.clone().requires_grad_(req_x)
        as_r = [t.clone().requires_grad_(True) for t in (qa0, ka0, va0, ga0)]
        bs_r = [t.clone().requires_grad_(True) for t in (qb0, kb0, vb0, gb0)]
        qr, kr, vr, gr = family._FusedAttnProjLoRA.apply(
            xr, wq, wk, wv, wg, None, None, None, None, *as_r, *bs_r, scales
        )
        ((qr.view_as(gq) * gq).sum() + (kr.view_as(gk) * gk).sum() + (vr * gv).sum() + (gr * gg).sum()).backward()

        with torch.no_grad():
            (_, _, sv, sg), _, h_all, *_ = family._fused_attn_proj_lora_fwd_impl(
                x0, wq, wk, wv, wg, None, None, None, None, qa0, ka0, va0, ga0, qb0, kb0, vb0, gb0, scales
            )
        xp = x0.clone().requires_grad_(req_x)
        as_p = [t.clone().requires_grad_(True) for t in (qa0, ka0, va0, ga0)]
        bs_p = [t.clone().requires_grad_(True) for t in (qb0, kb0, vb0, gb0)]
        qp, kp, vp, gp = family._ReplayAttnProjLoRA.apply(
            xp, wq, wk, wv, wg, None, None, None, None, *as_p, *bs_p, scales, h_all, sv, sg, gq.shape, gk.shape
        )
        assert qp.shape == gq.shape and kp.shape == gk.shape
        torch.testing.assert_close(vp, vr, rtol=0, atol=0)
        torch.testing.assert_close(gp, gr, rtol=0, atol=0)
        (qp * gq).sum().add((kp * gk).sum()).add((vp * gv).sum()).add((gp * gg).sum()).backward()
        if req_x:
            torch.testing.assert_close(xp.grad, xr.grad, rtol=1e-5, atol=1e-5)
        else:
            assert xp.grad is None
        for ap, ar in zip(as_p, as_r, strict=True):
            torch.testing.assert_close(ap.grad, ar.grad, rtol=1e-5, atol=1e-5)
        for bp, br in zip(bs_p, bs_r, strict=True):
            torch.testing.assert_close(bp.grad, br.grad, rtol=1e-5, atol=1e-5)

    # _ReplaySingleProjLoRA matches _FusedSingleProjLoRA exactly.
    xo = torch.randn(b, s, h)
    wo = torch.randn(h, h)
    oa0, ob0 = torch.randn(r, h), torch.randn(h, r)
    go = torch.randn(b, s, h)
    xor = xo.clone().requires_grad_(True)
    oar, obr = oa0.clone().requires_grad_(True), ob0.clone().requires_grad_(True)
    outr = family._FusedSingleProjLoRA.apply(xor, wo, None, oar, obr, 0.25)
    (outr * go).sum().backward()
    with torch.no_grad():
        sout, _, sh, sa_c, *_ = family._fused_single_proj_lora_fwd_impl(xo, wo, None, oa0, ob0, 0.25)
    xop = xo.clone().requires_grad_(True)
    oap, obp = oa0.clone().requires_grad_(True), ob0.clone().requires_grad_(True)
    outp = family._ReplaySingleProjLoRA.apply(xop, wo, None, oap, obp, 0.25, sh, sa_c, sout)
    torch.testing.assert_close(outp, outr, rtol=0, atol=0)
    (outp * go).sum().backward()
    torch.testing.assert_close(xop.grad, xor.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(oap.grad, oar.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(obp.grad, obr.grad, rtol=1e-5, atol=1e-5)

    # reserve_recompute_replay_bytes holds Steps 1-2 at total_mem // 16 even if reserved >= 60%, then expands Step 3+.
    total = 140 << 30
    fake_dev = SimpleNamespace(type="cuda", index=99)
    monkeypatch.setattr(backend_setup, "_device_total_memory", lambda _d: total)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 46 << 30)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 93 << 30)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 93 << 30)
    try:
        # Step 1 (completed_steps == 0): single-layer > total//128 rejected; 6 GiB fits, +4 GiB (> 8.75 GiB) rejected.
        assert backend_setup.reserve_recompute_replay_bytes(fake_dev, 2 << 30) is None
        l1 = backend_setup.reserve_recompute_replay_bytes(fake_dev, 1 << 30)
        assert l1 is not None
        l1.release()
        assert backend_setup._replay_completed_steps.get(99) == 1

        # Step 2 (completed_steps == 1): STILL held at conservative 1/128 single-layer & 1/16 total cap despite 93 GiB!
        assert backend_setup.reserve_recompute_replay_bytes(fake_dev, 2 << 30) is None
        l2 = backend_setup.reserve_recompute_replay_bytes(fake_dev, 1 << 30)
        assert l2 is not None
        l2.release()
        assert backend_setup._replay_completed_steps.get(99) == 2

        # Step 3+ (completed_steps == 2): unlocked to unreserved_budget (1 + 47 - 20 = 28 GiB -> 2 GiB accepted!).
        l3 = backend_setup.reserve_recompute_replay_bytes(fake_dev, 2 << 30)
        assert l3 is not None
        l3.release()
    finally:
        backend_setup._replay_live_bytes.pop(99, None)
        backend_setup._replay_current_peak_bytes.pop(99, None)
        backend_setup._replay_completed_peak_bytes.pop(99, None)
        backend_setup._replay_completed_steps.pop(99, None)


def test_reserve_spark_attn_replay_bytes_protects_nvfp4_persistent_banks(monkeypatch):
    fake_dev = SimpleNamespace(type="cuda", index=98)
    fallback_calls: list[tuple[object, int, int]] = []

    def _fake_fallback(dev, nbytes, *, reserve_margin_bytes=0, min_free_bytes=None):
        del min_free_bytes
        fallback_calls.append((dev, nbytes, reserve_margin_bytes))
        return "bf16_lease"

    monkeypatch.setattr(family, "reserve_recompute_replay_bytes", _fake_fallback)
    try:
        # BF16 (no frozen banks calibrated): resolve_post_budget_replay_spare_bytes returns None -> normal budget.
        monkeypatch.setattr(family, "resolve_post_budget_replay_spare_bytes", lambda _d: None)
        assert family._reserve_spark_attn_replay_bytes(fake_dev, 1 << 20, reserve_margin_bytes=2 << 20) == "bf16_lease"
        assert fallback_calls == [(fake_dev, 1 << 20, 2 << 20)]

        # NVFP4 Steps 1-5 (uncalibrated): spare == 0 -> refuses replay to protect persistent-bank pinning.
        monkeypatch.setattr(family, "resolve_post_budget_replay_spare_bytes", lambda _d: 0)
        monkeypatch.setattr(fb, "resolve_post_budget_replay_spare_bytes", lambda _d: 0)
        assert family._reserve_spark_attn_replay_bytes(fake_dev, 1 << 20) is None

        # NVFP4 Step 6+ (calibrated): spare > 0 -> enforces shared live-byte cap and releases cleanly.
        monkeypatch.setattr(family, "resolve_post_budget_replay_spare_bytes", lambda _d: 10 << 20)
        monkeypatch.setattr(fb, "resolve_post_budget_replay_spare_bytes", lambda _d: 10 << 20)
        monkeypatch.setattr(fb, "_has_output_replay_headroom", lambda *_a, **_kw: True)
        l1 = family._reserve_spark_attn_replay_bytes(fake_dev, 6 << 20)
        assert l1 is not None
        assert family._reserve_spark_attn_replay_bytes(fake_dev, 5 << 20) is None
        l2 = family._reserve_spark_attn_replay_bytes(fake_dev, 4 << 20)
        assert l2 is not None
        l1.release()
        l1.release()  # idempotent
        assert fb._auto_replay_live_bytes.get(98) == 4 << 20
        l2.release()
        assert fb._auto_replay_live_bytes.get(98, 0) == 0
    finally:
        fb._auto_replay_live_bytes.pop(98, None)


def test_spark_attn_proj_kv_cat_bwd_parity():
    """Muse Spark (g_k, g_v) cat backward matches reference F.linear & LoRA gradients across Full-SFT and LoRA."""
    torch.manual_seed(31)
    bsz, seq, hidden = 2, 48, 256
    dq, dk, dv, dg = 256, 32, 32, 256
    x0 = torch.randn(bsz, seq, hidden, dtype=torch.float32)
    wq, wk, wv, wg = (torch.randn(d, hidden, dtype=torch.float32) for d in (dq, dk, dv, dg))
    cs = tuple(torch.randn(bsz, seq, d, dtype=torch.float32) for d in (dq, dk, dv, dg))

    # Full-SFT _FusedAttnProjPlain
    x_ref = x0.clone().requires_grad_(True)
    ws_ref = [w.clone().requires_grad_(True) for w in (wq, wk, wv, wg)]
    o_ref = tuple(torch.nn.functional.linear(x_ref, w) for w in ws_ref)
    sum((o * c).sum() for o, c in zip(o_ref, cs, strict=True)).backward()

    x_fus = x0.clone().requires_grad_(True)
    ws_fus = [w.clone().requires_grad_(True) for w in (wq, wk, wv, wg)]
    o_fus = family._FusedAttnProjPlain.apply(x_fus, *ws_fus)
    sum((o * c).sum() for o, c in zip(o_fus, cs, strict=True)).backward()

    torch.testing.assert_close(x_fus.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    for w_f, w_r in zip(ws_fus, ws_ref, strict=True):
        torch.testing.assert_close(w_f.grad, w_r.grad, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
