#!/usr/bin/env python
"""CPU contract for Muse Glimmer's kernel dispatch: patch installation, ``HALO_MUSE_GLIMMER_KERNELS`` knob toggle,
CPU fallbacks, fused multi/single LoRA parity, CUDA head wrapper signature, and warmup registration."""

from __future__ import annotations

import copy
import functools
import inspect
import os
import re
import sys
from types import MethodType, SimpleNamespace

import pytest
import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import save_file
from torch import nn
from transformers import AutoModelForImageTextToText
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextAttention,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextMLP,
    MuseGlimmerTextModel,
)

from halo.checkpoint.reading import parse_safetensors_header
from halo.data import turn_markers
from halo.kernels import muse_spark as spark_kernels
from halo.model_loading import checkpoint_coverage
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.lazy_safetensors import meta_shell
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader, WeightAction, WeightPlan
from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
from halo.model_loading.liger import cross_entropy as liger_ce
from halo.model_loading.liger.cross_entropy import (
    apply_muse_glimmer_cuda_head_patch,
    fused_head_ce_sum,
)
from halo.models import gradient_checkpointing as gc_mod
from halo.models import head_transform, kernel_warmups
from halo.models import recompute_terminal as rt
from halo.models.attention import backend_setup
from halo.models.attention.backend_setup import mark_all_ones_mask, warm_fa4_kernels
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.attention.layout import TP_OUTPUT_SHARD_SIZE_ATTR
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.families import muse_glimmer as family
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.head_transform import HeadTransform
from halo.models.kernel_warmups import KernelWarmupScope, current_warmup_hints, warmup_hints_scope
from tests.common.attention_stubs import install_compile_counting_cute
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

KNOB = "HALO_MUSE_GLIMMER_KERNELS"


def test_apply_patches_is_idempotent_and_registers_warmup():
    family.apply_muse_glimmer_patches()
    first_layer_fwd = MuseGlimmerTextDecoderLayer.forward
    first_model_fwd = MuseGlimmerTextModel.forward
    family.apply_muse_glimmer_patches()
    assert MuseGlimmerTextDecoderLayer.forward is first_layer_fwd
    assert MuseGlimmerTextModel.forward is first_model_fwd
    assert family._collect_muse_glimmer_warmup_units in kernel_warmups._warmup_unit_collectors

    apply_muse_glimmer_cuda_head_patch()
    first_head_fwd = MuseGlimmerForConditionalGeneration.forward
    apply_muse_glimmer_cuda_head_patch()
    assert MuseGlimmerForConditionalGeneration.forward is first_head_fwd
    params = inspect.signature(MuseGlimmerForConditionalGeneration.forward).parameters
    assert "skip_logits" in params and "pixel_values" in params


def test_muse_glimmer_text_model_forward_bypass_rotary_rng_free_and_pp_regex(monkeypatch):
    """Patched MuseGlimmerTextModel.forward preserves PP's config-subscript contract, caches synthesized rotary,
    bypasses causal+sliding mask builders on memoized all-ones Flash masks, and installs RNG-free GC safely."""
    family.apply_muse_glimmer_patches()
    monkeypatch.setenv(KNOB, "1")

    # PP contract: inspect.getsource on both the bound class method and our builder must only subscript layer_types
    # and layer_rope_theta on config.
    pat = re.compile(r"config\.(\w+)\[")
    assert set(pat.findall(inspect.getsource(MuseGlimmerTextModel.forward))) == {"layer_types", "layer_rope_theta"}
    assert set(pat.findall(inspect.getsource(family._build_model_forward))) == {"layer_types", "layer_rope_theta"}

    torch.manual_seed(17)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float().train()
    backbone = model.model.language_model
    vocab = model.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (2, 10))
    labels = ids.clone()

    # Synthesized rotary cache hits on repeated same-shape AND shorter variable-length calls (prefix slice).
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

    # All-ones FlashAttention mask bypass skips create_causal_mask + create_sliding_window_causal_mask.
    orig_impl = backbone.config._attn_implementation
    backbone.config._attn_implementation = "flash_attention_4"
    mask_calls = 0

    def _forbid_mask(**_kw):
        nonlocal mask_calls
        mask_calls += 1
        return None

    monkeypatch.setattr(modeling_muse_glimmer, "create_causal_mask", _forbid_mask)
    monkeypatch.setattr(modeling_muse_glimmer, "create_sliding_window_causal_mask", _forbid_mask)
    orig_layer_fwds = [layer.forward for layer in backbone.layers]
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

    # Padded mask (not all-ones) must still invoke both upstream mask builders.
    padded = torch.ones_like(ids)
    padded[0, -1] = 0
    with torch.no_grad():
        backbone(input_ids=ids, attention_mask=padded, use_cache=False)
    assert mask_calls == 2
    for layer, orig_fwd in zip(backbone.layers, orig_layer_fwds, strict=True):
        monkeypatch.setattr(layer, "forward", orig_fwd)
    backbone.config._attn_implementation = orig_impl
    monkeypatch.undo()
    monkeypatch.setenv(KNOB, "1")

    # RNG-free GC installs on clean layers, preserves _ep_scoped, and declines dropout or non-deterministic hooks.
    for reentrant in (True, False):
        m_on = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float().train()
        m_off = copy.deepcopy(m_on)
        m_on.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        m_off.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        for layer in m_on.model.language_model.layers:
            layer._gradient_checkpointing_func = scoped_checkpoint_func(layer._gradient_checkpointing_func)

        monkeypatch.setenv(KNOB, "0")
        ref_out = m_off(input_ids=ids, labels=labels, use_cache=False)
        ref_out.loss.backward()

        monkeypatch.setenv(KNOB, "1")
        got_out = m_on(input_ids=ids, labels=labels, use_cache=False)
        got_out.loss.backward()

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

    # Dropout or non-deterministic forward hook must prevent RNG-free GC wrapping.
    m_drop = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float().train()
    m_drop.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    l0 = m_drop.model.language_model.layers[0]
    l0.self_attn.attention_dropout = 0.1
    family._install_rng_free_ckpt(l0)
    assert getattr(l0._gradient_checkpointing_func, family._NO_RNG_CKPT_ATTR, False) is False

    l1 = m_drop.model.language_model.layers[1]
    h = l1.register_forward_hook(lambda _m, _i, o: o)
    try:
        family._install_rng_free_ckpt(l1)
        assert getattr(l1._gradient_checkpointing_func, family._NO_RNG_CKPT_ATTR, False) is False
    finally:
        h.remove()

    # _can_chain_boundary rejects trainable post_ffn weights and FSDP-subclassed layers.
    dummy_x = torch.zeros(1, 4, m_drop.config.text_config.hidden_size)
    assert family._can_chain_boundary(l0, l1, dummy_x) is False
    l0.post_feedforward_layernorm.weight.requires_grad_(False)
    assert family._can_chain_boundary(l0, l1, dummy_x) is False  # CPU tensor rejected


def test_knob_toggles_and_cpu_falls_back_exact(monkeypatch):
    family.apply_muse_glimmer_patches()
    apply_muse_glimmer_cuda_head_patch()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float().train()
    ref = copy.deepcopy(model)
    vocab = model.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (2, 10))
    labels = ids.clone()
    labels[:, :3] = -100

    monkeypatch.setenv(KNOB, "0")
    assert family.uses_muse_glimmer_kernels() is False
    out_off = ref(input_ids=ids, labels=labels, use_cache=False)
    out_off.loss.backward()

    monkeypatch.setenv(KNOB, "1")
    assert family.uses_muse_glimmer_kernels() is True
    out_on = model(input_ids=ids, labels=labels, use_cache=False)
    out_on.loss.backward()

    assert out_on.logits is not None
    assert torch.equal(out_on.logits, out_off.logits)
    assert torch.equal(out_on.loss, out_off.loss)
    ref_grads = dict(ref.named_parameters())
    for name, param in model.named_parameters():
        if ref_grads[name].grad is None:
            assert param.grad is None, name
        else:
            assert torch.equal(param.grad, ref_grads[name].grad), name


def test_fused_attn_and_mlp_lora_matches_peft_with_frozen_attn_gate():
    """Verify 3-way Attn (q, k, v) with frozen gate_proj, 2-way MLP (gate, up), and single (o_proj, down_proj) LoRA
    match PEFT forward and backward."""
    torch.manual_seed(5)
    cfg = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    attn = MuseGlimmerTextAttention(cfg, layer_idx=0).float()
    mlp = MuseGlimmerTextMLP(cfg).float()

    attn_lora_cfg = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    mlp_lora_cfg = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["gate_proj", "up_proj", "down_proj"]
    )
    peft_attn = inject_adapter_in_model(attn_lora_cfg, attn)
    peft_mlp = inject_adapter_in_model(mlp_lora_cfg, mlp)
    for mod in (peft_attn, peft_mlp):
        for name, param in mod.named_parameters():
            param.requires_grad_("lora_" in name)
    for proj in (
        peft_attn.q_proj,
        peft_attn.k_proj,
        peft_attn.v_proj,
        peft_attn.o_proj,
        peft_mlp.gate_proj,
        peft_mlp.up_proj,
        peft_mlp.down_proj,
    ):
        with torch.no_grad():
            proj.lora_B["default"].weight.normal_(std=0.2)

    # 3-way attention (q, k, v) with folded frozen gate_proj (exact release LoRA recipe layout).
    assert type(peft_attn.gate_proj) is nn.Linear
    assert family._extract_fusable_frozen_linear(peft_attn.gate_proj) is peft_attn.gate_proj.weight
    for req_x in (True, False):
        x_ref = torch.randn(2, 6, cfg.hidden_size, requires_grad=req_x)
        x_fus = x_ref.detach().clone().requires_grad_(req_x)
        q_r, k_r, v_r, g_r = (
            peft_attn.q_proj(x_ref),
            peft_attn.k_proj(x_ref),
            peft_attn.v_proj(x_ref),
            peft_attn.gate_proj(x_ref),
        )
        cots = tuple(torch.randn_like(t) for t in (q_r, k_r, v_r, g_r))
        peft_attn.zero_grad()
        sum((o * c).sum() for o, c in zip((q_r, k_r, v_r, g_r), cots, strict=True)).backward()
        ref_grads = {n: p.grad.clone() for n, p in peft_attn.named_parameters() if p.grad is not None}
        ref_dx = x_ref.grad.clone() if req_x else None

        peft_attn.zero_grad()
        infos = [family._extract_fusable_lora_proj(p) for p in (peft_attn.q_proj, peft_attn.k_proj, peft_attn.v_proj)]
        assert all(info is not None for info in infos)
        q_f, k_f, v_f, g_f = family._FusedMultiProjLoRA.apply(
            x_fus,
            tuple(info[4] for info in infos),
            1,
            *(info[0] for info in infos),
            *(info[2] for info in infos),
            *(info[3] for info in infos),
            peft_attn.gate_proj.weight,
        )
        sum((o * c).sum() for o, c in zip((q_f, k_f, v_f, g_f), cots, strict=True)).backward()
        for out_f, out_r in zip((q_f, k_f, v_f, g_f), (q_r, k_r, v_r, g_r), strict=True):
            torch.testing.assert_close(out_f, out_r, rtol=1e-5, atol=1e-5)
        if req_x:
            torch.testing.assert_close(x_fus.grad, ref_dx, rtol=1e-5, atol=1e-5)
        for name, ref_g in ref_grads.items():
            torch.testing.assert_close(dict(peft_attn.named_parameters())[name].grad, ref_g, rtol=1e-5, atol=1e-5)

        # 2-way MLP (gate, up) + single down_proj.
        mx_ref = torch.randn(2, 6, cfg.hidden_size, requires_grad=req_x)
        mx_fus = mx_ref.detach().clone().requires_grad_(req_x)
        g_r, u_r = peft_mlp.gate_proj(mx_ref), peft_mlp.up_proj(mx_ref)
        d_r = peft_mlp.down_proj(torch.nn.functional.silu(g_r) * u_r)
        d_cot = torch.randn_like(d_r)
        peft_mlp.zero_grad()
        (d_r * d_cot).sum().backward()
        ref_m_grads = {n: p.grad.clone() for n, p in peft_mlp.named_parameters() if p.grad is not None}
        ref_m_dx = mx_ref.grad.clone() if req_x else None

        peft_mlp.zero_grad()
        m_infos = [family._extract_fusable_lora_proj(p) for p in (peft_mlp.gate_proj, peft_mlp.up_proj)]
        d_info = family._extract_fusable_lora_proj(peft_mlp.down_proj)
        assert all(info is not None for info in (*m_infos, d_info))
        g_f, u_f = family._FusedMultiProjLoRA.apply(
            mx_fus,
            tuple(info[4] for info in m_infos),
            0,
            *(info[0] for info in m_infos),
            *(info[2] for info in m_infos),
            *(info[3] for info in m_infos),
        )
        d_f = family._FusedSingleProjLoRA.apply(
            torch.nn.functional.silu(g_f) * u_f, d_info[0], d_info[2], d_info[3], d_info[4]
        )
        (d_f * d_cot).sum().backward()
        torch.testing.assert_close(d_f, d_r, rtol=1e-5, atol=1e-5)
        if req_x:
            torch.testing.assert_close(mx_fus.grad, ref_m_dx, rtol=1e-5, atol=1e-5)
        for name, ref_g in ref_m_grads.items():
            torch.testing.assert_close(dict(peft_mlp.named_parameters())[name].grad, ref_g, rtol=1e-5, atol=1e-5)

    # Hooked or trainable frozen siblings must decline folding into _FusedMultiProjLoRA.
    handle = peft_attn.gate_proj.register_forward_hook(lambda _m, _inp, out: out)
    try:
        assert family._extract_fusable_frozen_linear(peft_attn.gate_proj) is None
    finally:
        handle.remove()
    assert family._extract_fusable_frozen_linear(peft_attn.gate_proj) is peft_attn.gate_proj.weight
    peft_attn.gate_proj.weight.requires_grad_(True)
    assert family._extract_fusable_frozen_linear(peft_attn.gate_proj) is None

    # Dropout > 0 and unfrozen base weights must decline fusion.
    peft_mlp.gate_proj.lora_dropout["default"] = nn.Dropout(0.1)
    assert family._extract_fusable_lora_proj(peft_mlp.gate_proj) is None
    peft_mlp.gate_proj.lora_dropout["default"] = nn.Identity()
    assert family._extract_fusable_lora_proj(peft_mlp.gate_proj) is not None
    peft_mlp.gate_proj.base_layer.weight.requires_grad_(True)
    assert family._extract_fusable_lora_proj(peft_mlp.gate_proj) is None


def test_fused_head_ce_sum_falls_back_cleanly_on_cpu():
    """Calling fused_head_ce_sum on CPU tensors without monkeypatching Liger runs exact eager fp32 CE + argmax."""
    torch.manual_seed(9)
    head = nn.Linear(16, 32, bias=False)
    hidden = torch.randn(10, 16, requires_grad=True)
    targets = torch.randint(0, 32, (10,))
    targets[::3] = -100
    transform = HeadTransform(logit_scale=0.2, softcap=20.0)

    loss, preds = fused_head_ce_sum(head, transform, hidden, targets)
    loss.backward()
    got_dx, got_dw = hidden.grad.clone(), head.weight.grad.clone()

    hidden_r = hidden.detach().clone().requires_grad_(True)
    head_r = copy.deepcopy(head)
    head_r.zero_grad()
    logits_r = transform.project(head_r, hidden_r).float()
    loss_r = torch.nn.functional.cross_entropy(logits_r, targets, ignore_index=-100, reduction="sum")
    loss_r.backward()

    torch.testing.assert_close(loss, loss_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_dx, hidden_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_dw, head_r.weight.grad, rtol=1e-5, atol=1e-5)
    expected_preds = torch.where(targets == -100, torch.full_like(targets, -1), logits_r.argmax(dim=-1))
    assert torch.equal(preds, expected_preds)


def test_fast_sharded_cpu_load_and_meta_shell_match_stock(tmp_path, monkeypatch):
    """Sharded native checkpoints load bit-identically via multi-threaded libc.pread in from_pretrained_verified and
    skip the shard scan inside instantiate_on_meta."""
    torch.manual_seed(13)
    ref = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(torch.bfloat16).eval()
    ref.save_pretrained(tmp_path, safe_serialization=True, max_shard_size="100KB")
    assert (tmp_path / "model.safetensors.index.json").is_file()

    fast_hits = 0
    orig_fast = checkpoint_coverage._try_fast_sharded_cpu_load

    def _spy_fast(*args, **kwargs):
        nonlocal fast_hits
        out = orig_fast(*args, **kwargs)
        if out is not None:
            fast_hits += 1
        return out

    monkeypatch.setattr(checkpoint_coverage, "_try_fast_sharded_cpu_load", _spy_fast)
    loaded = from_pretrained_verified(AutoModelForImageTextToText, str(tmp_path), dtype=torch.bfloat16)
    assert fast_hits == 1, "expected fast sharded libc.pread CPU load path to run"

    stock = AutoModelForImageTextToText.from_pretrained(str(tmp_path), dtype=torch.bfloat16)
    loaded_sd = loaded.state_dict()
    stock_sd = stock.state_dict()
    assert set(loaded_sd) == set(stock_sd)
    for k, expected in stock_sd.items():
        assert loaded_sd[k].dtype == expected.dtype, k
        assert torch.equal(loaded_sd[k], expected), k

    # instantiate_on_meta must take the config-only fast path on sharded native checkpoints without scanning shards,
    # keeping parameters and persistent buffers on meta while materializing non-persistent buffers.
    skipped = []
    orig_skip = meta_shell._supports_config_only_meta_shell

    def _spy_skip(*args, **kwargs):
        res = orig_skip(*args, **kwargs)
        skipped.append(res)
        return res

    monkeypatch.setattr(meta_shell, "_supports_config_only_meta_shell", _spy_skip)
    shell = instantiate_on_meta(
        str(tmp_path),
        MuseGlimmerForConditionalGeneration,
        stock.config,
        dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    assert skipped == [True]
    assert all(p.is_meta for p in shell.parameters())
    assert all(
        buf.is_meta
        for mod in shell.modules()
        for attr, buf in mod._buffers.items()
        if buf is not None and attr not in mod._non_persistent_buffers_set
    )


def test_verify_head_transform_memoizes_verified_verdict(monkeypatch):
    """Repeated verify_head_transform calls on the same class+config reuse the verified HeadTransform."""
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).eval()
    head_transform._verified_head_transforms.clear()
    calls = 0
    orig_probe = head_transform._probe_logits

    def _counting_probe(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_probe(*args, **kwargs)

    monkeypatch.setattr(head_transform, "_probe_logits", _counting_probe)
    first = head_transform.verify_head_transform(MuseGlimmerForConditionalGeneration, model.config)
    second = head_transform.verify_head_transform(MuseGlimmerForConditionalGeneration, model.config)
    assert first == second
    assert calls == 1


def test_warmup_hints_scope_prunes_fa4_varlen_and_vision_and_unpad_scatter_parity(monkeypatch):
    """warmup_hints_scope narrows FA4 warmup to dense/text-only when requested and resets cleanly; _UnpadScatter and
    _gather_unpad_rotary preserve exact values and gradients."""
    assert current_warmup_hints().use_peft is None
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(torch.bfloat16).train()
    model.config._attn_implementation = "flash_attention_4"
    for mod in model.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            mod.config._attn_implementation = "flash_attention_4"

    cute_all = install_compile_counting_cute(monkeypatch)
    warm_fa4_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert any(k.varlen for k in cute_all.compiled)
    assert any(not k.causal for k in cute_all.compiled)

    cute_scoped = install_compile_counting_cute(monkeypatch)
    with warmup_hints_scope(use_peft=True, lora_rank=64, has_images=False, needs_varlen=False, needs_no_grad=False):
        assert current_warmup_hints().use_peft is True
        assert current_warmup_hints().lora_rank == 64
        assert current_warmup_hints().needs_no_grad is False
        warm_fa4_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert current_warmup_hints().use_peft is None
    assert cute_scoped.compiled
    assert not any(k.varlen for k in cute_scoped.compiled)
    assert not any(not k.causal for k in cute_scoped.compiled)
    assert not any(not k.backward and not k.lse for k in cute_scoped.compiled)
    assert any(not k.backward and not k.lse for k in cute_all.compiled)

    # _UnpadScatter forward + backward and gather_unpad_rotary exactness on left/right padded masks.
    torch.manual_seed(23)
    mask = torch.tensor([[0, 0, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.long)
    indices = torch.nonzero(mask.reshape(-1), as_tuple=False).flatten()
    x = torch.randn(2, 6, 8, requires_grad=True)
    packed = x.reshape(12, 8).index_select(0, indices).unsqueeze(0)
    scattered = backend_setup.scatter_unpad_hidden(packed, indices, 2, 6)
    expected = x * mask.unsqueeze(-1).float()
    assert torch.equal(scattered, expected)
    cot = torch.randn_like(scattered)
    (scattered * cot).sum().backward()
    assert torch.equal(x.grad, cot * mask.unsqueeze(-1).float())

    cos = torch.randn(1, 6, 4)
    sin = torch.randn(1, 6, 4)
    cos_u, sin_u = backend_setup.gather_unpad_rotary((cos, sin), indices, 2, 6)
    assert cos_u.shape == (1, int(mask.sum()), 4)
    assert torch.equal(cos_u[0, 0], cos[0, 2]) and torch.equal(sin_u[0, 3], sin[0, 0])

    # _PackedKeptSelect forward + backward exactness (eliminating [B, S, H] scatter -> slice -> gather round-trip).
    keep_tail = 3
    tail_start = 6 - keep_tail
    in_tail = (indices % 6) >= tail_start
    packed_sel = torch.nonzero(in_tail, as_tuple=False).flatten()
    inv_packed = torch.full((indices.numel(),), -1, dtype=torch.int32)
    inv_packed[packed_sel] = torch.arange(packed_sel.numel(), dtype=torch.int32)
    x_p = x.detach().clone().requires_grad_(True)
    packed_p = x_p.reshape(12, 8).index_select(0, indices).unsqueeze(0)
    selected = liger_ce._PackedKeptSelect.apply(packed_p, packed_sel, inv_packed)
    kept_mask = mask[:, tail_start:].reshape(-1).bool()
    expected_sel = x.detach()[:, tail_start:, :].reshape(6, 8)[kept_mask]
    assert torch.equal(selected, expected_sel)
    cot_sel = torch.randn_like(selected)
    (selected * cot_sel).sum().backward()
    expected_grad = torch.zeros_like(x)
    tail_grad = torch.zeros((2, keep_tail, 8), dtype=x.dtype)
    tail_grad.reshape(6, 8)[kept_mask] = cot_sel
    expected_grad[:, tail_start:, :] = tail_grad
    assert torch.equal(x_p.grad, expected_grad)
    with backend_setup.scoped_unpad_logits_to_keep(3, allow_packed_tail=True) as info:
        assert backend_setup.is_packed_unpad_tail_allowed() is True
        backend_setup.record_unpad_result(
            packed_p, mask.bool(), 3, int(packed_sel.numel()), packed_indices=indices, orig_shape=(2, 6)
        )
        assert info["packed_indices"] is indices and info["orig_shape"] == (2, 6)
    assert backend_setup.is_packed_unpad_tail_allowed() is False


def test_tp_sharded_full_head_guard_and_parallel_shard_open(tmp_path):
    """_is_tp_sharded_full_head accepts only full-width TP-sharded hook-free nn.Linear heads; SafetensorsWeightLoader
    parallelizes multi-shard opening and fails fast on missing shards."""

    class _FakeCudaTPWeight:
        is_cuda = True
        _local_tensor = torch.empty(4, 8)
        device_mesh = SimpleNamespace(mesh_dim_names=("dp", "tp"))

    class _FakeCudaDPWeight:
        is_cuda = True
        _local_tensor = torch.empty(4, 8)
        device_mesh = SimpleNamespace(mesh_dim_names=("dp",))

    head = nn.Linear(8, 8, bias=False)
    assert not liger_ce._is_tp_sharded_full_head(head)
    head._parameters["weight"] = _FakeCudaTPWeight()
    # Without Halo's local forward installed on the instance, a DTensor linear must be rejected.
    assert not liger_ce._is_tp_sharded_full_head(head)
    head.forward = lambda x: x
    assert liger_ce._is_tp_sharded_full_head(head)

    # Plain FSDP2 ("dp",) DTensor without a "tp" mesh dim must be rejected.
    head._parameters["weight"] = _FakeCudaDPWeight()
    assert not liger_ce._is_tp_sharded_full_head(head)
    head._parameters["weight"] = _FakeCudaTPWeight()
    assert liger_ce._is_tp_sharded_full_head(head)

    # Sharded-output (non-gather) TP linear must be rejected.
    setattr(head, TP_OUTPUT_SHARD_SIZE_ATTR, 2)
    assert not liger_ce._is_tp_sharded_full_head(head)
    delattr(head, TP_OUTPUT_SHARD_SIZE_ATTR)
    assert liger_ce._is_tp_sharded_full_head(head)

    # FSDP2-wrapped, hooked (forward or backward), or PEFT-wrapped head must be rejected.
    head.unshard = lambda: None
    assert not liger_ce._is_tp_sharded_full_head(head)
    delattr(head, "unshard")
    h = head.register_forward_hook(lambda _m, _i, o: o)
    assert not liger_ce._is_tp_sharded_full_head(head)
    h.remove()
    hb = head.register_full_backward_hook(lambda _m, _gi, _go: None)
    assert not liger_ce._is_tp_sharded_full_head(head)
    hb.remove()
    head.base_layer = nn.Linear(8, 8, bias=False)
    assert not liger_ce._is_tp_sharded_full_head(head)

    # Multi-shard parallel open on CPU loads bit-exact tensors across 4 shards and fails fast when a shard is missing.
    torch.manual_seed(31)
    expected = {f"w{i}": torch.randn(4, 8, dtype=torch.bfloat16) for i in range(4)}
    wmap = {}
    for i, (k, t) in enumerate(expected.items()):
        sf = f"shard_{i}.safetensors"
        save_file({k: t}, str(tmp_path / sf))
        wmap[k] = sf

    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            for k, t in expected.items():
                setattr(self, k, nn.Parameter(torch.empty(t.shape, device="meta", dtype=t.dtype)))

    m = _M()
    plans = [WeightPlan(WeightAction.REPLICATE, wmap[k], k, k) for k in expected]
    SafetensorsWeightLoader(str(tmp_path), wmap, device="cpu").load_into_model(m, plans, dtype=torch.bfloat16)
    for k, t in expected.items():
        assert torch.equal(getattr(m, k).data, t)

    wmap_bad = {**wmap, "w3": "missing_shard.safetensors"}
    plans_bad = [WeightPlan(WeightAction.REPLICATE, wmap_bad[k], k, k) for k in expected]
    with pytest.raises(FileNotFoundError):
        SafetensorsWeightLoader(str(tmp_path), wmap_bad, device="cpu").load_into_model(_M(), plans_bad)


def test_extract_tp_colwise_group_accepts_local_linears_and_rejects_unsafe():
    """_extract_tp_colwise_group accepts bias-free, hook-free, ungathered 1-D Shard(0) local_linears colwise linears
    sharing one TP group, and rejects gathered, hooked, biased, 2-D FSDP+TP, mismatched-group, or plain linears."""

    class Shard:
        def __init__(self, dim: int):
            self.dim = dim

    class Replicate:
        pass

    class _FakeGroup:
        pass

    class _FakeMesh:
        def __init__(self, group, *, ndim: int = 1, size: int = 2):
            self._group = group
            self.ndim = ndim
            self._size = size

        def size(self) -> int:
            return self._size

        def get_group(self):
            return self._group

    class _FakeDTensorWeight(torch.Tensor):
        @staticmethod
        def __new__(cls, local: torch.Tensor, mesh, placements, *, is_cuda: bool = True):
            obj = torch.Tensor._make_subclass(cls, local, require_grad=local.requires_grad)
            obj._local_tensor = local
            obj.device_mesh = mesh
            obj.placements = placements
            obj._fake_is_cuda = is_cuda
            return obj

        @property
        def is_cuda(self) -> bool:
            return self._fake_is_cuda

        def to_local(self) -> torch.Tensor:
            return self._local_tensor

    class _FakeCudaInput:
        is_cuda = True
        dtype = torch.bfloat16

    class _FakeSumGrad:
        @staticmethod
        def apply(x, group):
            return x

    def _make_fake_local_fwd():
        # Match local_linears.py's module name + SumGradAcrossGroup global contract without importing torch.distributed.
        ns = {"SumGradAcrossGroup": _FakeSumGrad}
        exec("def forward(linear, x):\n    return x\n", ns)
        fn = ns["forward"]
        fn.__module__ = "halo.distributed.tensor_parallel.local_linears"
        return fn

    g1, g2 = _FakeGroup(), _FakeGroup()
    m1 = _FakeMesh(g1, ndim=1, size=2)
    m2 = _FakeMesh(g2, ndim=1, size=2)
    m2d = _FakeMesh(g1, ndim=2, size=2)
    fwd_fn = _make_fake_local_fwd()

    shard0 = (Shard(0),)

    def _build_proj(mesh=m1, placements=shard0, *, shard_size=2, bias=False, local_fwd=True, is_cuda=True):
        lin = nn.Linear(8, 4, bias=bias, dtype=torch.bfloat16)
        local = lin.weight.detach().clone().requires_grad_(True)
        lin._parameters["weight"] = _FakeDTensorWeight(local, mesh, placements, is_cuda=is_cuda)
        if local_fwd:
            lin.forward = MethodType(fwd_fn, lin)
        if shard_size is not None:
            setattr(lin, TP_OUTPUT_SHARD_SIZE_ATTR, shard_size)
        return lin, local

    x_cuda = _FakeCudaInput()
    p1, l1 = _build_proj()
    p2, l2 = _build_proj()
    res = family._extract_tp_colwise_group(x_cuda, (p1, p2))
    assert res is not None
    sg, grp, lws = res
    assert sg is _FakeSumGrad and grp is g1 and len(lws) == 2 and lws[0] is l1 and lws[1] is l2

    # Rejects CPU input, CPU weight, gathered colwise (shard_size=1), bias, hooks, 2-D FSDP+TP mesh,
    # Shard(1)/Replicate, mismatched TP group, mismatched mesh size, and non-local_linears forward.
    assert family._extract_tp_colwise_group(torch.zeros(2, 8, dtype=torch.bfloat16), (p1, p2)) is None
    assert family._extract_tp_colwise_group(x_cuda, (p1, _build_proj(is_cuda=False)[0])) is None
    assert family._extract_tp_colwise_group(x_cuda, (p1, _build_proj(shard_size=1)[0])) is None
    assert family._extract_tp_colwise_group(x_cuda, (p1, _build_proj(bias=True)[0])) is None
    assert family._extract_tp_colwise_group(x_cuda, (p1, _build_proj(mesh=m2d)[0])) is None
    assert family._extract_tp_colwise_group(x_cuda, (p1, _build_proj(placements=(Shard(1),))[0])) is None
    assert family._extract_tp_colwise_group(x_cuda, (p1, _build_proj(placements=(Replicate(),))[0])) is None
    assert family._extract_tp_colwise_group(x_cuda, (p1, _build_proj(mesh=m2)[0])) is None
    assert family._extract_tp_colwise_group(x_cuda, (p1, _build_proj(mesh=_FakeMesh(g1, size=4))[0])) is None
    assert family._extract_tp_colwise_group(x_cuda, (p1, _build_proj(local_fwd=False)[0])) is None

    h = p2.register_forward_hook(lambda _m, _i, o: o)
    try:
        assert family._extract_tp_colwise_group(x_cuda, (p1, p2)) is None
    finally:
        h.remove()


def test_ulysses_cp_skips_fa4_varlen_and_fused_stacked_linear_backward_parity(monkeypatch):
    """CP Ulysses wrappers suppress dead FA4 varlen warmups, and _FusedStackedLinear backward (mm + addmm_, zero
    w_cat) matches unfused F.linear across non-contiguous grad_out and mixed requires_grad."""
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(torch.bfloat16).train()
    model.config._attn_implementation = "flash_attention_4"
    for mod in model.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            mod.config._attn_implementation = "flash_attention_4"

    class _DummyUlyssesAttention(nn.Module):
        def __init__(self, inner: nn.Module):
            super().__init__()
            self.inner = inner

    layers = model.model.language_model.layers
    layers[0].self_attn = _DummyUlyssesAttention(layers[0].self_attn)
    cute_cp = install_compile_counting_cute(monkeypatch)
    warm_fa4_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert cute_cp.compiled
    assert not any(k.varlen and k.causal for k in cute_cp.compiled), (
        "CP Ulysses model must skip dead causal FA4 varlen warmups"
    )
    assert any(k.varlen and not k.causal for k in cute_cp.compiled), (
        "vision tower must still warm non-causal FA4 varlen when has_images is not False"
    )

    # _FusedStackedLinear backward parity (zero w_cat via mm + addmm_).
    torch.manual_seed(31)
    for req_x in (True, False):
        x0 = torch.randn(2, 5, 16, dtype=torch.float32)
        ws0 = [torch.randn(d, 16, dtype=torch.float32) for d in (12, 4, 4, 12)]
        cot_raw = torch.randn(5, 2, 32, dtype=torch.float32).transpose(0, 1)  # non-contiguous [2, 5, 32]
        assert not cot_raw.is_contiguous()

        xr = x0.clone().requires_grad_(req_x)
        wsr = [w.clone().requires_grad_(i != 1) for i, w in enumerate(ws0)]
        out_r = torch.cat([torch.nn.functional.linear(xr, w) for w in wsr], dim=-1)
        (out_r * cot_raw).sum().backward()

        xf = x0.clone().requires_grad_(req_x)
        wsf = [w.clone().requires_grad_(i != 1) for i, w in enumerate(ws0)]
        out_f = family._FusedStackedLinear.apply(xf, *wsf)
        (out_f * cot_raw).sum().backward()

        torch.testing.assert_close(out_f, out_r, rtol=1e-5, atol=1e-5)
        if req_x:
            torch.testing.assert_close(xf.grad, xr.grad, rtol=1e-5, atol=1e-5)
        for wf, wr in zip(wsf, wsr, strict=True):
            if wr.grad is None:
                assert wf.grad is None
            else:
                torch.testing.assert_close(wf.grad, wr.grad, rtol=1e-5, atol=1e-5)


def test_extract_tp_vocab_parallel_head_accepts_and_rejects():
    """_extract_tp_vocab_parallel_head accepts bias-free 1-D Shard(0) local_linears CUDA bf16/fp32 heads and
    rejects biased, 2-D FSDP+TP, non-Shard(0), world<2, non-divisible, fp16, hooked, or non-local_linears heads."""

    class Shard:
        def __init__(self, dim: int):
            self.dim = dim

    class Replicate:
        pass

    class _FakeDist:
        class ReduceOp:
            SUM = "sum"

        @staticmethod
        def all_gather_into_tensor(*_a, **_kw):
            pass

        @staticmethod
        def all_reduce(*_a, **_kw):
            pass

    class _FakeGroup:
        pass

    class _FakeMesh:
        def __init__(self, group, *, ndim: int = 1, size: int = 2, rank: int = 1, names=("tp",)):
            self._group = group
            self.ndim = ndim
            self._size = size
            self._rank = rank
            self.mesh_dim_names = names

        def size(self) -> int:
            return self._size

        def get_local_rank(self) -> int:
            return self._rank

        def get_group(self):
            return self._group

    class _FakeCudaLocal(torch.Tensor):
        @staticmethod
        def __new__(cls, raw: torch.Tensor, *, is_cuda: bool = True):
            obj = torch.Tensor._make_subclass(cls, raw, require_grad=raw.requires_grad)
            obj._fake_is_cuda = is_cuda
            return obj

        @property
        def is_cuda(self) -> bool:
            return self._fake_is_cuda

    class _FakeDTensorW(torch.Tensor):
        @staticmethod
        def __new__(cls, local: torch.Tensor, mesh, placements, *, is_cuda: bool = True):
            obj = torch.Tensor._make_subclass(cls, local, require_grad=local.requires_grad)
            obj._local_tensor = local
            obj.device_mesh = mesh
            obj.placements = placements
            obj._fake_is_cuda = is_cuda
            return obj

        @property
        def is_cuda(self) -> bool:
            return self._fake_is_cuda

        def to_local(self) -> torch.Tensor:
            return self._local_tensor

    def _make_local_fwd():
        ns = {"dist": _FakeDist}
        exec("def forward(linear, x):\n    return x\n", ns)
        fn = ns["forward"]
        fn.__module__ = "halo.distributed.tensor_parallel.local_linears"
        return fn

    grp = _FakeGroup()
    m1 = _FakeMesh(grp, ndim=1, size=2, rank=1)
    fwd_fn = _make_local_fwd()

    shard0 = (Shard(0),)

    def _build_head(
        *,
        out_features: int = 16,
        local_rows: int = 8,
        dtype: torch.dtype = torch.bfloat16,
        mesh=m1,
        placements=shard0,
        bias: bool = False,
        local_fwd: bool = True,
        is_cuda: bool = True,
    ):
        head = nn.Linear(8, out_features, bias=bias, dtype=dtype)
        local = _FakeCudaLocal(torch.empty((local_rows, 8), dtype=dtype), is_cuda=is_cuda)
        head._parameters["weight"] = _FakeDTensorW(local, mesh, placements, is_cuda=is_cuda)
        if local_fwd:
            head.forward = MethodType(fwd_fn, head)
        return head, local

    ok_head, ok_local = _build_head()
    extracted = liger_ce._extract_tp_vocab_parallel_head(ok_head)
    assert extracted is not None
    d_mod, g_out, r_out, w_out, wl_out = extracted
    assert d_mod is _FakeDist and g_out is grp and r_out == 1 and w_out == 2 and wl_out is ok_local

    assert liger_ce._extract_tp_vocab_parallel_head(_build_head(bias=True)[0]) is None
    assert liger_ce._extract_tp_vocab_parallel_head(_build_head(dtype=torch.float16)[0]) is None
    assert liger_ce._extract_tp_vocab_parallel_head(_build_head(is_cuda=False)[0]) is None
    assert liger_ce._extract_tp_vocab_parallel_head(_build_head(local_fwd=False)[0]) is None
    assert liger_ce._extract_tp_vocab_parallel_head(_build_head(local_rows=7)[0]) is None
    assert liger_ce._extract_tp_vocab_parallel_head(_build_head(placements=(Shard(1),))[0]) is None
    assert liger_ce._extract_tp_vocab_parallel_head(_build_head(placements=(Replicate(),))[0]) is None
    assert (
        liger_ce._extract_tp_vocab_parallel_head(_build_head(mesh=_FakeMesh(grp, ndim=2, names=("dp", "tp")))[0])
        is None
    )
    assert liger_ce._extract_tp_vocab_parallel_head(_build_head(mesh=_FakeMesh(grp, size=1))[0]) is None


def test_zero_copy_storage_aliasing_and_fused_multi_proj_linear_parity():
    """``_can_alias_cat_dim0`` / ``_try_alias_cat_dim0_no_grad`` detect contiguous back-to-back storages zero-copy,
    and ``_FusedMultiProjLinear`` / ``_FusedStackedLinear`` match eager ``F.linear`` forward & backward on both
    contiguous and non-contiguous weight groups."""
    torch.manual_seed(31)
    backing = torch.randn(48, 16, dtype=torch.float32)
    w_q = backing[0:16].requires_grad_(True)
    w_k = backing[16:24].requires_grad_(True)
    w_v = backing[24:32].requires_grad_(True)
    w_g = backing[32:48].requires_grad_(True)
    w_sep = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)

    assert family._can_alias_cat_dim0(w_q, w_k, w_v, w_g)
    assert family._can_alias_cat_dim0(w_q, w_k, w_v)
    assert not family._can_alias_cat_dim0(w_q, w_v)
    assert not family._can_alias_cat_dim0(w_q, w_k, w_v, w_sep)
    # Under grad-enabled context, _try_alias_cat_dim0_no_grad refuses to alias.
    assert family._try_alias_cat_dim0_no_grad(w_q, w_k) is None
    with torch.no_grad():
        aliased = family._try_alias_cat_dim0_no_grad(w_q, w_k, w_v, w_g)
        assert aliased is not None
        assert aliased.data_ptr() == w_q.data_ptr()
        assert torch.equal(aliased, backing)

    # Parity for both all-contiguous 4-way and mixed 3-contiguous + 1-separate groups.
    for group in ((w_q, w_k, w_v, w_g), (w_q, w_k, w_v, w_sep)):
        x_a = torch.randn(3, 5, 16, dtype=torch.float32, requires_grad=True)
        x_b = x_a.detach().clone().requires_grad_(True)
        ws_a = [w.detach().clone().requires_grad_(True) for w in group]
        ws_b = [w.detach().clone().requires_grad_(True) for w in group]
        # Re-back contiguous slices onto one shared flat buffer for ws_a when testing the contiguous group.
        if group[-1] is w_g:
            flat_a = torch.cat([w.detach() for w in ws_a], dim=0)
            flat_b = flat_a.clone()
            off = 0
            ws_a, ws_b = [], []
            for w in group:
                r = w.shape[0]
                ws_a.append(flat_a[off : off + r].requires_grad_(True))
                ws_b.append(flat_b[off : off + r].requires_grad_(True))
                off += r
            assert family._can_alias_cat_dim0(*ws_a)

        outs_fused = family._FusedMultiProjLinear.apply(x_a, *ws_a)
        outs_ref = tuple(torch.nn.functional.linear(x_b, w) for w in ws_b)
        g_outs = [torch.randn_like(o) for o in outs_ref]
        sum(torch.sum(o * g) for o, g in zip(outs_fused, g_outs, strict=True)).backward()
        sum(torch.sum(o * g) for o, g in zip(outs_ref, g_outs, strict=True)).backward()
        for o_f, o_r in zip(outs_fused, outs_ref, strict=True):
            assert torch.allclose(o_f, o_r, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x_a.grad, x_b.grad, atol=1e-5, rtol=1e-5)
        for wa, wb in zip(ws_a, ws_b, strict=True):
            assert torch.allclose(wa.grad, wb.grad, atol=1e-5, rtol=1e-5)

        # Also verify _FusedStackedLinear parity (zero-copy alias when contiguous, mm+addmm_ when separated).
        x_s1 = x_a.detach().clone().requires_grad_(True)
        x_s2 = x_a.detach().clone().requires_grad_(True)
        ws_s1 = [w.detach().clone().requires_grad_(True) for w in group]
        ws_s2 = [w.detach().clone().requires_grad_(True) for w in group]
        if group[-1] is w_g:
            flat_s1 = torch.cat([w.detach() for w in ws_s1], dim=0)
            off = 0
            ws_s1 = []
            for w in group:
                r = w.shape[0]
                ws_s1.append(flat_s1[off : off + r].requires_grad_(True))
                off += r
        packed_s1 = family._FusedStackedLinear.apply(x_s1, *ws_s1)
        packed_s2 = torch.cat([torch.nn.functional.linear(x_s2, w) for w in ws_s2], dim=-1)
        g_packed = torch.randn_like(packed_s2)
        (packed_s1 * g_packed).sum().backward()
        (packed_s2 * g_packed).sum().backward()
        assert torch.allclose(packed_s1, packed_s2, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x_s1.grad, x_s2.grad, atol=1e-5, rtol=1e-5)
        for wa, wb in zip(ws_s1, ws_s2, strict=True):
            assert torch.allclose(wa.grad, wb.grad, atol=1e-5, rtol=1e-5)

    # Frozen weights + unused output (grad=None) in _FusedMultiProjLinear.
    x_frz = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)
    x_frz_ref = x_frz.detach().clone().requires_grad_(True)
    wf1, wf2 = w_q.detach(), w_sep.detach()
    o1, _o2 = family._FusedMultiProjLinear.apply(x_frz, wf1, wf2)
    r1 = torch.nn.functional.linear(x_frz_ref, wf1)
    g1 = torch.randn_like(r1)
    (o1 * g1).sum().backward()
    (r1 * g1).sum().backward()
    assert torch.allclose(o1, r1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_frz.grad, x_frz_ref.grad, atol=1e-5, rtol=1e-5)


def test_wave24_intra_fsdp_chain_unpad_hooks_and_inkling_probe_gate():
    """Intra-FSDP2-unit chaining allows trainable norms inside one shared FSDPParamGroup on dynamically subclassed
    FSDP2 layers while refusing cross-unit, reshard-after-forward, split-norm, or non-FSDP-hooked boundaries;
    scoped_unpad_logits_to_keep propagates verified_hooks_root; and _uses_async_mask_probe gates mask probes strictly
    to Inkling2 and Gemma-4 sliding flex attention."""
    family.apply_muse_glimmer_patches()
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(torch.bfloat16)
    lm = model.model.language_model
    l0, l1, l2 = lm.layers[0], lm.layers[1], lm.layers[2]

    # Simulate PyTorch FSDP2's dynamic subclassing (FSDPMuseGlimmerTextDecoderLayer).
    fsdp_layer_cls = type("FSDPMuseGlimmerTextDecoderLayer", (MuseGlimmerTextDecoderLayer,), {})
    l0.__class__ = fsdp_layer_cls
    l1.__class__ = fsdp_layer_cls
    l2.__class__ = fsdp_layer_cls

    shared_group = SimpleNamespace(modules=(l0, l1), _reshard_after_forward=False)
    shared_state = SimpleNamespace(_fsdp_param_group=shared_group)
    other_state = SimpleNamespace(_fsdp_param_group=SimpleNamespace(modules=(l2,), _reshard_after_forward=False))

    l0._get_fsdp_state = lambda: shared_state
    l1._get_fsdp_state = lambda: shared_state
    l2._get_fsdp_state = lambda: other_state
    assert family._same_fsdp_param_group(l0, l1) is True
    assert family._same_fsdp_param_group(l1, l2) is False

    # Verify _can_chain_boundary accepts FSDP2-subclassed layers with trainable norms and halo.distributed.fsdp hooks.
    h_dim = l0.post_feedforward_layernorm.weight.shape[0]
    fake_cuda = SimpleNamespace(is_cuda=True, device=torch.device("cuda:0"), dtype=torch.bfloat16, shape=(1, 4, h_dim))
    orig_pw, orig_nw = l0.post_feedforward_layernorm._parameters["weight"], l1.input_layernorm._parameters["weight"]
    fake_w = SimpleNamespace(
        is_cuda=True, device=torch.device("cuda:0"), dtype=torch.bfloat16, ndim=1, shape=(h_dim,), requires_grad=True
    )
    l0.post_feedforward_layernorm.__dict__["weight"] = fake_w
    l1.input_layernorm.__dict__["weight"] = fake_w
    try:

        def _halo_fsdp_hook(*_a, **_k):
            return None

        _halo_fsdp_hook.__module__ = "halo.distributed.fsdp"
        h_handle = l0.register_forward_pre_hook(_halo_fsdp_hook)
        try:
            assert family._is_fsdp_hook(_halo_fsdp_hook) is True
            assert family._can_chain_boundary(l0, l1, fake_cuda) is True
            assert family._can_chain_boundary(l1, l2, fake_cuda) is False

            # reshard_after_forward=True refuses intra-unit chaining.
            shared_group._reshard_after_forward = True
            assert family._can_chain_boundary(l0, l1, fake_cuda) is False
            shared_group._reshard_after_forward = False

            # Custom forward override on subclass refuses chaining.
            custom_cls = type(
                "CustomMuseGlimmerLayer",
                (MuseGlimmerTextDecoderLayer,),
                {"forward": lambda self, *a, **k: a[0]},
            )
            l0.__class__ = custom_cls
            try:
                assert family._can_chain_boundary(l0, l1, fake_cuda) is False
            finally:
                l0.__class__ = fsdp_layer_cls

            # Non-FSDP user hook refuses chaining.
            def _user_hook(*_a, **_k):
                return None

            _user_hook.__module__ = "my_custom_profiler"
            assert family._is_fsdp_hook(_user_hook) is False
            u_handle = l1.register_forward_pre_hook(_user_hook)
            try:
                assert family._can_chain_boundary(l0, l1, fake_cuda) is False
            finally:
                u_handle.remove()
        finally:
            h_handle.remove()
    finally:
        l0.post_feedforward_layernorm.__dict__.pop("weight", None)
        l1.input_layernorm.__dict__.pop("weight", None)
        l0.post_feedforward_layernorm._parameters["weight"] = orig_pw
        l1.input_layernorm._parameters["weight"] = orig_nw

    # scoped_unpad_logits_to_keep propagates verified_hooks_root to both root and root.language_model.
    assert backend_setup.is_unpad_subtree_hooks_verified(lm) is False
    with backend_setup.scoped_unpad_logits_to_keep(4, allow_packed_tail=True, verified_hooks_root=model.model):
        assert backend_setup.is_unpad_subtree_hooks_verified(model.model) is True
        assert backend_setup.is_unpad_subtree_hooks_verified(lm) is True
        assert backend_setup.is_unpad_subtree_hooks_verified(l0) is False
    assert backend_setup.is_unpad_subtree_hooks_verified(lm) is False

    # _uses_async_mask_probe rejects Muse Glimmer FA2/SDPA and accepts Inkling2 and Gemma-4 sliding flex.
    assert liger_ce._uses_async_mask_probe(model) is False
    fake_ink = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(_attn_implementation=INKLING2_RELATIVE_FLEX))
    )
    fake_gemma = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(_attn_implementation=SDPA_FLEX_SLIDING))
    )
    assert liger_ce._uses_async_mask_probe(fake_ink) is True
    assert liger_ce._uses_async_mask_probe(fake_gemma) is True


def test_wave25_zero_expand_rotary_turn_marker_cache_and_fd_header(tmp_path):
    """Wave 25 CPU checks: zero-expand gather_unpad_rotary bit-exactness, bounded per-tokenizer whitespace cache
    in ends_with_terminator (with vocab-size invalidation), and fd-based parse_safetensors_header parity."""
    # 1. Zero-expand gather_unpad_rotary matches expand+reshape+index_select bit-for-bit for both [1, S, D] and [B, S, D].
    torch.manual_seed(25)
    bsz, seq, dim = 4, 16, 8
    indices = torch.tensor([0, 3, 15, 17, 31, 32, 48, 63], dtype=torch.int64)
    cos_b1 = torch.randn(1, seq, dim)
    sin_b1 = torch.randn(1, seq, dim)
    g_cos, g_sin = backend_setup.gather_unpad_rotary((cos_b1, sin_b1), indices, bsz, seq)
    ref_cos = cos_b1.expand(bsz, seq, dim).reshape(bsz * seq, dim).index_select(0, indices).unsqueeze(0)
    ref_sin = sin_b1.expand(bsz, seq, dim).reshape(bsz * seq, dim).index_select(0, indices).unsqueeze(0)
    assert torch.equal(g_cos, ref_cos)
    assert torch.equal(g_sin, ref_sin)

    cos_full = torch.randn(bsz, seq, dim)
    sin_full = torch.randn(bsz, seq, dim)
    g_cos2, g_sin2 = backend_setup.gather_unpad_rotary((cos_full, sin_full), indices, bsz, seq)
    assert torch.equal(g_cos2, cos_full.reshape(bsz * seq, dim).index_select(0, indices).unsqueeze(0))
    assert torch.equal(g_sin2, sin_full.reshape(bsz * seq, dim).index_select(0, indices).unsqueeze(0))

    # 2. ends_with_terminator caches per (id(backend), vocab_size) and invalidates when vocab_size grows.
    class _FakeBackend:
        def __init__(self, n: int):
            self.n = n

        def get_vocab_size(self, with_added_tokens: bool = True) -> int:
            return self.n

    class _FakeTok:
        def __init__(self):
            self.backend_tokenizer = _FakeBackend(100)
            self.calls = 0
            self.ws_ids = {9}

        def decode(self, ids):
            self.calls += 1
            return "\n" if ids[0] in self.ws_ids else "x"

    tok = _FakeTok()
    eos = frozenset({2})
    assert turn_markers.ends_with_terminator([5, 2, 9, 9], tok, eos) is True
    assert tok.calls == 1
    assert turn_markers.ends_with_terminator([5, 2, 9], tok, eos) is True
    assert tok.calls == 1  # cached whitespace hit
    assert turn_markers.ends_with_terminator([5, 7, 9], tok, eos) is False
    assert tok.calls == 2
    # Growing vocab invalidates the cache key.
    tok.backend_tokenizer.n = 101
    tok.ws_ids.clear()
    assert turn_markers.ends_with_terminator([5, 2, 9], tok, eos) is False
    assert tok.calls == 3

    # 3. parse_safetensors_header(path, fd=raw_fd) matches path-based parse bit-for-bit.
    shard = tmp_path / "w.safetensors"
    save_file({"a": torch.arange(12, dtype=torch.float32), "b": torch.zeros((2, 3), dtype=torch.bfloat16)}, str(shard))
    hdr_path = parse_safetensors_header(str(shard))
    raw_fd = os.open(str(shard), os.O_RDONLY)
    try:
        hdr_fd = parse_safetensors_header(str(shard), fd=raw_fd)
    finally:
        os.close(raw_fd)
    assert hdr_path is not None and hdr_fd == hdr_path


def test_wave26_two_phase_fa4_pack_gqa_domain_rope_min_batch_and_forward_cache(monkeypatch):
    """Wave 26F CPU checks: two-phase FA4 warmup (unique Phase-1 fwd_units before Phase-2 bwd_units), variable-shape
    pack_gqa domain narrowing, min_batch_size > 1 RoPE pruning, and monkeypatch-safe _layer_type_uses_raw_forward."""
    # 1. Two-phase FA4 warmup runs unique forward units first, then backward units, with zero mid-run compiles.
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(torch.bfloat16).train()
    model.config._attn_implementation = "flash_attention_4"
    for mod in model.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            mod.config._attn_implementation = "flash_attention_4"

    recorded_batches: list[list[str]] = []
    orig_coord = backend_setup.run_coordinated_warmup_units

    def _spy_coord(units, **kwargs):
        recorded_batches.append([k for k, _ in units])
        return orig_coord(units, **kwargs)

    monkeypatch.setattr(backend_setup, "run_coordinated_warmup_units", _spy_coord)
    cute = install_compile_counting_cute(monkeypatch)
    with warmup_hints_scope(has_images=False, needs_no_grad=False):
        warm_fa4_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert len(recorded_batches) == 2
    fwd_keys, bwd_keys = recorded_batches
    assert fwd_keys and all(":fwd:" in k or ":ng:" in k for k in fwd_keys)
    assert len(fwd_keys) == len(set(fwd_keys))
    assert bwd_keys and all(":bwd:" in k for k in bwd_keys)
    assert any(k.backward for k in cute.compiled) and any(not k.backward and k.lse for k in cute.compiled)

    # 2. Variable-shape _resolve_fixed_shape_pack_gqa_choices narrows iff heuristic agrees on all reachable (b, s).
    fake_iface = SimpleNamespace(_bwd_pack_gqa_heuristic=lambda batch_size, seqlen_q, num_heads, num_heads_kv: True)
    fake_cute = SimpleNamespace(interface=fake_iface)
    fake_fa = SimpleNamespace(cute=fake_cute)
    monkeypatch.setitem(sys.modules, "flash_attn", fake_fa)
    monkeypatch.setitem(sys.modules, "flash_attn.cute", fake_cute)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", fake_iface)

    scope_var = KernelWarmupScope(warm_short_rows=True)
    hints_var = SimpleNamespace(max_batch_size=8, max_seq_len=2048)
    assert backend_setup._resolve_fixed_shape_pack_gqa_choices(
        ("0", "1"),
        heads=32,
        kv_heads=2,
        head_dim=128,
        causal=True,
        use_varlen=False,
        has_ulysses_cp=False,
        scope=scope_var,
        hints=hints_var,
        window=None,
        warmup_length=2056,
    ) == ("1",)
    # Disagreement across reachable sequence lengths keeps ("0", "1").
    fake_iface._bwd_pack_gqa_heuristic = lambda batch_size, seqlen_q, num_heads, num_heads_kv: seqlen_q > 512
    assert backend_setup._resolve_fixed_shape_pack_gqa_choices(
        ("0", "1"),
        heads=32,
        kv_heads=2,
        head_dim=128,
        causal=True,
        use_varlen=False,
        has_ulysses_cp=False,
        scope=scope_var,
        hints=hints_var,
        window=None,
        warmup_length=2056,
    ) == ("0", "1")

    # 3. Fixed-batch min_batch_size > 1 prunes dead b=1 RoPE variant unless per_row_position_ids=True.
    assert spark_kernels._resolve_rope_warmup_batches(4, 4, None) == (2,)
    assert spark_kernels._resolve_rope_warmup_batches(4, 4, True) == (1,)
    assert spark_kernels._resolve_rope_warmup_batches(4, None, None) == (1, 2)
    assert spark_kernels._resolve_rope_warmup_batches(1, 1, None) == (1,)

    # 4. _layer_type_uses_raw_forward caches dynamic FSDP subclassing and invalidates on monkeypatch.
    layer_cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    family.apply_muse_glimmer_patches()

    class _DynSub(layer_cls):
        pass

    assert family._layer_type_uses_raw_forward(_DynSub, family._RAW_DECODER_LAYER_FORWARD) is True
    assert family._layer_type_uses_raw_forward(_DynSub, family._RAW_DECODER_LAYER_FORWARD) is True
    _DynSub.forward = lambda self, *a, **kw: None  # type: ignore[method-assign]
    assert family._layer_type_uses_raw_forward(_DynSub, family._RAW_DECODER_LAYER_FORWARD) is False


def test_non_reentrant_terminal_skip_and_flash_replay_parity(monkeypatch):
    """Non-reentrant ``NonReentrantSkipFwdLinear``, ``_FusedSingleProjLoRA(skip_fwd=True)``, and
    ``run_replayed_direct_flash`` preserve exact saved-tensor symmetry and gradients while skipping Pass-2 work."""
    torch.manual_seed(42)
    x0 = torch.randn(2, 4, 16, dtype=torch.float32)
    w0 = torch.randn(12, 16, dtype=torch.float32)
    cot = torch.randn(2, 4, 12, dtype=torch.float32)

    # 1. NonReentrantSkipFwdLinear under use_reentrant=False matches eager F.linear exactly, including detect_anomaly.
    proj_ref = nn.Linear(16, 12, bias=False)
    proj_nr = nn.Linear(16, 12, bias=False)
    with torch.no_grad():
        proj_ref.weight.copy_(w0)
        proj_nr.weight.copy_(w0)
    xr = x0.clone().requires_grad_(True)
    out_r = proj_ref(xr)
    (out_r * cot).sum().backward()

    ckpt_nr = gc_mod.scoped_checkpoint_func(functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False))
    x_nr = x0.clone().requires_grad_(True)
    seen_skips: list[bool] = []

    def _run_nr(inp: torch.Tensor) -> torch.Tensor:
        scope = gc_mod.active_recompute_scope()
        assert scope is not None and not scope.is_reentrant
        skip = scope.is_recompute and torch.is_grad_enabled() and not torch.is_anomaly_enabled()
        seen_skips.append(skip)
        return rt.linear_or_skip_non_reentrant(proj_nr, inp, skip_fwd=skip)

    out_nr = ckpt_nr(_run_nr, x_nr)
    (out_nr * cot).sum().backward()
    assert seen_skips == [False, True]
    torch.testing.assert_close(out_nr, out_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_nr.grad, xr.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(proj_nr.weight.grad, proj_ref.weight.grad, rtol=1e-5, atol=1e-5)

    # Anomaly detection enabled only on backward must still pass non-reentrant saved-tensor check without CheckpointError.
    proj_nr.weight.grad = None
    x_an = x0.clone().requires_grad_(True)
    out_an = ckpt_nr(_run_nr, x_an)
    with torch.autograd.detect_anomaly():
        (out_an * cot).sum().backward()
    torch.testing.assert_close(x_an.grad, xr.grad, rtol=1e-5, atol=1e-5)

    # 2. _FusedSingleProjLoRA(skip_fwd=True) under use_reentrant=False matches skip_fwd=False bit-for-bit.
    wa0 = torch.randn(4, 16, dtype=torch.float32)
    wb0 = torch.randn(12, 4, dtype=torch.float32)
    x_lr = x0.clone().requires_grad_(True)
    wa_r = wa0.clone().requires_grad_(True)
    wb_r = wb0.clone().requires_grad_(True)
    out_lr = family._FusedSingleProjLoRA.apply(x_lr, w0, wa_r, wb_r, 0.5, False)
    (out_lr * cot).sum().backward()

    x_ls = x0.clone().requires_grad_(True)
    wa_s = wa0.clone().requires_grad_(True)
    wb_s = wb0.clone().requires_grad_(True)

    def _run_lora(inp: torch.Tensor) -> torch.Tensor:
        scope = gc_mod.active_recompute_scope()
        assert scope is not None
        return family._FusedSingleProjLoRA.apply(inp, w0, wa_s, wb_s, 0.5, scope.is_recompute)

    out_ls = ckpt_nr(_run_lora, x_ls)
    (out_ls * cot).sum().backward()
    torch.testing.assert_close(out_ls, out_lr, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_ls.grad, x_lr.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wa_s.grad, wa_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wb_s.grad, wb_r.grad, rtol=1e-5, atol=1e-5)

    # 3. _ensure_layer_recompute_scope wraps unscoped gradient_checkpointing_func idempotently.
    dummy_layer = nn.Module()
    dummy_layer.gradient_checkpointing = True
    dummy_layer._gradient_checkpointing_func = functools.partial(
        torch.utils.checkpoint.checkpoint, use_reentrant=False
    )
    family._ensure_layer_recompute_scope(dummy_layer)
    assert getattr(dummy_layer._gradient_checkpointing_func, "_ep_scoped", False) is True
    wrapped = dummy_layer._gradient_checkpointing_func
    family._ensure_layer_recompute_scope(dummy_layer)
    assert dummy_layer._gradient_checkpointing_func is wrapped

    # 4. Non-reentrant run_replayed_direct_flash calls flash_fn ONCE when lease granted and TWICE when denied.
    q0 = torch.randn(1, 8, 2, 8, dtype=torch.float32)
    k0 = torch.randn(1, 8, 2, 8, dtype=torch.float32)
    v0 = torch.randn(1, 8, 2, 8, dtype=torch.float32)
    cot_a = torch.randn_like(q0)
    flash_calls = 0

    def _fake_flash(q, k, v, **kw):
        nonlocal flash_calls
        flash_calls += 1
        out = q + 0.5 * k + 0.25 * v
        lse = torch.zeros(q.shape[0], q.shape[2], q.shape[1], dtype=torch.float32)
        return (out, lse) if kw.get("return_lse") else out

    def _fake_fa4_bwd(q, k, v, out, dout, lse, scale, causal, dropout, **_kw):
        return dout.clone(), 0.5 * dout, 0.25 * dout

    monkeypatch.setattr(backend_setup, "_replay_flash_backward_fn", lambda impl: _fake_fa4_bwd)
    monkeypatch.setattr(backend_setup, "_can_replay_direct_flash", lambda *_a, **_kw: (False, None, None, None, None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    released: list[int] = []

    class _FakeLease:
        def release(self):
            released.append(1)

    mod = nn.Module()
    call_kw = {"softmax_scale": 0.25, "causal": True, "deterministic": False}
    for grant_lease, expected_calls in ((True, 1), (False, 2)):
        flash_calls = 0
        released.clear()
        monkeypatch.setattr(
            backend_setup,
            "reserve_recompute_replay_bytes",
            (lambda *_a, **_kw: _FakeLease()) if grant_lease else (lambda *_a, **_kw: None),
        )
        q_in = q0.clone().requires_grad_(True)
        k_in = k0.clone().requires_grad_(True)
        v_in = v0.clone().requires_grad_(True)

        def _run_attn(qq, kk, vv):
            return backend_setup.run_replayed_direct_flash(
                mod, "flash_attention_4", _fake_flash, qq, kk, vv, call_kw, min_seq_len=1
            )

        out_a = ckpt_nr(_run_attn, q_in, k_in, v_in)
        (out_a * cot_a).sum().backward()
        assert flash_calls == expected_calls
        assert len(released) == (1 if grant_lease else 0)
        torch.testing.assert_close(q_in.grad, cot_a)
        torch.testing.assert_close(k_in.grad, 0.5 * cot_a)
        torch.testing.assert_close(v_in.grad, 0.25 * cot_a)


def test_muse_glimmer_non_reentrant_same_arity_proj_replay(monkeypatch):
    """Non-reentrant (``use_reentrant=False, debug=True``) Pass-1->Pass-2 replay for ``NonReentrantReplayLinear``,
    ``_FusedStackedLinear``, ``_FusedMultiProjLinear``, ``_FusedContigMultiProjLinear``, ``_FusedMultiProjLoRA``
    (with 2-byte zero stubs), and ``_FusedSingleProjLoRA`` skips Pass-2 GEMMs with exact gradient parity, and
    ``ReplayLinear`` handles stride-0 broadcast gradients."""
    torch.manual_seed(17)
    ckpt_nr = gc_mod.scoped_checkpoint_func(
        functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False, debug=True)
    )
    x0 = torch.randn(2, 4, 16, dtype=torch.float32)
    w1_0 = torch.randn(12, 16, dtype=torch.float32)
    w2_0 = torch.randn(8, 16, dtype=torch.float32)

    # 1. NonReentrantReplayLinear skips F.linear in Pass 2 and matches eager gradients.
    proj_ref = nn.Linear(16, 12, bias=False)
    proj_nr = nn.Linear(16, 12, bias=False)
    with torch.no_grad():
        proj_ref.weight.copy_(w1_0)
        proj_nr.weight.copy_(w1_0)
    xr = x0.clone().requires_grad_(True)
    cot = torch.randn(2, 4, 12, dtype=torch.float32)
    out_r = proj_ref(xr)
    (out_r * cot).sum().backward()

    linear_calls = 0
    orig_linear = torch.nn.functional.linear

    def _counting_linear(*args, **kwargs):
        nonlocal linear_calls
        linear_calls += 1
        return orig_linear(*args, **kwargs)

    saved_box: dict[str, torch.Tensor] = {}
    x_nr = x0.clone().requires_grad_(True)

    def _run_nr_replay(inp: torch.Tensor) -> torch.Tensor:
        scope = gc_mod.active_recompute_scope()
        assert scope is not None
        if not scope.is_recompute:
            out = rt.linear_or_replay_non_reentrant(proj_nr, inp, replay_out=None)
            saved_box["out"] = out.detach()
            return out
        return rt.linear_or_replay_non_reentrant(proj_nr, inp, replay_out=saved_box["out"])

    monkeypatch.setattr(torch.nn.functional, "linear", _counting_linear)
    out_nr = ckpt_nr(_run_nr_replay, x_nr)
    (out_nr * cot).sum().backward()
    monkeypatch.setattr(torch.nn.functional, "linear", orig_linear)
    assert linear_calls == 1
    torch.testing.assert_close(out_nr, out_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_nr.grad, xr.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(proj_nr.weight.grad, proj_ref.weight.grad, rtol=1e-5, atol=1e-5)

    # 2. ReplayLinear.backward handles stride-0 broadcast grad_out cleanly.
    x_b = x0.clone().requires_grad_(True)
    w_b = w1_0.clone().requires_grad_(True)
    out_b = rt.ReplayLinear.apply(x_b, w_b, out_r.detach())
    grad_bcast = torch.tensor([[[1.5]]], dtype=torch.float32).expand_as(out_b)
    assert 0 in grad_bcast.stride()
    out_b.backward(grad_bcast)
    x_b_ref = x0.clone().requires_grad_(True)
    w_b_ref = w1_0.clone().requires_grad_(True)
    torch.nn.functional.linear(x_b_ref, w_b_ref).backward(grad_bcast.contiguous())
    torch.testing.assert_close(x_b.grad, x_b_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w_b.grad, w_b_ref.grad, rtol=1e-5, atol=1e-5)

    # 3. _FusedStackedLinear & _FusedMultiProjLinear & _FusedContigMultiProjLinear (with None stub) under debug=True.
    for cls, stub_mask in (
        (family._FusedStackedLinear, None),
        (family._FusedMultiProjLinear, (False, False)),
        (family._FusedContigMultiProjLinear, (True, False)),
    ):
        xr = x0.clone().requires_grad_(True)
        w1r, w2r = w1_0.clone().requires_grad_(True), w2_0.clone().requires_grad_(True)
        outr = cls.apply(xr, w1r, w2r)
        if isinstance(outr, tuple):
            c1, c2 = torch.randn_like(outr[0]), torch.randn_like(outr[1])
            ((outr[0] * c1).sum() + (outr[1] * c2).sum()).backward()
        else:
            c0 = torch.randn_like(outr)
            (outr * c0).sum().backward()

        stash: dict = {}
        xp = x0.clone().requires_grad_(True)
        w1p, w2p = w1_0.clone().requires_grad_(True), w2_0.clone().requires_grad_(True)

        def _run_fused(inp, a, b, _cls=cls, _stash=stash, _mask=stub_mask):
            scope = gc_mod.active_recompute_scope()
            assert scope is not None
            spec = ("replay", _stash) if scope.is_recompute else ("stash", _stash, _mask)
            with family._scoped_proj_replay(spec):
                outs = _cls.apply(inp, a, b)
            return outs if isinstance(outs, tuple) else (outs,)

        linear_calls = 0
        monkeypatch.setattr(torch.nn.functional, "linear", _counting_linear)
        outp = ckpt_nr(_run_fused, xp, w1p, w2p)
        if stub_mask is not None:
            ((outp[0] * c1).sum() + (outp[1] * c2).sum()).backward()
        else:
            (outp[0] * c0).sum().backward()
        monkeypatch.setattr(torch.nn.functional, "linear", orig_linear)
        assert stash.get("used") is True
        assert linear_calls == (1 if stub_mask is None else 2)
        torch.testing.assert_close(xp.grad, xr.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(w1p.grad, w1r.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(w2p.grad, w2r.grad, rtol=1e-5, atol=1e-5)

    # 4. _FusedMultiProjLoRA (with frozen sibling + 2-byte zero stub) and _FusedSingleProjLoRA under debug=True.
    wa1_0 = torch.randn(4, 16, dtype=torch.float32)
    wb1_0 = torch.randn(12, 4, dtype=torch.float32)
    wf_0 = torch.randn(8, 16, dtype=torch.float32)
    xr = x0.clone().requires_grad_(True)
    wa_r, wb_r = wa1_0.clone().requires_grad_(True), wb1_0.clone().requires_grad_(True)
    o1r, o2r = family._FusedMultiProjLoRA.apply(xr, (0.5,), 1, w1_0, wa_r, wb_r, wf_0)
    c1, c2 = torch.randn_like(o1r), torch.randn_like(o2r)
    ((o1r * c1).sum() + (o2r * c2).sum()).backward()

    stash_ml: dict = {}
    xp = x0.clone().requires_grad_(True)
    wa_p, wb_p = wa1_0.clone().requires_grad_(True), wb1_0.clone().requires_grad_(True)

    def _run_ml(inp, wa, wb):
        scope = gc_mod.active_recompute_scope()
        assert scope is not None
        spec = ("replay", stash_ml) if scope.is_recompute else ("stash", stash_ml, (True, False))
        with family._scoped_proj_replay(spec):
            return family._FusedMultiProjLoRA.apply(inp, (0.5,), 1, w1_0, wa, wb, wf_0)

    linear_calls = 0
    monkeypatch.setattr(torch.nn.functional, "linear", _counting_linear)
    o1p, o2p = ckpt_nr(_run_ml, xp, wa_p, wb_p)
    ((o1p * c1).sum() + (o2p * c2).sum()).backward()
    monkeypatch.setattr(torch.nn.functional, "linear", orig_linear)
    assert stash_ml.get("used") is True
    assert linear_calls == 3  # Pass 1 only (h_all + base + frozen); 0 in Pass 2!
    torch.testing.assert_close(xp.grad, xr.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wa_p.grad, wa_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wb_p.grad, wb_r.grad, rtol=1e-5, atol=1e-5)

    xr = x0.clone().requires_grad_(True)
    wa_r, wb_r = wa1_0.clone().requires_grad_(True), wb1_0.clone().requires_grad_(True)
    osr = family._FusedSingleProjLoRA.apply(xr, w1_0, wa_r, wb_r, 0.5, False)
    (osr * c1).sum().backward()
    stash_sl: dict = {}
    xp = x0.clone().requires_grad_(True)
    wa_p, wb_p = wa1_0.clone().requires_grad_(True), wb1_0.clone().requires_grad_(True)

    def _run_sl(inp, wa, wb):
        scope = gc_mod.active_recompute_scope()
        assert scope is not None
        spec = ("replay", stash_sl) if scope.is_recompute else ("stash", stash_sl)
        with family._scoped_proj_replay(spec):
            return family._FusedSingleProjLoRA.apply(inp, w1_0, wa, wb, 0.5, False)

    linear_calls = 0
    monkeypatch.setattr(torch.nn.functional, "linear", _counting_linear)
    osp = ckpt_nr(_run_sl, xp, wa_p, wb_p)
    (osp * c1).sum().backward()
    monkeypatch.setattr(torch.nn.functional, "linear", orig_linear)
    assert stash_sl.get("used") is True
    assert linear_calls == 2  # Pass 1 only (h + base); 0 in Pass 2!
    torch.testing.assert_close(xp.grad, xr.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wa_p.grad, wa_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wb_p.grad, wb_r.grad, rtol=1e-5, atol=1e-5)


def test_tiny_kv_pair_fusion_contig_and_lora_parity(monkeypatch):
    """Fusing adjacent tiny (k, v) projections matches independent F.linear + LoRA and returns contiguous outputs,
    while skipping non-aliased weight cat below the L2-spill floor."""
    torch.manual_seed(29)
    bsz, seq, hidden = 2, 48, 256
    dq, dk, dv, dg = 128, 16, 16, 128
    x0 = torch.randn(bsz, seq, hidden, dtype=torch.float32)
    ws = [torch.randn(d, hidden, dtype=torch.float32) for d in (dq, dk, dv, dg)]
    cs = [torch.randn(bsz, seq, d, dtype=torch.float32) for d in (dq, dk, dv, dg)]

    # Below the 32 MiB L2-spill floor, non-aliased tiny pair weights must not pay torch.cat copy.
    assert family._try_fuse_tiny_pair_w(ws[1], ws[2], x0.nbytes) is None
    # Exercise the fused pair path explicitly for Full-SFT & LoRA parity.
    monkeypatch.setattr(family, "_TINY_PAIR_CAT_MIN_X_BYTES", 0)
    assert family._try_fuse_tiny_pair_w(ws[1], ws[2], x0.nbytes * 2) is not None

    # 1. Full-SFT _FusedContigMultiProjLinear
    x_ref = x0.clone().requires_grad_(True)
    ws_ref = [w.clone().requires_grad_(True) for w in ws]
    outs_ref = tuple(torch.nn.functional.linear(x_ref, w) for w in ws_ref)
    sum((o * c).sum() for o, c in zip(outs_ref, cs, strict=True)).backward()

    x_fus = x0.clone().requires_grad_(True)
    ws_fus = [w.clone().requires_grad_(True) for w in ws]
    outs_fus = family._FusedContigMultiProjLinear.apply(x_fus, *ws_fus)
    assert all(o.is_contiguous() for o in outs_fus)
    sum((o * c).sum() for o, c in zip(outs_fus, cs, strict=True)).backward()

    for o_f, o_r in zip(outs_fus, outs_ref, strict=True):
        torch.testing.assert_close(o_f, o_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_fus.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    for w_f, w_r in zip(ws_fus, ws_ref, strict=True):
        assert w_f.grad is not None and w_f.grad.is_contiguous()
        torch.testing.assert_close(w_f.grad, w_r.grad, rtol=1e-5, atol=1e-5)

    # 2. LoRA _FusedMultiProjLoRA
    rank = 8
    scales = (0.5, 1.0, 0.25, 1.0)
    as0 = [torch.randn(rank, hidden, dtype=torch.float32) for _ in range(4)]
    bs0 = [torch.randn(d, rank, dtype=torch.float32) for d in (dq, dk, dv, dg)]

    xl_ref = x0.clone().requires_grad_(True)
    as_ref = [a.clone().requires_grad_(True) for a in as0]
    bs_ref = [b.clone().requires_grad_(True) for b in bs0]
    ol_ref = tuple(
        torch.nn.functional.linear(xl_ref, w)
        + s * torch.nn.functional.linear(torch.nn.functional.linear(xl_ref, a), b)
        for w, a, b, s in zip(ws, as_ref, bs_ref, scales, strict=True)
    )
    sum((o * c).sum() for o, c in zip(ol_ref, cs, strict=True)).backward()

    xl_fus = x0.clone().requires_grad_(True)
    as_fus = [a.clone().requires_grad_(True) for a in as0]
    bs_fus = [b.clone().requires_grad_(True) for b in bs0]
    ol_fus = family._FusedMultiProjLoRA.apply(xl_fus, scales, 0, *ws, *as_fus, *bs_fus)
    assert all(o.is_contiguous() for o in ol_fus)
    sum((o * c).sum() for o, c in zip(ol_fus, cs, strict=True)).backward()

    for o_f, o_r in zip(ol_fus, ol_ref, strict=True):
        torch.testing.assert_close(o_f, o_r, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(xl_fus.grad, xl_ref.grad, rtol=1e-4, atol=1e-4)
    for a_f, a_r in zip(as_fus, as_ref, strict=True):
        torch.testing.assert_close(a_f.grad, a_r.grad, rtol=1e-4, atol=1e-4)
    for b_f, b_r in zip(bs_fus, bs_ref, strict=True):
        torch.testing.assert_close(b_f.grad, b_r.grad, rtol=1e-4, atol=1e-4)


def test_cudagraph_guards_zero_cache_and_o_proj_token_floor(monkeypatch):
    family.apply_muse_glimmer_patches()
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float().train()
    backbone = model.model.language_model
    orig_attn_impl = backbone.config._attn_implementation
    backbone.config._attn_implementation = "flash_attention_3"
    layers = backbone.layers[: backbone.config.num_hidden_layers]

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    hs = torch.zeros((1, 16, backbone.config.hidden_size)).as_subclass(_FakeCudaTensor)
    cos = torch.ones((1, 16, backbone.config.head_dim)).as_subclass(_FakeCudaTensor)
    sin = torch.zeros((1, 16, backbone.config.head_dim)).as_subclass(_FakeCudaTensor)
    masks = {"full_attention": None, "sliding_attention": None}

    monkeypatch.setenv("HALO_MUSE_GLIMMER_CUDAGRAPH", "1")
    monkeypatch.setattr(family, "get_global_world_size", lambda: 1)
    monkeypatch.setattr(family, "is_cuda_stream_capturing", lambda: False)
    assert family._can_cudagraph_glimmer_trunk(backbone, layers, hs, (cos, sin), None, True, masks, None, False, {})

    # Reject env off, multi-GPU, TP, unpad, varlen, packed position_ids, token limit, FSDP, ckpt, hooks, dropout.
    monkeypatch.setenv("HALO_MUSE_GLIMMER_CUDAGRAPH", "0")
    assert not family._can_cudagraph_glimmer_trunk(
        backbone, layers, hs, (cos, sin), None, True, masks, None, False, {}
    )
    monkeypatch.setenv("HALO_MUSE_GLIMMER_CUDAGRAPH", "1")

    monkeypatch.setattr(family, "get_global_world_size", lambda: 2)
    assert not family._can_cudagraph_glimmer_trunk(
        backbone, layers, hs, (cos, sin), None, True, masks, None, False, {}
    )
    monkeypatch.setattr(family, "get_global_world_size", lambda: 1)

    assert not family._can_cudagraph_glimmer_trunk(backbone, layers, hs, (cos, sin), None, True, masks, None, True, {})
    assert not family._can_cudagraph_glimmer_trunk(
        backbone, layers, hs, (cos, sin), None, True, masks, torch.arange(16), False, {}
    )
    assert not family._can_cudagraph_glimmer_trunk(
        backbone, layers, hs, (cos, sin), None, True, masks, None, False, {"cu_seq_lens_q": torch.tensor([0, 16])}
    )
    packed_pos = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]])
    assert not family._can_cudagraph_glimmer_trunk(
        backbone, layers, hs, (cos, sin), packed_pos, False, masks, None, False, {}
    )
    unpacked_pos = torch.arange(16).unsqueeze(0)
    assert family._can_cudagraph_glimmer_trunk(
        backbone, layers, hs, (cos, sin), unpacked_pos, False, masks, None, False, {}
    )

    big_hs = torch.zeros((1, family._GLIMMER_CUDAGRAPH_MAX_TOKENS + 1, 8)).as_subclass(_FakeCudaTensor)
    assert not family._can_cudagraph_glimmer_trunk(
        backbone, layers, big_hs, (cos, sin), None, True, masks, None, False, {}
    )

    layers[0].gradient_checkpointing = True
    assert not family._can_cudagraph_glimmer_trunk(
        backbone, layers, hs, (cos, sin), None, True, masks, None, False, {}
    )
    layers[0].gradient_checkpointing = False

    monkeypatch.setattr(layers[0], "_get_fsdp_state", lambda: object(), raising=False)
    assert not family._can_cudagraph_glimmer_trunk(
        backbone, layers, hs, (cos, sin), None, True, masks, None, False, {}
    )
    monkeypatch.delattr(layers[0], "_get_fsdp_state")

    h = layers[0].self_attn.register_forward_hook(lambda _m, _i, o: o)
    try:
        assert not family._can_cudagraph_glimmer_trunk(
            backbone, layers, hs, (cos, sin), None, True, masks, None, False, {}
        )
    finally:
        h.remove()

    layers[0].self_attn.attention_dropout = 0.1
    assert not family._can_cudagraph_glimmer_trunk(
        backbone, layers, hs, (cos, sin), None, True, masks, None, False, {}
    )
    layers[0].self_attn.attention_dropout = 0.0
    assert not family._can_cudagraph_glimmer_trunk(
        backbone, layers, hs, (cos, sin), None, True, masks, None, False, {"dropout": 0.1}
    )

    # In-flight guard refuses second replay while a prior graphed backward has not executed yet.
    g_state = {"in_flight": False, "in_flight_ref": None}
    w_param = torch.randn(4, 4, requires_grad=True)
    x_in = torch.randn(1, 4)
    out1 = family._run_graphed_callable_guarded(g_state, lambda a, _c, _s: a @ w_param, x_in, cos, sin)
    assert out1 is not None and g_state["in_flight"] is True
    assert family._run_graphed_callable_guarded(g_state, lambda a, _c, _s: a @ w_param, x_in, cos, sin) is None
    out1.sum().backward()
    assert g_state["in_flight"] is False
    out2 = family._run_graphed_callable_guarded(g_state, lambda a, _c, _s: a @ w_param, x_in, cos, sin)
    assert out2 is not None
    out2.sum().backward()

    # o_proj backward recompute stays disabled below _O_PROJ_RECOMP_MIN_TOKENS (8192).
    assert family._O_PROJ_RECOMP_MIN_TOKENS == 8192
    backbone.config._attn_implementation = orig_attn_impl
    seen_capture_o: list[bool] = []
    orig_attn_fwd = layers[0].self_attn.forward
    monkeypatch.setattr(
        layers[0].self_attn,
        "forward",
        lambda *a, **kw: (
            seen_capture_o.append(bool(getattr(family._o_proj_src_tls, "capture_active", False))),
            orig_attn_fwd(*a, **kw),
        )[1],
    )
    small_x = torch.randn(1, 8, backbone.config.hidden_size, requires_grad=True)
    pos_emb = backbone.rotary_emb(small_x, torch.arange(8).unsqueeze(0))
    layers[0](small_x, position_embeddings=pos_emb)
    assert seen_capture_o == [False]

    # _cached_zero_1 must not cache tensors allocated during CUDA stream capture.
    family._zero_1_cache.clear()
    fake_dev = SimpleNamespace(type="cuda")
    monkeypatch.setattr(family, "is_cuda_stream_capturing", lambda: True)
    monkeypatch.setattr(torch, "zeros", lambda shape, device=None, dtype=None: torch.empty(shape, dtype=dtype).zero_())
    z_cap = family._cached_zero_1(fake_dev, torch.float32)  # type: ignore[arg-type]
    assert z_cap.shape == (1, 1) and len(family._zero_1_cache) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
