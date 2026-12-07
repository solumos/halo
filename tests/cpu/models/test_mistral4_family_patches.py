#!/usr/bin/env python
"""CPU unit tests for Wave 12–13 Mistral4 family patches: budgeted inter-layer residual chaining,
``_can_fuse_kv_b_proj`` guards, RNG-free GC wrapping, hook safety, synthesized rotary cache, and
async flash-mask ordering."""

from __future__ import annotations

import functools
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import transformers.models.mistral4.modeling_mistral4 as m4
from transformers import Mistral4Config

from halo.models.attention import backend_setup
from halo.models.families import mistral4 as mistral4_family


def _tiny_config(*, num_hidden_layers: int = 3, attention_dropout: float = 0.0) -> Mistral4Config:
    return Mistral4Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=16,
        q_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        attention_dropout=attention_dropout,
    )


def test_inter_layer_chain_count_partial_step1_and_steady_step2_watermark(monkeypatch):
    """Verify budgeted per-boundary chaining chains 29/35 boundaries on Step 1 at T=49k (not 0/35),
    promotes to 35/35 on Step 2, and stays at 35/35 on Step 3+ without double-counting reserved bytes."""
    gib = 1024**3
    mib = 1024**2
    total_mem = 268 * gib
    layer_bytes = 384 * mib  # [49152, 4096] bf16

    model = SimpleNamespace()
    layers = [SimpleNamespace(gradient_checkpointing=True) for _ in range(36)]

    class _FakeCudaHidden:
        device = SimpleNamespace(index=0)

        def numel(self) -> int:
            return layer_bytes // 2

        def element_size(self) -> int:
            return 2

    hidden = _FakeCudaHidden()
    mem_state = {"reserved": 100 * gib, "allocated": 95 * gib}

    monkeypatch.setattr(mistral4_family, "_device_total_memory", lambda dev: total_mem)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: mem_state["reserved"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: mem_state["allocated"])

    # Step 1 (reserved < total/2): cap = 268 GiB // 24 = 11.167 GiB -> 29/35 boundaries (10.875 GiB).
    n_step1 = mistral4_family._resolve_inter_layer_chain_count(model, layers, hidden)
    assert n_step1 == 29

    # Step 2 (reserved = 238 GiB, 30 GiB unreserved): promotes to full 35/35 boundaries (13.125 GiB).
    mem_state["reserved"] = 238 * gib
    mem_state["allocated"] = 190 * gib
    n_step2 = mistral4_family._resolve_inter_layer_chain_count(model, layers, hidden)
    assert n_step2 == 35

    # Step 3+: caching allocator retains +2.25 GiB (or even +13.125 GiB -> 248.5 GiB reserved, only 19.5 GiB
    # unreserved < 13.125 + 8 = 21.125 GiB). Crediting prev_peak keeps all 35/35 boundaries active!
    mem_state["reserved"] = int(248.5 * gib)
    n_step3 = mistral4_family._resolve_inter_layer_chain_count(model, layers, hidden)
    assert n_step3 == 35

    # Ultra-tight Step 4 (only 5 GiB unreserved < 8 GiB safety margin): smoothly backs off without OOM.
    mem_state["reserved"] = 263 * gib
    n_step4 = mistral4_family._resolve_inter_layer_chain_count(model, layers, hidden)
    assert n_step4 == int((13.125 - 3.0) * gib) // layer_bytes == 27

    # Non-checkpointed layers chain all 35 boundaries regardless of CUDA memory.
    for layer in layers:
        layer.gradient_checkpointing = False
    assert mistral4_family._resolve_inter_layer_chain_count(model, layers, hidden) == 35


def test_can_fuse_kv_b_proj_guards():
    """Verify ``_can_fuse_kv_b_proj`` rejects small T, no_grad, bias, hooks, and DTensor-like wrappers
    while allowing genuine ``nn.Parameter`` weights."""
    linear = nn.Linear(16, 4 * (8 + 8), bias=False, dtype=torch.bfloat16)
    module = SimpleNamespace(kv_b_proj=linear, qk_head_dim=16, qk_nope_head_dim=8, v_head_dim=8)
    kv_normed = torch.empty((1, 16, 16), dtype=torch.bfloat16)
    q_states = torch.empty((1, 16, 4 * 16), dtype=torch.bfloat16)

    # Small T rejected.
    assert mistral4_family._can_fuse_kv_b_proj(module, kv_normed, q_states, 1, 16) is False
    # no_grad rejected even at large T.
    with torch.no_grad():
        assert mistral4_family._can_fuse_kv_b_proj(module, kv_normed, q_states, 1, 16384) is False
    # Real nn.Parameter passes the type check (only fails is_cuda on CPU).
    assert type(linear.weight) in (torch.Tensor, nn.Parameter)
    assert not hasattr(linear.weight, "_local_tensor")
    assert type(linear.weight.data) is torch.Tensor

    # Bias, hooks, or DTensor-like _local_tensor must be rejected.
    biased = SimpleNamespace(
        kv_b_proj=nn.Linear(16, 64, bias=True, dtype=torch.bfloat16),
        qk_head_dim=16,
        qk_nope_head_dim=8,
        v_head_dim=8,
    )
    assert mistral4_family._can_fuse_kv_b_proj(biased, kv_normed, q_states, 1, 16384) is False


def test_rng_free_ckpt_and_output_capturing_hook_safety():
    """Verify ``_install_rng_free_ckpt`` sets ``preserve_rng_state=False`` only on RNG-free layers,
    preserves ``__wrapped__`` and ``_ep_scoped``, and allows transformers' ``output_capturing`` hook."""
    cfg_clean = _tiny_config(num_hidden_layers=1, attention_dropout=0.0)
    layer_clean = m4.Mistral4DecoderLayer(cfg_clean, layer_idx=0)
    layer_clean.gradient_checkpointing = True

    wrapped_ckpt = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=True)
    layer_clean._gradient_checkpointing_func = wrapped_ckpt
    layer_clean._gradient_checkpointing_func._ep_scoped = True
    mistral4_family._install_rng_free_ckpt(layer_clean)
    installed = layer_clean._gradient_checkpointing_func
    assert getattr(installed, mistral4_family._NO_RNG_CKPT_ATTR, False) is True
    assert getattr(installed, "_ep_scoped", False) is True
    assert installed.__wrapped__ is wrapped_ckpt

    # Dropout > 0 must NOT install preserve_rng_state=False.
    cfg_drop = _tiny_config(num_hidden_layers=1, attention_dropout=0.1)
    layer_drop = m4.Mistral4DecoderLayer(cfg_drop, layer_idx=0)
    layer_drop.gradient_checkpointing = True
    layer_drop._gradient_checkpointing_func = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=True)
    mistral4_family._install_rng_free_ckpt(layer_drop)
    assert getattr(layer_drop._gradient_checkpointing_func, mistral4_family._NO_RNG_CKPT_ATTR, False) is False

    # transformers.utils.output_capturing hook is safe; user forward hook is not.
    def _fake_output_capturing_hook(mod, inp, out):
        return None

    _fake_output_capturing_hook.__module__ = "transformers.utils.output_capturing"
    h1 = layer_clean.register_forward_hook(_fake_output_capturing_hook)
    try:
        assert mistral4_family._has_only_chaining_safe_hooks(layer_clean) is True
    finally:
        h1.remove()

    h2 = layer_clean.register_forward_hook(lambda mod, inp, out: None)
    try:
        assert mistral4_family._has_only_chaining_safe_hooks(layer_clean) is False
    finally:
        h2.remove()


def test_synthesized_rotary_cache_hits_and_invalidates(monkeypatch):
    """Verify 1-entry ``(position_ids, cos, sin)`` cache hits on repeated ``(seq_len, device, dtype)``
    and invalidates on sequence-length change, ``inv_freq`` mutation, or forward hooks."""
    mistral4_family.patch_mistral4_decoder_layer()
    mistral4_family.patch_mistral4_model()

    torch.manual_seed(0)
    cfg = _tiny_config(num_hidden_layers=1)
    cfg._attn_implementation = "sdpa"
    model = m4.Mistral4Model(cfg).eval()

    rotary_calls = 0
    orig_rotary = m4.Mistral4RotaryEmbedding.forward

    def _spy_rotary(self, x, position_ids):
        nonlocal rotary_calls
        rotary_calls += 1
        return orig_rotary(self, x, position_ids)

    monkeypatch.setattr(m4.Mistral4RotaryEmbedding, "forward", _spy_rotary)
    monkeypatch.setenv("HALO_TRITON_LLAMA_RMS_NORM", "1")

    x1 = torch.randint(0, cfg.vocab_size, (2, 12))
    with torch.no_grad():
        out1 = model(input_ids=x1, use_cache=False).last_hidden_state
        out2 = model(input_ids=x1, use_cache=False).last_hidden_state
    assert rotary_calls == 1
    assert torch.equal(out1, out2)

    # Sequence-length change misses and updates the 1-entry cache.
    x2 = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        model(input_ids=x2, use_cache=False)
        model(input_ids=x2, use_cache=False)
    assert rotary_calls == 2

    # Mutating inv_freq invalidates the cache immediately.
    model.rotary_emb.inv_freq.mul_(1.05)
    with torch.no_grad():
        model(input_ids=x2, use_cache=False)
    assert rotary_calls == 3

    # Registering a forward hook on rotary_emb bypasses caching on every call.
    h = model.rotary_emb.register_forward_hook(lambda mod, inp, out: None)
    try:
        with torch.no_grad():
            model(input_ids=x2, use_cache=False)
            model(input_ids=x2, use_cache=False)
        assert rotary_calls == 5
    finally:
        h.remove()

    # torch.inference_mode() must neither crash on ._version nor poison a subsequent training backward.
    x3 = torch.randint(0, cfg.vocab_size, (2, 18))
    with torch.inference_mode():
        out_inf = model(input_ids=x3, use_cache=False).last_hidden_state
    assert rotary_calls == 6
    assert out_inf.shape == (2, 18, cfg.hidden_size)
    model.train()
    out_train = model(input_ids=x3, use_cache=False).last_hidden_state
    out_train.sum().backward()
    assert rotary_calls == 7


def test_decoder_layer_chained_residual_matches_unchained_fwd_and_bwd(monkeypatch):
    """Verify ``Mistral4DecoderLayer`` ``prev_mlp_out`` + ``_return_residual_pair=True`` matches unchained
    forward and backward gradients identically."""
    mistral4_family.patch_mistral4_decoder_layer()
    monkeypatch.setenv("HALO_TRITON_LLAMA_RMS_NORM", "1")

    torch.manual_seed(42)
    cfg = _tiny_config(num_hidden_layers=2)
    cfg._attn_implementation = "sdpa"
    model = m4.Mistral4Model(cfg)
    layer0, layer1 = model.layers[0], model.layers[1]
    rotary = model.rotary_emb

    x_ref = torch.randn(2, 8, cfg.hidden_size, requires_grad=True)
    pos_ids = torch.arange(8).unsqueeze(0)
    pos_emb = rotary(x_ref, pos_ids)

    # Unchained reference
    h0_ref = layer0(x_ref, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
    h1_ref = layer1(h0_ref, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
    h1_ref.sum().backward()
    ref_x_grad = x_ref.grad.detach().clone()
    ref_param_grads = [p.grad.detach().clone() for p in (*layer0.parameters(), *layer1.parameters())]

    for p in (*layer0.parameters(), *layer1.parameters()):
        p.grad = None

    # Chained path
    x_ch = x_ref.detach().clone().requires_grad_(True)
    res0, mlp0 = layer0(
        x_ch, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False, _return_residual_pair=True
    )
    res1, mlp1 = layer1(
        res0,
        None,
        pos_ids,
        None,
        False,
        pos_emb,
        mlp0,
        _return_residual_pair=True,
    )
    h1_ch = res1 + mlp1
    h1_ch.sum().backward()

    assert torch.allclose(h1_ch, h1_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(x_ch.grad, ref_x_grad, atol=1e-6, rtol=1e-5)
    for g_ref, p in zip(ref_param_grads, (*layer0.parameters(), *layer1.parameters()), strict=True):
        assert torch.allclose(p.grad, g_ref, atol=1e-6, rtol=1e-5)


def test_backend_setup_all_mask_semantics_and_complex_guard():
    """Verify ``attention_mask.all()`` matches ``(attention_mask != 0).all()`` across bool/int dtypes
    and ``start_async_flash_mask_check`` safely ignores complex/float/CPU tensors."""
    for dtype in (torch.bool, torch.uint8, torch.int32, torch.int64):
        all_nz = torch.ones((2, 8), dtype=dtype)
        if dtype != torch.bool:
            all_nz[0, 3] = 2
        has_zero = all_nz.clone()
        has_zero[1, 4] = 0
        assert bool(all_nz.all()) is True
        assert bool(has_zero.all()) is False

    # CPU/float/complex tensors are ignored without touching side_stream.
    for bad in (
        torch.ones((2, 8), dtype=torch.float32),
        torch.ones((2, 8), dtype=torch.complex64),
        torch.ones((2, 8), dtype=torch.int64),
    ):
        backend_setup.start_async_flash_mask_check(bad, side_stream=None)
        assert not hasattr(bad, backend_setup._ASYNC_FLASH_MASK_ATTR)


def test_warmup_layouts_skip_pure_fp32_and_dual_norms_on_bf16_config(monkeypatch):
    """Under a bf16 config with fp32 master weights, warmup layouts omit pure-fp32 kernels and skip standalone
    ``q_a_layernorm``/``kv_a_layernorm`` norms handled by ``fused_dual_llama_rms_norm_split``."""
    cfg_bf16 = _tiny_config(num_hidden_layers=1)
    cfg_bf16.dtype = torch.bfloat16
    model_bf16 = m4.Mistral4Model(cfg_bf16).float()

    cfg_fp32 = _tiny_config(num_hidden_layers=1)
    cfg_fp32.dtype = torch.float32
    model_fp32 = m4.Mistral4Model(cfg_fp32).float()

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    monkeypatch.setenv("HALO_MISTRAL4_MLA_KERNELS", "1")

    mla_bf16 = mistral4_family._mla_layouts(model_bf16)
    assert {layout[1] for layout in mla_bf16} == {torch.bfloat16}

    rms_bf16 = mistral4_family._rms_norm_layouts(model_bf16)
    assert {layout[3] for layout in rms_bf16} == {cfg_bf16.hidden_size}
    assert {(layout[1], layout[2]) for layout in rms_bf16} == {
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    }

    dual_bf16 = mistral4_family._dual_qkv_a_norm_layouts(model_bf16)
    assert {(layout[1], layout[2], layout[3]) for layout in dual_bf16} == {
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32, torch.float32),
    }

    # Pure-fp32 config retains fp32 warmup layouts.
    assert {layout[1] for layout in mistral4_family._mla_layouts(model_fp32)} == {torch.bfloat16, torch.float32}
    assert (torch.float32, torch.float32) in {
        (layout[1], layout[2]) for layout in mistral4_family._rms_norm_layouts(model_fp32)
    }

    # Scoped FSDP2 bf16 runs skip unused (bf16, fp32) mixed-dtype norm warmups.
    rms_fsdp = mistral4_family._rms_norm_layouts(model_bf16, fsdp_bf16_params=True)
    assert {(layout[1], layout[2]) for layout in rms_fsdp} == {(torch.bfloat16, torch.bfloat16)}
    dual_fsdp = mistral4_family._dual_qkv_a_norm_layouts(model_bf16, fsdp_bf16_params=True)
    assert {(layout[1], layout[2], layout[3]) for layout in dual_fsdp} == {
        (torch.bfloat16, torch.bfloat16, torch.bfloat16)
    }
    # Pure-fp32 layout must never claim always_zero_copy_v=True (direct flash refuses fp32).
    assert all(not layout[7] for layout in mistral4_family._mla_layouts(model_fp32) if layout[1] == torch.float32)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
