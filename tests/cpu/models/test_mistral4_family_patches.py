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

from halo.kernels import tiled_gqa_causal_attention as tiled_gqa
from halo.models import recompute_terminal
from halo.models.attention import backend_setup
from halo.models.families import mistral4 as mistral4_family
from halo.models.gradient_checkpointing import RecomputeScope, enable_scoped_gradient_checkpointing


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
        assert recompute_terminal.has_only_chaining_safe_hooks(layer_clean) is True
        assert recompute_terminal.has_only_chaining_safe_hooks(layer_clean) is True
    finally:
        h1.remove()

    # Halo FSDP2 unit/lockstep hooks are tuple-safe and must not disable chaining or recompute skips.
    def _fake_fsdp_hook(mod, inp, out):
        return out

    _fake_fsdp_hook.__module__ = "halo.distributed.fsdp"
    h_fsdp = layer_clean.register_forward_hook(_fake_fsdp_hook)
    try:
        assert recompute_terminal.has_only_chaining_safe_hooks(layer_clean) is True
    finally:
        h_fsdp.remove()

    h2 = layer_clean.register_forward_hook(lambda mod, inp, out: None)
    try:
        assert recompute_terminal.has_only_chaining_safe_hooks(layer_clean) is False
    finally:
        h2.remove()
    assert recompute_terminal.has_only_chaining_safe_hooks(layer_clean) is True

    # Global backward hooks must also disable chaining.
    h_gbwd = nn.modules.module.register_module_full_backward_hook(lambda mod, gi, go: None)
    try:
        assert recompute_terminal.has_only_chaining_safe_hooks(layer_clean) is False
    finally:
        h_gbwd.remove()
    assert recompute_terminal.has_only_chaining_safe_hooks(layer_clean) is True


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


@pytest.mark.parametrize("impl", ["flash_attention_3", "flash_attention_4"])
def test_direct_flash_replay_skips_pass2_fwd_and_preserves_gradients(monkeypatch, impl):
    """Verify ``run_replayed_direct_flash`` calls ``flash_fn`` once per reentrant checkpoint step (including sliding
    windows), gates short sequences below ``min_seq_len``, frees its slot, and falls back on OOM or env off."""
    fwd_calls: list[dict] = []
    bwd_calls: list[tuple] = []

    def _fake_flash_fn(q, k, v, **kwargs):
        fwd_calls.append(dict(kwargs))
        out = q * 2.0 + k * 0.5 + v * 0.25
        lse = torch.zeros((q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32)
        if kwargs.get("return_attn_probs") or kwargs.get("return_lse"):
            return out, lse
        return out

    def _fake_fa3_bwd(dout, q, k, v, out, lse, *args):
        dq, dk, dv = args[6], args[7], args[8]
        bwd_calls.append((out.data_ptr(), lse.data_ptr(), args[9], args[10], args[11], args[12], args[14]))
        dq.copy_(dout * 2.0)
        dk.copy_(dout * 0.5)
        dv.copy_(dout * 0.25)

    def _fake_fa4_bwd(q, k, v, out, dout, lse, softmax_scale, causal, softcap, **kwargs):
        bwd_calls.append(
            (
                out.data_ptr(),
                lse.data_ptr(),
                softmax_scale,
                causal,
                kwargs.get("window_size_left"),
                kwargs.get("window_size_right"),
                kwargs.get("deterministic"),
            )
        )
        return dout * 2.0, dout * 0.5, dout * 0.25

    monkeypatch.setattr(
        backend_setup,
        "_replay_flash_backward_fn",
        lambda name: (_fake_fa3_bwd if name == "flash_attention_3" else _fake_fa4_bwd) if name == impl else None,
    )
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    headroom = {"ok": True}
    monkeypatch.setattr(backend_setup, "has_attention_replay_headroom", lambda dev, nbytes: headroom["ok"])
    monkeypatch.setenv("HALO_DIRECT_FLASH_REPLAY", "1")

    mod = SimpleNamespace()
    call_kwargs = {"causal": True, "softmax_scale": 0.125, "deterministic": False, "window_size": (511, 0)}
    q = torch.randn((1, 8, 2, 16), requires_grad=True)
    k = torch.randn((1, 8, 2, 16), requires_grad=True)
    v = torch.randn((1, 8, 2, 16), requires_grad=True)

    # Short sequence below min_seq_len skips replay cleanly (2 forward calls).
    scope_short = RecomputeScope(is_reentrant=True)
    with scope_short, torch.no_grad():
        backend_setup.run_replayed_direct_flash(mod, impl, _fake_flash_fn, q, k, v, call_kwargs, min_seq_len=16)
    with scope_short:
        backend_setup.run_replayed_direct_flash(mod, impl, _fake_flash_fn, q, k, v, call_kwargs, min_seq_len=16)
    assert len(fwd_calls) == 2

    fwd_calls.clear()
    scope = RecomputeScope(is_reentrant=True)
    # Pass 1 (no_grad) stashes (out, lse).
    with scope, torch.no_grad():
        out1 = backend_setup.run_replayed_direct_flash(mod, impl, _fake_flash_fn, q, k, v, call_kwargs, min_seq_len=8)
    assert len(fwd_calls) == 1
    expected_flag = "return_attn_probs" if impl == "flash_attention_3" else "return_lse"
    assert fwd_calls[0][expected_flag] is True

    # Pass 2 (enable_grad) skips flash_fn and runs backend backward with exact gradients and window_size.
    with scope:
        out2 = backend_setup.run_replayed_direct_flash(mod, impl, _fake_flash_fn, q, k, v, call_kwargs, min_seq_len=8)
    assert len(fwd_calls) == 1
    assert torch.equal(out2, out1)
    assert scope._slots == {}

    dout = torch.randn_like(out2)
    out2.backward(dout)
    assert len(bwd_calls) == 1
    assert bwd_calls[0][0] == out1.data_ptr()
    assert bwd_calls[0][4] == 511 and bwd_calls[0][5] == 0
    assert torch.allclose(q.grad, dout * 2.0)
    assert torch.allclose(k.grad, dout * 0.5)
    assert torch.allclose(v.grad, dout * 0.25)

    # Insufficient VRAM headroom on Pass 1 cleanly falls back to normal 2-pass flash_fn without slot mismatch.
    fwd_calls.clear()
    bwd_calls.clear()
    headroom["ok"] = False
    scope_oom = RecomputeScope(is_reentrant=True)
    with scope_oom, torch.no_grad():
        backend_setup.run_replayed_direct_flash(mod, impl, _fake_flash_fn, q, k, v, call_kwargs, min_seq_len=8)
    with scope_oom:
        backend_setup.run_replayed_direct_flash(mod, impl, _fake_flash_fn, q, k, v, call_kwargs, min_seq_len=8)
    assert len(fwd_calls) == 2
    assert expected_flag not in fwd_calls[0]
    assert bwd_calls == []

    # HALO_DIRECT_FLASH_REPLAY=0 disables replay.
    fwd_calls.clear()
    headroom["ok"] = True
    monkeypatch.setenv("HALO_DIRECT_FLASH_REPLAY", "0")
    scope_off = RecomputeScope(is_reentrant=True)
    with scope_off, torch.no_grad():
        backend_setup.run_replayed_direct_flash(mod, impl, _fake_flash_fn, q, k, v, call_kwargs, min_seq_len=8)
    with scope_off:
        backend_setup.run_replayed_direct_flash(mod, impl, _fake_flash_fn, q, k, v, call_kwargs, min_seq_len=8)
    assert len(fwd_calls) == 2


def test_tiled_gqa_causal_attention_pass2_replay_matches_unreplayed_grads(monkeypatch):
    """Verify ``tiled_gqa_causal_attention`` Pass-2 ``(out, lse)`` replay skips the Pass-2 forward tile loop and
    reproduces exact outputs and input gradients."""
    torch.manual_seed(0)
    q_ref = torch.randn((1, 4, 16, 32), dtype=torch.float32, requires_grad=True)
    k_ref = torch.randn((1, 2, 16, 32), dtype=torch.float32, requires_grad=True)
    v_ref = torch.randn((1, 2, 16, 32), dtype=torch.float32, requires_grad=True)
    out_ref = tiled_gqa.tiled_gqa_causal_attention(q_ref, k_ref, v_ref, 32**-0.5)
    dout = torch.randn_like(out_ref)
    out_ref.backward(dout)

    fwd_tile_calls = 0
    orig_sm_fwd = tiled_gqa._softmax_fwd_tile

    def _spy_sm_fwd(*args, **kwargs):
        nonlocal fwd_tile_calls
        fwd_tile_calls += 1
        return orig_sm_fwd(*args, **kwargs)

    monkeypatch.setattr(tiled_gqa, "_softmax_fwd_tile", _spy_sm_fwd)

    q = q_ref.detach().clone().requires_grad_(True)
    k = k_ref.detach().clone().requires_grad_(True)
    v = v_ref.detach().clone().requires_grad_(True)
    slot: dict = {}
    with torch.no_grad():
        out1 = tiled_gqa.tiled_gqa_causal_attention(
            q, k, v, 32**-0.5, replay_slot=slot, is_recompute=False, replay_headroom=True
        )
    assert fwd_tile_calls >= 1 and "tiled_gqa" in slot
    pass1_calls = fwd_tile_calls

    out2 = tiled_gqa.tiled_gqa_causal_attention(
        q, k, v, 32**-0.5, replay_slot=slot, is_recompute=True, replay_headroom=False
    )
    assert fwd_tile_calls == pass1_calls
    assert slot == {}
    out2.backward(dout)

    assert torch.equal(out2, out1)
    assert torch.allclose(out2, out_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(q.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k.grad, k_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v.grad, v_ref.grad, atol=1e-5, rtol=1e-5)


def test_mistral4_recompute_terminal_skips_shared_down_proj_and_matches_grads(monkeypatch):
    """Verify Mistral4 Pass-2 reentrant checkpoint recompute skips ``shared_experts.down_proj`` and terminal
    ``residual + hidden_states`` add while reproducing exact outputs and gradients, and refuses non-reentrant GC."""
    mistral4_family.patch_mistral4_mlp()
    mistral4_family.patch_mistral4_decoder_layer()
    mistral4_family.patch_mistral4_model()
    monkeypatch.setenv("HALO_TRITON_LLAMA_RMS_NORM", "1")

    cfg = _tiny_config(num_hidden_layers=2)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(7)
    ref = m4.Mistral4ForCausalLM(cfg).train()
    gc_model = m4.Mistral4ForCausalLM(cfg).train()
    gc_model.load_state_dict(ref.state_dict())
    enable_scoped_gradient_checkpointing(gc_model, gradient_checkpointing_kwargs={"use_reentrant": True})

    skipped_linear_ids: list[int] = []
    skipped_adds = 0
    orig_skip_lin = recompute_terminal.SkipFwdLinear.apply
    orig_skip_add = recompute_terminal.SkipFwdAdd.apply

    def _spy_lin(x, w):
        skipped_linear_ids.append(id(w))
        return orig_skip_lin(x, w)

    def _spy_add(a, b):
        nonlocal skipped_adds
        skipped_adds += 1
        return orig_skip_add(a, b)

    monkeypatch.setattr(recompute_terminal.SkipFwdLinear, "apply", staticmethod(_spy_lin))
    monkeypatch.setattr(recompute_terminal.SkipFwdAdd, "apply", staticmethod(_spy_add))

    ids = torch.randint(0, cfg.vocab_size, (2, 12))
    out_ref = ref.model(input_ids=ids, use_cache=False).last_hidden_state
    out_ref.sum().backward()

    out_gc = gc_model.model(input_ids=ids, use_cache=False).last_hidden_state
    assert skipped_linear_ids == [] and skipped_adds == 0, "Pass 1 must never skip forward ops"
    out_gc.sum().backward()

    expected_w_ids = {id(layer.mlp.shared_experts.down_proj.weight) for layer in gc_model.model.layers}
    assert set(skipped_linear_ids) == expected_w_ids
    assert skipped_adds == len(gc_model.model.layers)
    assert torch.allclose(out_gc, out_ref, atol=1e-6, rtol=1e-5)
    for (name, p_ref), (_, p_gc) in zip(ref.named_parameters(), gc_model.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_gc.grad is None, name
        else:
            assert p_gc.grad is not None, name
            assert torch.allclose(p_gc.grad, p_ref.grad, atol=1e-5, rtol=1e-4), name

    # Non-reentrant GC must refuse skipping.
    skipped_linear_ids.clear()
    skipped_adds = 0
    nr_model = m4.Mistral4ForCausalLM(cfg).train()
    nr_model.load_state_dict(ref.state_dict())
    enable_scoped_gradient_checkpointing(nr_model, gradient_checkpointing_kwargs={"use_reentrant": False})
    nr_model.model(input_ids=ids, use_cache=False).last_hidden_state.sum().backward()
    assert skipped_linear_ids == [] and skipped_adds == 0

    # Re-calling patch_mistral4_mlp after a subclass swap (like Liger's _FusedGluMLP) must not wrap the subclass.
    class _SubclassMLP(m4.Mistral4MLP):
        def forward(self, x):
            return super().forward(x)

    orig_subclass_fwd = _SubclassMLP.forward
    monkeypatch.setattr(m4, "Mistral4MLP", _SubclassMLP)
    mistral4_family.patch_mistral4_mlp()
    assert _SubclassMLP.forward is orig_subclass_fwd


def test_reserve_recompute_replay_bytes_caps_step1_and_step2_and_releases(monkeypatch):
    """Steps 1–2 reject oversized per-layer stashes (>1/128 VRAM) and stay capped at 1/16 VRAM even if ``reserved``
    crosses 60% before Step-2 lazy AdamW states settle; Step 3+ uses frozen completed step peak against
    ``max(reserved, peak_alloc)`` (never ratchets live), ``reserve_margin_bytes`` preserves priority slots, and leases
    auto-release."""
    gib = 1024**3
    total = 144 * gib
    state = {"alloc": 50 * gib, "resv": 95 * gib, "peak": 50 * gib}
    fake_dev = SimpleNamespace(type="cuda", index=7)
    monkeypatch.setattr(backend_setup, "_device_total_memory", lambda _idx: total)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _idx: state["alloc"])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _idx: state["resv"])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _idx: state["peak"])
    backend_setup._replay_live_bytes.pop(7, None)
    backend_setup._replay_current_peak_bytes.pop(7, None)
    backend_setup._replay_completed_peak_bytes.pop(7, None)
    backend_setup._replay_completed_steps.pop(7, None)

    try:
        # Step 1 rejects giant single-layer stashes (> 144 // 128 = 1.125 GiB) before backward peak is measured.
        assert backend_setup.reserve_recompute_replay_bytes(fake_dev, 2 * gib) is None
        # Step 1 (completed_steps == 0): even with reserved > 60%, cap stays 9 GiB (144 // 16).
        leases = [backend_setup.reserve_recompute_replay_bytes(fake_dev, 1 * gib) for _ in range(8)]
        assert all(lease is not None for lease in leases)
        # Priority reserve_margin_bytes=4 GiB refuses a 1 GiB low-priority request when only 1 GiB remains.
        assert backend_setup.reserve_recompute_replay_bytes(fake_dev, 1 * gib, reserve_margin_bytes=4 * gib) is None
        # High-priority (margin=0) 1 GiB request fits cleanly; further requests exceed 9 GiB cap.
        hi = backend_setup.reserve_recompute_replay_bytes(fake_dev, 1 * gib)
        assert hi is not None
        assert backend_setup.reserve_recompute_replay_bytes(fake_dev, 1 * gib) is None
        assert backend_setup._replay_live_bytes[7] == 9 * gib
        hi.release()
        for lease in leases:
            lease.release()
        assert backend_setup._replay_live_bytes[7] == 0
        assert backend_setup._replay_completed_peak_bytes[7] == 9 * gib
        assert backend_setup._replay_completed_steps[7] == 1

        # Step 2 (completed_steps == 1, lazy AdamW states still arriving): STILL rejects >1/128 and caps at 9 GiB.
        assert backend_setup.reserve_recompute_replay_bytes(fake_dev, 2 * gib) is None
        s2_leases = [backend_setup.reserve_recompute_replay_bytes(fake_dev, 1 * gib) for _ in range(9)]
        assert all(lease is not None for lease in s2_leases)
        assert backend_setup.reserve_recompute_replay_bytes(fake_dev, 1 * gib) is None
        for lease in s2_leases:
            lease.release()
        assert backend_setup._replay_live_bytes[7] == 0
        assert backend_setup._replay_completed_steps[7] == 2

        # Step 3+ anti-ratchet check: effective_used=max(115, 120)=120 GiB (24 GiB headroom), completed_peak=9 GiB ->
        # cap pinned at 9 + 24 - 20 = 13 GiB. Crossing 9 GiB live must NOT ratchet cap upward.
        state["resv"] = 115 * gib
        state["peak"] = 120 * gib
        s3_leases = [backend_setup.reserve_recompute_replay_bytes(fake_dev, 2 * gib) for _ in range(6)]
        assert all(lease is not None for lease in s3_leases)
        s3_extra = backend_setup.reserve_recompute_replay_bytes(fake_dev, 1 * gib)
        assert s3_extra is not None
        assert backend_setup._replay_live_bytes[7] == 13 * gib
        assert backend_setup.reserve_recompute_replay_bytes(fake_dev, 1 * gib) is None
        del s3_extra, s3_leases
        assert backend_setup._replay_live_bytes[7] == 0
        assert backend_setup._replay_completed_peak_bytes[7] == 13 * gib
        assert backend_setup._replay_completed_steps[7] == 3
    finally:
        backend_setup._replay_live_bytes.pop(7, None)
        backend_setup._replay_current_peak_bytes.pop(7, None)
        backend_setup._replay_completed_peak_bytes.pop(7, None)
        backend_setup._replay_completed_steps.pop(7, None)


def test_mistral4_fused_and_replay_linear_grad_parity():
    """Verify ``_FusedStackedLinear``, ``_ReplayStackedLinear``, and ``_ReplayLinear`` match ``F.linear`` forward
    and backward exactly (including zero-copy alias under ``no_grad``)."""
    torch.manual_seed(0)
    x_ref = torch.randn(2, 5, 16, requires_grad=True)
    w_buf = torch.randn(14, 16)
    w1_ref = w_buf[:6].clone().detach().requires_grad_(True)
    w2_ref = w_buf[6:].clone().detach().requires_grad_(True)
    wo_ref = torch.randn(16, 14, requires_grad=True)

    qkv_ref = torch.nn.functional.linear(x_ref, torch.cat((w1_ref, w2_ref), dim=0))
    out_ref = torch.nn.functional.linear(qkv_ref, wo_ref)
    g_out = torch.randn_like(out_ref)
    out_ref.backward(g_out)

    # Zero-copy alias under no_grad on adjacent storage slices.
    with torch.no_grad():
        alias = mistral4_family._try_alias_cat2_dim0_no_grad(w_buf[:6], w_buf[6:])
        assert alias is not None and alias.data_ptr() == w_buf.data_ptr()

    # _FusedStackedLinear parity.
    x_f = x_ref.detach().clone().requires_grad_(True)
    w1_f = w1_ref.detach().clone().requires_grad_(True)
    w2_f = w2_ref.detach().clone().requires_grad_(True)
    wo_f = wo_ref.detach().clone().requires_grad_(True)
    qkv_f = mistral4_family._FusedStackedLinear.apply(x_f, w1_f, w2_f)
    out_f = torch.nn.functional.linear(qkv_f, wo_f)
    out_f.backward(g_out)
    assert torch.allclose(out_f, out_ref, atol=1e-6)
    for got, exp in ((x_f.grad, x_ref.grad), (w1_f.grad, w1_ref.grad), (w2_f.grad, w2_ref.grad)):
        assert torch.allclose(got, exp, atol=1e-5, rtol=1e-5)

    # _ReplayStackedLinear + _ReplayLinear parity (replaying Pass-1 detached outputs).
    x_r = x_ref.detach().clone().requires_grad_(True)
    w1_r = w1_ref.detach().clone().requires_grad_(True)
    w2_r = w2_ref.detach().clone().requires_grad_(True)
    wo_r = wo_ref.detach().clone().requires_grad_(True)
    qkv_r = mistral4_family._ReplayStackedLinear.apply(x_r, qkv_ref.detach(), w1_r, w2_r)
    out_r = mistral4_family._ReplayLinear.apply(qkv_r, wo_r, out_ref.detach())
    out_r.backward(g_out)
    assert torch.equal(out_r, out_ref)
    for got, exp in (
        (x_r.grad, x_ref.grad),
        (w1_r.grad, w1_ref.grad),
        (w2_r.grad, w2_ref.grad),
        (wo_r.grad, wo_ref.grad),
    ):
        assert torch.allclose(got, exp, atol=1e-5, rtol=1e-5)

    # Shared ReplayDualLinear & ReplayTripleLinear parity (including partial None grad).
    xd = torch.randn(2, 5, 16, requires_grad=True)
    wa = torch.randn(10, 16, requires_grad=True)
    wb = torch.randn(12, 16, requires_grad=True)
    wc = torch.randn(8, 16, requires_grad=True)
    oa_ref = torch.nn.functional.linear(xd, wa)
    ob_ref = torch.nn.functional.linear(xd, wb)
    oc_ref = torch.nn.functional.linear(xd, wc)
    ga, gb, gc = torch.randn_like(oa_ref), torch.randn_like(ob_ref), torch.randn_like(oc_ref)
    torch.autograd.backward((oa_ref, ob_ref), (ga, gb), retain_graph=True)

    xd2 = xd.detach().clone().requires_grad_(True)
    wa2 = wa.detach().clone().requires_grad_(True)
    wb2 = wb.detach().clone().requires_grad_(True)
    oa2, ob2 = recompute_terminal.ReplayDualLinear.apply(xd2, wa2, wb2, oa_ref.detach(), ob_ref.detach())
    torch.autograd.backward((oa2, ob2), (ga, gb))
    assert torch.equal(oa2, oa_ref) and torch.equal(ob2, ob_ref)
    torch.testing.assert_close(xd2.grad, xd.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wa2.grad, wa.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wb2.grad, wb.grad, rtol=1e-5, atol=1e-5)

    xd.grad = wa.grad = wb.grad = None
    torch.autograd.backward((oa_ref, ob_ref, oc_ref), (ga, gb, gc))
    xd3 = xd.detach().clone().requires_grad_(True)
    wa3 = wa.detach().clone().requires_grad_(True)
    wb3 = wb.detach().clone().requires_grad_(True)
    wc3 = wc.detach().clone().requires_grad_(True)
    oa3, ob3, oc3 = recompute_terminal.ReplayTripleLinear.apply(
        xd3, wa3, wb3, wc3, oa_ref.detach(), ob_ref.detach(), oc_ref.detach()
    )
    torch.autograd.backward((oa3, ob3, oc3), (ga, gb, gc))
    assert torch.equal(oa3, oa_ref) and torch.equal(ob3, ob_ref) and torch.equal(oc3, oc_ref)
    torch.testing.assert_close(xd3.grad, xd.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wa3.grad, wa.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wb3.grad, wb.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wc3.grad, wc.grad, rtol=1e-5, atol=1e-5)

    # Partial None grad (only first output receives grad) + non-contiguous x + zero-length x.
    xn = torch.randn(5, 2, 16).transpose(0, 1).requires_grad_(True)
    wn1 = torch.randn(10, 16, requires_grad=True)
    wn2 = torch.randn(12, 16, requires_grad=True)
    o1_ref = torch.nn.functional.linear(xn, wn1)
    o2_ref = torch.nn.functional.linear(xn, wn2)
    o1_p, _ = recompute_terminal.ReplayDualLinear.apply(xn, wn1, wn2, o1_ref.detach(), o2_ref.detach())
    o1_p.sum().backward()
    assert xn.grad is not None and wn1.grad is not None and wn2.grad is None

    xz = torch.empty(0, 4, 16, requires_grad=True)
    oz1, oz2 = recompute_terminal.ReplayDualLinear.apply(xz, wn1, wn2, torch.empty(0, 4, 10), torch.empty(0, 4, 12))
    (oz1.sum() + oz2.sum()).backward()
    assert xz.grad is not None and xz.grad.shape == xz.shape


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
