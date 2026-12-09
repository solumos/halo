#!/usr/bin/env python
"""GptOss family patches: FA3/FA4 sink-less fast path under neutralized sinks, and batched load-balancing loss for
both transformers and Liger."""

from __future__ import annotations

import liger_kernel.transformers.model.gpt_oss as liger_gpt_oss_modeling
import pytest
import torch
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling
from transformers import GptOssConfig, GptOssForCausalLM
from transformers.integrations.flash_attention import flash_attention_forward

from halo.models import recompute_terminal
from halo.models.attention.backend_setup import ensure_flash_mask_memo, is_memoized_all_ones_mask
from halo.models.attention.gpt_oss_sinks import SKIP_FLASH_SINKS_ATTR, SinksPolicy, apply_sinks_policy
from halo.models.families import gpt_oss as gpt_oss_family
from halo.models.families.gpt_oss import (
    UPSTREAM_LIGER_LOAD_BALANCING_LOSS_FUNC,
    UPSTREAM_LOAD_BALANCING_LOSS_FUNC,
    _batched_load_balancing_loss_func,
    apply_gpt_oss_patches,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing


def _tiny_gpt_oss(attn_implementation: str = "eager"):
    config = GptOssConfig(
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=8,
        num_experts_per_tok=2,
        vocab_size=64,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
        output_router_logits=True,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = GptOssForCausalLM(config)
    config._attn_implementation = attn_implementation
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.sinks.normal_()
    return model, config


def _run_layer0_attn_capturing_s_aux(model, monkeypatch):
    seen: list[torch.Tensor | None] = []

    def fake_interface(module, query, key, value, attention_mask, *, s_aux=None, **kwargs):
        seen.append(s_aux)
        batch, heads, seq_len, head_dim = query.shape
        return torch.zeros((batch, seq_len, heads, head_dim), dtype=query.dtype, device=query.device), None

    monkeypatch.setattr(
        gpt_oss_modeling.ALL_ATTENTION_FUNCTIONS,
        "get_interface",
        lambda impl, default: fake_interface,
    )
    attn = model.model.layers[0].self_attn
    x = torch.randn(1, 4, model.config.hidden_size)
    cos = torch.ones(1, 4, model.config.head_dim // 2)
    sin = torch.zeros(1, 4, model.config.head_dim // 2)
    attn(x, (cos, sin), attention_mask=None)
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("attn_impl", ["flash_attention_3", "flash_attention_4"])
def test_neutralized_fa3_fa4_drops_s_aux_while_keeping_frozen_sink_parameter(attn_impl, monkeypatch):
    apply_gpt_oss_patches()
    model, config = _tiny_gpt_oss(attn_impl)
    apply_sinks_policy(model, config, policy=SinksPolicy.NEUTRALIZED, attn_implementation=attn_impl)

    attn = model.model.layers[0].self_attn
    assert attn.sinks is not None
    assert isinstance(attn.sinks, torch.nn.Parameter)
    assert not attn.sinks.requires_grad
    assert torch.all(attn.sinks == torch.finfo(attn.sinks.dtype).min)
    assert getattr(attn, SKIP_FLASH_SINKS_ATTR) is True

    passed = _run_layer0_attn_capturing_s_aux(model, monkeypatch)
    assert passed is None, f"{attn_impl} under NEUTRALIZED must pass s_aux=None onto the sink-less kernel"

    # Re-applying LIVE must clear the flag and pass attn.sinks again.
    apply_sinks_policy(model, config, policy=SinksPolicy.LIVE, attn_implementation=attn_impl)
    assert getattr(attn, SKIP_FLASH_SINKS_ATTR) is False
    passed_live = _run_layer0_attn_capturing_s_aux(model, monkeypatch)
    assert passed_live is attn.sinks


@pytest.mark.parametrize(
    ("policy", "attn_impl"),
    [
        (SinksPolicy.NEUTRALIZED, "eager"),
        (SinksPolicy.NEUTRALIZED, "flex_attention"),
        (SinksPolicy.LIVE, "flash_attention_3"),
        (SinksPolicy.LIVE, "flash_attention_4"),
        (SinksPolicy.TRAINABLE, "eager"),
    ],
)
def test_non_neutralized_or_non_flash_keeps_s_aux_tensor(policy, attn_impl, monkeypatch):
    apply_gpt_oss_patches()
    model, config = _tiny_gpt_oss(attn_impl)
    apply_sinks_policy(model, config, policy=policy, attn_implementation=attn_impl)

    attn = model.model.layers[0].self_attn
    passed = _run_layer0_attn_capturing_s_aux(model, monkeypatch)
    assert passed is attn.sinks


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mask_kind", ["none", "all_ones_long", "padded_long", "padded_bool", "padded_float"])
def test_batched_load_balancing_loss_matches_upstream_forward_and_backward(dtype, mask_kind):
    num_layers, batch, seq_len, num_experts, top_k = 4, 2, 13, 16, 4
    num_tokens = batch * seq_len
    gen = torch.Generator().manual_seed(123)
    raw = tuple(torch.randn(num_tokens, num_experts, generator=gen, dtype=dtype) for _ in range(num_layers))

    if mask_kind == "none":
        mask = None
    elif mask_kind == "all_ones_long":
        mask = torch.ones(batch, seq_len, dtype=torch.long)
    elif mask_kind == "padded_long":
        mask = torch.tensor([[1] * 9 + [0] * 4, [1] * 11 + [0] * 2], dtype=torch.long)
    elif mask_kind == "padded_bool":
        mask = torch.tensor([[True] * 9 + [False] * 4, [True] * 11 + [False] * 2], dtype=torch.bool)
    else:
        mask = torch.linspace(0.0, 1.0, num_tokens, dtype=torch.float32).reshape(batch, seq_len)

    ref_inputs = tuple(t.clone().detach().requires_grad_(True) for t in raw)
    fast_inputs = tuple(t.clone().detach().requires_grad_(True) for t in raw)

    ref_loss = UPSTREAM_LOAD_BALANCING_LOSS_FUNC(ref_inputs, num_experts, top_k, mask)
    fast_loss = _batched_load_balancing_loss_func(fast_inputs, num_experts, top_k, mask)

    rtol, atol = (1e-5, 1e-6) if dtype is torch.float32 else (1e-3, 1e-4)
    assert fast_loss.dtype == ref_loss.dtype
    assert fast_loss.shape == ref_loss.shape
    torch.testing.assert_close(fast_loss, ref_loss, rtol=rtol, atol=atol)

    ref_loss.backward()
    fast_loss.backward()
    for fast_t, ref_t in zip(fast_inputs, ref_inputs, strict=True):
        torch.testing.assert_close(fast_t.grad, ref_t.grad, rtol=rtol, atol=atol)

    # Also verify against Liger's upstream copy for binary/None masks (Liger's copy assumes 0/1 mask).
    if mask_kind in ("none", "all_ones_long", "padded_long"):
        liger_inputs = tuple(t.clone().detach().requires_grad_(True) for t in raw)
        liger_loss = UPSTREAM_LIGER_LOAD_BALANCING_LOSS_FUNC(liger_inputs, num_experts, top_k, mask)
        torch.testing.assert_close(fast_loss.detach(), liger_loss.detach(), rtol=rtol, atol=atol)


def test_batched_load_balancing_loss_edge_cases_and_validation():
    assert _batched_load_balancing_loss_func(None, 8, 2, None) == 0
    assert _batched_load_balancing_loss_func(torch.randn(4, 8), 8, 2, None) == 0
    bad_logits = (torch.randn(6, 8), torch.randn(6, 8))
    with pytest.raises(ValueError, match="attention_mask has 5 tokens"):
        _batched_load_balancing_loss_func(bad_logits, 8, 2, torch.ones(1, 5, dtype=torch.long))


def test_apply_gpt_oss_patches_is_idempotent_and_patches_both_modules():
    apply_gpt_oss_patches()
    apply_gpt_oss_patches()
    assert gpt_oss_modeling.load_balancing_loss_func is _batched_load_balancing_loss_func
    assert liger_gpt_oss_modeling.load_balancing_loss_func is _batched_load_balancing_loss_func

    model, _ = _tiny_gpt_oss("eager")
    input_ids = torch.randint(0, 64, (2, 6))
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids, output_router_logits=True)
    assert isinstance(out.aux_loss, torch.Tensor)
    assert torch.isfinite(out.aux_loss)
    out.loss.backward()


def test_direct_flash_resolution_and_sliding_window_guards(monkeypatch):
    """Direct BSHD FlashAttention engages under neutralized FA3/FA4 with ``attention_mask=None``, applies
    ``window_size=(w-1, w-1)`` only when ``seq_length > sliding_window``, and falls back on masks or varlen."""

    class _FakeCudaBF16(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    model, config = _tiny_gpt_oss("flash_attention_3")
    apply_sinks_policy(model, config, policy=SinksPolicy.NEUTRALIZED, attn_implementation="flash_attention_3")
    attn = model.model.layers[0].self_attn
    attn.sliding_window = 128

    fake_flash = object()
    fake_varlen = object()
    monkeypatch.setattr(
        gpt_oss_modeling.ALL_ATTENTION_FUNCTIONS,
        "get_interface",
        lambda impl, default=None: flash_attention_forward if impl == "flash_attention_3" else default,
    )
    monkeypatch.setattr(
        gpt_oss_family,
        "_direct_flash_backend",
        lambda impl: (fake_flash, fake_varlen, True, True, True, True, True, True),
    )
    monkeypatch.setattr(gpt_oss_family, "flash_attention_deterministic", lambda: False)

    q_cuda = torch.zeros((1, 4, 256, 8), dtype=torch.bfloat16).as_subclass(_FakeCudaBF16)
    trainer_kw = {
        "shift_labels": torch.zeros(1, 256),
        "num_items_in_batch": 256,
        "return_token_accuracy": True,
        "use_token_scaling": False,
    }
    res_long = gpt_oss_family._resolve_direct_flash(attn, "flash_attention_3", None, 1, 256, q_cuda, trainer_kw)
    assert res_long is not None
    fn, kw, is_varlen = res_long
    assert fn is fake_flash
    assert is_varlen is False
    assert kw["causal"] is True
    assert kw["window_size"] == (127, 127)
    assert kw["dropout_p"] == 0.0

    # seq_length <= sliding_window omits window_size (dispatches windowless kernel).
    res_short = gpt_oss_family._resolve_direct_flash(attn, "flash_attention_3", None, 1, 64, q_cuda, {})
    assert res_short is not None and res_short[2] is False and "window_size" not in res_short[1]

    # Non-None attention_mask, output_attentions=True, or CPU varlen falls back cleanly; CUDA varlen dispatches varlen_fn.
    assert (
        gpt_oss_family._resolve_direct_flash(attn, "flash_attention_3", torch.ones(1, 64), 1, 64, q_cuda, {}) is None
    )
    assert (
        gpt_oss_family._resolve_direct_flash(
            attn, "flash_attention_3", None, 1, 64, q_cuda, {"output_attentions": True}
        )
        is None
    )
    multi_doc_cpu = {
        "cu_seq_lens_q": torch.tensor([0, 32, 64], dtype=torch.int32),
        "cu_seq_lens_k": torch.tensor([0, 32, 64], dtype=torch.int32),
        "max_length_q": 32,
        "max_length_k": 32,
    }
    assert gpt_oss_family._resolve_direct_flash(attn, "flash_attention_3", None, 1, 64, q_cuda, multi_doc_cpu) is None

    class _FakeCudaI32(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    cu_cuda = torch.tensor([0, 140, 256], dtype=torch.int32).as_subclass(_FakeCudaI32)
    multi_doc_cuda = {"cu_seq_lens_q": cu_cuda, "cu_seq_lens_k": cu_cuda, "max_length_q": 140, "max_length_k": 140}
    res_varlen = gpt_oss_family._resolve_direct_flash(attn, "flash_attention_3", None, 1, 256, q_cuda, multi_doc_cuda)
    assert res_varlen is not None
    vfn, vkw, v_flag = res_varlen
    assert vfn is fake_varlen
    assert v_flag is True
    assert vkw["cu_seqlens_q"] is cu_cuda
    assert vkw["max_seqlen_q"] == 140
    assert vkw["window_size"] == (127, 127)


def test_decoder_layer_router_and_memoized_mask_patches(monkeypatch):
    """``apply_gpt_oss_patches`` wires ``GptOssDecoderLayer`` residual-norm fusion, ``GptOssTopKRouter`` fusion, and
    the memoized all-ones mask bypass cleanly and idempotently."""
    apply_gpt_oss_patches()
    assert getattr(gpt_oss_modeling.GptOssDecoderLayer.forward, "_halo_residual_norm", False) is True
    assert getattr(gpt_oss_modeling.GptOssTopKRouter.forward, "_halo_fused_router", False) is True

    # Memoized all-ones mask bypasses mask path for non-floating 2-D masks and rejects float masks.
    mask_int = torch.ones((1, 8), dtype=torch.long)
    assert not is_memoized_all_ones_mask(mask_int)
    ensure_flash_mask_memo(mask_int, torch.tensor(True))
    assert is_memoized_all_ones_mask(mask_int)
    mask_float = torch.ones((1, 8), dtype=torch.float32)
    ensure_flash_mask_memo(mask_float, torch.tensor(True))
    assert not is_memoized_all_ones_mask(mask_float)

    # Decoder layer forward routes through residual_add_rms_norm when eligible and falls back when hooks exist.
    model, _ = _tiny_gpt_oss("eager")
    layer = model.model.layers[0]
    called = []

    def fake_res_norm(res, delta, weight, eps, *, casting_mode="gemma", offset=0.0, rstd_slot=None):
        del rstd_slot
        called.append((casting_mode, offset))
        out_res = res + delta
        return out_res, torch.nn.functional.rms_norm(out_res, (out_res.shape[-1],), weight, eps)

    monkeypatch.setattr(gpt_oss_family, "supports_residual_add_rms_norm", lambda *a, **k: True)
    monkeypatch.setattr(gpt_oss_family, "residual_add_rms_norm", fake_res_norm)
    x = torch.randn(1, 4, model.config.hidden_size)
    cos = torch.ones(1, 4, model.config.head_dim // 2)
    sin = torch.zeros(1, 4, model.config.head_dim // 2)
    layer(x, position_embeddings=(cos, sin))
    assert called == [("gemma", 0.0)]

    # Adding a hook on post_attention_layernorm disables the fused bypass.
    handle = layer.post_attention_layernorm.register_forward_hook(lambda m, i, o: o)
    try:
        layer(x, position_embeddings=(cos, sin))
        assert len(called) == 1
    finally:
        handle.remove()

    # Router forward routes through fused_topk_softmax when eligible.
    router_called = []

    def fake_topk_sm(logits, top_k, *, out_dtype=None):
        router_called.append((logits.shape, top_k, out_dtype))
        vals, idx = torch.topk(logits, top_k, dim=-1)
        return idx, torch.nn.functional.softmax(vals, dim=-1, dtype=out_dtype or logits.dtype)

    monkeypatch.setattr(gpt_oss_family, "_MIN_FUSED_ROUTER_TOKENS", 1)
    monkeypatch.setattr(gpt_oss_family, "supports_fused_topk_softmax", lambda *a, **k: True)
    monkeypatch.setattr(gpt_oss_family, "fused_topk_softmax", fake_topk_sm)
    router = layer.mlp.router
    logits, scores, indices = router(torch.randn(4, model.config.hidden_size))
    assert router_called == [((4, model.config.num_local_experts), model.config.num_experts_per_tok, torch.float32)]
    assert logits.shape == (4, model.config.num_local_experts)
    assert scores.shape == (4, model.config.num_experts_per_tok)
    assert indices.shape == (4, model.config.num_experts_per_tok)


def test_gpt_oss_model_inter_layer_chaining_and_guards(monkeypatch):
    """``patch_gpt_oss_model`` chains inter-layer ``(residual, mlp_out)`` tuples into ``input_layernorm`` and final
    ``self.norm``, preserves ``router_logits`` capture, handles PP ``nn.Identity()`` final norm, falls back on
    ``output_hidden_states`` / ``gradient_checkpointing`` / user hooks, and skips causal mask builders on all-ones
    FlashAttention masks."""
    apply_gpt_oss_patches()
    assert getattr(gpt_oss_modeling.GptOssModel.forward, "_halo_gpt_oss_model", False) is True

    model, _ = _tiny_gpt_oss("eager")
    input_ids = torch.randint(0, 64, (2, 6))
    attn_mask = torch.ones((2, 6), dtype=torch.long)

    # Reference output with chaining disabled (training mode: use_cache=False).
    monkeypatch.setenv("HALO_GPTOSS_RESIDUAL_NORM", "0")
    ref_out = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, output_router_logits=True)
    ref_hidden = ref_out.last_hidden_state.detach().clone()
    ref_router = tuple(r.detach().clone() for r in ref_out.router_logits)

    # Enable chaining via mocked supports_residual_add_rms_norm + residual_add_rms_norm on CPU.
    monkeypatch.setenv("HALO_GPTOSS_RESIDUAL_NORM", "1")
    fused_calls = []

    def fake_res_norm(res, delta, weight, eps, *, casting_mode="gemma", offset=0.0, rstd_slot=None):
        del rstd_slot
        fused_calls.append(casting_mode)
        out_res = res + delta
        x_f = out_res.float()
        rstd = torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
        normed = (x_f * rstd * weight.float()).to(out_res.dtype)
        return out_res, normed

    monkeypatch.setattr(gpt_oss_family, "supports_residual_add_rms_norm", lambda *a, **k: True)
    monkeypatch.setattr(gpt_oss_family, "residual_add_rms_norm", fake_res_norm)

    # 2 layers: 2 post-attn norms + 1 inter-layer input norm + 1 final model.norm = 4 fused calls.
    out = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, output_router_logits=True)
    assert len(fused_calls) == 4, fused_calls
    assert isinstance(out.last_hidden_state, torch.Tensor)
    torch.testing.assert_close(out.last_hidden_state, ref_hidden, atol=1e-5, rtol=1e-5)
    assert len(out.router_logits) == 2
    for got_r, ref_r in zip(out.router_logits, ref_router, strict=True):
        torch.testing.assert_close(got_r, ref_r, atol=1e-5, rtol=1e-5)
    out.last_hidden_state.sum().backward()

    # use_cache=True disables inter-layer tuple chaining cleanly (2 post-attn calls only).
    fused_calls.clear()
    model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
    assert len(fused_calls) == 2, fused_calls

    # Pipeline non-last stage replaces self.norm with nn.Identity(): last layer must return a plain Tensor (3 calls).
    fused_calls.clear()
    orig_norm = model.model.norm
    model.model.norm = torch.nn.Identity()
    try:
        pp_out = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        assert isinstance(pp_out.last_hidden_state, torch.Tensor)
        assert len(fused_calls) == 3, fused_calls
    finally:
        model.model.norm = orig_norm

    # output_hidden_states=True disables inter-layer tuple handoff (2 post-attn calls only) and records 3 hidden states.
    fused_calls.clear()
    hs_out = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, output_hidden_states=True)
    assert len(fused_calls) == 2, fused_calls
    assert len(hs_out.hidden_states) == 3

    # Under GC with 0 interior chain budget (CPU), interior layers stay unchained while final layer -> norm still fuses
    # (zero extra VRAM: 2 post-attn + 1 final norm = 3 calls) and RNG-free ckpt installs on dropout-free layers.
    fused_calls.clear()
    model.gradient_checkpointing_enable()
    try:
        model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        assert len(fused_calls) == 3, fused_calls
        assert all(
            getattr(layer._gradient_checkpointing_func, recompute_terminal.NO_RNG_CKPT_ATTR, False)
            for layer in model.model.layers
        )
    finally:
        model.gradient_checkpointing_disable()

    # User forward hook on a decoder layer disables inter-layer tuple handoff.
    fused_calls.clear()
    hook = model.model.layers[1].register_forward_hook(lambda m, i, o: o)
    try:
        model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        assert len(fused_calls) == 2, fused_calls
    finally:
        hook.remove()

    # FlashAttention all-ones memoized mask skips create_causal_mask and create_sliding_window_causal_mask.
    mask_builders_called = []
    monkeypatch.setattr(
        gpt_oss_modeling,
        "create_causal_mask",
        lambda **kw: mask_builders_called.append("full") or None,
    )
    monkeypatch.setattr(
        gpt_oss_modeling,
        "create_sliding_window_causal_mask",
        lambda **kw: mask_builders_called.append("sliding") or None,
    )
    fa_model, _ = _tiny_gpt_oss("flash_attention_3")
    monkeypatch.setattr(
        gpt_oss_modeling.ALL_ATTENTION_FUNCTIONS,
        "get_interface",
        lambda impl, default=None: gpt_oss_modeling.eager_attention_forward,
    )
    all_ones = torch.ones((2, 6), dtype=torch.long)
    ensure_flash_mask_memo(all_ones, torch.tensor(True))
    fa_model.model(input_ids=input_ids, attention_mask=all_ones, use_cache=False)
    assert mask_builders_called == []
    fa_model.model(input_ids=input_ids, attention_mask=None, use_cache=False)
    assert mask_builders_called == []


@pytest.mark.parametrize("with_bias", [True, False])
def test_fused_stacked_qkv_linear_forward_backward_parity_and_compact_v(with_bias):
    """``_FusedStackedQKVLinear`` matches separate Q/K/V linears in forward and backward (with or without bias) and
    returns a compact V copy that does not alias the larger combined QKV storage."""
    torch.manual_seed(7)
    bsz, seq_len, hidden = 2, 5, 16
    dq, dk, dv = 32, 8, 8
    x_ref = torch.randn(bsz, seq_len, hidden, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_()
    wq_ref = torch.randn(dq, hidden, requires_grad=True)
    wk_ref = torch.randn(dk, hidden, requires_grad=True)
    wv_ref = torch.randn(dv, hidden, requires_grad=True)
    wq_got = wq_ref.detach().clone().requires_grad_()
    wk_got = wk_ref.detach().clone().requires_grad_()
    wv_got = wv_ref.detach().clone().requires_grad_()
    if with_bias:
        bq_ref = torch.randn(dq, requires_grad=True)
        bk_ref = torch.randn(dk, requires_grad=True)
        bv_ref = torch.randn(dv, requires_grad=True)
        bq_got = bq_ref.detach().clone().requires_grad_()
        bk_got = bk_ref.detach().clone().requires_grad_()
        bv_got = bv_ref.detach().clone().requires_grad_()
    else:
        bq_ref = bk_ref = bv_ref = bq_got = bk_got = bv_got = None

    q_ref = torch.nn.functional.linear(x_ref, wq_ref, bq_ref)
    k_ref = torch.nn.functional.linear(x_ref, wk_ref, bk_ref)
    v_ref = torch.nn.functional.linear(x_ref, wv_ref, bv_ref)

    q_got, k_got, v_got = gpt_oss_family._FusedStackedQKVLinear.apply(
        x_got, wq_got, wk_got, wv_got, bq_got, bk_got, bv_got
    )
    assert v_got.is_contiguous()
    assert v_got.untyped_storage().data_ptr() != q_got.untyped_storage().data_ptr()
    assert v_got.untyped_storage().nbytes() == v_got.numel() * v_got.element_size()

    torch.testing.assert_close(q_got, q_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k_got, k_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_got, v_ref, rtol=1e-5, atol=1e-5)

    gq, gk, gv = torch.randn_like(q_ref), torch.randn_like(k_ref), torch.randn_like(v_ref)
    ((q_ref * gq).sum() + (k_ref * gk).sum() + (v_ref * gv).sum()).backward()
    ((q_got * gq).sum() + (k_got * gk).sum() + (v_got * gv).sum()).backward()

    torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wq_got.grad, wq_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wk_got.grad, wk_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wv_got.grad, wv_ref.grad, rtol=1e-5, atol=1e-5)
    if with_bias:
        torch.testing.assert_close(bq_got.grad, bq_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(bk_got.grad, bk_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(bv_got.grad, bv_ref.grad, rtol=1e-5, atol=1e-5)


def test_gpt_oss_gc_chaining_and_recompute_skip_add_parity(monkeypatch):
    """Verify GptOss Pass-2 reentrant recompute skips terminal ``residual + hidden_states`` add, refuses non-reentrant
    GC and ``output_hidden_states=True``, and matches uncheckpointed outputs and gradients under positional GC
    inter-layer chaining."""
    apply_gpt_oss_patches()
    torch.manual_seed(11)
    ref, _ = _tiny_gpt_oss("eager")
    ref.train()
    gc_model, _ = _tiny_gpt_oss("eager")
    gc_model.load_state_dict(ref.state_dict())
    gc_model.train()
    enable_scoped_gradient_checkpointing(gc_model, gradient_checkpointing_kwargs={"use_reentrant": True})

    skipped_adds = 0
    orig_skip_add = recompute_terminal.SkipFwdAdd.apply

    def _spy_add(a, b):
        nonlocal skipped_adds
        skipped_adds += 1
        return orig_skip_add(a, b)

    monkeypatch.setattr(recompute_terminal.SkipFwdAdd, "apply", staticmethod(_spy_add))

    ids = torch.randint(0, 64, (2, 8))
    out_ref = ref.model(input_ids=ids, use_cache=False).last_hidden_state
    out_ref.sum().backward()

    # Unchained interior (0 budget): both layers emit SkipFwdAdd on Pass-2 recompute.
    out_gc = gc_model.model(input_ids=ids, use_cache=False).last_hidden_state
    assert skipped_adds == 0
    out_gc.sum().backward()
    assert skipped_adds == len(gc_model.model.layers)
    torch.testing.assert_close(out_gc, out_ref, rtol=1e-5, atol=1e-5)
    for (name, p_ref), (_, p_gc) in zip(ref.named_parameters(), gc_model.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_gc.grad is None, name
        else:
            torch.testing.assert_close(p_gc.grad, p_ref.grad, rtol=1e-4, atol=1e-5)

    # Positional prev_mlp_out GC inter-layer chaining matches exact outputs and gradients.
    gc_chained, _ = _tiny_gpt_oss("eager")
    gc_chained.load_state_dict(ref.state_dict())
    gc_chained.train()
    enable_scoped_gradient_checkpointing(gc_chained, gradient_checkpointing_kwargs={"use_reentrant": True})
    monkeypatch.setattr(gpt_oss_family, "supports_residual_add_rms_norm", lambda *a, **kw: True)
    monkeypatch.setattr(gpt_oss_family, "_can_fuse_gpt_oss_norm", lambda *a, **kw: False)
    monkeypatch.setattr(gpt_oss_family, "_resolve_inter_layer_chain_count", lambda *a, **kw: 1)
    out_ch = gc_chained.model(input_ids=ids, use_cache=False).last_hidden_state
    out_ch.sum().backward()
    torch.testing.assert_close(out_ch, out_ref, rtol=1e-5, atol=1e-5)
    for (name, p_ref), (_, p_ch) in zip(ref.named_parameters(), gc_chained.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_ch.grad is None, name
        else:
            torch.testing.assert_close(p_ch.grad, p_ref.grad, rtol=1e-4, atol=1e-5)

    # Non-reentrant GC and output_hidden_states=True must refuse SkipFwdAdd.
    skipped_adds = 0
    nr_model, _ = _tiny_gpt_oss("eager")
    nr_model.load_state_dict(ref.state_dict())
    nr_model.train()
    enable_scoped_gradient_checkpointing(nr_model, gradient_checkpointing_kwargs={"use_reentrant": False})
    nr_model.model(input_ids=ids, use_cache=False).last_hidden_state.sum().backward()
    assert skipped_adds == 0

    skipped_adds = 0
    gc_hs, _ = _tiny_gpt_oss("eager")
    gc_hs.load_state_dict(ref.state_dict())
    gc_hs.train()
    enable_scoped_gradient_checkpointing(gc_hs, gradient_checkpointing_kwargs={"use_reentrant": True})
    gc_hs.model(input_ids=ids, use_cache=False, output_hidden_states=True).last_hidden_state.sum().backward()
    assert skipped_adds == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
