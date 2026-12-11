#!/usr/bin/env python
"""Liger's fused loss trains the head transform each family declares on its ``HeadTransformSpec``, or refuses it.
The kernel is Triton-only, so torch computes the same contraction here."""

import inspect
import types

import pytest
import torch
from transformers import Cohere2Config, Cohere2ForCausalLM, NemotronHConfig, NemotronHForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.cohere2_moe import Cohere2MoeConfig, Cohere2MoeForCausalLM
from transformers.models.glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM
from transformers.models.inkling2.modeling_inkling2 import Inkling2ForConditionalGeneration
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import HeadTransform
from tests.common.inkling2 import tiny_inkling2_config, tiny_inkling2_loop_config
from tests.common.models import (
    TINY_ALTERNATING_SLIDING_CONFIG,
    TINY_COHERE2_MOE_CONFIG,
    TINY_GLM4_MOE_LITE_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
)

# Four times the class default (0.0625), so a stale default would train a different loss.
LOGIT_SCALE = 0.25
FAMILIES = {
    "cohere2": (Cohere2Config, Cohere2ForCausalLM, TINY_ALTERNATING_SLIDING_CONFIG),
    "cohere2_moe": (Cohere2MoeConfig, Cohere2MoeForCausalLM, TINY_COHERE2_MOE_CONFIG),
    "glm4_moe_lite": (Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM, TINY_GLM4_MOE_LITE_CONFIG),
    "nemotron_h": (NemotronHConfig, NemotronHForCausalLM, TINY_NEMOTRON_H_CONFIG),
}


def _torch_fused_loss(hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, **kwargs):
    """``LigerForCausalLMLoss``'s contraction on any device."""
    logits = hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T
    logits = logits.view(*hidden_states.shape[:-1], -1)
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)


def _tiny_fused_model(family: str, monkeypatch, **overrides):
    config_cls, model_cls, tiny = FAMILIES[family]
    torch.manual_seed(0)
    model = model_cls(config_cls(**{**tiny, **overrides})).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if family in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    return model


def _batch(model) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


@pytest.mark.parametrize("family", ["cohere2", "cohere2_moe"])
def test_fused_loss_trains_the_configured_logit_scale(family, monkeypatch):
    model = _tiny_fused_model(family, monkeypatch, logit_scale=LOGIT_SCALE)
    config_cls = FAMILIES[family][0]
    assert model.config.logit_scale == model.logit_scale == LOGIT_SCALE != config_cls().logit_scale
    input_ids, labels = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(unfused.logits, native.logits)
    torch.testing.assert_close(unfused.loss, native.loss)


def test_fused_loss_trains_a_softcapped_head(monkeypatch):
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch, final_logit_softcapping=30.0)
    input_ids, labels = _batch(model)
    with torch.no_grad():
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, unfused.loss)


def test_fused_loss_trains_a_vocabulary_cut(monkeypatch):
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    truncating = types.SimpleNamespace(transform=lambda config: HeadTransform(vocab_size=config.vocab_size // 2))
    monkeypatch.setattr(cross_entropy, "resolve_head_transform_spec", lambda model_class: truncating)
    input_ids, labels = _batch(model)
    labels = labels.clamp(max=model.config.vocab_size // 2 - 1)
    with torch.no_grad():
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, unfused.loss)


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_nemotrons_fused_loss_is_its_heads_loss(monkeypatch, packed):
    """Its forward hands every kwarg to the loss too, and the packed row's marker must stop at the backbone."""
    apply_nemotron_h_patches()
    model = _tiny_fused_model("nemotron_h", monkeypatch)
    input_ids, labels = _batch(model)
    kwargs = {"use_cache": False}
    if packed:
        kwargs["seq_idx"] = torch.tensor([[0] * 5 + [1] * 7] * 2, dtype=torch.int32)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, **kwargs)
        fused = model(input_ids=input_ids, labels=labels, **kwargs)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)


def test_nemotrons_unfused_logits_stay_in_the_dtype_its_head_returns(monkeypatch):
    """Its head casts them to fp32, where a log-softmax runs on TRL's fp32 branch; the bf16 branch rounds log-probs."""
    model = _tiny_fused_model("nemotron_h", monkeypatch).to(torch.bfloat16).eval()
    input_ids, _ = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        unfused = model(input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
        uncast = model(input_ids=input_ids)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)
    assert uncast.logits.dtype == torch.bfloat16, "the cast is not what keeps them in fp32"


@pytest.mark.parametrize(
    ("model_type", "model_cls", "config_fn"),
    [
        ("inkling2", Inkling2ForConditionalGeneration, tiny_inkling2_config),
        ("inkling2_loop", Inkling2LoopForConditionalGeneration, tiny_inkling2_loop_config),
    ],
)
def test_inkling2_composite_flce_matches_unfused_and_keeps_pixel_values(model_type, model_cls, config_fn):
    apply_inkling2_patches()
    torch.manual_seed(0)
    config = config_fn()
    config.text_config._attn_implementation = "eager"
    model = model_cls(config).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if model_type in spec.model_types)
    assert spec.flce_default is True
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    assert "pixel_values" in inspect.signature(model.forward).parameters

    vocab = config.text_config.unpadded_vocab_size
    generator = torch.Generator().manual_seed(2)
    input_ids = torch.randint(0, vocab, (2, 10), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    num_items = (labels[:, 1:] != -100).sum()

    model.lm_head.weight.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    unfused = model(input_ids=input_ids, labels=labels, skip_logits=False, num_items_in_batch=num_items)
    unfused.loss.backward()
    unfused_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    fused = model(input_ids=input_ids, labels=labels, return_token_accuracy=True, num_items_in_batch=num_items)
    assert fused.logits is None
    assert fused.token_accuracy is not None
    torch.testing.assert_close(fused.loss, unfused.loss, rtol=1e-5, atol=1e-6)
    fused.loss.backward()
    fused_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert fused_grads.keys() == unfused_grads.keys()
    for name in unfused_grads:
        torch.testing.assert_close(fused_grads[name], unfused_grads[name], rtol=1e-4, atol=1e-5)

    # All-masked batch with num_items_in_batch == 0 must yield finite zero loss, not NaN.
    all_masked = torch.full_like(labels, -100)
    zero_out = model(input_ids=input_ids, labels=all_masked, num_items_in_batch=0)
    assert torch.isfinite(zero_out.loss) and zero_out.loss.item() == 0.0

    # A wrapped lm_head (like PEFT lora.Linear or ModulesToSaveWrapper) must run its own forward and train its delta.
    class _WrappedHead(torch.nn.Module):
        def __init__(self, base_head: torch.nn.Linear):
            super().__init__()
            self.base = base_head
            self.delta = torch.nn.Parameter(torch.full((base_head.out_features,), 0.25))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + self.delta

    model.lm_head = _WrappedHead(model.lm_head)
    model.zero_grad(set_to_none=True)
    wrapped_out = model(input_ids=input_ids, labels=labels, num_items_in_batch=num_items)
    wrapped_out.loss.backward()
    assert model.lm_head.delta.grad is not None and model.lm_head.delta.grad.abs().max() > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
