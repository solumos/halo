"""``patch_transformers_flash_unpad_memo``: a padded batch on a flash backend derives its unpad set once per mask kind
per forward and none on checkpoint recompute, with logits and gradients bitwise equal to transformers' derivation."""

import functools
import inspect
from dataclasses import dataclass

import pytest
import torch
from transformers import masking_utils
from transformers import modeling_flash_attention_utils as flash_utils

from halo.model_loading import model_preparation
from halo.models.attention.backend_setup import (
    is_memoized_all_ones_mask,
    patch_transformers_flash_mask_memo,
    patch_transformers_flash_unpad_memo,
    patch_transformers_packed_sequence_probe,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.packed_flash_varlen import AttentionHostReads, ReferenceFlash, hide_kernels
from tests.common.tiny_models import TINY_DENSE_ATTENTION_FAMILIES, TINY_DENSE_FAMILY, tiny_family_model

FA2 = "flash_attention_2"
# The transformers module globals the flash path binds its kernels and the derivation to.
_FLASH_STATE = (
    "_loaded_implementation",
    "_flash_fn",
    "_flash_varlen_fn",
    "_flash_with_kvcache_fn",
    "_pad_fn",
    "_unpad_fn",
    "_process_flash_kwargs_fn",
    "_process_with_kvcache_kwargs_fn",
    "_get_unpad_data",
    "_upad_input",
)
_SEQ = 24
# family -> (tiny family, the mask kinds its layers read: Gemma 2 alternates sliding and full attention)
_FAMILIES = {"qwen3": (TINY_DENSE_FAMILY, 1), "gemma2": (TINY_DENSE_ATTENTION_FAMILIES["gemma2"], 2)}
# Reads per derivation (the nonzero, the max length's item) and the flash mask's all-ones check per mask kind.
_DERIVATION_READS = 2
_MASK_CHECK_READS = 1


@dataclass
class FlashPath:
    kernels: ReferenceFlash
    derivations: int = 0


@pytest.fixture
def flash_path(monkeypatch) -> FlashPath:
    """Reference kernels bound into transformers' flash path, its unpad derivation counted beneath any later memo."""
    for name in _FLASH_STATE:
        monkeypatch.setattr(flash_utils, name, getattr(flash_utils, name))
    monkeypatch.setattr(masking_utils, "flash_attention_mask", masking_utils.flash_attention_mask)
    monkeypatch.setattr(masking_utils, "_preprocess_mask_arguments", masking_utils._preprocess_mask_arguments)
    if getattr(masking_utils._preprocess_mask_arguments, "_halo_packed_probe_skip", False):
        masking_utils._preprocess_mask_arguments = inspect.unwrap(masking_utils._preprocess_mask_arguments)
    monkeypatch.setattr(
        masking_utils.ALL_MASK_ATTENTION_FUNCTIONS,
        "_global_mapping",
        dict(masking_utils.ALL_MASK_ATTENTION_FUNCTIONS._global_mapping),
    )
    if getattr(masking_utils.flash_attention_mask, "_halo_flash_mask_memo", False):
        orig_mask_fn = inspect.unwrap(masking_utils.flash_attention_mask)
        masking_utils.flash_attention_mask = orig_mask_fn
        mapping = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS._global_mapping
        for impl, registered in list(mapping.items()):
            if getattr(registered, "_halo_flash_mask_memo", False):
                mapping[impl] = orig_mask_fn
    path = FlashPath(ReferenceFlash())
    flash_utils._loaded_implementation = FA2
    flash_utils._flash_fn = path.kernels.dense
    flash_utils._flash_varlen_fn = path.kernels.varlen
    flash_utils._flash_with_kvcache_fn = None
    flash_utils._pad_fn = flash_utils._pad_input
    flash_utils._unpad_fn = flash_utils._unpad_input
    flash_utils._process_flash_kwargs_fn = flash_utils._lazy_define_process_function(path.kernels.varlen)
    derive = flash_utils._get_unpad_data
    # A flash load earlier in the process installs the memo process-wide; count transformers' own derivation.
    if getattr(derive, "_halo_unpad_memo", False):
        derive = inspect.unwrap(derive)

    def counted(attention_mask):
        path.derivations += 1
        return derive(attention_mask)

    flash_utils._get_unpad_data = counted
    return path


def _padded_batch(vocab_size: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    input_ids = torch.randint(3, vocab_size, (2, _SEQ))
    attention_mask = torch.ones(2, _SEQ, dtype=torch.long)
    attention_mask[1, _SEQ - 7 :] = 0
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": input_ids}


@dataclass
class Step:
    logits: torch.Tensor
    grads: dict[str, torch.Tensor]
    forward_reads: list[str]
    forward_derivations: int
    recompute_derivations: int


def _step(path: FlashPath, family, layers: int, *, reentrant: bool) -> Step:
    """One checkpointed training step on a right-padded batch, through transformers' flash path."""
    torch.manual_seed(1234)
    model = tiny_family_model(family, overrides={"num_hidden_layers": layers}).train()
    model.config._attn_implementation = FA2
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    batch = _padded_batch(model.config.vocab_size)
    reads = AttentionHostReads()
    hide_kernels(reads)
    path.derivations = 0
    with reads:
        out = reads.scoped(model, 1)(**batch, use_cache=False)
    forward_derivations = path.derivations
    out.loss.backward()
    return Step(
        logits=out.logits.detach(),
        grads={name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None},
        forward_reads=list(reads.reads),
        forward_derivations=forward_derivations,
        recompute_derivations=path.derivations - forward_derivations,
    )


@pytest.mark.parametrize("reentrant", [True, False], ids=["reentrant", "non_reentrant"])
@pytest.mark.parametrize("family", list(_FAMILIES))
def test_a_padded_forward_derives_its_unpad_set_once_per_mask_at_any_depth(flash_path, family, reentrant):
    """Without the memo every attention layer derives the set again, forward and recompute (the negative control)."""
    tiny, mask_kinds = _FAMILIES[family]
    unpatched = {layers: _step(flash_path, tiny, layers, reentrant=reentrant) for layers in (2, 4)}
    patch_transformers_flash_unpad_memo()
    for layers, base in unpatched.items():
        assert base.forward_derivations == base.recompute_derivations == layers, (layers, base)
        assert len(base.forward_reads) == mask_kinds * _MASK_CHECK_READS + layers * _DERIVATION_READS
        memo = _step(flash_path, tiny, layers, reentrant=reentrant)
        assert (memo.forward_derivations, memo.recompute_derivations) == (mask_kinds, 0), (layers, memo)
        assert len(memo.forward_reads) == mask_kinds * (_MASK_CHECK_READS + _DERIVATION_READS), memo.forward_reads
        assert torch.equal(memo.logits, base.logits)
        assert memo.grads.keys() == base.grads.keys()
        assert all(torch.equal(memo.grads[name], grad) for name, grad in base.grads.items())
    assert any(call[0] == "varlen" for call in flash_path.kernels.calls), "the padded batch never reached varlen"


def test_an_in_place_write_to_the_mask_re_derives_the_set(flash_path):
    """The memo is keyed on the mask's version counter. One keyed on the tensor alone returns the stale set."""
    original = flash_utils._get_unpad_data
    patch_transformers_flash_unpad_memo()
    mask = torch.ones(2, 8, dtype=torch.bool)
    first = flash_utils._get_unpad_data(mask)
    assert flash_utils._get_unpad_data(mask) is first
    mask[0, 5:] = False
    rederived = flash_utils._get_unpad_data(mask)
    expected = original(mask)
    assert torch.equal(rederived[0], expected[0]) and torch.equal(rederived[1], expected[1])
    assert rederived[2] == expected[2]
    assert not torch.equal(rederived[1], first[1]), "the write did not change the set, so the check cannot fail"


def test_an_inference_tensor_derives_on_every_call(flash_path):
    """An inference tensor keeps no version counter to key a memo on."""
    original = flash_utils._get_unpad_data
    patch_transformers_flash_unpad_memo()
    with torch.inference_mode():
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
        derived = flash_utils._get_unpad_data(mask)
        expected = original(mask)
    assert all(torch.equal(a, b) for a, b in zip(derived[:2], expected[:2], strict=True))
    assert derived[2] == expected[2]


def test_the_patch_refuses_a_path_that_no_longer_reads_the_module_global(flash_path, monkeypatch):
    """If ``_upad_input`` stops calling the module-level ``_get_unpad_data``, the replacement would never run."""

    def upad_input_elsewhere(query_layer, key_layer, value_layer, attention_mask, query_length, unpad_input_func):
        return unpad_input_func(query_layer, attention_mask)

    monkeypatch.setattr(flash_utils, "_upad_input", upad_input_elsewhere)
    with pytest.raises(RuntimeError, match="_get_unpad_data"):
        patch_transformers_flash_unpad_memo()


@pytest.mark.parametrize(
    ("attn_implementation", "installs"),
    [("flash_attention_2", True), ("flash_attention_3", True), ("flash_attention_4", True), ("sdpa", False)],
)
def test_every_flash_load_installs_the_memo(flash_path, monkeypatch, attn_implementation, installs):
    monkeypatch.setattr(model_preparation, "patch_transformers_flash_varlen_int_seqlen", lambda: None)
    model_preparation.apply_family_patches(tiny_family_model(TINY_DENSE_FAMILY).config, attn_implementation)
    assert getattr(flash_utils._get_unpad_data, "_halo_unpad_memo", False) is installs
    assert getattr(masking_utils.flash_attention_mask, "_halo_flash_mask_memo", False) is installs
    if installs:
        assert masking_utils.ALL_MASK_ATTENTION_FUNCTIONS[attn_implementation] is masking_utils.flash_attention_mask


def test_flash_mask_memo_deduplicates_hybrid_mask_checks_and_invalidates_on_mutation(flash_path):
    """``patch_transformers_flash_mask_memo`` caches by ``(_version, kv_length)`` and keeps the global mapping
    identical to ``masking_utils.flash_attention_mask`` so ``patch_transformers_packed_sequence_probe`` still fires."""
    orig = masking_utils.flash_attention_mask
    calls = 0

    @functools.wraps(orig)
    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    masking_utils.flash_attention_mask = counted
    mapping = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS._global_mapping
    for impl in ("flash_attention_2", "flash_attention_3", "flash_attention_4"):
        mapping[impl] = counted

    patch_transformers_flash_mask_memo()
    assert mapping["flash_attention_2"] is masking_utils.flash_attention_mask

    mask_ones = torch.ones(2, 8, dtype=torch.bool)
    assert masking_utils.flash_attention_mask(2, 8, 8, attention_mask=mask_ones) is None
    assert masking_utils.flash_attention_mask(2, 8, 8, attention_mask=mask_ones) is None
    assert calls == 1

    # In-place mutation bumps _version and invalidates the cached None.
    mask_ones[1, 6:] = False
    first = masking_utils.flash_attention_mask(2, 8, 8, attention_mask=mask_ones)
    second = masking_utils.flash_attention_mask(2, 8, 8, attention_mask=mask_ones)
    assert first is second and first is not None and calls == 2

    # Different kv_length caches independently.
    sliced = masking_utils.flash_attention_mask(2, 4, 4, attention_mask=mask_ones)
    assert sliced.shape == (2, 4) and calls == 3

    # Inference tensors never cache.
    with torch.inference_mode():
        inf_mask = torch.ones(2, 8, dtype=torch.bool)
        assert masking_utils.flash_attention_mask(2, 8, 8, attention_mask=inf_mask) is None
        assert masking_utils.flash_attention_mask(2, 8, 8, attention_mask=inf_mask) is None
    assert calls == 5


@pytest.mark.parametrize("reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_hybrid_full_and_sliding_shares_one_flash_mask_and_unpad_derivation(flash_path, reentrant):
    """With the flash-mask memo and bool-cast memo installed, Gemma 2's full and sliding layers share a single
    all-ones check and a single unpad derivation (3 host reads instead of 6) with bitwise-equal logits and grads."""
    tiny, _ = _FAMILIES["gemma2"]
    base = _step(flash_path, tiny, layers=4, reentrant=reentrant)
    patch_transformers_packed_sequence_probe()
    patch_transformers_flash_mask_memo()
    patch_transformers_flash_unpad_memo()
    memo = _step(flash_path, tiny, layers=4, reentrant=reentrant)
    assert (memo.forward_derivations, memo.recompute_derivations) == (1, 0), memo
    assert len(memo.forward_reads) == _MASK_CHECK_READS + _DERIVATION_READS, memo.forward_reads
    assert torch.equal(memo.logits, base.logits)
    assert memo.grads.keys() == base.grads.keys()
    assert all(torch.equal(memo.grads[name], grad) for name, grad in base.grads.items())


def test_async_flash_mask_negative_result_propagates_to_bool_mask_and_guards_nonbinary_ints(flash_path):
    """Consuming a negative 2-flag async probe caches the negative flash-mask result on both the raw int64 mask and
    the cached bool cast through ``create_causal_mask``, while a non-binary all-nonzero int mask ``[1, 2]`` caches
    ``None`` (all-nonzero) instead of a false negative."""
    orig = masking_utils.flash_attention_mask
    calls = 0

    @functools.wraps(orig)
    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    masking_utils.flash_attention_mask = counted
    masking_utils.ALL_MASK_ATTENTION_FUNCTIONS._global_mapping[FA2] = counted
    patch_transformers_flash_mask_memo()
    patch_transformers_packed_sequence_probe()

    class _FakeDoneEvent:
        def synchronize(self) -> None:
            pass

    cfg = type("Cfg", (), {"_attn_implementation": FA2, "sliding_window": None})()
    embeds = torch.zeros(2, 4, 8)
    pos_ids = torch.arange(4).unsqueeze(0).expand(2, 4)

    # Negative control: an unprobed padded int64 mask reaches counted flash_attention_mask once.
    unprobed = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long)
    masking_utils.create_causal_mask(
        config=cfg, inputs_embeds=embeds, attention_mask=unprobed, cache=None, position_ids=pos_ids
    )
    assert calls == 1, f"negative control must hit counted flash_attention_mask once, got {calls}"

    # 1. Padded int64 mask with 2-flag [all_ones=False, all_nonzero=False] -> propagates negative memo onto bool_mask.
    padded = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long)
    padded._halo_async_flash_mask = (
        padded._version,
        4,
        0,
        torch.tensor([False, False], dtype=torch.bool),
        _FakeDoneEvent(),
        None,
    )
    assert is_memoized_all_ones_mask(padded) is False
    out = masking_utils.create_causal_mask(
        config=cfg, inputs_embeds=embeds, attention_mask=padded, cache=None, position_ids=pos_ids
    )
    assert torch.is_tensor(out) and out.dtype == torch.bool and torch.equal(out, padded.bool())
    assert calls == 1, f"expected negative memo propagation with 0 extra upstream calls, got {calls - 1}"

    # 2. Non-binary all-nonzero int64 mask [[1, 2, 1, 1]] has [all_ones=False, all_nonzero=True]:
    # is_memoized_all_ones_mask stays False before and after create_causal_mask, yet flash_attention_mask returns None.
    nonbinary = torch.tensor([[1, 2, 1, 1], [1, 1, 1, 1]], dtype=torch.long)
    nonbinary._halo_async_flash_mask = (
        nonbinary._version,
        4,
        0,
        torch.tensor([False, True], dtype=torch.bool),
        _FakeDoneEvent(),
        None,
    )
    assert is_memoized_all_ones_mask(nonbinary) is False
    out_nb = masking_utils.create_causal_mask(
        config=cfg, inputs_embeds=embeds, attention_mask=nonbinary, cache=None, position_ids=pos_ids
    )
    assert out_nb is None
    assert is_memoized_all_ones_mask(nonbinary) is False
    assert calls == 1, f"expected all-nonzero memo hit with 0 extra upstream calls, got {calls - 1}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
