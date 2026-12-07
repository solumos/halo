"""``patch_transformers_flash_posids_memo``: a packed or single-row flash forward without precomputed ``cu_seq_lens``
checks ``_is_packed_sequence`` and derives varlen bounds once per ``position_ids`` tensor and none on checkpoint
recompute, with logits and gradients bitwise equal to transformers' derivation."""

import inspect
from dataclasses import dataclass

import pytest
import torch
from transformers import modeling_flash_attention_utils as flash_utils

from halo.model_loading import model_preparation
from halo.models.attention.backend_setup import (
    patch_transformers_flash_posids_memo,
    patch_transformers_flash_varlen_int_seqlen,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.packed_flash_varlen import AttentionHostReads, ReferenceFlash, hide_kernels
from tests.common.tiny_models import TINY_DENSE_FAMILY, tiny_family_model

FA2 = "flash_attention_2"
_FLASH_STATE = (
    "_loaded_implementation",
    "_flash_fn",
    "_flash_varlen_fn",
    "_flash_with_kvcache_fn",
    "_pad_fn",
    "_unpad_fn",
    "_process_flash_kwargs_fn",
    "_process_with_kvcache_kwargs_fn",
    "_process_flash_attention_kwargs",
    "_is_packed_sequence",
    "prepare_fa_kwargs_from_position_ids",
    "_prepare_from_posids",
    "_flash_attention_forward",
)
_SEQ = 24


@dataclass
class FlashPosidsPath:
    kernels: ReferenceFlash
    packed_checks: int = 0
    varlen_derivations: int = 0


@pytest.fixture
def flash_posids_path(monkeypatch) -> FlashPosidsPath:
    for name in _FLASH_STATE:
        monkeypatch.setattr(flash_utils, name, getattr(flash_utils, name))
    path = FlashPosidsPath(ReferenceFlash())
    flash_utils._loaded_implementation = FA2
    flash_utils._flash_fn = path.kernels.dense
    flash_utils._flash_varlen_fn = path.kernels.varlen
    flash_utils._flash_with_kvcache_fn = None
    flash_utils._pad_fn = flash_utils._pad_input
    flash_utils._unpad_fn = flash_utils._unpad_input
    flash_utils._process_flash_kwargs_fn = flash_utils._lazy_define_process_function(path.kernels.varlen)

    is_packed = flash_utils._is_packed_sequence
    if getattr(is_packed, "_halo_posids_memo", False):
        is_packed = inspect.unwrap(is_packed)
    prepare = flash_utils.prepare_fa_kwargs_from_position_ids
    if getattr(prepare, "_halo_posids_memo", False):
        prepare = inspect.unwrap(prepare)

    def counted_is_packed(position_ids, batch_size):
        path.packed_checks += 1
        return is_packed(position_ids, batch_size)

    def counted_prepare(position_ids):
        path.varlen_derivations += 1
        return prepare(position_ids)

    flash_utils._is_packed_sequence = counted_is_packed
    flash_utils.prepare_fa_kwargs_from_position_ids = counted_prepare
    return path


def _packed_batch(vocab_size: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    input_ids = torch.randint(3, vocab_size, (1, _SEQ))
    position_ids = torch.cat([torch.arange(10), torch.arange(_SEQ - 10)]).unsqueeze(0)
    return {"input_ids": input_ids, "position_ids": position_ids, "labels": input_ids}


@dataclass
class Step:
    logits: torch.Tensor
    grads: dict[str, torch.Tensor]
    forward_reads: list[str]
    forward_checks: int
    recompute_checks: int
    forward_derivations: int
    recompute_derivations: int


def _step(path: FlashPosidsPath, layers: int, *, reentrant: bool) -> Step:
    torch.manual_seed(1234)
    model = tiny_family_model(TINY_DENSE_FAMILY, overrides={"num_hidden_layers": layers}).train()
    model.config._attn_implementation = FA2
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    batch = _packed_batch(model.config.vocab_size)
    reads = AttentionHostReads()
    hide_kernels(reads)
    path.packed_checks = 0
    path.varlen_derivations = 0
    with reads:
        out = reads.scoped(model, 1)(**batch, use_cache=False)
    fwd_checks, fwd_derivs = path.packed_checks, path.varlen_derivations
    out.loss.backward()
    return Step(
        logits=out.logits.detach(),
        grads={name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None},
        forward_reads=list(reads.reads),
        forward_checks=fwd_checks,
        recompute_checks=path.packed_checks - fwd_checks,
        forward_derivations=fwd_derivs,
        recompute_derivations=path.varlen_derivations - fwd_derivs,
    )


@pytest.mark.parametrize("reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_a_packed_forward_derives_varlen_from_posids_once_at_any_depth(flash_posids_path, reentrant):
    """Without the memo every attention layer checks packing and derives varlen bounds, forward and recompute."""
    unpatched = {layers: _step(flash_posids_path, layers, reentrant=reentrant) for layers in (2, 4)}
    patch_transformers_flash_posids_memo()
    for layers, base in unpatched.items():
        assert base.forward_checks == base.recompute_checks == layers, (layers, base)
        assert base.forward_derivations == base.recompute_derivations == layers, (layers, base)
        memo = _step(flash_posids_path, layers, reentrant=reentrant)
        assert (memo.forward_checks, memo.recompute_checks) == (1, 0), (layers, memo)
        assert (memo.forward_derivations, memo.recompute_derivations) == (1, 0), (layers, memo)
        assert len(memo.forward_reads) < len(base.forward_reads), (memo.forward_reads, base.forward_reads)
        assert torch.equal(memo.logits, base.logits)
        assert memo.grads.keys() == base.grads.keys()
        assert all(torch.equal(memo.grads[name], grad) for name, grad in base.grads.items())
    assert any(call[0] == "varlen" for call in flash_posids_path.kernels.calls)


def test_in_place_write_to_position_ids_invalidates_both_memos(flash_posids_path):
    patch_transformers_flash_posids_memo()
    pos = torch.arange(12).unsqueeze(0)
    assert flash_utils._is_packed_sequence(pos, 1) is False
    assert flash_posids_path.packed_checks == 1
    assert flash_utils._is_packed_sequence(pos, 1) is False
    assert flash_posids_path.packed_checks == 1

    # In-place edit turns a single sequence into two packed documents -> must re-check.
    pos[0, 6:] = torch.arange(6)
    assert flash_utils._is_packed_sequence(pos, 1) is True
    assert flash_posids_path.packed_checks == 2
    first = flash_utils.prepare_fa_kwargs_from_position_ids(pos)
    assert flash_utils.prepare_fa_kwargs_from_position_ids(pos) is first
    assert flash_posids_path.varlen_derivations == 1

    pos[0, 4:] = torch.arange(8)
    rederived = flash_utils.prepare_fa_kwargs_from_position_ids(pos)
    assert flash_posids_path.varlen_derivations == 2
    assert not torch.equal(rederived[0][0], first[0][0])


def test_inference_position_ids_never_cache(flash_posids_path):
    patch_transformers_flash_posids_memo()
    with torch.inference_mode():
        pos = torch.cat([torch.arange(6), torch.arange(6)]).unsqueeze(0)
        assert bool(flash_utils._is_packed_sequence(pos, 1)) is True
        assert bool(flash_utils._is_packed_sequence(pos, 1)) is True
        flash_utils.prepare_fa_kwargs_from_position_ids(pos)
        flash_utils.prepare_fa_kwargs_from_position_ids(pos)
    assert flash_posids_path.packed_checks == 2
    assert flash_posids_path.varlen_derivations == 2


def test_int_seqlen_wrapper_caches_scalar_read_per_version(flash_posids_path):
    patch_transformers_flash_varlen_int_seqlen()
    supports = {
        "dropout_p": False,
        "window_size": False,
        "deterministic": False,
        "softcap": False,
        "s_aux": False,
        "learnable_sink": False,
        "block_table": False,
        "page_table": False,
        "cache_seqlens": False,
        "max_seqlen_q": True,
        "max_seqlen_k": True,
    }
    mq = torch.tensor(17, dtype=torch.int32)
    kw1 = flash_utils._process_flash_attention_kwargs(
        17, 17, True, max_seqlen_q=mq, max_seqlen_k=mq, supports_mapping=supports
    )
    assert kw1["max_seqlen_q"] == 17 and isinstance(kw1["max_seqlen_q"], int)
    assert kw1["max_seqlen_k"] == 17
    mq.fill_(23)
    kw2 = flash_utils._process_flash_attention_kwargs(
        23, 23, True, max_seqlen_q=mq, max_seqlen_k=mq, supports_mapping=supports
    )
    assert kw2["max_seqlen_q"] == 23 and kw2["max_seqlen_k"] == 23


def test_missing_hooks_raise(flash_posids_path, monkeypatch):
    monkeypatch.setattr(flash_utils, "_flash_attention_forward", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="_is_packed_sequence"):
        patch_transformers_flash_posids_memo()


@pytest.mark.parametrize(
    ("attn_implementation", "installs"),
    [("flash_attention_2", True), ("flash_attention_3", True), ("flash_attention_4", True), ("sdpa", False)],
)
def test_every_flash_load_installs_posids_memo(flash_posids_path, monkeypatch, attn_implementation, installs):
    monkeypatch.setattr(model_preparation, "patch_transformers_flash_varlen_int_seqlen", lambda: None)
    model_preparation.apply_family_patches(tiny_family_model(TINY_DENSE_FAMILY).config, attn_implementation)
    assert getattr(flash_utils._is_packed_sequence, "_halo_posids_memo", False) is installs
    assert getattr(flash_utils.prepare_fa_kwargs_from_position_ids, "_halo_posids_memo", False) is installs


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
