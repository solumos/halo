#!/usr/bin/env python3
"""Bit-exact parity tests for fast direct-flat SFT collators and C99 completion-span masking."""

from __future__ import annotations

import warnings

import pytest
import torch
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from halo.data import completion_spans as completion_spans_mod
from halo.data.collators import packing as packing_mod
from halo.data.collators.packing import (
    DataCollatorForCompletionOnlyLMWithPacking,
    DataCollatorWithFlattening,
    DataCollatorWithFlatteningAndCompletionMask,
    DataCollatorWithPacking,
)
from halo.data.collators.padded import DataCollatorForCausalLMWithPadding, DataCollatorForCompletionOnlyLM
from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    InjectedBlock,
    SpanBounds,
    mask_batch_to_completion_spans,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    extra = 0
    for byte_val in range(256):
        if byte_val not in bs:
            bs.append(byte_val)
            cs.append(256 + extra)
            extra += 1
    return dict(zip(bs, (chr(c) for c in cs), strict=True))


def _build_tokenizer(*, pad_equals_eos: bool) -> PreTrainedTokenizerFast:
    b2u = _bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(
        [
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<|pad|>", special=True),
        ]
    )
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        pad_token="<|im_end|>" if pad_equals_eos else "<|pad|>",
        padding_side="right",
    )


def _assert_batches_equal(got: dict, ref: dict) -> None:
    assert set(got.keys()) == set(ref.keys())
    for key in ref:
        gv, rv = got[key], ref[key]
        if isinstance(rv, torch.Tensor):
            assert isinstance(gv, torch.Tensor)
            assert gv.dtype == rv.dtype, f"dtype mismatch on {key}: {gv.dtype} vs {rv.dtype}"
            assert gv.shape == rv.shape, f"shape mismatch on {key}: {gv.shape} vs {rv.shape}"
            assert torch.equal(gv, rv), f"value mismatch on {key}"
        else:
            assert gv == rv, f"value mismatch on {key}: {gv} vs {rv}"


def _warning_messages(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in caught]


@pytest.mark.parametrize("pad_equals_eos", [False, True])
@pytest.mark.parametrize("with_precomputed_labels", [False, True])
@pytest.mark.parametrize("emit_varlen_one_document", [False, True])
def test_fast_data_collator_with_packing_matches_legacy_bit_for_bit(
    monkeypatch, pad_equals_eos: bool, with_precomputed_labels: bool, emit_varlen_one_document: bool
) -> None:
    """Direct flat packing matches HF tokenizer.pad + flatten_packed_batch across pad==eos, baked labels & varlen."""
    tok = _build_tokenizer(pad_equals_eos=pad_equals_eos)
    pad_id = int(tok.pad_token_id)
    eos_id = int(tok.eos_token_id)

    # Include trailing tokens beyond sum(seq_lengths) and a length-1 document.
    row0_ids = [10, 11, pad_id, 12, eos_id, 20, 21, eos_id, pad_id, pad_id]
    row1_ids = [30, 31, 32, eos_id, 40]
    examples = [
        {"input_ids": row0_ids, "seq_lengths": [5, 3]},
        {"input_ids": row1_ids, "seq_lengths": [4, 1]},
    ]
    if with_precomputed_labels:
        examples[0]["labels"] = [LABEL_IGNORE_INDEX, 11, pad_id, 12, eos_id, LABEL_IGNORE_INDEX, 21, eos_id, 99, 99]
        examples[1]["labels"] = [LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, 32, eos_id, 40]

    collator = DataCollatorWithPacking(
        tokenizer=tok,
        return_seq_idx=True,
        emit_varlen_always=not emit_varlen_one_document,
        emit_varlen_on_flash_restart=not emit_varlen_one_document,
        emit_varlen_one_document=emit_varlen_one_document,
    )

    with monkeypatch.context() as mp:
        mp.setattr(tok, "pad", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast path must bypass pad()")))
        got = collator(examples)

    class _LegacyPacking(DataCollatorWithPacking):
        pass

    legacy = _LegacyPacking(
        tokenizer=tok,
        return_seq_idx=True,
        emit_varlen_always=not emit_varlen_one_document,
        emit_varlen_on_flash_restart=not emit_varlen_one_document,
        emit_varlen_one_document=emit_varlen_one_document,
    )
    ref = legacy(examples)
    _assert_batches_equal(got, ref)


def test_fast_data_collator_with_packing_edge_fallbacks() -> None:
    """Unsupported shapes (flatten=False, short input_ids, bool seq_lengths) cleanly fall back and match legacy."""
    tok = _build_tokenizer(pad_equals_eos=False)

    class _LegacyPacking(DataCollatorWithPacking):
        pass

    # Non-flattened packing falls back to the legacy padded collator.
    c_no_flat = DataCollatorWithPacking(tokenizer=tok)
    c_no_flat.flatten_to_single_row = False
    l_no_flat = _LegacyPacking(tokenizer=tok)
    l_no_flat.flatten_to_single_row = False
    ex_basic = [{"input_ids": [10, 11, 12], "seq_lengths": [2, 1]}, {"input_ids": [20, 21], "seq_lengths": [2]}]
    _assert_batches_equal(c_no_flat(ex_basic), l_no_flat(ex_basic))

    # len(input_ids) < sum(seq_lengths) falls back and raises RuntimeError identically to legacy.
    c_flat = DataCollatorWithPacking(tokenizer=tok, return_seq_idx=True)
    l_flat = _LegacyPacking(tokenizer=tok, return_seq_idx=True)
    ex_short = [
        {"input_ids": [10, 11, 12], "seq_lengths": [2, 3]},
        {"input_ids": [20, 21, 22, 23], "seq_lengths": [4]},
    ]
    with pytest.raises(RuntimeError):
        l_flat(ex_short)
    with pytest.raises(RuntimeError):
        c_flat(ex_short)

    ex_bool = [{"input_ids": [10, 11, 12], "seq_lengths": [True, 2]}]
    _assert_batches_equal(c_flat(ex_bool), l_flat(ex_bool))


@pytest.mark.parametrize("pad_equals_eos", [False, True])
def test_fast_completion_only_packing_collator_matches_legacy_bit_for_bit(monkeypatch, pad_equals_eos: bool) -> None:
    """C99 completion-only packed collation matches Python _mask_packed_labels bit-for-bit, including span misses."""
    tok = _build_tokenizer(pad_equals_eos=pad_equals_eos)
    eos_id = int(tok.eos_token_id)
    start_id = int(tok.convert_tokens_to_ids("<|im_start|>"))
    marker = [start_id, 97, 10]  # <|im_start|>a\n

    # Cover: multi-turn doc, marker at index 0, doc with no marker (warning), doc with no EOS, and 1-token doc.
    doc0 = [start_id, 117, 10, 50, eos_id, *marker, 60, 61, eos_id]
    doc1 = [*marker, 70, int(tok.pad_token_id), 71, eos_id]
    doc2 = [start_id, 117, 10, 80, 81, eos_id]  # no assistant marker -> warns
    doc3 = [*marker, 90, 91, 92]  # no EOS -> PACKED_SPAN_POLICY eos_fallback_to_end
    doc4 = [eos_id]  # seq_len == 1 -> no marker -> warns

    examples = [
        {"input_ids": doc0 + doc1, "seq_lengths": [len(doc0), len(doc1)]},
        {"input_ids": doc2 + doc3 + doc4, "seq_lengths": [len(doc2), len(doc3), len(doc4)]},
    ]

    collator = DataCollatorForCompletionOnlyLMWithPacking(
        response_prompt_template=marker,
        tokenizer=tok,
        eos_token_ids=frozenset({eos_id}),
        return_seq_idx=True,
        emit_varlen_always=True,
    )

    class _LegacyCompletionPacking(DataCollatorForCompletionOnlyLMWithPacking):
        pass

    legacy = _LegacyCompletionPacking(
        response_prompt_template=marker,
        tokenizer=tok,
        eos_token_ids=frozenset({eos_id}),
        return_seq_idx=True,
        emit_varlen_always=True,
    )

    real_c99 = packing_mod.build_chat_labels_array
    c99_calls: list[bool] = []

    def _spy_c99(*args, **kwargs):
        res = real_c99(*args, **kwargs)
        c99_calls.append(res is not None)
        return res

    with monkeypatch.context() as mp, warnings.catch_warnings(record=True) as got_w:
        warnings.simplefilter("always")
        mp.setattr(tok, "pad", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast path must bypass pad()")))
        mp.setattr(
            collator,
            "_mask_packed_labels",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast path must bypass _mask_packed_labels()")),
        )
        mp.setattr(packing_mod, "build_chat_labels_array", _spy_c99)
        got = collator(examples)

    with warnings.catch_warnings(record=True) as ref_w:
        warnings.simplefilter("always")
        ref = legacy(examples)

    assert c99_calls == [True], "expected C99 build_chat_labels_array fast path to execute"
    _assert_batches_equal(got, ref)
    assert _warning_messages(got_w) == _warning_messages(ref_w)
    assert len(got_w) == 2

    # train_on_last_assistant_only=True and empty eos_token_ids both match legacy bit-for-bit.
    for last_only, eos_set in ((True, frozenset({eos_id})), (False, frozenset())):
        c_edge = DataCollatorForCompletionOnlyLMWithPacking(
            response_prompt_template=marker,
            tokenizer=tok,
            train_on_last_assistant_only=last_only,
            eos_token_ids=eos_set,
            return_seq_idx=True,
        )
        l_edge = _LegacyCompletionPacking(
            response_prompt_template=marker,
            tokenizer=tok,
            train_on_last_assistant_only=last_only,
            eos_token_ids=eos_set,
            return_seq_idx=True,
        )
        with warnings.catch_warnings(record=True) as gw:
            warnings.simplefilter("always")
            ge = c_edge(examples)
        with warnings.catch_warnings(record=True) as rw:
            warnings.simplefilter("always")
            le = l_edge(examples)
        _assert_batches_equal(ge, le)
        assert _warning_messages(gw) == _warning_messages(rw)


def test_fast_flattening_and_completion_collators_match_legacy(monkeypatch) -> None:
    """Fast DataCollatorWithFlattening and DataCollatorWithFlatteningAndCompletionMask match legacy bit-for-bit."""
    tok = _build_tokenizer(pad_equals_eos=False)
    eos_id = int(tok.eos_token_id)
    start_id = int(tok.convert_tokens_to_ids("<|im_start|>"))
    marker = [start_id, 97, 10]

    features_raw = [
        {"input_ids": [start_id, 117, 10, 50, eos_id, *marker, 60, 61, eos_id]},
        {"input_ids": torch.tensor([*marker, 70, 71, eos_id], dtype=torch.long)},
        {"input_ids": [start_id, 117, 10, 80, eos_id]},  # no marker -> warns
        {"input_ids": [eos_id]},  # len == 1 -> warns
    ]
    features_lbl = [
        {"input_ids": [1, 2, 3, 4], "labels": [LABEL_IGNORE_INDEX, 2, 3, 4]},
        {"input_ids": torch.tensor([5, 6, 7]), "labels": torch.tensor([5, LABEL_IGNORE_INDEX, 7])},
    ]

    class _LegacyFlat(DataCollatorWithFlattening):
        pass

    class _LegacyFlatComp(DataCollatorWithFlatteningAndCompletionMask):
        pass

    # Base flattening must execute fast path without calling _sample_labels.
    flat = DataCollatorWithFlattening(tokenizer=tok, return_seq_idx=True)
    legacy_flat = _LegacyFlat(tokenizer=tok, return_seq_idx=True)
    with monkeypatch.context() as mp:
        mp.setattr(
            flat,
            "_sample_labels",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast path must bypass _sample_labels()")),
        )
        _assert_batches_equal(flat(features_raw), legacy_flat(features_raw))
        _assert_batches_equal(flat(features_lbl), legacy_flat(features_lbl))

    # Mismatched len(labels) == 1 and empty input_ids (L == 0) must fall back safely without silent broadcasting.
    features_short_lbl = [
        {"input_ids": [1, 2, 3, 4], "labels": [99]},
        {"input_ids": [5, 6], "labels": [5, 6]},
    ]
    _assert_batches_equal(flat(features_short_lbl), legacy_flat(features_short_lbl))

    features_empty = [{"input_ids": []}, {"input_ids": [10, 11]}]
    _assert_batches_equal(flat(features_empty), legacy_flat(features_empty))

    # Completion-only flattening with C99 span masking must invoke C99 and bypass _sample_labels.
    flat_c = DataCollatorWithFlatteningAndCompletionMask(
        tokenizer=tok, response_prompt_template=marker, eos_token_ids=frozenset({eos_id}), return_seq_idx=True
    )
    legacy_flat_c = _LegacyFlatComp(
        tokenizer=tok, response_prompt_template=marker, eos_token_ids=frozenset({eos_id}), return_seq_idx=True
    )

    real_c99 = packing_mod.build_chat_labels_array
    c99_calls: list[bool] = []

    def _spy_c99(*args, **kwargs):
        res = real_c99(*args, **kwargs)
        c99_calls.append(res is not None)
        return res

    with monkeypatch.context() as mp, warnings.catch_warnings(record=True) as got_w:
        warnings.simplefilter("always")
        mp.setattr(
            flat_c,
            "_sample_labels",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast path must bypass _sample_labels()")),
        )
        mp.setattr(packing_mod, "build_chat_labels_array", _spy_c99)
        got_c = flat_c(features_raw)

    with warnings.catch_warnings(record=True) as ref_w:
        warnings.simplefilter("always")
        ref_c = legacy_flat_c(features_raw)

    assert c99_calls == [True], "expected C99 build_chat_labels_array fast path to execute"
    _assert_batches_equal(got_c, ref_c)
    assert _warning_messages(got_w) == _warning_messages(ref_w)

    # Verify fallback when C99 is unavailable still matches bit-for-bit.
    with monkeypatch.context() as mp, warnings.catch_warnings(record=True) as fb_w:
        warnings.simplefilter("always")
        mp.setattr(packing_mod, "build_chat_labels_array", lambda *a, **kw: None)
        got_fb = flat_c(features_raw)
    _assert_batches_equal(got_fb, ref_c)
    assert _warning_messages(fb_w) == _warning_messages(ref_w)


@pytest.mark.parametrize(
    "policy",
    [
        PADDED_SPAN_POLICY,
        PACKED_SPAN_POLICY,
        {"include_marker": False, "bound_by_next_start": True, "eos_fallback_to_end": False},
    ],
)
@pytest.mark.parametrize("label_dtype", [torch.long, torch.int32])
@pytest.mark.parametrize("use_attn_mask", [True, False])
def test_c99_mask_batch_to_completion_spans_matches_python_bit_for_bit(
    monkeypatch, policy: dict[str, bool], label_dtype: torch.dtype, use_attn_mask: bool
) -> None:
    """mask_batch_to_completion_spans C99 path matches Python across padding, miss_u8==2, non-contiguous & dtypes."""
    resp = [10, 11, 12]
    inj = InjectedBlock(opener=20, head=21, closer=22)
    bounds = SpanBounds(turn_opener=10, injected_block=inj)
    eos_ids = frozenset({19, 20})

    # Row 0: left-padded + injected block + extra_ignore (50)
    # Row 1: right-padded multi-turn
    # Row 2: matched marker with NO closing EOS -> miss_u8 == 2 under PADDED_SPAN_POLICY!
    # Row 3: no marker -> miss_u8 == 1
    # Row 4: all-pad when use_attn_mask=True
    # Row 5: internal zero in attention_mask
    base_ids = torch.tensor(
        [
            [0, 0, 10, 11, 12, 3, 20, 40, 22, 21, 41, 22, 50, 19],
            [10, 5, 19, 10, 11, 12, 7, 8, 19, 0, 0, 0, 0, 0],
            [10, 11, 12, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0],
            [10, 5, 1, 2, 19, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [10, 11, 12, 6, 7, 8, 19, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    # Make a non-contiguous view via stride-2 column slice to test non-contiguous input_ids handling.
    wide = torch.zeros((base_ids.shape[0], base_ids.shape[1] * 2), dtype=torch.long)
    wide[:, ::2] = base_ids
    input_ids = wide[:, ::2]
    assert not input_ids.is_contiguous()

    attn_mask = (
        torch.tensor(
            [
                [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        if use_attn_mask
        else None
    )

    got_batch = {"input_ids": input_ids, "labels": base_ids.to(dtype=label_dtype).clone()}
    ref_batch = {"input_ids": input_ids, "labels": base_ids.to(dtype=label_dtype).clone()}

    real_c99 = completion_spans_mod.build_chat_labels_array
    c99_calls: list[bool] = []

    def _spy_c99(*args, **kwargs):
        res = real_c99(*args, **kwargs)
        c99_calls.append(res is not None)
        return res

    with monkeypatch.context() as mp, warnings.catch_warnings(record=True) as got_w:
        warnings.simplefilter("always")
        mp.setattr(completion_spans_mod, "build_chat_labels_array", _spy_c99)
        mask_batch_to_completion_spans(
            got_batch,
            resp,
            eos_ids,
            train_on_last_assistant_only=False,
            response_prompt_template=resp,
            span_policy=policy,
            attention_mask=attn_mask,
            extra_ignore_token_ids=(50,),
            span_bounds=bounds,
        )

    real_resolve = completion_spans_mod.resolve_spans_or_warn
    with monkeypatch.context() as mp, warnings.catch_warnings(record=True) as ref_w:
        warnings.simplefilter("always")
        mp.setattr(completion_spans_mod, "resolve_spans_or_warn", lambda *a, **kw: real_resolve(*a, **kw))
        mask_batch_to_completion_spans(
            ref_batch,
            resp,
            eos_ids,
            train_on_last_assistant_only=False,
            response_prompt_template=resp,
            span_policy=policy,
            attention_mask=attn_mask,
            extra_ignore_token_ids=(50,),
            span_bounds=bounds,
        )

    assert c99_calls == [True], "expected C99 build_chat_labels_array fast path to execute"
    assert got_batch["labels"].dtype == ref_batch["labels"].dtype == label_dtype
    assert torch.equal(got_batch["labels"], ref_batch["labels"])
    assert _warning_messages(got_w) == _warning_messages(ref_w)
    if not policy["eos_fallback_to_end"]:
        assert any("no completion span has a terminator" in msg for msg in _warning_messages(got_w))


@pytest.mark.parametrize("padding_side", ["right", "left"])
@pytest.mark.parametrize("pad_equals_eos", [False, True])
@pytest.mark.parametrize("pad_to_multiple_of", [None, 8])
def test_fast_padded_collators_match_legacy_bit_for_bit(
    monkeypatch, padding_side: str, pad_equals_eos: bool, pad_to_multiple_of: int | None
) -> None:
    """Direct padded collation in DataCollatorForCompletionOnlyLM & DataCollatorForCausalLMWithPadding bypasses pad()."""
    tok = _build_tokenizer(pad_equals_eos=pad_equals_eos)
    tok.padding_side = padding_side
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)
    start_id = int(tok.convert_tokens_to_ids("<|im_start|>"))
    marker = [start_id, 97, 10]

    # 1. DataCollatorForCompletionOnlyLM (raw inputs, custom attention_mask, emit_varlen_one_document=True).
    ex_comp = [
        {"input_ids": [start_id, 117, 10, 50, eos_id, *marker, 60, 61, eos_id]},
        {"input_ids": [*marker, 70, pad_id, 71, eos_id]},
    ]
    ex_comp_mask = [
        {"input_ids": ex_comp[0]["input_ids"], "attention_mask": [1] * len(ex_comp[0]["input_ids"])},
        {"input_ids": ex_comp[1]["input_ids"], "attention_mask": [1, 1, 1, 1, 0, 1, 1]},
    ]

    class _LegComp(DataCollatorForCompletionOnlyLM):
        pass

    fast_comp = DataCollatorForCompletionOnlyLM(
        response_prompt_template=marker,
        tokenizer=tok,
        eos_token_ids=frozenset({eos_id}),
        pad_to_multiple_of=pad_to_multiple_of,
    )
    leg_comp = _LegComp(
        response_prompt_template=marker,
        tokenizer=tok,
        eos_token_ids=frozenset({eos_id}),
        pad_to_multiple_of=pad_to_multiple_of,
    )
    for batch_in in (ex_comp, ex_comp_mask):
        with monkeypatch.context() as mp:
            mp.setattr(
                tok, "pad", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast padded must bypass pad()"))
            )
            got = fast_comp(batch_in)
        ref = leg_comp(batch_in)
        _assert_batches_equal(got, ref)

    # One-document varlen emission on a 1-row batch matches legacy bit-for-bit.
    fast_varlen = DataCollatorForCompletionOnlyLM(
        response_prompt_template=marker,
        tokenizer=tok,
        eos_token_ids=frozenset({eos_id}),
        emit_varlen_one_document=True,
    )
    leg_varlen = _LegComp(
        response_prompt_template=marker,
        tokenizer=tok,
        eos_token_ids=frozenset({eos_id}),
        emit_varlen_one_document=True,
    )
    with monkeypatch.context() as mp:
        mp.setattr(tok, "pad", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast varlen must bypass pad()")))
        got_v = fast_varlen(ex_comp[:1])
    _assert_batches_equal(got_v, leg_varlen(ex_comp[:1]))

    # 2. DataCollatorForCausalLMWithPadding (raw, custom mask w/ internal 0s at pad & non-pad, no mask, precomputed).
    ex_raw = [
        {"input_ids": [10, pad_id, 12, eos_id]},
        {"input_ids": [20, 21, eos_id]},
    ]
    ex_raw_mask = [
        {"input_ids": [10, pad_id, 12, eos_id], "attention_mask": [1, 0, 0, 1]},
        {"input_ids": [20, pad_id, eos_id], "attention_mask": [1, 1, 1]},
    ]
    ex_lbl = [
        {"input_ids": [10, pad_id, 12, eos_id], "labels": [LABEL_IGNORE_INDEX, pad_id, 12, eos_id]},
        {"input_ids": [20, 21, eos_id], "labels": [LABEL_IGNORE_INDEX, 21, eos_id]},
    ]

    class _LegCausal(DataCollatorForCausalLMWithPadding):
        pass

    fast_causal = DataCollatorForCausalLMWithPadding(tokenizer=tok, mlm=False, pad_to_multiple_of=pad_to_multiple_of)
    leg_causal = _LegCausal(tokenizer=tok, mlm=False, pad_to_multiple_of=pad_to_multiple_of)
    for batch_in in (ex_raw, ex_raw_mask, ex_lbl):
        with monkeypatch.context() as mp:
            mp.setattr(
                tok, "pad", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast causal must bypass pad()"))
            )
            got = fast_causal(batch_in)
        ref = leg_causal(batch_in)
        _assert_batches_equal(got, ref)

    # model_input_names without "attention_mask" (especially pad == eos) matches legacy bit-for-bit.
    orig_names = list(tok.model_input_names)
    try:
        tok.model_input_names = ["input_ids"]
        with monkeypatch.context() as mp:
            mp.setattr(
                tok, "pad", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast no-mask must bypass pad()"))
            )
            got_nm = fast_causal(ex_raw)
        ref_nm = leg_causal(ex_raw)
        _assert_batches_equal(got_nm, ref_nm)
    finally:
        tok.model_input_names = orig_names

    # Extra keys fall back cleanly to legacy without crashing.
    ex_extra = [
        {"input_ids": [10, 11, eos_id], "token_type_ids": [0, 0, 0]},
        {"input_ids": [20, eos_id], "token_type_ids": [0, 0]},
    ]
    _assert_batches_equal(fast_causal(ex_extra), leg_causal(ex_extra))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
