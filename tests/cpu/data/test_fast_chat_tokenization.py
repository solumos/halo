#!/usr/bin/env python3
"""Bit-exact parity and edge-case tests for the fast native chat tokenization pipeline."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from types import SimpleNamespace

import datasets
import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict, Features, Sequence, Value
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from halo.data import jinja_render_worker as jinja_worker_mod
from halo.data.chat_render import probe_tokenizer_specials
from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    InjectedBlock,
    SpanBounds,
    build_span_labels,
    resolve_completion_spans,
)
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.preprocessed import bpe_encoder as bpe_encoder_mod
from halo.data.preprocessed import chat_tokenization as chat_tok_mod
from halo.data.preprocessed import tokenization as tokenization_mod
from halo.data.preprocessed.bpe_encoder import (
    _SUPPORTED_REGEX_MODES,
    build_chat_labels_array,
    finalize_chat_ids_array,
    finalize_chat_ids_chunks,
    render_and_encode_muse_chat_table_native,
    render_muse_chat_table_native,
)
from halo.data.preprocessed.chat_tokenization import tokenize_chat_dataset_fast, tokenize_chat_split_to_table
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.entrypoints import data_setup as data_setup_mod
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_QWEN3_REGEX = next(iter(_SUPPORTED_REGEX_MODES))
_CHAT_TEMPLATE = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
_BOS_CHAT_TEMPLATE = (
    "<|bos|>{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
)
_TOOLS_TEMPLATE = (
    "{% if tools %}<|tools|>{{ tools|length }}<|/tools|>{% endif %}"
    "{% for m in messages %}"
    "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}"
)
_OPEN_END_TEMPLATE = (
    "{% for m in messages %}"
    "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}"
    "{% if not loop.last %}<|im_end|>\n{% endif %}"
    "{% endfor %}"
)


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


def _build_chat_fast_tokenizer(
    *,
    adds_leading_bos: bool = False,
    chat_template: str | None = None,
) -> PreTrainedTokenizerFast:
    b2u = _bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_QWEN3_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(
        [
            AddedToken("<|bos|>", special=True),
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<|endoftext|>", special=True),
        ]
    )
    bos_id = backend.token_to_id("<|bos|>")
    if adds_leading_bos:
        backend.post_processor = processors.TemplateProcessing(
            single="<|bos|> $A",
            pair="<|bos|> $A $B",
            special_tokens=[("<|bos|>", bos_id)],
        )
    else:
        backend.post_processor = processors.ByteLevel(trim_offsets=False)

    effective_template = (
        chat_template if chat_template is not None else (_BOS_CHAT_TEMPLATE if adds_leading_bos else _CHAT_TEMPLATE)
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<|bos|>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        chat_template=effective_template,
    )


def _run_reference_chat(
    monkeypatch,
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerFast,
    config: PreprocessingConfig,
    eos_ids: frozenset[int],
) -> Dataset:
    """Force the legacy coordinated_map path for bit-exact comparison."""
    real_map = tokenization_mod.coordinated_map
    with monkeypatch.context() as mp:
        mp.setattr(tokenization_mod, "coordinated_map", lambda *a, **kw: real_map(*a, **kw))
        return tokenize_dataset(dataset, tokenizer, config, split_name="train", eos_token_ids=eos_ids)


@pytest.mark.parametrize("pack_sequences", [False, True])
@pytest.mark.parametrize("train_on_completions_only", [False, True])
@pytest.mark.parametrize("adds_leading_bos", [False, True])
def test_fast_chat_tokenization_matches_reference_bit_for_bit(
    monkeypatch, pack_sequences: bool, train_on_completions_only: bool, adds_leading_bos: bool
) -> None:
    """Fast COW-fork + C99 chat pipeline matches coordinated_map bit-for-bit across policies, BOS, and fork workers."""
    tok = _build_chat_fast_tokenizer(adds_leading_bos=adds_leading_bos)
    eos_ids = frozenset({int(tok.eos_token_id)})

    # 1,240 rows strided by -2 -> 620 genuinely non-contiguous reversed rows (> _MIN_FORK_ROWS=512).
    convs = []
    for i in range(1240):
        extra = ("overflow " * 40) if i % 53 == 0 else f"answer {i} cafe\u0301"
        convs.append(
            [
                {"role": "user", "content": f"Question {i}: explain B-trees."},
                {"role": "assistant", "content": f"Short reply {i}."},
                {"role": "user", "content": f"Follow-up {i}."},
                {"role": "assistant", "content": extra},
            ]
        )
    ds = Dataset.from_dict({"messages": convs, "unused_col": list(range(len(convs)))})
    ds = ds.select(list(range(len(convs) - 1, -1, -2)))

    cfg = PreprocessingConfig(
        model_name_or_path="dummy/chat",
        mode="chat",
        conversation_field="messages",
        system_prompt="Be concise.",
        model_supports_system_role=not adds_leading_bos,
        max_length=180,
        train_on_completions_only=train_on_completions_only,
        assistant_message_template="<|im_start|>assistant\n" if train_on_completions_only else None,
        pack_sequences=pack_sequences,
        num_proc=4,
    )

    ref = _run_reference_chat(monkeypatch, ds, tok, cfg, eos_ids)

    # Verify the fast path runs WITHOUT calling coordinated_map and matches bit-for-bit.
    with monkeypatch.context() as mp:
        mp.setattr(
            tokenization_mod,
            "coordinated_map",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast chat path should bypass coordinated_map")),
        )
        mp.setattr(tokenization_mod, "_DEFAULT_COORDINATED_MAP", tokenization_mod.coordinated_map)
        got = tokenize_dataset(ds, tok, cfg, split_name="train", eos_token_ids=eos_ids)

    assert got.column_names == ref.column_names
    assert len(got) == len(ref) and len(got) < len(ds)
    for col in ref.column_names:
        assert got[col] == ref[col], f"Mismatch in column {col}"


def test_fast_chat_tools_field_empty_rows_and_worker_exception_preservation(monkeypatch) -> None:
    """Unbatched tools_field branch, empty dataset/rows, and COW-fork ValueError propagation match reference."""
    tok = _build_chat_fast_tokenizer(adds_leading_bos=False, chat_template=_TOOLS_TEMPLATE)
    eos_ids = frozenset({int(tok.eos_token_id)})
    tool_spec = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]

    # 1. Unbatched branch with tools_field across COW fork workers (>512 rows).
    convs = [
        [
            {"role": "user", "content": f"call {i}"},
            {"role": "assistant", "content": f"done {i}"},
        ]
        for i in range(540)
    ]
    tools_col = [tool_spec if i % 2 == 0 else None for i in range(540)]
    ds_tools = Dataset.from_dict({"messages": convs, "tools": tools_col})
    cfg_tools = PreprocessingConfig(
        model_name_or_path="dummy/chat-tools",
        mode="chat",
        conversation_field="messages",
        tools_field="tools",
        max_length=256,
        train_on_completions_only=True,
        assistant_message_template="<|im_start|>assistant\n",
        pack_sequences=False,
        num_proc=4,
    )
    ref_tools = _run_reference_chat(monkeypatch, ds_tools, tok, cfg_tools, eos_ids)
    got_tools = tokenize_dataset(ds_tools, tok, cfg_tools, split_name="train", eos_token_ids=eos_ids)
    for col in ref_tools.column_names:
        assert got_tools[col] == ref_tools[col]

    # 2. Empty dataset returns empty Dataset with matching columns.
    empty_ds = Dataset.from_dict({"messages": []})
    empty_cfg = PreprocessingConfig(
        model_name_or_path="dummy/chat-empty",
        mode="chat",
        conversation_field="messages",
        max_length=128,
        train_on_completions_only=False,
        pack_sequences=False,
        num_proc=1,
    )
    empty_out = tokenize_dataset(empty_ds, tok, empty_cfg, split_name="train", eos_token_ids=eos_ids)
    assert len(empty_out) == 0
    assert empty_out.column_names == ["input_ids", "attention_mask"]

    # 3. Empty rendered rows ("") with adds_leading_bos=True/False match reference bit-for-bit.
    # Use a template that legitimately renders "" for an empty-content message (HF 5.24 rejects empty message lists).
    empty_render_tmpl = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    for add_bos in (False, True):
        btok = _build_chat_fast_tokenizer(adds_leading_bos=add_bos, chat_template=empty_render_tmpl)
        beos = frozenset({int(btok.eos_token_id)})
        ds_e = Dataset.from_dict(
            {
                "messages": [
                    [{"role": "user", "content": ""}],
                    [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                ]
            }
        )
        cfg_e = PreprocessingConfig(
            model_name_or_path="dummy/chat-empty-row",
            mode="chat",
            conversation_field="messages",
            max_length=128,
            train_on_completions_only=False,
            pack_sequences=False,
            num_proc=1,
        )
        ref_e = _run_reference_chat(monkeypatch, ds_e, btok, cfg_e, beos)
        got_e = tokenize_dataset(ds_e, btok, cfg_e, split_name="train", eos_token_ids=beos)
        assert got_e["input_ids"] == ref_e["input_ids"]

    # 3b. Verify unpadded_untruncated protects tokenize_chat_dataset_fast when backend padding/truncation is enabled.
    btok_p = _build_chat_fast_tokenizer(adds_leading_bos=False)
    probe_tokenizer_specials(btok_p)  # populate cache before enabling padding/truncation
    btok_p.backend_tokenizer.enable_padding(pad_id=btok_p.pad_token_id, length=64)
    btok_p.backend_tokenizer.enable_truncation(max_length=4)
    try:
        ds_p = Dataset.from_dict(
            {"messages": [[{"role": "user", "content": "hello world testing padding and truncation"}]]}
        )
        cfg_p = PreprocessingConfig(
            model_name_or_path="dummy/chat-pad",
            mode="chat",
            conversation_field="messages",
            max_length=128,
            train_on_completions_only=False,
            pack_sequences=False,
            num_proc=1,
        )
        out_p = tokenize_chat_dataset_fast(
            ds_p,
            btok_p,
            cfg_p,
            "train",
            eos_token_ids=frozenset({int(btok_p.eos_token_id)}),
            render_kwargs={"conversation_field": "messages"},
            out_features=Features({"input_ids": Sequence(Value("int32")), "attention_mask": Sequence(Value("int8"))}),
            response_token_ids=None,
            span_bounds=None,
            span_policy=PADDED_SPAN_POLICY,
        )
        assert btok_p.backend_tokenizer.padding is not None
        assert btok_p.backend_tokenizer.truncation is not None
        assert 4 < len(out_p["input_ids"][0]) < 64
    finally:
        btok_p.backend_tokenizer.no_padding()
        btok_p.backend_tokenizer.no_truncation()

    # 4. COW-fork worker ValueError (image part in row > 512) propagates as ValueError, not RuntimeError.
    bad_convs = [[{"role": "user", "content": [{"type": "text", "text": f"ok {i}"}]}] for i in range(540)]
    bad_convs[400] = [{"role": "user", "content": [{"type": "image", "text": "x.png"}]}]
    ds_bad = Dataset.from_dict({"messages": bad_convs})
    cfg_bad = PreprocessingConfig(
        model_name_or_path="dummy/chat-bad",
        mode="chat",
        conversation_field="messages",
        max_length=128,
        train_on_completions_only=False,
        pack_sequences=False,
        num_proc=4,
    )
    with pytest.raises(ValueError, match="image"):
        tokenize_dataset(ds_bad, tok, cfg_bad, split_name="train", eos_token_ids=eos_ids)


def test_fast_chat_native_unavailable_and_nonbatched_template_fallbacks(monkeypatch) -> None:
    """Pipeline falls back cleanly when C99 library is unavailable or apply_chat_template rejects batched lists."""
    tok = _build_chat_fast_tokenizer(adds_leading_bos=False)
    eos_ids = frozenset({int(tok.eos_token_id)})
    ds = Dataset.from_dict(
        {
            "messages": [
                [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}] for i in range(8)
            ]
        }
    )
    cfg = PreprocessingConfig(
        model_name_or_path="dummy/chat-fb",
        mode="chat",
        conversation_field="messages",
        max_length=128,
        train_on_completions_only=True,
        assistant_message_template="<|im_start|>assistant\n",
        pack_sequences=False,
        num_proc=1,
    )
    ref = _run_reference_chat(monkeypatch, ds, tok, cfg, eos_ids)

    orig_apply = tok.apply_chat_template

    def _single_only_apply(conversation, *args, **kwargs):
        if conversation and isinstance(conversation[0], list):
            raise AttributeError("single conversation only")
        return orig_apply(conversation, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(bpe_encoder_mod, "_load_native_library", lambda: None)
        mp.setattr(bpe_encoder_mod, "_load_native_chat_pack_library", lambda: None)
        mp.setattr(tok, "apply_chat_template", _single_only_apply)
        got = tokenize_dataset(ds, tok, cfg, split_name="train", eos_token_ids=eos_ids)

    for col in ref.column_names:
        assert got[col] == ref[col]


def test_fast_chat_closes_open_final_assistant_turn_and_raises_when_all_dropped(monkeypatch) -> None:
    """Open final assistant turns receive the probed closer token identically, and all-dropped splits raise."""
    tok = _build_chat_fast_tokenizer(adds_leading_bos=False, chat_template=_OPEN_END_TEMPLATE)
    eos_ids = frozenset({int(tok.eos_token_id)})
    convs = [
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "open final turn"},
        ],
        [
            {"role": "user", "content": "hi again"},
            {"role": "assistant", "content": "closed explicitly<|im_end|>   \n\n"},
        ],
    ]
    ds = Dataset.from_dict({"messages": convs})
    cfg = PreprocessingConfig(
        model_name_or_path="dummy/chat-open",
        mode="chat",
        conversation_field="messages",
        max_length=256,
        train_on_completions_only=True,
        assistant_message_template="<|im_start|>assistant\n",
        pack_sequences=False,
        num_proc=1,
    )

    ref = _run_reference_chat(monkeypatch, ds, tok, cfg, eos_ids)
    got = tokenize_dataset(ds, tok, cfg, split_name="train", eos_token_ids=eos_ids)
    for col in ref.column_names:
        assert got[col] == ref[col]
    assert got["input_ids"][0][-1] == tok.eos_token_id

    tiny_cfg = PreprocessingConfig(
        model_name_or_path="dummy/chat-open",
        mode="chat",
        conversation_field="messages",
        max_length=4,
        train_on_completions_only=True,
        assistant_message_template="<|im_start|>assistant\n",
        pack_sequences=False,
        num_proc=1,
    )
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(ds, tok, tiny_cfg, split_name="train", eos_token_ids=eos_ids)


def test_c99_chat_labels_matches_python_spans_with_injected_blocks_and_misses() -> None:
    """C99 bpe_build_chat_labels matches Python resolve_completion_spans bit-for-bit across all span edge cases."""
    turn_opener = 10
    inj = InjectedBlock(opener=20, head=21, closer=22)
    eos_ids = frozenset({19, 20})
    span_bounds = SpanBounds(turn_opener=turn_opener, injected_block=inj)

    for resp in ([10, 11, 12], [10, 10], [10, 19, 12]):
        base_seqs = [
            [10, 5, 1, 2, 19, *resp, 3, 4, 19, 10, 5, 6, 19, *resp, 7, 8, 19],
            [*resp, 3, 20, 40, 22, 21, 41, 22, 50, 51, 19],
            [*resp, 3, 20, 40, 19, 22, 50, 19],  # terminator inside injected block stops resume
            [*resp, 3, 20, 40, 41],  # unclosed injected block
            [*resp, 3, 4, 10, 5, 6, 19],  # turn_opener cuts turn before EOS
            [*resp, 3, 4, 5],  # no terminator at all (tests eos_fallback_to_end)
            [10, 10, 10, 3, 19],  # overlapping markers when resp == [10, 10]
            [10, 5, 1, 2, 19],  # no response marker -> miss=1
        ]
        seqs = base_seqs * 40  # 320 rows exercises multi-threaded (>256 rows) pthreads path.
        flat_ids = np.asarray([t for s in seqs for t in s], dtype=np.int32)
        offs = np.empty(len(seqs) + 1, dtype=np.int32)
        offs[0] = 0
        np.cumsum([len(s) for s in seqs], out=offs[1:])

        for policy in (PADDED_SPAN_POLICY, PACKED_SPAN_POLICY):
            for include_marker in (True, False):
                eff_policy = {**policy, "include_marker": include_marker}
                got_labels, got_miss = build_chat_labels_array(
                    flat_ids,
                    offs,
                    response_token_ids=resp,
                    eos_token_ids=eos_ids,
                    include_marker=include_marker,
                    eos_fallback_to_end=eff_policy["eos_fallback_to_end"],
                    turn_opener=turn_opener,
                    inj_opener=inj.opener,
                    inj_head=inj.head,
                    inj_closer=inj.closer,
                    ignore_index=LABEL_IGNORE_INDEX,
                    num_threads=4,
                )
                for idx, seq in enumerate(seqs):
                    s0, s1 = int(offs[idx]), int(offs[idx + 1])
                    starts, ends = resolve_completion_spans(
                        seq,
                        resp,
                        eos_ids,
                        train_on_last_assistant_only=False,
                        span_bounds=span_bounds,
                        **eff_policy,
                    )
                    matched = bool(starts)
                    if not matched or all(e == -1 for e in ends):
                        expected_lbl = [LABEL_IGNORE_INDEX] * len(seq)
                        expected_miss = 2 if matched else 1
                    else:
                        expected_lbl = build_span_labels(seq, seq, (starts, ends))
                        expected_miss = 0
                    assert got_labels[s0:s1].tolist() == expected_lbl, f"Row {idx} resp={resp} policy={eff_policy}"
                    assert int(got_miss[idx]) == expected_miss, f"Miss row {idx} resp={resp} policy={eff_policy}"


def test_c99_chat_labels_segment_closer_matches_python_bit_for_bit() -> None:
    """C99 bpe_build_chat_labels matches Python resolve_completion_spans bit-for-bit with segment_closer (<|eom|>)."""
    turn_opener = 10
    seg_closer = 18
    inj = InjectedBlock(opener=20, head=21, closer=22)
    eos_ids = frozenset({19, 20})
    for seg_closer in (18, 10, 19):
        span_bounds = SpanBounds(turn_opener=turn_opener, injected_block=inj, segment_closer=seg_closer)
        for resp in ([10, 11, 12], [10], [10, 10]):
            base_seqs = [
                # 2-segment assistant turn (reasoning -> <|eom|> -> final answer -> <|eot|>).
                [10, 5, 1, 19, *resp, 3, 4, seg_closer, *resp, 6, 7, 19],
                # 3-segment turn (reasoning -> <|eom|> -> tool call -> <|eom|> -> answer -> <|eot|>).
                [*resp, 3, seg_closer, *resp, 4, 5, seg_closer, *resp, 6, 19],
                # Multi-turn: turn 1 complete, turn 2 has 3 segments (exercises last_assistant_only=True chain start).
                [10, 5, 1, 19, *resp, 2, 19, 10, 5, 2, 19, *resp, 3, seg_closer, *resp, 4, seg_closer, *resp, 7, 19],
                # Multi-turn: turn 1 complete, turn 2 has 2 segments where segment 2 is truncated (no EOS).
                [10, 5, 1, 19, *resp, 2, 19, 10, 5, 2, 19, *resp, 3, seg_closer, *resp, 4, 5],
                # Marker inside text (does not open a message) must NOT merge with following segment.
                [10, 5, 1, 2, *resp, 3, seg_closer, *resp, 6, 7, 19],
                # Earlier segment_closer inside segment content must NOT merge.
                [10, 5, 1, 19, *resp, 3, seg_closer, 4, seg_closer, *resp, 6, 7, 19],
                # Segment continuation ending in an injected block that resumes.
                [10, 5, 1, 19, *resp, 3, seg_closer, *resp, 4, 20, 40, 22, 50, 51, 19],
                # No EOS anywhere in sequence (exercises eos_fallback_to_end=True across continued segments).
                [*resp, 3, 4, seg_closer, *resp, 6, 7],
                # Segment closer immediately after response marker (upper - 1 == content_start).
                [*resp, seg_closer, *resp, 6, 19],
                # Adjacent / overlapping markers with zero tokens between them.
                [10, 10, 10, 6, 19],
            ]
            seqs = base_seqs * 30  # 300 rows exercises multi-threaded pthreads path.
            flat_ids = np.asarray([t for s in seqs for t in s], dtype=np.int32)
            offs = np.empty(len(seqs) + 1, dtype=np.int32)
            offs[0] = 0
            np.cumsum([len(s) for s in seqs], out=offs[1:])

            for policy in (PADDED_SPAN_POLICY, PACKED_SPAN_POLICY):
                for include_marker in (True, False):
                    for last_only in (False, True):
                        eff_policy = {**policy, "include_marker": include_marker}
                        got_labels, got_miss = build_chat_labels_array(
                            flat_ids,
                            offs,
                            response_token_ids=resp,
                            eos_token_ids=eos_ids,
                            include_marker=include_marker,
                            bound_by_next_start=eff_policy["bound_by_next_start"],
                            eos_fallback_to_end=eff_policy["eos_fallback_to_end"],
                            train_on_last_assistant_only=last_only,
                            turn_opener=turn_opener,
                            inj_opener=inj.opener,
                            inj_head=inj.head,
                            inj_closer=inj.closer,
                            segment_closer=seg_closer,
                            ignore_index=LABEL_IGNORE_INDEX,
                            num_threads=4,
                        )
                        for idx, seq in enumerate(seqs):
                            s0, s1 = int(offs[idx]), int(offs[idx + 1])
                            starts, ends = resolve_completion_spans(
                                seq,
                                resp,
                                eos_ids,
                                train_on_last_assistant_only=last_only,
                                span_bounds=span_bounds,
                                **eff_policy,
                            )
                            matched = bool(starts)
                            if not matched or all(e == -1 for e in ends):
                                expected_lbl = [LABEL_IGNORE_INDEX] * len(seq)
                                expected_miss = 2 if matched else 1
                            else:
                                expected_lbl = build_span_labels(seq, seq, (starts, ends))
                                expected_miss = 0
                            assert got_labels[s0:s1].tolist() == expected_lbl, (
                                f"Row {idx} seg={seg_closer} resp={resp} policy={eff_policy} last_only={last_only}"
                            )
                            assert int(got_miss[idx]) == expected_miss, (
                                f"Miss row {idx} seg={seg_closer} resp={resp} policy={eff_policy} last_only={last_only}"
                            )


def test_c99_finalize_chat_ids_and_span_miss_warning() -> None:
    """finalize_chat_ids_array prepends BOS, appends closers, filters max_length, and chat path warns on misses."""
    in_ids = np.asarray([1, 2, 3, 4, 5, 6, 7], dtype=np.int32)
    in_offs = np.asarray([0, 0, 2, 7], dtype=np.int32)
    closers = np.asarray([99, -1, 88], dtype=np.int32)
    out_ids, out_offs = finalize_chat_ids_array(in_ids, in_offs, bos_id=100, row_closer_id=closers, max_length=4)
    assert out_offs.tolist() == [0, 2, 5]
    assert out_ids.tolist() == [100, 99, 100, 1, 2]

    # Multi-chunk, multi-threaded finalize_chat_ids_chunks matches single-chunk finalize_chat_ids_array bit-for-bit,
    # including empty chunks, sliced non-zero initial offsets, BOS prepend, per-row closers, and >max_length filtering.
    rng = np.random.default_rng(7)
    n_rows_mt = 3000
    chunk_ids_list: list[np.ndarray] = []
    chunk_offs_list: list[np.ndarray] = []
    flat_ids_parts: list[np.ndarray] = []
    flat_lens: list[int] = []
    row_closers_mt = rng.choice([-1, -1, -1, 99, 88], size=n_rows_mt).astype(np.int32)
    sizes = [0, 700, 0, 1100, 1200]
    for c_idx, sz in enumerate(sizes):
        if sz == 0:
            chunk_ids_list.append(np.empty(0, dtype=np.int32))
            chunk_offs_list.append(np.zeros(1, dtype=np.int32))
            continue
        lens = rng.integers(0, 14, size=sz, dtype=np.int32)
        pad_prefix = 5 if c_idx == 1 else 0
        c_offs = np.empty(sz + 1, dtype=np.int32)
        c_offs[0] = pad_prefix
        np.cumsum(lens, out=c_offs[1:])
        c_offs[1:] += pad_prefix
        c_vals = rng.integers(1, 500, size=int(c_offs[-1]), dtype=np.int32)
        chunk_ids_list.append(c_vals)
        chunk_offs_list.append(c_offs)
        flat_ids_parts.append(c_vals[pad_prefix:])
        flat_lens.extend(lens.tolist())
    flat_in_ids = np.concatenate(flat_ids_parts)
    flat_in_offs = np.empty(n_rows_mt + 1, dtype=np.int32)
    flat_in_offs[0] = 0
    np.cumsum(flat_lens, out=flat_in_offs[1:])
    ref_ids, ref_offs = finalize_chat_ids_array(
        flat_in_ids, flat_in_offs, bos_id=100, row_closer_id=row_closers_mt, max_length=10, num_threads=1
    )
    got_ids, got_offs = finalize_chat_ids_chunks(
        chunk_ids_list, chunk_offs_list, bos_id=100, row_closer_id=row_closers_mt, max_length=10, num_threads=4
    )
    assert np.array_equal(got_ids, ref_ids)
    assert np.array_equal(got_offs, ref_offs)
    # Also verify no-BOS / no-closer, empty input, all-filtered, and >INT32_MAX max_length sentinel clamping.
    ref_nb_ids, ref_nb_offs = finalize_chat_ids_array(
        flat_in_ids, flat_in_offs, bos_id=-1, row_closer_id=None, max_length=10**18, num_threads=1
    )
    got_nb_ids, got_nb_offs = finalize_chat_ids_chunks(
        chunk_ids_list, chunk_offs_list, bos_id=-1, row_closer_id=None, max_length=10**18, num_threads=4
    )
    assert np.array_equal(got_nb_ids, ref_nb_ids) and np.array_equal(got_nb_offs, ref_nb_offs)
    empty_ids, empty_offs = finalize_chat_ids_chunks(
        [], [], bos_id=-1, row_closer_id=None, max_length=16, num_threads=4
    )
    assert len(empty_ids) == 0 and empty_offs.tolist() == [0]
    filt_ids, filt_offs = finalize_chat_ids_chunks(
        chunk_ids_list, chunk_offs_list, bos_id=100, row_closer_id=None, max_length=0, num_threads=4
    )
    assert len(filt_ids) == 0 and filt_offs.tolist() == [0]

    tok = _build_chat_fast_tokenizer(adds_leading_bos=False)
    eos_ids = frozenset({int(tok.eos_token_id)})
    ds = Dataset.from_dict(
        {
            "messages": [
                [{"role": "user", "content": "only user"}],
                [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
            ]
        }
    )
    cfg = PreprocessingConfig(
        model_name_or_path="dummy/chat-warn",
        mode="chat",
        conversation_field="messages",
        max_length=128,
        train_on_completions_only=True,
        assistant_message_template="<|im_start|>assistant\n",
        pack_sequences=False,
        num_proc=1,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = tokenize_dataset(ds, tok, cfg, split_name="train", eos_token_ids=eos_ids)
    assert any("Could not find response key" in str(w.message) for w in caught)
    assert all(v == LABEL_IGNORE_INDEX for v in out["labels"][0])
    assert any(v != LABEL_IGNORE_INDEX for v in out["labels"][1])


def test_prepare_chat_text_split_fast_path_parity_caching_and_pack_chain(tmp_path, monkeypatch) -> None:
    """Runtime prepare_chat_text_split uses native C99 fast path, reuses .arrow caches, and chains into packing."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _build_chat_fast_tokenizer(adds_leading_bos=True)

    train_convs = [
        [{"role": "user", "content": f"short q{i}"}, {"role": "assistant", "content": f"ans {i}"}] for i in range(6)
    ]
    train_convs.append([{"role": "user", "content": "x " * 120}, {"role": "assistant", "content": "overlong"}])
    test_convs = [
        [{"role": "user", "content": "eval q"}, {"role": "assistant", "content": "eval a"}],
    ]
    ds = DatasetDict(
        {
            "train": Dataset.from_dict({"messages": train_convs, "source": ["s"] * len(train_convs)}),
            "test": Dataset.from_dict({"messages": test_convs}),
        }
    )
    args = SimpleNamespace(
        conversation_field="messages",
        system_prompt="Be concise.",
        model_supports_system_role=True,
        interleaved_thinking=False,
        tools_field=None,
        reasoning_effort_field=None,
    )
    training_config = SimpleNamespace(max_length=128, dataset_num_proc=1)

    # 1. Fast path must bypass Dataset.map and write .arrow cache files.
    with monkeypatch.context() as mp:
        mp.setattr(
            Dataset, "map", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast chat must bypass map()"))
        )
        fast_train, fast_test = data_setup_mod.prepare_chat_text_split(
            ds, tok, args, training_config, None, None, desc="runtime chat sft"
        )
    cache_files_1 = {f for f in os.listdir(tmp_path / "cache") if f.endswith(".arrow")}
    assert len(cache_files_1) == 2

    # 2. Second call reuses the exact same .arrow cache files with zero new files written.
    with monkeypatch.context() as mp:
        mp.setattr(
            Dataset, "map", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("cache hit must bypass map()"))
        )
        hit_train, hit_test = data_setup_mod.prepare_chat_text_split(
            ds, tok, args, training_config, None, None, desc="runtime chat sft"
        )
    cache_files_2 = {f for f in os.listdir(tmp_path / "cache") if f.endswith(".arrow")}
    assert cache_files_2 == cache_files_1
    assert hit_train["input_ids"] == fast_train["input_ids"]
    assert hit_test["input_ids"] == fast_test["input_ids"]

    # 3. Legacy coordinated_map_and_filter matches bit-for-bit.
    real_cmf = data_setup_mod.coordinated_map_and_filter
    with monkeypatch.context() as mp:
        mp.setattr(data_setup_mod, "coordinated_map_and_filter", lambda *a, **kw: real_cmf(*a, **kw))
        ref_train, ref_test = data_setup_mod.prepare_chat_text_split(
            ds, tok, args, training_config, None, None, desc="runtime chat sft"
        )
    assert fast_train["input_ids"] == ref_train["input_ids"]
    assert fast_train["attention_mask"] == ref_train["attention_mask"]
    assert fast_test["input_ids"] == ref_test["input_ids"]
    assert len(fast_train) == 6  # over-length row dropped

    # 4. Downstream coordinated_pack chains cleanly using the stamped cache key.
    packed = coordinated_pack(fast_train, seq_length=128, strategy="bfd", num_proc=1)
    assert len(packed) > 0

    # 5. All-dropped 0-row split and disabled-caching mode keep distinct train/test fingerprints.
    all_long = DatasetDict(
        {
            "train": Dataset.from_dict({"messages": [[{"role": "user", "content": "x " * 120}]]}),
            "test": Dataset.from_dict({"messages": [[{"role": "user", "content": "y " * 120}]]}),
        }
    )
    empty_train, empty_test = data_setup_mod.prepare_chat_text_split(
        all_long, tok, args, training_config, None, None, desc="runtime chat all-dropped"
    )
    assert len(empty_train) == 0 and len(empty_test) == 0
    assert empty_train.column_names == ["input_ids", "attention_mask"]

    was_caching = datasets.is_caching_enabled()
    datasets.disable_caching()
    try:
        nocache_train, nocache_test = data_setup_mod.prepare_chat_text_split(
            ds, tok, args, training_config, None, None, desc="runtime chat nocache"
        )
    finally:
        if was_caching:
            datasets.enable_caching()
    assert nocache_train._fingerprint != nocache_test._fingerprint
    assert nocache_train["input_ids"] == ref_train["input_ids"]
    assert nocache_test["input_ids"] == ref_test["input_ids"]


def test_c99_muse_chat_renderer_matches_jinja_and_falls_back_on_edge_cases() -> None:
    """Wave 22B 16-thread C99 Arrow Meta Muse renderer matches Python/Jinja bit-for-bit across Spark/Glimmer,
    multi-chunk sliced offsets, large_list/large_string, escaping, system_prompt, and falls back on non-standard rows."""
    repo_root = Path(__file__).resolve().parents[3]
    spark_tpl = (repo_root / "jinja-templates/muse-spark/muse-spark-fixed-date.jinja").read_text(encoding="utf-8")
    glimmer_tpl = (repo_root / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text(
        encoding="utf-8"
    )
    base_convs = [
        [],
        [{"role": "user", "content": "Hello!"}],
        [
            {"role": "user", "content": "Check <|eot|> <image> <video> <audio> <<image> tags."},
            {"role": "assistant", "content": "Escaped <|start|> ok."},
            {"role": "user", "content": ""},
            {"role": "assistant", "content": None},
        ],
        [
            {
                "role": "system",
                "content": "Use Reasoning effort: low. Reasoning Effort / reasoning effort / REASONING EFFORT.",
            },
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
        ],
        [
            {"role": "system", "content": "Keep reasoning strength: medium."},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ],
    ]
    rows = [base_convs[i % len(base_convs)] for i in range(320)]
    c0 = pa.array(rows[:100])
    c1_full = pa.array(rows[90:220])
    c1 = c1_full.slice(10, 120)
    c2 = pa.array(
        rows[220:],
        type=pa.large_list(pa.struct([("role", pa.large_string()), ("content", pa.large_string())])),
    )
    tbl_std = pa.Table.from_arrays([pa.chunked_array([c0, c1])], names=["messages"])
    tbl_large = pa.Table.from_arrays([pa.chunked_array([c2])], names=["messages"])

    specials = {"bos_token": "<|endoftext|>"}
    for tpl in (spark_tpl, glimmer_tpl):
        for sys_prompt in (None, "Be concise."):
            for strip_bos in (None, "<|endoftext|>", "<|start|>"):
                for tbl in (tbl_std, tbl_large):
                    params = jinja_worker_mod.resolve_muse_fast_template_params(
                        tpl,
                        specials,
                        {},
                        system_prompt=sys_prompt,
                        supports_system=True,
                        strip_bos_token=strip_bos,
                        add_generation_prompt=False,
                    )
                    assert params is not None
                    got_col, got_flags = render_muse_chat_table_native(tbl, "messages", params, num_threads=4)
                    ref_col, ref_flags = jinja_worker_mod.render_chat_table_in_process_fast(
                        tbl,
                        template_str=tpl,
                        special_tokens=specials,
                        static_kwargs={},
                        conv_field="messages",
                        system_prompt=sys_prompt,
                        supports_system=True,
                        strip_bos_token=strip_bos,
                        wire_form_ok=True,
                    )
                    assert got_col.to_pylist() == ref_col.to_pylist()
                    assert np.array_equal(got_flags, ref_flags)

    dev_tbl = pa.table(
        {"messages": [[{"role": "developer", "content": "Dev rules"}, {"role": "user", "content": "hi"}]]}
    )
    for sp_text in (None, "Use <|eot|> and Reasoning effort: low."):
        spark_params = jinja_worker_mod.resolve_muse_fast_template_params(
            spark_tpl, specials, {}, system_prompt=sp_text, strip_bos_token="<|endoftext|>"
        )
        assert spark_params is not None
        got_dev, got_dev_f = render_muse_chat_table_native(dev_tbl, "messages", spark_params, num_threads=2)
        ref_dev, ref_dev_f = jinja_worker_mod.render_chat_table_in_process_fast(
            dev_tbl,
            template_str=spark_tpl,
            special_tokens=specials,
            static_kwargs={},
            conv_field="messages",
            system_prompt=sp_text,
            supports_system=True,
            strip_bos_token="<|endoftext|>",
            wire_form_ok=True,
        )
        assert got_dev.to_pylist() == ref_dev.to_pylist() and np.array_equal(got_dev_f, ref_dev_f)

    # Non-ASCII system_prompt must return None from resolve_muse_fast_template_params; all-empty content chunk works.
    assert (
        jinja_worker_mod.resolve_muse_fast_template_params(
            spark_tpl, specials, {}, system_prompt="Be concise café", strip_bos_token="<|endoftext|>"
        )
        is None
    )
    empty_content_tbl = pa.table(
        {"messages": [[{"role": "user", "content": ""}, {"role": "assistant", "content": ""}]]}
    )
    got_ec, _ = render_muse_chat_table_native(empty_content_tbl, "messages", spark_params, num_threads=1)
    assert got_ec is not None and len(got_ec) == 1

    for bad_rows in (
        [[{"role": "system", "content": "Non-ASCII café"}, {"role": "user", "content": "hi"}]],
        [[{"role": "tool", "content": "out"}]],
        [[{"role": None, "content": "hi"}]],
        [
            [
                {"role": "user", "content": "q", "reasoning_content": None},
                {"role": "assistant", "content": "a", "reasoning_content": "think"},
            ]
        ],
    ):
        bad_tbl = pa.table({"messages": bad_rows})
        assert render_muse_chat_table_native(bad_tbl, "messages", spark_params, num_threads=2) is None
    all_null_extra = pa.table(
        {
            "messages": [
                [
                    {"role": "user", "content": "q", "reasoning_content": None},
                    {"role": "assistant", "content": "a", "reasoning_content": None},
                ]
            ]
        }
    )
    got_ex, _ = render_muse_chat_table_native(all_null_extra, "messages", spark_params, num_threads=2)
    assert got_ex is not None and len(got_ex) == 1


def test_fused_prepare_chat_text_split_packing_matches_unfused_bit_for_bit(tmp_path, monkeypatch) -> None:
    """Wave 22C fused prepare_chat_text_split(pack_strategy=...) matches separate tokenize + coordinated_pack
    bit-for-bit across bfd/wrapped, pack_eval=True/False, caching, and empty splits."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _build_chat_fast_tokenizer(adds_leading_bos=True)
    train_convs = [
        [
            {"role": "user", "content": f"q{i} " * (1 + (i % 5))},
            {"role": "assistant", "content": f"a{i} " * (1 + (i % 3))},
        ]
        for i in range(40)
    ]
    train_convs.append([{"role": "user", "content": "z " * 120}, {"role": "assistant", "content": "drop"}])
    test_convs = [
        [{"role": "user", "content": f"eval q{i}"}, {"role": "assistant", "content": f"eval a{i}"}] for i in range(10)
    ]
    ds = DatasetDict(
        {"train": Dataset.from_dict({"messages": train_convs}), "test": Dataset.from_dict({"messages": test_convs})}
    )
    args = SimpleNamespace(
        conversation_field="messages",
        system_prompt=None,
        model_supports_system_role=True,
        interleaved_thinking=False,
        tools_field=None,
        reasoning_effort_field=None,
    )
    cfg = SimpleNamespace(max_length=128, dataset_num_proc=2)

    unfused_train, unfused_test = data_setup_mod.prepare_chat_text_split(
        ds, tok, args, cfg, None, None, desc="fused pack ref"
    )
    for strategy in ("bfd", "bfd_split", "wrapped"):
        ref_train = coordinated_pack(unfused_train, seq_length=128, strategy=strategy, split="train", num_proc=2)
        ref_test = coordinated_pack(unfused_test, seq_length=128, strategy=strategy, split="eval", num_proc=2)

        fused_train, fused_test = data_setup_mod.prepare_chat_text_split(
            ds, tok, args, cfg, None, None, desc=f"fused {strategy}", pack_strategy=strategy, pack_eval=True
        )
        assert fused_train.column_names == ["input_ids", "seq_lengths"]
        assert fused_test.column_names == ["input_ids", "seq_lengths"]
        assert fused_train["input_ids"] == ref_train["input_ids"]
        assert fused_train["seq_lengths"] == ref_train["seq_lengths"]
        assert fused_test["input_ids"] == ref_test["input_ids"]
        assert fused_test["seq_lengths"] == ref_test["seq_lengths"]

        fused_t2, unpacked_e2 = data_setup_mod.prepare_chat_text_split(
            ds, tok, args, cfg, None, None, desc=f"fused {strategy} noeval", pack_strategy=strategy, pack_eval=False
        )
        assert fused_t2["input_ids"] == ref_train["input_ids"]
        assert unpacked_e2.column_names == ["input_ids", "attention_mask"]
        assert unpacked_e2["input_ids"] == unfused_test["input_ids"]

    all_long = DatasetDict(
        {
            "train": Dataset.from_dict({"messages": [[{"role": "user", "content": "x " * 120}]]}),
            "test": Dataset.from_dict({"messages": [[{"role": "user", "content": "y " * 120}]]}),
        }
    )
    empty_t, empty_e = data_setup_mod.prepare_chat_text_split(
        all_long, tok, args, cfg, None, None, desc="fused empty", pack_strategy="bfd", pack_eval=True
    )
    assert len(empty_t) == 0 and len(empty_e) == 0
    assert empty_t.column_names == ["input_ids", "seq_lengths"]


def test_fused_c99_muse_chat_render_and_encode_matches_unfused_bit_for_bit(monkeypatch) -> None:
    """Wave 25A fused 1-pass C99 Arrow Meta Muse chat render + BPE encode matches the two-pass path bit-for-bit across
    Spark & Glimmer templates, max_length early-stop drops, multi-threading, and Rust fallback rows."""
    repo_root = Path(__file__).resolve().parents[3]
    spark_tpl = (repo_root / "jinja-templates/muse-spark/muse-spark-fixed-date.jinja").read_text(encoding="utf-8")
    glimmer_tpl = (repo_root / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text(
        encoding="utf-8"
    )

    rows: list[list[dict[str, str]]] = []
    for i in range(300):
        if i % 40 == 5:
            # Force Rust fallback splicing (non-inline lstrip added token) + NFC rows inside fused C99 encode_span.
            rows.append(
                [
                    {"role": "user", "content": f"cafe\u0301 {i} <|strip_fb|> hello"},
                    {"role": "assistant", "content": f"re\u0301sume\u0301 {i}"},
                ]
            )
        elif i % 35 == 7:
            # Oversized row that triggers cap_stop = max_length + 1 early exit and gets dropped cleanly.
            rows.append(
                [
                    {"role": "user", "content": "word " * 240},
                    {"role": "assistant", "content": "ans " * 240},
                ]
            )
        else:
            rows.append(
                [
                    {"role": "user", "content": f"Question {i} with <|eot|> tag"},
                    {"role": "assistant", "content": f"Answer {i} ok"},
                ]
            )
    ds = Dataset.from_dict({"messages": rows})

    for tpl in (spark_tpl, glimmer_tpl):
        for add_bos in (False, True):
            tok = _build_chat_fast_tokenizer(adds_leading_bos=add_bos, chat_template=tpl)
            tok.add_special_tokens(
                {
                    "additional_special_tokens": [
                        "<|start|>",
                        "<|message|>",
                        "<|eot|>",
                        "<|endoftext|>",
                        AddedToken("<|strip_fb|>", lstrip=True, special=True),
                    ]
                }
            )
            rkw = {
                "conversation_field": "messages",
                "system_prompt": None,
                "model_supports_system_role": True,
                "interleaved_thinking": False,
                "tools_field": None,
                "reasoning_effort_field": None,
            }
            eos_ids = frozenset({int(tok.eos_token_id)})
            fused_calls = 0
            orig_fused = render_and_encode_muse_chat_table_native

            def _spy_fused(*a, _orig=orig_fused, **kw):
                nonlocal fused_calls
                out = _orig(*a, **kw)
                if out is not None:
                    fused_calls += 1
                return out

            monkeypatch.setattr(chat_tok_mod, "render_and_encode_muse_chat_table_native", _spy_fused)
            fused_tbl = tokenize_chat_split_to_table(
                ds, tok, max_length=1024, eos_token_ids=eos_ids, render_kwargs=rkw, num_proc=4
            )
            assert fused_calls == 1, f"expected fused 1-pass C99 chat encode to run (add_bos={add_bos})"

            monkeypatch.setattr(chat_tok_mod, "render_and_encode_muse_chat_table_native", lambda *_a, **_kw: None)
            ref_tbl = tokenize_chat_split_to_table(
                ds, tok, max_length=1024, eos_token_ids=eos_ids, render_kwargs=rkw, num_proc=4
            )
            assert fused_tbl.column("input_ids").to_pylist() == ref_tbl.column("input_ids").to_pylist()
            assert fused_tbl.column("attention_mask").to_pylist() == ref_tbl.column("attention_mask").to_pylist()
            assert fused_tbl.num_rows < len(rows) and fused_tbl.num_rows > 250


def test_wave26_preencoded_muse_chat_tiles_and_direct_bfd_pack_bit_exact(monkeypatch) -> None:
    """Wave 26D pre-encoded Muse boilerplate + zero-copy turn-by-turn dynamic tiling + direct C99 multi-chunk BFD pack
    matches the two-pass render/encode + finalize + pack_arrow_table_batches path bit-for-bit across >1024 rows."""
    repo_root = Path(__file__).resolve().parents[3]
    spark_tpl = (repo_root / "jinja-templates/muse-spark/muse-spark-fixed-date.jinja").read_text(encoding="utf-8")
    glimmer_tpl = (repo_root / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text(
        encoding="utf-8"
    )

    rows: list[list[dict[str, str]]] = []
    for i in range(1150):
        if i % 97 == 3:
            rows.append(
                [
                    {"role": "system", "content": f"Custom rule {i}"},
                    {"role": "user", "content": f"u {i}"},
                    {"role": "assistant", "content": f"a {i}"},
                ]
            )
        elif i % 83 == 7:
            rows.append(
                [
                    {"role": "user", "content": "long " * 260},
                    {"role": "assistant", "content": "tail " * 260},
                ]
            )
        elif i % 29 == 1:
            rows.append(
                [
                    {"role": "user", "content": f"Check <|eot|> and <image> tag {i}"},
                    {"role": "assistant", "content": f"Done {i}"},
                ]
            )
        else:
            rows.append(
                [
                    {"role": "user", "content": f"Prompt {i} " * (1 + (i % 4))},
                    {"role": "assistant", "content": f"Reply {i} " * (1 + (i % 3))},
                ]
            )
    ds = Dataset.from_dict({"messages": rows})

    rkw = {
        "conversation_field": "messages",
        "system_prompt": None,
        "model_supports_system_role": True,
        "interleaved_thinking": False,
        "tools_field": None,
        "reasoning_effort_field": None,
    }

    for tpl in (spark_tpl, glimmer_tpl):
        for add_bos in (False, True):
            tok = _build_chat_fast_tokenizer(adds_leading_bos=add_bos, chat_template=tpl)
            tok.backend_tokenizer.normalizer = None
            tok.add_special_tokens(
                {"additional_special_tokens": ["<|start|>", "<|message|>", "<|eot|>", "<|endoftext|>"]}
            )
            eos_ids = frozenset({int(tok.eos_token_id)})

            # Verify preencode flag is actually enabled on clean Muse tokenizers.
            enc = chat_tok_mod.build_native_bpe_encoder(tok.backend_tokenizer, num_threads=2)
            assert enc is not None and enc.supports_muse_turn_preencode is True
            enc.close()

            kept_counts: list[int] = []
            packed_direct = tokenize_chat_split_to_table(
                ds,
                tok,
                max_length=1024,
                eos_token_ids=eos_ids,
                render_kwargs=rkw,
                num_proc=4,
                include_attention_mask=False,
                pack_strategy="bfd",
                kept_rows_out=kept_counts,
            )
            assert packed_direct.column_names == ["input_ids", "seq_lengths"]

            # Compare bit-exact against unfused two-pass render/encode + finalize + pack_arrow_table_batches.
            monkeypatch.setattr(chat_tok_mod, "render_and_encode_muse_chat_table_native", lambda *_a, **_kw: None)
            ref_unpacked = tokenize_chat_split_to_table(
                ds,
                tok,
                max_length=1024,
                eos_token_ids=eos_ids,
                render_kwargs=rkw,
                num_proc=4,
                include_attention_mask=False,
            )
            monkeypatch.undo()
            ref_packed = data_setup_mod.pack_arrow_table_batches(ref_unpacked, 1024, "bfd", num_workers=4)

            assert sum(kept_counts) == ref_unpacked.num_rows
            assert 1100 < ref_unpacked.num_rows < len(rows)
            assert packed_direct.column("input_ids").to_pylist() == ref_packed.column("input_ids").to_pylist()
            assert packed_direct.column("seq_lengths").to_pylist() == ref_packed.column("seq_lengths").to_pylist()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
