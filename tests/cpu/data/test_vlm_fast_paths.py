#!/usr/bin/env python3
"""Parity and safety tests for fast VLM media checks, terminator checks, over-length filtering, and batched
prompt-completion tokenization."""

from __future__ import annotations

import io
import types
from functools import partial

import numpy as np
import pytest
from datasets import Dataset, DatasetDict, Features, Sequence, Value, concatenate_datasets
from datasets import Image as ImageFeature
from datasets.features import Json
from PIL import Image
from tokenizers import AddedToken, Tokenizer, models
from transformers import PreTrainedTokenizerFast

from halo.data.collators.self_distill import SelfDistillVLMDataCollator, audit_self_distill_batch
from halo.data.conversation import reject_image_content, reject_unsupported_media_parts
from halo.data.pipeline.map_cache_key import rank_stable_dataset_id, stamp_cache_key
from halo.data.pipeline.preferences import (
    prepare_vlm_reward_dataset,
    prepare_vlm_smpo_dataset,
    render_vlm_preference_row,
    tokenize_vlm_preference_row,
)
from halo.data.pipeline.prompt_completion import tokenize_prompt_completions
from halo.data.pipeline.vlm_rows import (
    _filter_vlm_over_length,
    build_vlm_row_processor,
    prepare_vlm_dataset,
    vlm_map_features,
)
from halo.data.vlm_detection import _column_passes_media_check_fast, reject_unsupported_media_across_ranks
from halo.data.vlm_render import (
    _safe_eos_suffixes,
    decode_image_part,
    disable_image_decoding,
    render_vlm_training_text,
)


def _build_fast_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {chr(i): i for i in range(32, 127)}
    vocab["\n"] = 127
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.add_special_tokens(
        [
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<|pad|>", special=True),
        ]
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        pad_token="<|pad|>",
    )
    tok.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    )
    return tok


class _SimpleProcessor:
    def __init__(self, tokenizer: PreTrainedTokenizerFast, *, close_last: bool = True) -> None:
        self.tokenizer = tokenizer
        self.close_last = close_last

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        parts = []
        for idx, msg in enumerate(messages):
            content = msg["content"]
            text = "".join(p.get("text", "<img/>") for p in content) if isinstance(content, list) else content or ""
            tail = "<|im_end|>\n" if (self.close_last or idx < len(messages) - 1) else ""
            parts.append(f"<|im_start|>{msg['role']}\n{text}{tail}")
        return "".join(parts)


def test_media_check_fast_paths_and_refusals(monkeypatch) -> None:
    """O(1) string-content proof and C++ SIMD parts proof skip Python materialization while preserving all refusals."""
    plain_ds = Dataset.from_dict(
        {
            "prompt": [
                [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}],
                [{"role": "user", "content": "foo"}, {"role": "assistant", "content": "bar"}],
            ]
        }
    )
    assert _column_passes_media_check_fast(plain_ds, "prompt", reject_unsupported_media_parts)
    assert _column_passes_media_check_fast(plain_ds, "prompt", reject_image_content)

    # Confirm reject_unsupported_media_across_ranks never materializes the column on the O(1) path.
    with monkeypatch.context() as mp:
        mp.setattr(
            Dataset,
            "__getitem__",
            lambda self, key: (_ for _ in ()).throw(AssertionError("fast media check must not materialize column")),
        )
        reject_unsupported_media_across_ranks(plain_ds, ("prompt",), "Reward", reject_row=reject_image_content)

    # Parts-form text + thinking passes both checks; image passes unsupported-media but fails reject_image_content.
    parts_ds = Dataset.from_dict(
        {
            "chosen": [
                [
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "ok"}, {"type": "thinking", "text": "t"}],
                    }
                ],
                [{"role": "user", "content": [{"type": "image", "image": "x.png"}]}],
            ]
        }
    )
    assert _column_passes_media_check_fast(parts_ds, "chosen", reject_unsupported_media_parts)
    assert not _column_passes_media_check_fast(parts_ds, "chosen", reject_image_content)
    with pytest.raises(ValueError, match="carries an image content part"):
        reject_unsupported_media_across_ranks(parts_ds, ("chosen",), "Reward", reject_row=reject_image_content)

    # _indices selection dropping the image row MUST allow the clean slice to pass!
    clean_slice = parts_ds.select([0])
    assert _column_passes_media_check_fast(clean_slice, "chosen", reject_image_content)
    reject_unsupported_media_across_ranks(clean_slice, ("chosen",), "Reward", reject_row=reject_image_content)

    # Unsupported media part (video) must still raise identically.
    video_ds = Dataset.from_dict({"prompt": [[{"role": "user", "content": [{"type": "video", "video": "v.mp4"}]}]]})
    assert not _column_passes_media_check_fast(video_ds, "prompt", reject_unsupported_media_parts)
    with pytest.raises(ValueError, match="video"):
        reject_unsupported_media_across_ranks(video_ds, ("prompt",), "DPO")

    # Json() feature stores strings in Arrow but decodes to list[dict]: MUST NOT take the O(1) string bypass!
    json_features = Features({"prompt": [{"role": Value("string"), "content": Json()}]})
    json_ds = Dataset.from_dict(
        {"prompt": [[{"role": "user", "content": [{"type": "video", "video": "v.mp4"}]}]]},
        features=json_features,
    )
    assert not _column_passes_media_check_fast(json_ds, "prompt", reject_unsupported_media_parts)
    with pytest.raises(ValueError, match="video"):
        reject_unsupported_media_across_ranks(json_ds, ("prompt",), "DPO")

    # pa.null() type field and concatenated multi-chunk datasets pass safely without ArrowNotImplementedError.
    null_type_ds = Dataset.from_dict({"prompt": [[{"role": "user", "content": [{"type": None, "text": "hello"}]}]]})
    assert _column_passes_media_check_fast(null_type_ds, "prompt", reject_unsupported_media_parts)
    assert _column_passes_media_check_fast(null_type_ds, "prompt", reject_image_content)
    reject_unsupported_media_across_ranks(null_type_ds, ("prompt",), "Reward", reject_row=reject_image_content)

    cat_parts = concatenate_datasets([parts_ds.select([0]), parts_ds.select([0])])
    assert _column_passes_media_check_fast(cat_parts, "chosen", reject_image_content)
    reject_unsupported_media_across_ranks(cat_parts, ("chosen",), "Reward", reject_row=reject_image_content)

    # Custom reject_row or formatted dataset must fall back to the Python loop.
    seen: list[str] = []
    reject_unsupported_media_across_ranks(plain_ds, ("prompt",), "Custom", reject_row=lambda c, s: seen.append(s))
    assert len(seen) == 2
    assert not _column_passes_media_check_fast(plain_ds.with_format("numpy"), "prompt", reject_image_content)


def test_render_vlm_training_text_fast_terminator_check(monkeypatch) -> None:
    """Terminated assistant turns and user-ending turns skip full-document tokenization; open turns still close."""
    tok = _build_fast_tokenizer()
    eos_ids = frozenset({tok.eos_token_id})
    closed_proc = _SimpleProcessor(tok, close_last=True)
    open_proc = _SimpleProcessor(tok, close_last=False)

    history = [
        {"role": "user", "content": [{"type": "text", "text": "hello " * 100}]},
        {"role": "assistant", "content": [{"type": "text", "text": "answer " * 100}]},
    ]
    # Warm the tiny suffix cache on one call, then verify zero full-text tokenization on subsequent calls.
    expected = render_vlm_training_text(closed_proc, tok, history, eos_ids)
    assert expected.endswith("<|im_end|>\n")

    calls: list[str] = []
    orig_cls_call = type(tok).__call__

    def _spy(self, text, *args, **kwargs):
        if self is tok and isinstance(text, str):
            calls.append(text)
        return orig_cls_call(self, text, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(type(tok), "__call__", _spy)
        got = render_vlm_training_text(closed_proc, tok, history, eos_ids)
    assert got == expected
    assert calls == [], f"expected zero tokenizer calls on cached EOS suffix, saw {calls!r}"

    # User-ending turn also skips tokenization completely.
    user_only = [{"role": "user", "content": [{"type": "text", "text": "question"}]}]
    with monkeypatch.context() as mp:
        mp.setattr(type(tok), "__call__", _spy)
        got_u = render_vlm_training_text(open_proc, tok, user_only, eos_ids)
    assert got_u.endswith("question")
    assert calls == []

    # Open assistant turn still detects lack of terminator and appends closer.
    closed_text = render_vlm_training_text(open_proc, tok, history, eos_ids)
    assert closed_text.endswith("<|im_end|>")

    # Mutable set eos_token_ids and empty eos_token_ids both work without TypeError.
    assert render_vlm_training_text(closed_proc, tok, history, set(eos_ids)) == expected
    assert render_vlm_training_text(closed_proc, tok, history, frozenset()) == expected

    # Overlapping or whitespace-stripping added EOS token is rejected by _safe_eos_suffixes.
    vocab = {chr(i): i for i in range(32, 127)}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.add_special_tokens(
        [
            AddedToken("<|end|>", special=True),
            AddedToken("<|end|>extra", special=True),
            AddedToken("<|ls|>", special=True, lstrip=True),
        ]
    )
    overlap_tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|end|>")
    end_id = overlap_tok.convert_tokens_to_ids("<|end|>")
    ls_id = overlap_tok.convert_tokens_to_ids("<|ls|>")
    assert _safe_eos_suffixes(overlap_tok, frozenset({end_id, ls_id})) == ()


def test_filter_vlm_over_length_skips_image_decoding_and_matches_legacy(monkeypatch) -> None:
    """_filter_vlm_over_length never decodes images, passes through on 0 drops, and closes open turns accurately."""
    tok = _build_fast_tokenizer()
    eos_ids = frozenset({tok.eos_token_id})
    img_buf = io.BytesIO()
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(img_buf, format="PNG")
    png_bytes = img_buf.getvalue()

    short_hist = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hi"}], "fields_json": None},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}], "fields_json": None},
    ]
    long_hist = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "word " * 80}], "fields_json": None},
        {"role": "assistant", "content": [{"type": "text", "text": "reply"}], "fields_json": None},
    ]
    ds = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "history": [short_hist, long_hist, short_hist],
                    "images": [[{"bytes": png_bytes, "path": None}]] * 3,
                    "tools_json": [None, None, None],
                    "reasoning_effort": [None, None, None],
                },
                features=vlm_map_features(),
            )
        }
    )

    # Guard against ANY PIL image decode during _filter_vlm_over_length!
    with monkeypatch.context() as mp:
        mp.setattr(
            ImageFeature,
            "decode_example",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("filter must never decode images")),
        )
        mp.setattr(
            Dataset,
            "filter",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fast VLM filter must bypass Dataset.filter")),
        )
        # 1. Open template: measure closed length accurately and drop the long row without touching images.
        open_proc = _SimpleProcessor(tok, close_last=False)
        filtered = _filter_vlm_over_length(ds, open_proc, tok, 60, 1, None, eos_ids)
        assert len(filtered["train"]) == 2

        # 2. High budget: 0 rows dropped -> zero-copy passthrough returns the exact same Dataset object.
        kept_all = _filter_vlm_over_length(ds, open_proc, tok, 2000, 1, None, eos_ids)
        assert kept_all["train"] is ds["train"]

    # 3. Images remain intact and decodable on the kept rows after filtering.
    assert isinstance(filtered["train"][0]["images"][0], Image.Image)

    # 4. measured_history receives non-image extra columns cleanly.
    extra_ds = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "history": [short_hist, short_hist],
                    "images": [[{"bytes": png_bytes, "path": None}]] * 2,
                    "tools_json": [None, None],
                    "reasoning_effort": [None, None],
                    "hint": ["ok", "extra " * 60],
                },
                features=Features({**vlm_map_features(), "hint": Value("string")}),
            )
        }
    )

    def _add_hint(hist, row):
        return [*hist, {"role": "assistant", "content": [{"type": "text", "text": row["hint"]}], "fields_json": None}]

    stamp_cache_key(extra_ds["train"], "shared_vlm_map_key")
    hinted_a = _filter_vlm_over_length(extra_ds, _SimpleProcessor(tok), tok, 80, 1, partial(_add_hint), eos_ids)
    assert hinted_a["train"]["hint"] == ["ok"]

    def _add_alt_hint(hist, row):
        extra = "extra " * 60 if row["hint"] == "ok" else "ok"
        return [*hist, {"role": "assistant", "content": [{"type": "text", "text": extra}], "fields_json": None}]

    hinted_b = _filter_vlm_over_length(extra_ds, _SimpleProcessor(tok), tok, 80, 1, partial(_add_alt_hint), eos_ids)
    assert hinted_b["train"]["hint"] == ["extra " * 60]
    # Distinct kept selections at the same max_length must never collide on cache key!
    assert rank_stable_dataset_id(hinted_a["train"]) != rank_stable_dataset_id(hinted_b["train"])

    # All-dropped split raises the exact budget ValueError.
    with pytest.raises(ValueError, match="exceed max_length=1"):
        _filter_vlm_over_length(ds, _SimpleProcessor(tok), tok, 1, 1, None, eos_ids)


def test_prompt_completions_batched_non_joint_matches_per_item(monkeypatch) -> None:
    """Batched joint_boundary=False completion encoding on fast tokenizers matches single-string calls."""
    tok = _build_fast_tokenizer()
    eos_ids = frozenset({tok.eos_token_id})
    prompt = "<|im_start|>user\nQuestion<|im_end|>\n<|im_start|>assistant\n"
    completions = ["", "short answer", "longer answer with many tokens here", "done<|im_end|>\n"]

    for side in ("right", "left"):
        tok.truncation_side = side
        for cap in (None, 0, 12):
            list_calls = 0
            orig_cls_call = type(tok).__call__

            def _spy(self, text, *args, **kwargs):
                nonlocal list_calls
                if self is tok and isinstance(text, list):
                    list_calls += 1
                return orig_cls_call(self, text, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(type(tok), "__call__", _spy)
                got_p, got_c = tokenize_prompt_completions(
                    prompt,
                    completions,
                    tok,
                    max_prompt_length=64,
                    max_completion_length=cap,
                    truncation_mode="keep_start",
                    joint_boundary=False,
                    eos_token_ids=eos_ids,
                )
            assert list_calls == 1
            exp_c = []
            for comp in completions:
                ep, ec = tokenize_prompt_completions(
                    prompt,
                    [comp],
                    tok,
                    max_prompt_length=64,
                    max_completion_length=cap,
                    truncation_mode="keep_start",
                    joint_boundary=False,
                    eos_token_ids=eos_ids,
                )
                assert ep == got_p
                exp_c.extend(ec)
            assert got_c == exp_c


def _make_jpeg_bytes(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_prepare_vlm_dataset_preserves_raw_jpeg_bytes_and_matches_row_processor(monkeypatch, tmp_path) -> None:
    """prepare_vlm_dataset skips JPEG->PIL->PNG recompression while returning pixel-identical PIL images."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tok = _build_fast_tokenizer()
    proc = _SimpleProcessor(tok)
    eos_ids = frozenset({tok.eos_token_id})
    jpegs = [_make_jpeg_bytes(i) for i in range(4)]

    raw_ds = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "conversation": [
                        [{"role": "user", "content": f"desc {i}"}, {"role": "assistant", "content": f"ans {i}"}]
                        for i in range(4)
                    ],
                    "images": [[{"bytes": b, "path": None}] for b in jpegs],
                },
                features=Features(
                    {
                        "conversation": [{"role": Value("string"), "content": Value("string")}],
                        "images": Sequence(ImageFeature()),
                    }
                ),
            )
        }
    )
    # disable_image_decoding preserves rank-stable _halo_cache_key and skips non-default Image(mode="RGB").
    stamp_cache_key(raw_ds["train"], "pinned_vlm_key")
    casted = disable_image_decoding(raw_ds["train"])
    assert rank_stable_dataset_id(casted) == rank_stable_dataset_id(raw_ds["train"])
    rgb_ds = Dataset.from_dict(
        {"image": [{"bytes": jpegs[0], "path": None}]},
        features=Features({"image": ImageFeature(mode="RGB")}),
    )
    assert disable_image_decoding(rgb_ds) is rgb_ds
    with pytest.raises(ValueError, match="Unsupported image format"):
        decode_image_part({"type": "image", "image": {"bytes": b"", "path": None}}, passthrough_raw_images=True)
    with pytest.raises(ValueError, match="Unsupported image format"):
        decode_image_part({"type": "image", "image": {"bytes": None, "path": ""}}, passthrough_raw_images=True)

    args = types.SimpleNamespace(
        assistant_message_template="<|im_start|>assistant\n",
        train_on_completions_only=False,
        interleaved_thinking=False,
        reasoning_effort_field=None,
        tools_field=None,
        images_field="images",
        dataset="synthetic",
        conversation_field="conversation",
        system_prompt=None,
        model_supports_system_role=True,
    )

    with monkeypatch.context() as mp:
        mp.setattr(
            ImageFeature,
            "decode_example",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("prepare_vlm_dataset must not decode JPEG images")),
        )
        mapped = prepare_vlm_dataset(raw_ds, args, proc, tok, 256, 1, eos_token_ids=eos_ids)

    raw_view = disable_image_decoding(mapped["train"])
    for idx, expected_jpeg in enumerate(jpegs):
        stored = raw_view[idx]["images"][0]["bytes"]
        assert stored == expected_jpeg, "raw JPEG bytes must be preserved verbatim without PNG re-encoding"

    legacy_fn = build_vlm_row_processor(conversation_field="conversation", images_field="images")
    for idx in range(len(jpegs)):
        legacy_row = legacy_fn(raw_ds["train"][idx])
        got_row = mapped["train"][idx]
        got_hist = [{k: v for k, v in msg.items() if v is not None} for msg in got_row["history"]]
        assert got_hist == legacy_row["history"]
        assert np.array_equal(np.asarray(got_row["images"][0]), np.asarray(legacy_row["images"][0]))


def test_prepare_vlm_smpo_and_reward_preserve_jpeg_and_match_row_reference(monkeypatch, tmp_path) -> None:
    """VLM SMPO and VLM Reward prep skip JPEG->PNG round-trips and match per-row reference outputs bit-for-bit."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tok = _build_fast_tokenizer()
    proc = _SimpleProcessor(tok)
    eos_ids = frozenset({tok.eos_token_id})
    jpegs = [_make_jpeg_bytes(10 + i) for i in range(4)]

    raw_pref = Dataset.from_dict(
        {
            "prompt": [
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"q {i}"}]}]
                for i in range(4)
            ],
            "chosen": [[{"role": "assistant", "content": f"good answer {i}"}] for i in range(4)],
            "rejected": [
                [{"role": "assistant", "content": ("long " * 40) if i == 2 else f"bad answer {i}"}] for i in range(4)
            ],
            "images": [[{"bytes": b, "path": None}] for b in jpegs],
            "margin": [0.5, 1.0, 1.5, 2.0],
        },
        features=Features(
            {
                "prompt": [{"role": Value("string"), "content": [{"type": Value("string"), "text": Value("string")}]}],
                "chosen": [{"role": Value("string"), "content": Value("string")}],
                "rejected": [{"role": Value("string"), "content": Value("string")}],
                "images": Sequence(ImageFeature()),
                "margin": Value("float32"),
            }
        ),
    )

    with monkeypatch.context() as mp:
        mp.setattr(
            ImageFeature,
            "decode_example",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("VLM preference prep must not decode JPEG images")),
        )
        smpo_ds = prepare_vlm_smpo_dataset(
            raw_pref, proc, max_completion_length=32, eos_token_ids=eos_ids, num_proc=1, split_name="train"
        )
        reward_ds = prepare_vlm_reward_dataset(raw_pref, proc, max_length=120, num_proc=1, split_name="train")

    # Verify zero PNG re-encoding on both outputs.
    smpo_raw = disable_image_decoding(smpo_ds)
    for idx, expected_jpeg in enumerate(jpegs):
        assert smpo_raw[idx]["images"][0]["bytes"] == expected_jpeg
    reward_raw = disable_image_decoding(reward_ds)
    assert len(reward_ds) == 3, "row 2 exceeds max_length=120 and must be dropped image-free"
    for out_idx, orig_idx in enumerate((0, 1, 3)):
        assert reward_raw[out_idx]["images"][0]["bytes"] == jpegs[orig_idx]

    # Verify exact parity against per-row reference functions.
    for idx in range(len(raw_pref)):
        ref_smpo = tokenize_vlm_preference_row(
            raw_pref[idx],
            proc,
            max_prompt_length=None,
            max_completion_length=32,
            truncation_mode="keep_end",
            eos_token_ids=eos_ids,
        )
        got_smpo = smpo_ds[idx]
        assert got_smpo["prompt_text"] == ref_smpo["prompt_text"]
        assert got_smpo["prompt_overlap"] == ref_smpo["prompt_overlap"]
        assert got_smpo["chosen_input_ids"] == ref_smpo["chosen_input_ids"]
        assert got_smpo["rejected_input_ids"] == ref_smpo["rejected_input_ids"]
        assert np.array_equal(np.asarray(got_smpo["images"][0]), np.asarray(ref_smpo["images"][0]))

    for out_idx, orig_idx in enumerate((0, 1, 3)):
        ref_rew = render_vlm_preference_row(raw_pref[orig_idx], proc)
        got_rew = reward_ds[out_idx]
        assert got_rew["chosen_text"] == ref_rew["chosen_text"]
        assert got_rew["rejected_text"] == ref_rew["rejected_text"]
        assert got_rew["margin"] == pytest.approx(raw_pref[orig_idx]["margin"])
        assert np.array_equal(np.asarray(got_rew["images"][0]), np.asarray(ref_rew["images"][0]))


def test_audit_self_distill_vlm_batch_matches_row_alignment_contract() -> None:
    """audit_self_distill_batch accepts aligned VLM rows and raises on misaligned response tokens."""
    tok = _build_fast_tokenizer()
    proc = _SimpleProcessor(tok)
    collator = SelfDistillVLMDataCollator(
        processor=proc,
        tokenizer=tok,
        max_length=256,
        response_prompt_template="<|im_start|>assistant\n",
        train_on_completions_only=True,
        hint_template="Hint: {answer}",
        answer_field="answer",
        solution_field=None,
        confidence_power=1.0,
    )
    ok_history = [
        {"role": "user", "content": [{"type": "text", "text": "What is 2+2?"}], "fields_json": None},
        {"role": "assistant", "content": [{"type": "text", "text": "4"}], "fields_json": None},
    ]
    batch = {
        "history": [ok_history, ok_history],
        "answer": ["4", "four"],
        "tools_json": [None, None],
        "reasoning_effort": [None, None],
    }
    assert audit_self_distill_batch(batch, collator) == {}

    # A hint containing the response template marker shifts supervised teacher spans and must raise.
    bad_batch = {
        "history": [ok_history],
        "answer": ["<|im_start|>assistant\nspoiler"],
        "tools_json": [None],
        "reasoning_effort": [None],
    }
    with pytest.raises(ValueError):
        audit_self_distill_batch(bad_batch, collator)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
