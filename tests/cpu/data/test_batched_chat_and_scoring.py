#!/usr/bin/env python3
"""Parity tests for batched chat row processing, reward scoring encoding, and preallocated VLM collation."""

from __future__ import annotations

import types
import warnings

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BatchEncoding, PreTrainedTokenizerFast

from halo.data.chat_render import render_chat_template, tokenize_rendered
from halo.data.collators.vlm import PreprocessedVLMDataCollator
from halo.data.pipeline.text_rows import build_chat_batch_processor, build_chat_row_processor
from halo.entrypoints.reward_scoring import OverlongConversationError, encode_for_scoring, prepend_answer_context
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_CHAT_TEMPLATE = (
    "{%- for m in messages -%}"
    "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
)


def _build_local_chat_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<unk>": 3}
    for idx, tok in enumerate(
        (
            "user",
            "assistant",
            "system",
            "Hi",
            "Hello!",
            "Word",
            "Too",
            "long.",
            "2",
            "+",
            "2?",
            "4",
            "Be",
            "helpful.",
            "Short",
            "question?",
            "Yes.",
            "Longer",
            "question",
            "with",
            "several",
            "words",
            "to",
            "force",
            "padding.",
            "Detailed",
            "reply",
            "explaining",
            "the",
            "answer",
            "clearly.",
            "42",
        ),
        start=4,
    ):
        vocab[tok] = idx
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<|endoftext|>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token="<unk>",
        chat_template=_CHAT_TEMPLATE,
    )


@pytest.mark.parametrize("add_generation_prompt", [False, True])
@pytest.mark.parametrize("system_prompt", [None, "Be helpful."])
def test_build_chat_batch_processor_matches_row_processor(add_generation_prompt, system_prompt) -> None:
    """build_chat_batch_processor matches build_chat_row_processor on kept and over-length rejected rows."""
    tokenizer = _build_local_chat_tokenizer()
    eos_ids = frozenset({tokenizer.eos_token_id})
    conversations = [
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
        [{"role": "user", "content": "Word " * 80}, {"role": "assistant", "content": "Too long."}],
        [{"role": "user", "content": "2 + 2?"}, {"role": "assistant", "content": "4"}],
    ]
    kwargs = {
        "tokenizer": tokenizer,
        "max_length": 48,
        "conversation_field": "messages",
        "system_prompt": system_prompt,
        "add_generation_prompt": add_generation_prompt,
        "eos_token_ids": eos_ids,
    }
    row_fn = build_chat_row_processor(**kwargs)
    batch_fn = build_chat_batch_processor(**kwargs)

    ref_rows = [row_fn({"messages": conv}) for conv in conversations]
    got_batch = batch_fn({"messages": conversations})
    assert len(got_batch["input_ids"]) == len(conversations)
    for idx, ref in enumerate(ref_rows):
        assert set(got_batch) == set(ref)
        for key, val in ref.items():
            assert got_batch[key][idx] == val, (idx, key)


@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_encode_for_scoring_matches_tokenizer_pad_and_raises_overlong(padding_side) -> None:
    """encode_for_scoring matches per-row render+tokenize+tokenizer.pad and enforces model_max_length."""
    tokenizer = _build_local_chat_tokenizer()
    tokenizer.padding_side = padding_side
    tokenizer.model_max_length = 256
    conversations = [
        [{"role": "user", "content": "Short question?"}, {"role": "assistant", "content": "Yes."}],
        [
            {"role": "user", "content": "Longer question with several words to force padding."},
            {"role": "assistant", "content": "Detailed reply explaining the answer clearly."},
        ],
    ]
    got = encode_for_scoring(tokenizer, conversations, correct_answer="42")
    ref_encoded = [
        tokenize_rendered(
            tokenizer, render_chat_template(tokenizer, prepend_answer_context(conv, "42")), truncation=False
        )
        for conv in conversations
    ]
    ref = tokenizer.pad(ref_encoded, padding=True, return_tensors="pt")
    assert isinstance(got, BatchEncoding)
    assert set(got) == set(ref)
    for key in ref:
        assert torch.equal(got[key], ref[key]), key

    tokenizer.model_max_length = 5
    with pytest.raises(OverlongConversationError):
        encode_for_scoring(tokenizer, conversations, correct_answer=None)


def test_preprocessed_vlm_collator_preallocated_matches_reference() -> None:
    """PreprocessedVLMDataCollator pads ids/masks/labels and stacks fp16 pixel_values cleanly on mixed batches."""
    tok = types.SimpleNamespace(pad_token_id=99)
    collator = PreprocessedVLMDataCollator(tok, max_length=16)
    pix0 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float16)
    pix2 = np.array([[7.0, 8.0, 9.0]], dtype=np.float16)
    examples = [
        {
            "input_ids": [1, 2, 3, 4],
            "attention_mask": [1, 1, 1, 1],
            "labels": [-100, -100, 3, 4],
            "pixel_values": pix0.tobytes(),
            "pixel_values_shape": list(pix0.shape),
            "image_grid_thw": [[1, 2, 2]],
        },
        {
            "input_ids": [5, 6],
            "attention_mask": [1, 1],
            "labels": [-100, 6],
            "pixel_values": None,
            "pixel_values_shape": None,
            "image_grid_thw": None,
        },
        {
            "input_ids": [7, 8, 9],
            "attention_mask": [1, 1, 1],
            "labels": [-100, 8, 9],
            "pixel_values": pix2.tobytes(),
            "pixel_values_shape": list(pix2.shape),
            "image_grid_thw": [[1, 4, 4]],
        },
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batch = collator(examples)
    assert not caught, [str(w.message) for w in caught]
    assert batch["input_ids"].tolist() == [[1, 2, 3, 4], [5, 6, 99, 99], [7, 8, 9, 99]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]]
    assert batch["labels"].tolist() == [
        [-100, -100, 3, 4],
        [-100, 6, LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX],
        [-100, 8, 9, LABEL_IGNORE_INDEX],
    ]
    assert batch["pixel_values"].dtype == torch.float32
    expected_pix = torch.from_numpy(np.concatenate([pix0, pix2], axis=0).astype(np.float32))
    assert torch.equal(batch["pixel_values"], expected_pix)
    assert batch["image_grid_thw"].tolist() == [[1, 2, 2], [1, 4, 4]]

    # Mismatched trailing pixel shapes must raise instead of silently broadcasting.
    bad_pix = np.array([[1.0]], dtype=np.float16)
    with pytest.raises(RuntimeError, match="mismatched pixel_values"):
        collator([examples[0], {**examples[2], "pixel_values": bad_pix.tobytes(), "pixel_values_shape": [1, 1]}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
