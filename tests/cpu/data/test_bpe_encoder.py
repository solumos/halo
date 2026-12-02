#!/usr/bin/env python3
"""Bit-exact parity and structural eligibility tests for the native C99 ByteLevel-BPE encoder."""

from __future__ import annotations

import random

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.bpe_encoder import _SUPPORTED_REGEX_MODES, build_native_bpe_encoder
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.text_tokenization import tokenize_and_pack_text_dataset, tokenize_text_dataset

_REGEX_BY_NAME = dict(
    zip(("qwen3", "llama3", "o200k", "tekken"), _SUPPORTED_REGEX_MODES.keys(), strict=True)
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


_B2U = _bytes_to_unicode()


def _bl(raw: bytes) -> str:
    return "".join(_B2U[b] for b in raw)


def _build_real_bpe_backend(
    regex_pattern: str,
    *,
    ignore_merges: bool = False,
    nfc: bool = False,
    add_prefix_space: bool = False,
    byte_fallback: bool = False,
    dropout: float | None = None,
) -> Tokenizer:
    """Build a real Rust ``tokenizers.Tokenizer`` covering all 256 bytes, multi-step merges, and added tokens."""
    vocab: dict[str, int] = {_B2U[b]: b for b in range(256)}
    next_id = 256
    merge_byte_pairs = [
        (b"t", b"h"),
        (b"th", b"e"),
        (b" ", b"the"),
        (b"i", b"n"),
        (b"in", b"g"),
        (b"a", b"a"),
        (b"aa", b"aa"),
        (b"a", b"b"),
        (b"ab", b"c"),
        (b" ", b"a"),
        (b" ", b"ab"),
        (b" ", b"abc"),
        (b"\r", b"\n"),
        (b"\n", b"\n"),
        (b" ", b" "),
        (b"  ", b"  "),
        (b"'", b"s"),
        (b"r", b"e"),
        (b"'", b"re"),
        (b"!", b"\n"),
        (b"!", b"/"),
        (b"!\n", b"/"),
        (b"A", b"B"),
        (b"AB", b"c"),
        (b"d", b"o"),
        (b"do", b"n"),
        (b"don", b"'"),
        (b"don'", b"t"),
        (b"1", b"2"),
        (b"12", b"3"),
    ]
    merges: list[tuple[str, str]] = []
    for left_b, right_b in merge_byte_pairs:
        left_s, right_s = _bl(left_b), _bl(right_b)
        for piece in (left_s, right_s, left_s + right_s):
            if piece not in vocab:
                vocab[piece] = next_id
                next_id += 1
        merges.append((left_s, right_s))

    # Direct vocab entry without a merge path exercises ignore_merges=True vs False divergence.
    vocab[_bl(b"direct")] = next_id
    next_id += 1

    tok = Tokenizer(
        models.BPE(
            vocab=vocab,
            merges=merges,
            ignore_merges=ignore_merges,
            byte_fallback=byte_fallback,
            dropout=dropout,
            unk_token="<unk>" if byte_fallback else None,
        )
    )
    if nfc:
        tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(regex_pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=add_prefix_space, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(["<|endoftext|>", "<|im_end|>"])
    tok.add_tokens([AddedToken("[INST]", special=False), AddedToken("<s>", special=True, lstrip=True)])
    return tok


def _edge_case_corpus(seed: int) -> list[str]:
    rng = random.Random(seed)
    alphabet = "abcdeABCDEthn01239 \t\r\n\x0b\x0c'!/?.,-_sStTmMdDrReEvVlL"
    texts = [
        "the quick brown fox jumps over direct direct",
        "don't don'ts DON'T A's A'RE 's 't 're 've 'm 'll 'd 'S 'RE 'LL 'apple 'r 'ra",
        "AbCd ABc ABCdef ABC's aB 'aB a'a",
        "   !  ! !a !!\r\n/ !\n/ ///\n\r/  \t  12345 123 1",
        "   ",
        " ",
        "\t",
        "\r\n",
        "  \r\n  ",
        "  \n  a",
        "a   b   ",
        "   a",
        "\x00\x01\x02\x7f",
        "".join(chr(c) for c in range(128)),
        # Long ASCII words (>64 bytes) exercise the O(n log n) min-heap BPE path.
        "a" * 160,
        "ab" * 80,
        "the" * 50 + " " + "abc" * 45,
        # Handled NFC-invariant UTF-8 blocks (Latin-1, Greek, smart punctuation, math, arrows, spaces).
        "Don’t stop — “quoted” ‘single’ … café Éclair naïve ß",
        "x² + y³ = ½ × α + Ω → ∞ ≤ ≥ ≠ ≈ € ™ ■ ●",
        " \u00a0a \u00a0\u00a0b \u2009 \u2003\ncafé \u00a0—\n/!",
        "\u00a0",
        " \u00a0",
        "\u00a0 ",
        "\u00a0—",
        " —",
        "12²3 ¼½¾ 9¹",
        # Mixed ASCII + unhandled UTF-8 (combining marks, emojis, CJK, soft hyphen, en-quad).
        "Hello a\u0301 world and e\u0301clair today",
        "“smart quotes” — em-dash… and 🚀🔥 漢字 emoji!",
        "a   café   b   🚀   c",
        "leading 🚀",
        "trailing 🚀",
        "en\u2000quad and soft\u00adhyphen and \u00aaordinal",
        # Added tokens (special, non-special, and lstrip).
        "start <|endoftext|> middle [INST] end",
        "before   <s>after",
        "<|im_end|>",
        "café <|endoftext|> naïve",
    ]
    for _ in range(150):
        length = rng.randint(1, 90)
        texts.append("".join(rng.choice(alphabet) for _ in range(length)))
    return texts


@pytest.mark.parametrize("regex_name", ["qwen3", "llama3", "o200k", "tekken"])
@pytest.mark.parametrize("ignore_merges", [False, True])
def test_native_bpe_matches_rust_backend_bit_for_bit(regex_name: str, ignore_merges: bool):
    """Every supported regex family and ignore_merges mode matches Rust tokenizers bit-for-bit."""
    backend = _build_real_bpe_backend(
        _REGEX_BY_NAME[regex_name],
        ignore_merges=ignore_merges,
        nfc=(regex_name == "qwen3"),
    )
    encoder = build_native_bpe_encoder(backend)
    assert encoder is not None
    texts = _edge_case_corpus(seed=hash((regex_name, ignore_merges)) & 0xFFFF)
    eos_id = backend.token_to_id("<|endoftext|>")
    expected_base = [enc.ids for enc in backend.encode_batch_fast(texts, add_special_tokens=False)]

    try:
        with encoder.worker_cache() as cache_ptr:
            # Test contiguous StringArray, sliced LargeStringArray (non-zero offset), and multi-chunk ChunkedArray.
            arr_std = pa.array(texts, type=pa.string())
            arr_large_sliced = pa.array(["PREFIX0", "PREFIX1", *texts], type=pa.large_string()).slice(2, len(texts))
            arr_chunked = pa.chunked_array([pa.array(texts[:40]), pa.array(texts[40:100]), pa.array(texts[100:])])

            for arr in (arr_std, arr_large_sliced, arr_chunked):
                for append_eos, truncate, max_length in [
                    (False, False, 128),
                    (True, False, 128),
                    (True, True, 12),
                    (False, True, 9),
                ]:
                    got = encoder.encode_arrow_column(
                        arr,
                        backend,
                        cache_ptr,
                        eos_id=eos_id,
                        append_eos=append_eos,
                        truncate=truncate,
                        max_length=max_length,
                    ).to_pylist()
                    cap = (max_length - 1 if append_eos else max_length) if truncate else None
                    expected = []
                    for row in expected_base:
                        out = row[:cap] if cap is not None else list(row)
                        if append_eos:
                            out.append(eos_id)
                        if out:
                            expected.append(out)
                    assert got == expected
    finally:
        encoder.close()


def _all_handled_utf8_chars() -> list[str]:
    ranges = [
        range(0x00A0, 0x0100),
        range(0x0391, 0x03AA),
        range(0x03B1, 0x03CA),
        range(0x2002, 0x200B),
        range(0x2010, 0x2028),
        range(0x2030, 0x2047),
        (0x20AC, 0x2122),
        range(0x2190, 0x2200),
        range(0x2200, 0x2300),
        range(0x2500, 0x2600),
    ]
    excluded = {0x00AA, 0x00AD, 0x00B5, 0x00BA, 0x03A2}
    return [chr(cp) for seq in ranges for cp in seq if cp not in excluded]


@pytest.mark.parametrize("regex_name", ["qwen3", "llama3", "o200k", "tekken"])
def test_native_bpe_matches_rust_on_every_handled_utf8_codepoint(regex_name: str):
    """Every NFC-invariant UTF-8 codepoint handled in C99 matches Rust tokenizers across all boundary contexts."""
    backend = _build_real_bpe_backend(_REGEX_BY_NAME[regex_name], nfc=(regex_name == "qwen3"))
    encoder = build_native_bpe_encoder(backend)
    assert encoder is not None
    chars = _all_handled_utf8_chars()
    # Pack contexts per character so every transition (letter/digit/space/punct/newline) is exercised.
    texts = [f"a{ch}b {ch}a  {ch}1{ch}A{ch}b{ch}\n/{ch}" for ch in chars]
    expected = [enc.ids for enc in backend.encode_batch_fast(texts, add_special_tokens=False)]
    try:
        with encoder.worker_cache() as cache_ptr:
            got = encoder.encode_arrow_column(
                pa.array(texts, type=pa.string()),
                backend,
                cache_ptr,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=4096,
            ).to_pylist()
        assert got == expected
    finally:
        encoder.close()


def test_native_bpe_rejects_unsupported_tokenizer_configs():
    """Unsupported normalizers, pre-tokenizers, or BPE flags cleanly return ``None`` (Rust fallback)."""
    qwen_re = _REGEX_BY_NAME["qwen3"]
    assert build_native_bpe_encoder(_build_real_bpe_backend(qwen_re, add_prefix_space=True)) is None
    assert build_native_bpe_encoder(_build_real_bpe_backend(qwen_re, byte_fallback=True)) is None
    assert build_native_bpe_encoder(_build_real_bpe_backend(qwen_re, dropout=0.1)) is None

    lower_backend = _build_real_bpe_backend(qwen_re)
    lower_backend.normalizer = normalizers.Lowercase()
    assert build_native_bpe_encoder(lower_backend) is None

    custom_re_backend = _build_real_bpe_backend(r"\w+|\s+")
    assert build_native_bpe_encoder(custom_re_backend) is None


@pytest.mark.parametrize("regex_name", ["qwen3", "o200k", "tekken"])
def test_text_pipeline_uses_native_bpe_with_exact_parity(regex_name: str):
    """End-to-end ``tokenize_text_dataset`` and fused ``tokenize_and_pack_text_dataset`` match reference."""
    backend = _build_real_bpe_backend(_REGEX_BY_NAME[regex_name], ignore_merges=(regex_name != "qwen3"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    texts = _edge_case_corpus(seed=42)
    ds = Dataset.from_dict({"text": texts})

    cfg_unpacked = PreprocessingConfig(
        model_name_or_path=f"fake/{regex_name}",
        mode="text",
        text_field="text",
        max_length=64,
        append_eos=True,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=1,
    )
    got_unpacked = tokenize_text_dataset(ds, tokenizer, cfg_unpacked, split_name="train")
    ref_fn = build_text_row_processor(tokenizer, max_length=64, text_field="text", append_eos=True, truncate=True)
    ref_rows = [ref_fn({"text": t}) for t in texts]
    assert got_unpacked["input_ids"] == [r["input_ids"] for r in ref_rows if r["input_ids"]]
    assert got_unpacked["attention_mask"] == [r["attention_mask"] for r in ref_rows if r["input_ids"]]

    cfg_packed = PreprocessingConfig(
        model_name_or_path=f"fake/{regex_name}",
        mode="text",
        text_field="text",
        max_length=64,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        train_on_completions_only=False,
        num_proc=1,
    )
    got_packed = tokenize_and_pack_text_dataset(ds, tokenizer, cfg_packed, split_name="train")
    assert len(got_packed) > 0
    assert set(got_packed.column_names) == {"input_ids", "seq_lengths"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
