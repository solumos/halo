#!/usr/bin/env python3
"""Bit-exact parity and structural eligibility tests for the native C99 ByteLevel-BPE encoder."""

from __future__ import annotations

import gc
import json
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from datasets.table import InMemoryTable
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import bpe_encoder as bpe_encoder_mod
from halo.data.preprocessed.bpe_encoder import (
    _SUPPORTED_REGEX_MODES,
    DirectTextTokenizer,
    _compile_literal_union,
    _LazyRustBackend,
    build_native_bpe_encoder,
    build_native_bpe_encoder_from_json,
    load_direct_text_tokenizer,
    pack_bfd_arrow_table,
    pack_bfd_list_array,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.text_tokenization import (
    is_fork_worker_safe,
    tokenize_and_pack_text_dataset,
    tokenize_and_pack_text_to_ipc,
    tokenize_text_dataset,
)
from halo.data.sources.loading import LazyParquetTable, load_dataset_from_source

_REGEX_BY_NAME = dict(zip(("qwen3", "llama3", "o200k", "tekken"), _SUPPORTED_REGEX_MODES.keys(), strict=True))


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
        (b"aaaa", b"aaaa"),
        (b" ", b"aaaa"),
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

    # Direct vocab entries without a merge path exercise ignore_merges=True, digit/punct boundaries,
    # and 9..16-byte single-token word-cache hits.
    for direct_bytes in (b"direct", "12\u0663".encode(), b". ", b"! ", b" longword9", b" sixteenbyteword"):
        vocab[_bl(direct_bytes)] = next_id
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
        "12\u0663 1\u06623 123\u0664 0 99 1234567",
        "a, the. a; the: a) the? a! the h' the i's j'k l.\nm./n/o.",
        ".",
        ",",
        "'",
        "! the",
        ". the",
        "' the",
        # Repeated 9..16B (1-token and 2-token) and 2..8B (2-token) words for word-cache hits & tail boundaries.
        " longword9 longword9 sixteenbyteword sixteenbyteword thethe thethe abcd abcd sixteenbyteword",
        " aaaaaaaa aaaaaaaa aaaaaaaaaaaa aaaaaaaaaaaa aaaaaaaaaaaa",
        # Newline runs and trailing whitespace transitions for the \n+ fast path.
        "\n",
        "\n\n",
        "\n\nthe",
        "\n \n",
        "\n\r\n",
        "\n\u00a0\n",
        "a\n\nb\n\n\nc\n ",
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


def _all_handled_utf8_chars(include_cjk: bool = False) -> list[str]:
    ranges: list[object] = [
        range(0x00A0, 0x0100),
        range(0x0100, 0x0180),
        range(0x0391, 0x03AA),
        range(0x03B1, 0x03CA),
        range(0x0410, 0x0450),
        range(0x2002, 0x200B),
        range(0x2010, 0x2028),
        range(0x2030, 0x2047),
        (0x20AC, 0x2122),
        range(0x2190, 0x2200),
        range(0x2200, 0x2300),
        range(0x2500, 0x2600),
    ]
    if include_cjk:
        ranges.extend([range(0x4E00, 0x4E40), (0x795E, 0x9FFF)])
    excluded = {0x00AA, 0x00AD, 0x00B5, 0x00BA, 0x03A2}
    return [chr(cp) for seq in ranges for cp in seq if cp not in excluded]


@pytest.mark.parametrize("regex_name", ["qwen3", "llama3", "o200k", "tekken"])
def test_native_bpe_matches_rust_on_every_handled_utf8_codepoint(regex_name: str):
    """Every NFC-invariant UTF-8 codepoint handled in C99 matches Rust tokenizers across all boundary contexts."""
    backend = _build_real_bpe_backend(_REGEX_BY_NAME[regex_name], nfc=(regex_name == "qwen3"))
    encoder = build_native_bpe_encoder(backend)
    assert encoder is not None
    chars = _all_handled_utf8_chars(include_cjk=(regex_name in ("qwen3", "llama3")))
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


@pytest.mark.parametrize("seq_length", [7, 64, 512])
@pytest.mark.parametrize("split_overflow", [False, True])
def test_native_pack_bfd_matches_trl_bit_for_bit(seq_length: int, split_overflow: bool):
    """C99 BFD packer matches ``trl.data_utils._pack_bfd`` bit-for-bit on truncate, split, ties, and slices."""
    rng = random.Random(100 + seq_length + int(split_overflow))
    rows: list[list[int]] = [[], [1] * seq_length, [2] * (seq_length * 3 + 2), [3] * seq_length, []]
    tok = 10
    for _ in range(250):
        n = rng.choice([0, 1, 2, seq_length // 2, seq_length, seq_length + 5, rng.randint(1, seq_length * 2)])
        rows.append(list(range(tok, tok + n)))
        tok += n

    padded = pa.array([[99, 98], [97], *rows], type=pa.list_(pa.int32()))
    sliced = padded.slice(2, len(rows))
    got = pack_bfd_list_array(sliced, seq_length, split_overflow=split_overflow)
    assert got is not None

    overflow = "split" if split_overflow else "truncate"
    expected = _pack_bfd(pa.Table.from_arrays([sliced], names=["input_ids"]), seq_length, overflow)
    assert got.column("input_ids").to_pylist() == expected.column("input_ids").to_pylist()
    assert got.column("seq_lengths").to_pylist() == expected.column("seq_lengths").to_pylist()


@pytest.mark.parametrize("packing_strategy", ["bfd", "bfd_split"])
def test_threaded_native_pipeline_matches_single_process_bit_for_bit(packing_strategy: str):
    """Multi-threaded GIL-free C99 encode + BFD pack matches single-process reference across multiple chunks."""
    backend = _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], nfc=True)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    base_texts = _edge_case_corpus(seed=99)
    # 2,500 rows spans 3 PACK_BATCH_ROWS chunks so multi-threaded work-stealing executes concurrently.
    texts = (base_texts * (2500 // len(base_texts) + 1))[:2500]
    ds = Dataset.from_dict({"text": texts})

    cfg_1 = PreprocessingConfig(
        model_name_or_path="fake/qwen3",
        mode="text",
        text_field="text",
        max_length=128,
        append_eos=True,
        pack_sequences=True,
        packing_strategy=packing_strategy,
        train_on_completions_only=False,
        num_proc=1,
    )
    cfg_4 = PreprocessingConfig(
        model_name_or_path="fake/qwen3",
        mode="text",
        text_field="text",
        max_length=128,
        append_eos=True,
        pack_sequences=True,
        packing_strategy=packing_strategy,
        train_on_completions_only=False,
        num_proc=4,
    )
    ref_tok = tokenize_text_dataset(ds, tokenizer, cfg_1, split_name="train")
    got_tok = tokenize_text_dataset(ds, tokenizer, cfg_4, split_name="train")
    assert got_tok["input_ids"] == ref_tok["input_ids"]

    ref_packed = tokenize_and_pack_text_dataset(ds, tokenizer, cfg_1, split_name="train")
    got_packed = tokenize_and_pack_text_dataset(ds, tokenizer, cfg_4, split_name="train")
    assert got_packed["input_ids"] == ref_packed["input_ids"]
    assert got_packed["seq_lengths"] == ref_packed["seq_lengths"]


def _make_bytelevel_fast_tokenizer(
    regex_name: str, *, ignore_merges: bool = False, nfc: bool = False
) -> PreTrainedTokenizerFast:
    backend = _build_real_bpe_backend(_REGEX_BY_NAME[regex_name], ignore_merges=ignore_merges, nfc=nfc)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
    )


def test_direct_text_tokenizer_matches_hf_and_rejects_divergent_configs(tmp_path) -> None:
    """Direct tokenizer.json load matches HF vocab_size, ids, fallback spans, and refuses extra added_tokens."""
    hf_tok = _make_bytelevel_fast_tokenizer("qwen3", ignore_merges=False, nfc=True)
    tok_dir = tmp_path / "tok"
    hf_tok.save_pretrained(str(tok_dir))

    direct = load_direct_text_tokenizer(str(tok_dir), num_threads=4)
    assert isinstance(direct, DirectTextTokenizer)
    try:
        assert len(direct) == len(hf_tok)
        assert direct.eos_token == hf_tok.eos_token
        assert direct.eos_token_id == hf_tok.eos_token_id
        assert direct.pad_token == (hf_tok.pad_token or hf_tok.eos_token)

        # Include ASCII, handled UTF-8, added tokens, and unhandled emoji to exercise lazy Rust fallback too.
        docs = [
            "Hello world, the quick brown fox jumps over 12345!",
            "Café résumé — naïve 🚀 emoji and <|im_end|> special!",
            "def f(x): return x + 1\n\n",
        ] * 40
        ds = Dataset.from_dict({"text": docs})
        cfg = PreprocessingConfig(
            model_name_or_path=str(tok_dir),
            mode="text",
            text_field="text",
            max_length=64,
            append_eos=True,
            pack_sequences=True,
            packing_strategy="bfd",
            train_on_completions_only=False,
            num_proc=4,
        )
        ref = tokenize_and_pack_text_dataset(ds, hf_tok, cfg, split_name="train")
        got = tokenize_and_pack_text_dataset(ds, direct, cfg, split_name="train")
        assert got["input_ids"] == ref["input_ids"]
        assert got["seq_lengths"] == ref["seq_lengths"]
    finally:
        direct.close()

    # Adding added_tokens.json must make load_direct_text_tokenizer refuse and fall back to AutoTokenizer.
    (tok_dir / "added_tokens.json").write_text('{"<extra>": 99999}', encoding="utf-8")
    assert load_direct_text_tokenizer(str(tok_dir)) is None


def test_build_native_bpe_encoder_disk_path_detects_in_memory_mutation(tmp_path) -> None:
    """Disk tokenizer.json fast path must reject mutated in-memory backends and fall back to to_str()."""
    hf_tok = _make_bytelevel_fast_tokenizer("o200k", ignore_merges=True, nfc=False)
    tok_dir = tmp_path / "tok_mut"
    hf_tok.save_pretrained(str(tok_dir))
    tok_json = str(tok_dir / "tokenizer.json")

    enc_disk = build_native_bpe_encoder(hf_tok.backend_tokenizer, tokenizer_file=tok_json, num_threads=4)
    assert enc_disk is not None
    assert enc_disk.vocab_size == len(hf_tok)
    enc_disk.close()

    hf_tok.add_tokens([AddedToken("<|mutated_tok|>", special=True)])
    enc_mut = build_native_bpe_encoder(hf_tok.backend_tokenizer, tokenizer_file=tok_json, num_threads=4)
    assert enc_mut is not None
    assert enc_mut.vocab_size == len(hf_tok)
    enc_mut.close()


@pytest.mark.parametrize("overflow", ["truncate", "split"])
def test_pack_bfd_arrow_table_multi_column_int64_matches_trl(overflow: str) -> None:
    """Multi-column C99 BFD packer must match TRL _pack_bfd bit-for-bit on int64 chat tables (input_ids + labels)."""
    rng = random.Random(123)
    ids_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    ttype_rows: list[list[int]] = []
    for _ in range(180):
        n = rng.choice([0, 1, 5, 17, 32, 48, 70, 130])
        ids_rows.append([rng.randint(0, 50000) for _ in range(n)])
        label_rows.append([-100 if j < n // 2 else rng.randint(0, 50000) for j in range(n)])
        ttype_rows.append([j & 1 for j in range(n)])

    table = pa.table(
        {
            "input_ids": pa.array(ids_rows, type=pa.list_(pa.int64())),
            "labels": pa.array(label_rows, type=pa.list_(pa.int64())),
            "token_type_ids": pa.array(ttype_rows, type=pa.list_(pa.int8())),
        }
    )
    ref = _pack_bfd(table, seq_length=64, on_seq_length_overflow=overflow)
    got = pack_bfd_arrow_table(table, seq_length=64, split_overflow=(overflow == "split"))
    assert got is not None
    assert got.schema == ref.schema
    for col in ref.column_names:
        assert got.column(col).to_pylist() == ref.column(col).to_pylist()

    # Empty table preserves exact schema + seq_lengths.
    empty = table.slice(0, 0)
    got_empty = pack_bfd_arrow_table(empty, seq_length=64, split_overflow=(overflow == "split"))
    assert got_empty is not None
    assert got_empty.num_rows == 0
    assert got_empty.column_names == ["input_ids", "labels", "token_type_ids", "seq_lengths"]


def test_encode_column_batches_mt_chunked_and_sliced_with_fallbacks() -> None:
    """One-shot C99 pthread batch runner handles multi-chunk sliced ChunkedArray + fallbacks bit-identically."""
    tok = _make_bytelevel_fast_tokenizer("qwen3", ignore_merges=False, nfc=True)
    enc = build_native_bpe_encoder(tok.backend_tokenizer, num_threads=4)
    assert enc is not None
    try:
        docs = [
            f"Doc {i}: hello world café — 🚀" if i % 7 == 0 else f"Doc {i}: plain ASCII tokens {i * 13}"
            for i in range(95)
        ]
        # Build a 3-chunk ChunkedArray with non-zero slice offsets across chunks.
        c0 = pa.array(["skip0", *docs[:30]], type=pa.string()).slice(1)
        c1 = pa.array(["skip1", "skip2", *docs[30:65]], type=pa.string()).slice(2)
        col = pa.chunked_array([c0, c1, pa.array(docs[65:], type=pa.string())])

        got_packed, kept = enc.encode_column_batches_mt(
            col,
            tok.backend_tokenizer,
            batch_size=23,  # forces batches to straddle Arrow chunk boundaries
            eos_id=tok.eos_token_id,
            append_eos=True,
            truncate=False,
            max_length=48,
            packing_strategy="bfd",
            include_attention_mask=False,
            num_threads=4,
        )
        assert kept == len(docs)

        # Compare against chunk-by-chunk reference using the exact same batch_size=23 boundary.
        ref_tables = []
        for start in range(0, len(docs), 23):
            batch = docs[start : start + 23]
            rows = [
                tok(text, add_special_tokens=False, truncation=False)["input_ids"] + [tok.eos_token_id]
                for text in batch
            ]
            ref_tables.append(_pack_bfd(pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))}), 48))
        ref_packed = pa.concat_tables(ref_tables)
        assert got_packed.column("input_ids").to_pylist() == ref_packed.column("input_ids").to_pylist()
        assert got_packed.column("seq_lengths").to_pylist() == ref_packed.column("seq_lengths").to_pylist()
    finally:
        enc.close()


def _build_sentencepiece_bpe_backend(*, include_byte_merge: bool = False) -> Tokenizer:
    """Build a Gemma-4-style SentencePiece-BPE Rust tokenizer (Replace space->'▁' + byte_fallback)."""
    vocab: dict[str, int] = {f"<0x{b:02X}>": b for b in range(256)}
    nid = 256
    chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?:;<>/-_'\"\n\r\t") + [
        "\u2581",
        "é",
        "中",
        "文",
        "あ",
    ]
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = nid
            nid += 1

    merges = [
        ("\u2581", "t"),
        ("\u2581t", "h"),
        ("\u2581th", "e"),
        ("\u2581", "a"),
        ("\u2581a", "n"),
        ("\u2581an", "d"),
        ("t", "h"),
        ("th", "e"),
        ("\u2581", "\u2581"),
        ("\u2581\u2581", "\u2581"),
        (">", "\u2581"),
        (">\u2581", "<"),
        ("中", "文"),
        ("\u2581", "中"),
        ("\u2581中", "文"),
        ("a", "b"),
        ("ab", "c"),
        ("abc", "d"),
    ]
    if include_byte_merge:
        merges.append(("<0x20>", "a"))
    for left, right in merges:
        merged = left + right
        if merged not in vocab:
            vocab[merged] = nid
            nid += 1
    vocab["<unk>"] = nid
    nid += 1
    vocab["<eos>"] = nid
    nid += 1
    vocab["<|tool>"] = nid

    tok = Tokenizer(
        models.BPE(
            vocab=vocab,
            merges=merges,
            unk_token="<unk>",
            fuse_unk=True,
            byte_fallback=True,
            ignore_merges=False,
        )
    )
    tok.normalizer = normalizers.Replace(" ", "\u2581")
    tok.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    tok.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    tok.add_special_tokens(
        [
            AddedToken("<unk>", special=True),
            AddedToken("<eos>", special=True),
            AddedToken("<|tool>", special=True),
        ]
    )
    return tok


def test_sentencepiece_bpe_gemma4_parity_and_guards() -> None:
    """SentencePiece-BPE mode matches Gemma-4-style Rust BPE bit-for-bit and rejects <0xXX> merges."""
    backend = _build_sentencepiece_bpe_backend(include_byte_merge=False)
    eos_id = backend.token_to_id("<eos>")
    assert eos_id is not None

    enc = build_native_bpe_encoder(backend, num_threads=4)
    assert enc is not None
    try:
        docs = [
            "the and the   and",
            "foo> <bar> <baz the",
            "hello 中文 🚀 🔥 world\r\nnext line",
            "abcd" * 24 + " the " + "xyz" * 25,
            "literal\u2581under score \u2581the",
            "special <|tool> token triggers fallback",
            " ",
            "   ",
            "a",
            "é",
            "🚀",
        ]
        arr = pa.array(docs, type=pa.string())
        with enc.worker_cache() as cache:
            got = enc.encode_arrow_array(
                arr,
                backend,
                cache,
                eos_id=eos_id,
                append_eos=True,
                truncate=False,
                max_length=128,
            ).to_pylist()
        ref = [backend.encode(d, add_special_tokens=False).ids + [eos_id] for d in docs]
        assert got == ref

        # Truncation + multi-threaded batch runner parity.
        got_tbl, kept = enc.encode_column_batches_mt(
            arr,
            backend,
            batch_size=4,
            eos_id=eos_id,
            append_eos=True,
            truncate=True,
            max_length=12,
            packing_strategy=None,
            include_attention_mask=False,
            num_threads=4,
        )
        assert kept == len(docs)
        ref_trunc = [backend.encode(d, add_special_tokens=False).ids[:11] + [eos_id] for d in docs]
        assert got_tbl.column("input_ids").to_pylist() == ref_trunc
    finally:
        enc.close()

    # A tokenizer with a merge involving a <0xXX> byte-fallback token must be rejected cleanly.
    bad_backend = _build_sentencepiece_bpe_backend(include_byte_merge=True)
    assert build_native_bpe_encoder(bad_backend, num_threads=2) is None


@pytest.mark.parametrize("family", ["o200k", "tekken"])
def test_o200k_and_tekken_unicode_dfa_edge_cases_match_rust(family: str) -> None:
    """O200K/Tekken 3-case DFA matches Rust regex on every Upper/Lower/OtherLetter/Mark/Contraction edge case."""
    samples = [
        "AあB",
        "AあbC",
        "AあbあC",
        "\u0301A",
        "\u0301a",
        "\u0301Ab",
        "\u0301AあB",
        "!\u0301A",
        "!!\u0301",
        " \u0301",
        "\n\u0301",
        "A's",
        "Aあ's",
        "\u0301's",
        "a'ſ",
        "'ſ",
        "!\uffff",
        "🚀🎉",
        "中文テスト123",
    ]
    # Add distinct multi-byte pre-token candidates to vocab with ignore_merges=True so any split error changes IDs.
    vocab: dict[str, int] = {_B2U[b]: b for b in range(256)}
    nid = 256
    candidates = [
        "Aあ",
        "Aあb",
        "Aあbあ",
        "\u0301",
        "\u0301a",
        "\u0301Ab",
        "\u0301Aあ",
        "!\u0301",
        "!!\u0301",
        " \u0301",
        "A's",
        "Aあ's",
        "\u0301's",
        "a'ſ",
        "'ſ",
        "!\uffff",
        "🚀🎉",
        "中文テスト",
        "123",
    ]
    for tok_str in candidates:
        bl = _bl(tok_str.encode("utf-8"))
        if bl not in vocab:
            vocab[bl] = nid
            nid += 1

    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], ignore_merges=True))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_REGEX_BY_NAME[family]), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()

    enc = build_native_bpe_encoder(backend, num_threads=2)
    assert enc is not None
    try:
        arr = pa.array(samples, type=pa.string())
        with enc.worker_cache() as cache:
            got = enc.encode_arrow_array(
                arr, backend, cache, eos_id=None, append_eos=False, truncate=False, max_length=128
            ).to_pylist()
        ref = [backend.encode(s, add_special_tokens=False).ids for s in samples]
        assert got == ref
    finally:
        enc.close()


def test_full_unicode_nfc_safe_vs_unsafe_parity() -> None:
    """Qwen3 NFC mode handles CJK/Cyrillic/Emoji natively and falls back cleanly on NFC-unsafe combining marks."""
    tok = _make_bytelevel_fast_tokenizer("qwen3", ignore_merges=False, nfc=True)
    enc = build_native_bpe_encoder(tok.backend_tokenizer, num_threads=2)
    assert enc is not None
    try:
        docs = [
            "Hello 世界 こんにちは Привет Γεια مرحبا 🚀🎉!",
            "NFC unsafe: e\u0301 and a \u0301b and A\u030a and \u1100\u1161.",
            "Mixed 中文 + e\u0301 + 🚀 + 's + 12345!",
        ]
        arr = pa.array(docs, type=pa.string())
        with enc.worker_cache() as cache:
            got = enc.encode_arrow_array(
                arr,
                tok.backend_tokenizer,
                cache,
                eos_id=tok.eos_token_id,
                append_eos=True,
                truncate=False,
                max_length=128,
            ).to_pylist()
        ref = [tok.backend_tokenizer.encode(d, add_special_tokens=False).ids + [tok.eos_token_id] for d in docs]
        assert got == ref
    finally:
        enc.close()


def test_native_fallback_resolves_nfc_and_simple_added_tokens_without_loading_rust() -> None:
    """NFC-unsafe spans and simple leftmost-longest added tokens resolve natively without materializing Rust."""
    # ByteLevel + NFC + overlapping added tokens (<|im|> vs <|im_end|>) to verify leftmost-longest matching.
    rust_tok = _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], nfc=True)
    rust_tok.add_special_tokens([AddedToken("<|im|>", special=True)])
    raw_json = rust_tok.to_str().encode("utf-8")
    built = build_native_bpe_encoder_from_json(raw_json, num_threads=2)
    assert built is not None
    enc, _ = built
    lazy = _LazyRustBackend(raw_json)
    eos_id = rust_tok.token_to_id("<|endoftext|>")
    assert eos_id is not None
    try:
        docs = [
            "NFC decomposed: caf\u0065\u0301 A\u030a \u1100\u1161.",
            "Overlapping added: <|im_end|> vs <|im|> vs <|im_end|><|im|>!",
            "Combined: caf\u0065\u0301<|im_end|>resume\u0301<|endoftext|>tail",
            "Long s and nonchar: a'ſ 'ſ \ufdd0 \uffff!",
            "<|im_end|>",
            "e\u0301",
        ]
        arr = pa.array(docs, type=pa.string())
        with enc.worker_cache() as cache:
            got_arr = enc.encode_arrow_array(
                arr, lazy, cache, eos_id=eos_id, append_eos=True, truncate=False, max_length=128
            ).to_pylist()
        got_tbl, kept = enc.encode_column_batches_mt(
            arr,
            lazy,
            batch_size=2,
            eos_id=eos_id,
            append_eos=True,
            truncate=False,
            max_length=128,
            packing_strategy=None,
            include_attention_mask=False,
            num_threads=2,
        )
        assert kept == len(docs)
        ref = [rust_tok.encode(d, add_special_tokens=False).ids + [eos_id] for d in docs]
        assert got_arr == ref
        assert got_tbl.column("input_ids").to_pylist() == ref
        # Critical invariant: Rust backend must never be materialized for NFC + simple added tokens.
        assert lazy._backend is None
    finally:
        enc.close()

    # SentencePiece-BPE mode (Gemma 4) with added tokens also resolves without materializing Rust.
    sp_tok = _build_sentencepiece_bpe_backend(include_byte_merge=False)
    sp_json = sp_tok.to_str().encode("utf-8")
    sp_built = build_native_bpe_encoder_from_json(sp_json, num_threads=2)
    assert sp_built is not None
    sp_enc, _ = sp_built
    sp_lazy = _LazyRustBackend(sp_json)
    sp_eos = sp_tok.token_to_id("<eos>")
    assert sp_eos is not None
    try:
        sp_docs = [
            "hello <|tool> world",
            "<|tool><eos> the and",
            "prefix <|tool> 中文 🚀 suffix",
        ]
        sp_arr = pa.array(sp_docs, type=pa.string())
        with sp_enc.worker_cache() as cache:
            sp_got = sp_enc.encode_arrow_array(
                sp_arr, sp_lazy, cache, eos_id=sp_eos, append_eos=True, truncate=False, max_length=128
            ).to_pylist()
        sp_ref = [sp_tok.encode(d, add_special_tokens=False).ids + [sp_eos] for d in sp_docs]
        assert sp_got == sp_ref
        assert sp_lazy._backend is None
    finally:
        sp_enc.close()


def test_native_fallback_defers_complex_added_tokens_and_unhandled_codepoints_to_rust() -> None:
    """lstrip/rstrip/single_word/normalized=True added tokens and unassigned Cn route to Rust and match bit-for-bit."""
    rust_tok = _build_real_bpe_backend(_REGEX_BY_NAME["o200k"], nfc=True)
    rust_tok.add_tokens(
        [
            AddedToken("<ls>", lstrip=True, special=True),
            AddedToken("<norm>", normalized=True, special=False),
        ]
    )
    raw_json = rust_tok.to_str().encode("utf-8")
    built = build_native_bpe_encoder_from_json(raw_json, num_threads=2)
    assert built is not None
    enc, _ = built
    lazy = _LazyRustBackend(raw_json)
    try:
        # NFC, simple added tokens, U+017F, and permanent noncharacters resolve natively even when lstrip tokens exist.
        native_only = ["caf\u0065\u0301 and <|im_end|> and a'ſ and \uffff"]
        with enc.worker_cache() as cache:
            got_native = enc.encode_arrow_array(
                pa.array(native_only, type=pa.string()),
                lazy,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=128,
            ).to_pylist()
        assert got_native == [rust_tok.encode(native_only[0], add_special_tokens=False).ids]
        assert lazy._backend is None

        # lstrip token, normalized=True token, and unassigned Cn (U+0378) must defer to Rust and match bit-for-bit.
        hard_docs = [
            "prefix   <ls> suffix",
            "before <norm> after",
            "unassigned \u0378 and caf\u0065\u0301",
        ]
        with enc.worker_cache() as cache:
            got_hard = enc.encode_arrow_array(
                pa.array(hard_docs, type=pa.string()),
                lazy,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=128,
            ).to_pylist()
        assert got_hard == [rust_tok.encode(d, add_special_tokens=False).ids for d in hard_docs]
        assert lazy._backend is not None
    finally:
        enc.close()


def test_fallback_plan_skips_compiling_added_token_regex_without_start_char() -> None:
    """Cn fallback spans without any added-token start char must not compile the added-token union regexes."""
    rust_tok = _build_real_bpe_backend(_REGEX_BY_NAME["o200k"], nfc=False)
    rust_tok.add_tokens(
        [
            AddedToken("<|special_a|>", special=True),
            AddedToken("<ls>", lstrip=True, special=True),
        ]
    )
    raw_json = rust_tok.to_str().encode("utf-8")
    built = build_native_bpe_encoder_from_json(raw_json, num_threads=2)
    assert built is not None
    enc, _ = built
    lazy = _LazyRustBackend(raw_json)
    try:
        cn_only = ["unassigned \u0378 without start chars"]
        with enc.worker_cache() as cache:
            got_cn = enc.encode_arrow_array(
                pa.array(cn_only, type=pa.string()),
                lazy,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=128,
            ).to_pylist()
        assert got_cn == [rust_tok.encode(cn_only[0], add_special_tokens=False).ids]
        plan = enc._get_fallback_plan()
        assert plan._non_norm_re is bpe_encoder_mod._UNSET
        assert plan._complex_re is bpe_encoder_mod._UNSET

        # Once a fallback span contains a start char, the regex compiles lazily and still resolves without Rust.
        with_added = ["prefix <|special_a|> suffix"]
        lazy2 = _LazyRustBackend(raw_json)
        with enc.worker_cache() as cache:
            fb_ids, fb_offs = enc._resolve_fallbacks(lazy2, with_added, cache_ptr=cache)
        assert (
            fb_ids[int(fb_offs[0]) : int(fb_offs[1])].tolist()
            == rust_tok.encode(with_added[0], add_special_tokens=False).ids
        )
        assert plan._non_norm_re is not bpe_encoder_mod._UNSET
        assert lazy2._backend is None
    finally:
        enc.close()


@pytest.mark.parametrize("family", ["qwen3", "llama3", "o200k", "tekken"])
def test_sse2_ascii_word_scan_boundaries_and_utf8_fallback(family: str) -> None:
    """SSE2 16-byte ASCII letter scans match Rust across exact chunk lengths, EOF tails, punct prefixes, and UTF-8."""
    # Use ignore_merges=True with explicit multi-byte entries for both valid pretokens and mis-split decoys so any
    # under-scan, over-scan, boundary misclassification, or missed UTF-8 fallback changes emitted token IDs.
    vocab: dict[str, int] = {_B2U[b]: b for b in range(256)}
    nid = 256
    candidates: list[str] = [
        "@A",
        "A[",
        "`a",
        "a{",
        "@A[",
        "`a{",
        "@ABC",
        "ABC[",
        "`abc",
        "abc{",
        "@AAAAAAAAAAAAAAAA",
        "AAAAAAAAAAAAAAAA[",
        "@AAAAAAAAAAAAAAAA[",
        "`aaaaaaaaaaaaaaaa",
        "aaaaaaaaaaaaaaaa{",
        "`aaaaaaaaaaaaaaaa{",
        " A",
        " a",
        "a—",
        "a中",
        "A—",
        "A中",
        "prefix",
        "PREFIX",
    ]
    for length in (1, 2, 14, 15, 16, 17, 18, 31, 32, 33, 48, 49):
        low = "a" * length
        up = "A" * length
        cap = "A" + "b" * max(0, length - 1)
        candidates.extend(
            [
                low,
                f" {low}",
                f"({low}",
                f"'{low}",
                up,
                f" {up}",
                f"-{up}",
                cap,
                f" {cap}",
                f'"{cap}',
                f"'{cap}",
                f"'{cap}'s",
                f"{up}{low}",
                f" {up}{low}",
                f"{up}{low}'re",
                f" {up}{low}'re",
            ]
        )
    for n in range(1, 19):
        stem = "a" * n
        ustem = "A" * n
        candidates.extend(
            [
                stem,
                f" {stem}",
                ustem,
                f" {ustem}",
                f" {stem}é",
                f" {ustem}É",
                f" {stem}\u0301",
                f"({stem}é",
                f" {ustem}{stem}é",
                f" {stem}—",
                f" {stem}中",
                "x" * n,
                f" {'x' * n}",
                "y" * n,
                f" {'y' * n}",
                "X" * n,
                f" {'X' * n}",
                "Z" * n,
                f" {'Z' * n}",
            ]
        )
    for tok_str in candidates:
        bl = _bl(tok_str.encode("utf-8"))
        if bl not in vocab:
            vocab[bl] = nid
            nid += 1

    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], ignore_merges=True))
    if family == "qwen3":
        backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_REGEX_BY_NAME[family]), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()

    enc = build_native_bpe_encoder(backend, num_threads=2)
    assert enc is not None
    try:
        docs: list[str] = []
        # Exact 1..49 char ASCII words (spaced, unspaced, capitalized, ALL-CAPS, CamelCase, punct-prefixed).
        for length in (1, 2, 14, 15, 16, 17, 18, 31, 32, 33, 48, 49):
            low = "a" * length
            up = "A" * length
            cap = "A" + "b" * max(0, length - 1)
            docs.extend(
                [
                    low,
                    f" {low} ",
                    up,
                    f" {up} ",
                    cap,
                    f" {cap} ",
                    f"({low}) \"{cap}\" -{up} '{low} '{cap}'s",
                    f"{up}{low} {up}{low}'re",
                ]
            )
        # Boundary bytes right adjacent to ASCII 'A'..'Z' (0x40 '@', 0x5B '[') and 'a'..'z' (0x60 '`', 0x7B '{').
        docs.append(" @A[ `a{ @ABC[ `abc{ A@B[C a`b{c @AAAAAAAAAAAAAAAA[ `aaaaaaaaaaaaaaaa{")
        # ASCII letter runs immediately followed by non-ASCII UTF-8 letters/marks/punct at offsets 1..18.
        for n in range(1, 19):
            stem = "a" * n
            ustem = "A" * n
            docs.append(f" {stem}é {ustem}É {stem}\u0301 ({stem}é) {ustem}{stem}é {stem}— {stem}中")
        # Words ending at exact distances 0..17 bytes from EOF.
        for tail in range(0, 18):
            docs.append("prefix " + "x" * 16 + " " + "y" * tail)
            docs.append("PREFIX " + "X" * 16 + " " + "Z" * tail)

        arr = pa.array(docs, type=pa.string())
        with enc.worker_cache() as cache:
            got = enc.encode_arrow_array(
                arr,
                backend,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=256,
            ).to_pylist()
        ref = [backend.encode(d, add_special_tokens=False).ids for d in docs]
        assert got == ref
    finally:
        enc.close()


def test_load_direct_text_tokenizer_pauses_and_restores_gc(tmp_path, monkeypatch) -> None:
    """Direct tokenizer and JSON metadata loads disable cyclic GC during json.loads and restore prior state."""
    tok = _make_bytelevel_fast_tokenizer("tekken", ignore_merges=False, nfc=False)
    model_dir = tmp_path / "tekken_model"
    tok.save_pretrained(model_dir)
    raw_json = (model_dir / "tokenizer.json").read_bytes()

    gc_states_during_json: list[bool] = []
    real_loads = json.loads

    def _spy_loads(*args, **kwargs):
        gc_states_during_json.append(gc.isenabled())
        return real_loads(*args, **kwargs)

    monkeypatch.setattr("halo.data.preprocessed.bpe_encoder.json.loads", _spy_loads)

    was_enabled = gc.isenabled()
    try:
        gc.enable()
        direct = load_direct_text_tokenizer(str(model_dir), num_threads=2)
        assert isinstance(direct, DirectTextTokenizer)
        direct.close()
        assert len(gc_states_during_json) >= 2
        assert all(state is False for state in gc_states_during_json)
        assert gc.isenabled() is True

        # Independently verify _parse_json_metadata pauses GC via build_native_bpe_encoder_from_json.
        gc_states_during_json.clear()
        built = build_native_bpe_encoder_from_json(raw_json, num_threads=2)
        assert built is not None
        built[0].close()
        assert gc_states_during_json == [False]
        assert gc.isenabled() is True

        # Exception raised inside json.loads must still restore GC to enabled.
        def _boom_loads(*_args, **_kwargs):
            assert gc.isenabled() is False
            raise ValueError("boom")

        monkeypatch.setattr("halo.data.preprocessed.bpe_encoder.json.loads", _boom_loads)
        assert load_direct_text_tokenizer(str(model_dir), num_threads=2) is None
        assert gc.isenabled() is True
        assert build_native_bpe_encoder_from_json(raw_json, num_threads=2) is None
        assert gc.isenabled() is True

        # Caller-disabled GC must remain disabled after load returns.
        monkeypatch.setattr("halo.data.preprocessed.bpe_encoder.json.loads", _spy_loads)
        gc.disable()
        direct2 = load_direct_text_tokenizer(str(model_dir), num_threads=2)
        assert isinstance(direct2, DirectTextTokenizer)
        direct2.close()
        assert gc.isenabled() is False
    finally:
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


def test_fast_word_cache_short_words_and_sp_sse2_boundaries() -> None:
    """Short 1- and 2-token <=8B words match Rust across inline/truncated paths and SP-BPE SSE2 16B/EOF boundaries."""
    # ByteLevel: exercise 1- and 2-token short words across lengths 2..8 (xy: 2B -> 2 ids; " thea": 5B -> 2 ids;
    # " worldab": 8B -> 2 ids; "\x00\x00": 2B starting with token id 0) repeated across docs to hit both
    # cold insertion and warm cache lookups on inline and truncated paths.
    tok = _make_bytelevel_fast_tokenizer("qwen3", ignore_merges=False, nfc=True)
    enc = build_native_bpe_encoder(tok.backend_tokenizer, num_threads=2)
    assert enc is not None
    try:
        docs = [
            "xy thea worldab \x00\x00 the world ab ba thea athe worldab xy " * 4,
            "xy worldab \x00\x00 thea athe baab abba worldx xworld 1234 ab ",
            "xy \x00\x00 worldab ab ba thea athe",
        ]
        arr = pa.array(docs, type=pa.string())
        with enc.worker_cache() as cache:
            got_full = enc.encode_arrow_array(
                arr,
                tok.backend_tokenizer,
                cache,
                eos_id=tok.eos_token_id,
                append_eos=True,
                truncate=False,
                max_length=256,
            ).to_pylist()
            got_trunc = enc.encode_arrow_array(
                arr,
                tok.backend_tokenizer,
                cache,
                eos_id=tok.eos_token_id,
                append_eos=True,
                truncate=True,
                max_length=12,
            ).to_pylist()
        ref_full = [tok.backend_tokenizer.encode(d, add_special_tokens=False).ids + [tok.eos_token_id] for d in docs]
        ref_trunc = [
            r[:11] + [tok.eos_token_id]
            for r in [tok.backend_tokenizer.encode(d, add_special_tokens=False).ids for d in docs]
        ]
        assert got_full == ref_full
        assert got_trunc == ref_trunc
    finally:
        enc.close()

    # SentencePiece-BPE: exercise SSE2 scan_ascii_alpha clamp at 15/16/17/32/33 chars (including crossing merges
    # at offset 16 like "the"*6), space breaks, punct/UTF-8, EOF tails 0..17, and repeated 2-token short words.
    sp_tok = _build_sentencepiece_bpe_backend(include_byte_merge=False)
    sp_enc = build_native_bpe_encoder(sp_tok, num_threads=2)
    assert sp_enc is not None
    try:
        sp_docs: list[str] = [
            "the hello world thehello hellothe worldthe th xy " * 3,
            " @A[ `a{ hello, world! the. and? " + "the" * 6 + " " + "hello" * 4,
        ]
        for length in (1, 2, 7, 8, 14, 15, 16, 17, 18, 31, 32, 33):
            w = "t" + "h" * max(0, length - 1)
            sp_docs.extend([w, f" {w} ", f" {w}, {w}.", f" {w}é {w}中"])
        for tail in range(0, 18):
            sp_docs.append("the " + "h" * 16 + " " + "e" * tail)
        sp_arr = pa.array(sp_docs, type=pa.string())
        with sp_enc.worker_cache() as cache:
            sp_got = sp_enc.encode_arrow_array(
                sp_arr, sp_tok, cache, eos_id=None, append_eos=False, truncate=False, max_length=256
            ).to_pylist()
        sp_ref = [sp_tok.encode(d, add_special_tokens=False).ids for d in sp_docs]
        assert sp_got == sp_ref
    finally:
        sp_enc.close()


def test_fallback_plan_compiles_regexes_lazily(monkeypatch) -> None:
    """Added-token fallback regexes stay uncompiled for ASCII/inline-added docs and compile lazily on first fallback."""
    rust_tok = _build_real_bpe_backend(_REGEX_BY_NAME["tekken"], nfc=True)
    rust_tok.add_special_tokens(
        [AddedToken(f"<SPECIAL_{i}>", special=True) for i in range(32)] + [AddedToken("<CAF\u00c9>", special=True)]
    )
    raw_json = rust_tok.to_str().encode("utf-8")

    compile_calls = 0
    real_compile = _compile_literal_union

    def _spy_compile(tokens):
        nonlocal compile_calls
        compile_calls += 1
        return real_compile(tokens)

    monkeypatch.setattr("halo.data.preprocessed.bpe_encoder._compile_literal_union", _spy_compile)

    built = build_native_bpe_encoder_from_json(raw_json, num_threads=2)
    assert built is not None
    enc, _ = built
    lazy = _LazyRustBackend(raw_json)
    try:
        # Plain ASCII and ASCII simple added tokens resolve inline in C99, keeping fallback regexes uncompiled.
        assert compile_calls == 0
        plain = pa.array(["hello world 123", "prefix <SPECIAL_7> suffix"], type=pa.string())
        with enc.worker_cache() as cache:
            got_plain = enc.encode_arrow_array(
                plain, lazy, cache, eos_id=None, append_eos=False, truncate=False, max_length=64
            ).to_pylist()
        assert got_plain == [rust_tok.encode(s, add_special_tokens=False).ids for s in plain.to_pylist()]
        assert compile_calls == 0

        # Non-ASCII added token under NFC falls back to _FallbackPlan, compiling regexes once without loading Rust.
        with_fb = pa.array(["prefix <CAF\u00c9> suffix", "again <CAF\u00c9> end"], type=pa.string())
        with enc.worker_cache() as cache:
            got_fb = enc.encode_arrow_array(
                with_fb, lazy, cache, eos_id=None, append_eos=False, truncate=False, max_length=64
            ).to_pylist()
        assert got_fb == [rust_tok.encode(s, add_special_tokens=False).ids for s in with_fb.to_pylist()]
        assert compile_calls == 2  # non_norm_re + complex_re compiled once
        assert lazy._backend is None

        # Subsequent fallback calls reuse the cached compiled regexes.
        with enc.worker_cache() as cache:
            _ = enc.encode_arrow_array(
                with_fb, lazy, cache, eos_id=None, append_eos=False, truncate=False, max_length=64
            )
        assert compile_calls == 2
    finally:
        enc.close()


def test_verified_direct_vocab_matches_rust_when_ignore_merges_false() -> None:
    """Verified direct_vocab skips unreachable and merge-overridden vocab entries when ignore_merges=False."""
    vocab: dict[str, int] = {_B2U[b]: b for b in range(256)}
    nid = 256
    long_ok = "worldworldworldworld"  # 20 bytes: covers the 17..64-byte direct_vocab lookup path
    long_bad = "xyz" * 6  # 18 bytes: unreachable vocab entry
    for tok_str in (
        "bc",
        "ab",
        "abc",
        "xyz",
        " the",
        "the",
        "th",
        " world",
        "wo",
        "rl",
        "rld",
        "world",
        "worldworld",
        long_ok,
        long_bad,
    ):
        bl = _bl(tok_str.encode("utf-8"))
        if bl not in vocab:
            vocab[bl] = nid
            nid += 1

    # Merge priority: ("b", "c") outranks ("a", "b"), so BPE("abc") must yield ["a", "bc"] even though "abc" is
    # in vocab via ("ab", "c"). "xyz" and long_bad have no merge path and must emit single-byte tokens.
    merges = [
        ("b", "c"),
        ("a", "b"),
        ("ab", "c"),
        ("t", "h"),
        ("th", "e"),
        (_bl(b" "), "the"),
        ("w", "o"),
        ("r", "l"),
        ("rl", "d"),
        ("wo", "rld"),
        (_bl(b" "), "world"),
        ("world", "world"),
        ("worldworld", "worldworld"),
    ]
    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=False))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_REGEX_BY_NAME["qwen3"]), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()

    enc = build_native_bpe_encoder(backend, num_threads=2)
    assert enc is not None
    try:
        docs = [
            "abc",
            "xyz",
            long_ok,
            long_bad,
            f" the world {long_ok} {long_bad}",
        ]
        arr = pa.array(docs, type=pa.string())
        with enc.worker_cache() as cache:
            got = enc.encode_arrow_array(
                arr, backend, cache, eos_id=None, append_eos=False, truncate=False, max_length=64
            ).to_pylist()
        ref = [backend.encode(d, add_special_tokens=False).ids for d in docs]
        assert got == ref
        # Explicitly verify the adversarial expectations: "abc" != [id("abc")] and "xyz" != [id("xyz")].
        assert got[0] == [vocab["a"], vocab["bc"]]
        assert got[1] == [vocab["x"], vocab["y"], vocab["z"]]
        assert got[2] == [vocab[long_ok]]
        assert vocab[long_bad] not in got[3]
        assert vocab[_bl(b" world")] in got[4]
    finally:
        enc.close()


def test_verified_direct_vocab_sp_bpe_matches_rust() -> None:
    """SP-BPE merge-verified direct_vocab skips unreachable, merge-overridden, and literal-space vocab tokens."""
    vocab: dict[str, int] = {f"<0x{b:02X}>": b for b in range(256)}
    nid = 256
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?-_":
        vocab[ch] = nid
        nid += 1
    vocab["\u2581"] = nid
    nid += 1

    long_ok = "worldworldworldworld"  # 20 bytes (>16B direct_vocab lookup path)
    long_bad = "xyz" * 6  # 18 bytes unreachable vocab entry
    extra_tokens = [
        "bc",
        "ab",
        "abc",
        "\u2581ab",
        "\u2581abc",
        "xyz",
        "\u2581xyz",
        "th",
        "the",
        "\u2581the",
        " the",  # literal ASCII space in vocab: must never shadow "\u2581the"
        "wo",
        "rl",
        "rld",
        "world",
        "\u2581world",
        "worldworld",
        long_ok,
        f"\u2581{long_ok}",
        f"\u2581{long_bad}",
        long_bad,
    ]
    for tok_str in extra_tokens:
        if tok_str not in vocab:
            vocab[tok_str] = nid
            nid += 1
    vocab["<unk>"] = nid
    nid += 1
    vocab["<eos>"] = nid

    # ("b", "c") outranks ("a", "b"), so BPE("abc") -> ["a", "bc"] and BPE("▁abc") -> ["▁", "a", "bc"].
    merges = [
        ("b", "c"),
        ("a", "b"),
        ("ab", "c"),
        ("\u2581", "ab"),
        ("\u2581ab", "c"),
        ("t", "h"),
        ("th", "e"),
        ("\u2581", "the"),
        ("w", "o"),
        ("r", "l"),
        ("rl", "d"),
        ("wo", "rld"),
        ("world", "world"),
        ("worldworld", "worldworld"),
        ("\u2581", long_ok),
        ("\u2581", "world"),
    ]
    backend = Tokenizer(
        models.BPE(
            vocab=vocab,
            merges=merges,
            unk_token="<unk>",
            fuse_unk=True,
            byte_fallback=True,
            ignore_merges=False,
        )
    )
    backend.normalizer = normalizers.Replace(" ", "\u2581")
    backend.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    backend.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    backend.add_special_tokens([AddedToken("<unk>", special=True), AddedToken("<eos>", special=True)])

    enc = build_native_bpe_encoder(backend, num_threads=2)
    assert enc is not None
    try:
        docs = [
            "abc",
            " abc",
            "xyz",
            " xyz",
            long_ok,
            f" {long_ok}",
            long_bad,
            f" {long_bad}",
            " the world",
            "\u2581the \u2581world",
            f" the {long_ok} {long_bad} abc xyz the world " * 3,
        ]
        arr = pa.array(docs, type=pa.string())
        with enc.worker_cache() as cache:
            got = enc.encode_arrow_array(
                arr, backend, cache, eos_id=None, append_eos=False, truncate=False, max_length=256
            ).to_pylist()
        ref = [backend.encode(d, add_special_tokens=False).ids for d in docs]
        assert got == ref
        assert got[0] == [vocab["a"], vocab["bc"]]
        assert got[1] == [vocab["\u2581"], vocab["a"], vocab["bc"]]
        assert got[2] == [vocab["x"], vocab["y"], vocab["z"]]
        assert vocab["\u2581xyz"] not in got[3]
        assert got[4] == [vocab[long_ok]]
        assert got[5] == [vocab[f"\u2581{long_ok}"]]
        assert vocab[long_bad] not in got[6]
        assert vocab[f"\u2581{long_bad}"] not in got[7]
        assert got[8] == [vocab["\u2581the"], vocab["\u2581world"]]
        assert vocab[" the"] not in got[8]
        assert got[9] == [vocab["\u2581the"], vocab["\u2581"], vocab["\u2581world"]]
    finally:
        enc.close()


def test_word_cache_9_to_16_inline_way0_promotion_and_collisions() -> None:
    """Inline 9..16B way-0 cache hits, 4-way set promotions, and evictions match Rust on ByteLevel and SP-BPE."""
    mask64 = (1 << 64) - 1

    def _short_set_id(raw: bytes) -> int:
        padded = raw.ljust(16, b"\x00")
        w0 = int.from_bytes(padded[:8], "little")
        w1 = int.from_bytes(padded[8:16], "little")
        k = (w0 ^ ((w1 * 0x9E3779B97F4A7C15) & mask64) ^ (len(raw) << 56)) & mask64
        k = ((k ^ (k >> 33)) * 0xFF51AFD7ED558CCD) & mask64
        k = ((k ^ (k >> 33)) * 0xC4CEB9FE1A85EC53) & mask64
        k = (k ^ (k >> 33)) & mask64
        return k & 0x3FFC

    # Deterministically find 6 distinct 11-byte single-pretoken words that all collide in 4-way set 0.
    colliding_stems: list[str] = []
    for idx in range(200_000):
        a = chr(97 + (idx // (26 * 26 * 26)) % 26)
        b = chr(97 + (idx // (26 * 26)) % 26)
        c = chr(97 + (idx // 26) % 26)
        d = chr(97 + idx % 26)
        stem = f"word{a}{b}{c}{d}xy"  # 10 letters -> " " + stem is 11B
        if _short_set_id(f" {stem}".encode("ascii")) == 0:
            colliding_stems.append(stem)
            if len(colliding_stems) == 6:
                break
    assert len(colliding_stems) == 6

    # ByteLevel (Qwen3): exercise 4-way set fill, way 1..3 promotion to way 0, inline way-0 hit, >4-way eviction,
    # 8/9/15/16/17B boundaries, and EOF tail distances 0..17 bytes.
    bl_vocab: dict[str, int] = {_B2U[b]: b for b in range(256)}
    nid = 256
    bl_words = [
        " eightch",  # 8B (FastWordSlot)
        " ninechar",  # 9B (WordCacheSlot inline)
        " tencharstr",  # 11B
        " fifteencharword",  # 16B exact upper bound of inline 9..16B fast path
        " seventeencharword",  # 18B (>16B long cache path)
        *[f" {s}" for s in colliding_stems],
    ]
    for w in bl_words:
        bl = _bl(w.encode("utf-8"))
        if bl not in bl_vocab:
            bl_vocab[bl] = nid
            nid += 1

    bl_backend = Tokenizer(models.BPE(vocab=bl_vocab, merges=[], ignore_merges=True))
    bl_backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_REGEX_BY_NAME["qwen3"]), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    bl_backend.decoder = decoders.ByteLevel()

    bl_enc = build_native_bpe_encoder(bl_backend, num_threads=2)
    assert bl_enc is not None
    try:
        w0, w1, w2, w3, w4, w5 = colliding_stems
        docs = [
            # Fill ways 0..3 of set 0, promote w1/w2/w3 to way 0, re-hit inline, then evict with w4/w5.
            f" {w0} {w1} {w2} {w3} {w1} {w1} {w2} {w2} {w3} {w3} {w4} {w5} {w0} {w3} {w4} {w5}",
            f" eightch ninechar tencharstr fifteencharword seventeencharword {w4} {w5} {w1} {w2}",
            " ninechar fifteencharword multitokenwordx multitokenxbytes " * 3,
        ]
        for tail in range(0, 18):
            docs.append(" ninechar fifteencharword " + "z" * tail)
            docs.append(" fifteencharword" + (" " + "q" * tail if tail > 0 else ""))
        arr = pa.array(docs, type=pa.string())
        with bl_enc.worker_cache() as cache:
            got = bl_enc.encode_arrow_array(
                arr, bl_backend, cache, eos_id=None, append_eos=False, truncate=False, max_length=2048
            ).to_pylist()
        ref = [bl_backend.encode(d, add_special_tokens=False).ids for d in docs]
        assert got == ref
    finally:
        bl_enc.close()

    # SentencePiece-BPE (Gemma 4): build valid single-token merge chains for all 6 colliding 11B words + 9B/16B
    # words so SP-BPE exercises val_len == 1 way-0 promotion, inline 9..16B fast hits, and >4-way eviction.
    sp_vocab: dict[str, int] = {f"<0x{b:02X}>": b for b in range(256)}
    nid = 256
    for ch in "abcdefghijklmnopqrstuvwxyz":
        sp_vocab[ch] = nid
        nid += 1
    sp_vocab["\u2581"] = nid
    nid += 1
    sp_merges: list[tuple[str, str]] = []
    seen_merges: set[tuple[str, str]] = set()

    def _add_sp_word(stem: str) -> None:
        nonlocal nid
        cur = "\u2581"
        for ch in stem:
            pair = (cur, ch)
            if pair not in seen_merges:
                seen_merges.add(pair)
                sp_merges.append(pair)
            cur = cur + ch
            if cur not in sp_vocab:
                sp_vocab[cur] = nid
                nid += 1

    for stem in ("ninechar", "fifteencharword", *colliding_stems):
        _add_sp_word(stem)
    sp_vocab["<unk>"] = nid
    sp_vocab["<eos>"] = nid + 1

    sp_backend = Tokenizer(
        models.BPE(
            vocab=sp_vocab,
            merges=sp_merges,
            unk_token="<unk>",
            fuse_unk=True,
            byte_fallback=True,
            ignore_merges=False,
        )
    )
    sp_backend.normalizer = normalizers.Replace(" ", "\u2581")
    sp_backend.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    sp_backend.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    sp_backend.add_special_tokens([AddedToken("<unk>", special=True), AddedToken("<eos>", special=True)])

    sp_enc = build_native_bpe_encoder(sp_backend, num_threads=2)
    assert sp_enc is not None
    try:
        w0, w1, w2, w3, w4, w5 = colliding_stems
        sp_docs = [
            f" {w0} {w1} {w2} {w3} {w1} {w1} {w2} {w2} {w3} {w3} {w4} {w5} {w0} {w3} {w4} {w5}",
            f" ninechar fifteencharword ninechar fifteencharword {w4} {w5} {w1} {w2}",
        ]
        for tail in range(0, 18):
            sp_docs.append(" ninechar fifteencharword " + "a" * tail)
        sp_arr = pa.array(sp_docs, type=pa.string())
        with sp_enc.worker_cache() as cache:
            sp_got = sp_enc.encode_arrow_array(
                sp_arr, sp_backend, cache, eos_id=None, append_eos=False, truncate=False, max_length=2048
            ).to_pylist()
        sp_ref = [sp_backend.encode(d, add_special_tokens=False).ids for d in sp_docs]
        assert sp_got == sp_ref
        # Confirm the colliding 11B SP words actually resolved to single tokens (exercising val_len == 1 way-0 path).
        assert sp_got[0][:6] == [sp_vocab[f"\u2581{s}"] for s in (w0, w1, w2, w3, w1, w1)]
    finally:
        sp_enc.close()


def test_simd_scan_many_added_starts_and_single_pass_json_locator() -> None:
    """AVX2/SSE2 scan handles 7+ added-token start bytes and non-ASCII added tokens; JSON locator handles reordered keys."""
    rust_tok = _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], nfc=True)
    extra_added = [
        AddedToken("{TOK_A}", special=True),
        AddedToken("@TOK_B@", special=True),
        AddedToken("#TOK_C#", special=True),
        AddedToken("$TOK_D$", special=True),
        AddedToken("%TOK_E%", special=True),
        AddedToken("\u00a7UTF8\u00a7", special=True),
    ]
    rust_tok.add_special_tokens(extra_added)
    raw_obj = json.loads(rust_tok.to_str())

    # Reorder "model" keys so "merges" precedes "vocab" and add decoy nested keys + >64 KiB vocab entries
    # containing escaped quotes \" and \\" to exercise multi-threaded AVX2/SSE2 quote-parity slicing.
    model = raw_obj["model"]
    vocab = dict(model["vocab"])
    added_max = max((entry["id"] for entry in raw_obj.get("added_tokens", ())), default=-1)
    next_id = max(max(vocab.values()), added_max) + 1
    for idx in range(3000):
        # Include literal \" and trailing \ (serializing as \\" in JSON) so quote_count_worker sees both at varied offsets.
        suffix = "\\" if idx % 2 == 0 else '"\\'
        key = f'tok_{idx:04d}_"a\\"{suffix}_{"x" * (idx % 13)}\\'
        if key not in vocab:
            vocab[key] = next_id
            next_id += 1
    reordered_model = {
        "decoy": {"vocab": {"fake": 0}, "merges": ["a b"]},
        "type": model["type"],
        "dropout": model["dropout"],
        "unk_token": model["unk_token"],
        "continuing_subword_prefix": model["continuing_subword_prefix"],
        "end_of_word_suffix": model["end_of_word_suffix"],
        "fuse_unk": model["fuse_unk"],
        "byte_fallback": model["byte_fallback"],
        "ignore_merges": model["ignore_merges"],
        "merges": model["merges"],
        "vocab": vocab,
    }
    raw_obj["model"] = reordered_model
    # Round-trip through Rust first so added_tokens IDs match len(vocab), then reorder keys with "merges" before "vocab".
    reordered_rust = Tokenizer.from_str(json.dumps(raw_obj, ensure_ascii=False))
    canonical = json.loads(reordered_rust.to_str())
    cmodel = canonical["model"]
    canonical["model"] = {
        "decoy": {"vocab": {"fake": 0}, "merges": ["a b"]},
        **{k: v for k, v in cmodel.items() if k not in ("vocab", "merges")},
        "merges": cmodel["merges"],
        "vocab": cmodel["vocab"],
    }
    raw_json = json.dumps(canonical, ensure_ascii=False).encode("utf-8")
    assert len(raw_json) > 80_000

    built = build_native_bpe_encoder_from_json(raw_json, num_threads=4)
    assert built is not None
    enc, _ = built
    try:
        # Place each of the 7+ distinct added-token starts at offsets 0..65 across 16B and 32B SIMD boundaries.
        markers = [
            "<|endoftext|>",
            "[INST]",
            "{TOK_A}",
            "@TOK_B@",
            "#TOK_C#",
            "$TOK_D$",
            "%TOK_E%",
            "\u00a7UTF8\u00a7",
        ]
        docs: list[str] = []
        for off in (0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65):
            marker = markers[off % len(markers)]
            docs.append("a" * off + marker + " the quick brown fox " + "z" * 40)
        docs.append("no added tokens here " * 8 + "café naïve — 世界")
        arr = pa.array(docs, type=pa.string())
        with enc.worker_cache() as cache:
            got = enc.encode_arrow_array(
                arr, reordered_rust, cache, eos_id=None, append_eos=False, truncate=False, max_length=256
            ).to_pylist()
        ref = [reordered_rust.encode(d, add_special_tokens=False).ids for d in docs]
        assert got == ref
    finally:
        enc.close()

    # Also verify >8 distinct added-token starts (scalar fallback in scan_document) and SP-BPE non-ASCII added tokens.
    rust_tok.add_special_tokens(
        [
            AddedToken("^TOK_F^", special=True),
            AddedToken("&TOK_G&", special=True),
            AddedToken("*TOK_H*", special=True),
        ]
    )
    enc_many = build_native_bpe_encoder(rust_tok, num_threads=2)
    assert enc_many is not None
    try:
        many_docs = [
            "a" * 33 + "^TOK_F^ &TOK_G& *TOK_H* <" + "|endoftext|> " + "\u00a7UTF8\u00a7",
            "plain text without any special tokens " * 5,
        ]
        with enc_many.worker_cache() as cache:
            got_many = enc_many.encode_arrow_array(
                pa.array(many_docs, type=pa.string()),
                rust_tok,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=256,
            ).to_pylist()
        assert got_many == [rust_tok.encode(d, add_special_tokens=False).ids for d in many_docs]
    finally:
        enc_many.close()

    sp_tok = _build_sentencepiece_bpe_backend(include_byte_merge=False)
    sp_tok.add_special_tokens([AddedToken("\u00a7SP\u00a7", special=True)])
    sp_enc = build_native_bpe_encoder(sp_tok, num_threads=2)
    assert sp_enc is not None
    try:
        sp_docs = [
            "a" * 31 + "\u00a7SP\u00a7 the world",
            "a" * 32 + "\u00a7SP\u00a7 <|tool> end",
        ]
        with sp_enc.worker_cache() as cache:
            sp_got = sp_enc.encode_arrow_array(
                pa.array(sp_docs, type=pa.string()),
                sp_tok,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=256,
            ).to_pylist()
        assert sp_got == [sp_tok.encode(d, add_special_tokens=False).ids for d in sp_docs]
    finally:
        sp_enc.close()


def test_direct_vocab_255_byte_boundary_and_overflow_guards() -> None:
    """DirectVocabSlot supports 255B tokens, rejects >255B when ignore_merges=True, and keeps ignore_merges=False native."""

    def _make_tok(tok_bytes: bytes, *, ignore_merges: bool) -> Tokenizer:
        vocab: dict[str, int] = {_B2U[b]: b for b in range(256)}
        vocab[_bl(tok_bytes)] = 256
        tok = Tokenizer(models.BPE(vocab=vocab, merges=[], ignore_merges=ignore_merges))
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(_REGEX_BY_NAME["qwen3"]), behavior="isolated", invert=False),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        tok.decoder = decoders.ByteLevel()
        return tok

    # Exact 255B boundary with ignore_merges=True builds natively and emits the single 255B token id.
    tok_255 = _make_tok(b"a" * 255, ignore_merges=True)
    enc_255 = build_native_bpe_encoder(tok_255, num_threads=2)
    assert enc_255 is not None
    try:
        doc = "a" * 255
        with enc_255.worker_cache() as cache:
            got = enc_255.encode_arrow_array(
                pa.array([doc], type=pa.string()),
                tok_255,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=512,
            ).to_pylist()
        assert got == [[256]]
    finally:
        enc_255.close()

    # >255B token with ignore_merges=True rejects cleanly to Rust so the long token is never dropped.
    assert build_native_bpe_encoder(_make_tok(b"a" * 260, ignore_merges=True), num_threads=2) is None

    # >255B unused token with ignore_merges=False builds natively and matches Rust without tripping overflow.
    tok_260_nm = _make_tok(b"a" * 260, ignore_merges=False)
    enc_260 = build_native_bpe_encoder(tok_260_nm, num_threads=2)
    assert enc_260 is not None
    try:
        docs = ["hello", "a" * 260]
        with enc_260.worker_cache() as cache:
            got = enc_260.encode_arrow_array(
                pa.array(docs, type=pa.string()),
                tok_260_nm,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=512,
            ).to_pylist()
        assert got == [tok_260_nm.encode(d, add_special_tokens=False).ids for d in docs]
    finally:
        enc_260.close()


def test_two_token_inline_fast_and_word_cache_paths() -> None:
    """2-token words in 2..8B (FastWordSlot) and 9..16B (way-0 WordCacheSlot) match Rust across ByteLevel and SP-BPE."""
    # ByteLevel tokenizer with explicit 1-, 2-, and 3-token words covering 2..8B and 9..16B boundaries.
    bl_vocab: dict[str, int] = {_B2U[b]: b for b in range(256)}
    bl_merges: list[tuple[str, str]] = []
    nid = 256

    def _add_bl_chain(piece: bytes) -> int:
        nonlocal nid
        cur = _B2U[piece[0]]
        for b in piece[1:]:
            nxt = _B2U[b]
            pair = (cur, nxt)
            cur = cur + nxt
            if cur not in bl_vocab:
                bl_merges.append(pair)
                bl_vocab[cur] = nid
                nid += 1
        return bl_vocab[cur]

    # 2-token words: " abcd" (5B -> " ab"+"cd"), " hellow" (7B -> " hell"+"ow"),
    # " eightch" (8B -> " eigh"+"tch"), " ninechar" (9B -> " nine"+"char"), " fifteencharword" (16B).
    for part in (
        b" a",
        b"ab",
        b" ab",
        b"cd",
        b" hell",
        b"ow",
        b" eigh",
        b"tch",
        b" nine",
        b"char",
        b" fifteen",
        b"charword",
    ):
        _add_bl_chain(part)
    # 3-token word for negative control: " twelveletter" (13B -> 3 pieces).
    for part in (b" twel", b"vele", b"tter"):
        _add_bl_chain(part)

    bl_tok = Tokenizer(models.BPE(vocab=bl_vocab, merges=bl_merges, ignore_merges=False))
    bl_tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_REGEX_BY_NAME["qwen3"]), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    bl_tok.decoder = decoders.ByteLevel()

    # Confirm the test words truly split into 2 tokens (and 3 tokens for the negative controls).
    for word in (" abcd", " hellow", " eightch", " ninechar", " fifteencharword"):
        assert len(bl_tok.encode(word, add_special_tokens=False).ids) == 2, word
    assert len(bl_tok.encode(" twelveletter", add_special_tokens=False).ids) == 3

    bl_enc = build_native_bpe_encoder(bl_tok, num_threads=2)
    assert bl_enc is not None
    try:
        docs = [
            " abcd hellow eightch ninechar fifteencharword twelveletter"
            " abcd hellow eightch ninechar fifteencharword twelveletter"
            " abcd hellow eightch ninechar fifteencharword twelveletter padding",
            " eightch abcd ninechar fifteencharword eightch abcd",
            # Tail boundary cases where avail < 8 and avail < 16 at end of document.
            " abcd",
            " eightch",
            " ninechar",
            " fifteencharword",
        ]
        with bl_enc.worker_cache() as cache:
            got = bl_enc.encode_arrow_array(
                pa.array(docs, type=pa.string()),
                bl_tok,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=2048,
            ).to_pylist()
        assert got == [bl_tok.encode(d, add_special_tokens=False).ids for d in docs]
    finally:
        bl_enc.close()

    # SentencePiece-BPE (Gemma 4 mode) exercising the exact same 2-token FastWordSlot and 9..16B way-0 paths.
    sp_vocab: dict[str, int] = {f"<0x{b:02X}>": b for b in range(256)}
    sp_merges: list[tuple[str, str]] = []
    snid = 256
    for ch in "abcdefghijklmnopqrstuvwxyz":
        sp_vocab[ch] = snid
        snid += 1
    sp_vocab["\u2581"] = snid
    snid += 1
    seen_sp: set[tuple[str, str]] = set()

    def _add_sp_piece(piece: str) -> None:
        nonlocal snid
        cur = piece[0]
        for ch in piece[1:]:
            pair = (cur, ch)
            if pair not in seen_sp:
                seen_sp.add(pair)
                sp_merges.append(pair)
            cur = cur + ch
            if cur not in sp_vocab:
                sp_vocab[cur] = snid
                snid += 1

    for piece in (
        "\u2581ab",
        "cd",
        "\u2581eigh",
        "tch",
        "\u2581nine",
        "char",
        "\u2581fifteen",
        "charword",
        "\u2581twel",
        "vele",
        "tter",
    ):
        _add_sp_piece(piece)
    sp_vocab["<unk>"] = snid
    sp_vocab["<eos>"] = snid + 1

    sp_tok = Tokenizer(
        models.BPE(
            vocab=sp_vocab,
            merges=sp_merges,
            unk_token="<unk>",
            fuse_unk=True,
            byte_fallback=True,
            ignore_merges=False,
        )
    )
    sp_tok.normalizer = normalizers.Replace(" ", "\u2581")
    sp_tok.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    sp_tok.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    sp_tok.add_special_tokens([AddedToken("<unk>", special=True), AddedToken("<eos>", special=True)])

    for word in (" abcd", " eightch", " ninechar", " fifteencharword"):
        assert len(sp_tok.encode(word, add_special_tokens=False).ids) == 2, word
    assert len(sp_tok.encode(" twelveletter", add_special_tokens=False).ids) == 3

    sp_enc = build_native_bpe_encoder(sp_tok, num_threads=2)
    assert sp_enc is not None
    try:
        sp_docs = [
            " abcd eightch ninechar fifteencharword twelveletter"
            " abcd eightch ninechar fifteencharword twelveletter"
            " abcd eightch ninechar fifteencharword twelveletter padding",
            " eightch abcd ninechar fifteencharword",
            " abcd",
            " eightch",
            " ninechar",
            " fifteencharword",
        ]
        with sp_enc.worker_cache() as cache:
            sp_got = sp_enc.encode_arrow_array(
                pa.array(sp_docs, type=pa.string()),
                sp_tok,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=2048,
            ).to_pylist()
        assert sp_got == [sp_tok.encode(d, add_special_tokens=False).ids for d in sp_docs]
    finally:
        sp_enc.close()


def test_inline_c99_nfc_normalizer_matches_rust_with_zero_fallbacks(monkeypatch) -> None:
    """Inline C99 Unicode 15.0.0 NFC matches Rust bit-for-bit, emits zero fallbacks, and guards added tokens."""
    rust_tok = _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], nfc=True)
    # normalized=True added token ("é" = U+00E9) is matched by Rust AFTER NFC from NFD ("e\u0301").
    rust_tok.add_tokens([AddedToken("\u00e9", special=False, normalized=True)])
    added_e_acute_id = rust_tok.token_to_id("\u00e9")
    assert added_e_acute_id is not None
    enc = build_native_bpe_encoder(rust_tok, num_threads=2)
    assert enc is not None
    try:
        # 1. Pure NFC-unsafe docs with NO synthesized added token ("é" avoided here): must produce 0 fallbacks!
        nfc_docs = [
            "Hello a\u0308 world",  # combining diaeresis
            "Reorder a\u0323\u0302 vs a\u0302\u0323 end",  # multi-mark canonical ordering
            "Singleton \u212b and \u03d3 ok",  # Angstrom -> A-ring, Greek ups-acute
            "Exclusions \u0958 and \ufb1d ok",  # composition exclusions
            "Hangul \u1100\u1161\u11a8 and \uac00\u11a8 ok",  # Hangul L+V+T and LV+T
            "Heap path " + ("a\u0308 " * 250) + "done",  # >1024B heap path in bpe_nfc_normalize_utf8
            "Truncate a\u0308 " + ("hello world " * 40),
        ]
        arr = pa.array(nfc_docs, type=pa.string())

        def _forbid_fallbacks(*args, **kwargs):
            raise AssertionError("Expected 0 fallbacks with inline C99 NFC normalizer")

        # Verify zero fallbacks and exact Rust parity for both untruncated and truncated+EOS modes.
        with monkeypatch.context() as mp:
            mp.setattr(bpe_encoder_mod, "_encode_fallbacks", _forbid_fallbacks)
            for truncate, max_len, eos_id in ((False, 2048, None), (True, 12, 256)):
                with enc.worker_cache() as cache:
                    got = enc.encode_arrow_array(
                        arr,
                        rust_tok,
                        cache,
                        eos_id=eos_id,
                        append_eos=(eos_id is not None),
                        truncate=truncate,
                        max_length=max_len,
                    ).to_pylist()
                ref = []
                for d in nfc_docs:
                    ids = rust_tok.encode(d, add_special_tokens=False).ids
                    if truncate:
                        cap = max_len - 1 if eos_id is not None else max_len
                        ids = ids[:cap]
                    if eos_id is not None:
                        ids = [*ids, eos_id]
                    ref.append(ids)
                assert got == ref

        # 2. NFD "e\u0301" synthesizes normalized=True added token "\u00e9" after NFC: post-NFC scan must catch it.
        synth_docs = ["cafe\u0301 au lait", "plain e\u0301 end"]
        with enc.worker_cache() as cache:
            got_synth = enc.encode_arrow_array(
                pa.array(synth_docs, type=pa.string()),
                rust_tok,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=256,
            ).to_pylist()
        ref_synth = [rust_tok.encode(d, add_special_tokens=False).ids for d in synth_docs]
        assert all(added_e_acute_id in row for row in ref_synth), "control: Rust must emit added token after NFC"
        assert got_synth == ref_synth
    finally:
        enc.close()


def test_inline_c99_simple_added_tokens_zero_fallbacks_and_prefix_guard(monkeypatch) -> None:
    """Simple added tokens (including prefix-overlapping and mixed models) emit inline in C99 with zero fallbacks."""
    # 1. ByteLevel (Qwen3 with NFC + mixed complex tokens [INST] normalized=True and <s> lstrip=True from helper):
    #    docs containing only simple added tokens (including prefix-overlapping "<|im_end|>" / "<|im_end|>!" and
    #    1-byte "\x01" / "\x01!") plus NFC-unsafe gaps must emit inline in C99 with ZERO C99 fallbacks.
    bl_tok = _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], nfc=True)
    bl_tok.add_special_tokens(
        [
            AddedToken("<|im_end|>!", special=True),
            AddedToken("\x01", special=True),
            AddedToken("\x01!", special=True),
            AddedToken("[/INST]", special=True),
        ]
    )
    bl_enc = build_native_bpe_encoder(bl_tok, num_threads=2)
    assert bl_enc is not None
    try:
        docs = [
            "<|im_end|> hello world [/INST]",
            "prefix a\u0308 <|im_end|>! mid \u1100\u1161\u11a8 [/INST] tail <|endoftext|>",
            "<|endoftext|>",
            "\x01abc\x01!xyz\x01",
            "<|im_end|><|im_end|>![/INST]",
            "hello <|im_end|> " + ("world " * 20),
        ]
        arr = pa.array(docs, type=pa.string())

        def _forbid_c99_fallbacks(*args, **kwargs):
            raise AssertionError("Expected 0 C99 fallbacks for simple added tokens")

        with monkeypatch.context() as mp:
            mp.setattr(bl_enc, "_resolve_fallbacks", _forbid_c99_fallbacks)
            for truncate, max_len, eos_id in ((False, 2048, None), (True, 5, 256), (True, 1, 256)):
                with bl_enc.worker_cache() as cache:
                    got = bl_enc.encode_arrow_array(
                        arr,
                        bl_tok,
                        cache,
                        eos_id=eos_id,
                        append_eos=(eos_id is not None),
                        truncate=truncate,
                        max_length=max_len,
                    ).to_pylist()
                ref = []
                for d in docs:
                    ids = bl_tok.encode(d, add_special_tokens=False).ids
                    if truncate:
                        cap = max_len - 1 if eos_id is not None else max_len
                        ids = ids[:cap]
                    if eos_id is not None:
                        ids = [*ids, eos_id]
                    ref.append(ids)
                assert got == ref

        # Complex tokens in the same model (lstrip=True "<s>" even past truncation cap, normalized=True "[INST]")
        # must roll back cleanly and match Rust bit-for-bit.
        complex_docs = [
            "<|endoftext|>     <s> tail",
            "[INST] hello <|im_end|> world",
            "<|im_end|>   <s>",
        ]
        for truncate, max_len in ((False, 2048), (True, 3)):
            with bl_enc.worker_cache() as cache:
                got_c = bl_enc.encode_arrow_array(
                    pa.array(complex_docs, type=pa.string()),
                    bl_tok,
                    cache,
                    eos_id=None,
                    append_eos=False,
                    truncate=truncate,
                    max_length=max_len,
                ).to_pylist()
            ref_c = [
                bl_tok.encode(d, add_special_tokens=False).ids[: (max_len if truncate else None)] for d in complex_docs
            ]
            assert got_c == ref_c

        # encode_special_tokens=True must bypass inline added emission and match Rust BPE-split output.
        bl_tok.encode_special_tokens = True
        try:
            with bl_enc.worker_cache() as cache:
                got_split = bl_enc.encode_arrow_array(
                    pa.array(["<|im_end|> hello [/INST]"], type=pa.string()),
                    bl_tok,
                    cache,
                    eos_id=None,
                    append_eos=False,
                    truncate=False,
                    max_length=256,
                ).to_pylist()
            assert got_split == [bl_tok.encode("<|im_end|> hello [/INST]", add_special_tokens=False).ids]
        finally:
            bl_tok.encode_special_tokens = False
    finally:
        bl_enc.close()

    # 2. SentencePiece-BPE (Gemma 4): simple added tokens (including prefix-overlapping) emit inline with 0 fallbacks.
    sp_vocab: dict[str, int] = {f"<0x{b:02X}>": b for b in range(256)}
    snid = 256
    for ch in "abcdefghijklmnopqrstuvwxyz!":
        sp_vocab[ch] = snid
        snid += 1
    sp_vocab["\u2581"] = snid
    snid += 1
    sp_vocab["<unk>"] = snid
    sp_vocab["<eos>"] = snid + 1
    sp_vocab["<eos>!"] = snid + 2
    sp_vocab["<start_of_turn>"] = snid + 3
    sp_tok = Tokenizer(
        models.BPE(
            vocab=sp_vocab,
            merges=[],
            unk_token="<unk>",
            fuse_unk=True,
            byte_fallback=True,
            ignore_merges=False,
        )
    )
    sp_tok.normalizer = normalizers.Replace(" ", "\u2581")
    sp_tok.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    sp_tok.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    sp_tok.add_special_tokens(
        [
            AddedToken("<unk>", special=True),
            AddedToken("<eos>", special=True),
            AddedToken("<eos>!", special=True),
            AddedToken("<start_of_turn>", special=True),
        ]
    )
    sp_enc = build_native_bpe_encoder(sp_tok, num_threads=2)
    assert sp_enc is not None
    try:
        sp_docs = ["<start_of_turn>hello world<eos>!", "a <eos> b <eos>! c"]
        with monkeypatch.context() as mp:
            mp.setattr(sp_enc, "_resolve_fallbacks", _forbid_c99_fallbacks)
            with sp_enc.worker_cache() as cache:
                sp_got = sp_enc.encode_arrow_array(
                    pa.array(sp_docs, type=pa.string()),
                    sp_tok,
                    cache,
                    eos_id=None,
                    append_eos=False,
                    truncate=False,
                    max_length=256,
                ).to_pylist()
        assert sp_got == [sp_tok.encode(d, add_special_tokens=False).ids for d in sp_docs]
    finally:
        sp_enc.close()

    # 3. Prefix overlap between simple ("<tag>") and complex ("<tag>!", lstrip=True) must match LeftmostLongest.
    ov_tok = _build_real_bpe_backend(_REGEX_BY_NAME["tekken"], nfc=False)
    ov_tok.add_special_tokens([AddedToken("<tag>", special=True), AddedToken("<tag>!", special=True, lstrip=True)])
    ov_enc = build_native_bpe_encoder(ov_tok, num_threads=2)
    assert ov_enc is not None
    try:
        fb_calls = [0]
        orig_resolve = ov_enc._resolve_fallbacks

        def _count_resolve(*args, **kwargs):
            fb_calls[0] += 1
            return orig_resolve(*args, **kwargs)

        ov_docs = ["hello <tag>! world <tag> end", "   <tag>!   <tag>x"]
        with monkeypatch.context() as mp:
            mp.setattr(ov_enc, "_resolve_fallbacks", _count_resolve)
            with ov_enc.worker_cache() as cache:
                ov_got = ov_enc.encode_arrow_array(
                    pa.array(ov_docs, type=pa.string()),
                    ov_tok,
                    cache,
                    eos_id=None,
                    append_eos=False,
                    truncate=False,
                    max_length=256,
                ).to_pylist()
        assert fb_calls[0] > 0, "control: complex longest-match token must fall back cleanly"
        assert ov_got == [ov_tok.encode(d, add_special_tokens=False).ids for d in ov_docs]
    finally:
        ov_enc.close()


def test_locate_fast_vocab_merges_falls_back_on_intervening_model_fields() -> None:
    """An intervening object field between ``vocab`` and ``merges`` must not be swallowed by the O(1) tail locator."""
    tok = _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], nfc=False)
    raw = json.loads(tok.to_str())
    model = raw["model"]
    vocab = model.pop("vocab")
    merges = model.pop("merges")

    # 1. Intervening dropout + object before merges must be seen by _detect_spec (rejected), never erased.
    dropped_model = {**model, "vocab": vocab, "dropout": 0.1, "extra": {}, "merges": merges}
    dropped_json = json.dumps({**raw, "model": dropped_model}).encode("utf-8")
    assert build_native_bpe_encoder_from_json(dropped_json, num_threads=2) is None

    # 2. Benign intervening object before merges must fail the fast vocab parse and succeed via full-scan fallback.
    benign_model = {**model, "vocab": vocab, "extra": {}, "merges": merges}
    benign_json = json.dumps({**raw, "model": benign_model}).encode("utf-8")
    built = build_native_bpe_encoder_from_json(benign_json, num_threads=2)
    assert built is not None
    enc, _meta = built
    try:
        docs = ["hello world 123", "fallback check"]
        with enc.worker_cache() as cache:
            got = enc.encode_arrow_array(
                pa.array(docs, type=pa.string()),
                tok,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=128,
            ).to_pylist()
        assert got == [tok.encode(d, add_special_tokens=False).ids for d in docs]
    finally:
        enc.close()


def test_added_1b_2b_3b_buckets_preserve_leftmost_longest_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Split 1B/2B/3B+ added-token buckets must match Rust LeftmostLongest across overlaps and string ends."""
    tok = _build_real_bpe_backend(_REGEX_BY_NAME["o200k"], nfc=False)
    tok.add_special_tokens(
        [
            AddedToken("<", special=True),
            AddedToken("<|", special=True),
            AddedToken("<|end|>", special=True),
            AddedToken("<|endoftext|>", special=True),
            *(AddedToken(f"<|reserved_{i}|>", special=True) for i in range(512)),
        ]
    )
    enc = build_native_bpe_encoder(tok, num_threads=2)
    assert enc is not None
    try:

        def _forbid_fallbacks(*_args, **_kwargs):
            raise AssertionError("Simple 1B/2B/3B+ added tokens should emit inline in C99 without fallback")

        docs = [
            "a <|endoftext|> b <|end|> c",
            "prefix <|foo bar <x baz <|",
            "<|reserved_511|> <|reserved_0|> <|not_a_token|>",
            "<",
            "<|",
        ]
        with monkeypatch.context() as mp:
            mp.setattr(enc, "_resolve_fallbacks", _forbid_fallbacks)
            with enc.worker_cache() as cache:
                got = enc.encode_arrow_array(
                    pa.array(docs, type=pa.string()),
                    tok,
                    cache,
                    eos_id=None,
                    append_eos=False,
                    truncate=False,
                    max_length=128,
                ).to_pylist()
        assert got == [tok.encode(d, add_special_tokens=False).ids for d in docs]
    finally:
        enc.close()


def test_added_8p_lcp_guard_preserves_parity_with_reserved_storm(monkeypatch: pytest.MonkeyPatch) -> None:
    """8+-byte added-token bucket split + per-bucket LCP guard must match Rust LeftmostLongest across 2,048+
    shared-prefix reserved tokens, overlapping 1..25+-byte prefixes, partial prefix misses, and string ends."""
    tok = _build_real_bpe_backend(_REGEX_BY_NAME["o200k"], nfc=False)
    tok.add_special_tokens(
        [
            AddedToken("<", special=True),
            AddedToken("<|", special=True),
            AddedToken("<|r", special=True),
            AddedToken("<|eot|>", special=True),
            AddedToken("<|rea|>", special=True),
            AddedToken("<|reason", special=True),
            AddedToken("<|reasoning|>", special=True),
            AddedToken("<|reasoning_end|>", special=True),
            AddedToken("<|header_start|>", special=True),
            *(AddedToken(f"<|reserved_special_token_{i}|>", special=True) for i in range(2048)),
        ]
    )
    enc = build_native_bpe_encoder(tok, num_threads=2)
    assert enc is not None
    try:

        def _forbid_fallbacks(*_args, **_kwargs):
            raise AssertionError("Simple 8+-byte added tokens must emit inline in C99 without fallback")

        docs = [
            "<|header_start|>assistant<|reasoning|>step 1<|reasoning_end|>done<|eot|>",
            "<|reserved_special_token_0|> mid <|reserved_special_token_1023|> end <|reserved_special_token_2047|>",
            "<|reserved_special_token_ <|reserved_special_token_99999|> <|reservXYZ <|reason_no <|rea|> <|r",
            "<|reasoning|><|reasoning_end|><|reason<|eot|><|<",
            "tail trunc <|reason",
            "tail trunc <|reserved_special_token_",
            "short <|r|> and <|rea|> and <|eot|>",
        ]
        with monkeypatch.context() as mp:
            mp.setattr(enc, "_resolve_fallbacks", _forbid_fallbacks)
            with enc.worker_cache() as cache:
                got = enc.encode_arrow_array(
                    pa.array(docs, type=pa.string()),
                    tok,
                    cache,
                    eos_id=None,
                    append_eos=False,
                    truncate=False,
                    max_length=256,
                ).to_pylist()
        assert got == [tok.encode(d, add_special_tokens=False).ids for d in docs]
    finally:
        enc.close()


def test_single_2b_prefix_avx2_filter_preserves_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """When every added token shares a 2-byte prefix (e.g. ``<|`` on Meta Muse), the 2-byte AVX2 filter must skip
    lone ``<`` bytes without missing any ``<|...`` token or non-ASCII byte across all 32-byte chunk boundaries."""
    tok = _build_real_bpe_backend(_REGEX_BY_NAME["o200k"], nfc=False)
    # Remove default non-'<|' added tokens by building a fresh o200k tokenizer whose added tokens all start with '<|'.
    raw = json.loads(tok.to_str())
    raw["added_tokens"] = []
    tok = Tokenizer.from_str(json.dumps(raw))
    tok.add_special_tokens(
        [
            AddedToken("<|eot|>", special=True),
            AddedToken("<|reasoning|>", special=True),
            AddedToken("<|header_start|>", special=True),
            *(AddedToken(f"<|reserved_special_token_{i}|>", special=True) for i in range(512)),
        ]
    )
    enc = build_native_bpe_encoder(tok, num_threads=2)
    assert enc is not None
    try:

        def _forbid_fallbacks(*_args, **_kwargs):
            raise AssertionError("Pure '<|' added tokens must run inline in C99 without fallback")

        # Exercise every alignment offset 0..35 for '<|reasoning|>' (including straddling byte 31/32!) surrounded
        # by dense '<' HTML/math noise and non-ASCII UTF-8 bytes.
        docs = [f"{'a' * pad}<div class='x'>x < y && a <= b</div><|reasoning|>step {pad}<|eot|>" for pad in range(36)]
        docs.extend(
            [
                "<" * 64 + "<|reserved_special_token_511|>" + "<" * 33,
                "a" * 31 + "<|header_start|>café<|eot|>",
                "a" * 30 + "é<|reasoning|>ok",
                "a" * 32 + "<|not_a_token|><|eot|>",
                "tail <",
                "tail <|",
            ]
        )
        with monkeypatch.context() as mp:
            mp.setattr(enc, "_resolve_fallbacks", _forbid_fallbacks)
            with enc.worker_cache() as cache:
                got = enc.encode_arrow_array(
                    pa.array(docs, type=pa.string()),
                    tok,
                    cache,
                    eos_id=None,
                    append_eos=False,
                    truncate=False,
                    max_length=256,
                ).to_pylist()
        assert got == [tok.encode(d, add_special_tokens=False).ids for d in docs]
    finally:
        enc.close()


def test_o200k_ascii_whitespace_and_tab_word_attachment_matches_rust() -> None:
    """O200K inline ASCII whitespace fast-path preserves exact Rust parity on tab/vtab/ff-prefixed words
    (where ``[^\\r\\n\\p{L}\\p{N}]?\\p{L}+`` attaches the tab to the word) and multi-space/newline runs."""
    o200k_pattern = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    # Include merges across tab/vtab/ff + ASCII letters AND multi-whitespace pairs so any wrong pretoken boundary
    # produces distinct token IDs and fails loudly.
    vocab: dict[str, int] = {_B2U[b]: b for b in range(256)}
    merges: list[tuple[str, str]] = []
    next_id = 256
    for lb, rb in (
        (b"\t", b"h"),
        (b"\th", b"e"),
        (b"\t", b"r"),
        (b"\v", b"W"),
        (b"\f", b"F"),
        (b" ", b" "),
        (b"  ", b" "),
        (b"\t", b"\t"),
        (b" ", b"\t"),
        (b"\r", b"\n"),
        (b"\n", b"\n"),
        (b" ", b"\n"),
        (b"\t", b"\n"),
    ):
        ls, rs = _bl(lb), _bl(rb)
        for piece in (ls, rs, ls + rs):
            if piece not in vocab:
                vocab[piece] = next_id
                next_id += 1
        merges.append((ls, rs))
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(o200k_pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    enc = build_native_bpe_encoder(tok, num_threads=2)
    assert enc is not None
    try:
        docs = [
            "\thello",
            "\t\treturn x\n",
            "\vWord\fFoo",
            "\r\n  bar",
            "   foo",
            "  123",
            "  !",
            "  é",
            "\t123\t!  \n\t\thello's world   ",
            " \t\n  \r\n\t  x",
            "   ",
            "\t",
            "\t\t",
            "\r\n",
        ]
        with enc.worker_cache() as cache:
            got = enc.encode_arrow_array(
                pa.array(docs, type=pa.string()),
                tok,
                cache,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=256,
            ).to_pylist()
        assert got == [tok.encode(d, add_special_tokens=False).ids for d in docs]
    finally:
        enc.close()


def test_bfd_early_stop_matches_full_encode_then_bfd_pack():
    """Non-split BFD early-stop (``c_cap=max_length``) produces bit-identical packed rows for docs below, at, and
    above ``max_length``, while ``bfd_split`` keeps full overflow fragments."""
    tok = _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], nfc=True)
    enc = build_native_bpe_encoder(tok, num_threads=2)
    assert enc is not None
    try:
        eos_id = tok.token_to_id("a")
        max_length = 8
        docs = [
            "a b c",
            "hello world hello world hello world hello world hello world",
            "12345678901234567890",
            "x y z " * 12,
            "a",
        ]
        col = pa.chunked_array([pa.array(docs, type=pa.string())])
        full_ids = [tok.encode(doc, add_special_tokens=False).ids + [eos_id] for doc in docs]
        ref_bfd = pack_bfd_list_array(pa.array(full_ids, type=pa.list_(pa.int32())), max_length, split_overflow=False)
        ref_split = pack_bfd_list_array(pa.array(full_ids, type=pa.list_(pa.int32())), max_length, split_overflow=True)

        got_bfd, kept_bfd = enc.encode_column_batches_mt(
            col,
            tok,
            batch_size=16,
            eos_id=eos_id,
            append_eos=True,
            truncate=False,
            max_length=max_length,
            packing_strategy="bfd",
            include_attention_mask=False,
            num_threads=2,
            ones_array_fn=lambda n: pa.array([1] * n, type=pa.int8()),
        )
        got_split, kept_split = enc.encode_column_batches_mt(
            col,
            tok,
            batch_size=16,
            eos_id=eos_id,
            append_eos=True,
            truncate=False,
            max_length=max_length,
            packing_strategy="bfd_split",
            include_attention_mask=False,
            num_threads=2,
            ones_array_fn=lambda n: pa.array([1] * n, type=pa.int8()),
        )
        assert kept_bfd == len(docs) and kept_split == len(docs)
        assert got_bfd["input_ids"].to_pylist() == ref_bfd["input_ids"].to_pylist()
        assert got_bfd["seq_lengths"].to_pylist() == ref_bfd["seq_lengths"].to_pylist()
        assert got_split["input_ids"].to_pylist() == ref_split["input_ids"].to_pylist()
        assert got_split["seq_lengths"].to_pylist() == ref_split["seq_lengths"].to_pylist()
    finally:
        enc.close()


def test_split_builder_runtime_so_cold_warm_and_partial_cache(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two-stage builder/runtime .so split must handle cold, warm, and partial-cache states without leaking temp files."""
    tok = _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], nfc=True)
    raw_json = tok.to_str().encode("utf-8")
    docs = ["hello world 123", "caf\u0065\u0301 test", "split builder runtime parity"]
    expected = [tok.encode(d, add_special_tokens=False).ids for d in docs]

    def _run_case(case_dir, *, pre_delete: str | None = None) -> None:
        case_dir.mkdir(exist_ok=True)
        with monkeypatch.context() as mp:
            mp.setattr(bpe_encoder_mod.tempfile, "gettempdir", lambda: str(case_dir))
            mp.setattr(bpe_encoder_mod, "_native_lib", None)
            mp.setattr(bpe_encoder_mod, "_native_libs", {})
            if pre_delete is not None:
                for p in list(case_dir.glob(f"*-{pre_delete}-*.so")):
                    p.unlink()
            built = build_native_bpe_encoder_from_json(raw_json, num_threads=2)
            assert built is not None
            enc, _meta = built
            try:
                table, kept = enc.encode_column_batches_mt(
                    pa.array(docs, type=pa.string()),
                    tok,
                    batch_size=2,
                    eos_id=None,
                    append_eos=False,
                    truncate=False,
                    max_length=128,
                    packing_strategy=None,
                    include_attention_mask=False,
                    num_threads=2,
                )
                assert kept == len(docs)
                assert table["input_ids"].to_pylist() == expected
            finally:
                enc.close()
        leftovers = [p.name for p in case_dir.iterdir() if p.name.endswith((".o", ".tmp.so"))]
        assert leftovers == [], f"Leaked temporary build files: {leftovers}"
        builder_sos = list(case_dir.glob("*-b-*.so"))
        runtime_sos = list(case_dir.glob("*-r-*.so"))
        assert len(builder_sos) == 1 and len(runtime_sos) == 1

    shared_dir = tmp_path / "split_cache"
    _run_case(shared_dir)  # Cold: both missing
    _run_case(shared_dir)  # Warm: both present
    _run_case(shared_dir, pre_delete="r")  # Partial: builder present, runtime missing
    _run_case(shared_dir, pre_delete="b")  # Partial: runtime present, builder missing


def test_split_builder_runtime_so_specialized_families_and_failure_eviction(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Specialized family splits (0, qwen3 no-NFC, o200k, tekken, sp) must match Rust; runtime failure must not poison cache."""
    cases = [
        ("family0", _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], nfc=True), True),
        ("qwen3_no_nfc", _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], nfc=False), False),
        ("o200k", _build_real_bpe_backend(_REGEX_BY_NAME["o200k"], nfc=False), False),
        ("tekken", _build_real_bpe_backend(_REGEX_BY_NAME["tekken"], nfc=False), False),
        ("sp", _build_sentencepiece_bpe_backend(), False),
    ]
    docs = ["hello world 123", "Test, punctuation! 42", "split family check"]

    for name, tok, use_full_family0 in cases:
        case_dir = tmp_path / name
        case_dir.mkdir()
        raw_json = tok.to_str().encode("utf-8")
        expected = [tok.encode(d, add_special_tokens=False).ids for d in docs]
        with monkeypatch.context() as mp:
            mp.setattr(bpe_encoder_mod.tempfile, "gettempdir", lambda d=case_dir: str(d))
            mp.setattr(bpe_encoder_mod, "_native_lib", None)
            mp.setattr(bpe_encoder_mod, "_native_libs", {})
            if use_full_family0:
                enc = build_native_bpe_encoder(tok, num_threads=2)
                assert enc is not None, f"Failed split build for {name}"
            else:
                built = build_native_bpe_encoder_from_json(raw_json, num_threads=2)
                assert built is not None, f"Failed split build for {name}"
                enc, _meta = built
            try:
                table, kept = enc.encode_column_batches_mt(
                    pa.array(docs, type=pa.string()),
                    tok,
                    batch_size=2,
                    eos_id=None,
                    append_eos=False,
                    truncate=False,
                    max_length=128,
                    packing_strategy=None,
                    include_attention_mask=False,
                    num_threads=2,
                )
                assert kept == len(docs)
                assert table["input_ids"].to_pylist() == expected
            finally:
                enc.close()
        assert [p.name for p in case_dir.iterdir() if p.name.endswith((".o", ".tmp.so"))] == []

    # Runtime link failure must evict the failed handle so subsequent builds cleanly return None instead of poisoning.
    fail_dir = tmp_path / "runtime_fail"
    fail_dir.mkdir()
    tok = _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], nfc=False)
    raw_json = tok.to_str().encode("utf-8")
    real_link = bpe_encoder_mod._link_and_load_so

    def _fail_runtime_link(compiler, obj_paths, so_path, tmp_so, configure_fn, label):
        if "runtime" in label:
            return None, False, "simulated runtime link failure"
        return real_link(compiler, obj_paths, so_path, tmp_so, configure_fn, label)

    with monkeypatch.context() as mp:
        mp.setattr(bpe_encoder_mod.tempfile, "gettempdir", lambda: str(fail_dir))
        mp.setattr(bpe_encoder_mod, "_native_lib", None)
        mp.setattr(bpe_encoder_mod, "_native_libs", {})
        mp.setattr(bpe_encoder_mod, "_link_and_load_so", _fail_runtime_link)
        built = build_native_bpe_encoder_from_json(raw_json, num_threads=2)
        assert built is not None
        enc, _meta = built
        try:
            with pytest.raises(RuntimeError, match="simulated runtime link failure"):
                with enc.worker_cache():
                    pass
        finally:
            enc.close()
        # Failed handle was evicted to False -> subsequent call cleanly falls back (returns None) without raising.
        assert build_native_bpe_encoder_from_json(raw_json, num_threads=2) is None
        assert bpe_encoder_mod._active_split_handles == set()

    # is_fork_worker_safe() must drain a live background runtime build started by warm_native_bpe_encoder().
    fork_dir = tmp_path / "fork_drain"
    fork_dir.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(bpe_encoder_mod.tempfile, "gettempdir", lambda: str(fork_dir))
        mp.setattr(bpe_encoder_mod, "_native_lib", None)
        mp.setattr(bpe_encoder_mod, "_native_libs", {})
        mp.setenv("TOKENIZERS_PARALLELISM", "false")
        bpe_encoder_mod.warm_native_bpe_encoder(family_key=1, has_nfc=False, wait_runtime=False)
        is_fork_worker_safe(2, 4096, 2048, tok)
        assert bpe_encoder_mod._active_split_handles == set()


@pytest.mark.parametrize("family", ["o200k", "tekken"])
@pytest.mark.parametrize("ignore_merges", [False, True])
def test_o200k_and_tekken_inline_chunks_and_block64_boundaries(family: str, ignore_merges: bool) -> None:
    """Exercise every inline chunk branch (digits, punct+word/punct/nl, space+punct/upper, bare upper, indent)
    across 64-byte block boundaries and UTF-8 transitions against the Rust backend."""
    tok = _build_real_bpe_backend(_REGEX_BY_NAME[family], ignore_merges=ignore_merges, nfc=False)
    enc = build_native_bpe_encoder(tok, num_threads=2)
    assert enc is not None
    atoms = [
        # O200K 1..3 ASCII digits vs Tekken 1-digit + multi-digit runs
        "1",
        "12",
        "123",
        "1234",
        "1234567",
        " 123",
        "+123",
        "007\n",
        # punct + lower+, punct + upper+ + lower*
        ".foo",
        ",bar",
        "(baz",
        '"hello',
        "$var",
        "/path",
        ".Foo",
        '"Hello',
        "(ABCdef",
        "!WORLD",
        "'s",
        "'re",
        "'T",
        # punct + punct+ + [\r\n/]* and punct + [\r\n]+
        "...\n",
        ":::\r\n",
        "---///",
        "!?\r",
        ");\n",
        ".\n",
        ",\r\n",
        ":\n\n",
        ";\r",
        "!/\n",
        # ' ' + punct+ + [\r\n]* and ' ' + upper+ + lower*
        " ...\n",
        " == ",
        " ->\r\n",
        " (\n",
        " ///",
        " Hello",
        " ABC",
        " PyTorch",
        " A",
        # bare upper+ + lower*
        "Hello",
        "ABC",
        "HTMLParser",
        "X",
        # multi-space indent \s+(?!\S) including >64B runs crossing BLOCK64 boundaries
        "  ",
        "    x",
        "        \n",
        "   \t  y",
        " " * 20 + "the",
        " " * 70 + "the",
        " " * 64 + "\n",
        " " * 65 + "ABCdef",
        # UTF-8 neighbors right after inline branches
        ".fooé",
        " ABC€",
        "123é",
        "   \u00a0x",
        "...\u00a0",
        "Hello🚀",
    ]
    # Place every atom at varying offsets around the 64-byte and 128-byte block boundaries.
    docs = list(atoms)
    for pad_len in (0, 1, 58, 59, 60, 61, 62, 63, 64, 65, 126, 127, 128):
        prefix = "a" * pad_len
        docs.extend(prefix + atom + " tail" for atom in atoms[:24])
    docs.append(" ".join(atoms) * 3)
    try:
        table, kept = enc.encode_column_batches_mt(
            pa.array(docs, type=pa.string()),
            tok,
            batch_size=32,
            eos_id=None,
            append_eos=False,
            truncate=False,
            max_length=4096,
            packing_strategy=None,
            include_attention_mask=False,
            num_threads=2,
        )
        assert kept == len(docs)
        got = table["input_ids"].to_pylist()
        for doc, actual in zip(docs, got, strict=True):
            expected = tok.encode(doc, add_special_tokens=False).ids
            assert actual == expected, f"Mismatch on family={family} ignore_merges={ignore_merges} doc={doc!r}"
    finally:
        enc.close()


@pytest.mark.parametrize("seq_length", [1, 64, 65, 512, 4096, 4097])
@pytest.mark.parametrize("split_overflow", [True, False])
def test_c_bfd_bitset_matches_trl_segment_tree_boundaries(seq_length: int, split_overflow: bool) -> None:
    """Verify the 520-byte 2-level bitset BFD (seq_length <= 4096) and segment tree (> 4096) match TRL bit-for-bit."""
    rng = random.Random(1000 + seq_length + (1 if split_overflow else 0))
    # Mix boundary lengths (1, 63, 64, 65, seq_length-1, seq_length, >seq_length) to exercise word-0 and word-63 masks.
    special = [1, 2, 63, 64, 65, max(1, seq_length - 64), max(1, seq_length - 1), seq_length, seq_length + 7]
    lengths = [length for length in special if length > 0]
    lengths.extend(rng.randint(1, min(seq_length + 32, seq_length * 2)) for _ in range(96))
    rows = [list(range(i * 1000, i * 1000 + length)) for i, length in enumerate(lengths)]

    arr = pa.array(rows, type=pa.list_(pa.int32()))
    overflow = "split" if split_overflow else "truncate"
    expected = _pack_bfd(pa.Table.from_arrays([arr], names=["input_ids"]), seq_length, overflow)
    got = pack_bfd_list_array(arr, seq_length, split_overflow=split_overflow)
    assert got is not None
    assert got["input_ids"].to_pylist() == expected["input_ids"].to_pylist(), (
        f"BFD mismatch at seq_length={seq_length} split_overflow={split_overflow}"
    )


@pytest.mark.parametrize("family", ["qwen3", "llama3", "o200k", "tekken"])
def test_c_bpe_shared_fast_multithread_parity_without_direct_vocab(family: str) -> None:
    """Verify ignore_merges=False (direct_vocab skipped, lock-free L3 shared_fast enabled) matches HF under MT."""
    tok = _build_real_bpe_backend(_REGEX_BY_NAME[family], ignore_merges=False, nfc=(family == "qwen3"))
    enc = build_native_bpe_encoder(tok, num_threads=8)
    assert enc is not None
    words = [
        "the",
        "and",
        "function",
        "return",
        "hello",
        "world",
        "import",
        "class",
        "123",
        "4567",
        "2026",
        "  ",
        "\n\n",
        "foo_bar",
        "café",
        "naïve",
        "🚀",
        "a",
        "ab",
        "abc",
        "abcd",
        "abcde",
        "abcdef",
        "abcdefg",
        "abcdefgh",
        "abcdefghi",
    ]
    rng = random.Random(2026)
    docs = [" ".join(rng.choices(words, k=rng.randint(8, 32))) for _ in range(128)]
    try:
        table, kept = enc.encode_column_batches_mt(
            pa.array(docs, type=pa.string()),
            tok,
            batch_size=16,
            eos_id=None,
            append_eos=False,
            truncate=False,
            max_length=4096,
            packing_strategy=None,
            include_attention_mask=False,
            num_threads=8,
        )
        assert kept == len(docs)
        got = table["input_ids"].to_pylist()
        for doc, actual in zip(docs, got, strict=True):
            assert actual == tok.encode(doc, add_special_tokens=False).ids
    finally:
        enc.close()


@pytest.mark.parametrize("compression", ["SNAPPY", "NONE"])
@pytest.mark.parametrize("use_dict", [False, True])
def test_streaming_parquet_unpacked_and_packed_ipc_parity(tmp_path, compression: str, use_dict: bool) -> None:
    """Zero-materialization Parquet streaming matches materialized Arrow bit-for-bit (unpacked & packed IPC)."""
    backend = _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], ignore_merges=False, nfc=True)
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>")
    rng = random.Random(1337)
    vocab_words = ["the", "quick", "brown", "fox", "testing", "cafe\u0301", "a", "abc", "12345", "🚀", "<|im_start|>"]
    docs = [f"doc {i}: " + " ".join(rng.choices(vocab_words, k=rng.randint(4, 24))) for i in range(250)]

    pq_path = tmp_path / f"sample_{compression}_{int(use_dict)}.parquet"
    pq.write_table(
        pa.table({"id": [str(i) for i in range(len(docs))], "text": docs}),
        pq_path,
        compression=compression,
        use_dictionary=use_dict,
        data_page_size=2048,
        row_group_size=100,
    )

    # 1. Unpacked streaming (tokenization-cpu16 path) must NOT materialize LazyParquetTable.
    ds_lazy = load_dataset_from_source(str(pq_path))["train"]
    assert isinstance(ds_lazy._data, LazyParquetTable)
    cfg_unpacked = PreprocessingConfig(
        model_name_or_path="dummy",
        mode="text",
        text_field="text",
        max_length=128,
        append_eos=True,
        pack_sequences=False,
        num_proc=4,
    )
    got_unpacked = tokenize_text_dataset(ds_lazy, tok, cfg_unpacked, "train")
    assert not ds_lazy._data.is_materialized

    ds_mat = Dataset(InMemoryTable(pq.read_table(str(pq_path))))
    ref_unpacked = tokenize_text_dataset(ds_mat, tok, cfg_unpacked, "train")
    assert got_unpacked["input_ids"] == ref_unpacked["input_ids"]
    assert got_unpacked["attention_mask"] == ref_unpacked["attention_mask"]

    # 2. Packed IPC streaming (data-processing-cpu16 path) must NOT materialize LazyParquetTable.
    ds_lazy_pack = load_dataset_from_source(str(pq_path), columns=["text"])["train"]
    assert isinstance(ds_lazy_pack._data, LazyParquetTable)
    cfg_packed = PreprocessingConfig(
        model_name_or_path="dummy",
        mode="text",
        text_field="text",
        max_length=64,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=4,
    )
    ipc_dir = tmp_path / f"ipc_{compression}_{int(use_dict)}"
    ipc_res = tokenize_and_pack_text_to_ipc(ds_lazy_pack, tok, cfg_packed, "train", str(ipc_dir))
    assert ipc_res is not None
    assert not ds_lazy_pack._data.is_materialized
    got_packed = load_from_disk(str(ipc_dir))
    ref_packed = tokenize_and_pack_text_dataset(ds_mat, tok, cfg_packed, "train")
    assert got_packed["input_ids"] == ref_packed["input_ids"]
    assert got_packed["seq_lengths"] == ref_packed["seq_lengths"]


def test_streaming_parquet_handles_nulls_and_empty_strings(tmp_path) -> None:
    """Unpacked streaming skips nulls/empties inline; packed IPC cleanly falls back to preserve PACK_BATCH_ROWS."""
    backend = _build_real_bpe_backend(_REGEX_BY_NAME["qwen3"], ignore_merges=False, nfc=False)
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>")
    docs: list[str | None] = [
        None if i % 17 == 0 else ("" if i % 11 == 0 else f"row {i}: the quick brown fox {i * 3}") for i in range(180)
    ]
    pq_path = tmp_path / "nulls_empty.parquet"
    pq.write_table(
        pa.table({"text": pa.array(docs, type=pa.string())}),
        pq_path,
        compression="SNAPPY",
        data_page_size=1024,
        row_group_size=60,
    )
    ds_mat = Dataset(InMemoryTable(pq.read_table(str(pq_path))))

    # Unpacked: skips nulls & empties inline WITHOUT materializing!
    ds_lazy = load_dataset_from_source(str(pq_path))["train"]
    cfg_unpacked = PreprocessingConfig(
        model_name_or_path="dummy",
        mode="text",
        text_field="text",
        max_length=64,
        append_eos=True,
        pack_sequences=False,
        num_proc=4,
    )
    got_unpacked = tokenize_text_dataset(ds_lazy, tok, cfg_unpacked, "train")
    assert not ds_lazy._data.is_materialized
    ref_unpacked = tokenize_text_dataset(ds_mat, tok, cfg_unpacked, "train")
    assert got_unpacked["input_ids"] == ref_unpacked["input_ids"]

    # Packed IPC with empty-string-only file (null_count == 0 in Parquet stats, triggers C99 BPE_PQ_ERR_HAS_EMPTY).
    docs_empty_only = ["" if i % 13 == 0 else f"row {i}: the quick brown fox" for i in range(180)]
    pq_empty_path = tmp_path / "empty_only.parquet"
    pq.write_table(
        pa.table({"text": pa.array(docs_empty_only, type=pa.string())}),
        pq_empty_path,
        compression="SNAPPY",
        data_page_size=1024,
    )
    ds_lazy_empty = load_dataset_from_source(str(pq_empty_path))["train"]
    cfg_packed = PreprocessingConfig(
        model_name_or_path="dummy",
        mode="text",
        text_field="text",
        max_length=64,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=4,
    )
    ipc_dir = tmp_path / "ipc_empty_fallback"
    ipc_res = tokenize_and_pack_text_to_ipc(ds_lazy_empty, tok, cfg_packed, "train", str(ipc_dir))
    assert ipc_res is not None
    assert ds_lazy_empty._data.is_materialized
    got_packed = load_from_disk(str(ipc_dir))
    ds_mat_empty = Dataset(InMemoryTable(pq.read_table(str(pq_empty_path))))
    ref_packed = tokenize_and_pack_text_dataset(ds_mat_empty, tok, cfg_packed, "train")
    assert got_packed["input_ids"] == ref_packed["input_ids"]
    assert got_packed["seq_lengths"] == ref_packed["seq_lengths"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
