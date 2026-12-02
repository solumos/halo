"""Zero-copy C99 UTF-8 ByteLevel-BPE encoder over PyArrow string arrays with exact Rust fallback."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

logger = logging.getLogger(__name__)

_C_SOURCE_PATH = Path(__file__).with_name("bpe_encoder.c")

# Regex mode codes (must stay aligned with BPE_REGEX_* defines in bpe_encoder.c).
_REGEX_QWEN3 = 1
_REGEX_LLAMA3 = 2
_REGEX_O200K = 3
_REGEX_TEKKEN = 4

_SUPPORTED_REGEX_MODES: dict[str, int] = {
    # Qwen2 / Qwen3 / Qwen3.5
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): _REGEX_QWEN3,
    # Llama-3 / cl100k_base
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): _REGEX_LLAMA3,
    # OpenAI o200k_base (GPT-OSS 20B, Inkling-2)
    (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): _REGEX_O200K,
    # Tekken (Mistral Small 4, Nemotron 3.5 Lightning)
    (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
        r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): _REGEX_TEKKEN,
}

_FALLBACK_BATCH_SIZE = 256
_EMPTY_IDS_ARRAY = pa.array([], type=pa.list_(pa.int32()))

# Lazily compiled ctypes handle for bpe_encoder.c (False means compilation unavailable).
_native_lib: ctypes.CDLL | None | bool = None
_native_lib_lock = threading.Lock()


class _BpeChunkResult(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.POINTER(ctypes.c_int32)),
        ("doc_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("num_ids", ctypes.c_int64),
        ("num_docs", ctypes.c_int32),
        ("out_docs", ctypes.c_int32),
        ("fb_doc_idx", ctypes.POINTER(ctypes.c_int32)),
        ("fb_insert_pos", ctypes.POINTER(ctypes.c_int32)),
        ("fb_byte_start", ctypes.POINTER(ctypes.c_int64)),
        ("fb_byte_end", ctypes.POINTER(ctypes.c_int64)),
        ("num_fallbacks", ctypes.c_int32),
        ("error_code", ctypes.c_int32),
    ]


class _BpePackedResult(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.POINTER(ctypes.c_int32)),
        ("offsets", ctypes.POINTER(ctypes.c_int32)),
        ("seq_lengths", ctypes.POINTER(ctypes.c_int32)),
        ("seq_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("num_ids", ctypes.c_int64),
        ("num_frags", ctypes.c_int32),
        ("num_bins", ctypes.c_int32),
    ]


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_sz_p = ctypes.POINTER(ctypes.c_size_t)

    lib.bpe_locate_model_fields.argtypes = [ctypes.c_void_p, ctypes.c_size_t, c_sz_p, c_sz_p, c_sz_p, c_sz_p]
    lib.bpe_locate_model_fields.restype = ctypes.c_int

    lib.bpe_model_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        c_i32_p,
        ctypes.c_int32,
    ]
    lib.bpe_model_create.restype = ctypes.c_void_p

    lib.bpe_model_free.argtypes = [ctypes.c_void_p]
    lib.bpe_model_free.restype = None

    lib.bpe_cache_create.argtypes = []
    lib.bpe_cache_create.restype = ctypes.c_void_p

    lib.bpe_cache_free.argtypes = [ctypes.c_void_p]
    lib.bpe_cache_free.restype = None

    lib.bpe_encode_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bpe_encode_chunk.restype = ctypes.POINTER(_BpeChunkResult)

    lib.bpe_chunk_result_free.argtypes = [ctypes.POINTER(_BpeChunkResult)]
    lib.bpe_chunk_result_free.restype = None

    lib.bpe_copy_result.argtypes = [ctypes.POINTER(_BpeChunkResult), c_i32_p, c_i32_p]
    lib.bpe_copy_result.restype = None

    lib.bpe_splice_fallbacks.argtypes = [
        ctypes.POINTER(_BpeChunkResult),
        c_i32_p,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
        c_i32_p,
        c_i64_p,
    ]
    lib.bpe_splice_fallbacks.restype = ctypes.c_int32

    lib.bpe_pack_bfd.argtypes = [
        c_i32_p,
        c_i32_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bpe_pack_bfd.restype = ctypes.POINTER(_BpePackedResult)

    lib.bpe_packed_result_free.argtypes = [ctypes.POINTER(_BpePackedResult)]
    lib.bpe_packed_result_free.restype = None

    lib.bpe_copy_packed_result.argtypes = [
        ctypes.POINTER(_BpePackedResult),
        c_i32_p,
        c_i32_p,
        c_i32_p,
        c_i32_p,
    ]
    lib.bpe_copy_packed_result.restype = None


def _load_native_library() -> ctypes.CDLL | None:
    """Compile and load ``bpe_encoder.c`` once per process; returns ``None`` if no C compiler is available."""
    global _native_lib
    if _native_lib is False:
        return None
    if isinstance(_native_lib, ctypes.CDLL):
        return _native_lib

    with _native_lib_lock:
        if _native_lib is False:
            return None
        if isinstance(_native_lib, ctypes.CDLL):
            return _native_lib

        compiler = shutil.which("gcc") or shutil.which("cc")
        if compiler is None or not _C_SOURCE_PATH.is_file():
            _native_lib = False
            return None

        source_bytes = _C_SOURCE_PATH.read_bytes()
        digest = hashlib.sha256(source_bytes).hexdigest()[:16]
        so_name = f"halo-bpe-encoder-{digest}-{platform.machine()}.so"
        so_path = os.path.join(tempfile.gettempdir(), so_name)

        if not os.path.isfile(so_path):
            tmp_path = f"{so_path}.{os.getpid()}.tmp.so"
            # -O1 compiles ~2.6x faster than -O3 on cold runs while keeping table-driven BPE encoding near peak speed.
            cmd = [compiler, "-std=c99", "-O1", "-pipe", "-shared", "-fPIC", str(_C_SOURCE_PATH), "-o", tmp_path]
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                logger.debug("Skipping native BPE encoder (compiler failed: %s)", result.stderr.strip())
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)
                _native_lib = False
                return None
            try:
                os.replace(tmp_path, so_path)
            except OSError:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)
                if not os.path.isfile(so_path):
                    _native_lib = False
                    return None

        try:
            lib = ctypes.CDLL(so_path)
            _configure_signatures(lib)
        except OSError as exc:
            logger.debug("Skipping native BPE encoder (CDLL load failed: %s)", exc)
            _native_lib = False
            return None

        _native_lib = lib
        return lib


def warm_native_bpe_encoder() -> None:
    """Precompile the native C99 BPE shared library so later tokenization pays zero compile latency."""
    _load_native_library()


def _detect_spec(meta: dict[str, Any]) -> tuple[int, bool, list[bytes]] | None:
    """Return ``(regex_mode, ignore_merges, added_token_bytes)`` if ``meta`` matches a supported ByteLevel BPE."""
    normalizer = meta.get("normalizer")
    if normalizer is not None and normalizer != {"type": "NFC"}:
        return None

    pre = meta.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        return None
    parts = pre.get("pretokenizers")
    if not isinstance(parts, list) or len(parts) != 2:
        return None
    split_pre, byte_pre = parts
    if (
        not isinstance(split_pre, dict)
        or split_pre.get("type") != "Split"
        or split_pre.get("behavior") != "Isolated"
        or split_pre.get("invert") is not False
    ):
        return None
    pattern = split_pre.get("pattern")
    if not isinstance(pattern, dict) or "Regex" not in pattern:
        return None
    regex_mode = _SUPPORTED_REGEX_MODES.get(pattern["Regex"])
    if regex_mode is None:
        return None
    if (
        not isinstance(byte_pre, dict)
        or byte_pre.get("type") != "ByteLevel"
        or byte_pre.get("add_prefix_space") is not False
        or byte_pre.get("use_regex") is not False
    ):
        return None

    post = meta.get("post_processor")
    if post is not None and (
        not isinstance(post, dict) or post.get("type") not in ("ByteLevel", "TemplateProcessing")
    ):
        return None

    model = meta.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return None
    if model.get("dropout") is not None:
        return None
    if model.get("byte_fallback") or model.get("fuse_unk"):
        return None
    if model.get("continuing_subword_prefix") not in (None, ""):
        return None
    if model.get("end_of_word_suffix") not in (None, ""):
        return None
    ignore_merges = bool(model.get("ignore_merges", False))

    added_bytes: list[bytes] = []
    for entry in meta.get("added_tokens") or ():
        content = entry.get("content") if isinstance(entry, dict) else None
        if not isinstance(content, str) or not content:
            return None
        added_bytes.append(content.encode("utf-8"))

    return regex_mode, ignore_merges, added_bytes


def _strip_large_fields(raw_json: bytes, v0: int, v1: int, m0: int, m1: int) -> bytes:
    """Replace ``vocab`` and ``merges`` byte spans with empty JSON containers so metadata parses in <1 ms."""
    spans = sorted(((v0, v1, b"{}"), (m0, m1, b"[]")), key=lambda item: item[0])
    (a0, a1, rep_a), (b0, b1, rep_b) = spans
    if a1 > b0:
        raise ValueError("Overlapping vocab and merges spans in tokenizer JSON.")
    return raw_json[:a0] + rep_a + raw_json[a1:b0] + rep_b + raw_json[b1:]


def _encode_fallbacks(backend: Any, fallback_texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Batch-encode tiny fallback spans with the Rust backend and return flat ``(ids, offsets)`` int32 arrays."""
    encode_fn = getattr(backend, "encode_batch_fast", backend.encode_batch)
    all_ids: list[int] = []
    offsets = np.empty(len(fallback_texts) + 1, dtype=np.int32)
    offsets[0] = 0
    cursor = 0
    for start in range(0, len(fallback_texts), _FALLBACK_BATCH_SIZE):
        batch = fallback_texts[start : start + _FALLBACK_BATCH_SIZE]
        for encoding in encode_fn(batch, add_special_tokens=False):
            ids = encoding.ids
            all_ids.extend(ids)
            cursor += 1
            offsets[cursor] = len(all_ids)
    return np.asarray(all_ids, dtype=np.int32), offsets


class NativeBpeEncoder:
    """COW-fork-safe wrapper around the compiled C99 ByteLevel-BPE tables for one fast tokenizer."""

    def __init__(self, lib: ctypes.CDLL, model_ptr: int) -> None:
        self._lib = lib
        self._model_ptr = model_ptr
        self._owner_pid = os.getpid()

    def close(self) -> None:
        if self._model_ptr and os.getpid() == self._owner_pid:
            self._lib.bpe_model_free(self._model_ptr)
            self._model_ptr = 0

    def __del__(self) -> None:
        self.close()

    @contextlib.contextmanager
    def worker_cache(self):
        """Allocate a per-worker open-addressed word cache and free it on exit."""
        cache_ptr = self._lib.bpe_cache_create()
        if not cache_ptr:
            raise MemoryError("Failed to allocate native BPE worker cache.")
        try:
            yield cache_ptr
        finally:
            self._lib.bpe_cache_free(cache_ptr)

    def encode_arrow_array(
        self,
        array: pa.Array,
        backend: Any,
        cache_ptr: int | None,
        *,
        eos_id: int | None,
        append_eos: bool,
        truncate: bool,
        max_length: int,
    ) -> pa.ListArray:
        """Encode one contiguous Arrow string array into a ``list<int32>`` array, bit-exact with ``backend``."""
        num_docs = len(array)
        if num_docs == 0:
            return _EMPTY_IDS_ARRAY
        if array.null_count != 0:
            raise ValueError("NativeBpeEncoder requires a null-free Arrow string array.")

        is_large = pa.types.is_large_string(array.type)
        if not is_large and not pa.types.is_string(array.type):
            raise TypeError(f"Expected Arrow string or large_string array, got {array.type}.")

        buffers = array.buffers()
        offsets_buf = buffers[1]
        data_buf = buffers[2]
        offsets_ptr = offsets_buf.address
        data_ptr = data_buf.address if data_buf is not None and data_buf.size > 0 else 0

        add_eos = append_eos and eos_id is not None
        c_eos_id = int(eos_id) if add_eos else -1
        c_cap = (max_length - 1 if add_eos else max_length) if truncate else -1

        res_ptr = self._lib.bpe_encode_chunk(
            self._model_ptr,
            cache_ptr or 0,
            data_ptr,
            offsets_ptr,
            1 if is_large else 0,
            int(array.offset),
            num_docs,
            c_eos_id,
            c_cap,
        )
        if not res_ptr:
            raise MemoryError("Native BPE chunk encoding failed.")

        try:
            res = res_ptr.contents
            num_fallbacks = int(res.num_fallbacks)
            if num_fallbacks == 0:
                out_docs = int(res.out_docs)
                num_ids = int(res.num_ids)
                if out_docs == 0:
                    return _EMPTY_IDS_ARRAY
                out_ids = np.empty(num_ids, dtype=np.int32)
                out_offsets = np.empty(out_docs + 1, dtype=np.int32)
                self._lib.bpe_copy_result(
                    res_ptr,
                    out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
                return pa.ListArray.from_arrays(pa.array(out_offsets), pa.array(out_ids))

            data_view = memoryview(data_buf)
            starts = np.ctypeslib.as_array(res.fb_byte_start, shape=(num_fallbacks,))
            ends = np.ctypeslib.as_array(res.fb_byte_end, shape=(num_fallbacks,))
            fallback_texts = [
                bytes(data_view[int(s) : int(e)]).decode("utf-8") for s, e in zip(starts, ends, strict=True)
            ]
            fb_ids, fb_offsets = _encode_fallbacks(backend, fallback_texts)

            max_out_ids = int(res.num_ids) + len(fb_ids) + (num_docs if add_eos else 0)
            out_ids = np.empty(max(1, max_out_ids), dtype=np.int32)
            out_offsets = np.empty(num_docs + 1, dtype=np.int32)
            final_num_ids = ctypes.c_int64(0)
            out_docs = int(
                self._lib.bpe_splice_fallbacks(
                    res_ptr,
                    fb_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    fb_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    c_eos_id,
                    c_cap,
                    out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.byref(final_num_ids),
                )
            )
            if out_docs == 0:
                return _EMPTY_IDS_ARRAY
            return pa.ListArray.from_arrays(
                pa.array(out_offsets[: out_docs + 1]),
                pa.array(out_ids[: int(final_num_ids.value)]),
            )
        finally:
            self._lib.bpe_chunk_result_free(res_ptr)

    def encode_arrow_column(
        self,
        column: pa.ChunkedArray | pa.Array,
        backend: Any,
        cache_ptr: int | None,
        *,
        eos_id: int | None,
        append_eos: bool,
        truncate: bool,
        max_length: int,
    ) -> pa.ListArray:
        """Encode a contiguous or chunked Arrow string column into one ``list<int32>`` array."""
        if isinstance(column, pa.Array):
            return self.encode_arrow_array(
                column,
                backend,
                cache_ptr,
                eos_id=eos_id,
                append_eos=append_eos,
                truncate=truncate,
                max_length=max_length,
            )
        encoded_chunks = [
            arr
            for chunk in column.chunks
            if len(chunk) > 0
            and len(
                arr := self.encode_arrow_array(
                    chunk,
                    backend,
                    cache_ptr,
                    eos_id=eos_id,
                    append_eos=append_eos,
                    truncate=truncate,
                    max_length=max_length,
                )
            )
            > 0
        ]
        if not encoded_chunks:
            return _EMPTY_IDS_ARRAY
        if len(encoded_chunks) == 1:
            return encoded_chunks[0]
        return pa.concat_arrays(encoded_chunks)


def pack_bfd_list_array(
    ids_array: pa.ListArray, seq_length: int, *, split_overflow: bool = False
) -> pa.Table | None:
    """Pack one ``list<int32>`` Arrow array via C99 BFD matching ``trl.data_utils._pack_bfd`` bit-for-bit."""
    if seq_length <= 0 or not isinstance(ids_array, pa.ListArray):
        return None
    if ids_array.null_count != 0 or ids_array.type.value_type != pa.int32():
        return None
    values = ids_array.values
    if values.null_count != 0:
        return None
    lib = _load_native_library()
    if lib is None:
        return None

    num_rows = len(ids_array)
    if num_rows == 0:
        return pa.Table.from_arrays([_EMPTY_IDS_ARRAY, _EMPTY_IDS_ARRAY], names=["input_ids", "seq_lengths"])

    offsets_buf = ids_array.offsets.buffers()[1]
    values_buf = values.buffers()[1]
    offsets_ptr = ctypes.cast(offsets_buf.address, ctypes.POINTER(ctypes.c_int32))
    values_addr = values_buf.address + int(values.offset) * 4 if values_buf is not None and values_buf.size > 0 else 0
    values_ptr = ctypes.cast(values_addr, ctypes.POINTER(ctypes.c_int32)) if values_addr else None

    res_ptr = lib.bpe_pack_bfd(
        values_ptr,
        offsets_ptr,
        int(ids_array.offset),
        num_rows,
        int(seq_length),
        1 if split_overflow else 0,
    )
    if not res_ptr:
        return None
    try:
        res = res_ptr.contents
        num_bins = int(res.num_bins)
        num_frags = int(res.num_frags)
        num_ids = int(res.num_ids)
        if num_bins == 0:
            return pa.Table.from_arrays([_EMPTY_IDS_ARRAY, _EMPTY_IDS_ARRAY], names=["input_ids", "seq_lengths"])
        out_ids = np.empty(num_ids, dtype=np.int32)
        out_offsets = np.empty(num_bins + 1, dtype=np.int32)
        out_seq_lengths = np.empty(num_frags, dtype=np.int32)
        out_seq_offsets = np.empty(num_bins + 1, dtype=np.int32)
        lib.bpe_copy_packed_result(
            res_ptr,
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_seq_lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_seq_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        packed_ids = pa.ListArray.from_arrays(pa.array(out_offsets), pa.array(out_ids))
        packed_lens = pa.ListArray.from_arrays(pa.array(out_seq_offsets), pa.array(out_seq_lengths))
        return pa.Table.from_arrays([packed_ids, packed_lens], names=["input_ids", "seq_lengths"])
    finally:
        lib.bpe_packed_result_free(res_ptr)


def build_native_bpe_encoder(backend: Any) -> NativeBpeEncoder | None:
    """Build a :class:`NativeBpeEncoder` for ``backend`` when structurally supported, else ``None``."""
    if backend is None:
        return None

    if _native_lib is None:
        # Overlap first-time C compilation with Rust backend JSON serialization on cold launches.
        with ThreadPoolExecutor(max_workers=2) as pool:
            lib_future = pool.submit(_load_native_library)
            try:
                raw_json = backend.to_str().encode("utf-8")
            except Exception:
                return None
            lib = lib_future.result()
        if lib is None:
            return None
    else:
        lib = _load_native_library()
        if lib is None:
            return None
        try:
            raw_json = backend.to_str().encode("utf-8")
        except Exception:
            return None

    raw_arr = np.frombuffer(raw_json, dtype=np.uint8)
    base_addr = int(raw_arr.ctypes.data)

    v0, v1 = ctypes.c_size_t(0), ctypes.c_size_t(0)
    m0, m1 = ctypes.c_size_t(0), ctypes.c_size_t(0)
    rc = lib.bpe_locate_model_fields(
        base_addr,
        len(raw_json),
        ctypes.byref(v0),
        ctypes.byref(v1),
        ctypes.byref(m0),
        ctypes.byref(m1),
    )
    if rc != 0:
        return None

    try:
        meta = json.loads(_strip_large_fields(raw_json, v0.value, v1.value, m0.value, m1.value))
    except (ValueError, UnicodeDecodeError):
        return None

    spec = _detect_spec(meta)
    if spec is None:
        return None
    regex_mode, ignore_merges, added_bytes = spec

    added_offsets = np.empty(len(added_bytes) + 1, dtype=np.int32)
    added_offsets[0] = 0
    pos = 0
    for idx, token_bytes in enumerate(added_bytes):
        pos += len(token_bytes)
        added_offsets[idx + 1] = pos
    added_blob = b"".join(added_bytes)
    added_arr = np.frombuffer(added_blob, dtype=np.uint8)
    added_addr = int(added_arr.ctypes.data) if len(added_arr) > 0 else 0

    model_ptr = lib.bpe_model_create(
        base_addr + v0.value,
        v1.value - v0.value,
        base_addr + m0.value,
        m1.value - m0.value,
        regex_mode,
        1 if ignore_merges else 0,
        added_addr,
        added_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(added_bytes),
    )
    if not model_ptr:
        return None
    return NativeBpeEncoder(lib, int(model_ptr))
