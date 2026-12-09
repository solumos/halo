"""Zero-copy C99 UTF-8 ByteLevel-BPE encoder over PyArrow string arrays with exact Rust fallback."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import gc
import hashlib
import json
import logging
import mmap
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unicodedata
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer as RustTokenizer

from halo.data.sources.parquet_reader import ParquetChunkDesc, resolve_single_column_parquet_stream
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

_C_DIR = Path(__file__).parent
_C_SHARED_STACK_UNIT: tuple[str, str] = ("bpe_stack_merge.c", "-O2")
# Builder TUs link into a small builder .so first so bpe_model_create overlaps runtime encoder compiles.
_C_BUILDER_ONLY_UNITS: tuple[tuple[str, str], ...] = (
    ("bpe_direct.c", "-O1"),
    ("bpe_tables.c", "-O1"),
    ("bpe_merges.c", "-O1"),
    ("bpe_json.c", "-O1"),
    ("bpe_model.c", "-O0"),
)
# Heaviest TUs launch first so cold-compile stragglers finish before tokenizer load returns.
_C_RUNTIME_COMMON_UNITS: tuple[tuple[str, str], ...] = (
    ("../sources/parquet_snappy.c", "-O2"),
    ("bpe_parquet_stream.c", "-O1"),
    ("bpe_word.c", "-O1"),
    ("bpe_scan.c", "-O1"),
    ("bpe_doc.c", "-O1"),
    ("bpe_bfd_pack.c", "-O1"),
    ("../sources/parquet_decode.c", "-O1"),
    ("../sources/parquet_thrift.c", "-O1"),
    ("bpe_batches.c", "-O0"),
    ("bpe_pack.c", "-O0"),
)
_BUILDER_H_FILES: tuple[str, ...] = (
    "bpe_types.h",
    "bpe_tables.h",
)
_RUNTIME_H_FILES: tuple[str, ...] = (
    "bpe_types.h",
    "bpe_utf8.h",
    "bpe_bfd.h",
    "bpe_unicode_table.h",
    "bpe_nfc_table.h",
    "../sources/parquet_thrift.h",
    "../sources/parquet_pages.h",
)
_CHAT_PACK_UNITS: tuple[tuple[str, str], ...] = (("bpe_pack_chat.c", "-O1"), ("bpe_chat_render.c", "-O1"))
_CHAT_PACK_H_FILES: tuple[str, ...] = ("bpe_types.h", "bpe_bfd.h")
_IS_LINUX_X86 = platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")
_ARCH_FLAGS: tuple[str, ...] = ("-march=native",) if platform.machine() in ("x86_64", "AMD64") else ()
_LINUX_LINK_FLAGS: tuple[str, ...] = ("-Wl,-Bsymbolic",) if platform.system() == "Linux" else ()
_LINUX_X86_LD_FLAGS: tuple[str, ...] = ("-shared", "-s", "-Bsymbolic", "--hash-style=gnu", "--no-eh-frame-hdr")
_OPT_EXTRA_FLAGS: tuple[str, ...] = (
    (*_ARCH_FLAGS, "-fno-semantic-interposition") if platform.system() == "Linux" else _ARCH_FLAGS
)
_LINUX_LEAN_FLAGS: tuple[str, ...] = (
    ("-U_FORTIFY_SOURCE", "-D_FORTIFY_SOURCE=0", "-fno-stack-protector") if platform.system() == "Linux" else ()
)
_GCC_LINUX_LEAN_FLAGS: tuple[str, ...] = (
    ("-fno-stack-clash-protection", "-fcf-protection=none")
    if _IS_LINUX_X86
    else (("-fno-stack-clash-protection",) if platform.system() == "Linux" else ())
)

_BASE_COMPILE_FLAGS: tuple[str, ...] = (
    "-std=c99",
    "-fno-asynchronous-unwind-tables",
    "-fno-unwind-tables",
    "-fno-ident",
    "-pipe",
    "-pthread",
    "-fPIC",
    *_LINUX_LEAN_FLAGS,
)
_BPE_FLAG_SKIP_NFC = 1
_BPE_FLAG_SKIP_ADDED = 2
_BPE_FLAG_NO_INLINE_ADDED = 4
_BPE_FLAG_CHAT_PREENCODE = 8
_BPE_PQ_ERR_HAS_EMPTY = -10
_BPE_PQ_ERR_PARQUET = -11

_MUSE_TURN_DELIMS = (b"<|start|>", b"<|message|>", b"<|eot|>")
_MUSE_BOUNDARY_BAD_SUFFIXES = (
    b"<",
    b"<|",
    b"<|e",
    b"<|eo",
    b"<|eot",
    b"<|eot|",
    b"<|eot|>",
    b"<|s",
    b"<|st",
    b"<|sta",
    b"<|star",
    b"<|start",
    b"<|start|",
    b"<|start|>",
)
_NATIVE_GAP_BATCH_SIZE = 2048

# Regex mode codes (must stay aligned with BPE_REGEX_* defines in bpe_types.h).
_REGEX_QWEN3 = 1
_REGEX_LLAMA3 = 2
_REGEX_O200K = 3
_REGEX_TEKKEN = 4
_REGEX_SP_REPLACE_SPACE = 5

_C_FAMILY_UNITS: dict[int, tuple[tuple[str, str], ...]] = {
    0: (
        ("bpe_encode.c", "-O2"),
        ("bpe_encode_tekken.c", "-O2"),
        ("bpe_encode_qwen.c", "-O2"),
        ("bpe_encode_sp.c", "-O2"),
        ("bpe_dfa_slow.c", "-O1"),
    ),
    _REGEX_QWEN3: (("bpe_encode_qwen.c", "-O2"), ("bpe_dfa_slow.c", "-O1")),
    _REGEX_O200K: (("bpe_encode.c", "-O2"), ("bpe_dfa_slow.c", "-O1")),
    _REGEX_TEKKEN: (("bpe_encode_tekken.c", "-O2"), ("bpe_dfa_slow.c", "-O1")),
    _REGEX_SP_REPLACE_SPACE: (("bpe_encode_sp.c", "-O2"),),
}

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

_SUPPORTED_REGEX_BYTES: tuple[tuple[bytes, int], ...] = tuple(
    (json.dumps(pattern).encode("utf-8"), _REGEX_QWEN3 if mode == _REGEX_LLAMA3 else mode)
    for pattern, mode in _SUPPORTED_REGEX_MODES.items()
)

_FALLBACK_BATCH_SIZE = 256
_EMPTY_IDS_ARRAY = pa.array([], type=pa.list_(pa.int32()))
_UNSET = object()

# Lazily compiled native handles for the C99 BPE and chat-pack libraries (False means unavailable).
_native_lib: _SplitBpeLibs | ctypes.CDLL | None | bool = None
_native_libs: dict[tuple[int, bool, bool], _SplitBpeLibs | ctypes.CDLL | bool] = {}
_native_libs_inflight: dict[tuple[int, bool, bool], threading.Event] = {}
_active_split_handles: set[_SplitBpeLibs] = set()
_native_lib_lock = threading.Lock()
_active_split_lock = threading.Lock()
_native_chat_pack_lib: ctypes.CDLL | None | bool = None
_native_chat_pack_lock = threading.Lock()
_gc_pause_lock = threading.Lock()
_gc_pause_depth = 0
_gc_was_enabled = False


class _SplitBpeLibs:
    """Two-stage BPE library handle: ``builder`` is ready first while ``runtime`` links in parallel."""

    def __init__(self, builder: ctypes.CDLL, *, runtime: ctypes.CDLL | None = None) -> None:
        self.builder = builder
        self._runtime: ctypes.CDLL | None = runtime
        self._runtime_thread: threading.Thread | None = None
        self._runtime_error: str | None = None
        self._runtime_done: bool = runtime is not None
        self._lock = threading.Lock()
        self._halo_bpe_cap: tuple[int, bool] = (0, True)

    def has_failed(self) -> bool:
        return self._runtime_done and self._runtime is None

    def is_runtime_ready(self) -> bool:
        return self._runtime_done

    def attach_runtime_thread(self, thread: threading.Thread) -> None:
        with self._lock:
            self._runtime_thread = thread

    def finish_runtime(self, runtime: ctypes.CDLL | None, error: str | None) -> None:
        with self._lock:
            self._runtime = runtime
            self._runtime_error = error
            self._runtime_done = True

    def wait_runtime(self) -> ctypes.CDLL | None:
        """Join the background runtime compile/link thread (if any) and return the runtime CDLL or ``None``."""
        thread = self._runtime_thread
        if thread is not None and threading.current_thread() is not thread:
            thread.join()
            with self._lock:
                if self._runtime_thread is thread:
                    self._runtime_thread = None
        return self._runtime

    def runtime_error(self) -> str:
        return self._runtime_error or "native BPE runtime library failed to load"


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


class _BpeMultiPackedResult(ctypes.Structure):
    _fields_ = [
        ("num_cols", ctypes.c_int32),
        ("num_bins", ctypes.c_int32),
        ("num_frags", ctypes.c_int32),
        ("num_ids", ctypes.c_int64),
        ("col_data", ctypes.POINTER(ctypes.c_void_p)),
        ("offsets", ctypes.POINTER(ctypes.c_int32)),
        ("seq_lengths", ctypes.POINTER(ctypes.c_int32)),
        ("seq_offsets", ctypes.POINTER(ctypes.c_int32)),
    ]


class _BpeChatPackedResult(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.POINTER(ctypes.c_int32)),
        ("offsets", ctypes.POINTER(ctypes.c_int32)),
        ("seq_lengths", ctypes.POINTER(ctypes.c_int32)),
        ("seq_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("num_ids", ctypes.c_int64),
        ("num_frags", ctypes.c_int32),
        ("num_bins", ctypes.c_int32),
        ("kept_rows", ctypes.c_int32),
    ]


class _ArrowChunkDesc(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("is_large", ctypes.c_int32),
        ("arr_offset", ctypes.c_int64),
        ("num_rows", ctypes.c_int64),
        ("row_start", ctypes.c_int64),
    ]


class _BatchSlot(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("seq_lengths", ctypes.c_void_p),
        ("seq_offsets", ctypes.c_void_p),
        ("num_ids", ctypes.c_int64),
        ("num_rows", ctypes.c_int32),
        ("num_frags", ctypes.c_int32),
        ("kept_rows", ctypes.c_int32),
        ("pending_res", ctypes.c_void_p),
        ("fb_chunk_idx", ctypes.c_void_p),
        ("fb_global_start", ctypes.c_int32),
        ("ids_from_slab", ctypes.c_int32),
        ("ipc_state", ctypes.c_int32),
    ]


class _BpeIpcStreamConfig(ctypes.Structure):
    _fields_ = [
        ("schema_bytes", ctypes.c_void_p),
        ("schema_len", ctypes.c_int64),
        ("file_paths", ctypes.POINTER(ctypes.c_char_p)),
        ("num_files", ctypes.c_int32),
    ]


class _BpeBatchesResult(ctypes.Structure):
    _fields_ = [
        ("num_batches", ctypes.c_int32),
        ("pack_mode", ctypes.c_int32),
        ("eos_id", ctypes.c_int32),
        ("cap", ctypes.c_int32),
        ("seq_length", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("kept_rows", ctypes.c_int64),
        ("total_fallbacks", ctypes.c_int32),
        ("error_code", ctypes.c_int32),
        ("batches", ctypes.POINTER(_BatchSlot)),
        ("fb_chunk_idx", ctypes.POINTER(ctypes.c_int32)),
        ("fb_byte_start", ctypes.POINTER(ctypes.c_int64)),
        ("fb_byte_end", ctypes.POINTER(ctypes.c_int64)),
        ("id_slabs", ctypes.c_void_p),
        ("ipc_ctx", ctypes.c_void_p),
        ("fb_text_buf", ctypes.c_void_p),
        ("fb_text_bytes", ctypes.c_int64),
    ]


class _ChatArrowChunkDesc(ctypes.Structure):
    _fields_ = [
        ("list_offsets", ctypes.c_void_p),
        ("list_is_large", ctypes.c_int32),
        ("list_arr_offset", ctypes.c_int64),
        ("num_rows", ctypes.c_int64),
        ("role_offsets", ctypes.c_void_p),
        ("role_data", ctypes.c_void_p),
        ("role_validity", ctypes.c_void_p),
        ("role_is_large", ctypes.c_int32),
        ("role_arr_offset", ctypes.c_int64),
        ("content_offsets", ctypes.c_void_p),
        ("content_data", ctypes.c_void_p),
        ("content_validity", ctypes.c_void_p),
        ("content_is_large", ctypes.c_int32),
        ("content_arr_offset", ctypes.c_int64),
    ]


class _ChatRenderTemplateParams(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int32),
        ("add_generation_prompt", ctypes.c_int32),
        ("bos", ctypes.c_void_p),
        ("bos_len", ctypes.c_size_t),
        ("strip_bos", ctypes.c_void_p),
        ("strip_bos_len", ctypes.c_size_t),
        ("default_sys_block", ctypes.c_void_p),
        ("default_sys_block_len", ctypes.c_size_t),
        ("prefix_joined", ctypes.c_void_p),
        ("prefix_joined_len", ctypes.c_size_t),
        ("rs_line", ctypes.c_void_p),
        ("rs_line_len", ctypes.c_size_t),
        ("sys_meta", ctypes.c_void_p),
        ("sys_meta_len", ctypes.c_size_t),
        ("system_prompt", ctypes.c_void_p),
        ("system_prompt_len", ctypes.c_size_t),
    ]


class _ChatRenderOutChunk(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("flags", ctypes.c_void_p),
        ("num_rows", ctypes.c_int64),
        ("total_bytes", ctypes.c_int64),
    ]


class _ChatRenderResult(ctypes.Structure):
    _fields_ = [
        ("num_out_chunks", ctypes.c_int32),
        ("status", ctypes.c_int32),
        ("chunks", ctypes.POINTER(_ChatRenderOutChunk)),
    ]


class _ChatEncodeOutChunk(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("flags", ctypes.c_void_p),
        ("num_rows", ctypes.c_int64),
        ("total_ids", ctypes.c_int64),
        ("fb_local_row", ctypes.c_void_p),
        ("fb_text_offs", ctypes.c_void_p),
        ("fb_text_data", ctypes.c_void_p),
        ("fb_count", ctypes.c_int32),
        ("fb_text_bytes", ctypes.c_int64),
    ]


class _ChatEncodeResult(ctypes.Structure):
    _fields_ = [
        ("num_out_chunks", ctypes.c_int32),
        ("total_fallbacks", ctypes.c_int32),
        ("status", ctypes.c_int32),
        ("chunks", ctypes.POINTER(_ChatEncodeOutChunk)),
    ]


class _ChatRenderOwner:
    """Lifetime anchor freeing C chat-render output buffers when Arrow releases all references."""

    def __init__(self, lib: ctypes.CDLL, res_ptr: ctypes.POINTER(_ChatRenderResult)) -> None:
        self._lib = lib
        self._res_ptr = res_ptr

    def __del__(self) -> None:
        if self._res_ptr:
            self._lib.bpe_chat_render_result_free(self._res_ptr)
            self._res_ptr = None


class _ChatEncodeOwner:
    """Lifetime anchor freeing C fused chat-encode output buffers when NumPy/Arrow releases all references."""

    def __init__(self, lib: ctypes.CDLL, res_ptr: ctypes.POINTER(_ChatEncodeResult)) -> None:
        self._lib = lib
        self._res_ptr = res_ptr

    def __del__(self) -> None:
        if self._res_ptr:
            self._lib.bpe_chat_encode_result_free(self._res_ptr)
            self._res_ptr = None


class _MultiPackedOwner:
    """Lifetime anchor freeing C multi-column packed buffers when Arrow releases all references."""

    def __init__(self, lib: ctypes.CDLL, res_ptr: ctypes.POINTER(_BpeMultiPackedResult)) -> None:
        self._lib = lib
        self._res_ptr = res_ptr

    def __del__(self) -> None:
        if self._res_ptr:
            self._lib.bpe_multi_packed_result_free(self._res_ptr)
            self._res_ptr = None


class _ChatPackedOwner:
    """Lifetime anchor freeing C multi-chunk chat BFD buffers when Arrow releases all references."""

    def __init__(self, lib: ctypes.CDLL, res_ptr: ctypes.POINTER(_BpeChatPackedResult)) -> None:
        self._lib = lib
        self._res_ptr = res_ptr

    def __del__(self) -> None:
        if self._res_ptr:
            self._lib.bpe_chat_packed_result_free(self._res_ptr)
            self._res_ptr = None


class _BatchesResultOwner:
    """Lifetime anchor freeing C batch-runner output buffers when Arrow releases all references."""

    def __init__(self, lib: ctypes.CDLL, res_ptr: ctypes.POINTER(_BpeBatchesResult)) -> None:
        self._lib = lib
        self._res_ptr = res_ptr

    def __del__(self) -> None:
        if self._res_ptr:
            self._lib.bpe_batches_result_free(self._res_ptr)
            self._res_ptr = None


def _configure_builder_signatures(lib: ctypes.CDLL) -> None:
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_sz_p = ctypes.POINTER(ctypes.c_size_t)

    lib.bpe_locate_model_fields.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        c_sz_p,
        c_sz_p,
        c_sz_p,
        c_sz_p,
        ctypes.c_int,
    ]
    lib.bpe_locate_model_fields.restype = ctypes.c_int

    lib.bpe_model_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        c_i32_p,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bpe_model_create.restype = ctypes.c_void_p

    lib.bpe_model_vocab_size.argtypes = [ctypes.c_void_p]
    lib.bpe_model_vocab_size.restype = ctypes.c_int32

    lib.bpe_model_free.argtypes = [ctypes.c_void_p]
    lib.bpe_model_free.restype = None


def _configure_runtime_signatures(lib: ctypes.CDLL) -> None:
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)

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

    lib.bpe_encode_chunk_flags.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bpe_encode_chunk_flags.restype = ctypes.POINTER(_BpeChunkResult)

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

    lib.bpe_encode_batches_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ArrowChunkDesc),
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bpe_encode_batches_mt.restype = ctypes.POINTER(_BpeBatchesResult)

    lib.bpe_encode_batches_to_ipc_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ArrowChunkDesc),
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(_BpeIpcStreamConfig),
    ]
    lib.bpe_encode_batches_to_ipc_mt.restype = ctypes.POINTER(_BpeBatchesResult)

    lib.bpe_finalize_batches_mt.argtypes = [
        ctypes.POINTER(_BpeBatchesResult),
        c_i32_p,
        c_i32_p,
    ]
    lib.bpe_finalize_batches_mt.restype = ctypes.c_int32

    lib.bpe_finish_ipc_batches_mt.argtypes = [
        ctypes.POINTER(_BpeBatchesResult),
        c_i32_p,
        c_i32_p,
        c_i64_p,
        c_i64_p,
    ]
    lib.bpe_finish_ipc_batches_mt.restype = ctypes.c_int32

    lib.bpe_batches_result_free.argtypes = [ctypes.POINTER(_BpeBatchesResult)]
    lib.bpe_batches_result_free.restype = None

    lib.bpe_get_chat_encode_ops.argtypes = []
    lib.bpe_get_chat_encode_ops.restype = ctypes.c_void_p

    lib.bpe_encode_parquet_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ParquetChunkDesc),
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bpe_encode_parquet_mt.restype = ctypes.POINTER(_BpeBatchesResult)

    lib.bpe_encode_parquet_to_ipc_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ParquetChunkDesc),
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(_BpeIpcStreamConfig),
    ]
    lib.bpe_encode_parquet_to_ipc_mt.restype = ctypes.POINTER(_BpeBatchesResult)


def _configure_chat_pack_signatures(lib: ctypes.CDLL) -> None:
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.bpe_pack_bfd_columns.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        c_i32_p,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bpe_pack_bfd_columns.restype = ctypes.POINTER(_BpeMultiPackedResult)

    lib.bpe_multi_packed_result_free.argtypes = [ctypes.POINTER(_BpeMultiPackedResult)]
    lib.bpe_multi_packed_result_free.restype = None

    lib.bpe_finalize_chat_ids.argtypes = [
        c_i32_p,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int32,
        c_i32_p,
        c_i32_p,
    ]
    lib.bpe_finalize_chat_ids.restype = ctypes.c_int32

    c_i32_pp = ctypes.POINTER(c_i32_p)
    lib.bpe_plan_chat_ids_chunks.argtypes = [
        c_i32_pp,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int32,
        c_i32_p,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.bpe_plan_chat_ids_chunks.restype = ctypes.c_int32

    lib.bpe_fill_chat_ids_chunks_mt.argtypes = [
        c_i32_pp,
        c_i32_pp,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
        c_i32_p,
    ]
    lib.bpe_fill_chat_ids_chunks_mt.restype = ctypes.c_int32

    lib.bpe_pack_bfd_chat_chunks_mt.argtypes = [
        c_i32_pp,
        c_i32_pp,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bpe_pack_bfd_chat_chunks_mt.restype = ctypes.POINTER(_BpeChatPackedResult)

    lib.bpe_chat_packed_result_free.argtypes = [ctypes.POINTER(_BpeChatPackedResult)]
    lib.bpe_chat_packed_result_free.restype = None

    lib.bpe_build_chat_labels.argtypes = [
        c_i32_p,
        c_i32_p,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int32,
        c_i32_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
        c_u8_p,
    ]
    lib.bpe_build_chat_labels.restype = ctypes.c_int32

    lib.bpe_render_muse_chat_arrow.argtypes = [
        ctypes.POINTER(_ChatArrowChunkDesc),
        ctypes.c_int32,
        ctypes.POINTER(_ChatRenderTemplateParams),
        ctypes.c_int32,
    ]
    lib.bpe_render_muse_chat_arrow.restype = ctypes.POINTER(_ChatRenderResult)

    lib.bpe_chat_render_result_free.argtypes = [ctypes.POINTER(_ChatRenderResult)]
    lib.bpe_chat_render_result_free.restype = None

    lib.bpe_render_and_encode_muse_chat_arrow.argtypes = [
        ctypes.POINTER(_ChatArrowChunkDesc),
        ctypes.c_int32,
        ctypes.POINTER(_ChatRenderTemplateParams),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bpe_render_and_encode_muse_chat_arrow.restype = ctypes.POINTER(_ChatEncodeResult)

    lib.bpe_chat_encode_result_free.argtypes = [ctypes.POINTER(_ChatEncodeResult)]
    lib.bpe_chat_encode_result_free.restype = None


def _compute_so_digest(
    compiler_lean_flags: tuple[str, ...],
    unit_paths: list[tuple[Path, str]],
    header_paths: list[Path],
    extra_flags: tuple[str, ...],
) -> str:
    hasher = hashlib.sha256()
    for flag in (
        *_BASE_COMPILE_FLAGS,
        *compiler_lean_flags,
        *_OPT_EXTRA_FLAGS,
        *extra_flags,
        *_LINUX_LINK_FLAGS,
        *_LINUX_X86_LD_FLAGS,
    ):
        hasher.update(flag.encode("ascii"))
    for src_path, opt in unit_paths:
        hasher.update(opt.encode("ascii"))
        hasher.update(src_path.read_bytes())
    for hdr_path in header_paths:
        hasher.update(hdr_path.read_bytes())
    return hasher.hexdigest()[:16]


def _reap_procs(procs: Iterable[subprocess.Popen[bytes]]) -> None:
    for proc in procs:
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
        with contextlib.suppress(OSError):
            proc.wait()
        if proc.stderr is not None:
            with contextlib.suppress(OSError):
                proc.stderr.close()


def _spawn_compile_units(
    compiler: str,
    compiler_lean_flags: tuple[str, ...],
    unit_paths: list[tuple[Path, str]],
    obj_paths: list[str],
    extra_flags: tuple[str, ...],
) -> list[subprocess.Popen[bytes]]:
    procs: list[subprocess.Popen[bytes]] = []
    try:
        for (src, opt), obj in zip(unit_paths, obj_paths, strict=True):
            extra = _OPT_EXTRA_FLAGS if opt != "-O0" else ()
            cmd = [
                compiler,
                *_BASE_COMPILE_FLAGS,
                *compiler_lean_flags,
                *extra_flags,
                opt,
                *extra,
                "-c",
                str(src),
                "-o",
                obj,
            ]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    except BaseException:
        _reap_procs(procs)
        raise
    return procs


def _wait_compile_procs(procs: list[subprocess.Popen[bytes]]) -> str | None:
    err_msg: str | None = None
    for proc in procs:
        _, stderr_bytes = proc.communicate()
        if proc.returncode != 0 and err_msg is None:
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
    return err_msg


def _unlink_paths(paths: Iterable[str]) -> None:
    for path in paths:
        with contextlib.suppress(OSError):
            os.unlink(path)


def _load_existing_so(so_path: str, configure_fn: Any, label: str) -> ctypes.CDLL | None:
    try:
        lib = ctypes.CDLL(so_path)
        configure_fn(lib)
        return lib
    except (OSError, AttributeError) as exc:
        logger.debug("Skipping %s (CDLL load failed: %s)", label, exc)
        return None


def _link_and_load_so(
    compiler: str,
    obj_paths: list[str],
    so_path: str,
    tmp_path: str,
    configure_fn: Any,
    label: str,
) -> tuple[ctypes.CDLL | None, bool, str | None]:
    """Link ``obj_paths`` via direct ``ld.lld``/``ld.gold``/``ld`` (falling back to ``gcc``), verify, then publish."""
    loaded_lib: ctypes.CDLL | None = None
    linker = (
        shutil.which("ld.lld") or shutil.which("ld.gold") or shutil.which("ld")
        if platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")
        else None
    )
    if linker is not None:
        try:
            ld_res = subprocess.run(
                [linker, *_LINUX_X86_LD_FLAGS, *obj_paths, "-o", tmp_path],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            ld_res = None
        if ld_res is not None and ld_res.returncode == 0:
            try:
                cand = ctypes.CDLL(tmp_path)
                configure_fn(cand)
                loaded_lib = cand
            except (OSError, AttributeError):
                loaded_lib = None
                _unlink_paths((tmp_path,))
    if loaded_lib is None:
        link_cmd = [compiler, "-shared", "-pthread", *_LINUX_LINK_FLAGS, *obj_paths, "-o", tmp_path]
        try:
            link_res = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
        except OSError as exc:
            logger.debug("Skipping %s (link failed: %s)", label, exc)
            return None, False, f"link failed: {exc}"
        if link_res.returncode != 0:
            err = link_res.stderr.strip()
            logger.debug("Skipping %s (link failed: %s)", label, err)
            return None, False, f"link failed: {err}"
        try:
            cand = ctypes.CDLL(tmp_path)
            configure_fn(cand)
            loaded_lib = cand
        except (OSError, AttributeError) as exc:
            logger.debug("Skipping %s (CDLL load failed: %s)", label, exc)
            return None, False, f"CDLL load failed: {exc}"
    replaced = False
    try:
        os.replace(tmp_path, so_path)
        replaced = True
    except OSError as exc:
        if not os.path.isfile(so_path):
            return None, False, f"publish failed: {exc}"
    return loaded_lib, replaced, None


def _evict_failed_handle(handle: _SplitBpeLibs) -> None:
    global _native_lib
    with _native_lib_lock:
        if _native_lib is handle:
            _native_lib = False
        for key, cached in list(_native_libs.items()):
            if cached is handle:
                _native_libs[key] = False


def _start_runtime_link_thread(
    handle: _SplitBpeLibs,
    compiler: str,
    runtime_procs: list[subprocess.Popen[bytes]],
    runtime_link_objs: list[str],
    runtime_so_path: str,
    runtime_tmp_path: str,
    label: str,
) -> None:
    """Finish compiling and linking the runtime BPE ``.so`` asynchronously and clean up all objects on exit."""

    def _worker() -> None:
        replaced = False
        rlib: ctypes.CDLL | None = None
        err: str | None = None
        try:
            compile_err = _wait_compile_procs(runtime_procs)
            if compile_err is not None:
                err = f"compile failed: {compile_err}"
                logger.debug("Skipping %s runtime (%s)", label, err)
            else:
                rlib, replaced, err = _link_and_load_so(
                    compiler,
                    runtime_link_objs,
                    runtime_so_path,
                    runtime_tmp_path,
                    _configure_runtime_signatures,
                    f"{label} runtime",
                )
        except Exception as exc:
            err = f"unexpected runtime build error: {exc}"
            logger.debug("Skipping %s runtime (%s)", label, err)
        finally:
            _reap_procs(runtime_procs)
            _unlink_paths(runtime_link_objs if replaced else (*runtime_link_objs, runtime_tmp_path))
            handle.finish_runtime(rlib, err)
            if rlib is None:
                _evict_failed_handle(handle)
            with _active_split_lock:
                _active_split_handles.discard(handle)

    thread = threading.Thread(target=_worker, name="halo-bpe-runtime-link", daemon=True)
    with _active_split_lock:
        try:
            thread.start()
        except BaseException:
            handle.finish_runtime(None, "failed to start runtime link thread")
            raise
        handle.attach_runtime_thread(thread)
        _active_split_handles.add(handle)


def _compile_and_load_so(
    so_prefix: str,
    units: tuple[tuple[str, str], ...],
    headers: tuple[str, ...],
    configure_fn: Any,
    label: str,
    *,
    extra_flags: tuple[str, ...] = (),
) -> ctypes.CDLL | None:
    """Compile C99 units in parallel via tight-loop Popen, link, and dlopen once per digest."""
    compiler = shutil.which("gcc") or shutil.which("cc")
    unit_paths = [(_C_DIR / name, opt) for name, opt in units]
    header_paths = [_C_DIR / name for name in headers]
    if compiler is None or not all(p.is_file() for p, _ in unit_paths) or not all(p.is_file() for p in header_paths):
        return None

    compiler_lean_flags = _GCC_LINUX_LEAN_FLAGS if os.path.basename(compiler).startswith("gcc") else ()
    digest = _compute_so_digest(compiler_lean_flags, unit_paths, header_paths, extra_flags)
    so_path = os.path.join(tempfile.gettempdir(), f"{so_prefix}-{digest}-{platform.machine()}.so")
    if os.path.isfile(so_path):
        return _load_existing_so(so_path, configure_fn, label)

    prefix = f"{so_path}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp_path = f"{prefix}.tmp.so"
    obj_paths = [f"{prefix}.{idx}.o" for idx in range(len(unit_paths))]
    procs: list[subprocess.Popen[bytes]] = []
    replaced = False
    try:
        procs = _spawn_compile_units(compiler, compiler_lean_flags, unit_paths, obj_paths, extra_flags)
        err_msg = _wait_compile_procs(procs)
        if err_msg is not None:
            logger.debug("Skipping %s (compile failed: %s)", label, err_msg)
            return None
        lib, replaced, _ = _link_and_load_so(compiler, obj_paths, so_path, tmp_path, configure_fn, label)
        return lib
    finally:
        _reap_procs(procs)
        _unlink_paths(obj_paths if replaced else (*obj_paths, tmp_path))


def _compile_and_load_split_bpe(
    so_prefix: str,
    family_units: tuple[tuple[str, str], ...],
    eff_nfc: bool,
    extra_flags: tuple[str, ...],
    label: str,
    *,
    needs_direct: bool = True,
) -> _SplitBpeLibs | None:
    """Launch builder and runtime BPE TUs in one wave; return once ``builder`` links while ``runtime`` finishes."""
    compiler = shutil.which("gcc") or shutil.which("cc")
    active_builder_only = (
        _C_BUILDER_ONLY_UNITS if needs_direct else tuple(u for u in _C_BUILDER_ONLY_UNITS if u[0] != "bpe_direct.c")
    )
    builder_flags = extra_flags if needs_direct else (*extra_flags, "-DBPE_NO_DIRECT_VOCAB")
    builder_only_paths = [(_C_DIR / name, opt) for name, opt in active_builder_only]
    stack_unit_path = (_C_DIR / _C_SHARED_STACK_UNIT[0], _C_SHARED_STACK_UNIT[1])
    builder_unit_paths = [stack_unit_path, *builder_only_paths] if needs_direct else list(builder_only_paths)
    runtime_only_paths = [(_C_DIR / name, opt) for name, opt in (*family_units, *_C_RUNTIME_COMMON_UNITS)]
    runtime_all_paths = [*runtime_only_paths, stack_unit_path]
    builder_hdr_paths = [_C_DIR / name for name in _BUILDER_H_FILES]
    runtime_hdr_names = _RUNTIME_H_FILES if eff_nfc else tuple(h for h in _RUNTIME_H_FILES if h != "bpe_nfc_table.h")
    runtime_hdr_paths = [_C_DIR / name for name in runtime_hdr_names]
    if (
        compiler is None
        or not all(p.is_file() for p, _ in builder_unit_paths)
        or not all(p.is_file() for p, _ in runtime_all_paths)
        or not all(p.is_file() for p in builder_hdr_paths)
        or not all(p.is_file() for p in runtime_hdr_paths)
    ):
        return None

    compiler_lean_flags = _GCC_LINUX_LEAN_FLAGS if os.path.basename(compiler).startswith("gcc") else ()
    arch = platform.machine()
    tmpdir = tempfile.gettempdir()
    builder_digest = _compute_so_digest(compiler_lean_flags, builder_unit_paths, builder_hdr_paths, builder_flags)
    runtime_digest = _compute_so_digest(compiler_lean_flags, runtime_all_paths, runtime_hdr_paths, extra_flags)
    builder_so_path = os.path.join(tmpdir, f"{so_prefix}-b-{builder_digest}-{arch}.so")
    runtime_so_path = os.path.join(tmpdir, f"{so_prefix}-r-{runtime_digest}-{arch}.so")

    has_builder = os.path.isfile(builder_so_path)
    has_runtime = os.path.isfile(runtime_so_path)
    if has_builder and has_runtime:
        builder_lib = _load_existing_so(builder_so_path, _configure_builder_signatures, f"{label} builder")
        runtime_lib = _load_existing_so(runtime_so_path, _configure_runtime_signatures, f"{label} runtime")
        if builder_lib is None or runtime_lib is None:
            return None
        return _SplitBpeLibs(builder_lib, runtime=runtime_lib)

    if not has_builder and has_runtime:
        runtime_lib = _load_existing_so(runtime_so_path, _configure_runtime_signatures, f"{label} runtime")
        if runtime_lib is None:
            return None
        builder_units = (_C_SHARED_STACK_UNIT, *active_builder_only) if needs_direct else active_builder_only
        builder_lib = _compile_and_load_so(
            f"{so_prefix}-b",
            builder_units,
            _BUILDER_H_FILES,
            _configure_builder_signatures,
            f"{label} builder",
            extra_flags=builder_flags,
        )
        if builder_lib is None:
            return None
        return _SplitBpeLibs(builder_lib, runtime=runtime_lib)

    tag = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    runtime_tmp_path = f"{runtime_so_path}.{tag}.tmp.so"

    if has_builder:
        builder_lib = _load_existing_so(builder_so_path, _configure_builder_signatures, f"{label} builder")
        if builder_lib is None:
            return None
        runtime_obj_paths = [f"{runtime_so_path}.{tag}.{idx}.o" for idx in range(len(runtime_all_paths))]
        runtime_procs: list[subprocess.Popen[bytes]] = []
        handed_off = False
        try:
            runtime_procs = _spawn_compile_units(
                compiler, compiler_lean_flags, runtime_all_paths, runtime_obj_paths, extra_flags
            )
            handle = _SplitBpeLibs(builder_lib)
            _start_runtime_link_thread(
                handle, compiler, runtime_procs, runtime_obj_paths, runtime_so_path, runtime_tmp_path, label
            )
            handed_off = True
            return handle
        finally:
            if not handed_off:
                _reap_procs(runtime_procs)
                _unlink_paths((*runtime_obj_paths, runtime_tmp_path))

    builder_tmp_path = f"{builder_so_path}.{tag}.tmp.so"
    builder_only_objs = [f"{builder_so_path}.{tag}.{idx}.o" for idx in range(len(builder_only_paths))]
    stack_obj_path = f"{builder_so_path}.{tag}.stack.o"
    builder_obj_paths = [stack_obj_path, *builder_only_objs] if needs_direct else list(builder_only_objs)
    runtime_compile_paths = runtime_only_paths if needs_direct else runtime_all_paths
    runtime_obj_paths = [f"{runtime_so_path}.{tag}.{idx}.o" for idx in range(len(runtime_compile_paths))]
    rt_o2_units = [u for u in runtime_compile_paths if u[1] == "-O2"]
    rt_o2_objs = [obj for u, obj in zip(runtime_compile_paths, runtime_obj_paths, strict=True) if u[1] == "-O2"]
    rt_rest_units = [u for u in runtime_compile_paths if u[1] != "-O2"]
    rt_rest_objs = [obj for u, obj in zip(runtime_compile_paths, runtime_obj_paths, strict=True) if u[1] != "-O2"]
    builder_procs: list[subprocess.Popen[bytes]] = []
    runtime_procs = []
    builder_replaced = False
    handed_off = False
    try:
        # Spawn -O2 runtime stragglers first, then builder TUs so bpe_model_create starts ASAP without
        # queuing behind lightweight -O1/-O0 runtime TUs.
        runtime_procs = _spawn_compile_units(compiler, compiler_lean_flags, rt_o2_units, rt_o2_objs, extra_flags)
        builder_procs = _spawn_compile_units(
            compiler, compiler_lean_flags, builder_unit_paths, builder_obj_paths, builder_flags
        )
        runtime_procs.extend(
            _spawn_compile_units(compiler, compiler_lean_flags, rt_rest_units, rt_rest_objs, extra_flags)
        )

        builder_err = _wait_compile_procs(builder_procs)
        if builder_err is not None:
            logger.debug("Skipping %s builder (compile failed: %s)", label, builder_err)
            return None
        builder_lib, builder_replaced, _ = _link_and_load_so(
            compiler,
            builder_obj_paths,
            builder_so_path,
            builder_tmp_path,
            _configure_builder_signatures,
            f"{label} builder",
        )
        if builder_lib is None:
            return None

        # Builder-only objects are no longer needed; keep stack_obj_path for the runtime link when shared.
        _unlink_paths(builder_only_objs)
        handle = _SplitBpeLibs(builder_lib)
        rt_link_objs = [*runtime_obj_paths, stack_obj_path] if needs_direct else runtime_obj_paths
        _start_runtime_link_thread(
            handle,
            compiler,
            runtime_procs,
            rt_link_objs,
            runtime_so_path,
            runtime_tmp_path,
            label,
        )
        handed_off = True
        return handle
    finally:
        _reap_procs(builder_procs)
        if not handed_off:
            _reap_procs(runtime_procs)
            cleanup = [*builder_obj_paths, *runtime_obj_paths, runtime_tmp_path]
            if not builder_replaced:
                cleanup.append(builder_tmp_path)
            _unlink_paths(cleanup)
        elif not builder_replaced:
            _unlink_paths((builder_tmp_path,))


def _get_builder_lib(handle: _SplitBpeLibs | ctypes.CDLL) -> ctypes.CDLL:
    return handle.builder if isinstance(handle, _SplitBpeLibs) else handle


def _wait_runtime_lib(handle: _SplitBpeLibs | ctypes.CDLL) -> ctypes.CDLL | None:
    return handle.wait_runtime() if isinstance(handle, _SplitBpeLibs) else handle


def _is_usable_handle(handle: Any) -> bool:
    if isinstance(handle, _SplitBpeLibs):
        return not handle.has_failed()
    return isinstance(handle, ctypes.CDLL)


def wait_pending_native_bpe_runtime() -> None:
    """Join any in-flight background BPE runtime compile/link threads (O(1) no-op when idle)."""
    if not _active_split_handles:
        return
    while True:
        with _active_split_lock:
            pending = tuple(_active_split_handles)
        if not pending:
            return
        for handle in pending:
            handle.wait_runtime()


atexit.register(wait_pending_native_bpe_runtime)


def _normalize_family_cap(family_key: int, has_nfc: bool) -> tuple[int, bool]:
    if family_key == _REGEX_LLAMA3:
        family_key = _REGEX_QWEN3
    if family_key not in _C_FAMILY_UNITS:
        family_key = 0
    eff_nfc = bool(has_nfc) and family_key != _REGEX_SP_REPLACE_SPACE
    return family_key, eff_nfc


def _lib_supports_cap(
    lib: _SplitBpeLibs | ctypes.CDLL, regex_mode: int, has_nfc: bool, needs_direct: bool = False
) -> bool:
    req_family, req_nfc = _normalize_family_cap(regex_mode, has_nfc)
    cap = getattr(lib, "_halo_bpe_cap", (0, True, True))
    lib_family, lib_nfc, lib_direct = cap if len(cap) == 3 else (cap[0], cap[1], True)
    return (
        (lib_family == 0 or lib_family == req_family) and (lib_nfc or not req_nfc) and (lib_direct or not needs_direct)
    )


def _find_cached_lib(family_key: int, eff_nfc: bool, needs_direct: bool = False) -> _SplitBpeLibs | ctypes.CDLL | None:
    with _native_lib_lock:
        snapshot = tuple(_native_libs.items())
    for key, lib in snapshot:
        cached_fam, cached_nfc, cached_direct = key if len(key) == 3 else (key[0], key[1], True)
        if (
            _is_usable_handle(lib)
            and (cached_fam == 0 or cached_fam == family_key)
            and (cached_nfc or not eff_nfc)
            and (cached_direct or not needs_direct)
        ):
            return lib
    return None


def _load_native_library() -> _SplitBpeLibs | ctypes.CDLL | None:
    """Compile and load the split C99 BPE units in parallel once per process; returns ``None`` if unavailable."""
    global _native_lib
    if _native_lib is False:
        return None
    if _is_usable_handle(_native_lib):
        return _native_lib

    key = (0, True, True)
    while True:
        with _native_lib_lock:
            if _native_lib is False:
                return None
            if _is_usable_handle(_native_lib):
                return _native_lib
            inflight = _native_libs_inflight.get(key)
            if inflight is None:
                inflight = threading.Event()
                _native_libs_inflight[key] = inflight
                break
        inflight.wait()

    lib: _SplitBpeLibs | ctypes.CDLL | None = None
    completed = False
    try:
        lib = _compile_and_load_split_bpe("halo-bpe-encoder", _C_FAMILY_UNITS[0], True, (), "native BPE encoder")
        if lib is not None:
            lib._halo_bpe_cap = key
        completed = True
        return lib
    finally:
        with _native_lib_lock:
            usable = lib if (lib is not None and _is_usable_handle(lib)) else None
            if usable is not None:
                _native_libs[key] = usable
                _native_lib = usable
            elif completed:
                _native_lib = False
            _native_libs_inflight.pop(key, None)
            inflight.set()


_DEFAULT_LOAD_NATIVE_LIBRARY = _load_native_library


def _load_native_library_for(
    family_key: int = 0, has_nfc: bool = True, needs_direct: bool = True
) -> _SplitBpeLibs | ctypes.CDLL | None:
    """Compile only the active BPE family's encoder TU when ``family_key`` is known."""
    if _load_native_library is not _DEFAULT_LOAD_NATIVE_LIBRARY:
        return _load_native_library()
    fam, eff_nfc = _normalize_family_cap(family_key, has_nfc)
    eff_direct = True
    if fam == 0 and eff_nfc and eff_direct:
        return _load_native_library()
    if _native_lib is False:
        return None
    cached = _find_cached_lib(fam, eff_nfc, eff_direct)
    if cached is not None:
        return cached
    key = (fam, eff_nfc, eff_direct)
    if _native_libs.get(key) is False:
        return None

    while True:
        with _native_lib_lock:
            if _native_lib is False:
                return None
            for ckey, cached_lib in _native_libs.items():
                cached_fam, cached_nfc, cached_direct = ckey if len(ckey) == 3 else (ckey[0], ckey[1], True)
                if (
                    _is_usable_handle(cached_lib)
                    and (cached_fam == 0 or cached_fam == fam)
                    and (cached_nfc or not eff_nfc)
                    and (cached_direct or not eff_direct)
                ):
                    return cached_lib
            if _native_libs.get(key) is False:
                return None
            inflight = _native_libs_inflight.get(key)
            if inflight is None:
                inflight = threading.Event()
                _native_libs_inflight[key] = inflight
                break
        inflight.wait()

    lib: _SplitBpeLibs | ctypes.CDLL | None = None
    completed = False
    try:
        extra_flags = tuple(
            flag
            for flag in (
                f"-DBPE_ACTIVE_FAMILY={fam}" if fam != 0 else "",
                "-DBPE_NO_NFC" if not eff_nfc else "",
            )
            if flag
        )
        lib = _compile_and_load_split_bpe(
            f"halo-bpe-f{fam}{'n' if eff_nfc else ''}{'d' if eff_direct else ''}",
            _C_FAMILY_UNITS[fam],
            eff_nfc,
            extra_flags,
            f"native BPE encoder (family={fam}, nfc={int(eff_nfc)}, direct={int(eff_direct)})",
            needs_direct=eff_direct,
        )
        if lib is not None:
            lib._halo_bpe_cap = key
        completed = True
        return lib
    finally:
        with _native_lib_lock:
            usable = lib if (lib is not None and _is_usable_handle(lib)) else None
            if usable is not None:
                _native_libs[key] = usable
            elif completed:
                _native_libs[key] = False
            _native_libs_inflight.pop(key, None)
            inflight.set()


def _load_any_native_library() -> ctypes.CDLL | None:
    """Reuse any already-compiled BPE runtime library for family-agnostic C99 packing, else compile the full library."""
    if _load_native_library is not _DEFAULT_LOAD_NATIVE_LIBRARY:
        handle = _load_native_library()
        return _wait_runtime_lib(handle) if handle is not None else None
    with _native_lib_lock:
        libs = tuple(_native_libs.values())
    for lib in libs:
        if _is_usable_handle(lib):
            rlib = _wait_runtime_lib(lib)
            if rlib is not None:
                return rlib
    handle = _load_native_library()
    return _wait_runtime_lib(handle) if handle is not None else None


def peek_bpe_family_from_bytes(raw_json: bytes | mmap.mmap) -> tuple[int, bool]:
    """Quickly detect ``(family_key, has_nfc)`` from the header before ``"model"`` (``(0, True)`` if uncertain)."""
    model_pos = raw_json.find(b'"model"')
    # Normalizer and pre_tokenizer sit just before "model"; scan the trailing 8 KiB first so tokenizers with
    # thousands of leading added_tokens (e.g. Meta Muse's ~426 KiB block) avoid 4x full-header scans.
    regions = (
        (raw_json[model_pos - 8192 : model_pos], raw_json[:model_pos])
        if model_pos > 8192
        else ((raw_json[:model_pos] if model_pos > 0 else raw_json[:65536]),)
    )
    for idx, head in enumerate(regions):
        for pattern_bytes, family in _SUPPORTED_REGEX_BYTES:
            if pattern_bytes in head:
                has_nfc = (
                    b'"NFC"' in head
                    if (idx > 0 or model_pos <= 8192 or b'"normalizer"' in head)
                    else b'"NFC"' in raw_json[:model_pos]
                )
                return family, has_nfc
        if b'"Replace"' in head and (b"\\u2581" in head or "\u2581".encode() in head):
            return _REGEX_SP_REPLACE_SPACE, False
    return 0, True


def peek_bpe_needs_direct_from_bytes(raw_json: bytes | mmap.mmap) -> bool:
    """Whether ``"model"`` sets ``"ignore_merges": true`` (when False, ``bpe_direct.c`` can be omitted)."""
    model_pos = raw_json.find(b'"model"')
    if model_pos < 0:
        return True
    head = raw_json[model_pos : model_pos + 1024]
    return b'"ignore_merges":true' in head or b'"ignore_merges": true' in head


def peek_bpe_hints_from_path(model_dir: str) -> tuple[int, bool, bool]:
    """Read ``tokenizer.json`` prefix once and return ``(family_key, has_nfc, needs_direct)``."""
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(tok_json_path):
        return 0, True, True
    try:
        with open(tok_json_path, "rb") as handle:
            prefix = handle.read(1_048_576)
    except OSError:
        return 0, True, True
    fam, nfc = peek_bpe_family_from_bytes(prefix)
    return fam, nfc, peek_bpe_needs_direct_from_bytes(prefix)


def peek_bpe_needs_direct_from_path(model_dir: str) -> bool:
    """Whether a local model directory's ``tokenizer.json`` needs direct-vocab lookup (``ignore_merges: true``)."""
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(tok_json_path):
        return True
    try:
        with open(tok_json_path, "rb") as handle:
            prefix = handle.read(1_048_576)
    except OSError:
        return True
    return peek_bpe_needs_direct_from_bytes(prefix)


def peek_bpe_family_from_path(model_dir: str) -> tuple[int, bool]:
    """Quickly detect ``(family_key, has_nfc)`` from a local model directory's ``tokenizer.json`` prefix."""
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(tok_json_path):
        return 0, True
    try:
        with open(tok_json_path, "rb") as handle:
            prefix = handle.read(1_048_576)
    except OSError:
        return 0, True
    return peek_bpe_family_from_bytes(prefix)


def _load_native_chat_pack_library() -> ctypes.CDLL | None:
    """Lazily compile the chat-label and multi-column BFD packing library only when those helpers are called."""
    global _native_chat_pack_lib
    if _native_chat_pack_lib is False:
        return None
    if isinstance(_native_chat_pack_lib, ctypes.CDLL):
        return _native_chat_pack_lib

    with _native_chat_pack_lock:
        if _native_chat_pack_lib is False:
            return None
        if isinstance(_native_chat_pack_lib, ctypes.CDLL):
            return _native_chat_pack_lib
        lib = _compile_and_load_so(
            "halo-bpe-chat-pack",
            _CHAT_PACK_UNITS,
            _CHAT_PACK_H_FILES,
            _configure_chat_pack_signatures,
            "native BPE chat packer",
        )
        _native_chat_pack_lib = lib if lib is not None else False
        return lib


def warm_native_bpe_encoder(
    *, family_key: int = 0, has_nfc: bool = True, needs_direct: bool = True, wait_runtime: bool = False
) -> None:
    """Precompile the native C99 BPE shared library so later tokenization pays zero compile latency."""
    handle = _load_native_library_for(family_key=family_key, has_nfc=has_nfc, needs_direct=needs_direct)
    if wait_runtime and isinstance(handle, _SplitBpeLibs):
        handle.wait_runtime()


def warm_native_chat_pack() -> None:
    """Precompile the lazy C99 multi-column BFD and chat-label shared library before threaded packing."""
    _load_native_chat_pack_library()


def _extract_added_tokens(
    meta: dict[str, Any], *, has_nfc: bool, is_sp_mode: bool
) -> tuple[list[bytes], list[int], int, int] | None:
    """Parse ``added_tokens`` metadata into ``(added_bytes, added_ids, num_vocab_added, inline_simple_mode)``."""
    added_bytes: list[bytes] = []
    added_ids: list[int] = []
    raw_aliases: list[bytes] = []
    seen_idx: dict[bytes, int] = {}
    any_lstrip = False
    for entry in meta.get("added_tokens") or ():
        content = entry.get("content") if isinstance(entry, dict) else None
        if not isinstance(content, str) or not content:
            return None
        tid = entry.get("id")
        valid_id = isinstance(tid, int) and not isinstance(tid, bool) and 0 <= tid <= 0x7FFFFFFF
        raw = content.encode("utf-8")
        if entry.get("lstrip"):
            any_lstrip = True
        is_simple = (
            valid_id
            and not entry.get("lstrip")
            and not entry.get("rstrip")
            and not entry.get("single_word")
            and not entry.get("normalized")
            and not (has_nfc and any(b >= 0x80 for b in raw))
        )
        prev_idx = seen_idx.get(raw)
        if prev_idx is None:
            seen_idx[raw] = len(added_bytes)
            added_bytes.append(raw)
            added_ids.append(tid if is_simple else -1)
        elif not is_simple or added_ids[prev_idx] != tid:
            added_ids[prev_idx] = -1
        if entry.get("normalized"):
            if is_sp_mode:
                for alt in (content.replace("\u2581", " "), content.replace(" ", "\u2581")):
                    raw_aliases.append(alt.encode("utf-8"))
            elif has_nfc:
                nfc_content = unicodedata.normalize("NFC", content)
                # A space-spanning or rstrip normalized=True token could interact across an is_safe_boundary split.
                if " " in nfc_content or entry.get("rstrip"):
                    return None
                raw_aliases.append(nfc_content.encode("utf-8"))

    num_vocab_added = len(added_bytes)
    seen_aliases: set[bytes] = set()
    for alias in raw_aliases:
        existing = seen_idx.get(alias)
        if existing is not None:
            added_ids[existing] = -1
        elif alias not in seen_aliases:
            seen_aliases.add(alias)
            added_bytes.append(alias)
            added_ids.append(-1)

    inline_simple_mode = (2 if any_lstrip else 1) if any(tid >= 0 for tid in added_ids) else 0
    return added_bytes, added_ids, num_vocab_added, inline_simple_mode


def _detect_spec(
    meta: dict[str, Any],
) -> tuple[int, bool, bool, list[bytes], list[int], int, int] | None:
    """Return ``(regex_mode, ignore_merges, has_nfc, added_bytes, added_ids, num_vocab_added, inline_simple_mode)``."""
    normalizer = meta.get("normalizer")
    model = meta.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return None
    if model.get("dropout") is not None:
        return None
    if model.get("continuing_subword_prefix") not in (None, ""):
        return None
    if model.get("end_of_word_suffix") not in (None, ""):
        return None

    # SentencePiece-BPE mode (e.g. Gemma 4): Replace(' ' -> '▁') + optional no-op Split(' ') + byte_fallback BPE.
    if normalizer == {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}:
        pre = meta.get("pre_tokenizer")
        noop_space_split = {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": False,
        }
        if pre is not None and pre != noop_space_split:
            return None
        post = meta.get("post_processor")
        if post is not None and (not isinstance(post, dict) or post.get("type") != "TemplateProcessing"):
            return None
        if not model.get("byte_fallback") or model.get("ignore_merges", False):
            return None
        added_spec = _extract_added_tokens(meta, has_nfc=False, is_sp_mode=True)
        if added_spec is None:
            return None
        added_bytes, added_ids, num_vocab_added, inline_simple_added = added_spec
        return _REGEX_SP_REPLACE_SPACE, False, False, added_bytes, added_ids, num_vocab_added, inline_simple_added

    if normalizer is not None and normalizer != {"type": "NFC"}:
        return None
    has_nfc = normalizer is not None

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

    if model.get("byte_fallback") or model.get("fuse_unk"):
        return None
    ignore_merges = bool(model.get("ignore_merges", False))

    added_spec = _extract_added_tokens(meta, has_nfc=has_nfc, is_sp_mode=False)
    if added_spec is None:
        return None
    added_bytes, added_ids, num_vocab_added, inline_simple_added = added_spec
    return regex_mode, ignore_merges, has_nfc, added_bytes, added_ids, num_vocab_added, inline_simple_added


def _mmap_file_readonly(path: str) -> mmap.mmap | bytes | None:
    """Return a zero-copy read-only mmap over ``path`` (falling back to ``read_bytes``), or ``None`` on OSError."""
    try:
        with open(path, "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            if size == 0:
                return b""
            try:
                return mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            except (OSError, ValueError):
                return handle.read()
    except OSError:
        return None


def _close_json_buffer(buf: mmap.mmap | bytes | None) -> None:
    if isinstance(buf, mmap.mmap):
        with contextlib.suppress(BufferError, OSError, ValueError):
            buf.close()


def _strip_large_fields(raw_json: bytes | mmap.mmap, v0: int, v1: int, m0: int, m1: int) -> bytes:
    """Replace ``vocab`` and ``merges`` byte spans with empty JSON containers so metadata parses in <1 ms."""
    spans = sorted(((v0, v1, b"{}"), (m0, m1, b"[]")), key=lambda item: item[0])
    (a0, a1, rep_a), (b0, b1, rep_b) = spans
    if a1 > b0:
        raise ValueError("Overlapping vocab and merges spans in tokenizer JSON.")
    return raw_json[:a0] + rep_a + raw_json[a1:b0] + rep_b + raw_json[b1:]


def _encode_fallbacks(
    backend: Any, fallback_texts: list[str], *, num_threads: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-encode fallback spans with the Rust backend (in parallel when large) and return flat int32 arrays."""
    encode_fn = getattr(backend, "encode_batch_fast", backend.encode_batch)
    batches = [
        fallback_texts[start : start + _FALLBACK_BATCH_SIZE]
        for start in range(0, len(fallback_texts), _FALLBACK_BATCH_SIZE)
    ]
    if num_threads > 1 and len(batches) > 1:
        workers = min(num_threads, len(batches))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            encoded_batches = list(pool.map(lambda b: encode_fn(b, add_special_tokens=False), batches))
    else:
        encoded_batches = [encode_fn(batch, add_special_tokens=False) for batch in batches]

    all_ids: list[int] = []
    offsets = np.empty(len(fallback_texts) + 1, dtype=np.int32)
    offsets[0] = 0
    cursor = 0
    for encodings in encoded_batches:
        for encoding in encodings:
            all_ids.extend(encoding.ids)
            if len(all_ids) > 0x7FFFFFFF:
                raise OverflowError("Rust fallback output exceeded int32 offsets.")
            cursor += 1
            offsets[cursor] = len(all_ids)
    return np.asarray(all_ids, dtype=np.int32), offsets


def _compile_literal_union(tokens: Iterable[str]) -> re.Pattern[str] | None:
    """Compile a leftmost-longest regex matching any non-empty literal string in ``tokens``."""
    unique = sorted({tok for tok in tokens if tok}, key=lambda s: (-len(s), s))
    if not unique:
        return None
    return re.compile("|".join(re.escape(tok) for tok in unique))


class _FallbackPlan:
    """Precomputed NFC and added-token rules with lazily compiled regexes for C99 fallback spans."""

    def __init__(
        self,
        *,
        has_nfc: bool,
        is_sp: bool,
        has_unparseable_added: bool,
        non_norm_map: dict[str, int],
        complex_tokens: tuple[str, ...],
    ) -> None:
        self.has_nfc = has_nfc
        self.is_sp = is_sp
        self.has_unparseable_added = has_unparseable_added
        self.non_norm_map = non_norm_map
        self._complex_tokens = complex_tokens
        self.non_norm_starts: tuple[str, ...] = tuple(sorted({tok[0] for tok in non_norm_map if tok}))
        self.complex_starts: tuple[str, ...] = tuple(sorted({tok[0] for tok in complex_tokens if tok}))
        self._lock = threading.Lock()
        self._non_norm_re: Any = _UNSET
        self._complex_re: Any = _UNSET

    @property
    def non_norm_re(self) -> re.Pattern[str] | None:
        cached = self._non_norm_re
        if cached is _UNSET:
            with self._lock:
                cached = self._non_norm_re
                if cached is _UNSET:
                    cached = _compile_literal_union(self.non_norm_map)
                    self._non_norm_re = cached
        return cached

    @property
    def complex_re(self) -> re.Pattern[str] | None:
        cached = self._complex_re
        if cached is _UNSET:
            with self._lock:
                cached = self._complex_re
                if cached is _UNSET:
                    cached = _compile_literal_union(self._complex_tokens)
                    self._complex_re = cached
        return cached


def _build_fallback_plan(meta: dict[str, Any], *, regex_mode: int, has_nfc: bool) -> _FallbackPlan:
    """Extract native NFC / added-token fallback resolution rules from parsed ``tokenizer.json`` metadata."""
    is_sp = regex_mode == _REGEX_SP_REPLACE_SPACE
    has_unparseable_added = False
    non_norm_map: dict[str, int] = {}
    complex_patterns: set[str] = set()

    for entry in meta.get("added_tokens") or ():
        if not isinstance(entry, dict):
            has_unparseable_added = True
            continue
        content = entry.get("content")
        tid = entry.get("id")
        if not isinstance(content, str) or not content or not isinstance(tid, int) or isinstance(tid, bool):
            has_unparseable_added = True
            continue
        is_complex = bool(
            entry.get("lstrip") or entry.get("rstrip") or entry.get("single_word") or entry.get("normalized")
        )
        if is_complex or content in complex_patterns:
            non_norm_map.pop(content, None)
            complex_patterns.add(content)
            if entry.get("normalized"):
                if has_nfc:
                    complex_patterns.add(unicodedata.normalize("NFC", content))
                if is_sp:
                    complex_patterns.add(content.replace(" ", "\u2581"))
                    complex_patterns.add(content.replace("\u2581", " "))
        else:
            existing = non_norm_map.get(content)
            if existing is not None and existing != tid:
                non_norm_map.pop(content, None)
                complex_patterns.add(content)
            else:
                non_norm_map[content] = tid

    return _FallbackPlan(
        has_nfc=has_nfc,
        is_sp=is_sp,
        has_unparseable_added=has_unparseable_added,
        non_norm_map=non_norm_map,
        complex_tokens=tuple(complex_patterns),
    )


class NativeBpeEncoder:
    """COW-fork-safe wrapper around the compiled C99 ByteLevel-BPE tables for one fast tokenizer."""

    def __init__(
        self,
        lib: _SplitBpeLibs | ctypes.CDLL,
        model_ptr: int,
        fallback_plan: _FallbackPlan | Callable[[], _FallbackPlan],
        *,
        supports_muse_turn_preencode: bool = False,
    ) -> None:
        self._handle = lib
        self._builder_lib = _get_builder_lib(lib)
        self._runtime_lib: ctypes.CDLL | None = None if isinstance(lib, _SplitBpeLibs) else lib
        self._model_ptr = model_ptr
        self._getpid = os.getpid
        self._owner_pid = self._getpid()
        self._vocab_size = int(self._builder_lib.bpe_model_vocab_size(model_ptr))
        self.supports_muse_turn_preencode = supports_muse_turn_preencode
        if isinstance(fallback_plan, _FallbackPlan):
            self._fallback_plan: _FallbackPlan | None = fallback_plan
            self._fallback_plan_factory: Callable[[], _FallbackPlan] | None = None
        else:
            self._fallback_plan = None
            self._fallback_plan_factory = fallback_plan

    def _get_fallback_plan(self) -> _FallbackPlan:
        plan = self._fallback_plan
        if plan is None:
            factory = self._fallback_plan_factory
            if factory is None:
                plan = self._fallback_plan
                assert plan is not None
                return plan
            plan = factory()
            self._fallback_plan = plan
            self._fallback_plan_factory = None
        return plan

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def chat_encode_ops_and_model(self) -> tuple[int, int] | None:
        """Return ``(ops_ptr, model_ptr)`` for fused C99 Arrow-chat encoding, or ``None`` if closed."""
        if not self._model_ptr:
            return None
        rlib = self._runtime_lib or self._require_runtime_lib()
        ops_ptr = int(rlib.bpe_get_chat_encode_ops() or 0)
        if not ops_ptr:
            return None
        return ops_ptr, int(self._model_ptr)

    def close(self) -> None:
        self._free_model()
        if isinstance(self._handle, _SplitBpeLibs):
            self._handle.wait_runtime()

    def __del__(self) -> None:
        self._free_model()

    @contextlib.contextmanager
    def worker_cache(self):
        """Allocate a per-worker open-addressed word cache and free it on exit."""
        rlib = self._runtime_lib or self._require_runtime_lib()
        cache_ptr = rlib.bpe_cache_create()
        if not cache_ptr:
            raise MemoryError("Failed to allocate native BPE worker cache.")
        try:
            yield cache_ptr
        finally:
            rlib.bpe_cache_free(cache_ptr)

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
        c_cap = (max(0, max_length - 1) if add_eos else max(0, max_length)) if truncate else -1

        encode_flags = _BPE_FLAG_NO_INLINE_ADDED if getattr(backend, "encode_special_tokens", False) else 0
        rlib = self._runtime_lib or self._require_runtime_lib()
        res_ptr = rlib.bpe_encode_chunk_flags(
            self._model_ptr,
            cache_ptr or 0,
            data_ptr,
            offsets_ptr,
            1 if is_large else 0,
            int(array.offset),
            num_docs,
            c_eos_id,
            c_cap,
            encode_flags,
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
                rlib.bpe_copy_result(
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
            fb_ids, fb_offsets = self._resolve_fallbacks(backend, fallback_texts, cache_ptr=cache_ptr)

            max_out_ids = int(res.num_ids) + len(fb_ids) + (num_docs if add_eos else 0)
            out_ids = np.empty(max(1, max_out_ids), dtype=np.int32)
            out_offsets = np.empty(num_docs + 1, dtype=np.int32)
            final_num_ids = ctypes.c_int64(0)
            out_docs = int(
                rlib.bpe_splice_fallbacks(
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
            if out_docs < 0:
                raise OverflowError("Native BPE splice output exceeded int32 Arrow list offsets.")
            if out_docs == 0:
                return _EMPTY_IDS_ARRAY
            return pa.ListArray.from_arrays(
                pa.array(out_offsets[: out_docs + 1]),
                pa.array(out_ids[: int(final_num_ids.value)]),
            )
        finally:
            rlib.bpe_chunk_result_free(res_ptr)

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

    def encode_and_pack_to_arrow_ipc(
        self,
        column: pa.ChunkedArray | pa.Array,
        backend: Any,
        *,
        split_dir: str,
        schema_bytes: bytes,
        batch_size: int,
        eos_id: int | None,
        append_eos: bool,
        truncate: bool,
        max_length: int,
        packing_strategy: str,
        num_threads: int,
        min_shard_bytes: int = 8 * 1024 * 1024,
        max_files: int = 12,
    ) -> tuple[list[str], int, int, int] | None:
        """Encode and BFD-pack an Arrow string column directly into Arrow IPC stream files via C99 ``writev()``.

        Returns ``(filenames, kept_rows, total_packed_rows, total_arrow_bytes)`` or ``None`` if unsupported on this host.
        """
        if platform.system() == "Windows" or sys.byteorder != "little" or packing_strategy not in ("bfd", "bfd_split"):
            return None
        chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
        non_empty = [c for c in chunks if len(c) > 0]
        if not non_empty:
            return [], 0, 0, 0

        desc_arr, keep_bufs, data_views, row_start, total_input_bytes = self._build_arrow_chunk_descs(non_empty)
        num_batches = (row_start + batch_size - 1) // batch_size
        if num_threads > 1 and total_input_bytes >= min_shard_bytes and num_batches >= 2:
            size_cap = max(1, total_input_bytes // max(1, min_shard_bytes))
            num_files = min(max_files, num_threads, num_batches, size_cap)
        else:
            num_files = 1

        os.makedirs(split_dir, exist_ok=True)
        filenames = [f"data-{i:05d}-of-{num_files:05d}.arrow" for i in range(num_files)]
        encoded_paths = [os.fsencode(os.path.join(split_dir, name)) for name in filenames]
        c_paths = (ctypes.c_char_p * num_files)(*encoded_paths)
        schema_buf = ctypes.create_string_buffer(schema_bytes, len(schema_bytes))
        out_file_bytes = (ctypes.c_int64 * num_files)()
        out_file_rows = (ctypes.c_int64 * num_files)()
        ipc_cfg = _BpeIpcStreamConfig(
            schema_bytes=ctypes.addressof(schema_buf),
            schema_len=len(schema_bytes),
            file_paths=c_paths,
            num_files=num_files,
        )

        add_eos = append_eos and eos_id is not None
        c_eos_id = int(eos_id) if add_eos else -1
        pack_mode = 2 if packing_strategy == "bfd_split" else 1
        if truncate:
            c_cap = max(0, max_length - 1) if add_eos else max(0, max_length)
        elif pack_mode == 1:
            c_cap = max(0, max_length)
        else:
            c_cap = -1
        encode_flags = _BPE_FLAG_NO_INLINE_ADDED if getattr(backend, "encode_special_tokens", False) else 0

        rlib = self._runtime_lib or self._require_runtime_lib()
        res_ptr = rlib.bpe_encode_batches_to_ipc_mt(
            self._model_ptr,
            desc_arr,
            len(non_empty),
            row_start,
            int(batch_size),
            c_eos_id,
            c_cap,
            pack_mode,
            int(max_length),
            encode_flags,
            int(num_threads),
            ctypes.byref(ipc_cfg),
        )
        if not res_ptr:
            raise OSError(f"Native BPE Arrow IPC batch encoding failed in {split_dir}.")

        try:
            res = res_ptr.contents
            total_fb = int(res.total_fallbacks)
            if total_fb > 0:
                c_idx = np.ctypeslib.as_array(res.fb_chunk_idx, shape=(total_fb,))
                b_starts = np.ctypeslib.as_array(res.fb_byte_start, shape=(total_fb,))
                b_ends = np.ctypeslib.as_array(res.fb_byte_end, shape=(total_fb,))
                fb_texts = [
                    bytes(data_views[int(c_idx[i])][int(b_starts[i]) : int(b_ends[i])]).decode("utf-8")
                    for i in range(total_fb)
                ]
                fb_ids, fb_offsets = self._resolve_fallbacks(backend, fb_texts, num_threads=num_threads)
                fb_ids_ptr = fb_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                fb_offs_ptr = fb_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            else:
                fb_ids_ptr = ctypes.POINTER(ctypes.c_int32)()
                fb_offs_ptr = ctypes.POINTER(ctypes.c_int32)()

            rc = rlib.bpe_finish_ipc_batches_mt(
                res_ptr,
                fb_ids_ptr,
                fb_offs_ptr,
                out_file_bytes,
                out_file_rows,
            )
            if rc == -2:
                raise OverflowError("Native BPE splice output exceeded int32 Arrow list offsets.")
            if rc == -3:
                raise OSError(f"Native BPE Arrow IPC stream write failed in {split_dir}.")
            if rc != 0:
                raise MemoryError("Native BPE Arrow IPC finalization failed.")
            kept_rows = int(res_ptr.contents.kept_rows)
        finally:
            rlib.bpe_batches_result_free(res_ptr)
            del keep_bufs

        non_empty_indices = [i for i in range(num_files) if int(out_file_rows[i]) > 0]
        total_packed_rows = sum(int(out_file_rows[i]) for i in non_empty_indices)
        total_arrow_bytes = sum(int(out_file_bytes[i]) for i in non_empty_indices)
        if not non_empty_indices:
            return [], kept_rows, 0, 0
        if len(non_empty_indices) == num_files:
            return filenames, kept_rows, total_packed_rows, total_arrow_bytes

        final_names: list[str] = []
        n_kept_files = len(non_empty_indices)
        for new_idx, old_idx in enumerate(non_empty_indices):
            new_name = f"data-{new_idx:05d}-of-{n_kept_files:05d}.arrow"
            if new_name != filenames[old_idx]:
                os.replace(os.path.join(split_dir, filenames[old_idx]), os.path.join(split_dir, new_name))
            final_names.append(new_name)
        return final_names, kept_rows, total_packed_rows, total_arrow_bytes

    def encode_column_batches_mt(
        self,
        column: pa.ChunkedArray | pa.Array,
        backend: Any,
        *,
        batch_size: int,
        eos_id: int | None,
        append_eos: bool,
        truncate: bool,
        max_length: int,
        packing_strategy: str | None,
        include_attention_mask: bool,
        num_threads: int,
        ones_array_fn: Any = None,
    ) -> tuple[pa.Table, int]:
        """Encode (and optionally BFD-pack) an entire Arrow string column in C99 pthreads with zero-copy output."""
        chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
        non_empty = [c for c in chunks if len(c) > 0]
        if not non_empty:
            empty_ids = _EMPTY_IDS_ARRAY
            if packing_strategy is not None:
                return pa.Table.from_arrays([empty_ids, empty_ids], names=["input_ids", "seq_lengths"]), 0
            if include_attention_mask:
                return pa.Table.from_arrays(
                    [empty_ids, pa.array([], type=pa.list_(pa.int8()))], names=["input_ids", "attention_mask"]
                ), 0
            return pa.Table.from_arrays([empty_ids], names=["input_ids"]), 0

        desc_arr, keep_bufs, data_views, row_start, _ = self._build_arrow_chunk_descs(non_empty)
        add_eos = append_eos and eos_id is not None
        c_eos_id = int(eos_id) if add_eos else -1
        pack_mode = 0 if packing_strategy is None else (2 if packing_strategy == "bfd_split" else 1)
        if truncate:
            c_cap = max(0, max_length - 1) if add_eos else max(0, max_length)
        elif pack_mode == 1:
            # Non-split BFD truncates each document to max_length, so encoding past max_length is dead work.
            c_cap = max(0, max_length)
        else:
            c_cap = -1

        encode_flags = _BPE_FLAG_NO_INLINE_ADDED if getattr(backend, "encode_special_tokens", False) else 0
        rlib = self._runtime_lib or self._require_runtime_lib()
        res_ptr = rlib.bpe_encode_batches_mt(
            self._model_ptr,
            desc_arr,
            len(non_empty),
            row_start,
            int(batch_size),
            c_eos_id,
            c_cap,
            pack_mode,
            int(max_length),
            encode_flags,
            int(num_threads),
        )
        if not res_ptr:
            raise MemoryError("Native BPE multi-threaded batch encoding failed.")

        # Ensure keep_bufs stay alive through fallback extraction below.
        try:
            res = res_ptr.contents
            total_fb = int(res.total_fallbacks)
            if total_fb > 0:
                c_idx = np.ctypeslib.as_array(res.fb_chunk_idx, shape=(total_fb,))
                b_starts = np.ctypeslib.as_array(res.fb_byte_start, shape=(total_fb,))
                b_ends = np.ctypeslib.as_array(res.fb_byte_end, shape=(total_fb,))
                fb_texts = [
                    bytes(data_views[int(c_idx[i])][int(b_starts[i]) : int(b_ends[i])]).decode("utf-8")
                    for i in range(total_fb)
                ]
                fb_ids, fb_offsets = self._resolve_fallbacks(backend, fb_texts, num_threads=num_threads)
                rc = rlib.bpe_finalize_batches_mt(
                    res_ptr,
                    fb_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    fb_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
                if rc == -2:
                    raise OverflowError("Native BPE splice output exceeded int32 Arrow list offsets.")
                if rc != 0:
                    raise MemoryError("Native BPE fallback finalization failed.")
        except BaseException:
            rlib.bpe_batches_result_free(res_ptr)
            raise
        finally:
            del keep_bufs

        res = res_ptr.contents
        kept_rows = int(res.kept_rows)
        num_batches = int(res.num_batches)
        owner = _BatchesResultOwner(rlib, res_ptr)

        if pack_mode != 0:
            id_chunks: list[pa.Array] = []
            len_chunks: list[pa.Array] = []
            for b in range(num_batches):
                slot = res.batches[b]
                nbins = int(slot.num_rows)
                if nbins <= 0:
                    continue
                nids = int(slot.num_ids)
                nfrags = int(slot.num_frags)
                offs_buf = pa.foreign_buffer(int(slot.offsets), (nbins + 1) * 4, base=owner)
                ids_buf = pa.foreign_buffer(int(slot.ids), nids * 4, base=owner) if nids > 0 else pa.py_buffer(b"")
                sq_offs_buf = pa.foreign_buffer(int(slot.seq_offsets), (nbins + 1) * 4, base=owner)
                sq_buf = (
                    pa.foreign_buffer(int(slot.seq_lengths), nfrags * 4, base=owner)
                    if nfrags > 0
                    else pa.py_buffer(b"")
                )
                offs_arr = pa.Array.from_buffers(pa.int32(), nbins + 1, [None, offs_buf])
                vals_arr = pa.Array.from_buffers(pa.int32(), nids, [None, ids_buf])
                sq_offs_arr = pa.Array.from_buffers(pa.int32(), nbins + 1, [None, sq_offs_buf])
                sq_vals_arr = pa.Array.from_buffers(pa.int32(), nfrags, [None, sq_buf])
                id_chunks.append(pa.ListArray.from_arrays(offs_arr, vals_arr))
                len_chunks.append(pa.ListArray.from_arrays(sq_offs_arr, sq_vals_arr))
            if not id_chunks:
                return (
                    pa.Table.from_arrays([_EMPTY_IDS_ARRAY, _EMPTY_IDS_ARRAY], names=["input_ids", "seq_lengths"]),
                    kept_rows,
                )
            return (
                pa.Table.from_arrays(
                    [pa.chunked_array(id_chunks), pa.chunked_array(len_chunks)],
                    names=["input_ids", "seq_lengths"],
                ),
                kept_rows,
            )

        id_chunks = []
        mask_chunks: list[pa.Array] = []
        for b in range(num_batches):
            slot = res.batches[b]
            ndocs = int(slot.num_rows)
            if ndocs <= 0:
                continue
            nids = int(slot.num_ids)
            offs_buf = pa.foreign_buffer(int(slot.offsets), (ndocs + 1) * 4, base=owner)
            ids_buf = pa.foreign_buffer(int(slot.ids), nids * 4, base=owner) if nids > 0 else pa.py_buffer(b"")
            offs_arr = pa.Array.from_buffers(pa.int32(), ndocs + 1, [None, offs_buf])
            vals_arr = pa.Array.from_buffers(pa.int32(), nids, [None, ids_buf])
            id_chunks.append(pa.ListArray.from_arrays(offs_arr, vals_arr))
            if include_attention_mask:
                ones_vals = (
                    ones_array_fn(nids)
                    if ones_array_fn is not None
                    else pa.array(np.ones(nids, dtype=np.int8), type=pa.int8())
                )
                mask_chunks.append(pa.ListArray.from_arrays(offs_arr, ones_vals))

        if not id_chunks:
            if include_attention_mask:
                return (
                    pa.Table.from_arrays(
                        [_EMPTY_IDS_ARRAY, pa.array([], type=pa.list_(pa.int8()))],
                        names=["input_ids", "attention_mask"],
                    ),
                    kept_rows,
                )
            return pa.Table.from_arrays([_EMPTY_IDS_ARRAY], names=["input_ids"]), kept_rows

        if include_attention_mask:
            return (
                pa.Table.from_arrays(
                    [pa.chunked_array(id_chunks), pa.chunked_array(mask_chunks)],
                    names=["input_ids", "attention_mask"],
                ),
                kept_rows,
            )
        return pa.Table.from_arrays([pa.chunked_array(id_chunks)], names=["input_ids"]), kept_rows

    @staticmethod
    def _decode_stream_fallback_texts(res: _BpeBatchesResult) -> list[str]:
        total_fb = int(res.total_fallbacks)
        if total_fb <= 0:
            return []
        total_bytes = int(res.fb_text_bytes)
        b_starts = np.ctypeslib.as_array(res.fb_byte_start, shape=(total_fb,))
        b_ends = np.ctypeslib.as_array(res.fb_byte_end, shape=(total_fb,))
        if total_bytes <= 0:
            return [""] * total_fb
        raw_arr = (ctypes.c_uint8 * total_bytes).from_address(int(res.fb_text_buf))
        mv = memoryview(raw_arr)
        return [bytes(mv[int(b_starts[i]) : int(b_ends[i])]).decode("utf-8") for i in range(total_fb)]

    def encode_parquet_to_arrow_ipc(
        self,
        path: str,
        parquet_file: pq.ParquetFile,
        column_name: str,
        backend: Any,
        *,
        split_dir: str,
        schema_bytes: bytes,
        batch_size: int,
        eos_id: int | None,
        append_eos: bool,
        truncate: bool,
        max_length: int,
        packing_strategy: str,
        num_threads: int,
        min_shard_bytes: int = 8 * 1024 * 1024,
        max_files: int = 12,
    ) -> tuple[list[str], int, int, int] | None:
        """Stream a local Parquet string column directly into C99 BPE -> BFD -> Arrow IPC ``writev()`` files.

        Returns ``None`` if the file/column is ineligible or contains null/empty rows so the caller falls back cleanly.
        """
        if platform.system() == "Windows" or sys.byteorder != "little" or packing_strategy not in ("bfd", "bfd_split"):
            return None
        stream_info = resolve_single_column_parquet_stream(path, parquet_file, column_name)
        if stream_info is None:
            return None
        chunk_arr, num_chunks, total_rows, total_uncomp_bytes, stats_no_nulls = stream_info
        if not stats_no_nulls or total_rows <= 0:
            return None

        num_batches = (total_rows + batch_size - 1) // batch_size
        if num_threads > 1 and total_uncomp_bytes >= min_shard_bytes and num_batches >= 2:
            size_cap = max(1, total_uncomp_bytes // max(1, min_shard_bytes))
            num_files = min(max_files, num_threads, num_batches, size_cap)
        else:
            num_files = 1

        os.makedirs(split_dir, exist_ok=True)
        filenames = [f"data-{i:05d}-of-{num_files:05d}.arrow" for i in range(num_files)]
        full_paths = [os.path.join(split_dir, name) for name in filenames]
        encoded_paths = [os.fsencode(p) for p in full_paths]
        c_paths = (ctypes.c_char_p * num_files)(*encoded_paths)
        schema_buf = ctypes.create_string_buffer(schema_bytes, len(schema_bytes))
        out_file_bytes = (ctypes.c_int64 * num_files)()
        out_file_rows = (ctypes.c_int64 * num_files)()
        ipc_cfg = _BpeIpcStreamConfig(
            schema_bytes=ctypes.addressof(schema_buf),
            schema_len=len(schema_bytes),
            file_paths=c_paths,
            num_files=num_files,
        )

        add_eos = append_eos and eos_id is not None
        c_eos_id = int(eos_id) if add_eos else -1
        pack_mode = 2 if packing_strategy == "bfd_split" else 1
        if truncate:
            c_cap = max(0, max_length - 1) if add_eos else max(0, max_length)
        elif pack_mode == 1:
            c_cap = max(0, max_length)
        else:
            c_cap = -1
        encode_flags = _BPE_FLAG_NO_INLINE_ADDED if getattr(backend, "encode_special_tokens", False) else 0

        rlib = self._runtime_lib or self._require_runtime_lib()
        res_ptr = rlib.bpe_encode_parquet_to_ipc_mt(
            self._model_ptr,
            os.fsencode(path),
            chunk_arr,
            num_chunks,
            total_rows,
            int(batch_size),
            c_eos_id,
            c_cap,
            pack_mode,
            int(max_length),
            encode_flags,
            int(num_threads),
            ctypes.byref(ipc_cfg),
        )
        if not res_ptr:
            return None

        try:
            res = res_ptr.contents
            err = int(res.error_code)
            if err != 0:
                for p in full_paths:
                    with contextlib.suppress(OSError):
                        os.unlink(p)
                if err in (_BPE_PQ_ERR_HAS_EMPTY, _BPE_PQ_ERR_PARQUET):
                    return None
                if err == -3:
                    raise OSError(f"Native BPE Arrow IPC stream write failed in {split_dir}.")
                raise MemoryError(f"Native streaming Parquet IPC encoding failed (code={err}).")

            total_fb = int(res.total_fallbacks)
            if total_fb > 0:
                fb_texts = self._decode_stream_fallback_texts(res)
                fb_ids, fb_offsets = self._resolve_fallbacks(backend, fb_texts, num_threads=num_threads)
                fb_ids_ptr = fb_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                fb_offs_ptr = fb_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            else:
                fb_ids_ptr = ctypes.POINTER(ctypes.c_int32)()
                fb_offs_ptr = ctypes.POINTER(ctypes.c_int32)()

            rc = rlib.bpe_finish_ipc_batches_mt(
                res_ptr,
                fb_ids_ptr,
                fb_offs_ptr,
                out_file_bytes,
                out_file_rows,
            )
            if rc == -2:
                raise OverflowError("Native BPE splice output exceeded int32 Arrow list offsets.")
            if rc == -3:
                raise OSError(f"Native BPE Arrow IPC stream write failed in {split_dir}.")
            if rc != 0:
                raise MemoryError("Native BPE Arrow IPC finalization failed.")
            kept_rows = int(res_ptr.contents.kept_rows)
        finally:
            rlib.bpe_batches_result_free(res_ptr)

        non_empty_indices = [i for i in range(num_files) if int(out_file_rows[i]) > 0]
        total_packed_rows = sum(int(out_file_rows[i]) for i in non_empty_indices)
        total_arrow_bytes = sum(int(out_file_bytes[i]) for i in non_empty_indices)
        if not non_empty_indices:
            return [], kept_rows, 0, 0
        if len(non_empty_indices) == num_files:
            return filenames, kept_rows, total_packed_rows, total_arrow_bytes

        final_names: list[str] = []
        n_kept_files = len(non_empty_indices)
        for new_idx, old_idx in enumerate(non_empty_indices):
            new_name = f"data-{new_idx:05d}-of-{n_kept_files:05d}.arrow"
            if new_name != filenames[old_idx]:
                os.replace(os.path.join(split_dir, filenames[old_idx]), os.path.join(split_dir, new_name))
            final_names.append(new_name)
        return final_names, kept_rows, total_packed_rows, total_arrow_bytes

    def encode_parquet_mt(
        self,
        path: str,
        parquet_file: pq.ParquetFile,
        column_name: str,
        backend: Any,
        *,
        eos_id: int | None,
        append_eos: bool,
        truncate: bool,
        max_length: int,
        include_attention_mask: bool,
        num_threads: int,
        ones_array_fn: Any = None,
    ) -> tuple[pa.Table, int] | None:
        """Stream a local Parquet string column directly into C99 BPE -> zero-copy unpacked Arrow table.

        Returns ``None`` if the file/column is ineligible so the caller falls back to materialized Arrow decoding.
        """
        if platform.system() == "Windows":
            return None
        stream_info = resolve_single_column_parquet_stream(path, parquet_file, column_name)
        if stream_info is None:
            return None
        chunk_arr, num_chunks, total_rows, _total_uncomp_bytes, _stats_no_nulls = stream_info
        if total_rows <= 0:
            return None

        add_eos = append_eos and eos_id is not None
        c_eos_id = int(eos_id) if add_eos else -1
        c_cap = (max(0, max_length - 1) if add_eos else max(0, max_length)) if truncate else -1
        encode_flags = _BPE_FLAG_NO_INLINE_ADDED if getattr(backend, "encode_special_tokens", False) else 0

        rlib = self._runtime_lib or self._require_runtime_lib()
        res_ptr = rlib.bpe_encode_parquet_mt(
            self._model_ptr,
            os.fsencode(path),
            chunk_arr,
            num_chunks,
            total_rows,
            c_eos_id,
            c_cap,
            encode_flags,
            int(num_threads),
        )
        if not res_ptr:
            return None

        try:
            res = res_ptr.contents
            err = int(res.error_code)
            if err != 0:
                if err == _BPE_PQ_ERR_PARQUET:
                    rlib.bpe_batches_result_free(res_ptr)
                    return None
                raise MemoryError(f"Native streaming Parquet encoding failed (code={err}).")
            total_fb = int(res.total_fallbacks)
            if total_fb > 0:
                fb_texts = self._decode_stream_fallback_texts(res)
                fb_ids, fb_offsets = self._resolve_fallbacks(backend, fb_texts, num_threads=num_threads)
                rc = rlib.bpe_finalize_batches_mt(
                    res_ptr,
                    fb_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    fb_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
                if rc == -2:
                    raise OverflowError("Native BPE splice output exceeded int32 Arrow list offsets.")
                if rc != 0:
                    raise MemoryError("Native BPE fallback finalization failed.")
        except BaseException:
            rlib.bpe_batches_result_free(res_ptr)
            raise

        res = res_ptr.contents
        kept_rows = int(res.kept_rows)
        num_batches = int(res.num_batches)
        owner = _BatchesResultOwner(rlib, res_ptr)

        id_chunks: list[pa.Array] = []
        mask_chunks: list[pa.Array] = []
        for b in range(num_batches):
            slot = res.batches[b]
            ndocs = int(slot.num_rows)
            if ndocs <= 0:
                continue
            nids = int(slot.num_ids)
            offs_buf = pa.foreign_buffer(int(slot.offsets), (ndocs + 1) * 4, base=owner)
            ids_buf = pa.foreign_buffer(int(slot.ids), nids * 4, base=owner) if nids > 0 else pa.py_buffer(b"")
            offs_arr = pa.Array.from_buffers(pa.int32(), ndocs + 1, [None, offs_buf])
            vals_arr = pa.Array.from_buffers(pa.int32(), nids, [None, ids_buf])
            id_chunks.append(pa.ListArray.from_arrays(offs_arr, vals_arr))
            if include_attention_mask:
                ones_vals = (
                    ones_array_fn(nids)
                    if ones_array_fn is not None
                    else pa.array(np.ones(nids, dtype=np.int8), type=pa.int8())
                )
                mask_chunks.append(pa.ListArray.from_arrays(offs_arr, ones_vals))

        if not id_chunks:
            if include_attention_mask:
                return (
                    pa.Table.from_arrays(
                        [_EMPTY_IDS_ARRAY, pa.array([], type=pa.list_(pa.int8()))],
                        names=["input_ids", "attention_mask"],
                    ),
                    kept_rows,
                )
            return pa.Table.from_arrays([_EMPTY_IDS_ARRAY], names=["input_ids"]), kept_rows

        if include_attention_mask:
            return (
                pa.Table.from_arrays(
                    [pa.chunked_array(id_chunks), pa.chunked_array(mask_chunks)],
                    names=["input_ids", "attention_mask"],
                ),
                kept_rows,
            )
        return pa.Table.from_arrays([pa.chunked_array(id_chunks)], names=["input_ids"]), kept_rows

    @staticmethod
    def _build_arrow_chunk_descs(
        non_empty: list[pa.Array],
    ) -> tuple[Any, list[Any], list[memoryview], int, int]:
        descs: list[_ArrowChunkDesc] = []
        keep_bufs: list[Any] = []
        data_views: list[memoryview] = []
        row_start = 0
        total_bytes = 0
        for arr in non_empty:
            if arr.null_count != 0:
                raise ValueError("NativeBpeEncoder requires null-free Arrow string arrays.")
            is_large = pa.types.is_large_string(arr.type)
            if not is_large and not pa.types.is_string(arr.type):
                raise TypeError(f"Expected Arrow string or large_string array, got {arr.type}.")
            bufs = arr.buffers()
            off_buf, data_buf = bufs[1], bufs[2]
            keep_bufs.extend((arr, off_buf, data_buf))
            data_views.append(memoryview(data_buf) if data_buf is not None else memoryview(b""))
            descs.append(
                _ArrowChunkDesc(
                    data=data_buf.address if data_buf is not None and data_buf.size > 0 else 0,
                    offsets=off_buf.address,
                    is_large=1 if is_large else 0,
                    arr_offset=int(arr.offset),
                    num_rows=len(arr),
                    row_start=row_start,
                )
            )
            row_start += len(arr)
            total_bytes += arr.nbytes
        return (_ArrowChunkDesc * len(descs))(*descs), keep_bufs, data_views, row_start, total_bytes

    def _free_model(self) -> None:
        if self._model_ptr and self._getpid() == self._owner_pid:
            self._builder_lib.bpe_model_free(self._model_ptr)
            self._model_ptr = 0

    def _require_runtime_lib(self) -> ctypes.CDLL:
        rlib = self._runtime_lib
        if rlib is not None:
            return rlib
        resolved = _wait_runtime_lib(self._handle)
        if resolved is None:
            detail = self._handle.runtime_error() if isinstance(self._handle, _SplitBpeLibs) else "library unavailable"
            raise RuntimeError(f"Native BPE runtime library unavailable: {detail}")
        self._runtime_lib = resolved
        return resolved

    def _encode_native_gap_slice(
        self, gaps: list[str], cache_ptr: int | None
    ) -> tuple[np.ndarray, np.ndarray, set[int]]:
        """Encode one slice of non-empty normalized gaps in C99 with NFC/added-token checks skipped."""
        gap_arr = pa.array(gaps, type=pa.large_string())
        bufs = gap_arr.buffers()
        off_buf, data_buf = bufs[1], bufs[2]
        data_ptr = data_buf.address if data_buf is not None and data_buf.size > 0 else 0
        flags = _BPE_FLAG_SKIP_NFC | _BPE_FLAG_SKIP_ADDED
        rlib = self._runtime_lib or self._require_runtime_lib()
        res_ptr = rlib.bpe_encode_chunk_flags(
            self._model_ptr,
            cache_ptr or 0,
            data_ptr,
            off_buf.address,
            1,
            int(gap_arr.offset),
            len(gap_arr),
            -1,
            -1,
            flags,
        )
        if not res_ptr:
            raise MemoryError("Native BPE fallback-gap encoding failed.")
        try:
            res = res_ptr.contents
            nfb = int(res.num_fallbacks)
            failed = set(np.ctypeslib.as_array(res.fb_doc_idx, shape=(nfb,)).tolist()) if nfb > 0 else set()
            num_ids = int(res.num_ids)
            out_ids = np.empty(num_ids, dtype=np.int32)
            out_offsets = np.empty(len(gap_arr) + 1, dtype=np.int32)
            if num_ids > 0:
                ctypes.memmove(out_ids.ctypes.data, res.ids, num_ids * 4)
            ctypes.memmove(out_offsets.ctypes.data, res.doc_offsets, (len(gap_arr) + 1) * 4)
            return out_ids, out_offsets, failed
        finally:
            rlib.bpe_chunk_result_free(res_ptr)

    def _encode_native_gaps(
        self, gaps: list[str], *, cache_ptr: int | None, num_threads: int
    ) -> tuple[np.ndarray, np.ndarray, set[int]]:
        """Encode normalized fallback gaps via C99 (chunked and parallelized when large)."""
        if not gaps:
            return np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int32), set()
        if len(gaps) <= _NATIVE_GAP_BATCH_SIZE:
            if cache_ptr:
                return self._encode_native_gap_slice(gaps, cache_ptr)
            with self.worker_cache() as tmp_cache:
                return self._encode_native_gap_slice(gaps, tmp_cache)

        slices = [
            (start, gaps[start : start + _NATIVE_GAP_BATCH_SIZE])
            for start in range(0, len(gaps), _NATIVE_GAP_BATCH_SIZE)
        ]

        def _run_slice(item: tuple[int, list[str]]) -> tuple[int, np.ndarray, np.ndarray, set[int]]:
            start, part = item
            with self.worker_cache() as tmp_cache:
                ids, offs, failed = self._encode_native_gap_slice(part, tmp_cache)
            return start, ids, offs, failed

        if num_threads > 1 and len(slices) > 1:
            workers = min(num_threads, len(slices))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                parts = list(pool.map(_run_slice, slices))
        else:
            parts = [_run_slice(item) for item in slices]

        total_ids = sum(len(ids) for _, ids, _, _ in parts)
        if total_ids > 0x7FFFFFFF:
            raise OverflowError("Native BPE fallback gap output exceeded int32 offsets.")
        all_ids = np.empty(total_ids, dtype=np.int32)
        all_offs = np.empty(len(gaps) + 1, dtype=np.int32)
        all_offs[0] = 0
        all_failed: set[int] = set()
        id_cursor = 0
        for start, ids, offs, failed in parts:
            n = len(ids)
            if n > 0:
                all_ids[id_cursor : id_cursor + n] = ids
            part_len = len(offs) - 1
            all_offs[start + 1 : start + 1 + part_len] = offs[1:] + id_cursor
            for g in failed:
                all_failed.add(start + g)
            id_cursor += n
        return all_ids, all_offs, all_failed

    def _resolve_fallbacks(
        self,
        backend: Any,
        fb_texts: list[str],
        *,
        cache_ptr: int | None = None,
        num_threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Resolve C99 fallback spans natively (NFC + simple added tokens), invoking ``backend`` only when required."""
        if not fb_texts:
            return np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int32)
        if getattr(backend, "encode_special_tokens", False):
            return _encode_fallbacks(backend, fb_texts, num_threads=num_threads)

        plan = self._get_fallback_plan()
        if plan.has_unparseable_added:
            return _encode_fallbacks(backend, fb_texts, num_threads=num_threads)
        # Each entry in ``items`` is either None (needs Rust) or a list of (kind, val):
        # kind=0 means gap index (val >= 0) or empty gap (val < 0); kind=1 means literal added-token ID.
        items: list[list[tuple[int, int]] | None] = [None] * len(fb_texts)
        gaps: list[str] = []
        gap_owner: list[int] = []
        rust_indices: list[int] = []

        non_norm_map = plan.non_norm_map
        non_norm_starts = plan.non_norm_starts
        complex_starts = plan.complex_starts
        has_nfc = plan.has_nfc
        is_sp = plan.is_sp
        # Avoid compiling 1,000-1,818-branch added-token regexes when no fallback span contains any start char.
        non_norm_re: re.Pattern[str] | None = None
        non_norm_re_loaded = not non_norm_starts
        complex_re: re.Pattern[str] | None = None
        complex_re_loaded = not complex_starts

        for idx, text in enumerate(fb_texts):
            if not text:
                items[idx] = []
                continue
            if complex_starts and any(ch in text for ch in complex_starts):
                if not complex_re_loaded:
                    complex_re = plan.complex_re
                    complex_re_loaded = True
                if complex_re is not None and complex_re.search(text) is not None:
                    rust_indices.append(idx)
                    continue

            steps: list[tuple[int, int]] = []
            raw_gaps: list[tuple[int, str]] = []
            matched_non_norm = False
            if non_norm_starts and any(ch in text for ch in non_norm_starts):
                if not non_norm_re_loaded:
                    non_norm_re = plan.non_norm_re
                    non_norm_re_loaded = True
                if non_norm_re is not None:
                    pos = 0
                    for match in non_norm_re.finditer(text):
                        matched_non_norm = True
                        m_start, m_end = match.span()
                        if m_start > pos:
                            raw_gaps.append((len(steps), text[pos:m_start]))
                            steps.append((0, -1))
                        steps.append((1, non_norm_map[match.group(0)]))
                        pos = m_end
                    if pos < len(text):
                        raw_gaps.append((len(steps), text[pos:]))
                        steps.append((0, -1))
                else:
                    raw_gaps.append((0, text))
                    steps.append((0, -1))
            else:
                raw_gaps.append((0, text))
                steps.append((0, -1))

            if not has_nfc and not is_sp and not matched_non_norm:
                rust_indices.append(idx)
                continue

            needs_rust = False
            staged_gaps: list[tuple[int, str]] = []
            for step_pos, raw_gap in raw_gaps:
                norm_gap = unicodedata.normalize("NFC", raw_gap) if has_nfc else raw_gap
                if complex_starts:
                    check_str = norm_gap.replace(" ", "\u2581") if is_sp else norm_gap
                    if any(ch in check_str for ch in complex_starts):
                        if not complex_re_loaded:
                            complex_re = plan.complex_re
                            complex_re_loaded = True
                        if complex_re is not None and complex_re.search(check_str) is not None:
                            needs_rust = True
                            break
                if norm_gap:
                    staged_gaps.append((step_pos, norm_gap))
                else:
                    steps[step_pos] = (0, -2)

            if needs_rust:
                rust_indices.append(idx)
                continue

            for step_pos, norm_gap in staged_gaps:
                gidx = len(gaps)
                gaps.append(norm_gap)
                gap_owner.append(idx)
                steps[step_pos] = (0, gidx)
            items[idx] = steps

        gap_ids = np.empty(0, dtype=np.int32)
        gap_offs = np.zeros(1, dtype=np.int32)
        if gaps:
            gap_ids, gap_offs, failed_gaps = self._encode_native_gaps(
                gaps, cache_ptr=cache_ptr, num_threads=num_threads
            )
            if failed_gaps:
                failed_owners = {gap_owner[g] for g in failed_gaps}
                for owner_idx in sorted(failed_owners):
                    items[owner_idx] = None
                    rust_indices.append(owner_idx)

        rust_map: dict[int, tuple[int, int]] = {}
        rust_ids = np.empty(0, dtype=np.int32)
        if rust_indices:
            rust_texts = [fb_texts[i] for i in rust_indices]
            rust_ids, rust_offs = _encode_fallbacks(backend, rust_texts, num_threads=num_threads)
            for rpos, orig_idx in enumerate(rust_indices):
                rust_map[orig_idx] = (int(rust_offs[rpos]), int(rust_offs[rpos + 1]))

        out_offsets = np.empty(len(fb_texts) + 1, dtype=np.int32)
        out_offsets[0] = 0
        total_ids = 0
        for idx in range(len(fb_texts)):
            steps = items[idx]
            if steps is None:
                r0, r1 = rust_map[idx]
                total_ids += r1 - r0
            else:
                for kind, val in steps:
                    if kind == 1:
                        total_ids += 1
                    elif val >= 0:
                        total_ids += int(gap_offs[val + 1] - gap_offs[val])
            if total_ids > 0x7FFFFFFF:
                raise OverflowError("Native BPE fallback output exceeded int32 offsets.")
            out_offsets[idx + 1] = total_ids

        out_ids = np.empty(total_ids, dtype=np.int32)
        cursor = 0
        for idx in range(len(fb_texts)):
            steps = items[idx]
            if steps is None:
                r0, r1 = rust_map[idx]
                n = r1 - r0
                if n > 0:
                    out_ids[cursor : cursor + n] = rust_ids[r0:r1]
                    cursor += n
            else:
                for kind, val in steps:
                    if kind == 1:
                        out_ids[cursor] = val
                        cursor += 1
                    elif val >= 0:
                        g0, g1 = int(gap_offs[val]), int(gap_offs[val + 1])
                        n = g1 - g0
                        if n > 0:
                            out_ids[cursor : cursor + n] = gap_ids[g0:g1]
                            cursor += n
        return out_ids, out_offsets


def pack_bfd_arrow_table(table: pa.Table, seq_length: int, *, split_overflow: bool = False) -> pa.Table | None:
    """Pack a multi-column primitive-list Arrow table via C99 BFD, matching ``trl.data_utils._pack_bfd``."""
    if seq_length <= 0 or table.num_columns == 0:
        return None
    lib = _load_native_chat_pack_library()
    if lib is None:
        return None

    col_names = table.column_names
    col_arrays: list[pa.ListArray] = []
    elem_bytes: list[int] = []
    value_types: list[pa.DataType] = []

    for col in table.columns:
        arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
        if not isinstance(arr, pa.ListArray) or arr.null_count != 0:
            return None
        vt = arr.type.value_type
        if not pa.types.is_primitive(vt) or pa.types.is_boolean(vt) or vt.bit_width not in (8, 16, 32, 64):
            return None
        if arr.values.null_count != 0:
            return None
        col_arrays.append(arr)
        elem_bytes.append(vt.bit_width // 8)
        value_types.append(vt)

    first = col_arrays[0]
    for other in col_arrays[1:]:
        if other.offset != first.offset or not other.offsets.equals(first.offsets):
            return None

    num_rows = len(first)
    if num_rows == 0:
        empty_cols = [pa.array([], type=arr.type) for arr in col_arrays]
        empty_cols.append(_EMPTY_IDS_ARRAY)
        return pa.Table.from_arrays(empty_cols, names=[*col_names, "seq_lengths"])

    offsets_buf = first.offsets.buffers()[1]
    offsets_ptr = ctypes.cast(offsets_buf.address, ctypes.POINTER(ctypes.c_int32))
    val_ptrs = (ctypes.c_void_p * len(col_arrays))()
    for i, (arr, eb) in enumerate(zip(col_arrays, elem_bytes, strict=True)):
        vals = arr.values
        vbuf = vals.buffers()[1]
        val_ptrs[i] = vbuf.address + int(vals.offset) * eb if vbuf is not None and vbuf.size > 0 else 0
    eb_arr = (ctypes.c_int32 * len(elem_bytes))(*elem_bytes)

    res_ptr = lib.bpe_pack_bfd_columns(
        val_ptrs,
        eb_arr,
        len(col_arrays),
        offsets_ptr,
        int(first.offset),
        num_rows,
        int(seq_length),
        1 if split_overflow else 0,
    )
    if not res_ptr:
        return None

    res = res_ptr.contents
    num_bins = int(res.num_bins)
    num_frags = int(res.num_frags)
    num_ids = int(res.num_ids)
    if num_bins == 0:
        lib.bpe_multi_packed_result_free(res_ptr)
        empty_cols = [pa.array([], type=arr.type) for arr in col_arrays]
        empty_cols.append(_EMPTY_IDS_ARRAY)
        return pa.Table.from_arrays(empty_cols, names=[*col_names, "seq_lengths"])

    owner = _MultiPackedOwner(lib, res_ptr)
    offs_buf = pa.foreign_buffer(ctypes.addressof(res.offsets.contents), (num_bins + 1) * 4, base=owner)
    offs_arr = pa.Array.from_buffers(pa.int32(), num_bins + 1, [None, offs_buf])

    out_arrays: list[pa.Array] = []
    for i, (vt, eb) in enumerate(zip(value_types, elem_bytes, strict=True)):
        dbuf = pa.foreign_buffer(int(res.col_data[i]), num_ids * eb, base=owner) if num_ids > 0 else pa.py_buffer(b"")
        vals_arr = pa.Array.from_buffers(vt, num_ids, [None, dbuf])
        out_arrays.append(pa.ListArray.from_arrays(offs_arr, vals_arr))

    sq_offs_buf = pa.foreign_buffer(ctypes.addressof(res.seq_offsets.contents), (num_bins + 1) * 4, base=owner)
    sq_buf = (
        pa.foreign_buffer(ctypes.addressof(res.seq_lengths.contents), num_frags * 4, base=owner)
        if num_frags > 0
        else pa.py_buffer(b"")
    )
    sq_offs_arr = pa.Array.from_buffers(pa.int32(), num_bins + 1, [None, sq_offs_buf])
    sq_vals_arr = pa.Array.from_buffers(pa.int32(), num_frags, [None, sq_buf])
    out_arrays.append(pa.ListArray.from_arrays(sq_offs_arr, sq_vals_arr))
    return pa.Table.from_arrays(out_arrays, names=[*col_names, "seq_lengths"])


def pack_bfd_list_array(ids_array: pa.ListArray, seq_length: int, *, split_overflow: bool = False) -> pa.Table | None:
    """Pack one ``list<int32>`` Arrow array via C99 BFD matching ``trl.data_utils._pack_bfd`` bit-for-bit."""
    if seq_length <= 0 or not isinstance(ids_array, pa.ListArray):
        return None
    if ids_array.null_count != 0 or ids_array.type.value_type != pa.int32():
        return None
    values = ids_array.values
    if values.null_count != 0:
        return None
    lib = _load_any_native_library()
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


@contextlib.contextmanager
def pause_cyclic_gc():
    """Temporarily pause cyclic GC around acyclic native data paths so large live Gen-2 graphs do not stall them."""
    global _gc_pause_depth, _gc_was_enabled
    with _gc_pause_lock:
        if _gc_pause_depth == 0:
            _gc_was_enabled = gc.isenabled()
            if _gc_was_enabled:
                gc.disable()
        _gc_pause_depth += 1
    try:
        yield
    finally:
        with _gc_pause_lock:
            _gc_pause_depth -= 1
            if _gc_pause_depth == 0 and _gc_was_enabled:
                _gc_was_enabled = False
                gc.enable()


def finalize_chat_ids_chunks(
    chunk_ids: list[np.ndarray],
    chunk_offs: list[np.ndarray],
    *,
    bos_id: int,
    row_closer_id: np.ndarray | None,
    max_length: int,
    num_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compact kept chat rows across multiple encoded chunks in 2-pass multi-threaded C99 without concatenating."""
    lib = _load_native_chat_pack_library()
    if lib is None:
        return None
    if len(chunk_ids) != len(chunk_offs):
        raise ValueError("chunk_ids and chunk_offs must have the same length.")
    kept_chunks: list[tuple[np.ndarray, np.ndarray, int]] = []
    total_rows = 0
    for ids_arr, offs_arr in zip(chunk_ids, chunk_offs, strict=True):
        nr = len(offs_arr) - 1
        if nr <= 0:
            continue
        ids_c = np.ascontiguousarray(ids_arr, dtype=np.int32)
        offs_c = np.ascontiguousarray(offs_arr, dtype=np.int32)
        kept_chunks.append((ids_c, offs_c, nr))
        total_rows += nr
    if total_rows <= 0:
        return np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int32)
    closer_c: np.ndarray | None = None
    if row_closer_id is not None:
        closer_c = np.ascontiguousarray(row_closer_id, dtype=np.int32)
        if len(closer_c) != total_rows:
            raise ValueError(f"row_closer_id length ({len(closer_c)}) must match total_rows ({total_rows}).")

    num_chunks = len(kept_chunks)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    ids_ptrs = (c_i32_p * num_chunks)()
    offs_ptrs = (c_i32_p * num_chunks)()
    rows_arr = np.empty(num_chunks, dtype=np.int32)
    for idx, (ids_c, offs_c, nr) in enumerate(kept_chunks):
        ids_ptrs[idx] = ids_c.ctypes.data_as(c_i32_p) if len(ids_c) > 0 else c_i32_p()
        offs_ptrs[idx] = offs_c.ctypes.data_as(c_i32_p)
        rows_arr[idx] = nr
    closer_ptr = closer_c.ctypes.data_as(c_i32_p) if closer_c is not None else c_i32_p()

    out_kept_rows = ctypes.c_int32(0)
    out_kept_toks = ctypes.c_int64(0)
    c_max_length = min(int(max_length), 0x7FFFFFFF)
    rc = int(
        lib.bpe_plan_chat_ids_chunks(
            offs_ptrs,
            rows_arr.ctypes.data_as(c_i32_p),
            num_chunks,
            int(bos_id),
            closer_ptr,
            c_max_length,
            ctypes.byref(out_kept_rows),
            ctypes.byref(out_kept_toks),
        )
    )
    if rc < 0:
        raise OverflowError("Finalized chat token array exceeded int32 Arrow list offsets.")
    n_kept = int(out_kept_rows.value)
    n_toks = int(out_kept_toks.value)
    if n_kept == 0:
        return np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int32)
    out_ids = np.empty(n_toks, dtype=np.int32)
    out_offs = np.empty(n_kept + 1, dtype=np.int32)
    filled = int(
        lib.bpe_fill_chat_ids_chunks_mt(
            ids_ptrs,
            offs_ptrs,
            rows_arr.ctypes.data_as(c_i32_p),
            num_chunks,
            int(bos_id),
            closer_ptr,
            c_max_length,
            max(1, int(num_threads)),
            out_ids.ctypes.data_as(c_i32_p) if n_toks > 0 else c_i32_p(),
            out_offs.ctypes.data_as(c_i32_p),
        )
    )
    if filled < 0:
        raise OverflowError("Finalized chat token array exceeded int32 Arrow list offsets.")
    return out_ids, out_offs


def finalize_chat_ids_array(
    in_ids: np.ndarray,
    in_offs: np.ndarray,
    *,
    bos_id: int,
    row_closer_id: np.ndarray | None,
    max_length: int,
    num_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compact kept chat rows (`0 < len <= max_length`), optionally prepending ``bos_id`` and appending per-row closers."""
    return finalize_chat_ids_chunks(
        [in_ids],
        [in_offs],
        bos_id=bos_id,
        row_closer_id=row_closer_id,
        max_length=max_length,
        num_threads=num_threads,
    )


def build_chat_labels_array(
    ids: np.ndarray,
    offs: np.ndarray,
    *,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    include_marker: bool,
    eos_fallback_to_end: bool,
    turn_opener: int | None,
    inj_opener: int | None,
    inj_head: int | None,
    inj_closer: int | None,
    ignore_index: int,
    num_threads: int,
    bound_by_next_start: bool = True,
    train_on_last_assistant_only: bool = False,
    segment_closer: int | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build completion-only ``int32`` labels and per-row miss flags in C99 pthreads, bit-exact with span rules."""
    lib = _load_native_chat_pack_library()
    if lib is None:
        return None
    num_rows = len(offs) - 1
    offs_c = np.ascontiguousarray(offs, dtype=np.int32)
    ids_c = np.ascontiguousarray(ids, dtype=np.int32)
    total_ids = int(offs_c[num_rows]) if num_rows > 0 else 0
    out_labels = np.empty(total_ids, dtype=np.int32)
    out_miss = np.zeros(max(0, num_rows), dtype=np.uint8)
    if num_rows <= 0:
        return out_labels, out_miss
    if any(not (0 <= int(t) <= 0x7FFFFFFF) for t in response_token_ids):
        return None
    if any(not (0 <= int(t) <= 0x7FFFFFFF) for t in eos_token_ids):
        return None
    for opt_id in (turn_opener, inj_opener, inj_head, inj_closer, segment_closer):
        if opt_id is not None and not (0 <= int(opt_id) <= 0x7FFFFFFF):
            return None
    resp_arr = np.ascontiguousarray(response_token_ids, dtype=np.int32)
    eos_arr = np.ascontiguousarray(sorted(eos_token_ids), dtype=np.int32)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    rc = int(
        lib.bpe_build_chat_labels(
            ids_c.ctypes.data_as(c_i32_p) if total_ids > 0 else c_i32_p(),
            offs_c.ctypes.data_as(c_i32_p),
            num_rows,
            resp_arr.ctypes.data_as(c_i32_p) if len(resp_arr) > 0 else c_i32_p(),
            len(resp_arr),
            eos_arr.ctypes.data_as(c_i32_p) if len(eos_arr) > 0 else c_i32_p(),
            len(eos_arr),
            1 if include_marker else 0,
            1 if bound_by_next_start else 0,
            1 if eos_fallback_to_end else 0,
            1 if train_on_last_assistant_only else 0,
            -1 if turn_opener is None else int(turn_opener),
            -1 if inj_opener is None else int(inj_opener),
            -1 if inj_head is None else int(inj_head),
            -1 if inj_closer is None else int(inj_closer),
            -1 if segment_closer is None else int(segment_closer),
            int(ignore_index),
            int(num_threads),
            out_labels.ctypes.data_as(c_i32_p) if total_ids > 0 else c_i32_p(),
            out_miss.ctypes.data_as(c_u8_p),
        )
    )
    if rc != 0:
        raise MemoryError("Native C99 chat label construction failed.")
    return out_labels, out_miss


def _bytes_ptr(buf: bytes, keep_alive: list[Any]) -> tuple[int, int]:
    if not buf:
        return 0, 0
    arr = np.frombuffer(buf, dtype=np.uint8)
    keep_alive.append(buf)
    keep_alive.append(arr)
    return int(arr.ctypes.data), len(buf)


def _extract_muse_chat_arrow_descs_and_params(
    table: pa.Table,
    conv_field: str,
    template_params: dict[str, Any],
) -> tuple[list[_ChatArrowChunkDesc], _ChatRenderTemplateParams, list[Any]] | None:
    col = table.column(conv_field)
    descs: list[_ChatArrowChunkDesc] = []
    keep_alive: list[Any] = [col]
    for chunk in col.chunks:
        if len(chunk) == 0:
            continue
        if chunk.null_count != 0:
            return None
        ctype = chunk.type
        if pa.types.is_list(ctype):
            list_is_large = 0
        elif pa.types.is_large_list(ctype):
            list_is_large = 1
        else:
            return None
        struct_arr = chunk.values
        if not pa.types.is_struct(struct_arr.type) or struct_arr.null_count != 0:
            return None
        stype = struct_arr.type
        field_names = [stype.field(i).name for i in range(stype.num_fields)]
        if "role" not in field_names or "content" not in field_names:
            return None
        for fname in field_names:
            if fname not in ("role", "content") and struct_arr.field(fname).null_count != len(struct_arr):
                return None

        role_arr = struct_arr.field("role")
        content_arr = struct_arr.field("content")
        if pa.types.is_string(role_arr.type):
            role_is_large = 0
        elif pa.types.is_large_string(role_arr.type):
            role_is_large = 1
        else:
            return None
        if pa.types.is_string(content_arr.type):
            content_is_large = 0
        elif pa.types.is_large_string(content_arr.type):
            content_is_large = 1
        else:
            return None

        l_bufs = chunk.buffers()
        r_bufs = role_arr.buffers()
        c_bufs = content_arr.buffers()
        if len(l_bufs) < 2 or l_bufs[1] is None:
            return None
        keep_alive.extend((chunk, struct_arr, role_arr, content_arr, l_bufs, r_bufs, c_bufs))

        r_val = r_bufs[0].address if (role_arr.null_count > 0 and r_bufs[0] is not None) else 0
        c_val = c_bufs[0].address if (content_arr.null_count > 0 and c_bufs[0] is not None) else 0
        r_off = r_bufs[1].address if (len(r_bufs) > 1 and r_bufs[1] is not None) else 0
        r_dat = r_bufs[2].address if (len(r_bufs) > 2 and r_bufs[2] is not None) else 0
        c_off = c_bufs[1].address if (len(c_bufs) > 1 and c_bufs[1] is not None) else 0
        c_dat = c_bufs[2].address if (len(c_bufs) > 2 and c_bufs[2] is not None) else 0
        if len(struct_arr) > 0 and (r_off == 0 or c_off == 0):
            return None

        descs.append(
            _ChatArrowChunkDesc(
                list_offsets=l_bufs[1].address,
                list_is_large=list_is_large,
                list_arr_offset=chunk.offset,
                num_rows=len(chunk),
                role_offsets=r_off,
                role_data=r_dat,
                role_validity=r_val,
                role_is_large=role_is_large,
                role_arr_offset=role_arr.offset,
                content_offsets=c_off,
                content_data=c_dat,
                content_validity=c_val,
                content_is_large=content_is_large,
                content_arr_offset=content_arr.offset,
            )
        )

    bos_p, bos_l = _bytes_ptr(template_params["bos"], keep_alive)
    sbo_p, sbo_l = _bytes_ptr(template_params["strip_bos"], keep_alive)
    dsb_p, dsb_l = _bytes_ptr(template_params["default_sys_block"], keep_alive)
    pfj_p, pfj_l = _bytes_ptr(template_params["prefix_joined"], keep_alive)
    rsl_p, rsl_l = _bytes_ptr(template_params["rs_line"], keep_alive)
    smt_p, smt_l = _bytes_ptr(template_params["sys_meta"], keep_alive)
    spr_p, spr_l = _bytes_ptr(template_params["system_prompt"], keep_alive)

    c_params = _ChatRenderTemplateParams(
        mode=int(template_params["mode"]),
        add_generation_prompt=1 if template_params.get("add_generation_prompt") else 0,
        bos=bos_p,
        bos_len=bos_l,
        strip_bos=sbo_p,
        strip_bos_len=sbo_l,
        default_sys_block=dsb_p,
        default_sys_block_len=dsb_l,
        prefix_joined=pfj_p,
        prefix_joined_len=pfj_l,
        rs_line=rsl_p,
        rs_line_len=rsl_l,
        sys_meta=smt_p,
        sys_meta_len=smt_l,
        system_prompt=spr_p,
        system_prompt_len=spr_l,
    )
    return descs, c_params, keep_alive


def render_muse_chat_table_native(
    table: pa.Table,
    conv_field: str,
    template_params: dict[str, Any],
    *,
    num_threads: int = 1,
) -> tuple[pa.ChunkedArray, np.ndarray] | None:
    """Render plain Arrow ``list<struct<role, content>>`` Meta Muse chats across C99 pthreads, or return ``None``."""
    n_rows = table.num_rows
    if n_rows == 0:
        return pa.chunked_array([], type=pa.large_string()), np.empty(0, dtype=np.uint8)
    lib = _load_native_chat_pack_library()
    if lib is None:
        return None

    extracted = _extract_muse_chat_arrow_descs_and_params(table, conv_field, template_params)
    if extracted is None:
        return None
    descs, c_params, _keep_alive = extracted
    if not descs:
        return pa.chunked_array([], type=pa.large_string()), np.empty(0, dtype=np.uint8)

    desc_arr = (_ChatArrowChunkDesc * len(descs))(*descs)
    res_ptr = lib.bpe_render_muse_chat_arrow(desc_arr, len(descs), ctypes.byref(c_params), int(num_threads))
    if not res_ptr:
        raise MemoryError("Native C99 Meta Muse chat rendering failed to allocate result.")
    status = int(res_ptr.contents.status)
    if status != 0:
        lib.bpe_chat_render_result_free(res_ptr)
        if status == -1:
            raise MemoryError("Native C99 Meta Muse chat rendering ran out of memory.")
        return None

    owner = _ChatRenderOwner(lib, res_ptr)
    num_out = int(res_ptr.contents.num_out_chunks)
    text_chunks: list[pa.Array] = []
    flags_out = np.empty(n_rows, dtype=np.uint8)
    flag_pos = 0
    for idx in range(num_out):
        oc = res_ptr.contents.chunks[idx]
        oc_rows = int(oc.num_rows)
        if oc_rows <= 0:
            continue
        off_buf = pa.foreign_buffer(int(oc.offsets), (oc_rows + 1) * 8, base=owner)
        data_buf = (
            pa.foreign_buffer(int(oc.data), int(oc.total_bytes), base=owner)
            if oc.total_bytes > 0
            else pa.py_buffer(b"")
        )
        text_chunks.append(pa.Array.from_buffers(pa.large_string(), oc_rows, [None, off_buf, data_buf]))
        flag_view = np.ctypeslib.as_array((ctypes.c_uint8 * oc_rows).from_address(int(oc.flags)))
        flags_out[flag_pos : flag_pos + oc_rows] = flag_view
        flag_pos += oc_rows

    return pa.chunked_array(text_chunks, type=pa.large_string()), flags_out


def render_and_encode_muse_chat_table_native(
    table: pa.Table,
    conv_field: str,
    template_params: dict[str, Any],
    encoder: NativeBpeEncoder,
    backend: Any,
    *,
    max_length: int,
    num_threads: int = 1,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray] | None:
    """Fused 1-pass C99 Arrow Meta Muse chat render + BPE encode directly to per-worker ``int32`` token chunks
    (zero intermediate UTF-8 allocation and early stop past ``max_length``), or return ``None`` on template fallback."""
    n_rows = table.num_rows
    if n_rows == 0:
        return [], [], np.empty(0, dtype=np.uint8)
    lib = _load_native_chat_pack_library()
    ops_and_model = encoder.chat_encode_ops_and_model()
    if lib is None or ops_and_model is None:
        return None
    ops_ptr, model_ptr = ops_and_model

    extracted = _extract_muse_chat_arrow_descs_and_params(table, conv_field, template_params)
    if extracted is None:
        return None
    descs, c_params, _keep_alive = extracted
    if not descs:
        return [], [], np.empty(0, dtype=np.uint8)

    encode_flags = _BPE_FLAG_NO_INLINE_ADDED if getattr(backend, "encode_special_tokens", False) else 0
    if encode_flags == 0 and encoder.supports_muse_turn_preencode:
        encode_flags |= _BPE_FLAG_CHAT_PREENCODE
    c_max_len = int(max_length) if (0 < max_length < (1 << 30)) else 0
    desc_arr = (_ChatArrowChunkDesc * len(descs))(*descs)
    res_ptr = lib.bpe_render_and_encode_muse_chat_arrow(
        desc_arr,
        len(descs),
        ctypes.byref(c_params),
        ops_ptr,
        model_ptr,
        c_max_len,
        encode_flags,
        int(num_threads),
    )
    if not res_ptr:
        raise MemoryError("Native C99 fused Meta Muse chat encode failed to allocate result.")
    status = int(res_ptr.contents.status)
    if status != 0:
        lib.bpe_chat_encode_result_free(res_ptr)
        if status == -1:
            raise MemoryError("Native C99 fused Meta Muse chat encode ran out of memory.")
        if status == -3:
            raise OverflowError("Native C99 fused Meta Muse chat encode exceeded 32-bit chunk offset limit.")
        return None

    owner = _ChatEncodeOwner(lib, res_ptr)
    num_out = int(res_ptr.contents.num_out_chunks)
    total_fallbacks = int(res_ptr.contents.total_fallbacks)

    fb_encoded: list[list[int]] = []
    if total_fallbacks > 0:
        fb_texts: list[str] = []
        for idx in range(num_out):
            oc = res_ptr.contents.chunks[idx]
            fb_n = int(oc.fb_count)
            if fb_n <= 0:
                continue
            fb_offs = np.ctypeslib.as_array((ctypes.c_int64 * (fb_n + 1)).from_address(int(oc.fb_text_offs)))
            fb_bytes = (
                ctypes.string_at(int(oc.fb_text_data), int(oc.fb_text_bytes)) if int(oc.fb_text_bytes) > 0 else b""
            )
            for j in range(fb_n):
                fb_texts.append(fb_bytes[int(fb_offs[j]) : int(fb_offs[j + 1])].decode("utf-8"))
        encode_fn = getattr(backend, "encode_batch_fast", backend.encode_batch)
        fb_encoded = [enc.ids for enc in encode_fn(fb_texts, add_special_tokens=False)]

    chunk_ids: list[np.ndarray] = []
    chunk_offs: list[np.ndarray] = []
    flags_out = np.empty(n_rows, dtype=np.uint8)
    flag_pos = 0
    fb_cursor = 0
    total_tokens = 0
    for idx in range(num_out):
        oc = res_ptr.contents.chunks[idx]
        oc_rows = int(oc.num_rows)
        if oc_rows <= 0:
            continue
        flag_view = np.ctypeslib.as_array((ctypes.c_uint8 * oc_rows).from_address(int(oc.flags)))
        flags_out[flag_pos : flag_pos + oc_rows] = flag_view

        offs_buf = pa.foreign_buffer(int(oc.offsets), (oc_rows + 1) * 4, base=owner)
        offs_arr = np.frombuffer(offs_buf, dtype=np.int32)
        oc_total_ids = int(oc.total_ids)
        ids_arr = (
            np.frombuffer(pa.foreign_buffer(int(oc.ids), oc_total_ids * 4, base=owner), dtype=np.int32)
            if oc_total_ids > 0
            else np.empty(0, dtype=np.int32)
        )

        fb_n = int(oc.fb_count)
        if fb_n == 0:
            total_tokens += oc_total_ids
            chunk_ids.append(ids_arr)
            chunk_offs.append(offs_arr)
        else:
            fb_rows_arr = np.ctypeslib.as_array((ctypes.c_int32 * fb_n).from_address(int(oc.fb_local_row)))
            fb_slice = fb_encoded[fb_cursor : fb_cursor + fb_n]
            fb_cursor += fb_n
            extra = sum(len(t) for t in fb_slice)
            new_total = oc_total_ids + extra
            if new_total > (1 << 31) - 16:
                raise OverflowError("Encoded chat slice exceeded int32 Arrow list offsets.")
            spliced_ids = np.empty(new_total, dtype=np.int32)
            spliced_offs = np.empty(oc_rows + 1, dtype=np.int32)
            spliced_offs[0] = 0
            prev_r = 0
            w_pos = 0
            for j in range(fb_n):
                r = int(fb_rows_arr[j])
                if r > prev_r:
                    s0 = int(offs_arr[prev_r])
                    s1 = int(offs_arr[r])
                    span = s1 - s0
                    if span > 0:
                        spliced_ids[w_pos : w_pos + span] = ids_arr[s0:s1]
                    spliced_offs[prev_r + 1 : r + 1] = offs_arr[prev_r + 1 : r + 1] + (w_pos - s0)
                    w_pos += span
                toks = fb_slice[j]
                tlen = len(toks)
                if tlen > 0:
                    spliced_ids[w_pos : w_pos + tlen] = np.asarray(toks, dtype=np.int32)
                    w_pos += tlen
                if c_max_len > 0 and tlen > c_max_len:
                    flags_out[flag_pos + r] = 0
                spliced_offs[r + 1] = w_pos
                prev_r = r + 1
            if prev_r < oc_rows:
                s0 = int(offs_arr[prev_r])
                s1 = int(offs_arr[oc_rows])
                span = s1 - s0
                if span > 0:
                    spliced_ids[w_pos : w_pos + span] = ids_arr[s0:s1]
                spliced_offs[prev_r + 1 : oc_rows + 1] = offs_arr[prev_r + 1 : oc_rows + 1] + (w_pos - s0)
                w_pos += span
            total_tokens += w_pos
            chunk_ids.append(spliced_ids)
            chunk_offs.append(spliced_offs)
        flag_pos += oc_rows

    if total_tokens > (1 << 31) - 16:
        raise OverflowError("Encoded chat slice exceeded int32 Arrow list offsets.")
    return chunk_ids, chunk_offs, flags_out


def pack_bfd_chat_chunks(
    chunk_ids: list[np.ndarray],
    chunk_offs: list[np.ndarray],
    *,
    bos_id: int,
    row_closer_id: np.ndarray | None,
    max_length: int,
    seq_length: int,
    split_overflow: bool,
    pack_batch_rows: int,
    num_threads: int = 1,
) -> tuple[pa.Table, int] | None:
    """Filter, optionally add BOS/closer, and BFD-pack multi-chunk chat ``int32`` arrays directly in C99 pthreads,
    returning ``(packed_table, kept_rows)`` zero-copy via ``pa.foreign_buffer`` or ``None`` on fallback."""
    if not chunk_ids or max_length <= 0 or seq_length < max_length or pack_batch_rows <= 0:
        return None
    lib = _load_native_chat_pack_library()
    if lib is None:
        return None

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    num_chunks = len(chunk_ids)
    ids_ptrs = (c_i32_p * num_chunks)()
    offs_ptrs = (c_i32_p * num_chunks)()
    chunk_rows = np.empty(num_chunks, dtype=np.int32)
    keep_alive: list[np.ndarray] = []
    for idx, (ids_arr, offs_arr) in enumerate(zip(chunk_ids, chunk_offs, strict=True)):
        ids_c = np.ascontiguousarray(ids_arr, dtype=np.int32)
        offs_c = np.ascontiguousarray(offs_arr, dtype=np.int32)
        keep_alive.append(ids_c)
        keep_alive.append(offs_c)
        ids_ptrs[idx] = ids_c.ctypes.data_as(c_i32_p) if ids_c.size > 0 else c_i32_p()
        offs_ptrs[idx] = offs_c.ctypes.data_as(c_i32_p)
        chunk_rows[idx] = len(offs_c) - 1

    closer_c = np.ascontiguousarray(row_closer_id, dtype=np.int32) if row_closer_id is not None else None
    closer_ptr = closer_c.ctypes.data_as(c_i32_p) if closer_c is not None else c_i32_p()
    res_ptr = lib.bpe_pack_bfd_chat_chunks_mt(
        ids_ptrs,
        offs_ptrs,
        chunk_rows.ctypes.data_as(c_i32_p),
        num_chunks,
        int(bos_id),
        closer_ptr,
        int(max_length),
        int(seq_length),
        1 if split_overflow else 0,
        int(pack_batch_rows),
        int(num_threads),
    )
    if not res_ptr:
        return None

    res = res_ptr.contents
    num_bins = int(res.num_bins)
    num_frags = int(res.num_frags)
    num_ids = int(res.num_ids)
    kept_rows = int(res.kept_rows)
    if num_bins == 0:
        lib.bpe_chat_packed_result_free(res_ptr)
        empty = pa.Table.from_arrays([_EMPTY_IDS_ARRAY, _EMPTY_IDS_ARRAY], names=["input_ids", "seq_lengths"])
        return empty, kept_rows

    owner = _ChatPackedOwner(lib, res_ptr)
    offs_buf = pa.foreign_buffer(ctypes.addressof(res.offsets.contents), (num_bins + 1) * 4, base=owner)
    ids_buf = (
        pa.foreign_buffer(ctypes.addressof(res.ids.contents), num_ids * 4, base=owner)
        if num_ids > 0
        else pa.py_buffer(b"")
    )
    sq_offs_buf = pa.foreign_buffer(ctypes.addressof(res.seq_offsets.contents), (num_bins + 1) * 4, base=owner)
    sq_buf = (
        pa.foreign_buffer(ctypes.addressof(res.seq_lengths.contents), num_frags * 4, base=owner)
        if num_frags > 0
        else pa.py_buffer(b"")
    )
    offs_arr = pa.Array.from_buffers(pa.int32(), num_bins + 1, [None, offs_buf])
    ids_pa = pa.ListArray.from_arrays(offs_arr, pa.Array.from_buffers(pa.int32(), num_ids, [None, ids_buf]))
    sq_offs_arr = pa.Array.from_buffers(pa.int32(), num_bins + 1, [None, sq_offs_buf])
    sq_pa = pa.ListArray.from_arrays(sq_offs_arr, pa.Array.from_buffers(pa.int32(), num_frags, [None, sq_buf]))
    return pa.Table.from_arrays([ids_pa, sq_pa], names=["input_ids", "seq_lengths"]), kept_rows


_JSON_WS = frozenset(b" \t\n\r")
_MAX_PREPARSED_META_BYTES = 4 * 1024 * 1024


def _preparse_json_metadata_tail(
    raw_json: bytes | mmap.mmap,
) -> tuple[int, int, int, int, dict[str, Any]] | None:
    """Locate ``vocab``/``merges`` spans in pure Python (while C compiles) and validate stripped JSON."""
    n = len(raw_json)
    if n < 32:
        return None
    # Locate the EOF `] } }` delimiter matching C's `locate_eof_merges_end`.
    p = n
    while p > 0 and raw_json[p - 1] in _JSON_WS:
        p -= 1
    if p <= 0 or raw_json[p - 1] != ord("}"):
        return None
    p -= 1
    while p > 0 and raw_json[p - 1] in _JSON_WS:
        p -= 1
    if p <= 0 or raw_json[p - 1] != ord("}"):
        return None
    p -= 1
    while p > 0 and raw_json[p - 1] in _JSON_WS:
        p -= 1
    if p <= 0 or raw_json[p - 1] != ord("]"):
        return None
    m1 = p

    model_pos = raw_json.find(b'"model"')
    if model_pos < 0:
        return None
    vocab_key = raw_json.find(b'"vocab"', model_pos + 7)
    if vocab_key < 0:
        return None
    q = vocab_key + 7
    while q < n and raw_json[q] in _JSON_WS:
        q += 1
    if q >= n or raw_json[q] != ord(":"):
        return None
    q += 1
    while q < n and raw_json[q] in _JSON_WS:
        q += 1
    if q >= n or raw_json[q] != ord("{"):
        return None
    v0 = q

    search = v0 + 1
    v1 = -1
    m0 = -1
    while search < m1:
        merges_key = raw_json.find(b'"merges"', search, m1)
        if merges_key < 0:
            return None
        b = merges_key
        while b > v0 and raw_json[b - 1] in _JSON_WS:
            b -= 1
        if b <= v0 or raw_json[b - 1] != ord(","):
            search = merges_key + 8
            continue
        b -= 1
        while b > v0 and raw_json[b - 1] in _JSON_WS:
            b -= 1
        if b <= v0 or raw_json[b - 1] != ord("}"):
            search = merges_key + 8
            continue
        f = merges_key + 8
        while f < m1 and raw_json[f] in _JSON_WS:
            f += 1
        if f >= m1 or raw_json[f] != ord(":"):
            search = merges_key + 8
            continue
        f += 1
        while f < m1 and raw_json[f] in _JSON_WS:
            f += 1
        if f >= m1 or raw_json[f] != ord("["):
            search = merges_key + 8
            continue
        v1 = b
        m0 = f
        break
    if v1 <= v0 or m0 <= v1 or m1 <= m0:
        return None
    if n - (v1 - v0) - (m1 - m0) > _MAX_PREPARSED_META_BYTES:
        return None

    try:
        with pause_cyclic_gc():
            meta = json.loads(_strip_large_fields(raw_json, v0, v1, m0, m1))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(meta, dict):
        return None
    model_obj = meta.get("model")
    if not isinstance(model_obj, dict) or model_obj.get("vocab") != {} or model_obj.get("merges") != []:
        return None
    return v0, v1, m0, m1, meta


def _parse_json_metadata(
    lib: _SplitBpeLibs | ctypes.CDLL, raw_json: bytes | mmap.mmap, *, allow_tail_fast: bool = True
) -> tuple[np.ndarray, int, int, int, int, dict[str, Any]] | None:
    """Locate ``vocab``/``merges`` spans in C and parse the tiny stripped JSON metadata."""
    builder_lib = _get_builder_lib(lib)
    raw_arr = np.frombuffer(raw_json, dtype=np.uint8)
    base_addr = int(raw_arr.ctypes.data)

    v0, v1 = ctypes.c_size_t(0), ctypes.c_size_t(0)
    m0, m1 = ctypes.c_size_t(0), ctypes.c_size_t(0)
    rc = builder_lib.bpe_locate_model_fields(
        base_addr,
        len(raw_json),
        ctypes.byref(v0),
        ctypes.byref(v1),
        ctypes.byref(m0),
        ctypes.byref(m1),
        1 if allow_tail_fast else 0,
    )
    if rc != 0:
        return None

    try:
        with pause_cyclic_gc():
            meta = json.loads(_strip_large_fields(raw_json, v0.value, v1.value, m0.value, m1.value))
    except (ValueError, UnicodeDecodeError):
        return None
    return raw_arr, v0.value, v1.value, m0.value, m1.value, meta


def _build_from_parsed(
    lib: _SplitBpeLibs | ctypes.CDLL,
    raw_arr: np.ndarray,
    v0: int,
    v1: int,
    m0: int,
    m1: int,
    meta: dict[str, Any],
    num_threads: int,
    *,
    precomputed_spec: tuple[int, bool, bool, list[bytes], list[int], int, int] | None = None,
    pause_gc: bool = True,
) -> NativeBpeEncoder | None:
    """Construct :class:`NativeBpeEncoder` from already-located JSON spans and parsed metadata."""
    with pause_cyclic_gc() if pause_gc else contextlib.nullcontext():
        spec = precomputed_spec if precomputed_spec is not None else _detect_spec(meta)
        if spec is None:
            return None
        regex_mode, ignore_merges, has_nfc, added_bytes, added_ids, num_vocab_added, inline_simple_added = spec
        if not _lib_supports_cap(lib, regex_mode, has_nfc, ignore_merges):
            if isinstance(lib, _SplitBpeLibs):
                lib.wait_runtime()
            lib = _load_native_library_for(family_key=0, has_nfc=True, needs_direct=True)
            if lib is None:
                return None
        builder_lib = _get_builder_lib(lib)

        added_offsets = np.empty(len(added_bytes) + 1, dtype=np.int32)
        added_offsets[0] = 0
        pos = 0
        for idx, token_bytes in enumerate(added_bytes):
            pos += len(token_bytes)
            added_offsets[idx + 1] = pos
        added_ids_arr = np.asarray(added_ids, dtype=np.int32)
        added_blob = b"".join(added_bytes)
        added_arr = np.frombuffer(added_blob, dtype=np.uint8)
        added_addr = int(added_arr.ctypes.data) if len(added_arr) > 0 else 0
        added_ids_ptr = (
            added_ids_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if len(added_ids_arr) > 0
            else ctypes.POINTER(ctypes.c_int32)()
        )
        base_addr = int(raw_arr.ctypes.data)

        # Leave 2 cores uncontended for the in-flight -O2 runtime encoder/snappy compile + link.
        model_threads = (
            max(1, num_threads - 2)
            if isinstance(lib, _SplitBpeLibs) and not lib.is_runtime_ready() and num_threads >= 4
            else num_threads
        )
        model_ptr = builder_lib.bpe_model_create(
            base_addr + v0,
            v1 - v0,
            base_addr + m0,
            m1 - m0,
            regex_mode,
            1 if ignore_merges else 0,
            1 if has_nfc else 0,
            added_addr,
            added_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            added_ids_ptr,
            len(added_bytes),
            num_vocab_added,
            inline_simple_added,
            model_threads,
        )
        if not model_ptr:
            if isinstance(lib, _SplitBpeLibs):
                lib.wait_runtime()
            return None
        supports_muse_preenc = False
        if not has_nfc and inline_simple_added == 1 and added_bytes and all(tid >= 0 for tid in added_ids):
            added_set = set(added_bytes)
            if all(d in added_set for d in _MUSE_TURN_DELIMS):
                supports_muse_preenc = all(
                    not (
                        tok not in _MUSE_TURN_DELIMS
                        and (tok.startswith(_MUSE_TURN_DELIMS) or tok.endswith(_MUSE_BOUNDARY_BAD_SUFFIXES))
                    )
                    for tok in added_bytes
                )
        return NativeBpeEncoder(
            lib,
            int(model_ptr),
            lambda m=meta, rm=regex_mode, hn=has_nfc: _build_fallback_plan(m, regex_mode=rm, has_nfc=hn),
            supports_muse_turn_preencode=supports_muse_preenc,
        )


def _snapshot_backend_meta(backend: Any) -> tuple[dict[int, Any], bool] | None:
    """Snapshot Rust backend added tokens and normalizer presence so it can overlap C compilation."""
    try:
        return backend.get_added_tokens_decoder(), backend.normalizer is None
    except Exception:
        return None


def _backend_matches_disk_meta(
    backend: Any, meta: dict[str, Any], *, snapshot: tuple[dict[int, Any], bool] | None = None
) -> bool:
    """Verify an in-memory Rust ``tokenizers.Tokenizer`` has not diverged from disk ``tokenizer.json`` metadata."""
    try:
        disk_added = meta.get("added_tokens") or []
        if snapshot is not None:
            mem_added, mem_norm_is_none = snapshot
        else:
            mem_added = backend.get_added_tokens_decoder()
            mem_norm_is_none = backend.normalizer is None
        if len(mem_added) != len(disk_added):
            return False
        for entry in disk_added:
            tid = entry.get("id")
            tok = mem_added.get(tid)
            if tok is None or tok.content != entry.get("content"):
                return False
        disk_norm = meta.get("normalizer")
        return (disk_norm is None) == mem_norm_is_none
    except Exception:
        return False


def _build_with_tail_fallback(
    lib: _SplitBpeLibs | ctypes.CDLL,
    raw_json: bytes | mmap.mmap,
    threads: int,
    *,
    backend: Any = None,
    snapshot: tuple[dict[int, Any], bool] | None = None,
    preparsed: tuple[int, int, int, int, dict[str, Any]] | None = None,
    precomputed_spec: tuple[int, bool, bool, list[bytes], list[int], int, int] | None = None,
    pause_gc: bool = True,
) -> tuple[NativeBpeEncoder, dict[str, Any]] | None:
    """Build from ``raw_json`` using the O(1) merges tail fast path, falling back to full scan if spans differ."""
    prev_spans: tuple[int, int, int, int] | None = None
    for allow_tail_fast in (True, False):
        if allow_tail_fast and preparsed is not None:
            v0, v1, m0, m1, meta = preparsed
            raw_arr = np.frombuffer(raw_json, dtype=np.uint8)
        else:
            parsed = _parse_json_metadata(lib, raw_json, allow_tail_fast=allow_tail_fast)
            if parsed is None:
                continue
            raw_arr, v0, v1, m0, m1, meta = parsed
        if not allow_tail_fast and prev_spans == (v0, v1, m0, m1):
            return None
        prev_spans = (v0, v1, m0, m1)
        if backend is not None and not _backend_matches_disk_meta(backend, meta, snapshot=snapshot):
            if allow_tail_fast:
                continue
            return None
        encoder = _build_from_parsed(
            lib,
            raw_arr,
            v0,
            v1,
            m0,
            m1,
            meta,
            threads,
            precomputed_spec=precomputed_spec if (allow_tail_fast and preparsed is not None) else None,
            pause_gc=pause_gc,
        )
        if encoder is not None:
            return encoder, meta
    return None


def build_native_bpe_encoder_from_json(
    raw_json: bytes, *, num_threads: int | None = None
) -> tuple[NativeBpeEncoder, dict[str, Any]] | None:
    """Build a :class:`NativeBpeEncoder` directly from raw ``tokenizer.json`` bytes and return ``(encoder, meta)``."""
    family_key, has_nfc = peek_bpe_family_from_bytes(raw_json)
    needs_direct = peek_bpe_needs_direct_from_bytes(raw_json)
    lib = _load_native_library_for(family_key=family_key, has_nfc=has_nfc, needs_direct=needs_direct)
    if lib is None:
        return None
    threads = num_threads if num_threads is not None else max(1, min(16, available_cpu_count()))
    built = _build_with_tail_fallback(lib, raw_json, threads)
    if built is None and isinstance(lib, _SplitBpeLibs):
        lib.wait_runtime()
    return built


def build_native_bpe_encoder(
    backend: Any, *, tokenizer_file: str | None = None, num_threads: int | None = None
) -> NativeBpeEncoder | None:
    """Build a :class:`NativeBpeEncoder` for ``backend`` when structurally supported, else ``None``."""
    if backend is None:
        return None

    threads = num_threads if num_threads is not None else max(1, min(16, available_cpu_count()))

    # Fast path: read unmodified local tokenizer.json via zero-copy mmap to avoid Rust->JSON serialization.
    if tokenizer_file and os.path.isfile(tokenizer_file):
        backend_snap: tuple[dict[int, Any], bool] | None = None
        disk_json = _mmap_file_readonly(tokenizer_file) or b""
        preparsed: tuple[int, int, int, int, dict[str, Any]] | None = None
        pre_spec: tuple[int, bool, bool, list[bytes], list[int], int, int] | None = None
        try:
            fam, nfc = peek_bpe_family_from_bytes(disk_json) if disk_json else (0, True)
            needs_direct = peek_bpe_needs_direct_from_bytes(disk_json) if disk_json else True
            if _find_cached_lib(*_normalize_family_cap(fam, nfc), needs_direct) is None and disk_json:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    lib_future = pool.submit(_load_native_library_for, fam, nfc, needs_direct)
                    backend_snap = _snapshot_backend_meta(backend)
                    preparsed = _preparse_json_metadata_tail(disk_json)
                    if preparsed is not None:
                        with pause_cyclic_gc():
                            pre_spec = _detect_spec(preparsed[4])
                    lib = lib_future.result()
            else:
                lib = _load_native_library_for(family_key=fam, has_nfc=nfc, needs_direct=needs_direct)
            if lib is None:
                return None
            if disk_json:
                built = _build_with_tail_fallback(
                    lib,
                    disk_json,
                    threads,
                    backend=backend,
                    snapshot=backend_snap,
                    preparsed=preparsed,
                    precomputed_spec=pre_spec,
                )
                if built is not None:
                    encoder, _meta = built
                    try:
                        if encoder.vocab_size == backend.get_vocab_size(with_added_tokens=True):
                            return encoder
                    except Exception:
                        pass
                    encoder.close()
        finally:
            _close_json_buffer(disk_json)
        try:
            raw_json = backend.to_str().encode("utf-8")
        except Exception:
            if isinstance(lib, _SplitBpeLibs):
                lib.wait_runtime()
            return None
    elif _native_lib is None and not _native_libs:
        # Overlap first-time C compilation with Rust backend JSON serialization on cold launches.
        with ThreadPoolExecutor(max_workers=2) as pool:
            lib_future = pool.submit(_load_native_library)
            try:
                raw_json = backend.to_str().encode("utf-8")
            except Exception:
                abandoned = lib_future.result()
                if isinstance(abandoned, _SplitBpeLibs):
                    abandoned.wait_runtime()
                return None
            lib = lib_future.result()
        if lib is None:
            return None
    else:
        try:
            raw_json = backend.to_str().encode("utf-8")
        except Exception:
            return None
        fam, nfc = peek_bpe_family_from_bytes(raw_json)
        needs_direct = peek_bpe_needs_direct_from_bytes(raw_json)
        lib = _load_native_library_for(family_key=fam, has_nfc=nfc, needs_direct=needs_direct)
        if lib is None:
            return None

    built = _build_with_tail_fallback(lib, raw_json, threads)
    if built is None and isinstance(lib, _SplitBpeLibs):
        lib.wait_runtime()
    return built[0] if built is not None else None


def _extract_token_str(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    if isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, str) and content:
            return content
    return None


class _FullTokenizerHolder:
    """Acyclic lazy holder for a full HF tokenizer shared by :class:`DirectTextTokenizer` and its backend."""

    def __init__(self, loader: Callable[[], Any]) -> None:
        self._loader = loader
        self._tokenizer: Any | None = None
        self._lock = threading.Lock()

    def get(self) -> Any:
        if self._tokenizer is not None:
            return self._tokenizer
        with self._lock:
            if self._tokenizer is None:
                self._tokenizer = self._loader()
            return self._tokenizer


class _LazyRustBackend:
    """Thread-safe lazy ``tokenizers.Tokenizer`` materialized from raw JSON bytes only on a rare fallback."""

    def __init__(
        self,
        raw_json: bytes | mmap.mmap,
        *,
        full_holder: _FullTokenizerHolder | None = None,
        before_close_raw: Callable[[], Any] | None = None,
    ) -> None:
        self._raw_json: bytes | mmap.mmap = raw_json
        self._full_holder = full_holder
        self._before_close_raw = before_close_raw
        self._backend: Any | None = None
        self._lock = threading.Lock()
        self.padding = None
        self.truncation = None
        self.encode_special_tokens = False

    def close(self) -> None:
        if self._before_close_raw is not None:
            self._before_close_raw()
        with self._lock:
            buf = self._raw_json
            self._raw_json = b""
            _close_json_buffer(buf)

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return self._materialize().get_vocab_size(with_added_tokens=with_added_tokens)

    def encode_batch_fast(self, texts: list[str], *, add_special_tokens: bool = False) -> Any:
        tok = self._materialize()
        encode_fn = getattr(tok, "encode_batch_fast", tok.encode_batch)
        return encode_fn(texts, add_special_tokens=add_special_tokens)

    def encode_batch(self, texts: list[str], *, add_special_tokens: bool = False) -> Any:
        return self._materialize().encode_batch(texts, add_special_tokens=add_special_tokens)

    def to_str(self, pretty: bool = False) -> str:
        """Return the serialized backend JSON matching HF ``AutoTokenizer`` when a full loader was supplied."""
        if self._full_holder is not None:
            full_tok = self._full_holder.get()
            full_backend = getattr(full_tok, "backend_tokenizer", None)
            if full_backend is not None:
                return full_backend.to_str(pretty=pretty)
        return self._materialize().to_str(pretty=pretty)

    def _materialize(self) -> Any:
        if self._backend is not None:
            return self._backend
        if self._before_close_raw is not None:
            self._before_close_raw()
        with self._lock:
            if self._backend is None:
                raw_bytes = bytes(self._raw_json) if isinstance(self._raw_json, mmap.mmap) else self._raw_json
                tok = RustTokenizer.from_buffer(raw_bytes)
                if tok.padding is not None:
                    tok.no_padding()
                if tok.truncation is not None:
                    tok.no_truncation()
                if getattr(tok, "encode_special_tokens", False):
                    tok.encode_special_tokens = False
                self._backend = tok
                buf = self._raw_json
                self._raw_json = b""
                _close_json_buffer(buf)
            return self._backend


class _PendingDirectEncoder:
    """Background holder joining cold C99 BPE compilation and table construction off the main thread."""

    def __init__(
        self,
        lib_future: Any,
        lib_pool: ThreadPoolExecutor,
        raw_json: bytes | mmap.mmap,
        threads: int,
        preparsed: tuple[int, int, int, int, dict[str, Any]],
        pre_spec: tuple[int, bool, bool, list[bytes], list[int], int, int],
    ) -> None:
        self._result: NativeBpeEncoder | None = None
        self._done = False
        self._lock = threading.Lock()

        def _worker() -> None:
            enc: NativeBpeEncoder | None = None
            lib: Any = None
            try:
                lib = lib_future.result()
                if lib is not None:
                    built = _build_with_tail_fallback(
                        lib,
                        raw_json,
                        threads,
                        preparsed=preparsed,
                        precomputed_spec=pre_spec,
                        pause_gc=False,
                    )
                    if built is not None:
                        enc = built[0]
            except Exception:
                enc = None
            finally:
                if enc is None and isinstance(lib, _SplitBpeLibs):
                    with contextlib.suppress(Exception):
                        lib.wait_runtime()
                with contextlib.suppress(Exception):
                    lib_pool.shutdown(wait=True)
                self._result = enc

        self._thread = threading.Thread(target=_worker, name="halo-bpe-init", daemon=True)
        self._thread.start()

    def resolve(self) -> NativeBpeEncoder | None:
        with self._lock:
            if not self._done:
                self._thread.join()
                self._done = True
            return self._result


class DirectTextTokenizer:
    """Lightweight text-only tokenizer backed by :class:`NativeBpeEncoder` and a lazy Rust fallback."""

    def __init__(
        self,
        *,
        name_or_path: str,
        native_encoder: NativeBpeEncoder | None,
        raw_json: bytes | mmap.mmap,
        eos_token: str,
        eos_token_id: int,
        pad_token: str,
        bos_token: str | None,
        pad_token_id: int | None = None,
        bos_token_id: int | None = None,
        full_tokenizer_loader: Callable[[], Any] | None = None,
        pending_encoder: _PendingDirectEncoder | None = None,
    ) -> None:
        self.name_or_path = name_or_path
        self._native_encoder: NativeBpeEncoder | None = native_encoder
        self._pending_encoder: _PendingDirectEncoder | None = pending_encoder
        self._encoder_lock = threading.Lock()
        self._full_holder = _FullTokenizerHolder(full_tokenizer_loader) if full_tokenizer_loader is not None else None
        self.backend_tokenizer = _LazyRustBackend(
            raw_json,
            full_holder=self._full_holder,
            before_close_raw=pending_encoder.resolve if pending_encoder is not None else None,
        )
        self.eos_token = eos_token
        self.eos_token_id = eos_token_id
        self.pad_token = pad_token
        self.pad_token_id = eos_token_id if pad_token_id is None else pad_token_id
        self.bos_token = bos_token
        self.bos_token_id = bos_token_id
        if self._full_holder is None:
            self.chat_template = None
        self.split_special_tokens = False

    @property
    def is_native_encoder_pending(self) -> bool:
        return self._pending_encoder is not None

    @property
    def native_encoder(self) -> NativeBpeEncoder | None:
        with self._encoder_lock:
            pending = self._pending_encoder
            if pending is not None:
                self._native_encoder = pending.resolve()
                self._pending_encoder = None
            return self._native_encoder

    def __len__(self) -> int:
        enc = self.native_encoder
        if enc is not None:
            return enc.vocab_size
        return self.backend_tokenizer.get_vocab_size()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._full_holder is None:
            raise TypeError("DirectTextTokenizer without a full_tokenizer_loader is not callable")
        return self._full_holder.get()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if self._full_holder is None:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute {name!r}")
        return getattr(self._full_holder.get(), name)

    def close(self) -> None:
        try:
            enc = self.native_encoder
            if enc is not None:
                enc.close()
        finally:
            self.backend_tokenizer.close()


def load_direct_text_tokenizer(
    model_dir: str,
    *,
    num_threads: int | None = None,
    full_tokenizer_loader: Callable[[], Any] | None = None,
) -> DirectTextTokenizer | None:
    """Load a local ByteLevel-BPE tokenizer directly from ``tokenizer.json`` for raw-text bakes, else ``None``."""
    if not os.path.isdir(model_dir):
        return None
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    tok_cfg_path = os.path.join(model_dir, "tokenizer_config.json")
    if not os.path.isfile(tok_json_path) or not os.path.isfile(tok_cfg_path):
        return None
    if os.path.isfile(os.path.join(model_dir, "added_tokens.json")):
        return None

    try:
        cfg_bytes = Path(tok_cfg_path).read_bytes()
    except OSError:
        return None

    # Overlap cold C99 BPE compilation with parsing tokenizer_config.json and mmap-opening tokenizer.json.
    lib_pool: ThreadPoolExecutor | None = None
    lib_future: Any = None
    raw_json: bytes | mmap.mmap | None = None
    transfer_raw_json = False
    try:
        raw_json = _mmap_file_readonly(tok_json_path)
        if raw_json is None:
            return None
        fam, nfc = peek_bpe_family_from_bytes(raw_json)
        needs_direct = peek_bpe_needs_direct_from_bytes(raw_json)
        if (
            fam != 0
            and _load_native_library is _DEFAULT_LOAD_NATIVE_LIBRARY
            and b'"auto_map"' not in cfg_bytes
            and b'"MistralCommonBackend"' not in cfg_bytes
            and _find_cached_lib(*_normalize_family_cap(fam, nfc), needs_direct) is None
        ):
            lib_pool = ThreadPoolExecutor(max_workers=1)
            lib_future = lib_pool.submit(_load_native_library_for, fam, nfc, needs_direct)
        try:
            with pause_cyclic_gc():
                tok_cfg = json.loads(cfg_bytes)
        except ValueError:
            return None
        if not isinstance(tok_cfg, dict):
            return None
        if "auto_map" in tok_cfg or tok_cfg.get("split_special_tokens", False):
            return None
        if tok_cfg.get("tokenizer_class") == "MistralCommonBackend":
            return None

        eos_token = _extract_token_str(tok_cfg.get("eos_token"))
        pad_token = _extract_token_str(tok_cfg.get("pad_token"))
        bos_token = _extract_token_str(tok_cfg.get("bos_token"))
        unk_token = _extract_token_str(tok_cfg.get("unk_token"))
        extra_specials: list[str] = []
        for key in ("additional_special_tokens", "extra_special_tokens"):
            raw_list = tok_cfg.get(key)
            raw_items = raw_list.values() if isinstance(raw_list, dict) else raw_list
            if isinstance(raw_list, (list, dict)):
                for item in raw_items:
                    tok_str = _extract_token_str(item)
                    if tok_str is None:
                        return None
                    extra_specials.append(tok_str)
        special_map_path = os.path.join(model_dir, "special_tokens_map.json")
        if os.path.isfile(special_map_path):
            try:
                with pause_cyclic_gc():
                    smap = json.loads(Path(special_map_path).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if isinstance(smap, dict):
                if eos_token is None:
                    eos_token = _extract_token_str(smap.get("eos_token"))
                if pad_token is None:
                    pad_token = _extract_token_str(smap.get("pad_token"))
                if bos_token is None:
                    bos_token = _extract_token_str(smap.get("bos_token"))
                if unk_token is None:
                    unk_token = _extract_token_str(smap.get("unk_token"))
                for key in ("additional_special_tokens", "extra_special_tokens"):
                    raw_list = smap.get(key)
                    raw_items = raw_list.values() if isinstance(raw_list, dict) else raw_list
                    if isinstance(raw_list, (list, dict)):
                        for item in raw_items:
                            tok_str = _extract_token_str(item)
                            if tok_str is None:
                                return None
                            extra_specials.append(tok_str)

        if eos_token is None:
            return None
        if pad_token is None:
            pad_token = eos_token

        # Overlap stripped tokenizer.json metadata parse and spec detection with cold C99 compile.
        preparsed: tuple[int, int, int, int, dict[str, Any]] | None = None
        pre_spec: tuple[int, bool, bool, list[bytes], list[int], int, int] | None = None
        pre_validated: tuple[int, int, int | None] | None = None
        if lib_future is not None:
            preparsed = _preparse_json_metadata_tail(raw_json)
            if preparsed is not None:
                with pause_cyclic_gc():
                    pre_meta = preparsed[4]
                    pre_spec = _detect_spec(pre_meta)
                    pre_added_by_id: dict[int, str] = {}
                    pre_added_by_content: dict[str, int] = {}
                    for entry in pre_meta.get("added_tokens") or ():
                        tid = entry.get("id")
                        content = entry.get("content")
                        if isinstance(tid, int) and isinstance(content, str):
                            pre_added_by_id[tid] = content
                            pre_added_by_content[content] = tid
                    cfg_added = tok_cfg.get("added_tokens_decoder")
                    valid_pre = True
                    if isinstance(cfg_added, dict):
                        for raw_tid, entry in cfg_added.items():
                            try:
                                tid = int(raw_tid)
                            except (TypeError, ValueError):
                                valid_pre = False
                                break
                            content = _extract_token_str(entry)
                            if content is None or pre_added_by_id.get(tid) != content:
                                valid_pre = False
                                break
                    if valid_pre:
                        for req_tok in (eos_token, pad_token, bos_token, unk_token, *extra_specials):
                            if req_tok is not None and req_tok not in pre_added_by_content:
                                valid_pre = False
                                break
                    if valid_pre:
                        pre_validated = (
                            pre_added_by_content[eos_token],
                            pre_added_by_content[pad_token],
                            pre_added_by_content.get(bos_token) if bos_token is not None else None,
                        )
                    else:
                        # Discard speculative tail parse on mismatch; let full C parse validate cleanly.
                        preparsed = None
                        pre_spec = None

        threads = num_threads if num_threads is not None else max(1, min(16, available_cpu_count()))
        # Overlap remaining cold C99 compile + native BPE table build with Parquet dataset decode on the main thread.
        if (
            lib_future is not None
            and lib_pool is not None
            and pre_validated is not None
            and preparsed is not None
            and pre_spec is not None
        ):
            eos_token_id, pad_token_id, bos_token_id = pre_validated
            pending = _PendingDirectEncoder(lib_future, lib_pool, raw_json, threads, preparsed, pre_spec)
            lib_future = None
            lib_pool = None
            try:
                direct_tok = DirectTextTokenizer(
                    name_or_path=model_dir,
                    native_encoder=None,
                    raw_json=raw_json,
                    eos_token=eos_token,
                    eos_token_id=eos_token_id,
                    pad_token=pad_token,
                    bos_token=bos_token,
                    pad_token_id=pad_token_id,
                    bos_token_id=bos_token_id,
                    full_tokenizer_loader=full_tokenizer_loader,
                    pending_encoder=pending,
                )
            except Exception:
                enc = pending.resolve()
                if enc is not None:
                    enc.close()
                raise
            transfer_raw_json = True
            return direct_tok

        if lib_future is not None:
            lib = lib_future.result()
            lib_future = None
        else:
            lib = _load_native_library_for(family_key=fam, has_nfc=nfc, needs_direct=needs_direct)
        if lib is None:
            return None
        built = _build_with_tail_fallback(
            lib,
            raw_json,
            threads,
            preparsed=preparsed,
            precomputed_spec=pre_spec,
        )
        if built is None:
            return None
        encoder, meta = built

        with pause_cyclic_gc():
            if pre_validated is not None and preparsed is not None and meta is preparsed[4]:
                eos_token_id, pad_token_id, bos_token_id = pre_validated
            else:
                added_by_id: dict[int, str] = {}
                added_by_content: dict[str, int] = {}
                for entry in meta.get("added_tokens") or ():
                    tid = entry.get("id")
                    content = entry.get("content")
                    if isinstance(tid, int) and isinstance(content, str):
                        added_by_id[tid] = content
                        added_by_content[content] = tid

                # Reject if tokenizer_config.json defines extra or conflicting added/special tokens absent from tokenizer.json.
                cfg_added = tok_cfg.get("added_tokens_decoder")
                if isinstance(cfg_added, dict):
                    for raw_tid, entry in cfg_added.items():
                        try:
                            tid = int(raw_tid)
                        except (TypeError, ValueError):
                            encoder.close()
                            return None
                        content = _extract_token_str(entry)
                        if content is None or added_by_id.get(tid) != content:
                            encoder.close()
                            return None

                for req_tok in (eos_token, pad_token, bos_token, unk_token, *extra_specials):
                    if req_tok is not None and req_tok not in added_by_content:
                        encoder.close()
                        return None

                eos_token_id = added_by_content[eos_token]
                pad_token_id = added_by_content[pad_token]
                bos_token_id = added_by_content.get(bos_token) if bos_token is not None else None

            direct_tok = DirectTextTokenizer(
                name_or_path=model_dir,
                native_encoder=encoder,
                raw_json=raw_json,
                eos_token=eos_token,
                eos_token_id=eos_token_id,
                pad_token=pad_token,
                bos_token=bos_token,
                pad_token_id=pad_token_id,
                bos_token_id=bos_token_id,
                full_tokenizer_loader=full_tokenizer_loader,
            )
            transfer_raw_json = True
            return direct_tok
    finally:
        if lib_future is not None:
            with contextlib.suppress(Exception):
                abandoned = lib_future.result()
                if isinstance(abandoned, _SplitBpeLibs):
                    abandoned.wait_runtime()
        if lib_pool is not None:
            lib_pool.shutdown(wait=True)
        if not transfer_raw_json:
            _close_json_buffer(raw_json)
            wait_pending_native_bpe_runtime()
