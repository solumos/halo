"""Parallel C99 reader for local Parquet files with Snappy/uncompressed UTF-8 string columns."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

_C_DIR = Path(__file__).parent
_C_UNITS: tuple[tuple[str, str], ...] = (
    ("parquet_snappy.c", "-O2"),
    ("parquet_pages.c", "-O1"),
    ("parquet_decode.c", "-O0"),
    ("parquet_thrift.c", "-O0"),
    ("parquet_reader.c", "-O0"),
)
_H_FILES: tuple[str, ...] = ("parquet_thrift.h", "parquet_pages.h")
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

_CODEC_CODES: dict[str, int] = {
    "UNCOMPRESSED": 0,
    "SNAPPY": 1,
}
_SUPPORTED_ENCODINGS = frozenset({"PLAIN", "RLE", "RLE_DICTIONARY", "PLAIN_DICTIONARY"})
# Below 1 MiB compressed, PyArrow's single-pass read finishes in <1 ms without thread/compile overhead.
_MIN_PARALLEL_BYTES = 1024 * 1024
# At or above max(16, workers) row groups, PyArrow's multi-row-group reader already saturates all CPUs.
_MIN_DELEGATE_ROW_GROUPS = 16

_native_lib: ctypes.CDLL | None | bool = None
_native_lib_lock = threading.Lock()


class ParquetChunkDesc(ctypes.Structure):
    _fields_ = [
        ("col_idx", ctypes.c_int32),
        ("max_def_level", ctypes.c_int32),
        ("codec", ctypes.c_int32),
        ("has_dict", ctypes.c_int32),
        ("dict_offset", ctypes.c_int64),
        ("data_offset", ctypes.c_int64),
        ("chunk_end", ctypes.c_int64),
        ("num_values", ctypes.c_int64),
        ("row_start", ctypes.c_int64),
    ]


class _ParquetOutChunk(ctypes.Structure):
    _fields_ = [
        ("col_idx", ctypes.c_int32),
        ("is_large", ctypes.c_int32),
        ("num_rows", ctypes.c_int64),
        ("total_bytes", ctypes.c_int64),
        ("null_count", ctypes.c_int64),
        ("data", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("validity", ctypes.c_void_p),
    ]


class _ParquetReadResult(ctypes.Structure):
    _fields_ = [
        ("num_cols", ctypes.c_int32),
        ("num_rows", ctypes.c_int64),
        ("num_out_chunks", ctypes.c_int32),
        ("out_chunks", ctypes.POINTER(_ParquetOutChunk)),
        ("error_code", ctypes.c_int32),
    ]


class _NativeResultOwner:
    """Lifetime anchor keeping C-allocated Arrow column buffers alive until Arrow releases all references."""

    def __init__(self, lib: ctypes.CDLL, res_ptr: ctypes.POINTER(_ParquetReadResult)) -> None:
        self._lib = lib
        self._res_ptr = res_ptr

    def __del__(self) -> None:
        if self._res_ptr:
            self._lib.pq_result_free(self._res_ptr)
            self._res_ptr = None


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.pq_read_string_columns.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ParquetChunkDesc),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    ]
    lib.pq_read_string_columns.restype = ctypes.POINTER(_ParquetReadResult)

    lib.pq_result_free.argtypes = [ctypes.POINTER(_ParquetReadResult)]
    lib.pq_result_free.restype = None


def _load_native_library() -> ctypes.CDLL | None:
    """Compile and load the native Parquet reader library once per process; returns ``None`` if unavailable."""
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
        unit_paths = [(_C_DIR / name, opt) for name, opt in _C_UNITS]
        header_paths = [_C_DIR / name for name in _H_FILES]
        if (
            compiler is None
            or not all(p.is_file() for p, _ in unit_paths)
            or not all(p.is_file() for p in header_paths)
        ):
            _native_lib = False
            return None

        compiler_lean_flags = _GCC_LINUX_LEAN_FLAGS if os.path.basename(compiler).startswith("gcc") else ()
        hasher = hashlib.sha256()
        for flag in (
            *_BASE_COMPILE_FLAGS,
            *compiler_lean_flags,
            *_OPT_EXTRA_FLAGS,
            *_LINUX_LINK_FLAGS,
            *_LINUX_X86_LD_FLAGS,
        ):
            hasher.update(flag.encode("ascii"))
        for src_path, opt in unit_paths:
            hasher.update(opt.encode("ascii"))
            hasher.update(src_path.read_bytes())
        for hdr_path in header_paths:
            hasher.update(hdr_path.read_bytes())
        digest = hasher.hexdigest()[:16]
        so_name = f"halo-parquet-reader-{digest}-{platform.machine()}.so"
        so_path = os.path.join(tempfile.gettempdir(), so_name)

        loaded_lib: ctypes.CDLL | None = None
        if not os.path.isfile(so_path):
            prefix = f"{so_path}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            tmp_path = f"{prefix}.tmp.so"
            obj_paths = [f"{prefix}.{idx}.o" for idx in range(len(unit_paths))]

            procs: list[subprocess.Popen[bytes]] = []
            try:
                for (src, opt), obj in zip(unit_paths, obj_paths, strict=True):
                    extra = _OPT_EXTRA_FLAGS if opt != "-O0" else ()
                    cmd = [
                        compiler,
                        *_BASE_COMPILE_FLAGS,
                        *compiler_lean_flags,
                        opt,
                        *extra,
                        "-c",
                        str(src),
                        "-o",
                        obj,
                    ]
                    procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
                err_msg: str | None = None
                for proc in procs:
                    _, stderr_bytes = proc.communicate()
                    if proc.returncode != 0 and err_msg is None:
                        err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
                if err_msg is not None:
                    logger.debug("Skipping parallel Parquet reader (compile failed: %s)", err_msg)
                    _native_lib = False
                    return None
                linker = (
                    shutil.which("ld.lld") or shutil.which("ld.gold") or shutil.which("ld")
                    if platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")
                    else None
                )
                if linker is not None:
                    ld_res = subprocess.run(
                        [linker, *_LINUX_X86_LD_FLAGS, *obj_paths, "-o", tmp_path],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if ld_res.returncode == 0:
                        try:
                            loaded_lib = ctypes.CDLL(tmp_path)
                        except OSError:
                            loaded_lib = None
                            with contextlib.suppress(OSError):
                                os.unlink(tmp_path)
                if loaded_lib is None:
                    link_cmd = [compiler, "-shared", "-pthread", *_LINUX_LINK_FLAGS, *obj_paths, "-o", tmp_path]
                    link_res = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
                    if link_res.returncode != 0:
                        logger.debug("Skipping parallel Parquet reader (link failed: %s)", link_res.stderr.strip())
                        _native_lib = False
                        return None
                try:
                    os.replace(tmp_path, so_path)
                except OSError:
                    if not os.path.isfile(so_path):
                        _native_lib = False
                        return None
            finally:
                for proc in procs:
                    if proc.poll() is None:
                        with contextlib.suppress(OSError):
                            proc.kill()
                    with contextlib.suppress(OSError):
                        proc.wait()
                    if proc.stderr is not None:
                        with contextlib.suppress(OSError):
                            proc.stderr.close()
                for path in (*obj_paths, tmp_path):
                    with contextlib.suppress(OSError):
                        os.unlink(path)

        try:
            lib = loaded_lib if loaded_lib is not None else ctypes.CDLL(so_path)
            _configure_signatures(lib)
        except OSError as exc:
            logger.debug("Skipping parallel Parquet reader (CDLL load failed: %s)", exc)
            _native_lib = False
            return None

        _native_lib = lib
        return lib


def _is_column_eligible(meta: pq.FileMetaData, arrow_schema: pa.Schema, col_idx: int) -> tuple[bool, bool, int]:
    """Return ``(eligible, wants_large, max_def_level)`` for leaf column ``col_idx``."""
    pq_col = meta.schema.column(col_idx)
    field = arrow_schema.field(col_idx)
    if pq_col.name != field.name:
        return False, False, 0
    if pq_col.max_repetition_level != 0 or pq_col.max_definition_level not in (0, 1):
        return False, False, 0
    is_large = pa.types.is_large_string(field.type)
    if not is_large and not pa.types.is_string(field.type):
        return False, False, 0

    for rg_idx in range(meta.num_row_groups):
        rg = meta.row_group(rg_idx)
        cc = rg.column(col_idx)
        if cc.physical_type != "BYTE_ARRAY":
            return False, False, 0
        if cc.compression not in _CODEC_CODES:
            return False, False, 0
        if cc.num_values != rg.num_rows:
            return False, False, 0
        if not set(cc.encodings).issubset(_SUPPORTED_ENCODINGS):
            return False, False, 0
    return True, is_large, pq_col.max_definition_level


def _build_chunk_descriptors(
    meta: pq.FileMetaData,
    file_size: int,
    c99_col_indices: list[int],
    col_max_defs: list[int],
) -> tuple[ctypes.Array, int]:
    """Build C chunk descriptors in ascending row-group order per column."""
    descs: list[ParquetChunkDesc] = []
    row_start = 0
    for rg_idx in range(meta.num_row_groups):
        rg = meta.row_group(rg_idx)
        rg_rows = rg.num_rows
        if rg_rows == 0:
            continue
        for local_idx, orig_col_idx in enumerate(c99_col_indices):
            cc = rg.column(orig_col_idx)
            has_dict = 1 if cc.has_dictionary_page else 0
            dict_off = int(cc.dictionary_page_offset) if has_dict else -1
            data_off = int(cc.data_page_offset)
            chunk_start = min(dict_off, data_off) if has_dict and dict_off >= 0 else data_off
            chunk_end = min(chunk_start + int(cc.total_compressed_size), file_size)
            descs.append(
                ParquetChunkDesc(
                    col_idx=local_idx,
                    max_def_level=col_max_defs[local_idx],
                    codec=_CODEC_CODES[cc.compression],
                    has_dict=has_dict,
                    dict_offset=dict_off,
                    data_offset=data_off,
                    chunk_end=chunk_end,
                    num_values=int(cc.num_values),
                    row_start=row_start,
                )
            )
        row_start += rg_rows

    arr_type = ParquetChunkDesc * len(descs)
    return arr_type(*descs), len(descs)


def _wrap_native_columns(
    lib: ctypes.CDLL,
    res_ptr: ctypes.POINTER(_ParquetReadResult),
    col_wants_large: list[int],
) -> list[pa.Array | pa.ChunkedArray]:
    """Adopt C-allocated 64-byte-aligned chunk buffers into Arrow string/large_string columns zero-copy."""
    res = res_ptr.contents
    owner = _NativeResultOwner(lib, res_ptr)
    num_cols = len(col_wants_large)
    col_chunks: list[list[pa.Array]] = [[] for _ in range(num_cols)]
    for i in range(int(res.num_out_chunks)):
        ch = res.out_chunks[i]
        c = int(ch.col_idx)
        is_large = bool(ch.is_large)
        n_rows = int(ch.num_rows)
        total_bytes = int(ch.total_bytes)
        null_count = int(ch.null_count)
        data_addr = int(ch.data or 0)
        off_addr = int(ch.offsets or 0)
        val_addr = int(ch.validity or 0)

        off_bytes = (n_rows + 1) * (8 if is_large else 4)
        bm_bytes = (n_rows + 7) // 8
        data_buf = pa.foreign_buffer(data_addr, total_bytes, base=owner)
        offsets_buf = pa.foreign_buffer(off_addr, off_bytes, base=owner)
        validity_buf = pa.foreign_buffer(val_addr, bm_bytes, base=owner) if null_count > 0 else None
        pa_type = pa.large_string() if is_large else pa.string()
        col_chunks[c].append(
            pa.Array.from_buffers(
                pa_type,
                n_rows,
                [validity_buf, offsets_buf, data_buf],
                null_count=null_count,
            )
        )
    out: list[pa.Array | pa.ChunkedArray] = []
    for c, chunks in enumerate(col_chunks):
        pa_type = pa.large_string() if col_wants_large[c] else pa.string()
        out.append(chunks[0] if len(chunks) == 1 else pa.chunked_array(chunks, type=pa_type))
    return out


def is_native_library_loaded() -> bool:
    """Whether the native Parquet reader library is already compiled and loaded (or unavailable)."""
    return _native_lib is not None


def resolve_single_column_parquet_stream(
    path: str,
    parquet_file: pq.ParquetFile,
    column_name: str,
) -> tuple[ctypes.Array, int, int, int, bool] | None:
    """Return ``(chunk_descs, num_chunks, total_rows, total_uncomp_bytes, stats_no_nulls)`` if ``column_name`` is
    eligible for native C99 Snappy/uncompressed streaming, else ``None``."""
    meta = parquet_file.metadata
    arrow_schema = parquet_file.schema_arrow
    if meta.num_row_groups == 0 or meta.num_rows == 0 or len(arrow_schema) != meta.num_columns:
        return None
    col_idx = arrow_schema.get_field_index(column_name)
    if col_idx < 0:
        return None
    eligible, _is_large, max_def = _is_column_eligible(meta, arrow_schema, col_idx)
    if not eligible:
        return None
    try:
        file_size = os.path.getsize(path)
    except OSError:
        return None
    chunk_arr, num_chunks = _build_chunk_descriptors(meta, file_size, [col_idx], [max_def])
    if num_chunks == 0:
        return None
    total_uncomp = 0
    stats_no_nulls = True
    for rg_idx in range(meta.num_row_groups):
        rg = meta.row_group(rg_idx)
        if rg.num_rows == 0:
            continue
        cc = rg.column(col_idx)
        total_uncomp += int(cc.total_uncompressed_size)
        if max_def > 0:
            stats = cc.statistics if cc.is_stats_set else None
            if stats is None or not stats.has_null_count or stats.null_count != 0:
                stats_no_nulls = False
    return chunk_arr, num_chunks, int(meta.num_rows), total_uncomp, stats_no_nulls


def warm_parallel_parquet_reader(path: str | None = None) -> None:
    """Precompile the native C99 Parquet reader shared library when ``path`` (if given) will use it."""
    if path is not None:
        try:
            if os.path.getsize(path) < _MIN_PARALLEL_BYTES:
                return
        except OSError:
            return
    _load_native_library()


def read_parquet_table_parallel(
    path: str,
    *,
    parquet_file: pq.ParquetFile | None = None,
    columns: list[str] | None = None,
    min_bytes: int = _MIN_PARALLEL_BYTES,
    num_threads: int | None = None,
) -> pa.Table:
    """Read a local Parquet file with parallel C99 Snappy/PLAIN page decoding, falling back cleanly to PyArrow."""
    pf = parquet_file if parquet_file is not None else pq.ParquetFile(path)
    meta = pf.metadata
    arrow_schema = pf.schema_arrow

    if meta.num_row_groups == 0 or meta.num_rows == 0 or len(arrow_schema) != meta.num_columns:
        return pq.read_table(path, columns=columns)

    file_size = os.path.getsize(path)
    if file_size < min_bytes:
        return pq.read_table(path, columns=columns)

    workers = num_threads if num_threads is not None else max(1, available_cpu_count())
    # PyArrow already parallelizes across row groups with precompiled -O3 libsnappy; only engage the C99
    # intra-row-group page decoder when row-group count is below worker concurrency.
    if meta.num_row_groups >= max(_MIN_DELEGATE_ROW_GROUPS, workers):
        return pq.read_table(path, columns=columns, use_threads=True)

    if columns is not None:
        name_to_idx = {field.name: idx for idx, field in enumerate(arrow_schema)}
        if not columns or len(set(columns)) != len(columns) or any(name not in name_to_idx for name in columns):
            return pq.read_table(path, columns=columns)
        target_indices = [name_to_idx[name] for name in columns]
    else:
        target_indices = list(range(len(arrow_schema)))

    c99_col_indices: list[int] = []
    col_wants_large: list[int] = []
    col_max_defs: list[int] = []
    fallback_col_names: list[str] = []
    for col_idx in target_indices:
        eligible, is_large, max_def = _is_column_eligible(meta, arrow_schema, col_idx)
        if eligible:
            c99_col_indices.append(col_idx)
            col_wants_large.append(1 if is_large else 0)
            col_max_defs.append(max_def)
        else:
            fallback_col_names.append(arrow_schema.field(col_idx).name)

    if not c99_col_indices:
        return pq.read_table(path, columns=columns)

    lib = _load_native_library()
    if lib is None:
        return pq.read_table(path, columns=columns)

    chunk_arr, num_chunks = _build_chunk_descriptors(meta, file_size, c99_col_indices, col_max_defs)
    if num_chunks == 0:
        return pq.read_table(path, columns=columns)

    wants_large_arr = (ctypes.c_int32 * len(col_wants_large))(*col_wants_large)
    encoded_path = os.fsencode(path)

    fallback_table: pa.Table | None = None
    if fallback_col_names:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fb_future = pool.submit(pq.read_table, path, columns=fallback_col_names)
            res_ptr = lib.pq_read_string_columns(
                encoded_path,
                chunk_arr,
                num_chunks,
                len(c99_col_indices),
                meta.num_rows,
                wants_large_arr,
                workers,
            )
            fallback_table = fb_future.result()
    else:
        res_ptr = lib.pq_read_string_columns(
            encoded_path,
            chunk_arr,
            num_chunks,
            len(c99_col_indices),
            meta.num_rows,
            wants_large_arr,
            workers,
        )

    if not res_ptr:
        return pq.read_table(path, columns=columns)
    if res_ptr.contents.error_code != 0:
        logger.debug("Parallel Parquet reader fell back to PyArrow (code=%d)", res_ptr.contents.error_code)
        lib.pq_result_free(res_ptr)
        return pq.read_table(path, columns=columns)

    native_arrays = _wrap_native_columns(lib, res_ptr, col_wants_large)
    native_by_idx = dict(zip(c99_col_indices, native_arrays, strict=True))
    out_cols: list[pa.Array | pa.ChunkedArray] = []
    out_fields: list[pa.Field] = []
    for col_idx in target_indices:
        field = arrow_schema.field(col_idx)
        if col_idx in native_by_idx:
            col = native_by_idx[col_idx]
        else:
            assert fallback_table is not None
            col = fallback_table.column(field.name)
        out_cols.append(col)
        out_fields.append(field.with_type(col.type) if col.type != field.type else field)
    schema_meta = arrow_schema.metadata if columns is None else None
    return pa.Table.from_arrays(out_cols, schema=pa.schema(out_fields, metadata=schema_meta))
