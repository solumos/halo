"""Batched raw-text tokenization and optional fused sequence packing directly over Arrow columns."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import multiprocessing
import os
import queue
import sys
import tempfile
import threading
import traceback
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.table import InMemoryTable
from transformers import PreTrainedTokenizerFast

from halo.data.arrow_ipc import (
    FAST_IPC_MAX_SHARDS,
    FAST_IPC_MIN_SHARD_BYTES,
    resolve_packed_text_ipc_schema,
    write_ipc_split_sidecars,
)
from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    get_scratch_cache_dir,
    pack_arrow_table,
    resolve_map_num_proc,
    run_load_rank_first,
)
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.bpe_encoder import (
    DirectTextTokenizer,
    NativeBpeEncoder,
    build_native_bpe_encoder,
    pack_bfd_list_array,
    pause_cyclic_gc,
    wait_pending_native_bpe_runtime,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources.loading import extract_lazy_parquet_source
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, resolve_tokenizer_backend
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort

logger = logging.getLogger(__name__)

# Documents encoded per Rust batch call inside each worker: keeps intermediate Python lists in L3 cache.
_ENCODE_BATCH_SIZE = 256
# Smaller batch granularity on unpacked runs balances multi-core work without altering BFD packing boundaries.
_UNPACKED_BATCH_ROWS = 250
# Below this row count, in-process encoding avoids process-fork overhead.
_MIN_FORK_ROWS = 2048
# Timeout between liveness polls while draining worker results so a killed worker never hangs the parent.
_WORKER_POLL_SECONDS = 0.5
_IDS_TYPE = pa.list_(pa.int32())
_MASK_TYPE = pa.list_(pa.int8())


@dataclass(frozen=True)
class _TextWorkState:
    """Read-only inputs shared across COW-forked workers without pickling the tokenizer or text column."""

    text_column: pa.ChunkedArray | pa.Array
    chunk_size: int
    num_chunks: int
    tokenizer: Any
    backend: Any | None
    native_encoder: NativeBpeEncoder | None
    eos_id: int | None
    append_eos: bool
    truncate: bool
    max_length: int
    include_attention_mask: bool
    packing_strategy: str | None


# Populated strictly for the lifetime of a fork pool so children inherit it copy-on-write.
_fork_state: _TextWorkState | None = None
# Shared read-only int8 ones buffer reused zero-copy across unpacked attention_mask columns.
_shared_ones_buf: pa.Buffer | None = None
_shared_ones_len = 0
_shared_ones_lock = threading.Lock()


def get_shared_ones_array(length: int) -> pa.Array:
    """Return a zero-copy read-only ``int8`` Arrow array of ``length`` ones."""
    global _shared_ones_buf, _shared_ones_len
    if _shared_ones_buf is None or _shared_ones_len < length:
        with _shared_ones_lock:
            if _shared_ones_buf is None or _shared_ones_len < length:
                alloc_len = max(length, 1 << 21)
                _shared_ones_buf = pa.py_buffer(np.ones(alloc_len, dtype=np.int8))
                _shared_ones_len = alloc_len
    return pa.Array.from_buffers(pa.int8(), length, [None, _shared_ones_buf])


def find_tokenizer_json_path(tokenizer: Any) -> str | None:
    """Path to the local ``tokenizer.json`` backing ``tokenizer``, or ``None`` if unavailable."""
    init_kwargs = getattr(tokenizer, "init_kwargs", None)
    if isinstance(init_kwargs, dict):
        tok_file = init_kwargs.get("tokenizer_file")
        if isinstance(tok_file, str) and os.path.isfile(tok_file):
            return tok_file
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if isinstance(name_or_path, str) and os.path.isdir(name_or_path):
        candidate = os.path.join(name_or_path, "tokenizer.json")
        if os.path.isfile(candidate):
            return candidate
    return None


def find_fast_backend_tokenizer(tokenizer: Any) -> Any | None:
    """Underlying Rust ``tokenizers.Tokenizer`` for an unmodified HF fast tokenizer, else ``None``."""
    if isinstance(tokenizer, DirectTextTokenizer):
        return tokenizer.backend_tokenizer
    # type(), not isinstance(): GigatokenTokenizerProxy spoofs __class__ and proxies __getattr__.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return None
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        return None
    if getattr(tokenizer, "split_special_tokens", False):
        return None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return None
    # Transformers 5.x implements fast encoding in ``_encode_plus`` (4.x used ``_batch_encode_plus``).
    for attr in ("_encode_plus", "_batch_encode_plus"):
        base_fn = getattr(PreTrainedTokenizerFast, attr, None)
        if base_fn is not None and getattr(type(tokenizer), attr, None) is not base_fn:
            return None
    return backend


@contextlib.contextmanager
def unpadded_untruncated(backend: Any | None):
    """Disable padding, truncation, and special-token splitting on a Rust backend tokenizer, then restore."""
    if backend is None:
        yield
        return
    saved_padding = backend.padding
    saved_truncation = backend.truncation
    saved_encode_special = getattr(backend, "encode_special_tokens", False)
    if saved_padding is not None:
        backend.no_padding()
    if saved_truncation is not None:
        backend.no_truncation()
    if saved_encode_special:
        backend.encode_special_tokens = False
    try:
        yield
    finally:
        if saved_padding is not None:
            backend.enable_padding(**saved_padding)
        if saved_truncation is not None:
            backend.enable_truncation(**saved_truncation)
        if saved_encode_special:
            backend.encode_special_tokens = saved_encode_special


def _all_string_rows_non_empty(column: pa.ChunkedArray | pa.Array) -> bool:
    """Zero-copy NumPy offset-diff check for null-free Arrow string/large_string columns."""
    if column.null_count != 0:
        return False
    is_large = pa.types.is_large_string(column.type)
    dtype = np.int64 if is_large else np.int32
    itemsize = 8 if is_large else 4
    chunks = column.chunks if isinstance(column, pa.ChunkedArray) else (column,)
    for chunk in chunks:
        n = len(chunk)
        if n == 0:
            continue
        offs_buf = chunk.buffers()[1]
        if offs_buf is None:
            return False
        offs = np.frombuffer(offs_buf, dtype=dtype, count=n + 1, offset=int(chunk.offset) * itemsize)
        if not bool(np.all(offs[1:] > offs[:-1])):
            return False
    return True


def _extract_valid_texts(dataset: Dataset, text_field: str) -> pa.ChunkedArray | pa.Array:
    """Non-empty string rows of ``text_field`` in dataset order, honoring any selection indices."""
    column = dataset.data.column(text_field)
    if dataset._indices is not None:
        indices = dataset._indices.column(0).combine_chunks()
        column = column.take(indices)
    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        if len(column) == 0 or _all_string_rows_non_empty(column):
            return column
        non_empty = pc.greater(pc.binary_length(column), 0)
        valid_mask = non_empty if column.null_count == 0 else pc.and_(pc.is_valid(column), non_empty)
        if pc.all(valid_mask).as_py():
            return column
        return pc.filter(column, valid_mask)
    if pa.types.is_null(column.type):
        return pa.array([], type=pa.string())
    return pa.array([value for value in column.to_pylist() if isinstance(value, str) and value], type=pa.string())


def _encode_chunk_ids(
    texts: list[str],
    tokenizer: Any,
    backend: Any | None,
    *,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    max_length: int,
) -> list[list[int]]:
    """Encode one chunk of non-empty texts to token-id lists, matching ``build_text_row_processor`` bit for bit."""
    add_eos = append_eos and eos_id is not None
    cap = (max(0, max_length - 1) if add_eos else max(0, max_length)) if truncate else None
    out_ids: list[list[int]] = []
    if backend is not None:
        encode_fn = getattr(backend, "encode_batch_fast", backend.encode_batch)
        for start in range(0, len(texts), _ENCODE_BATCH_SIZE):
            for encoding in encode_fn(texts[start : start + _ENCODE_BATCH_SIZE], add_special_tokens=False):
                ids = encoding.ids
                if cap is not None and len(ids) > cap:
                    del ids[cap:]
                if add_eos:
                    ids.append(eos_id)
                if ids:
                    out_ids.append(ids)
        return out_ids

    for text in texts:
        ids = list(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])
        if cap is not None and len(ids) > cap:
            del ids[cap:]
        if add_eos:
            ids.append(eos_id)
        if ids:
            out_ids.append(ids)
    return out_ids


def _ids_array_to_table(
    ids_array: pa.ListArray,
    *,
    include_attention_mask: bool,
    packing_strategy: str | None,
    max_length: int,
) -> pa.Table | None:
    """Convert one chunk's ``list<int32>`` array to its Arrow table, optionally running TRL's packer in place."""
    if len(ids_array) == 0:
        return None
    if packing_strategy is not None:
        if packing_strategy in ("bfd", "bfd_split"):
            packed = pack_bfd_list_array(ids_array, max_length, split_overflow=(packing_strategy == "bfd_split"))
            if packed is not None:
                return packed
        return pack_arrow_table(pa.Table.from_arrays([ids_array], names=["input_ids"]), max_length, packing_strategy)
    if not include_attention_mask:
        return pa.Table.from_arrays([ids_array], names=["input_ids"])
    if ids_array.offset == 0 and ids_array.null_count == 0:
        offsets_arr = ids_array.offsets
        if int(offsets_arr[0].as_py()) == 0:
            total_vals = int(offsets_arr[-1].as_py())
            mask_array = pa.ListArray.from_arrays(offsets_arr, get_shared_ones_array(total_vals))
            return pa.Table.from_arrays([ids_array, mask_array], names=["input_ids", "attention_mask"])
    lengths = pc.list_value_length(ids_array).to_numpy(zero_copy_only=False)
    offsets = np.empty(len(lengths) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    mask_array = pa.ListArray.from_arrays(offsets, get_shared_ones_array(int(offsets[-1])))
    return pa.Table.from_arrays([ids_array, mask_array], names=["input_ids", "attention_mask"])


def _encode_chunk_to_ids_array(
    state: _TextWorkState, start: int, length: int, cache_ptr: int | None
) -> pa.ListArray | None:
    """Encode one chunk slice of ``state.text_column`` into a ``list<int32>`` Arrow array."""
    chunk_col = state.text_column.slice(start, length)
    if state.native_encoder is not None:
        ids_array = state.native_encoder.encode_arrow_column(
            chunk_col,
            state.backend,
            cache_ptr,
            eos_id=state.eos_id,
            append_eos=state.append_eos,
            truncate=state.truncate,
            max_length=state.max_length,
        )
        return ids_array if len(ids_array) > 0 else None
    texts = chunk_col.to_pylist()
    rows_ids = _encode_chunk_ids(
        texts,
        state.tokenizer,
        state.backend,
        eos_id=state.eos_id,
        append_eos=state.append_eos,
        truncate=state.truncate,
        max_length=state.max_length,
    )
    if not rows_ids:
        return None
    return pa.array(rows_ids, type=_IDS_TYPE)


def _empty_output_table(*, include_attention_mask: bool, packing_strategy: str | None) -> pa.Table:
    if packing_strategy is not None:
        return pa.Table.from_arrays(
            [pa.array([], type=_IDS_TYPE), pa.array([], type=_IDS_TYPE)],
            names=["input_ids", "seq_lengths"],
        )
    if include_attention_mask:
        return pa.Table.from_arrays(
            [pa.array([], type=_IDS_TYPE), pa.array([], type=_MASK_TYPE)],
            names=["input_ids", "attention_mask"],
        )
    return pa.Table.from_arrays([pa.array([], type=_IDS_TYPE)], names=["input_ids"])


def _os_thread_count() -> int | None:
    """OS thread count from ``/proc/self/status``, or ``None`` if unavailable."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


def is_fork_worker_safe(num_proc: int, num_rows: int, min_rows: int, tokenizer: Any) -> bool:
    """Whether POSIX COW-fork workers are deadlock-free and worthwhile: requires single-threaded Linux with no live
    CUDA or distributed process group, since forking with active C++/Rust/NCCL threads can deadlock in children."""
    if num_proc <= 1 or num_rows < min_rows or sys.platform != "linux":
        return False
    if type(tokenizer) is GigatokenTokenizerProxy:
        return False
    if "fork" not in multiprocessing.get_all_start_methods():
        return False
    if os.environ.get("TOKENIZERS_PARALLELISM", "false").lower() not in ("false", "0", "no", "off"):
        return False
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None and cuda_mod.is_initialized():
            return False
        dist_mod = getattr(torch_mod, "distributed", None)
        if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized():
            return False
    # Drain any background BPE runtime compile/link thread before checking Threads == 1 for POSIX fork safety.
    wait_pending_native_bpe_runtime()
    return _os_thread_count() == 1


def _can_fork(num_proc: int, num_rows: int, tokenizer: Any) -> bool:
    """Whether COW fork workers are safe and worthwhile for ``num_rows``."""
    return is_fork_worker_safe(num_proc, num_rows, _MIN_FORK_ROWS, tokenizer)


def _fork_worker_main(worker_id: int, output_path: str, next_chunk: Any, result_queue: Any) -> None:
    """Worker entrypoint: dynamically claim chunks, encode (and optionally pack) into one Arrow IPC file."""
    state = _fork_state
    writer = None
    written: list[tuple[int, int]] = []
    batch_count = 0
    kept_rows = 0
    try:
        assert state is not None
        cache_ctx = (
            state.native_encoder.worker_cache() if state.native_encoder is not None else contextlib.nullcontext(None)
        )
        with unpadded_untruncated(state.backend), cache_ctx as cache_ptr:
            total_rows = len(state.text_column)
            while True:
                with next_chunk.get_lock():
                    chunk_idx = next_chunk.value
                    if chunk_idx >= state.num_chunks:
                        break
                    next_chunk.value = chunk_idx + 1
                start = chunk_idx * state.chunk_size
                length = min(state.chunk_size, total_rows - start)
                ids_array = _encode_chunk_to_ids_array(state, start, length, cache_ptr)
                if ids_array is None:
                    continue
                kept_rows += len(ids_array)
                table = _ids_array_to_table(
                    ids_array,
                    include_attention_mask=state.include_attention_mask,
                    packing_strategy=state.packing_strategy,
                    max_length=state.max_length,
                )
                if table is None or table.num_rows == 0:
                    continue
                if writer is None:
                    writer = pa.ipc.new_file(output_path, table.schema)
                for batch in table.to_batches():
                    writer.write_batch(batch)
                    written.append((chunk_idx, batch_count))
                    batch_count += 1
        if writer is not None:
            writer.close()
            writer = None
        result_queue.put((worker_id, output_path if batch_count else None, written, kept_rows, None))
    except BaseException:
        if writer is not None:
            with contextlib.suppress(Exception):
                writer.close()
        result_queue.put((worker_id, None, [], 0, traceback.format_exc()))


def _run_in_process(state: _TextWorkState) -> tuple[pa.Table, int]:
    """Encode (and optionally pack) all chunks in the current process."""
    tables: list[pa.Table] = []
    kept_rows = 0
    total_rows = len(state.text_column)
    cache_ctx = (
        state.native_encoder.worker_cache() if state.native_encoder is not None else contextlib.nullcontext(None)
    )
    with unpadded_untruncated(state.backend), cache_ctx as cache_ptr:
        for chunk_idx in range(state.num_chunks):
            start = chunk_idx * state.chunk_size
            length = min(state.chunk_size, total_rows - start)
            ids_array = _encode_chunk_to_ids_array(state, start, length, cache_ptr)
            if ids_array is None:
                continue
            kept_rows += len(ids_array)
            table = _ids_array_to_table(
                ids_array,
                include_attention_mask=state.include_attention_mask,
                packing_strategy=state.packing_strategy,
                max_length=state.max_length,
            )
            if table is not None and table.num_rows > 0:
                tables.append(table)
    if not tables:
        return (
            _empty_output_table(
                include_attention_mask=state.include_attention_mask,
                packing_strategy=state.packing_strategy,
            ),
            kept_rows,
        )
    return pa.concat_tables(tables), kept_rows


def _assemble_worker_tables(
    reports: dict[int, tuple[str | None, list[tuple[int, int]]]],
    *,
    use_mmap: bool,
    include_attention_mask: bool,
    packing_strategy: str | None,
) -> pa.Table:
    """Reassemble worker Arrow IPC record batches in exact chunk order."""
    entries: list[tuple[int, int, int]] = []
    for worker_id, (_path, written) in reports.items():
        for chunk_idx, batch_idx in written:
            entries.append((chunk_idx, batch_idx, worker_id))
    if not entries:
        return _empty_output_table(
            include_attention_mask=include_attention_mask,
            packing_strategy=packing_strategy,
        )
    entries.sort(key=lambda item: (item[0], item[1]))

    if use_mmap:
        readers: dict[int, pa.ipc.RecordBatchFileReader] = {}
        for worker_id, (path, _written) in reports.items():
            if path is not None:
                readers[worker_id] = pa.ipc.open_file(pa.memory_map(path, "r"))
        schema = next(iter(readers.values())).schema
        batches = [readers[worker_id].get_batch(batch_idx) for _chunk_idx, batch_idx, worker_id in entries]
        return pa.Table.from_batches(batches, schema=schema)

    loaded_batches: dict[tuple[int, int], pa.RecordBatch] = {}
    schema = None
    for worker_id, (path, _written) in reports.items():
        if path is None:
            continue
        with pa.OSFile(path, "rb") as source:
            reader = pa.ipc.open_file(source)
            if schema is None:
                schema = reader.schema
            for batch_idx in range(reader.num_record_batches):
                loaded_batches[(worker_id, batch_idx)] = reader.get_batch(batch_idx)
    assert schema is not None
    batches = [loaded_batches[(worker_id, batch_idx)] for _chunk_idx, batch_idx, worker_id in entries]
    return pa.Table.from_batches(batches, schema=schema)


def _can_thread_native(state: _TextWorkState, num_proc: int) -> bool:
    """Whether chunks can run in GIL-releasing C99 threads in-memory, skipping ``fork()`` and disk IPC."""
    return (
        state.native_encoder is not None
        and num_proc > 1
        and state.num_chunks > 1
        and state.packing_strategy in (None, "bfd", "bfd_split")
    )


def _run_threaded_workers(state: _TextWorkState, num_proc: int) -> tuple[pa.Table, int]:
    """Run GIL-free native C99 pthread batch encoding (and optional C99 BFD packing) with zero-copy Arrow output."""
    assert state.native_encoder is not None
    with unpadded_untruncated(state.backend):
        return state.native_encoder.encode_column_batches_mt(
            state.text_column,
            state.backend,
            batch_size=state.chunk_size,
            eos_id=state.eos_id,
            append_eos=state.append_eos,
            truncate=state.truncate,
            max_length=state.max_length,
            packing_strategy=state.packing_strategy,
            include_attention_mask=state.include_attention_mask,
            num_threads=num_proc,
            ones_array_fn=get_shared_ones_array,
        )


def _run_fork_workers(state: _TextWorkState, num_proc: int) -> tuple[pa.Table, int]:
    """Run ``num_proc`` COW-forked workers writing one Arrow IPC file per worker, then assemble in chunk order."""
    global _fork_state
    workers = min(num_proc, state.num_chunks)
    scratch_dir = get_scratch_cache_dir()
    temp_ctx = (
        contextlib.nullcontext(tempfile.mkdtemp(prefix="text-tok-", dir=scratch_dir))
        if scratch_dir is not None
        else tempfile.TemporaryDirectory(prefix="halo-text-tok-")
    )
    ctx = multiprocessing.get_context("fork")
    next_chunk = ctx.Value("i", 0)
    result_queue = ctx.Queue()

    with temp_ctx as ipc_dir:
        processes = []
        _fork_state = state
        try:
            for worker_id in range(workers):
                output_path = os.path.join(ipc_dir, f"worker_{worker_id}.arrow")
                proc = ctx.Process(
                    target=_fork_worker_main,
                    args=(worker_id, output_path, next_chunk, result_queue),
                )
                proc.start()
                processes.append((worker_id, proc))

            reports: dict[int, tuple[str | None, list[tuple[int, int]]]] = {}
            kept_rows = 0
            while len(reports) < workers:
                try:
                    worker_id, path, written, worker_kept, error_tb = result_queue.get(timeout=_WORKER_POLL_SECONDS)
                except queue.Empty:
                    for worker_id, proc in processes:
                        if worker_id not in reports and not proc.is_alive() and proc.exitcode != 0:
                            raise RuntimeError(
                                f"Text tokenization worker {worker_id} exited with code {proc.exitcode}."
                            ) from None
                    continue
                if error_tb is not None:
                    raise RuntimeError(f"Text tokenization worker {worker_id} failed:\n{error_tb}")
                reports[worker_id] = (path, written)
                kept_rows += worker_kept

            for _worker_id, proc in processes:
                proc.join()
                if proc.exitcode != 0:
                    raise RuntimeError(f"Text tokenization worker exited with code {proc.exitcode}.")
        except BaseException:
            for _worker_id, proc in processes:
                if proc.is_alive():
                    proc.terminate()
            for _worker_id, proc in processes:
                proc.join(timeout=5)
            raise
        finally:
            _fork_state = None
            result_queue.cancel_join_thread()
            result_queue.close()

        table = _assemble_worker_tables(
            reports,
            use_mmap=scratch_dir is not None,
            include_attention_mask=state.include_attention_mask,
            packing_strategy=state.packing_strategy,
        )
        return table, kept_rows


def _run_text_pipeline(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str,
    *,
    packing_strategy: str | None,
) -> Dataset:
    """Shared execution path for raw-text tokenization and fused tokenize+pack."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    original_len = len(dataset)
    if packing_strategy is not None and original_len == 0:
        raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

    num_proc = resolve_map_num_proc(config.num_proc)
    include_attention_mask = packing_strategy is None and not config.pack_sequences
    operation_name = f"tokenizing and packing {split_name}" if packing_strategy else f"tokenizing {split_name}"
    logger.info(f"Tokenizing {split_name} split ({original_len} examples)...")

    def execute() -> Dataset:
        with pause_cyclic_gc():
            return _execute_paused()

    def _execute_paused() -> Dataset:
        if original_len == 0:
            empty = _empty_output_table(
                include_attention_mask=include_attention_mask,
                packing_strategy=packing_strategy,
            )
            return Dataset(InMemoryTable(empty))

        backend = find_fast_backend_tokenizer(tokenizer)
        if isinstance(tokenizer, DirectTextTokenizer):
            native_encoder: NativeBpeEncoder | None = tokenizer.native_encoder
            owns_encoder = False
        else:
            native_encoder = build_native_bpe_encoder(
                backend,
                tokenizer_file=find_tokenizer_json_path(tokenizer),
                num_threads=num_proc,
            )
            owns_encoder = True
        try:
            streamed: tuple[pa.Table, int] | None = None
            lazy_pq = (
                extract_lazy_parquet_source(dataset, config.text_field)
                if (native_encoder is not None and packing_strategy is None)
                else None
            )
            if lazy_pq is not None and native_encoder is not None:
                pq_path, pq_file = lazy_pq
                with unpadded_untruncated(backend):
                    streamed = native_encoder.encode_parquet_mt(
                        pq_path,
                        pq_file,
                        config.text_field,
                        backend,
                        eos_id=tokenizer.eos_token_id,
                        append_eos=config.append_eos,
                        truncate=not config.pack_sequences,
                        max_length=config.max_length,
                        include_attention_mask=include_attention_mask,
                        num_threads=num_proc,
                        ones_array_fn=get_shared_ones_array,
                    )
            if streamed is not None:
                table, kept_rows = streamed
            else:
                valid_texts = _extract_valid_texts(dataset, config.text_field)
                valid_count = len(valid_texts)
                if valid_count == 0:
                    raise ValueError(
                        f"Every example in the '{split_name}' split was dropped during tokenization "
                        f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / "
                        f"text_field) or an assistant_message_template that does not match the rendered assistant "
                        f"turn, not max_length={config.max_length}. Inspect one raw example against the config."
                    )
                chunk_size = PACK_BATCH_ROWS if packing_strategy is not None else _UNPACKED_BATCH_ROWS
                num_chunks = (valid_count + chunk_size - 1) // chunk_size
                state = _TextWorkState(
                    text_column=valid_texts,
                    chunk_size=chunk_size,
                    num_chunks=num_chunks,
                    tokenizer=tokenizer,
                    backend=backend,
                    native_encoder=native_encoder,
                    eos_id=tokenizer.eos_token_id,
                    append_eos=config.append_eos,
                    truncate=not config.pack_sequences,
                    max_length=config.max_length,
                    include_attention_mask=include_attention_mask,
                    packing_strategy=packing_strategy,
                )
                if _can_thread_native(state, num_proc):
                    table, kept_rows = _run_threaded_workers(state, num_proc)
                elif _can_fork(num_proc, valid_count, tokenizer):
                    table, kept_rows = _run_fork_workers(state, num_proc)
                else:
                    table, kept_rows = _run_in_process(state)
        finally:
            if owns_encoder and native_encoder is not None:
                native_encoder.close()

        if kept_rows == 0:
            raise ValueError(
                f"Every example in the '{split_name}' split was dropped during tokenization "
                f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / "
                f"text_field) or an assistant_message_template that does not match the rendered assistant turn, "
                f"not max_length={config.max_length}. Inspect one raw example against the config."
            )
        report_rejected_rows(
            original_len,
            kept_rows,
            f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        )
        fp_key = (
            f"{dataset._fingerprint}|{config.model_name_or_path}|{config.text_field}|{config.max_length}|"
            f"{config.append_eos}|{config.pack_sequences}|{packing_strategy}|{config.tokenizer_backend}|{kept_rows}"
        )
        fingerprint = hashlib.md5(fp_key.encode()).hexdigest()[:16]
        return Dataset(InMemoryTable(table), fingerprint=fingerprint)

    return run_load_rank_first(execute, operation_name)


def can_fuse_text_pack(config: PreprocessingConfig, tokenizer: Any) -> bool:
    """Whether text tokenization and packing can fuse per ``PACK_BATCH_ROWS`` chunk with identical output."""
    return (
        not config.is_vlm
        and config.mode == "text"
        and config.pack_sequences
        and not config.train_on_completions_only
        and config.append_eos
        and getattr(tokenizer, "eos_token_id", None) is not None
    )


def tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """Batched raw-text tokenization emitting ``int32`` ``input_ids`` (and ``attention_mask`` when unpacked)."""
    return _run_text_pipeline(dataset, tokenizer, config, split_name, packing_strategy=None)


def tokenize_and_pack_text_dataset(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """Fused raw-text tokenization and TRL packing per ``PACK_BATCH_ROWS`` chunk in one parallel pass."""
    return _run_text_pipeline(dataset, tokenizer, config, split_name, packing_strategy=config.packing_strategy)


def tokenize_and_pack_text_to_ipc(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str,
    split_dir: str,
) -> tuple[int, str] | None:
    """Fused raw-text C99 BPE tokenization, BFD packing, and direct Arrow IPC ``writev()`` streaming to ``split_dir``.

    Returns ``(total_packed_rows, fingerprint)`` on success, or ``None`` when the input or tokenizer requires the
    standard in-memory PyArrow path.
    """
    packing_strategy = config.packing_strategy
    if sys.platform == "win32" or packing_strategy not in ("bfd", "bfd_split"):
        return None
    original_len = len(dataset)
    if original_len == 0:
        return None

    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    num_proc = resolve_map_num_proc(config.num_proc)
    backend = find_fast_backend_tokenizer(tokenizer)
    if isinstance(tokenizer, DirectTextTokenizer):
        native_encoder: NativeBpeEncoder | None = tokenizer.native_encoder
        owns_encoder = False
    else:
        native_encoder = build_native_bpe_encoder(
            backend,
            tokenizer_file=find_tokenizer_json_path(tokenizer),
            num_threads=num_proc,
        )
        owns_encoder = True

    if native_encoder is None:
        return None

    operation_name = f"tokenizing and packing {split_name}"
    logger.info(f"Tokenizing {split_name} split ({original_len} examples)...")

    def execute() -> tuple[int, str] | None:
        with pause_cyclic_gc():
            return _execute_paused()

    def _execute_paused() -> tuple[int, str] | None:
        schema_bytes, info_template = resolve_packed_text_ipc_schema()
        ipc_res: tuple[list[str], int, int, int] | None = None
        lazy_pq = extract_lazy_parquet_source(dataset, config.text_field)
        if lazy_pq is not None:
            pq_path, pq_file = lazy_pq
            with unpadded_untruncated(backend):
                ipc_res = native_encoder.encode_parquet_to_arrow_ipc(
                    pq_path,
                    pq_file,
                    config.text_field,
                    backend,
                    split_dir=split_dir,
                    schema_bytes=schema_bytes,
                    batch_size=PACK_BATCH_ROWS,
                    eos_id=tokenizer.eos_token_id,
                    append_eos=config.append_eos,
                    truncate=not config.pack_sequences,
                    max_length=config.max_length,
                    packing_strategy=packing_strategy,
                    num_threads=num_proc,
                    min_shard_bytes=FAST_IPC_MIN_SHARD_BYTES,
                    max_files=FAST_IPC_MAX_SHARDS,
                )
        if ipc_res is None:
            valid_texts = _extract_valid_texts(dataset, config.text_field)
            valid_count = len(valid_texts)
            if valid_count == 0:
                raise ValueError(
                    f"Every example in the '{split_name}' split was dropped during tokenization "
                    f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / "
                    f"text_field) or an assistant_message_template that does not match the rendered assistant turn, "
                    f"not max_length={config.max_length}. Inspect one raw example against the config."
                )
            with unpadded_untruncated(backend):
                ipc_res = native_encoder.encode_and_pack_to_arrow_ipc(
                    valid_texts,
                    backend,
                    split_dir=split_dir,
                    schema_bytes=schema_bytes,
                    batch_size=PACK_BATCH_ROWS,
                    eos_id=tokenizer.eos_token_id,
                    append_eos=config.append_eos,
                    truncate=not config.pack_sequences,
                    max_length=config.max_length,
                    packing_strategy=packing_strategy,
                    num_threads=num_proc,
                    min_shard_bytes=FAST_IPC_MIN_SHARD_BYTES,
                    max_files=FAST_IPC_MAX_SHARDS,
                )
        if ipc_res is None:
            return None
        filenames, kept_rows, total_packed_rows, total_arrow_bytes = ipc_res
        if kept_rows == 0 or total_packed_rows == 0:
            raise ValueError(
                f"Every example in the '{split_name}' split was dropped during tokenization "
                f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / "
                f"text_field) or an assistant_message_template that does not match the rendered assistant turn, "
                f"not max_length={config.max_length}. Inspect one raw example against the config."
            )
        report_rejected_rows(
            original_len,
            kept_rows,
            f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        )
        fp_key = (
            f"{dataset._fingerprint}|{config.model_name_or_path}|{config.text_field}|{config.max_length}|"
            f"{config.append_eos}|{config.pack_sequences}|{packing_strategy}|{config.tokenizer_backend}|{kept_rows}"
        )
        fingerprint = hashlib.md5(fp_key.encode()).hexdigest()[:16]
        write_ipc_split_sidecars(
            split_dir,
            filenames=filenames,
            total_arrow_bytes=total_arrow_bytes,
            fingerprint=fingerprint,
            info_template=info_template,
        )
        return total_packed_rows, fingerprint

    try:
        return run_load_rank_first(execute, operation_name)
    finally:
        if owns_encoder and native_encoder is not None:
            native_encoder.close()
