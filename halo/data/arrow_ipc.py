"""Parallel Arrow IPC dataset writer compatible with HF ``datasets.load_from_disk``."""

import contextlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pyarrow as pa
from datasets import Dataset, DatasetInfo
from datasets.fingerprint import generate_fingerprint
from datasets.splits import SplitDict, SplitInfo
from datasets.table import InMemoryTable

from halo.hardware import available_cpu_count

# Minimum Arrow table size before splitting a single split's IPC output across parallel writer threads.
FAST_IPC_MIN_SHARD_BYTES = 8 * 1024 * 1024
FAST_IPC_MAX_SHARDS = 16
_IPC_EOS_MARKER = b"\xff\xff\xff\xff\x00\x00\x00\x00"

_packed_text_schema_cache: tuple[bytes, DatasetInfo] | None = None


def resolve_packed_text_ipc_schema() -> tuple[bytes, DatasetInfo]:
    """Capture the exact Arrow IPC Schema message bytes (without trailing EOS) and HF ``DatasetInfo`` for
    packed raw-text ``(input_ids: list<int32>, seq_lengths: list<int32>)`` tables."""
    global _packed_text_schema_cache
    if _packed_text_schema_cache is not None:
        return _packed_text_schema_cache
    empty_ids = pa.array([], type=pa.list_(pa.int32()))
    empty_tbl = pa.Table.from_arrays([empty_ids, empty_ids], names=["input_ids", "seq_lengths"])
    empty_ds = Dataset(InMemoryTable(empty_tbl))
    hf_meta = json.dumps({"info": {"features": empty_ds.info.features.to_dict()}}).encode("utf-8")
    schema = empty_tbl.schema.with_metadata({b"huggingface": hf_meta})
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, schema):
        pass
    raw = sink.getvalue().to_pybytes()
    if not raw.endswith(_IPC_EOS_MARKER):
        raise RuntimeError("Unexpected PyArrow IPC stream EOS marker.")
    schema_bytes = raw[: -len(_IPC_EOS_MARKER)]
    if len(schema_bytes) % 8 != 0:
        raise RuntimeError(f"Expected 8-byte aligned Arrow IPC schema header, got {len(schema_bytes)} bytes.")
    _packed_text_schema_cache = (schema_bytes, empty_ds.info)
    return _packed_text_schema_cache


def write_ipc_split_sidecars(
    split_dir: str,
    *,
    filenames: list[str],
    total_arrow_bytes: int,
    fingerprint: str,
    info_template: DatasetInfo,
) -> int:
    """Write HF ``datasets`` ``state.json`` and ``dataset_info.json`` beside pre-written Arrow IPC stream files."""
    state = {
        "_data_files": [{"filename": name} for name in filenames],
        "_fingerprint": fingerprint,
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": None,
    }
    state_path = os.path.join(split_dir, "state.json")
    with open(state_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)

    info = info_template.copy()
    info.dataset_size = total_arrow_bytes
    info.size_in_bytes = total_arrow_bytes
    info.splits = None
    info.write_to_directory(split_dir)

    info_path = os.path.join(split_dir, "dataset_info.json")
    return total_arrow_bytes + os.path.getsize(info_path) + os.path.getsize(state_path)


def _is_simple_scalar_arrow_type(dt: pa.DataType) -> bool:
    return (
        pa.types.is_integer(dt)
        or pa.types.is_floating(dt)
        or pa.types.is_boolean(dt)
        or pa.types.is_string(dt)
        or pa.types.is_large_string(dt)
        or pa.types.is_binary(dt)
        or pa.types.is_large_binary(dt)
        or pa.types.is_null(dt)
    )


def _is_simple_arrow_type(dt: pa.DataType, *, max_depth: int = 4) -> bool:
    if _is_simple_scalar_arrow_type(dt):
        return True
    if max_depth > 0:
        if pa.types.is_list(dt) or pa.types.is_large_list(dt):
            return _is_simple_arrow_type(dt.value_type, max_depth=max_depth - 1)
        if pa.types.is_struct(dt):
            return len(dt) > 0 and all(_is_simple_arrow_type(field.type, max_depth=max_depth - 1) for field in dt)
    return False


def _is_simple_feature_dict(feat: Any, *, max_depth: int = 4) -> bool:
    if isinstance(feat, list):
        return max_depth > 0 and len(feat) == 1 and _is_simple_feature_dict(feat[0], max_depth=max_depth - 1)
    if not isinstance(feat, dict):
        return False
    if "_type" in feat:
        ftype = feat["_type"]
        if ftype == "Value":
            return True
        if ftype in ("Sequence", "List", "LargeList"):
            return max_depth > 0 and _is_simple_feature_dict(feat.get("feature"), max_depth=max_depth - 1)
        return False
    return (
        max_depth > 0
        and bool(feat)
        and all(_is_simple_feature_dict(child, max_depth=max_depth - 1) for child in feat.values())
    )


def extract_fast_ipc_table(dataset: Dataset) -> pa.Table | None:
    """Return the backing ``pa.Table`` when ``dataset`` can be written directly as Arrow IPC streams, else ``None``."""
    if not isinstance(dataset, Dataset):
        return None
    if dataset._format_type is not None or dataset._format_kwargs:
        return None
    if dataset._format_columns is not None and set(dataset._format_columns) != set(dataset.column_names):
        return None
    if dataset.info.features is None or len(dataset) == 0:
        return None
    table = getattr(dataset.data, "table", None)
    if not isinstance(table, pa.Table):
        schema = getattr(dataset.data, "schema", None)
        num_cols = getattr(dataset.data, "num_columns", None)
        if isinstance(schema, pa.Schema) and isinstance(num_cols, int) and hasattr(dataset.data, "column"):
            table = pa.Table.from_arrays([dataset.data.column(i) for i in range(num_cols)], schema=schema)
        else:
            return None
    if not all(_is_simple_arrow_type(field.type) for field in table.schema):
        return None
    if not all(_is_simple_feature_dict(f) for f in dataset.info.features.to_dict().values()):
        return None
    if dataset._indices is not None:
        try:
            indices = dataset._indices.column(0).combine_chunks()
            table = table.take(indices)
        except (pa.ArrowInvalid, pa.ArrowCapacityError):
            return None
    if table.num_rows != len(dataset):
        return None
    return table


def write_arrow_ipc_file(table: pa.Table, features: Any, path: str) -> bool:
    """Write ``table`` directly to a single HF ``datasets``-compatible Arrow IPC stream file when ``table.schema``
    already matches ``features.arrow_schema`` with simple Arrow types; returns ``False`` to fall back to
    ``ArrowWriter``."""
    target_schema = features.arrow_schema
    if table.schema != target_schema:
        return False
    if not all(_is_simple_arrow_type(field.type) for field in table.schema):
        return False
    feat_dict = features.to_dict()
    if not all(_is_simple_feature_dict(f) for f in feat_dict.values()):
        return False
    hf_meta = json.dumps({"info": {"features": feat_dict}}).encode("utf-8")
    merged_meta = {**(table.schema.metadata or {}), b"huggingface": hf_meta}
    schema = table.schema.with_metadata(merged_meta)
    with pa.OSFile(path, "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
        for batch in table.to_batches():
            writer.write_batch(batch)
    return True


def write_arrow_ipc_split(
    table: pa.Table,
    dataset: Dataset,
    split_dir: str,
    *,
    num_workers: int,
    fingerprint: str | None = None,
    min_shard_bytes: int = FAST_IPC_MIN_SHARD_BYTES,
) -> int:
    """Write ``table`` as an HF ``datasets``-compatible Arrow IPC stream tree in parallel; returns total byte size."""
    os.makedirs(split_dir, exist_ok=True)
    hf_meta = json.dumps({"info": {"features": dataset.info.features.to_dict()}}).encode("utf-8")
    merged_meta = {**(table.schema.metadata or {}), b"huggingface": hf_meta}
    schema = table.schema.with_metadata(merged_meta)

    batches = table.to_batches()
    if num_workers > 1 and table.nbytes >= min_shard_bytes and table.num_rows >= 4:
        size_cap = max(1, table.nbytes // max(1, min_shard_bytes))
        target_files = min(FAST_IPC_MAX_SHARDS, num_workers, table.num_rows, size_cap)
        if len(batches) < target_files:
            chunk_rows = max(1, (table.num_rows + target_files - 1) // target_files)
            batches = table.to_batches(max_chunksize=chunk_rows)
        num_files = min(target_files, len(batches))
    else:
        num_files = 1

    filenames = [f"data-{i:05d}-of-{num_files:05d}.arrow" for i in range(num_files)]
    if num_files == 1:
        groups = [batches]
    else:
        batch_bytes = [b.nbytes for b in batches]
        rem_bytes = sum(batch_bytes)
        groups = []
        cursor = 0
        n_batches = len(batches)
        for file_idx in range(num_files):
            rem_files = num_files - file_idx
            if rem_files == 1:
                groups.append(batches[cursor:])
                break
            target = (rem_bytes + rem_files - 1) // rem_files
            start = cursor
            acc = 0
            while cursor < n_batches - (rem_files - 1):
                acc += batch_bytes[cursor]
                cursor += 1
                if acc >= target:
                    break
            groups.append(batches[start:cursor])
            rem_bytes = max(0, rem_bytes - acc)

    def _write_file(item: tuple[int, list[pa.RecordBatch]]) -> int:
        idx, group = item
        path = os.path.join(split_dir, filenames[idx])
        with pa.OSFile(path, "wb") as sink:
            with pa.ipc.new_stream(sink, schema) as writer:
                for batch in group:
                    writer.write_batch(batch)
            return int(sink.tell())

    state = {
        "_data_files": [{"filename": name} for name in filenames],
        "_fingerprint": fingerprint or dataset._fingerprint or generate_fingerprint(dataset),
        "_format_columns": dataset._format_columns,
        "_format_kwargs": dataset._format_kwargs,
        "_format_type": dataset._format_type,
        "_output_all_columns": dataset._output_all_columns,
        "_split": str(dataset.split) if dataset.split is not None else None,
    }
    state_path = os.path.join(split_dir, "state.json")

    if num_files == 1:
        total_arrow_bytes = _write_file((0, groups[0]))
        with open(state_path, "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, sort_keys=True)
    else:
        with ThreadPoolExecutor(max_workers=num_files) as pool:
            futs = [pool.submit(_write_file, item) for item in enumerate(groups)]
            with open(state_path, "w", encoding="utf-8") as handle:
                json.dump(state, handle, indent=2, sort_keys=True)
            try:
                total_arrow_bytes = sum(fut.result() for fut in futs)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(state_path)
                raise

    info = dataset.info.copy()
    info.dataset_size = total_arrow_bytes
    info.size_in_bytes = total_arrow_bytes
    if dataset.split is not None:
        info.splits = SplitDict(
            {
                str(dataset.split): SplitInfo(
                    name=str(dataset.split), num_bytes=total_arrow_bytes, num_examples=table.num_rows
                )
            }
        )
    else:
        info.splits = None
    info.write_to_directory(split_dir)

    info_path = os.path.join(split_dir, "dataset_info.json")
    return total_arrow_bytes + os.path.getsize(info_path) + os.path.getsize(state_path)


def save_dataset_fast(dataset: Dataset, output_dir: str, *, num_workers: int | None = None) -> None:
    """Save one ``Dataset`` via parallel Arrow IPC streams when eligible, falling back to ``save_to_disk``."""
    table = extract_fast_ipc_table(dataset)
    if table is not None:
        workers = num_workers if num_workers is not None else min(FAST_IPC_MAX_SHARDS, max(1, available_cpu_count()))
        write_arrow_ipc_split(table, dataset, output_dir, num_workers=workers)
    else:
        dataset.save_to_disk(output_dir)


def save_dataset_dict_fast(splits: dict[str, Dataset], output_dir: str, num_workers: int) -> None:
    """Save a ``DatasetDict`` via parallel Arrow IPC streams for simple tables, falling back per split otherwise."""
    os.makedirs(output_dir, exist_ok=True)
    for split_name, split_data in splits.items():
        save_dataset_fast(split_data, os.path.join(output_dir, split_name), num_workers=num_workers)
    with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as handle:
        json.dump({"splits": list(splits)}, handle)
