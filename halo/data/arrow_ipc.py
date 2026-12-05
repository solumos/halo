"""Parallel Arrow IPC dataset writer compatible with HF ``datasets.load_from_disk``."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pyarrow as pa
from datasets import Dataset, DatasetInfo
from datasets.fingerprint import generate_fingerprint
from datasets.splits import SplitDict, SplitInfo

from halo.hardware import available_cpu_count

# Minimum Arrow table size before splitting a single split's IPC output across parallel writer threads.
FAST_IPC_MIN_SHARD_BYTES = 8 * 1024 * 1024
FAST_IPC_MAX_SHARDS = 16


def _is_simple_scalar_arrow_type(dt: pa.DataType) -> bool:
    return (
        pa.types.is_integer(dt)
        or pa.types.is_floating(dt)
        or pa.types.is_boolean(dt)
        or pa.types.is_string(dt)
        or pa.types.is_large_string(dt)
        or pa.types.is_binary(dt)
        or pa.types.is_large_binary(dt)
    )


def _is_simple_arrow_type(dt: pa.DataType, *, max_list_depth: int = 2) -> bool:
    if _is_simple_scalar_arrow_type(dt):
        return True
    if max_list_depth > 0 and (pa.types.is_list(dt) or pa.types.is_large_list(dt)):
        return _is_simple_arrow_type(dt.value_type, max_list_depth=max_list_depth - 1)
    return False


def _is_simple_feature_dict(feat: Any) -> bool:
    if isinstance(feat, list):
        return len(feat) == 1 and _is_simple_feature_dict(feat[0])
    if not isinstance(feat, dict):
        return False
    ftype = feat.get("_type")
    if ftype == "Value":
        return True
    if ftype in ("Sequence", "List", "LargeList"):
        return _is_simple_feature_dict(feat.get("feature"))
    return False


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


def write_arrow_ipc_split_metadata(
    split_dir: str,
    filenames: list[str],
    total_arrow_bytes: int,
    num_rows: int,
    features: Any,
    *,
    split_name: str | None = None,
    fingerprint: str,
    info: Any = None,
    format_columns: Any = None,
    format_kwargs: Any = None,
    format_type: Any = None,
    output_all_columns: bool = False,
) -> int:
    """Write ``dataset_info.json`` and ``state.json`` beside already-written Arrow IPC split files."""
    split_info = DatasetInfo(features=features) if info is None else info.copy()
    split_info.dataset_size = total_arrow_bytes
    split_info.size_in_bytes = total_arrow_bytes
    if split_name is not None:
        split_info.splits = SplitDict(
            {split_name: SplitInfo(name=split_name, num_bytes=total_arrow_bytes, num_examples=num_rows)}
        )
    else:
        split_info.splits = None
    split_info.write_to_directory(split_dir)

    state = {
        "_data_files": [{"filename": name} for name in filenames],
        "_fingerprint": fingerprint,
        "_format_columns": format_columns,
        "_format_kwargs": format_kwargs or {},
        "_format_type": format_type,
        "_output_all_columns": output_all_columns,
        "_split": split_name,
    }
    state_path = os.path.join(split_dir, "state.json")
    with open(state_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)

    return sum(os.path.getsize(os.path.join(split_dir, f)) for f in os.listdir(split_dir))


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
        target_files = min(FAST_IPC_MAX_SHARDS, num_workers, table.num_rows)
        if len(batches) < target_files:
            chunk_rows = max(1, (table.num_rows + target_files - 1) // target_files)
            batches = table.to_batches(max_chunksize=chunk_rows)
        num_files = min(target_files, len(batches))
    else:
        num_files = 1

    filenames = [f"data-{i:05d}-of-{num_files:05d}.arrow" for i in range(num_files)]
    groups = [
        batches[(i * len(batches)) // num_files : ((i + 1) * len(batches)) // num_files] for i in range(num_files)
    ]

    def _write_file(item: tuple[int, list[pa.RecordBatch]]) -> int:
        idx, group = item
        path = os.path.join(split_dir, filenames[idx])
        with pa.OSFile(path, "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
            for batch in group:
                writer.write_batch(batch)
        return os.path.getsize(path)

    if num_files == 1:
        total_arrow_bytes = _write_file((0, groups[0]))
    else:
        with ThreadPoolExecutor(max_workers=num_files) as pool:
            total_arrow_bytes = sum(pool.map(_write_file, enumerate(groups)))

    return write_arrow_ipc_split_metadata(
        split_dir,
        filenames,
        total_arrow_bytes,
        table.num_rows,
        dataset.info.features,
        split_name=str(dataset.split) if dataset.split is not None else None,
        fingerprint=fingerprint or dataset._fingerprint or generate_fingerprint(dataset),
        info=dataset.info,
        format_columns=dataset._format_columns,
        format_kwargs=dataset._format_kwargs,
        format_type=dataset._format_type,
        output_all_columns=dataset._output_all_columns,
    )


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
