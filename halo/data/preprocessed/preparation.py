"""Offline dataset preparation: tokenize, optionally pack, then save or shard the artifact beside its stamp."""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any

import pyarrow as pa
from datasets import Dataset, DatasetDict
from datasets.fingerprint import generate_fingerprint
from datasets.splits import SplitDict, SplitInfo

from halo.data.chat_render import resolve_final_turn_closers
from halo.data.pipeline.coordinated_map import coordinated_pack, resolve_map_num_proc
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig, is_chat_bake
from halo.data.preprocessed.shard_index import SHARD_INDEX_FILE, ShardIndex, ShardInfo, write_stamped_sidecar
from halo.data.preprocessed.text_tokenization import can_fuse_text_pack, tokenize_and_pack_text_dataset
from halo.data.preprocessed.tokenization import resolve_label_eos_token_ids, tokenize_dataset, tokenize_vlm_dataset
from halo.data.sources.paths import METADATA_FILE, eval_split_name
from halo.data.vlm_detection import carried_image_columns
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_setup import resolve_tokenizer

logger = logging.getLogger(__name__)

# Minimum Arrow table size before splitting a single split's IPC output across parallel writer threads.
_FAST_IPC_MIN_SHARD_BYTES = 8 * 1024 * 1024
_FAST_IPC_MAX_SHARDS = 16


def _is_simple_arrow_type(dt: pa.DataType) -> bool:
    if pa.types.is_integer(dt) or pa.types.is_floating(dt) or pa.types.is_boolean(dt):
        return True
    if pa.types.is_string(dt) or pa.types.is_large_string(dt):
        return True
    if pa.types.is_list(dt) or pa.types.is_large_list(dt):
        vt = dt.value_type
        return (
            pa.types.is_integer(vt)
            or pa.types.is_floating(vt)
            or pa.types.is_boolean(vt)
            or pa.types.is_string(vt)
            or pa.types.is_large_string(vt)
        )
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


def _extract_fast_ipc_table(dataset: Dataset) -> pa.Table | None:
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
        indices = dataset._indices.column(0).combine_chunks()
        table = table.take(indices)
    if table.num_rows != len(dataset):
        return None
    return table


def _write_arrow_ipc_split(
    table: pa.Table,
    dataset: Dataset,
    split_dir: str,
    *,
    num_workers: int,
    fingerprint: str | None = None,
    min_shard_bytes: int = _FAST_IPC_MIN_SHARD_BYTES,
) -> int:
    """Write ``table`` as an HF ``datasets``-compatible Arrow IPC stream tree in parallel; returns total byte size."""
    os.makedirs(split_dir, exist_ok=True)
    hf_meta = json.dumps({"info": {"features": dataset.info.features.to_dict()}}).encode("utf-8")
    merged_meta = {**(table.schema.metadata or {}), b"huggingface": hf_meta}
    schema = table.schema.with_metadata(merged_meta)

    batches = table.to_batches()
    if num_workers > 1 and table.nbytes >= min_shard_bytes and table.num_rows >= 4:
        target_files = min(_FAST_IPC_MAX_SHARDS, num_workers, table.num_rows)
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
    with open(state_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)

    return sum(os.path.getsize(os.path.join(split_dir, f)) for f in os.listdir(split_dir))


def _save_dataset_dict_fast(splits: dict[str, Dataset], output_dir: str, num_workers: int) -> None:
    """Save a ``DatasetDict`` via parallel Arrow IPC streams for simple tables, falling back per split otherwise."""
    os.makedirs(output_dir, exist_ok=True)
    for split_name, split_data in splits.items():
        split_dir = os.path.join(output_dir, split_name)
        table = _extract_fast_ipc_table(split_data)
        if table is not None:
            _write_arrow_ipc_split(table, split_data, split_dir, num_workers=num_workers)
        else:
            split_data.save_to_disk(split_dir)
    with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as handle:
        json.dump({"splits": list(splits)}, handle)


def shard_dataset(
    dataset: Dataset,
    num_shards: int,
    output_dir: str,
    split_name: str = "train",
) -> ShardIndex:
    """Arrow files, the remainder distributed to the first shards; empty shards skipped."""
    total_examples = len(dataset)
    base_shard_size = total_examples // num_shards
    remainder = total_examples % num_shards

    shards = []
    start_idx = 0

    shard_dir = os.path.join(output_dir, split_name)
    os.makedirs(shard_dir, exist_ok=True)

    logger.info(f"Sharding {split_name} into {num_shards} shards...")

    specs: list[tuple[int, int, int]] = []
    for shard_id in range(num_shards):
        shard_size = base_shard_size + (1 if shard_id < remainder else 0)
        if shard_size == 0:
            continue
        specs.append((shard_id, start_idx, shard_size))
        start_idx += shard_size

    fast_table = _extract_fast_ipc_table(dataset)
    if fast_table is not None and specs:
        workers = min(_FAST_IPC_MAX_SHARDS, max(1, available_cpu_count()), len(specs))

        def _write_shard(spec: tuple[int, int, int]) -> ShardInfo:
            sid, s0, slen = spec
            shard_folder = os.path.join(shard_dir, f"shard_{sid:04d}")
            byte_size = _write_arrow_ipc_split(
                fast_table.slice(s0, slen),
                dataset,
                shard_folder,
                num_workers=1,
                fingerprint=f"{dataset._fingerprint}_shard_{sid}",
            )
            return ShardInfo(id=sid, path=f"{split_name}/shard_{sid:04d}", num_examples=slen, byte_size=byte_size)

        if workers == 1:
            shards = [_write_shard(spec) for spec in specs]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                shards = list(pool.map(_write_shard, specs))
    else:
        for shard_id, s0, shard_size in specs:
            shard_folder = os.path.join(shard_dir, f"shard_{shard_id:04d}")
            dataset.select(range(s0, s0 + shard_size)).save_to_disk(shard_folder)
            byte_size = sum(os.path.getsize(os.path.join(shard_folder, f)) for f in os.listdir(shard_folder))
            shards.append(
                ShardInfo(
                    id=shard_id,
                    path=f"{split_name}/shard_{shard_id:04d}",
                    num_examples=shard_size,
                    byte_size=byte_size,
                )
            )
            if (shard_id + 1) % 10 == 0:
                logger.info(f"  Created {shard_id + 1}/{num_shards} shards")

    logger.info(f"Created {len(shards)} shards for {split_name}")

    return ShardIndex(
        split=split_name,
        num_shards=len(shards),
        total_examples=total_examples,
        shards=shards,
    )


def _warn_on_shard_count_ceiling(shard_indices: dict[str, ShardIndex], requested_shards: int) -> None:
    """Warn of the data-parallel ceiling a split with fewer rows than ``requested_shards`` sets: empty shards are
    skipped, and a rank with no shard fails its train split or has its eval gather refused."""
    ceiling = min(index.num_shards for index in shard_indices.values())
    if ceiling >= requested_shards:
        return
    per_split = ", ".join(f"{split}={index.num_shards}" for split, index in sorted(shard_indices.items()))
    logger.warning(
        "Requested --num_shards %d but a split had too few examples to fill them (%s): empty shards are "
        "skipped. This dataset can only train at data_parallel_size <= %d — above that, ranks without a "
        "shard get zero examples (train: hard failure; eval: rejected to avoid a metrics-gather hang). "
        "Lower --num_shards or raise --test_size so every split has >= the intended DP degree.",
        requested_shards,
        per_split,
        ceiling,
    )


def _reject_unconsumed_image_columns(dataset: Dataset | DatasetDict, config: PreprocessingConfig) -> None:
    """Refuse a source image column (the spellings the runtime dispatch routes on) no ``images_field`` names:
    tokenization drops every source column, so its images would vanish without a diagnostic."""
    unconsumed = sorted(carried_image_columns(dataset) - {config.images_field})
    if not unconsumed:
        return
    raise ValueError(
        f"The source dataset carries the image column(s) {unconsumed}, which this run consumes "
        f"nowhere (images_field={config.images_field!r}, is_vlm={config.is_vlm}): tokenization drops "
        f"every source column, so the images would be silently discarded and the artifact would bake "
        f"the rows' text alone. Prepare it with --is_vlm --images_field <column>, or drop the column(s)."
    )


def _resolve_baked_splits(dataset: Dataset | DatasetDict) -> tuple[Dataset | None, Dataset | None]:
    """``(train, test)``, a lone ``validation`` split baked as ``test``; any other split is left out with a warning."""
    if isinstance(dataset, Dataset):
        return dataset, None
    test_source = eval_split_name(dataset)
    unbaked = sorted(set(dataset) - {"train", test_source})
    if unbaked:
        logger.warning(f"The input's split(s) {unbaked} are not baked: the prepared dataset holds train and test only")
    if test_source not in (None, "test"):
        logger.info(f"Baking the input's {test_source!r} split as the prepared dataset's 'test' split")
    return dataset.get("train"), dataset[test_source] if test_source else None


def _tokenize_splits(
    splits: dict[str, Dataset | None],
    tokenizer_or_processor: Any,
    config: PreprocessingConfig,
    eos_token_ids: frozenset[int] | None,
) -> dict[str, Dataset]:
    tokenize = tokenize_vlm_dataset if config.is_vlm else tokenize_dataset
    tokenized = {}
    for split, split_data in splits.items():
        if split_data is None:
            continue
        if can_fuse_text_pack(config, tokenizer_or_processor):
            tokenized[split] = tokenize_and_pack_text_dataset(split_data, tokenizer_or_processor, config, split)
            continue
        rows = tokenize(split_data, tokenizer_or_processor, config, split, eos_token_ids=eos_token_ids)
        if config.pack_sequences:
            rows = coordinated_pack(
                rows,
                seq_length=config.max_length,
                strategy=config.packing_strategy,
                split=split,
                num_proc=resolve_map_num_proc(config.num_proc),
            )
        tokenized[split] = rows
    return tokenized


def _has_pixel_values(tokenized: dict[str, Dataset], config: PreprocessingConfig) -> bool:
    """Warns when a VLM bake stored no pixels."""
    train = tokenized.get("train")
    if not config.is_vlm or train is None:
        return False
    # The VLM schema is uniform (vision columns exist as nulls), so presence proves nothing; count non-nulls via Arrow.
    has_pixels = "pixel_values" in train.column_names and train.data.column("pixel_values").null_count < len(train)
    if not has_pixels:
        # Legitimate for a text-only corpus, but also what a dropped images column looks like; training reads is_vlm.
        logger.warning(
            "VLM preprocessing produced NO pixel_values: every row baked text only, while the "
            "artifact is stamped is_vlm=True. If the images live in a separate column, name it "
            "with --images_field; if they are embedded in the conversation, check "
            "conversation_field."
        )
    return has_pixels


def _write_artifact(
    splits: dict[str, Dataset], metadata: PreprocessedDatasetMetadata, config: PreprocessingConfig, output_dir: str
) -> dict[str, ShardIndex] | None:
    """Save the splits, sharded at ``num_shards > 1``, then the stamp; returns a sharded artifact's shard indices."""
    os.makedirs(output_dir, exist_ok=True)
    shard_indices = None
    if config.num_shards > 1:
        # Test shards like train: a rank with no eval shard would hang gather_for_metrics.
        shard_indices = {}
        for split, split_data in splits.items():
            index = shard_dataset(split_data, config.num_shards, output_dir, split)
            shard_indices[split] = index
            write_stamped_sidecar(os.path.join(output_dir, split, SHARD_INDEX_FILE), index)
        _warn_on_shard_count_ceiling(shard_indices, config.num_shards)
    else:
        # No shard index: every rank loads the whole dataset and its DataLoader splits by DP rank, at any DP size.
        workers = min(_FAST_IPC_MAX_SHARDS, max(1, config.num_proc or available_cpu_count()))
        _save_dataset_dict_fast(splits, output_dir, num_workers=workers)

    write_stamped_sidecar(os.path.join(output_dir, METADATA_FILE), metadata)
    logger.info(f"Saved metadata to {os.path.join(output_dir, METADATA_FILE)}")
    return shard_indices


def preprocess_dataset(
    dataset: Dataset | DatasetDict,
    tokenizer_or_processor: Any,
    config: PreprocessingConfig,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Returns the baked ``train``/``test`` splits, ``metadata`` and, when sharded, ``shard_indices``."""
    _reject_unconsumed_image_columns(dataset, config)
    train_data, test_data = _resolve_baked_splits(dataset)

    # Before tokenizing: training rejects a sharded dataset without a test split; an unsharded one gets a placeholder.
    if output_dir is not None and config.num_shards > 1 and test_data is None:
        raise ValueError(
            f"num_shards={config.num_shards} writes a sharded dataset, which training refuses without a "
            f"'test' split, and this input has none. Cut one with --test_size, or keep --num_shards at 1 "
            f"for an unsharded dataset, which trains with a placeholder test split taken from train."
        )

    # The VLM tokenization takes the processor itself; the metadata needs the tokenizer it wraps.
    tokenizer = resolve_tokenizer(tokenizer_or_processor) if config.is_vlm else tokenizer_or_processor
    # Before any tokenization pass: the set reads the model config, and an unreadable one would surface only later.
    eos_token_ids = (
        resolve_label_eos_token_ids(config, tokenizer) if is_chat_bake(config.mode, config.is_vlm) else None
    )
    splits = {"train": train_data, "test": test_data}
    tokenized = _tokenize_splits(splits, tokenizer_or_processor, config, eos_token_ids)
    metadata = PreprocessedDatasetMetadata(
        model_name=config.model_name_or_path,
        tokenizer_vocab_size=len(tokenizer),
        # The processor's for a VLM bake: it renders with a template of its own.
        rendered_chat_template=tokenizer_or_processor.chat_template if config.mode == "chat" else None,
        eos_token_ids=sorted(eos_token_ids) if eos_token_ids is not None else None,
        final_turn_closer_ids=(
            resolve_final_turn_closers(tokenizer, eos_token_ids, template_owner=tokenizer_or_processor)
            if eos_token_ids is not None
            else None
        ),
        max_length=config.max_length,
        packed=config.pack_sequences,
        packing_strategy=config.packing_strategy if config.pack_sequences else None,
        train_on_completions_only=config.train_on_completions_only,
        is_vlm=config.is_vlm,
        has_pixel_values=_has_pixel_values(tokenized, config),
        num_shards=config.num_shards,
        total_train_examples=len(tokenized.get("train", [])),
        total_test_examples=len(tokenized.get("test", [])),
        config=asdict(config),
    )
    result = {**tokenized, "metadata": metadata}
    if output_dir is not None:
        shard_indices = _write_artifact(tokenized, metadata, config, output_dir)
        if shard_indices is not None:
            result["shard_indices"] = shard_indices
    return result
