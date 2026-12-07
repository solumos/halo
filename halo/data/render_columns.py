"""The columns a run declares for rendering."""

from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict, Value

from halo.data.pipeline.coordinated_map import coordinated_filter
from halo.data.pipeline.map_cache_key import carry_cache_key, stamp_cache_key
from halo.data.sources.paths import TRAIN_TEST_SPLITS, eval_split_name
from halo.data.vlm_detection import VLM_RAW_IMAGE_COLUMNS
from halo.runtime.consensus import barrier_on_exit, rank_consensus

_DEFAULT_COORDINATED_FILTER = coordinated_filter


def _rendered_splits(dataset: DatasetDict) -> list[str]:
    """``train`` and its held-out split, a lone ``validation`` included."""
    return [split for split in ("train", eval_split_name(dataset)) if split in dataset]


def missing_render_column_splits(dataset: DatasetDict, column: str) -> list[str]:
    """An extra split a source carries is never rendered, so its schema is no contract."""
    return sorted(split for split in _rendered_splits(dataset) if column not in dataset[split].column_names)


def has_render_column(dataset: DatasetDict, column: str) -> bool:
    """Whether any rendered split carries ``column``."""
    return any(column in dataset[split].column_names for split in _rendered_splits(dataset))


def resolve_declared_render_columns(
    conversation_knob: str, conversation_field: str | None, template_columns: Mapping[str, str | None]
) -> dict[str, str]:
    """The column each declared knob names, keyed by the knob; ``conversation_field`` is None when undeclared."""
    return {
        knob: column for knob, column in ((conversation_knob, conversation_field), *template_columns.items()) if column
    }


def reject_missing_render_column(dataset: DatasetDict, path: str, knob: str, column: str) -> None:
    """Refuse a declared render column a raw dataset lacks: a typo otherwise surfaces as a map worker's bare
    ``KeyError`` after the model load, or, for an optional template column, not at all."""
    missing = missing_render_column_splits(dataset, column)
    if not missing:
        return
    available = sorted(set().union(*(dataset[split].column_names for split in _rendered_splits(dataset))))
    raise ValueError(
        f"{knob}='{column}' names a column the dataset {path} does not carry (missing from split(s) "
        f"{missing}; available columns: {available}). Point {knob} at an existing column."
    )


def render_column_checks_across_ranks(path: str, *, sharded: bool) -> AbstractContextManager[None]:
    """COLLECTIVE when ``sharded``: a refusal raised inside raises on every rank. A sharded rank checks only its own
    shards, so one refusing alone would strand its peers in their next collective."""
    return barrier_on_exit(f"The render-column check of dataset {path}") if sharded else nullcontext()


def _resolve_non_empty_mask(dataset: Dataset, conversation_field: str) -> pa.Array | None:
    """Boolean mask of non-null, non-empty ``conversation_field`` rows via PyArrow C++ SIMD, else ``None``."""
    if dataset._format_type is not None:
        return None
    col = dataset.data.column(conversation_field)
    col_type = col.type
    if pa.types.is_list(col_type) or pa.types.is_large_list(col_type):
        valid = pc.fill_null(pc.greater(pc.list_value_length(col), 0), False)
    elif pa.types.is_fixed_size_list(col_type):
        valid = pc.is_valid(col) if col_type.list_size > 0 else pa.array(np.zeros(len(col), dtype=np.bool_))
    elif pa.types.is_string(col_type) or pa.types.is_large_string(col_type):
        # ``Json()`` columns are Arrow strings (e.g. ``"[]"`` / ``"null"``) whose decoded truthiness differs from bytes.
        feat = (dataset.features or {}).get(conversation_field)
        if feat is not None and type(feat) is not Value:
            return None
        valid = pc.fill_null(pc.greater(pc.binary_length(col), 0), False)
    else:
        return None
    combined = valid.combine_chunks() if isinstance(valid, pa.ChunkedArray) else valid
    if dataset._indices is not None:
        indices = dataset._indices.column(0).combine_chunks()
        combined = combined.take(indices)
    return combined


def filter_empty_conversations(dataset: Dataset, conversation_field: str, split_name: str) -> Dataset:
    """A no-op when the field is absent; ``split_name`` keeps the train and test filter caches apart."""
    if conversation_field not in dataset.column_names:
        return dataset

    # Unstamped, the cache name reads the file paths and row count, which an in-place re-save keeps.
    stamp_cache_key(dataset, dataset._fingerprint)
    n_rows = len(dataset)
    use_fast = coordinated_filter is _DEFAULT_COORDINATED_FILTER
    valid_mask = _resolve_non_empty_mask(dataset, conversation_field) if (use_fast and n_rows > 0) else None
    local_fast = use_fast and ((n_rows == 0) or (valid_mask is not None and len(valid_mask) == n_rows))
    if rank_consensus(local_fast).all_ok:
        if n_rows == 0:
            return dataset
        kept_count = int(pc.sum(valid_mask).as_py() or 0)
        if kept_count == n_rows:
            return dataset
        keep_indices = np.flatnonzero(valid_mask.to_numpy(zero_copy_only=False))
        return carry_cache_key(
            dataset,
            dataset.select(keep_indices, keep_in_memory=True),
            f"filter_empty:{conversation_field}:{split_name}",
        )

    def has_valid_conversation(example):
        return example[conversation_field] is not None and len(example[conversation_field]) > 0

    # num_proc=None avoids spawning processes during the distributed loading phase.
    return coordinated_filter(
        dataset,
        has_valid_conversation,
        desc=f"filtering empty {conversation_field} ({split_name})",
        num_proc=None,
    )


def _alias_render_column(
    dataset: DatasetDict, knob: str, field: str | None, target: str, accepted: tuple[str, ...], path: str
) -> DatasetDict:
    """Rename the column ``knob`` declares onto ``target``, the spelling a trainer hard-codes; a name already
    ``accepted`` stays, and a split carrying ``target`` beside it is refused."""
    if not field:
        return dataset
    reject_missing_render_column(dataset, path, knob, field)
    if field in accepted:
        return dataset
    occupied = sorted(name for name, split in dataset.items() if target in split.column_names)
    if occupied:
        raise ValueError(
            f"{knob}='{field}' has to be renamed to '{target}' (the column the trainer reads), but "
            f"split(s) {occupied} already carry one. Point {knob} at '{target}', or drop the other column."
        )
    return DatasetDict(
        {
            name: carry_cache_key(split, split.rename_column(field, target), f"rename:{field}->{target}")
            if field in split.column_names
            else split
            for name, split in dataset.items()
        }
    )


def alias_images_column(dataset: DatasetDict, images_field: str | None, path: str) -> DatasetDict:
    """Rename a declared image column to ``images``: TRL's preference trainers route on an ``image``/``images``
    key and prune every other column, while :func:`~halo.data.vlm_detection.is_vlm_run_across_ranks` reads
    ``images_field``."""
    return _alias_render_column(
        dataset, "images_field", images_field, VLM_RAW_IMAGE_COLUMNS[0], VLM_RAW_IMAGE_COLUMNS, path
    )


def alias_tools_column(dataset: DatasetDict, tools_field: str | None, path: str) -> DatasetDict:
    """Rename a declared tools column to ``tools``, the one column TRL's ``RewardTrainer`` hands its chat
    template, so tools stored elsewhere do not render toolless in silence."""
    return _alias_render_column(dataset, "tools_field", tools_field, "tools", ("tools",), path)


def drop_empty_conversation_rows(dataset: DatasetDict, conversation_field: str | None) -> None:
    """COLLECTIVE: drop rows with an empty conversation, in place; a split without the column keeps every row."""
    if conversation_field is None:
        return
    for split in TRAIN_TEST_SPLITS:
        if split in dataset:
            dataset[split] = filter_empty_conversations(dataset[split], conversation_field, split_name=split)
