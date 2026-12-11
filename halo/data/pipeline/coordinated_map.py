"""Rank-coordinated dataset map, filter, whole-dataset transform and pack: the load rank runs each operation to a
deterministic cache file and the others load it back. Set ``HF_DATASETS_CACHE`` to a directory all ranks share."""

import contextlib
import copy
import dataclasses
import functools
import hashlib
import inspect
import logging
import os
import shutil
import sys
import types
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict, DatasetInfo, Features, LargeList, List, Value, load_from_disk
from datasets import Image as ImageFeature
from datasets import fingerprint as hf_fingerprint
from datasets.arrow_writer import ArrowWriter
from datasets.table import InMemoryTable
from multiprocess.reduction import ForkingPickler
from trl.data_utils import _pack_bfd, _pack_wrapped

from halo.data.arrow_ipc import save_dataset_fast, write_arrow_ipc_file
from halo.data.pipeline.map_cache_key import (
    carry_cache_key,
    map_cache_file_name,
    packed_cache_file_name,
    stamp_cache_key,
    transform_cache_name,
)
from halo.data.pipeline.map_column_types import (
    build_pinned_map_fn,
    build_typed_map_fn,
    has_json_columns,
    has_json_leaves,
    merge_retyped_columns,
)
from halo.data.pipeline.rejected_rows import dataset_total_size, is_valid_example, report_rejected_rows
from halo.data.preprocessed.bpe_encoder import pack_bfd_arrow_table, warm_native_chat_pack
from halo.data.sources.dataset_cache import publish_cached_download
from halo.env import env_int
from halo.hardware import available_cpu_count
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.consensus import rank_consensus, store_join_recorded_failure
from halo.runtime.filesystem import fs_aware_makedirs, is_fs_load_rank
from halo.runtime.ranks import get_global_rank, get_local_world_size, is_local_main_process

logger = logging.getLogger(__name__)

_DEFAULT_IS_VALID_EXAMPLE = is_valid_example
# All 29 Python str.strip() whitespace codepoints (Unicode White_Space plus ASCII separators \x1c-\x1f).
_PYTHON_BLANK_OR_EMPTY_REGEX = (
    r"\A[\x09-\x0d\x1c-\x20\x85\xa0\x{1680}\x{2000}-\x{200a}\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}]*\z"
)
# Where :func:`scratch_dataset_maps` redirects coordinated operations, for its block.
_scratch_cache_dir: str | None = None

# The rows TRL's ``pack_dataset`` packs as one unit: its batched map leaves ``batch_size`` at the datasets default.
PACK_BATCH_ROWS = inspect.signature(Dataset.map).parameters["batch_size"].default


def _pack_wrapped_with_document_lengths(examples: pa.Table, seq_length: int) -> pa.Table:
    """TRL's wrapped pack plus the ``seq_lengths`` its chunks lack: each row's pieces of the source documents, cut at
    document ends and at the chunk edge, summing to the row length."""
    packed = _pack_wrapped(examples, seq_length)
    document_ends = np.cumsum(pc.list_value_length(examples["input_ids"]).to_numpy(zero_copy_only=False))
    total = int(document_ends[-1]) if len(document_ends) else 0
    chunk_starts = np.arange(0, total, seq_length)
    # Unique drops the empty documents' repeated ends.
    cuts = np.unique(np.concatenate(([0], document_ends, chunk_starts, [total])))
    pieces = np.diff(cuts).astype(np.int32)
    row_of_piece = cuts[:-1] // seq_length
    offsets = np.concatenate(([0], np.cumsum(np.bincount(row_of_piece, minlength=len(chunk_starts))))).astype(np.int32)
    lengths = pa.ListArray.from_arrays(offsets, pa.array(pieces, type=pa.int32()))
    return packed.append_column("seq_lengths", lengths)


_TRL_PACKERS = {
    "bfd": functools.partial(_pack_bfd, on_seq_length_overflow="truncate"),
    "bfd_split": functools.partial(_pack_bfd, on_seq_length_overflow="split"),
    "wrapped": _pack_wrapped_with_document_lengths,
}


def get_scratch_cache_dir() -> str | None:
    """Active :func:`scratch_dataset_maps` staging directory, or ``None`` outside one."""
    return _scratch_cache_dir


def pack_arrow_table(table: pa.Table, seq_length: int, strategy: str) -> pa.Table:
    """Pack one Arrow batch of tokenized rows with the same TRL packer :func:`coordinated_pack` uses."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    if strategy in ("bfd", "bfd_split"):
        packed = pack_bfd_arrow_table(table, seq_length, split_overflow=(strategy == "bfd_split"))
        if packed is not None:
            return packed
    return _TRL_PACKERS[strategy](table, seq_length)


def dataset_num_proc_override() -> int | None:
    """``None`` while unset; below 1 raises."""
    name = "HALO_DATASET_NUM_PROC"
    override = env_int(name, None)
    if override is not None and override < 1:
        raise ValueError(
            f"{name}={override} is invalid: the num_proc override must be >= 1 "
            f"(use 1 to disable dataset-map multiprocessing)."
        )
    return override


def _resolve_dataset_num_proc() -> int:
    """Three quarters of the CPUs this process may use, at most 64. The load rank runs a coordinated operation while
    its node's other ranks wait and read its cache files back; those ranks compute only on a per-rank key (a
    pre-sharded load), sharing the count then."""
    override = dataset_num_proc_override()
    if override is not None:
        return override
    # max(1, ...): datasets reads 0 as "no multiprocessing" on some paths and rejects it on others.
    return max(1, min(available_cpu_count() * 3 // 4, 64))


DATASET_NUM_PROC = _resolve_dataset_num_proc()


def resolve_map_num_proc(configured: int | None) -> int:
    """Unset means the toolkit default, not 1 worker."""
    return configured or DATASET_NUM_PROC


def _maps_in_workers(num_proc: int | None) -> bool:
    """At 1 or below ``datasets`` gets ``None`` and maps in process."""
    return num_proc is not None and num_proc > 1


def datasets_cache_dir() -> str:
    return os.environ.get("HF_DATASETS_CACHE") or str(datasets.config.HF_DATASETS_CACHE)


def ensure_cache_dir() -> str:
    """COLLECTIVE: :func:`datasets_cache_dir` (inside :func:`scratch_dataset_maps`, its staging dir), so a read-only or
    full volume raises on every rank."""
    cache_dir = _scratch_cache_dir or datasets_cache_dir()
    fs_aware_makedirs(cache_dir, writer_rank=is_local_main_process)
    return cache_dir


def reject_self_capturing_fn(func: Callable, num_proc: int | None, operation: str) -> None:
    """Refuse a bound method as a multi-worker map callable: at ``num_proc > 1`` dill pickles its whole ``self``
    graph to every worker, the model and under EP the unpicklable process groups included."""
    if not _maps_in_workers(num_proc):
        return
    target = func.func if isinstance(func, functools.partial) else func
    if inspect.ismethod(target):
        owner = type(getattr(target, "__self__", None)).__name__
        raise TypeError(
            f"{operation} got the bound method {owner}.{target.__name__} with num_proc={num_proc}. "
            f"Every worker would pickle its `self` — including the model and, under EP, the DeepEP/"
            f"NCCL process groups. Use a module-level function and pass its state via fn_kwargs."
        )


def _load_map_callable(payload: bytes, cache_key: str) -> Callable:
    """The bare callable a :class:`_PickledOnceCallable` pickled; ``cache_key`` only enters the fingerprint."""
    return ForkingPickler.loads(payload)


class _PickledOnceCallable:
    """A multi-worker map callable that pickles itself once: ``datasets`` pickles the callable into each task serially,
    about a second each for a captured tokenizer. ``cache_key`` rides along so the fingerprint ``datasets`` takes of
    the bytes, which hold no helper's source, changes with the cache name."""

    def __init__(self, fn: Callable, fn_kwargs: dict | None, cache_key: str):
        self._fn = functools.partial(fn, **fn_kwargs) if fn_kwargs else fn
        self._cache_key = cache_key
        self._payload: bytes | None = None

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def __reduce__(self):
        if self._payload is None:
            # The pickler the pool's task queue uses, so a worker rebuilds what a per-task pickle would carry.
            self._payload = bytes(ForkingPickler.dumps(self._fn))
        return _load_map_callable, (self._payload, self._cache_key)


def _remove_columns_by_split(
    dataset: DatasetDict, remove_columns: str | list[str] | None
) -> dict[str, list[str]] | None:
    """Each split's own list where a split lacks a column another split holds, a source's schemas not matching; None
    where the one list fits every split. A column no split holds stays listed, for ``datasets`` to refuse the typo."""
    if not remove_columns:
        return None
    listed = [remove_columns] if isinstance(remove_columns, str) else remove_columns
    held = set().union(*(split.column_names for split in dataset.values()))
    by_split = {
        name: [column for column in listed if column in split.column_names or column not in held]
        for name, split in dataset.items()
    }
    return None if all(len(columns) == len(listed) for columns in by_split.values()) else by_split


def _split_map_work(
    dataset: DatasetDict,
    fns: dict[str, Callable],
    remove_columns: dict[str, str | list[str] | None],
    desc: str | None,
    op_kwargs: dict,
) -> Callable[..., DatasetDict]:
    """``DatasetDict.map`` per split, each with its own function and columns to remove, as
    :func:`coordinated_dataset_operation` work. Not ``Dataset.map``, whose ``on_mixed_types`` default turns a mixed-type
    column into JSON where ``DatasetDict.map`` raises."""
    map_kwargs = {key: value for key, value in op_kwargs.items() if key != "remove_columns"}
    return lambda cache_file_names, **kwargs: DatasetDict(
        {
            name: DatasetDict({name: split}).map(
                fns[name],
                remove_columns=remove_columns[name],
                cache_file_names={name: cache_file_names[name]},
                desc=desc,
                **map_kwargs,
                **kwargs,
            )[name]
            for name, split in dataset.items()
        }
    )


def _operation_work(
    operation: str, dataset: Dataset | DatasetDict, fn: Callable, desc: str | None, op_kwargs: dict
) -> Callable[..., Dataset | DatasetDict]:
    """``datasets``' own map or filter of ``fn`` as :func:`coordinated_dataset_operation` work. A ``DatasetDict`` whose
    splits differ in the columns ``remove_columns`` lists maps per split."""
    if operation == "map" and isinstance(dataset, DatasetDict):
        by_split = _remove_columns_by_split(dataset, op_kwargs.get("remove_columns"))
        if by_split is not None:
            return _split_map_work(dataset, dict.fromkeys(dataset, fn), by_split, desc, op_kwargs)
    run_operation = getattr(dataset, operation)
    return lambda **kwargs: run_operation(fn, desc=desc, **op_kwargs, **kwargs)


def _typed_map_work(
    dataset: Dataset | DatasetDict, fn: Callable, desc: str | None, op_kwargs: dict, operation_name: str
) -> Callable[..., Dataset | DatasetDict]:
    """The map as :func:`coordinated_dataset_operation` work over a dataset with a ``Json``-bearing column: each split
    maps ``fn`` typed by its own such columns (:func:`build_typed_map_fn`), then :func:`merge_retyped_columns`."""
    remove_columns = op_kwargs.get("remove_columns")
    typed = functools.partial(
        build_typed_map_fn,
        fn,
        batched=op_kwargs.get("batched", False),
        writer_batch_size=op_kwargs.get("writer_batch_size"),
        operation=operation_name,
    )
    if isinstance(dataset, Dataset):
        run = _operation_work("map", dataset, typed(dataset.features, remove_columns), desc, op_kwargs)
    else:
        by_split = _remove_columns_by_split(dataset, remove_columns) or dict.fromkeys(dataset, remove_columns)
        fns = {name: typed(split.features, by_split[name]) for name, split in dataset.items()}
        run = _split_map_work(dataset, fns, by_split, desc, op_kwargs)
    return lambda **kwargs: merge_retyped_columns(run(**kwargs), operation_name)


def _undecoded_image_feature(feature: Any) -> Any:
    """``feature`` with each ``Image`` in it read as stored; one with a ``mode`` stays decoded, as its decode converts."""
    if isinstance(feature, ImageFeature):
        return ImageFeature(decode=False) if feature.decode and feature.mode is None else feature
    if isinstance(feature, dict):
        return type(feature)({name: _undecoded_image_feature(field) for name, field in feature.items()})
    if isinstance(feature, List | LargeList):
        return dataclasses.replace(feature, feature=_undecoded_image_feature(feature.feature))
    return feature


def _with_undecoded_images(dataset: Dataset | DatasetDict) -> Dataset | DatasetDict:
    """``dataset`` handing a map each ``Image`` value as stored, ``{"bytes", "path"}``, its Arrow data shared."""
    if isinstance(dataset, DatasetDict):
        return DatasetDict({name: _with_undecoded_images(split) for name, split in dataset.items()})
    # How Dataset.cast_column switches a decode flag; its cast of a list of images would rewrite the whole dataset.
    view = copy.deepcopy(dataset)
    view.info.features = _undecoded_image_feature(dataset.features)
    return view


def _cached_map_or_filter(
    operation: str,
    dataset: Dataset | DatasetDict,
    fn: Callable,
    desc: str | None,
    num_proc: int,
    op_kwargs: dict,
    cache_key_extras: dict | None = None,
    decode_images: bool = True,
) -> Dataset | DatasetDict:
    """Shared body of the map and filter seams, so they cannot drift on which kwargs they refuse, which callables they
    reject or what enters the cache name."""
    operation_name = f"{operation} operation ({desc})" if desc else f"{operation} operation"
    if not decode_images and op_kwargs.get("features") is None:
        raise ValueError(
            f"{operation_name} reads images undecoded (decode_images=False) without features=: its output would type "
            f"each image column it passes on as the undecoded input does, and every later reader would get "
            f"{{'bytes', 'path'}} dicts. Pass features= with every output column's type."
        )
    # Execution knobs coordinated_dataset_operation sets itself: the on-disk cache is the cross-rank transport.
    owned = sorted(set(op_kwargs) & {"keep_in_memory", "load_from_cache_file"})
    if owned:
        raise TypeError(
            f"{operation_name} does not accept {owned}: coordinated dataset operations own these "
            f"execution knobs, so the value would be ignored. Drop them; the worker count is the "
            f"op's own num_proc parameter."
        )
    reject_self_capturing_fn(fn, num_proc, operation_name)
    # A map given ``features`` types every column by them.
    pinned = op_kwargs.get("features") if operation == "map" else None
    json_typed = operation == "map" and pinned is None and has_json_columns(dataset)
    json_pinned = pinned is not None and has_json_leaves(pinned)
    cache_file_name = map_cache_file_name(
        operation,
        fn,
        dataset,
        desc,
        op_kwargs,
        cache_key_extras=cache_key_extras,
        json_typed=json_typed or json_pinned,
        decode_images=decode_images,
    )
    # Wrapped after the naming, which reads the bare callable's source and closure. A coroutine function stays bare:
    # datasets' map and filter pick their async path off the callable they are handed.
    if _maps_in_workers(num_proc) and not inspect.iscoroutinefunction(fn):
        fn = _PickledOnceCallable(fn, op_kwargs.pop("fn_kwargs", None), cache_file_name)

    source = dataset if decode_images else _with_undecoded_images(dataset)
    if json_typed:
        work = _typed_map_work(source, fn, desc, op_kwargs, operation_name)
    else:
        if json_pinned:
            fn = build_pinned_map_fn(fn, pinned, batched=op_kwargs.get("batched", False))
        work = _operation_work(operation, source, fn, desc, op_kwargs)

    return coordinated_dataset_operation(
        work,
        dataset=dataset,
        operation_name=operation_name,
        num_proc=num_proc,
        cache_file_name=cache_file_name,
    )


def coordinated_map(
    dataset: Dataset | DatasetDict,
    map_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    cache_key_extras: dict | None = None,
    decode_images: bool = True,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.map``; ``cache_key_extras`` keys the output-affecting tunables
    the function's source and closure do not show. ``decode_images=False`` hands ``map_fn`` each ``Image`` value as
    stored, ``{"bytes", "path"}``, so an image it passes on keeps its encoded bytes; it needs ``features`` pinned."""
    return _cached_map_or_filter("map", dataset, map_fn, desc, num_proc, map_kwargs, cache_key_extras, decode_images)


def coordinated_filter(
    dataset: Dataset | DatasetDict,
    filter_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    **filter_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.filter``."""
    return _cached_map_or_filter("filter", dataset, filter_fn, desc, num_proc, filter_kwargs)


def _run_or_record(work: Callable[[], Any], label: str) -> tuple[Any, BaseException | None]:
    """``(result, failure)``, any ``BaseException`` recorded: a rank-local raise would strand the peers in the join
    that follows, which raises it on every rank."""
    logger.info(f"{label}...")
    try:
        result = work()
    except BaseException as e:
        return None, e
    logger.info(f"{label} completed")
    return result, None


def _reject_operation_failure(failure: BaseException | None, operation_name: str) -> None:
    """COLLECTIVE (store join): the failing rank re-raises its own exception, whose type callers rely on, the peers a
    ``RuntimeError`` with the cause. The store carries the join, since peers wait out the writer's whole map."""
    store_join_recorded_failure("dataset_op", failure, f"Dataset operation {operation_name!r}")


def run_load_rank_first(work: Callable[[], Any], operation_name: str) -> Any:
    """COLLECTIVE (two store joins): run ``work`` on the load rank first, then every other rank, for work whose first
    run fills a cache. A failure in either phase raises on every rank. Never call it inside a main-first block, which
    would hold the peers outside both joins."""
    global_rank = get_global_rank()
    is_main = is_fs_load_rank()
    result, failure = None, None
    if is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Main (rank {global_rank})")
    _reject_operation_failure(failure, operation_name)
    if not is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Rank {global_rank} from the main rank's output")
    _reject_operation_failure(failure, operation_name)
    return result


def coordinated_dataset_operation(
    operation_fn: Callable,
    dataset: Dataset | DatasetDict,
    operation_name: str,
    num_proc: int | None,
    cache_file_name: str,
) -> Dataset | DatasetDict:
    """COLLECTIVE: run a dataset op under :func:`run_load_rank_first` into ``cache_file_name``, which other ranks load.
    In a main-first block ``ensure_cache_dir``'s barrier would run on the main rank alone, skewing the store joins."""
    cache_dir = ensure_cache_dir()

    # Run the CUDA-live consensus unconditionally outside any rank-local num_proc check (coordinated_pack caps
    # num_proc by per-rank batch count, and heterogeneous nodes can differ in available_cpu_count).
    cuda_mod = getattr(sys.modules.get("torch"), "cuda", None)
    cuda_live = bool(cuda_mod is not None and cuda_mod.is_initialized())
    any_cuda = rank_consensus(cuda_live).any_ok

    # Cap large worker counts proportionally on small datasets (e.g. 2k-row Offline GRPO splits) BEFORE follower
    # division so load rank and followers agree on unsharded vs sharded cache paths and avoid spawning 64 workers.
    # Also run medium (<= 4096-row) post-CUDA splits in-process to avoid forking multi-hundred-GiB CUDA/EP page tables.
    if _maps_in_workers(num_proc) and num_proc > 8:
        total_rows = (
            sum(len(split_ds) for split_ds in dataset.values())
            if isinstance(dataset, DatasetDict)
            else (len(dataset) if hasattr(dataset, "__len__") else 0)
        )
        if total_rows <= 256:
            num_proc = 1
        elif total_rows <= 4096:
            num_proc = 1 if any_cuda else min(num_proc, max(8, total_rows // 256))
        else:
            num_proc = min(num_proc, max(8, total_rows // 256))
    # A follower computes only on a per-rank key, when all the node's followers map at once, so each takes its share.
    if _maps_in_workers(num_proc) and not is_fs_load_rank():
        num_proc = max(1, num_proc // get_local_world_size())
    # None, not 1: HF still spawns a subprocess at num_proc=1.
    effective_num_proc = num_proc if _maps_in_workers(num_proc) else None
    operation_kwargs = {"num_proc": effective_num_proc, "load_from_cache_file": True}

    if isinstance(dataset, DatasetDict):
        split_cache_names = {split: cache_file_name.replace(".arrow", f"_{split}.arrow") for split in dataset}
        operation_kwargs["cache_file_names"] = {
            split: os.path.join(cache_dir, name) for split, name in split_cache_names.items()
        }
    else:
        operation_kwargs["cache_file_name"] = os.path.join(cache_dir, cache_file_name)

    result = run_load_rank_first(functools.partial(operation_fn, **operation_kwargs), operation_name)

    # HF's _fingerprint/cache_files diverge between writer and loader ranks, so stamp a rank-stable key.
    if isinstance(dataset, DatasetDict):
        for split, split_ds in result.items():
            stamp_cache_key(split_ds, split_cache_names[split])
    else:
        stamp_cache_key(result, cache_file_name)

    return result


@contextlib.contextmanager
def scratch_dataset_maps(staging_dir: str):
    """Every map inside the block writes under ``staging_dir``, removed on exit, including maps that would otherwise
    sit in the process-lifetime ``$TMPDIR/hf_datasets-*`` (``datasets`` has no setting, so its module-level holder is
    swapped). For work no later run re-reads, done by one process: other ranks would key elsewhere."""
    global _scratch_cache_dir
    caching = datasets.is_caching_enabled()
    held_temp_dir, held_cache_dir = hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES, _scratch_cache_dir
    os.makedirs(staging_dir)
    hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = types.SimpleNamespace(name=staging_dir)
    _scratch_cache_dir = staging_dir
    datasets.disable_caching()
    try:
        yield
    finally:
        if caching:
            datasets.enable_caching()
        hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = held_temp_dir
        _scratch_cache_dir = held_cache_dir
        try:
            shutil.rmtree(staging_dir)
        except OSError as exc:  # never in place of the block's own error
            logger.warning(f"Could not remove the dataset-preparation staging directory {staging_dir}: {exc}")


def coordinated_dataset_transform(
    dataset: Dataset,
    transform: Callable[[], Dataset],
    operation_name: str,
    cache_key_extras: dict,
) -> Dataset:
    """COLLECTIVE: run a transform that cannot take a cache file (TRL's ``_prepare_dataset``, whose maps key random
    fingerprints) once per filesystem scope, publishing it for other ranks and later runs. ``transform`` runs on the
    load rank alone, so it issues no collective."""
    run_token = broadcast_from_rank0(uuid.uuid4().hex)
    target = os.path.join(
        ensure_cache_dir(), transform_cache_name(operation_name, dataset, cache_key_extras, run_token)
    )

    def prepare_into(tmp_path: str) -> None:
        # Named like the publish's own temp dirs, so its stale-publish reaper collects one a crash left.
        with scratch_dataset_maps(f"{target}.tmp-{uuid.uuid4().hex}"):
            save_dataset_fast(transform(), tmp_path)

    def publish_and_load() -> Dataset:
        publish_cached_download(
            target,
            f"{target}.lock",
            operation_name,
            prepare_into,
            live_fingerprint=None,
            fresh_fingerprint=lambda: None,
        )
        return load_from_disk(target)

    result = run_load_rank_first(publish_and_load, operation_name)
    stamp_cache_key(result, os.path.basename(target))
    return result


_DEFAULT_COORDINATED_FILTER = coordinated_filter


def _is_primitive_list_type(dt: pa.DataType) -> bool:
    if not (pa.types.is_list(dt) or pa.types.is_large_list(dt)):
        return False
    vt = dt.value_type
    return (
        pa.types.is_integer(vt)
        or pa.types.is_floating(vt)
        or pa.types.is_boolean(vt)
        or pa.types.is_string(vt)
        or pa.types.is_large_string(vt)
    )


def _is_plain_string_type(dt: pa.DataType) -> bool:
    return pa.types.is_string(dt) or pa.types.is_large_string(dt)


def _is_plain_string_feature(feature: Any) -> bool:
    return feature is None or type(feature) is Value


def _list_element_feature(feature: Any) -> Any:
    if isinstance(feature, (list, tuple)):
        return feature[0] if len(feature) == 1 else None
    return getattr(feature, "feature", None)


def _is_vectorizable_message_list(dt: pa.DataType, feature: Any) -> bool:
    if not (pa.types.is_list(dt) or pa.types.is_large_list(dt)):
        return False
    elem_type = dt.value_type
    if not pa.types.is_struct(elem_type):
        return False
    field_types = {field.name: field.type for field in elem_type}
    if len(field_types) != elem_type.num_fields:
        return False
    if "role" not in field_types and "content" not in field_types:
        return False
    content_type = field_types.get("content")
    if content_type is not None and not (_is_plain_string_type(content_type) or pa.types.is_null(content_type)):
        return False
    if feature is not None:
        elem_feat = _list_element_feature(feature)
        if not isinstance(elem_feat, dict):
            return False
        if "content" in elem_feat and not _is_plain_string_feature(elem_feat["content"]):
            return False
    return True


def _non_blank_string_mask(col: pa.Array | pa.ChunkedArray) -> np.ndarray:
    blank = pc.fill_null(pc.match_substring_regex(col, _PYTHON_BLANK_OR_EMPTY_REGEX), True)
    blank_np = (blank.combine_chunks() if isinstance(blank, pa.ChunkedArray) else blank).to_numpy(zero_copy_only=False)
    return ~np.asarray(blank_np, dtype=np.bool_)


def _message_list_content_mask(fcol: pa.Array | pa.ChunkedArray) -> np.ndarray:
    elem_type = fcol.type.value_type
    field_types = {field.name: field.type for field in elem_type}
    content_type = field_types.get("content")
    has_string_content = content_type is not None and _is_plain_string_type(content_type)
    chunks = fcol.chunks if isinstance(fcol, pa.ChunkedArray) else [fcol]
    parts: list[np.ndarray] = []
    for arr in chunks:
        n_chunk = len(arr)
        if n_chunk == 0:
            continue
        if arr.null_count == n_chunk:
            parts.append(np.zeros(n_chunk, dtype=np.bool_))
            continue
        offs = arr.offsets.to_numpy(zero_copy_only=False)
        start_off, end_off = int(offs[0]), int(offs[-1])
        rel = offs - start_off
        vals = arr.values.slice(start_off, end_off - start_off)
        if len(vals) == 0:
            parts.append(np.zeros(n_chunk, dtype=np.bool_))
            continue
        if has_string_content:
            elem_ok = _non_blank_string_mask(vals.field("content"))
        else:
            elem_ok = np.zeros(len(vals), dtype=np.bool_)
        if vals.null_count:
            # A non-empty list containing a null element is not all-dict messages, so is_content_bearing returns True.
            elem_ok = elem_ok | pc.is_null(vals).to_numpy(zero_copy_only=False)
        cs = np.empty(len(elem_ok) + 1, dtype=np.int64)
        cs[0] = 0
        np.cumsum(elem_ok, out=cs[1:])
        chunk_ok = (cs[rel[1:]] - cs[rel[:-1]]) > 0
        if arr.null_count:
            chunk_ok &= ~pc.is_null(arr).to_numpy(zero_copy_only=False)
        parts.append(chunk_ok)
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.bool_)


def _can_vectorize_valid_filter(ds: Dataset, filter_field: str) -> bool:
    """Whether ``is_valid_example(row, filter_field)`` is exact via PyArrow C++ SIMD on ``ds``."""
    if ds._format_type is not None:
        return False
    if filter_field in ds.column_names:
        fcol_type = ds.data.column(filter_field).type
        feat = ds.features.get(filter_field) if ds.features is not None else None
        if _is_primitive_list_type(fcol_type):
            if feat is not None and not _is_plain_string_feature(_list_element_feature(feat)):
                return False
        elif _is_plain_string_type(fcol_type):
            if not _is_plain_string_feature(feat):
                return False
        elif not _is_vectorizable_message_list(fcol_type, feat):
            return False
    if "attention_mask" in ds.column_names:
        mt = ds.data.column("attention_mask").type
        if not (pa.types.is_list(mt) or pa.types.is_large_list(mt)):
            return False
        if not (pa.types.is_integer(mt.value_type) or pa.types.is_boolean(mt.value_type)):
            return False
    return True


def _resolve_valid_example_mask(ds: Dataset, filter_field: str) -> np.ndarray:
    """Boolean keep mask matching :func:`is_valid_example` across chunks, slices, nulls, and ``_indices``."""
    n_rows = len(ds)
    if filter_field not in ds.column_names:
        return np.zeros(n_rows, dtype=np.bool_)

    fcol = ds.data.column(filter_field)
    fcol_type = fcol.type
    if _is_plain_string_type(fcol_type):
        keep = np.array(_non_blank_string_mask(fcol), dtype=np.bool_, copy=True)
    elif _is_primitive_list_type(fcol_type):
        valid = pc.fill_null(pc.greater(pc.list_value_length(fcol), 0), False)
        valid_np = (valid.combine_chunks() if isinstance(valid, pa.ChunkedArray) else valid).to_numpy(
            zero_copy_only=False
        )
        keep = np.array(valid_np, dtype=np.bool_, copy=True)
    else:
        keep = np.array(_message_list_content_mask(fcol), dtype=np.bool_, copy=True)

    if "attention_mask" in ds.column_names:
        mcol = ds.data.column("attention_mask")
        chunks = mcol.chunks if isinstance(mcol, pa.ChunkedArray) else [mcol]
        mask_parts: list[np.ndarray] = []
        for arr in chunks:
            n_chunk = len(arr)
            if n_chunk == 0:
                continue
            if arr.null_count == n_chunk:
                mask_parts.append(np.ones(n_chunk, dtype=np.bool_))
                continue
            offs = arr.offsets.to_numpy(zero_copy_only=False)
            start_off, end_off = int(offs[0]), int(offs[-1])
            vals = arr.values.slice(start_off, end_off - start_off)
            if pa.types.is_boolean(vals.type):
                nz_arr = pc.fill_null(vals, False) if vals.null_count else vals
            else:
                zero = pa.scalar(0, type=vals.type)
                nz_arr = pc.fill_null(pc.not_equal(vals, zero), False) if vals.null_count else pc.not_equal(vals, zero)
            nz = nz_arr.to_numpy(zero_copy_only=False).astype(np.bool_, copy=False)
            rel = offs - start_off
            cs = np.empty(len(nz) + 1, dtype=np.int64)
            cs[0] = 0
            np.cumsum(nz, out=cs[1:])
            chunk_ok = (cs[rel[1:]] - cs[rel[:-1]]) > 0
            if arr.null_count:
                chunk_ok |= pc.is_null(arr).to_numpy(zero_copy_only=False)
            mask_parts.append(chunk_ok)
        mask_ok = np.concatenate(mask_parts) if mask_parts else np.empty(0, dtype=np.bool_)
        keep &= mask_ok

    if ds._indices is not None:
        idx = ds._indices.column(0).combine_chunks().to_numpy(zero_copy_only=False)
        keep = keep[idx]
    return keep


def _filter_valid_split_fast(ds: Dataset, filter_field: str) -> Dataset:
    n_rows = len(ds)
    if n_rows == 0:
        return ds
    keep = _resolve_valid_example_mask(ds, filter_field)
    if int(keep.sum()) == n_rows:
        return ds
    keep_indices = np.flatnonzero(keep)
    return carry_cache_key(ds, ds.select(keep_indices, keep_in_memory=True), f"filter_valid:{filter_field}")


def filter_valid_examples(
    dataset: Dataset | DatasetDict,
    *,
    filter_field: str = "input_ids",
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
) -> Dataset | DatasetDict:
    """COLLECTIVE: drop rejection sentinel rows via PyArrow SIMD when every rank agrees, else
    :func:`coordinated_filter`."""
    local_fast = (
        is_valid_example is _DEFAULT_IS_VALID_EXAMPLE
        and coordinated_filter is _DEFAULT_COORDINATED_FILTER
        and (
            (
                isinstance(dataset, DatasetDict)
                and all(_can_vectorize_valid_filter(split, filter_field) for split in dataset.values())
            )
            or (isinstance(dataset, Dataset) and _can_vectorize_valid_filter(dataset, filter_field))
        )
    )
    if rank_consensus(local_fast).all_ok:
        if isinstance(dataset, DatasetDict):
            return DatasetDict(
                {name: _filter_valid_split_fast(split, filter_field) for name, split in dataset.items()}
            )
        return _filter_valid_split_fast(dataset, filter_field)
    return coordinated_filter(
        dataset,
        functools.partial(is_valid_example, filter_field=filter_field),
        desc=desc or f"filtering rejected {filter_field}",
        num_proc=num_proc,
    )


def coordinated_map_and_filter(
    dataset: Dataset | DatasetDict,
    process_fn: Callable,
    filter_field: str = "input_ids",
    num_proc: int = DATASET_NUM_PROC,
    remove_columns: list[str] | None = None,
    desc: str | None = None,
    cache_key_extras: dict | None = None,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: :func:`coordinated_map`, given ``map_kwargs`` too, then a filter dropping the rejection rows."""
    original_size = dataset_total_size(dataset)

    processed = coordinated_map(
        dataset,
        process_fn,
        desc=desc,
        num_proc=num_proc,
        remove_columns=remove_columns,
        cache_key_extras=cache_key_extras,
        **map_kwargs,
    )
    filtered = filter_valid_examples(
        processed,
        filter_field=filter_field,
        desc=f"filtering rejected {filter_field}",
        num_proc=num_proc,
    )

    report_rejected_rows(original_size, dataset_total_size(filtered), f"processing (checked via {filter_field})")
    return filtered


def _pack_batches(batch_starts: pa.Table, rows: Dataset, seq_length: int, strategy: str) -> pa.Table:
    """Packed rows of each ``PACK_BATCH_ROWS``-row batch from a ``batch_start``, packed alone as in TRL's map."""
    starts = batch_starts.column("batch_start").to_pylist()
    return pa.concat_tables(
        [pack_arrow_table(rows[start : start + PACK_BATCH_ROWS], seq_length, strategy) for start in starts]
    )


_DEFAULT_PACK_BATCHES = _pack_batches


def is_default_pack_batches() -> bool:
    """Whether ``_pack_batches`` has not been monkeypatched by a test."""
    return _pack_batches is _DEFAULT_PACK_BATCHES


def pack_arrow_table_batches(table: pa.Table, seq_length: int, strategy: str, num_workers: int = 1) -> pa.Table:
    """Pack an in-memory Arrow table in exact ``PACK_BATCH_ROWS`` batches matching :func:`coordinated_pack` bit-for-bit."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    if "attention_mask" in table.column_names:
        table = table.drop(["attention_mask"])
    n_rows = table.num_rows
    if n_rows == 0:
        empty_cols = [pa.array([], type=table.schema.field(name).type) for name in table.column_names]
        empty_cols.append(pa.array([], type=pa.list_(pa.int32())))
        return pa.Table.from_arrays(empty_cols, names=[*table.column_names, "seq_lengths"])
    bounds = [(start, min(PACK_BATCH_ROWS, n_rows - start)) for start in range(0, n_rows, PACK_BATCH_ROWS)]
    workers = min(max(1, num_workers), len(bounds))
    if workers > 1:
        if strategy in ("bfd", "bfd_split"):
            warm_native_chat_pack()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            packed_slices = list(
                pool.map(lambda span: pack_arrow_table(table.slice(span[0], span[1]), seq_length, strategy), bounds)
            )
    else:
        packed_slices = [
            pack_arrow_table(table.slice(start, length), seq_length, strategy) for start, length in bounds
        ]
    return packed_slices[0] if len(packed_slices) == 1 else pa.concat_tables(packed_slices)


def _extract_backing_arrow_table(dataset: Dataset) -> tuple[pa.Table, pa.Array | None] | None:
    """Return ``(table, indices)`` for ``dataset`` without eagerly materializing ``table.take(indices)``."""
    table = getattr(dataset.data, "table", None)
    if not isinstance(table, pa.Table):
        schema = getattr(dataset.data, "schema", None)
        num_cols = getattr(dataset.data, "num_columns", None)
        if isinstance(schema, pa.Schema) and isinstance(num_cols, int) and hasattr(dataset.data, "column"):
            table = pa.Table.from_arrays([dataset.data.column(i) for i in range(num_cols)], schema=schema)
        else:
            return None
    indices = dataset._indices.column(0).combine_chunks() if dataset._indices is not None else None
    expected_rows = len(indices) if indices is not None else table.num_rows
    if expected_rows != len(dataset):
        return None
    return table, indices


def _pack_in_process(
    documents: Dataset,
    seq_length: int,
    strategy: str,
    num_workers: int,
    cache_file_path: str,
    cache_key_name: str,
    *,
    load_from_cache_file: bool,
) -> Dataset | None:
    """Pack ``documents`` in-process via GIL-releasing C99/Arrow threads, reusing or writing ``cache_file_path``."""
    caching = datasets.is_caching_enabled()
    if caching and load_from_cache_file and os.path.isfile(cache_file_path):
        return Dataset.from_file(cache_file_path, split=documents.split)

    extracted = _extract_backing_arrow_table(documents)
    if extracted is None:
        return None
    table, indices = extracted
    if "seq_lengths" in table.column_names:
        return None

    n_rows = len(indices) if indices is not None else table.num_rows
    bounds = [(start, min(PACK_BATCH_ROWS, n_rows - start)) for start in range(0, n_rows, PACK_BATCH_ROWS)]
    is_wrapped = strategy == "wrapped"
    split_overflow = strategy == "bfd_split"

    def _pack_slice(span: tuple[int, int]) -> pa.Table | None:
        start, length = span
        sl = table.take(indices.slice(start, length)) if indices is not None else table.slice(start, length)
        if is_wrapped:
            return _pack_wrapped_with_document_lengths(sl, seq_length)
        return pack_bfd_arrow_table(sl, seq_length, split_overflow=split_overflow)

    workers = min(max(1, num_workers), len(bounds))
    if workers > 1:
        if not is_wrapped:
            warm_native_chat_pack()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            packed_slices = list(pool.map(_pack_slice, bounds))
    else:
        packed_slices = [_pack_slice(span) for span in bounds]

    if any(chunk is None for chunk in packed_slices):
        return None

    packed_table = pa.concat_tables(packed_slices)
    features = Features.from_arrow_schema(packed_table.schema)
    if documents.info.features is not None:
        src_schema = documents.data.schema
        preserved = {
            k: v
            for k, v in documents.info.features.items()
            if k in features and not pa.types.is_fixed_size_list(src_schema.field(k).type)
        }
        features = Features({**features, **preserved})
        packed_table = packed_table.cast(features.arrow_schema)

    if caching:
        tmp_path = f"{cache_file_path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            if not write_arrow_ipc_file(packed_table, features, tmp_path):
                with ArrowWriter(path=tmp_path, features=features) as writer:
                    writer.write_table(packed_table)
                    writer.finalize()
            os.replace(tmp_path, cache_file_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise
        return Dataset.from_file(cache_file_path, split=documents.split)

    fingerprint = hashlib.md5(cache_key_name.encode()).hexdigest()
    return Dataset(
        InMemoryTable(packed_table),
        info=DatasetInfo(features=features),
        split=documents.split,
        fingerprint=fingerprint,
    )


def coordinated_pack(
    dataset: Dataset,
    seq_length: int,
    strategy: str = "bfd",
    split: str = "train",
    num_proc: int = DATASET_NUM_PROC,
) -> Dataset:
    """COLLECTIVE: TRL's ``pack_dataset`` into a deterministic cache file the other ranks reuse. Workers pack whole
    batches, so rows match TRL's single-process pack at any worker count. The packed rows carry no ``attention_mask``:
    the packing collator builds its own and drops it."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    operation_name = f"packing the {split} split"
    documents = dataset.remove_columns("attention_mask") if "attention_mask" in dataset.column_names else dataset
    # Wrapped rows once packed without ``seq_lengths``: a distinct name never serves those.
    cache_strategy = "wrapped_documents" if strategy == "wrapped" else strategy
    cache_file_name = packed_cache_file_name(documents, cache_strategy, seq_length, split)
    num_batches = (len(dataset) + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS if len(dataset) else 0
    effective_workers = max(1, min(num_proc, num_batches))  # no idle worker, and no datasets warning about one

    def pack_rows(**operation_kwargs) -> Dataset:
        if not len(dataset):  # inside the work, so a rank's empty shard raises on every rank
            raise ValueError(f"Cannot pack the {split} split: it has no rows.")
        if strategy in ("bfd", "bfd_split", "wrapped") and _pack_batches is _DEFAULT_PACK_BATCHES:
            fast_workers = operation_kwargs.get("num_proc") or 1
            fast_packed = _pack_in_process(
                documents,
                seq_length,
                strategy,
                fast_workers,
                operation_kwargs["cache_file_name"],
                cache_file_name,
                load_from_cache_file=bool(operation_kwargs.get("load_from_cache_file", True)),
            )
            if fast_packed is not None:
                return fast_packed
        # Fallback: workers split the map's input contiguously at any boundary, so rows are the batches, not documents.
        batch_starts = Dataset.from_dict({"batch_start": list(range(0, len(dataset), PACK_BATCH_ROWS))})
        pack = functools.partial(
            _pack_batches, rows=documents.with_format("arrow"), seq_length=seq_length, strategy=strategy
        )
        if _maps_in_workers(operation_kwargs.get("num_proc")):
            if strategy in ("bfd", "bfd_split") and _pack_batches is _DEFAULT_PACK_BATCHES:
                warm_native_chat_pack()
            pack = _PickledOnceCallable(pack, None, cache_file_name)
        return batch_starts.with_format("arrow").map(
            pack, batched=True, batch_size=1, remove_columns=["batch_start"], desc=operation_name, **operation_kwargs
        )

    packed = coordinated_dataset_operation(
        pack_rows,
        dataset=dataset,
        operation_name=operation_name,
        num_proc=effective_workers,
        cache_file_name=cache_file_name,
    )
    # TRL's own restore: the input's format, its format columns joined by the ones the packer added.
    source_format = documents.format
    added = [name for name in packed.column_names if name not in documents.column_names]
    return packed.with_format(
        source_format["type"],
        columns=source_format["columns"] + added,
        output_all_columns=source_format["output_all_columns"],
        **source_format["format_kwargs"],
    )
