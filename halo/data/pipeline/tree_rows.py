"""Tree rows: conversations sharing a prefix up to a configured marker, built into packed-ready trees. Every row is
rendered and tokenized on its own, as the flat pipeline does, so a tree path holds the flat example's tokens; the key
only decides which rows are examined together."""

import functools
import hashlib
import json
from collections.abc import Callable
from itertools import groupby
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict, Features, List, Value
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    close_final_assistant_turn,
    render_conversation,
    resolve_template_conversation,
    tokenize_rendered_batch,
    warn_if_reply_misses_generation_prompt,
)
from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    SpanBounds,
    build_span_labels,
    resolve_span_bounds,
    resolve_spans_or_warn,
    warn_completion_span_miss,
)
from halo.data.conversation import (
    chat_template_kwargs,
    fold_system_into_conversation,
    reject_image_content,
    resolve_json_value,
    resolve_row_tools,
)
from halo.data.pipeline.coordinated_map import coordinated_filter, coordinated_map
from halo.data.pipeline.map_cache_key import carry_cache_key
from halo.data.pipeline.rejected_rows import dataset_total_size, report_rejected_rows
from halo.data.preprocessed.bpe_encoder import build_chat_labels_array
from halo.data.tree_layout import (
    DEPTH_COLUMN,
    POSITION_COLUMN,
    TRAINED_COLUMN,
    build_trie,
    serialize_tree,
    share_limit,
    split_to_budget,
)
from halo.data.turn_markers import tokenize_response_template
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.log import info_logger
from halo.runtime.consensus import agree_probe_across_ranks, rank_consensus, rank_min
from halo.runtime.ranks import is_global_main_process

logger = info_logger(__name__)

SHARE_KEY_COLUMN = "tree_key"
_PRECOMPUTED_SHARE_KEY_COLUMN = "__halo_tree_key__"

_DEFAULT_RENDER_CONVERSATION = render_conversation
_FAST_TREE_RENDER_KEYS = frozenset(
    {
        "system_prompt",
        "model_supports_system_role",
        "add_generation_prompt",
        "interleaved_thinking",
        "reasoning_effort_field",
    }
)

# A shared span under this many tokens is repeated per row, not split off.
MIN_SHARED_TOKENS = 16

# All per token, at the narrowest types: inferred, the two layout columns would be 8-byte integers.
TREE_ROW_FEATURES = Features(
    {
        "input_ids": List(Value("int32")),
        TRAINED_COLUMN: List(Value("bool")),
        POSITION_COLUMN: List(Value("int32")),
        DEPTH_COLUMN: List(Value("int16")),
    }
)

# One per dropped conversation, so the filter removing them also counts them.
_DROPPED_ROW = dict.fromkeys(TREE_ROW_FEATURES, [])
_DEFAULT_COORDINATED_FILTER = coordinated_filter
_DEFAULT_RESOLVE_SPANS_OR_WARN = resolve_spans_or_warn


def _shared_part(conversation: list[dict[str, Any]], markers: tuple[str, ...], requires: str | None) -> Any:
    """Up to and including a marker in the message before the final turn, or the whole conversation if no cut."""
    if len(conversation) < 2 or not isinstance(conversation[-2].get("content"), str):
        return conversation
    content = conversation[-2]["content"]
    found = [marker for marker in markers if content.count(marker) == 1]
    if len(found) != 1:
        return conversation
    cut = content.index(found[0]) + len(found[0])
    if requires is not None and requires not in content[:cut]:
        return conversation
    return [conversation[:-2], {**conversation[-2], "content": content[:cut]}]


def share_key(conversation: list[dict[str, Any]], markers: tuple[str, ...], requires: str | None) -> str:
    """Ends at a marker when exactly one of ``markers`` occurs exactly once in the message before the final turn, after
    ``requires`` if set; any other conversation keys on its whole content, so only an exact duplicate joins it."""
    shared = _shared_part(conversation, markers, requires)
    encoded = json.dumps(shared, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8", "surrogatepass")
    return hashlib.blake2b(encoded, digest_size=16).hexdigest()


def build_share_key_map(
    conversation_field: str, markers: tuple[str, ...], requires: str | None
) -> Callable[[dict[str, list]], dict[str, list]]:
    def key_batch(batch: dict[str, list]) -> dict[str, list]:
        return {
            SHARE_KEY_COLUMN: [
                share_key(resolve_json_value(conversation), markers, requires)
                for conversation in batch[conversation_field]
            ]
        }

    return key_batch


def is_kept_tree(depth: list[int]) -> bool:
    """Filter predicate on the depth column: False for the empty rows that stand for over-length conversations."""
    return bool(depth)


_DEFAULT_IS_KEPT_TREE = is_kept_tree


def _can_vectorize_kept_trees(ds: Dataset) -> bool:
    if ds._format_type is not None or DEPTH_COLUMN not in ds.column_names:
        return False
    col_type = ds.data.column(DEPTH_COLUMN).type
    return pa.types.is_list(col_type) or pa.types.is_large_list(col_type)


def _filter_kept_trees_fast(ds: Dataset) -> Dataset:
    n_rows = len(ds)
    if n_rows == 0:
        return ds
    col = ds.data.column(DEPTH_COLUMN)
    valid = pc.fill_null(pc.greater(pc.list_value_length(col), 0), False)
    keep = (valid.combine_chunks() if isinstance(valid, pa.ChunkedArray) else valid).to_numpy(zero_copy_only=False)
    if ds._indices is not None:
        keep = keep[ds._indices.column(0).combine_chunks().to_numpy(zero_copy_only=False)]
    if int(keep.sum()) == n_rows:
        return ds
    return carry_cache_key(ds, ds.select(np.flatnonzero(keep), keep_in_memory=True), "filter_kept_trees")


def _trained_tokens(
    input_ids: list[int],
    *,
    tokenizer: PreTrainedTokenizer,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    assistant_message_template: str,
    train_on_last_assistant_only: bool,
    span_bounds: SpanBounds,
) -> list[bool]:
    """Which tokens of a flat example the packing completion collator trains: each span through its closing token, never
    the document's first token."""
    spans = resolve_spans_or_warn(
        input_ids,
        response_token_ids,
        eos_token_ids,
        train_on_last_assistant_only=train_on_last_assistant_only,
        span_policy=PACKED_SPAN_POLICY,
        response_prompt_template=assistant_message_template,
        tokenizer=tokenizer,
        row_label="tree row",
        span_bounds=span_bounds,
    )
    trained = [label != LABEL_IGNORE_INDEX for label in build_span_labels(input_ids, input_ids, spans)]
    if trained:
        trained[0] = False
    return trained


def _tokenize_tree_batch(
    rows: list[dict[str, Any]],
    conversations: list[Any],
    *,
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    conversation_field: str,
    tools_field: str | None = None,
    **render_kwargs,
) -> list[list[int]]:
    """Render every row in the batch, batch-tokenize in one tokenizer call, and close open final assistant turns."""
    rendered: list[str] | None = None
    if (
        len(conversations) > 1
        and tools_field is None
        and render_kwargs.get("reasoning_effort_field") is None
        and set(render_kwargs) <= _FAST_TREE_RENDER_KEYS
        and render_conversation is _DEFAULT_RENDER_CONVERSATION
    ):
        conv_source = f"conversation_field '{conversation_field}'"
        system_prompt = render_kwargs.get("system_prompt")
        supports_system = render_kwargs.get("model_supports_system_role", True)
        add_gen = render_kwargs.get("add_generation_prompt", False)
        static_kw = chat_template_kwargs({}, render_kwargs.get("interleaved_thinking", False), None, None)
        prepped: list[Any] = []
        for conv in conversations:
            reject_image_content(conv, conv_source)
            folded = fold_system_into_conversation(conv, system_prompt, supports_system)
            prepped.append(resolve_template_conversation(tokenizer, folded, with_tools=False))
        try:
            out = tokenizer.apply_chat_template(
                prepped,
                tokenize=False,
                add_generation_prompt=add_gen,
                **static_kw,
            )
            if isinstance(out, list) and len(out) == len(conversations) and all(isinstance(t, str) for t in out):
                rendered = out
        except Exception:
            rendered = None
        if rendered is None:
            # Fall back per-row directly on ``prepped`` so ``fold_system_into_conversation`` is never applied twice.
            rendered = [
                tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=add_gen, **static_kw)
                for p in prepped
            ]
    if rendered is None:
        rendered = [
            render_conversation(
                tokenizer,
                conversation,
                row,
                conversation_field=conversation_field,
                tools_field=tools_field,
                **render_kwargs,
            )
            for conversation, row in zip(conversations, rows, strict=True)
        ]
    encoded_batch = tokenize_rendered_batch(tokenizer, rendered, truncation=False, padding=False)
    for encoded, conversation, row in zip(encoded_batch, conversations, rows, strict=True):
        with_tools = resolve_row_tools(row, tools_field) is not None
        close_final_assistant_turn(encoded, conversation, tokenizer, eos_token_ids, with_tools=with_tools)
    return [encoded["input_ids"] for encoded in encoded_batch]


def _trained_tokens_batch(
    paths: list[list[int]],
    *,
    tokenizer: PreTrainedTokenizer,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    assistant_message_template: str,
    train_on_last_assistant_only: bool,
    span_bounds: SpanBounds,
) -> list[list[bool]]:
    """Batch C99 completion-span masking matching :func:`_trained_tokens`, falling back per row when ineligible."""
    if (
        paths
        and resolve_spans_or_warn is _DEFAULT_RESOLVE_SPANS_OR_WARN
        and response_token_ids
        and span_bounds.segment_closer is None
    ):
        lengths = [len(p) for p in paths]
        total = sum(lengths)
        if total > 0 and total <= 0x7FFFFFFF:
            flat_np = np.fromiter((tok for p in paths for tok in p), dtype=np.int64, count=total)
            if int(flat_np.min()) >= 0 and int(flat_np.max()) <= 0x7FFFFFFF:
                flat_i32 = flat_np.astype(np.int32)
                offs = np.empty(len(paths) + 1, dtype=np.int32)
                offs[0] = 0
                np.cumsum(lengths, out=offs[1:])
                inj = span_bounds.injected_block
                built = build_chat_labels_array(
                    flat_i32,
                    offs,
                    response_token_ids=response_token_ids,
                    eos_token_ids=eos_token_ids,
                    include_marker=bool(PACKED_SPAN_POLICY["include_marker"]),
                    bound_by_next_start=bool(PACKED_SPAN_POLICY["bound_by_next_start"]),
                    eos_fallback_to_end=bool(PACKED_SPAN_POLICY["eos_fallback_to_end"]),
                    train_on_last_assistant_only=train_on_last_assistant_only,
                    turn_opener=span_bounds.turn_opener,
                    inj_opener=inj.opener if inj is not None else None,
                    inj_head=inj.head if inj is not None else None,
                    inj_closer=inj.closer if inj is not None else None,
                    ignore_index=LABEL_IGNORE_INDEX,
                    num_threads=1,
                )
                if built is not None:
                    labels_i32, miss_u8 = built
                    trained_u8 = labels_i32 != LABEL_IGNORE_INDEX
                    out: list[list[bool]] = []
                    for idx, path in enumerate(paths):
                        s0, s1 = int(offs[idx]), int(offs[idx + 1])
                        if s0 == s1:
                            warn_completion_span_miss(
                                path,
                                assistant_message_template,
                                tokenizer,
                                matched_marker=False,
                                row_label="tree row",
                            )
                            out.append([])
                            continue
                        if miss_u8[idx]:
                            warn_completion_span_miss(
                                path,
                                assistant_message_template,
                                tokenizer,
                                matched_marker=(int(miss_u8[idx]) == 2),
                                row_label="tree row",
                            )
                            out.append([False] * (s1 - s0))
                        else:
                            mask = trained_u8[s0:s1].tolist()
                            mask[0] = False
                            out.append(mask)
                    return out

    return [
        _trained_tokens(
            path,
            tokenizer=tokenizer,
            response_token_ids=response_token_ids,
            eos_token_ids=eos_token_ids,
            assistant_message_template=assistant_message_template,
            train_on_last_assistant_only=train_on_last_assistant_only,
            span_bounds=span_bounds,
        )
        for path in paths
    ]


def build_tree_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    *,
    conversation_field: str,
    share_markers: tuple[str, ...],
    share_requires: str | None,
    eos_token_ids: frozenset[int],
    assistant_message_template: str,
    train_on_last_assistant_only: bool,
    precomputed_key_column: str | None = None,
    **render_kwargs,
) -> Callable[[dict[str, list]], dict[str, list]]:
    """Batched map turning runs of adjacent rows with one share key into tree columns: one row per tree, more when a
    run overflows ``max_length``, several roots in one row when they share under :data:`MIN_SHARED_TOKENS`. A
    conversation over ``max_length`` is dropped; a run a batch or worker boundary cuts becomes two trees and changes no
    example."""
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    tokenize_batch = functools.partial(
        _tokenize_tree_batch,
        tokenizer=tokenizer,
        eos_token_ids=eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    trained_batch = functools.partial(
        _trained_tokens_batch,
        tokenizer=tokenizer,
        response_token_ids=tokenize_response_template(assistant_message_template, tokenizer),
        eos_token_ids=eos_token_ids,
        assistant_message_template=assistant_message_template,
        train_on_last_assistant_only=train_on_last_assistant_only,
        span_bounds=resolve_span_bounds(tokenizer, assistant_message_template, eos_token_ids),
    )

    def process_batch(batch: dict[str, list]) -> dict[str, list]:
        out: dict[str, list] = {column: [] for column in TREE_ROW_FEATURES}
        n_rows = len(batch[conversation_field])
        if n_rows == 0:
            return out
        row_columns = [column for column in batch if column != precomputed_key_column]
        rows = [{column: batch[column][i] for column in row_columns} for i in range(n_rows)]
        conversations = [resolve_json_value(raw) for raw in batch[conversation_field]]
        keys = (
            batch[precomputed_key_column]
            if precomputed_key_column is not None and precomputed_key_column in batch
            else [share_key(conversation, share_markers, share_requires) for conversation in conversations]
        )
        all_paths = tokenize_batch(rows, conversations)
        all_trained = trained_batch(all_paths)
        for _, run in groupby(range(n_rows), key=keys.__getitem__):
            idxs = list(run)
            paths = [all_paths[i] for i in idxs]
            trained = [all_trained[i] for i in idxs]
            nodes = build_trie(paths, [share_limit(mask) for mask in trained], MIN_SHARED_TOKENS)
            trees, dropped = split_to_budget(nodes, max_length)
            for tree_row in [*(serialize_tree(tree, paths, trained) for tree in trees), *[_DROPPED_ROW] * dropped]:
                for column in TREE_ROW_FEATURES:
                    out[column].append(tree_row[column])
        return out

    return process_batch


def _share_key_order(keys: Dataset) -> np.ndarray:
    """Sorted in Arrow: as Python strings the column takes about a minute and 1.5 GB per rank at 10M rows. int64, since
    ``select`` fingerprints the indices, dtype included, and an unstamped in-memory split keys its next map on that."""
    return pc.sort_indices(keys.with_format("arrow")[SHARE_KEY_COLUMN]).to_numpy().astype(np.int64)


def _order_by_share_key(
    dataset: DatasetDict, conversation_field: str, markers: tuple[str, ...], requires: str | None, num_proc: int
) -> tuple[DatasetDict, str | None]:
    """Rows of one share key adjacent, keys in digest order, which doubles as the shuffle. Returns the ordered dataset
    and the attached precomputed key column name (or ``None`` if any split already holds ``_indices`` or that name)."""
    all_columns = list(dict.fromkeys(col for split in dataset.values() for col in split.column_names))
    keys = coordinated_map(
        dataset,
        build_share_key_map(conversation_field, markers, requires),
        desc="Keying rows by shared prefix",
        num_proc=num_proc,
        batched=True,
        remove_columns=all_columns,
    )
    step = f"tree-order-{hashlib.md5(repr((markers, requires)).encode()).hexdigest()[:12]}"
    # Attach before .select(order) and only when _indices is None so add_column stays a zero-copy in-memory
    # ConcatenationTable instead of triggering a multi-rank flatten_indices() disk rewrite.
    attach_keys = all(
        _PRECOMPUTED_SHARE_KEY_COLUMN not in dataset[split].column_names and dataset[split]._indices is None
        for split in dataset
    )
    ordered: dict[str, Dataset] = {}
    for split in dataset:
        order = _share_key_order(keys[split])
        base = dataset[split]
        if attach_keys:
            raw_keys = keys[split].with_format("arrow")[SHARE_KEY_COLUMN]
            if isinstance(raw_keys, pa.ChunkedArray):
                raw_keys = raw_keys.combine_chunks()
            fp = hashlib.md5(f"{base._fingerprint}|{step}".encode()).hexdigest()[:16]
            base = base.add_column(_PRECOMPUTED_SHARE_KEY_COLUMN, raw_keys, new_fingerprint=fp)
        selected = base.select(order)
        ordered[split] = carry_cache_key(dataset[split], selected, step)
    return DatasetDict(ordered), (_PRECOMPUTED_SHARE_KEY_COLUMN if attach_keys else None)


def prepare_tree_dataset(
    dataset: DatasetDict,
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    *,
    conversation_field: str,
    share_markers: tuple[str, ...],
    share_requires: str | None,
    num_proc: int,
    **processor_kwargs,
) -> DatasetDict:
    """COLLECTIVE: raw conversations to packed-ready tree rows, every split: key, order, build trees, drop and report
    overlong."""
    for split in dataset:
        # A map over no rows returns its input untouched, so the tree columns would not exist below.
        if agree_probe_across_ranks(len(dataset[split]) == 0, f"the {split} split", "empty split"):
            raise ValueError(f"tree packing got an empty {split} split on at least one data-parallel rank.")
    warn_if_reply_misses_generation_prompt(tokenizer)
    # A worker boundary cuts a run into two trees: per-node load ranks must build with one count, held in the key.
    num_proc = rank_min([num_proc])[0]
    ordered, key_col = _order_by_share_key(dataset, conversation_field, share_markers, share_requires, num_proc)
    all_ordered_columns = list(dict.fromkeys(col for split in ordered.values() for col in split.column_names))
    processed = coordinated_map(
        ordered,
        build_tree_row_processor(
            tokenizer,
            max_length,
            conversation_field=conversation_field,
            share_markers=share_markers,
            share_requires=share_requires,
            precomputed_key_column=key_col,
            **processor_kwargs,
        ),
        desc="Processing tree rows",
        num_proc=num_proc,
        cache_key_extras={"num_proc": num_proc},
        batched=True,
        remove_columns=all_ordered_columns,
        features=TREE_ROW_FEATURES,
    )
    local_fast = (
        coordinated_filter is _DEFAULT_COORDINATED_FILTER
        and is_kept_tree is _DEFAULT_IS_KEPT_TREE
        and all(_can_vectorize_kept_trees(split) for split in processed.values())
    )
    if rank_consensus(local_fast).all_ok:
        trees = DatasetDict({name: _filter_kept_trees_fast(split) for name, split in processed.items()})
    else:
        trees = coordinated_filter(
            processed, is_kept_tree, desc="dropping over-length rows", num_proc=num_proc, input_columns=[DEPTH_COLUMN]
        )
    rows, tree_count = dataset_total_size(dataset), dataset_total_size(trees)
    kept = rows - (dataset_total_size(processed) - tree_count)
    report_rejected_rows(rows, kept, f"tree processing (longer than max_length={max_length})")
    if is_global_main_process():
        logger.info(f"Tree packing: {kept} rows in {tree_count} trees")
    return trees
