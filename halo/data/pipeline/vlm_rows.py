"""VLM row processors: hub-shape normalization, the placeholder history and images, and the raw-VLM training map."""

import hashlib
import json
from collections.abc import Callable
from typing import Any

import datasets
import numpy as np
from datasets.features import Json

from halo.data.chat_render import has_open_final_assistant_turn, resolve_final_turn_closer
from halo.data.conversation import (
    IMAGE_PART_PAYLOAD_KEY,
    IMAGE_PART_TYPE,
    is_image_placeholder,
    resolve_json_value,
    resolve_row_reasoning_effort,
    template_column_kwargs,
)
from halo.data.pipeline.coordinated_map import coordinated_filter, coordinated_map
from halo.data.pipeline.map_cache_key import carry_cache_key, dataset_identity_key
from halo.data.pipeline.rejected_rows import dataset_total_size, report_rejected_rows
from halo.data.render_columns import reject_missing_render_column
from halo.data.turn_markers import reject_missing_response_marker
from halo.data.vlm_detection import VLM_RAW_IMAGE_COLUMNS, feature_carries_image
from halo.data.vlm_render import (
    MESSAGE_FIELDS_KEY,
    batch_encode_no_specials,
    decode_message_fields,
    disable_image_decoding,
    extract_conversation_images,
    render_vlm_text,
    render_vlm_training_text,
    vlm_row_template_kwargs,
)
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.consensus import (
    agree_across_ranks,
    agree_probe_across_ranks,
    rank_consensus,
    store_join_recorded_failure,
)
from halo.runtime.ranks import is_global_main_process

_DEFAULT_COORDINATED_FILTER = coordinated_filter
_DEFAULT_COORDINATED_MAP = coordinated_map
_VLM_LENGTH_BATCH_SIZE = 512

# A row's history to the longest conversation its collator renders from it, for the over-length filter.
_MeasuredHistory = Callable[[list[dict[str, Any]], dict[str, Any]], list[dict[str, Any]]]


def normalize_vlm_conversation(conversation: list[dict[str, Any]], images: Any = None) -> list[dict[str, Any]]:
    """A hub conversation's messages, every key a message carries kept, also from HuggingFaceM4's ``{"user",
    "assistant"}`` pairs (FineVision, the_cauldron, Docmatix); top-level ``images`` fill placeholders, else lead the
    first user text."""
    messages: list[dict[str, Any]] = []
    for turn in conversation:
        if "role" in turn:
            content = turn.get("content")
            if isinstance(content, list):  # copy part dicts so image fill-in never mutates the source row
                content = [dict(part) for part in content]
            messages.append({**turn, "content": content})
        elif "user" in turn:
            messages.append({"role": "user", "content": turn["user"]})
            if turn.get("assistant") is not None:
                messages.append({"role": "assistant", "content": turn["assistant"]})
        else:
            raise ValueError(f"Unrecognized conversation turn shape: {sorted(turn)}")

    if images is None:
        return messages
    image_list = images if isinstance(images, (list, tuple)) else [images]
    if not image_list:
        return messages

    # Placeholders pair with the images column by order (TRL): fill in place, never inject on top.
    placeholders = [
        part
        for message in messages
        if isinstance(message["content"], list)
        for part in message["content"]
        if is_image_placeholder(part)
    ]
    if placeholders:
        if len(placeholders) != len(image_list):
            raise ValueError(
                f"Conversation carries {len(placeholders)} image placeholders but the images column "
                f"holds {len(image_list)} images — counts must match to pair them by order."
            )
        for part, img in zip(placeholders, image_list, strict=True):
            part[IMAGE_PART_PAYLOAD_KEY] = img
        return messages

    first_user = next((m for m in messages if m["role"] == "user"), None)
    if first_user is None:
        raise ValueError("images_field set but the conversation has no user turn to attach images to")
    image_parts = [{"type": IMAGE_PART_TYPE, IMAGE_PART_PAYLOAD_KEY: img} for img in image_list]
    content = first_user["content"]
    text_parts = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
    first_user["content"] = image_parts + text_parts
    return messages


def build_vlm_history(
    raw_conversation: Any,
    images: Any = None,
    *,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    passthrough_raw_images: bool = False,
) -> tuple[list[dict[str, Any]], list[Any]]:
    """Shared by the runtime row map and the offline tokenizer. An empty conversation passes through; ``None`` or a
    non-JSON string raises as a malformed column."""
    conversation = resolve_json_value(raw_conversation)
    if conversation is None or isinstance(conversation, str):
        raise ValueError(
            f"The conversation column holds a string that is not a valid JSON conversation: {conversation}"
        )

    return extract_conversation_images(
        normalize_vlm_conversation(conversation, images),
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        passthrough_raw_images=passthrough_raw_images,
    )


def build_vlm_row_processor(
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    images_field: str | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Images extracted, the conversation reshaped into history. No tokenizer: the render runs later in
    ``VLMDataCollator``, so output and cache key are tokenizer-independent."""

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        history, images = build_vlm_history(
            row[conversation_field],
            row.get(images_field) if images_field else None,
            system_prompt=system_prompt,
            model_supports_system_role=model_supports_system_role,
        )

        # JSON keeps the column str|None; native list-of-dicts risks Arrow schema drift across rows.
        tools_json = None
        if tools_field and tools_field in row and row[tools_field] is not None:
            raw = row[tools_field]
            tools_json = raw if isinstance(raw, str) else json.dumps(raw)

        return {
            "history": history,
            "images": images,
            "tools_json": tools_json,
            "reasoning_effort": resolve_row_reasoning_effort(row, reasoning_effort_field),
        }

    return process_row


_DEFAULT_BUILD_VLM_ROW_PROCESSOR = build_vlm_row_processor


def build_vlm_batch_processor(
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    images_field: str | None = None,
    *,
    passthrough_raw_images: bool = False,
) -> Callable[[dict[str, list[Any]]], dict[str, list[Any]]]:
    """Batched equivalent of :func:`build_vlm_row_processor`, preserving raw JPEG/encoded bytes when undecoded."""

    def process_batch(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        raw_convs = batch[conversation_field]
        n_rows = len(raw_convs)
        raw_images = batch.get(images_field) if images_field else None
        raw_tools = batch.get(tools_field) if tools_field else None
        raw_efforts = batch.get(reasoning_effort_field) if reasoning_effort_field else None

        histories: list[list[dict[str, Any]]] = []
        out_images: list[list[Any]] = []
        tools_out: list[str | None] = []
        efforts_out: list[str | None] = []

        for idx in range(n_rows):
            history, images = build_vlm_history(
                raw_convs[idx],
                raw_images[idx] if raw_images is not None else None,
                system_prompt=system_prompt,
                model_supports_system_role=model_supports_system_role,
                passthrough_raw_images=passthrough_raw_images,
            )
            histories.append(history)
            out_images.append(images)

            if raw_tools is not None and raw_tools[idx] is not None:
                raw_t = raw_tools[idx]
                tools_out.append(raw_t if isinstance(raw_t, str) else json.dumps(raw_t))
            else:
                tools_out.append(None)

            efforts_out.append(
                resolve_row_reasoning_effort({reasoning_effort_field: raw_efforts[idx]}, reasoning_effort_field)
                if reasoning_effort_field and raw_efforts is not None
                else None
            )

        return {
            "history": histories,
            "images": out_images,
            "tools_json": tools_out,
            "reasoning_effort": efforts_out,
        }

    return process_batch


def vlm_map_features() -> datasets.Features:
    """Pinned because inference per shard or writer batch disagrees on a mixed dataset (text-only ``content`` infers
    ``List(struct)``, image parts ``Json``, no images ``List(null)``, no tools or level ``null``), failing a
    multiprocess map's shard alignment or a later batch's cast. A message's other keys ride as JSON text
    (:data:`~halo.data.vlm_render.MESSAGE_FIELDS_KEY`), as the struct drops any key it does not name."""
    return datasets.Features(
        {
            "history": [
                {"role": datasets.Value("string"), "content": Json(), MESSAGE_FIELDS_KEY: datasets.Value("string")}
            ],
            "images": datasets.Sequence(datasets.Image()),
            "tools_json": datasets.Value("string"),
            "reasoning_effort": datasets.Value("string"),
        }
    )


# The columns a mapped VLM dataset carries into collation: the map's output plus a preprocessed artifact's.
_VLM_SIGNATURE_COLUMNS = ("input_ids", "labels", "attention_mask", *vlm_map_features())


def _resolve_vlm_keep_indices(
    split: datasets.Dataset,
    processor,
    tokenizer,
    max_length: int,
    measured_history: _MeasuredHistory | None,
    eos_token_ids: frozenset[int],
) -> list[int] | None:
    """Indices of rows fitting ``max_length`` without decoding image columns; ``None`` when every row fits."""
    n_rows = len(split)
    if n_rows == 0:
        return None
    features = split.features or {}
    image_cols = [col for col in split.column_names if feature_carries_image(features.get(col))]
    text_view = split.remove_columns(image_cols) if image_cols else split
    text_cols = text_view.column_names

    keep_indices: list[int] = []
    for start in range(0, n_rows, _VLM_LENGTH_BATCH_SIZE):
        stop = min(start + _VLM_LENGTH_BATCH_SIZE, n_rows)
        batch = text_view[start:stop]
        batch_len = stop - start
        rows = [{col: batch[col][i] for col in text_cols} for i in range(batch_len)]
        histories = [
            row["history"] if measured_history is None else measured_history(row["history"], row) for row in rows
        ]
        kwargs_list = [vlm_row_template_kwargs(row) for row in rows]
        texts = [render_vlm_text(processor, history, **kw) for history, kw in zip(histories, kwargs_list, strict=True)]
        batch_ids = batch_encode_no_specials(tokenizer, texts)

        open_positions: list[int] = []
        closed_texts: list[str] = []
        lengths = [len(ids) for ids in batch_ids]
        for rel, (ids, history, kw, text) in enumerate(zip(batch_ids, histories, kwargs_list, texts, strict=True)):
            if has_open_final_assistant_turn(ids, history, tokenizer, eos_token_ids):
                closer = resolve_final_turn_closer(
                    tokenizer,
                    decode_message_fields(history[-1]),
                    eos_token_ids,
                    with_tools=kw.get("tools") is not None,
                    template_owner=processor,
                )
                open_positions.append(rel)
                closed_texts.append(text + tokenizer.convert_ids_to_tokens(closer))
        if open_positions:
            closed_ids = batch_encode_no_specials(tokenizer, closed_texts)
            for rel, c_ids in zip(open_positions, closed_ids, strict=True):
                lengths[rel] = len(c_ids)

        for rel, seq_len in enumerate(lengths):
            if seq_len <= max_length:
                keep_indices.append(start + rel)

    return None if len(keep_indices) == n_rows else keep_indices


def _apply_vlm_keep_indices(
    split: datasets.Dataset, keep_indices: list[int] | None, max_length: int
) -> datasets.Dataset:
    if keep_indices is None:
        return split
    keep_arr = np.asarray(keep_indices, dtype=np.int64)
    sel_digest = hashlib.md5(keep_arr.tobytes()).hexdigest()[:16]
    return carry_cache_key(
        split,
        split.select(keep_arr, keep_in_memory=True),
        f"vlm_max_len_{max_length}_{len(keep_indices)}_{sel_digest}",
    )


def _filter_vlm_over_length(
    ds,
    processor,
    tokenizer,
    max_length: int,
    num_proc: int,
    measured_history: _MeasuredHistory | None,
    eos_token_ids: frozenset[int],
):
    """Drop rows whose rendered text alone exceeds ``max_length``; vision tokens stay uncounted, the collator being the
    exact backstop. The all-dropped refusal is world-agreed, since a presharded corpus counts per rank."""
    before = dataset_total_size(ds)
    local_fast = (
        coordinated_filter is _DEFAULT_COORDINATED_FILTER
        and isinstance(ds, datasets.DatasetDict)
        and all(isinstance(split, datasets.Dataset) and split._format_type is None for split in ds.values())
    )
    if rank_consensus(local_fast).all_ok:
        same_dataset = agree_across_ranks(dataset_identity_key(ds))
        keep_by_split: dict[str, list[int] | None] | None = None
        failure: BaseException | None = None
        if not same_dataset or is_global_main_process():
            try:
                keep_by_split = {
                    name: _resolve_vlm_keep_indices(
                        split, processor, tokenizer, max_length, measured_history, eos_token_ids
                    )
                    for name, split in ds.items()
                }
            except BaseException as exc:
                failure = exc
        store_join_recorded_failure("vlm_over_length", failure, "VLM over-length filtering")
        if same_dataset:
            keep_by_split = broadcast_from_rank0(keep_by_split)
        ds = datasets.DatasetDict(
            {name: _apply_vlm_keep_indices(split, keep_by_split[name], max_length) for name, split in ds.items()}
        )
    else:

        def fits(row) -> bool:
            # The collator's own render, template variables and the closed last turn included, so the filter measures the
            # sequence it collates.
            history = row["history"] if measured_history is None else measured_history(row["history"], row)
            text = render_vlm_training_text(
                processor, tokenizer, history, eos_token_ids, **vlm_row_template_kwargs(row)
            )
            return len(tokenizer(text, add_special_tokens=False)["input_ids"]) <= max_length

        ds = coordinated_filter(
            ds,
            fits,
            desc="Dropping over-length VLM rows",
            num_proc=num_proc,
        )
    after = dataset_total_size(ds)
    if agree_probe_across_ranks(after == 0, "the VLM dataset", "every row over max_length"):
        raise ValueError(
            f"All {before} rows exceed max_length={max_length} by text alone on at least one "
            f"data-parallel rank — raise the budget."
        )
    report_rejected_rows(before, after, f"VLM over-length filtering (text tokens alone over max_length={max_length})")
    return ds


def prepare_vlm_dataset(
    ds,
    args,
    processor,
    tokenizer,
    max_length: int,
    num_proc: int,
    *,
    eos_token_ids: frozenset[int],
    keep: tuple[str, ...] = (),
    desc: str = "Processing VLM dataset",
    measured_history: _MeasuredHistory | None = None,
):
    """Map every split, dropping columns outside the collator signature but ``keep``, then over-length rows, measured
    as the collator closes them against ``eos_token_ids``, the model's terminators. ``measured_history`` must be a
    module-level function or a partial of one, for the filter's cache key."""
    # Before the map: the collator is built after it, so a missing marker would cost the whole tokenization.
    reject_missing_response_marker(args.assistant_message_template, args.train_on_completions_only, "VLM training")
    if args.interleaved_thinking:
        raise ValueError(
            "interleaved_thinking is text-only: no supported VLM family's chat template renders a "
            "clear_thinking kwarg, so on the VLM path the flag would silently do nothing."
        )
    # The processor's own template renders these rows, which may not be the one its tokenizer was probed on.
    reject_unrendered_reasoning_effort(processor, args.reasoning_effort_field)
    # Here, not per script: every consumer would otherwise train text-only on a mistyped column in silence.
    if args.images_field:
        reject_missing_render_column(ds, str(args.dataset), "images_field", args.images_field)
    cache_key_extras = {
        "conversation_field": args.conversation_field,
        "system_prompt": args.system_prompt,
        "model_supports_system_role": args.model_supports_system_role,
        **template_column_kwargs(args),
        # The run dispatch takes such a column as image data without images_field, so the map has to read it too.
        "images_field": args.images_field
        or next((column for column in VLM_RAW_IMAGE_COLUMNS if column in ds["train"].column_names), None),
    }
    use_batched = (
        build_vlm_row_processor is _DEFAULT_BUILD_VLM_ROW_PROCESSOR and coordinated_map is _DEFAULT_COORDINATED_MAP
    )
    process_fn = (
        build_vlm_batch_processor(**cache_key_extras, passthrough_raw_images=True)
        if use_batched
        else build_vlm_row_processor(**cache_key_extras)
    )
    mapped = {}
    for name, split in ds.items():
        # Sorted: the list feeds the cache key, and set order is hash-randomized per process.
        dropped = sorted(set(split.column_names) - set(_VLM_SIGNATURE_COLUMNS) - set(keep))
        # Split by split: the pinned schema names every output column, and splits may type a passed-through one apart.
        passed = {column: split.features[column] for column in split.column_names if column not in dropped}
        work_split = disable_image_decoding(split) if use_batched else split
        mapped[name] = coordinated_map(
            datasets.DatasetDict({name: work_split}),
            process_fn,
            num_proc=num_proc,
            batched=use_batched,
            remove_columns=dropped,
            desc=desc,
            cache_key_extras=cache_key_extras,
            features=datasets.Features({**passed, **vlm_map_features()}),
        )[name]
    return _filter_vlm_over_length(
        datasets.DatasetDict(mapped), processor, tokenizer, max_length, num_proc, measured_history, eos_token_ids
    )
