"""Preparation of preference corpora (DPO, SMPO, reward, KTO): row normalization, chat-template maps, SMPO's
tokenizers, and the column types TRL's reward, KTO and DPO maps write under."""

import contextlib
import hashlib
import json
import multiprocessing
import os
import queue
import tempfile
import traceback
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetInfo, Features, IterableDataset, Json, LargeList, List, Sequence, Value
from datasets import Image as ImageFeature
from datasets.arrow_writer import ArrowWriter
from datasets.table import InMemoryTable
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase, ProcessorMixin
from trl.data_utils import _unpair_row, extract_prompt

from halo.data.chat_render import (
    probe_tokenizer_specials,
    render_chat_template,
    resolve_template_conversation,
    supports_wire_form_arguments,
)
from halo.data.conversation import (
    as_conversation,
    chat_template_kwargs,
    reject_image_content,
    resolve_conversation_feature,
)
from halo.data.jinja_render_worker import (
    extract_jinja_render_spec,
    extract_slim_arrow_table,
    run_jinja_render_subprocesses,
)
from halo.data.pipeline.column_retyping import (
    find_agreed_feature,
    is_castable_to,
    is_json_exact,
    is_null_feature,
    retype_columns,
)
from halo.data.pipeline.coordinated_map import (
    DATASET_NUM_PROC,
    coordinated_dataset_operation,
    coordinated_filter,
    coordinated_map,
    get_scratch_cache_dir,
)
from halo.data.pipeline.map_cache_key import (
    carry_cache_key,
    dataset_identity_key,
    keyed_by_fingerprint,
    map_cache_file_name,
)
from halo.data.pipeline.prompt_completion import (
    render_prompt_completions,
    render_prompt_completions_batch,
    strip_prompt_prefix,
    tokenize_completions_jointly,
    tokenize_completions_jointly_batch,
    tokenize_prompt_completions,
)
from halo.data.pipeline.rejected_rows import is_content_bearing, report_rejected_rows
from halo.data.pipeline.text_rows import prepare_generative_batch, prepare_generative_row
from halo.data.pipeline.vlm_rows import normalize_vlm_conversation
from halo.data.preprocessed.bpe_encoder import NativeBpeEncoder, build_native_bpe_encoder
from halo.data.preprocessed.text_tokenization import (
    find_fast_backend_tokenizer,
    find_tokenizer_json_path,
    is_fork_worker_safe,
    unpadded_untruncated,
)
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.vlm_detection import VLM_RAW_IMAGE_COLUMNS
from halo.data.vlm_render import (
    ConversationImage,
    batch_encode_no_specials,
    encode_conversation_images,
    extract_conversation_images,
    render_vlm_text,
)
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.introspection.context_window import is_bounded_length
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.consensus import (
    agree_across_ranks,
    agree_probe_across_ranks,
    rank_consensus,
    reject_across_ranks,
    store_join_recorded_failure,
)
from halo.runtime.ranks import is_global_main_process

VLM_PREFERENCE_COLUMNS = ("chosen_text", "rejected_text", "images")

# TRL's optional per-pair margin, carried through the map unchanged (its collator reads this name).
MARGIN_COLUMN = "margin"

# How many of a VLM SMPO row's last prompt tokens its completions start with; the collator drops them from the prompt.
PROMPT_OVERLAP_COLUMN = "prompt_overlap"

# The two columns a pair's replies sit in, the only ones the empty-reply filter reads.
_REPLY_SIDES = ("chosen", "rejected")
# All 29 Python str.strip() whitespace codepoints (Unicode White_Space plus ASCII separators \x1c-\x1f).
_PYTHON_BLANK_REGEX = (
    r"^[\x09-\x0d\x1c-\x20\x85\xa0\x{1680}\x{2000}-\x{200a}\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}]+$"
)
_DEFAULT_COORDINATED_FILTER = coordinated_filter
_DEFAULT_COORDINATED_MAP = coordinated_map
_PREF_RENDER_BATCH_SIZE = 256
_PREF_MIN_FORK_ROWS = 512
_PREF_MIN_SUBPROCESS_ROWS = 6000
_PREF_SUBPROCESS_ROWS_PER_WORKER = 2000
_PREF_TOKENIZE_SLICE_ROWS = 8192
_PREF_WORKER_POLL_SECONDS = 0.5
_PREF_IDS_TYPE = pa.list_(pa.int32())
_PREF_MAX_CHUNK_TOKENS = 0x7FFF_0000
_PREF_RAW_COLUMNS = frozenset({"prompt", "chosen", "rejected"})
_PREF_MODE_COLUMNS: dict[str, tuple[str, str, str]] = {
    "dpo": ("prompt_ids", "chosen_ids", "rejected_ids"),
    "smpo": ("prompt_input_ids", "chosen_input_ids", "rejected_input_ids"),
}

# A content chunk holding a reply's reasoning (Mistral renders it as ``[THINK]``). Like ``reasoning_content``, it is no
# answer.
_THINKING_CHUNK_TYPE = "thinking"

# Pinned: a writer batch or map shard of text-only rows would infer ``images`` as ``List(null)``, refusing image rows.
VLM_SMPO_FEATURES = Features(
    {
        "prompt_text": Value("string"),
        PROMPT_OVERLAP_COLUMN: Value("int64"),
        "images": Sequence(ImageFeature()),
        "chosen_input_ids": Sequence(Value("int64")),
        "rejected_input_ids": Sequence(Value("int64")),
    }
)
_VLM_LENGTH_BATCH_SIZE = 512
_VLM_REWARD_RENDERED_COLUMNS = frozenset({"chosen_text", "rejected_text"})
_TEXT_REWARD_PROCESSED_COLUMNS = frozenset({"chosen_ids", "rejected_ids"})
_TEXT_REWARD_LEGACY_COLUMNS = frozenset({"chosen_input_ids", "rejected_input_ids"})
_TOKENIZATION_TEMPLATE_KWARGS = frozenset(
    {"add_special_tokens", "truncation", "max_length", "padding", "tokenize", "return_tensors", "return_dict"}
)
_VLM_SMPO_PREPARED_COLUMNS = frozenset(VLM_SMPO_FEATURES.keys())
_VLM_RAW_PAIR_COLUMNS = frozenset({"chosen", "rejected"})


@dataclass(frozen=True)
class PreferencePretokenizeConfig:
    """Settings for pre-tokenizing text preference splits directly into DPO or SMPO trainer-ready ID columns."""

    mode: Literal["dpo", "smpo"]
    eos_token_ids: frozenset[int] | None = None
    model_config: Any = None
    generation_config: Any = None
    max_prompt_length: int | None = None
    max_completion_length: int | None = None
    truncation_mode: str = "keep_end"
    drop_full_prompt_max_length: int | None = None


@dataclass(frozen=True)
class _PrefRenderState:
    dataset: Dataset
    tokenizer: PreTrainedTokenizer
    needed_columns: tuple[str, ...]
    tools_field: str | None
    reasoning_effort_field: str | None
    use_batched_template: bool
    total_rows: int
    num_workers: int


@dataclass(frozen=True)
class _TextRewardRenderState:
    dataset: Dataset
    tokenizer: PreTrainedTokenizerBase
    conversational: bool
    has_prompt: bool
    has_tools: bool
    has_ctk: bool
    use_batched_template: bool
    eos_token: str | None
    total_rows: int
    num_workers: int


_pref_fork_render_state: _PrefRenderState | None = None
_reward_fork_render_state: _TextRewardRenderState | None = None


def is_empty_reply(message: Mapping[str, Any]) -> bool:
    """An assistant turn with no tool call and no content (:func:`is_content_bearing`): ``None``, empty or blank, as a
    string or as text chunks. A turn holding only reasoning, as ``reasoning_content`` or as ``thinking`` chunks, is
    empty too, since its answer is."""
    content = message.get("content")
    if isinstance(content, list):
        content = [
            chunk
            for chunk in content
            if not (isinstance(chunk, Mapping) and chunk.get("type") == _THINKING_CHUNK_TYPE)
        ]
    return not message.get("tool_calls") and not is_content_bearing(content)


def _ends_on_an_empty_reply(side: Any) -> bool:
    last = side[-1] if isinstance(side, list) and side else None
    return isinstance(last, Mapping) and last.get("role") == "assistant" and is_empty_reply(last)


def _has_a_reply_on_each(*sides: Any) -> bool:
    """False when a side's reply, its last assistant turn, is empty (:func:`is_empty_reply`). Against a real reply an
    empty one teaches when to end the turn, not which reply is better, and a template that checks content (Mistral's)
    refuses to render it. A side that does not end on an assistant turn passes, for
    :func:`normalize_preference_row` to refuse by name."""
    return not any(_ends_on_an_empty_reply(side) for side in sides)


_DEFAULT_IS_EMPTY_REPLY = is_empty_reply
_DEFAULT_HAS_REPLY = _has_a_reply_on_each


def _resolve_non_empty_reply_mask(dataset: Dataset, columns: list[str]) -> np.ndarray | None:
    """Boolean keep mask matching :func:`_has_a_reply_on_each` via PyArrow C++ SIMD without decoding images."""
    if dataset._format_type is not None:
        return None
    n_rows = len(dataset)
    if n_rows == 0:
        return np.empty(0, dtype=np.bool_)

    indices = dataset._indices.column(0).combine_chunks() if dataset._indices is not None else None
    features = dataset.features or {}
    keep: np.ndarray | None = None
    for col_name in columns:
        col_feat = features.get(col_name)
        msg_feat = (
            col_feat[0]
            if isinstance(col_feat, (list, tuple)) and len(col_feat) == 1
            else getattr(col_feat, "feature", None)
        )
        if isinstance(msg_feat, dict):
            role_feat = msg_feat.get("role")
            content_feat = msg_feat.get("content")
            if (role_feat is not None and type(role_feat) is not Value) or (
                content_feat is not None and type(content_feat) is not Value
            ):
                return None
        elif col_feat is not None:
            return None
        col = dataset.data.column(col_name)
        col_type = col.type
        if not (pa.types.is_list(col_type) or pa.types.is_large_list(col_type)):
            return None
        elem_type = col_type.value_type
        if not pa.types.is_struct(elem_type):
            return None
        field_names = {f.name: f.type for f in elem_type}
        if len(field_names) != elem_type.num_fields or "tool_calls" in field_names:
            return None
        role_type = field_names.get("role")
        content_type = field_names.get("content")
        if role_type is not None and not (
            pa.types.is_string(role_type) or pa.types.is_large_string(role_type) or pa.types.is_null(role_type)
        ):
            return None
        if content_type is not None and not (
            pa.types.is_string(content_type)
            or pa.types.is_large_string(content_type)
            or pa.types.is_null(content_type)
        ):
            return None

        # Pre-slice small selections (e.g. held-out test split) so we avoid scanning the full backing table twice.
        pre_sliced = indices is not None and n_rows * 2 < len(col)
        work_col = col.take(indices) if pre_sliced else col
        chunks = work_col.chunks if isinstance(work_col, pa.ChunkedArray) else [work_col]
        side_parts: list[np.ndarray] = []
        for arr in chunks:
            n_chunk = len(arr)
            if n_chunk == 0:
                continue
            if role_type is None or pa.types.is_null(role_type) or len(arr.values) == 0 or arr.null_count == n_chunk:
                side_parts.append(np.ones(n_chunk, dtype=np.bool_))
                continue
            offs = arr.offsets.to_numpy(zero_copy_only=False)
            lens = offs[1:] - offs[:-1]
            valid_list = lens > 0
            if arr.null_count:
                valid_list &= ~pc.is_null(arr).to_numpy(zero_copy_only=False)
            if not np.any(valid_list):
                side_parts.append(np.ones(n_chunk, dtype=np.bool_))
                continue
            last_idx = np.where(valid_list, offs[1:] - 1, 0)
            # Gather only the role field first (never copying full structs / reasoning_content).
            roles = arr.values.field("role").take(last_idx)
            is_asst = valid_list & pc.fill_null(pc.equal(roles, "assistant"), False).to_numpy(zero_copy_only=False)
            if arr.values.null_count:
                is_asst &= ~pc.is_null(arr.values).take(last_idx).to_numpy(zero_copy_only=False)
            asst_rows = np.flatnonzero(is_asst)
            chunk_keep = np.ones(n_chunk, dtype=np.bool_)
            if len(asst_rows) == 0:
                side_parts.append(chunk_keep)
                continue
            if content_type is None or pa.types.is_null(content_type):
                chunk_keep[asst_rows] = False
                side_parts.append(chunk_keep)
                continue
            contents = arr.values.field("content").take(last_idx[asst_rows])
            is_blank_arr = pc.fill_null(
                pc.or_kleene(pc.equal(pc.binary_length(contents), 0), pc.utf8_is_space(contents)), True
            )
            is_blank = np.array(is_blank_arr.to_numpy(zero_copy_only=False), dtype=np.bool_, copy=True)
            rem_pos = np.flatnonzero(~is_blank)
            if len(rem_pos) > 0:
                rem_contents = contents.take(rem_pos)
                # Handle Python's 4 ASCII separator codepoints (\x1c-\x1f) that utf8_is_space omits, zero-copy.
                ctrl_blank = pc.fill_null(pc.match_substring_regex(rem_contents, _PYTHON_BLANK_REGEX), False).to_numpy(
                    zero_copy_only=False
                )
                is_blank[rem_pos] = ctrl_blank
            chunk_keep[asst_rows[is_blank]] = False
            side_parts.append(chunk_keep)

        side_keep = np.concatenate(side_parts) if side_parts else np.empty(0, dtype=np.bool_)
        if indices is not None and not pre_sliced:
            side_keep = side_keep[indices.to_numpy(zero_copy_only=False)]
        keep = side_keep if keep is None else (keep & side_keep)

    assert keep is not None
    return keep


def drop_empty_reply_pairs(dataset: Dataset, split_name: str, num_proc: int | None = DATASET_NUM_PROC) -> Dataset:
    """COLLECTIVE: the pairs whose chosen and rejected replies are not empty (:func:`is_empty_reply`), with the count
    line, before any template sees them. It reads the two reply columns alone, so no image is decoded. A split the
    filter empties raises on every rank."""
    columns = [field for field in _REPLY_SIDES if field in (dataset.column_names or ())]
    if not columns:
        return dataset
    before = len(dataset)
    can_fast = (
        coordinated_filter is _DEFAULT_COORDINATED_FILTER
        and is_empty_reply is _DEFAULT_IS_EMPTY_REPLY
        and _has_a_reply_on_each is _DEFAULT_HAS_REPLY
    )
    keep_mask = _resolve_non_empty_reply_mask(dataset, columns) if can_fast else None
    if rank_consensus(keep_mask is not None).all_ok:
        assert keep_mask is not None
        if before > 0 and int(keep_mask.sum()) < before:
            keep_indices = np.flatnonzero(keep_mask)
            dataset = carry_cache_key(
                dataset,
                dataset.select(keep_indices, keep_in_memory=True),
                f"drop_empty_replies:{split_name}",
            )
    else:
        dataset = coordinated_filter(
            dataset,
            _has_a_reply_on_each,
            desc=f"Dropping {split_name} preference pairs with an empty reply",
            num_proc=num_proc,
            input_columns=columns,
        )
    # A per-rank fact on a presharded corpus, agreed so the raise lands on every rank at once.
    if agree_probe_across_ranks(
        before > 0 and len(dataset) == 0, f"the {split_name} split", "split emptied by the empty-reply filter"
    ):
        raise ValueError(
            f"The {split_name} split has no pair left on at least one data-parallel rank: each one has an empty or "
            f"blank chosen or rejected reply. Check the dataset's chosen and rejected columns."
        )
    report_rejected_rows(before, len(dataset), f"the {split_name} split (an empty or blank chosen or rejected reply)")
    return dataset


def drop_empty_reply_pairs_from_splits(ds, num_proc: int | None) -> tuple[Dataset, Dataset | None]:
    """COLLECTIVE: ``(train, test)`` through :func:`drop_empty_reply_pairs`, ``test`` ``None`` where ``ds`` has none."""
    test = ds.get("test")
    return (
        drop_empty_reply_pairs(ds["train"], "train", num_proc),
        None if test is None else drop_empty_reply_pairs(test, "test", num_proc),
    )


def _shared_message_prefix_len(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x.get("role") != y.get("role") or x.get("content") != y.get("content"):
            break
        n += 1
    return n


def normalize_preference_row(row: dict[str, Any]) -> dict[str, Any]:
    """``prompt`` a message list, ``chosen``/``rejected`` continuation-only lists. A string prompt becomes a user turn,
    a repeated prompt prefix is stripped, and a missing prompt (Skywork-Reward style) is the shared leading span; a
    continuation that is empty or does not end on an assistant turn raises as a mis-mapped dataset."""
    chosen, rejected = row["chosen"], row["rejected"]
    prompt = as_conversation(row.get("prompt"))

    if not prompt:
        prompt = list(chosen[: _shared_message_prefix_len(chosen, rejected)])
        if not prompt:
            raise ValueError(
                "Preference row has no 'prompt' and chosen/rejected share no leading messages to extract one from."
            )

    for field in ("chosen", "rejected"):
        completion = row[field]
        # A completion that repeats every prompt turn is a full conversation, so strip the prefix.
        if _shared_message_prefix_len(completion, prompt) == len(prompt):
            completion = completion[len(prompt) :]
        if not completion or completion[-1].get("role") != "assistant":
            raise ValueError(
                f"Preference row '{field}' is not an assistant continuation after prompt normalization: "
                f"roles={[m.get('role') for m in row[field]]}"
            )
        row[field] = completion
    row["prompt"] = prompt
    return row


def _contract_pair(*sides: Any, columns: tuple[str, ...]) -> dict[str, Any]:
    """The pair whose ``columns`` hold ``sides``, as :func:`normalize_preference_row` shapes it; a pair in TRL's text
    form, its replies strings, as stored."""
    stored = dict(zip(columns, sides, strict=True))
    if isinstance(stored["chosen"], str):
        return stored
    pair = normalize_preference_row(stored)
    return {column: pair[column] for column in ("prompt", *_REPLY_SIDES)}


def _is_changed_by_shaping(*sides: Any, columns: tuple[str, ...]) -> bool:
    """Whether :func:`_contract_pair` changes the pair whose ``columns`` hold ``sides``."""
    stored = dict(zip(columns, sides, strict=True))
    shaped = _contract_pair(*sides, columns=columns)
    return any(stored.get(column) != value for column, value in shaped.items())


def normalize_preference_split(
    dataset: Dataset | IterableDataset, split_name: str, num_proc: int | None
) -> Dataset | IterableDataset:
    """COLLECTIVE: ``dataset``'s message pairs as :func:`normalize_preference_row` shapes them, every other column and
    pairs in TRL's text form as stored; an iterable split, a split no rank holds message-list replies in, or one that
    shaping leaves unchanged on every rank, as it is. It writes ``prompt`` at ``chosen``'s type where the split holds
    no typed prompt column, else at the type :func:`resolve_conversation_feature` gives that column, or at the one
    :func:`find_agreed_feature` finds for it and ``chosen`` where ``chosen``'s messages do not fit it: ``datasets``
    would type a column a map writes from each worker's rows."""
    if not isinstance(dataset, Dataset):
        return dataset
    messages = isinstance(dataset.features.get("chosen"), (List, LargeList))
    # A pre-sharded corpus holds message pairs on some ranks' shards only, and the filter and the map are collectives:
    # a rank holding text pairs runs both, finding nothing to change.
    if not agree_probe_across_ranks(messages, f"the {split_name} pairs", "message pairs to shape"):
        return dataset
    keyed = keyed_by_fingerprint(dataset)
    columns = tuple(column for column in ("prompt", *_REPLY_SIDES) if column in dataset.column_names)
    # A map writes a new file holding every column, the images too; this filter writes only row indices.
    changed = coordinated_filter(
        keyed,
        _is_changed_by_shaping,
        desc=f"Finding the {split_name} preference pairs to shape as a prompt and its continuations",
        num_proc=num_proc,
        input_columns=list(columns),
        fn_kwargs={"columns": columns},
    )
    if not agree_probe_across_ranks(len(changed) > 0, f"the {split_name} pairs", "pairs to shape"):
        return dataset
    features = dataset.features
    if messages:
        chosen = features["chosen"]
        prompt = features.get("prompt")
        if prompt is None or is_null_feature(prompt):
            prompt = chosen
        else:
            prompt = resolve_conversation_feature(prompt)
            # A row whose prompt is missing takes chosen's lead turns.
            if not is_castable_to(chosen, prompt):
                prompt = find_agreed_feature([prompt, chosen]) or prompt
        features = Features({**features, "prompt": prompt})
    return coordinated_map(
        keyed,
        _contract_pair,
        desc=f"Shaping the {split_name} preference pairs as a prompt and its continuations",
        num_proc=num_proc,
        input_columns=list(columns),
        fn_kwargs={"columns": columns},
        features=features,
    )


def split_vlm_preference_row(
    features: dict[str, Any], subject: str
) -> tuple[list[dict[str, Any]], list[ConversationImage], dict[str, list[dict[str, Any]]]]:
    """Raw row to prompt history, images and completions. Images may sit only in the prompt, the one region both sides
    render identically; ``subject`` names the route in that refusal."""
    row = normalize_preference_row({key: features[key] for key in ("prompt", "chosen", "rejected") if key in features})

    images = next((features[column] for column in VLM_RAW_IMAGE_COLUMNS if features.get(column) is not None), None)
    prompt_history, prompt_images = extract_conversation_images(normalize_vlm_conversation(row["prompt"], images))

    completions = {}
    for field in ("chosen", "rejected"):
        completion_history, completion_images = extract_conversation_images(row[field])
        if completion_images:
            raise ValueError(
                f"{subject} carries images inside the '{field}' completion — completions must be "
                f"text-only (images belong in the prompt, which both sides share)."
            )
        completions[field] = completion_history
    return prompt_history, prompt_images, completions


def vlm_preference_features(dataset: Dataset) -> Features:
    """Pinned like :func:`vlm_map_features` (an all-text shard infers ``images`` as ``List(null)``); the ``Image``
    sequence also hands back PIL objects. ``margin`` is declared exactly when the dataset carries it."""
    chosen, rejected, images = VLM_PREFERENCE_COLUMNS
    features = {chosen: Value("string"), rejected: Value("string"), images: Sequence(ImageFeature())}
    if MARGIN_COLUMN in dataset.column_names:
        features[MARGIN_COLUMN] = Value("float32")
    return Features(features)


def render_vlm_preference_row(features: dict[str, Any], processing_class: ProcessorMixin) -> dict[str, Any]:
    """Each side chat-templated whole; the images stored as :func:`encode_conversation_images` gives them, the collator
    expanding them."""
    prompt_history, images, completions = split_vlm_preference_row(features, "VLM preference row")
    rendered = {
        f"{field}_text": render_vlm_text(processing_class, prompt_history + history)
        for field, history in completions.items()
    }
    return {**rendered, "images": encode_conversation_images(images)}


def render_vlm_preference_batch(batch: dict[str, list[Any]], processing_class: ProcessorMixin) -> dict[str, list[Any]]:
    """Batched equivalent of :func:`render_vlm_preference_row`, storing each image via :func:`encode_conversation_images`."""
    n_rows = len(batch["chosen"])
    if n_rows == 0:
        return {"chosen_text": [], "rejected_text": [], "images": []}
    batch_keys = tuple(batch.keys())
    chosen_texts: list[str] = []
    rejected_texts: list[str] = []
    images_out: list[list[Any]] = []
    for idx in range(n_rows):
        row = {k: batch[k][idx] for k in batch_keys}
        prompt_history, row_images, completions = split_vlm_preference_row(row, "VLM preference row")
        chosen_texts.append(render_vlm_text(processing_class, prompt_history + completions["chosen"]))
        rejected_texts.append(render_vlm_text(processing_class, prompt_history + completions["rejected"]))
        images_out.append(encode_conversation_images(row_images))
    return {"chosen_text": chosen_texts, "rejected_text": rejected_texts, "images": images_out}


def tokenize_vlm_preference_batch(
    batch: dict[str, list[Any]],
    processing_class: ProcessorMixin,
    *,
    max_completion_length: int | None,
    eos_token_ids: frozenset[int] = frozenset(),
) -> dict[str, list[Any]]:
    """Batched equivalent of :func:`tokenize_vlm_preference_row` with single-call fast-tokenizer encoding."""
    n_rows = len(batch["chosen"])
    if n_rows == 0:
        return {
            "prompt_text": [],
            PROMPT_OVERLAP_COLUMN: [],
            "images": [],
            "chosen_input_ids": [],
            "rejected_input_ids": [],
        }
    batch_keys = tuple(batch.keys())
    prompt_texts: list[str] = []
    comp_text_groups: list[list[str]] = []
    images_out: list[list[Any]] = []
    render_fn = partial(render_vlm_text, processing_class)
    for idx in range(n_rows):
        row = {k: batch[k][idx] for k in batch_keys}
        prompt_history, row_images, completions = split_vlm_preference_row(row, "VLM SMPO row")
        p_text, c_texts = render_prompt_completions(render_fn, prompt_history, completions.items())
        prompt_texts.append(p_text)
        comp_text_groups.append(c_texts)
        images_out.append(encode_conversation_images(row_images))

    tokenizer = resolve_tokenizer(processing_class)
    all_comp_ids, overlaps = tokenize_completions_jointly_batch(
        prompt_texts,
        comp_text_groups,
        tokenizer,
        max_completion_length=max_completion_length,
        eos_token_ids=eos_token_ids,
    )
    return {
        "prompt_text": prompt_texts,
        PROMPT_OVERLAP_COLUMN: overlaps,
        "images": images_out,
        "chosen_input_ids": [pair[0] for pair in all_comp_ids],
        "rejected_input_ids": [pair[1] for pair in all_comp_ids],
    }


def _resolve_vlm_reward_keep_indices(split: Dataset, tokenizer: Any, max_length: int) -> np.ndarray | None:
    """Indices of rendered VLM reward rows whose chosen and rejected text fit ``max_length``, without decoding images."""
    n_rows = len(split)
    if n_rows == 0:
        return None
    text_view = split.select_columns(["chosen_text", "rejected_text"])
    keep: list[int] = []
    for start in range(0, n_rows, _VLM_LENGTH_BATCH_SIZE):
        stop = min(start + _VLM_LENGTH_BATCH_SIZE, n_rows)
        chunk = text_view[start:stop]
        chosen_texts = chunk["chosen_text"]
        rejected_texts = chunk["rejected_text"]
        batch_len = stop - start
        encoded_ids = batch_encode_no_specials(tokenizer, chosen_texts + rejected_texts)
        for rel in range(batch_len):
            if len(encoded_ids[rel]) <= max_length and len(encoded_ids[batch_len + rel]) <= max_length:
                keep.append(start + rel)
    return None if len(keep) == n_rows else np.asarray(keep, dtype=np.int64)


def prepare_vlm_reward_dataset(
    dataset: Dataset,
    processing_class: ProcessorMixin,
    *,
    max_length: int | None,
    num_proc: int = DATASET_NUM_PROC,
    split_name: str = "train",
) -> Dataset:
    """COLLECTIVE: pre-render VLM reward pairs without JPEG→PNG round-trips and filter over-length rows image-free
    so ``DistributedRewardTrainer._prepare_dataset`` short-circuits in O(1)."""
    if not isinstance(dataset, Dataset) or _VLM_REWARD_RENDERED_COLUMNS.issubset(dataset.column_names):
        return dataset
    rendered = coordinated_map(
        dataset,
        render_vlm_preference_batch,
        num_proc=num_proc,
        batched=True,
        remove_columns=[column for column in dataset.column_names if column != MARGIN_COLUMN],
        desc=f"Rendering {split_name} VLM preference dataset",
        features=vlm_preference_features(dataset),
        fn_kwargs={"processing_class": processing_class},
        decode_images=False,
    )
    if max_length is None:
        return rendered

    before = len(rendered)
    tokenizer = resolve_tokenizer(processing_class)
    same_dataset = agree_across_ranks(dataset_identity_key(rendered))
    keep_arr: np.ndarray | None = None
    failure: BaseException | None = None
    if not same_dataset or is_global_main_process():
        try:
            keep_arr = _resolve_vlm_reward_keep_indices(rendered, tokenizer, max_length)
        except BaseException as exc:
            failure = exc
    store_join_recorded_failure(f"vlm_reward_len_{split_name}", failure, f"VLM reward length filter ({split_name})")
    if same_dataset:
        keep_arr = broadcast_from_rank0(keep_arr)
    if keep_arr is not None:
        sel_digest = hashlib.md5(keep_arr.tobytes()).hexdigest()[:16]
        rendered = carry_cache_key(
            rendered,
            rendered.select(keep_arr, keep_in_memory=True),
            f"vlm_reward_max_len_{max_length}_{len(keep_arr)}_{sel_digest}",
        )
    if agree_probe_across_ranks(len(rendered) == 0, f"the {split_name} split", "split emptied by the length filter"):
        raise ValueError(
            f"All {before} rows of the {split_name} split exceed max_length={max_length} on at "
            f"least one data-parallel rank, by rendered text alone (image tokens are on top of that) — "
            f"raise the budget."
        )
    report_rejected_rows(
        before,
        len(rendered),
        f"the VLM {split_name} split's max_length={max_length} (text tokens alone)",
    )
    return rendered


def prepare_vlm_smpo_dataset(
    dataset: Dataset,
    processing_class: ProcessorMixin,
    *,
    max_completion_length: int | None,
    eos_token_ids: frozenset[int] = frozenset(),
    num_proc: int = DATASET_NUM_PROC,
    split_name: str = "train",
) -> Dataset:
    """COLLECTIVE: pre-render and batch-tokenize VLM SMPO pairs without JPEG→PNG round-trips so
    ``SMPOTrainer._prepare_dataset`` short-circuits in O(1)."""
    if (
        not isinstance(dataset, Dataset)
        or _VLM_SMPO_PREPARED_COLUMNS.issubset(dataset.column_names)
        or not _VLM_RAW_PAIR_COLUMNS.issubset(dataset.column_names)
    ):
        return dataset
    return coordinated_map(
        dataset,
        tokenize_vlm_preference_batch,
        num_proc=num_proc,
        batched=True,
        remove_columns=dataset.column_names,
        desc=f"Tokenizing {split_name} dataset",
        features=VLM_SMPO_FEATURES,
        fn_kwargs={
            "processing_class": processing_class,
            "max_completion_length": max_completion_length,
            "eos_token_ids": eos_token_ids,
        },
        decode_images=False,
    )


def tokenize_preference_row(
    features: dict[str, str],
    processing_class: PreTrainedTokenizerBase,
    *,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    truncation_mode: str,
    eos_token_ids: frozenset[int] = frozenset(),
) -> dict[str, list[int]]:
    """Tokenized jointly, so a token merged across the boundary splits the same way on both sides."""
    prompt_ids, (chosen_ids, rejected_ids) = tokenize_prompt_completions(
        features["prompt"],
        (features["chosen"], features["rejected"]),
        processing_class,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        truncation_mode=truncation_mode,
        joint_boundary=True,
        eos_token_ids=eos_token_ids,
    )
    return {"prompt_input_ids": prompt_ids, "chosen_input_ids": chosen_ids, "rejected_input_ids": rejected_ids}


def tokenize_vlm_preference_row(
    features: dict[str, Any],
    processing_class: ProcessorMixin,
    *,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    truncation_mode: str,
    eos_token_ids: frozenset[int] = frozenset(),
) -> dict[str, Any]:
    """Completions split off by the text pipeline's prefix strip and tokenized as :func:`tokenize_preference_row` does;
    the prompt stays text plus its images (:func:`encode_conversation_images`) for the collator, which refuses an
    over-length one, so ``max_prompt_length`` and ``truncation_mode`` bound nothing here."""
    prompt_history, images, completions = split_vlm_preference_row(features, "VLM SMPO row")
    prompt_text, completion_texts = render_prompt_completions(
        partial(render_vlm_text, processing_class), prompt_history, completions.items()
    )
    (chosen_ids, rejected_ids), prompt_overlap = tokenize_completions_jointly(
        prompt_text,
        completion_texts,
        resolve_tokenizer(processing_class),
        max_completion_length=max_completion_length,
        eos_token_ids=eos_token_ids,
    )
    return {
        "prompt_text": prompt_text,
        PROMPT_OVERLAP_COLUMN: prompt_overlap,
        "images": encode_conversation_images(images),
        "chosen_input_ids": chosen_ids,
        "rejected_input_ids": rejected_ids,
    }


def render_preference_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> dict[str, str]:
    row = normalize_preference_row(row)

    # DPO's run-intent dispatch reads image columns only, so an embedded-image row reaches here undetected.
    for field in ("prompt", "chosen", "rejected"):
        reject_image_content(row[field], f"preference field '{field}'")

    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], (row["chosen"], row["rejected"]) = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [(field, row[field]) for field in ("chosen", "rejected")],
    )
    return row


def render_preference_batch(
    batch: dict[str, list],
    tokenizer: PreTrainedTokenizer,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> dict[str, list]:
    """Batched equivalent of :func:`render_preference_row` using :func:`render_prompt_completions_batch`."""
    n_rows = len(batch["chosen"])
    if n_rows == 0:
        return {"prompt": [], "chosen": [], "rejected": []}
    batch_keys = tuple(batch.keys())
    prompts: list[list[dict[str, Any]]] = []
    comp_groups: list[list[tuple[str, list[dict[str, Any]]]]] = []
    template_kwargs_list: list[dict[str, Any]] | None = [] if (tools_field or reasoning_effort_field) else None
    for idx in range(n_rows):
        row = normalize_preference_row({k: batch[k][idx] for k in batch_keys})
        for field in ("prompt", "chosen", "rejected"):
            reject_image_content(row[field], f"preference field '{field}'")
        prompts.append(row["prompt"])
        comp_groups.append([("chosen", row["chosen"]), ("rejected", row["rejected"])])
        if template_kwargs_list is not None:
            template_kwargs_list.append(
                chat_template_kwargs(
                    row,
                    interleaved_thinking=False,
                    tools_field=tools_field,
                    reasoning_effort_field=reasoning_effort_field,
                )
            )
    prompt_texts, comp_texts = render_prompt_completions_batch(
        tokenizer, prompts, comp_groups, template_kwargs_list=template_kwargs_list
    )
    return {
        "prompt": prompt_texts,
        "chosen": [pair[0] for pair in comp_texts],
        "rejected": [pair[1] for pair in comp_texts],
    }


def _can_fork_pref_render(num_proc: int, num_rows: int, tokenizer: Any) -> bool:
    return is_fork_worker_safe(num_proc, num_rows, _PREF_MIN_FORK_ROWS, tokenizer)


def _probe_pref_batched_template(tokenizer: PreTrainedTokenizer, sample_conv: list[dict[str, Any]]) -> bool:
    try:
        out = tokenizer.apply_chat_template([sample_conv], tokenize=False, add_generation_prompt=False)
    except Exception:
        return False
    return isinstance(out, list) and len(out) == 1 and isinstance(out[0], str)


def _render_pref_slice(state: _PrefRenderState, start: int, end: int) -> tuple[pa.Array, pa.Array, pa.Array]:
    """Render rows ``[start, end)`` into ``(prompt, full_chosen, full_rejected)`` Arrow ``large_string`` arrays."""
    n_rows = end - start
    if n_rows <= 0:
        empty = pa.array([], type=pa.large_string())
        return empty, empty, empty

    tokenizer = state.tokenizer
    tools_field = state.tools_field
    effort_field = state.reasoning_effort_field
    needed = state.needed_columns
    slice_dict = state.dataset[start:end]

    prompt_texts: list[str] = []
    full_chosen_texts: list[str] = []
    full_rejected_texts: list[str] = []

    if state.use_batched_template:
        for b0 in range(0, n_rows, _PREF_RENDER_BATCH_SIZE):
            b1 = min(n_rows, b0 + _PREF_RENDER_BATCH_SIZE)
            m = b1 - b0
            all_convs: list[Any] = [None] * (3 * m)
            for j, idx in enumerate(range(b0, b1)):
                row = normalize_preference_row({k: slice_dict[k][idx] for k in needed})
                for field in ("prompt", "chosen", "rejected"):
                    reject_image_content(row[field], f"preference field '{field}'")
                p_msgs = row["prompt"]
                all_convs[j] = resolve_template_conversation(tokenizer, p_msgs, with_tools=False)
                all_convs[m + j] = resolve_template_conversation(tokenizer, p_msgs + row["chosen"], with_tools=False)
                all_convs[2 * m + j] = resolve_template_conversation(
                    tokenizer, p_msgs + row["rejected"], with_tools=False
                )
            rendered = tokenizer.apply_chat_template(all_convs, tokenize=False, add_generation_prompt=False)
            for j in range(m):
                p_text = rendered[j]
                fc_text = rendered[m + j]
                fr_text = rendered[2 * m + j]
                strip_prompt_prefix(p_text, fc_text, "chosen")
                strip_prompt_prefix(p_text, fr_text, "rejected")
                prompt_texts.append(p_text)
                full_chosen_texts.append(fc_text)
                full_rejected_texts.append(fr_text)
    else:
        for idx in range(n_rows):
            row = normalize_preference_row({k: slice_dict[k][idx] for k in needed})
            for field in ("prompt", "chosen", "rejected"):
                reject_image_content(row[field], f"preference field '{field}'")
            template_kwargs = chat_template_kwargs(
                row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=effort_field
            )
            p_msgs = row["prompt"]
            p_text = render_chat_template(tokenizer, p_msgs, **template_kwargs)
            fc_text = render_chat_template(tokenizer, p_msgs + row["chosen"], **template_kwargs)
            fr_text = render_chat_template(tokenizer, p_msgs + row["rejected"], **template_kwargs)
            strip_prompt_prefix(p_text, fc_text, "chosen")
            strip_prompt_prefix(p_text, fr_text, "rejected")
            prompt_texts.append(p_text)
            full_chosen_texts.append(fc_text)
            full_rejected_texts.append(fr_text)

    return (
        pa.array(prompt_texts, type=pa.large_string()),
        pa.array(full_chosen_texts, type=pa.large_string()),
        pa.array(full_rejected_texts, type=pa.large_string()),
    )


def _pref_fork_render_worker_main(worker_id: int, out_path: str, result_queue: Any) -> None:
    try:
        state = _pref_fork_render_state
        assert state is not None
        start = (state.total_rows * worker_id) // state.num_workers
        end = (state.total_rows * (worker_id + 1)) // state.num_workers
        p_arr, fc_arr, fr_arr = _render_pref_slice(state, start, end)
        table = pa.table({"p": p_arr, "fc": fc_arr, "fr": fr_arr})
        with pa.OSFile(out_path, "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
        result_queue.put((worker_id, out_path, None, None))
    except BaseException as exc:
        tb = traceback.format_exc()
        try:
            result_queue.put((worker_id, None, exc, tb))
        except Exception:
            result_queue.put((worker_id, None, None, tb))


def _render_pref_columns(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    *,
    tools_field: str | None,
    reasoning_effort_field: str | None,
    num_proc: int,
) -> tuple[pa.ChunkedArray, pa.ChunkedArray, pa.ChunkedArray]:
    global _pref_fork_render_state

    total_rows = len(dataset)
    if total_rows == 0:
        empty = pa.chunked_array([], type=pa.large_string())
        return empty, empty, empty

    needed_list = [col for col in ("prompt", "chosen", "rejected") if col in dataset.column_names]
    for extra_col in (tools_field, reasoning_effort_field):
        if extra_col and extra_col in dataset.column_names and extra_col not in needed_list:
            needed_list.append(extra_col)
    needed_columns = tuple(needed_list)
    slim_ds = dataset.select_columns(list(needed_columns))

    # Warm template wire-form probe in parent once before forking.
    use_batched = False
    probe_convs: list[Any] | None = None
    probe_renders: list[str] | None = None
    if tools_field is None and reasoning_effort_field is None:
        first_row = normalize_preference_row({k: slim_ds[0][k] for k in needed_columns})
        for field in ("prompt", "chosen", "rejected"):
            reject_image_content(first_row[field], f"preference field '{field}'")
        p_msgs = first_row["prompt"]
        first_prepped = resolve_template_conversation(tokenizer, p_msgs, with_tools=False)
        use_batched = _probe_pref_batched_template(tokenizer, first_prepped)
        if use_batched:
            probe_convs = [
                first_prepped,
                resolve_template_conversation(tokenizer, p_msgs + first_row["chosen"], with_tools=False),
                resolve_template_conversation(tokenizer, p_msgs + first_row["rejected"], with_tools=False),
            ]
            probe_renders = tokenizer.apply_chat_template(probe_convs, tokenize=False, add_generation_prompt=False)
    elif tools_field is not None:
        supports_wire_form_arguments(tokenizer, with_tools=True)

    num_workers = min(num_proc, max(1, total_rows // _PREF_RENDER_BATCH_SIZE))
    state = _PrefRenderState(
        dataset=slim_ds,
        tokenizer=tokenizer,
        needed_columns=needed_columns,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
        use_batched_template=use_batched,
        total_rows=total_rows,
        num_workers=num_workers,
    )

    if not _can_fork_pref_render(num_workers, total_rows, tokenizer):
        sub_workers = min(num_proc, max(1, total_rows // _PREF_SUBPROCESS_ROWS_PER_WORKER))
        if (
            sub_workers > 1
            and total_rows >= _PREF_MIN_SUBPROCESS_ROWS
            and use_batched
            and probe_convs is not None
            and probe_renders is not None
        ):
            spec = extract_jinja_render_spec(
                tokenizer,
                sample_conversations=probe_convs,
                expected_renders=probe_renders,
                static_kwargs={},
            )
            slim_table = extract_slim_arrow_table(slim_ds) if spec is not None else None
            if spec is not None and slim_table is not None:
                template_str, special_tokens = spec
                worker_tables = run_jinja_render_subprocesses(
                    slim_table,
                    {
                        "mode": "pref",
                        "template_str": template_str,
                        "special_tokens": special_tokens,
                        "needed_columns": needed_columns,
                        "wire_form_ok": supports_wire_form_arguments(tokenizer, with_tools=False),
                    },
                    num_workers=sub_workers,
                    scratch_dir=get_scratch_cache_dir(),
                )
                p_chunks = [c for tbl in worker_tables for c in tbl.column("p").chunks]
                fc_chunks = [c for tbl in worker_tables for c in tbl.column("fc").chunks]
                fr_chunks = [c for tbl in worker_tables for c in tbl.column("fr").chunks]
                return (
                    pa.chunked_array(p_chunks, type=pa.large_string()),
                    pa.chunked_array(fc_chunks, type=pa.large_string()),
                    pa.chunked_array(fr_chunks, type=pa.large_string()),
                )
        p_arr, fc_arr, fr_arr = _render_pref_slice(state, 0, total_rows)
        return pa.chunked_array([p_arr]), pa.chunked_array([fc_arr]), pa.chunked_array([fr_arr])

    with tempfile.TemporaryDirectory(prefix="halo_pref_render_", dir=get_scratch_cache_dir()) as tmp_dir:
        ctx = multiprocessing.get_context("fork")
        result_queue = ctx.Queue()
        processes: list[tuple[int, Any]] = []
        _pref_fork_render_state = state
        try:
            for worker_id in range(num_workers):
                out_path = os.path.join(tmp_dir, f"w{worker_id}.arrow")
                proc = ctx.Process(target=_pref_fork_render_worker_main, args=(worker_id, out_path, result_queue))
                proc.start()
                processes.append((worker_id, proc))

            paths: list[str | None] = [None] * num_workers
            received = 0
            while received < num_workers:
                try:
                    wid, path, err_exc, err_tb = result_queue.get(timeout=_PREF_WORKER_POLL_SECONDS)
                except queue.Empty:
                    dead = [wid for wid, proc in processes if paths[wid] is None and not proc.is_alive()]
                    if dead:
                        raise RuntimeError(
                            f"Preference render worker(s) {dead} exited before reporting results."
                        ) from None
                    continue
                if err_tb is not None:
                    if err_exc is not None:
                        raise err_exc
                    raise RuntimeError(f"Preference render worker {wid} failed:\n{err_tb}")
                paths[wid] = path
                received += 1

            for _wid, proc in processes:
                proc.join()
                if proc.exitcode != 0:
                    raise RuntimeError(f"Preference render worker exited with code {proc.exitcode}.")
        except BaseException:
            for _wid, proc in processes:
                if proc.is_alive():
                    proc.terminate()
            for _wid, proc in processes:
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
            raise
        finally:
            _pref_fork_render_state = None
            result_queue.cancel_join_thread()
            result_queue.close()

        p_chunks: list[pa.Array] = []
        fc_chunks: list[pa.Array] = []
        fr_chunks: list[pa.Array] = []
        for path in paths:
            assert path is not None
            try:
                with pa.OSFile(path, "rb") as src, pa.ipc.open_file(src) as reader:
                    tbl = reader.read_all()
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(path)
            if tbl.num_rows > 0:
                p_chunks.extend(tbl.column("p").chunks)
                fc_chunks.extend(tbl.column("fc").chunks)
                fr_chunks.extend(tbl.column("fr").chunks)

        if not p_chunks:
            empty = pa.chunked_array([], type=pa.large_string())
            return empty, empty, empty
        return pa.chunked_array(p_chunks), pa.chunked_array(fc_chunks), pa.chunked_array(fr_chunks)


def _encode_strings_no_specials(
    col: pa.ChunkedArray,
    tokenizer: PreTrainedTokenizer,
    backend: Any | None,
    native_encoder: NativeBpeEncoder | None,
    *,
    num_proc: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode an Arrow string column with ``add_special_tokens=False`` into flat ``(ids_int32, offs_int32)``."""
    n_rows = len(col)
    if n_rows == 0:
        return np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int32)

    byte_lens = pc.binary_length(col).combine_chunks().to_numpy(zero_copy_only=False)
    non_empty_mask = byte_lens > 0
    all_non_empty = bool(np.all(non_empty_mask))
    encode_col = col if all_non_empty else col.filter(pa.array(non_empty_mask))
    if len(encode_col) == 0:
        return np.empty(0, dtype=np.int32), np.zeros(n_rows + 1, dtype=np.int32)

    if native_encoder is not None:
        with unpadded_untruncated(backend):
            tbl, _ = native_encoder.encode_column_batches_mt(
                encode_col,
                backend,
                batch_size=_PREF_RENDER_BATCH_SIZE,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=0,
                packing_strategy=None,
                include_attention_mask=False,
                num_threads=num_proc,
            )
        if tbl.num_rows != len(encode_col):
            raise RuntimeError(
                f"Native BPE encoder returned {tbl.num_rows} rows for {len(encode_col)} non-empty preference strings."
            )
        ids_chunks = tbl.column("input_ids").chunks
        total_vals = sum(len(chunk.values) for chunk in ids_chunks)
        if total_vals > _PREF_MAX_CHUNK_TOKENS:
            raise OverflowError("Encoded preference slice exceeded int32 Arrow list offsets.")
        ids_col = ids_chunks[0] if len(ids_chunks) == 1 else pa.concat_arrays(ids_chunks)
        enc_offs = ids_col.offsets.to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        enc_ids = ids_col.values.to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    else:
        texts = encode_col.to_pylist()
        encoded_ids: list[list[int]] | None = None
        try:
            batch_out = tokenizer(texts, add_special_tokens=False, truncation=False, padding=False)["input_ids"]
            if (
                isinstance(batch_out, list)
                and len(batch_out) == len(texts)
                and (not batch_out or isinstance(batch_out[0], list))
            ):
                encoded_ids = batch_out
        except Exception:
            encoded_ids = None
        if encoded_ids is None:
            encoded_ids = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
        all_ids: list[int] = []
        enc_offs = np.empty(len(texts) + 1, dtype=np.int32)
        enc_offs[0] = 0
        for i, row_ids in enumerate(encoded_ids):
            all_ids.extend(row_ids)
            if len(all_ids) > _PREF_MAX_CHUNK_TOKENS:
                raise OverflowError("Encoded preference slice exceeded int32 Arrow list offsets.")
            enc_offs[i + 1] = len(all_ids)
        enc_ids = np.asarray(all_ids, dtype=np.int32)

    if all_non_empty:
        return enc_ids, enc_offs

    full_lens = np.zeros(n_rows, dtype=np.int32)
    full_lens[non_empty_mask] = enc_offs[1:] - enc_offs[:-1]
    full_offs = np.empty(n_rows + 1, dtype=np.int32)
    full_offs[0] = 0
    np.cumsum(full_lens, out=full_offs[1:])
    return enc_ids, full_offs


def _lacks_terminator_cached(
    ids: np.ndarray,
    tokenizer: PreTrainedTokenizer,
    terminators: frozenset[int],
    non_ws_cache: dict[int, bool],
) -> bool:
    for pos in range(len(ids) - 1, -1, -1):
        tid = int(ids[pos])
        if tid in terminators:
            return False
        is_non_ws = non_ws_cache.get(tid)
        if is_non_ws is None:
            is_non_ws = bool(tokenizer.decode([tid]).strip())
            non_ws_cache[tid] = is_non_ws
        if is_non_ws:
            return True
    return True


def _pack_id_chunks(slices: list[np.ndarray]) -> pa.ListArray:
    n = len(slices)
    if n == 0:
        return pa.array([], type=_PREF_IDS_TYPE)
    offs = np.empty(n + 1, dtype=np.int32)
    offs[0] = 0
    pos = 0
    for i, arr in enumerate(slices):
        pos += len(arr)
        offs[i + 1] = pos
    flat = np.empty(pos, dtype=np.int32)
    cursor = 0
    for arr in slices:
        length = len(arr)
        if length:
            flat[cursor : cursor + length] = arr
            cursor += length
    return pa.ListArray.from_arrays(pa.array(offs), pa.array(flat))


def _pretokenize_preference_split_to_table(
    split_ds: Dataset,
    tokenizer: PreTrainedTokenizer,
    pretokenize: PreferencePretokenizeConfig,
    *,
    tools_field: str | None,
    reasoning_effort_field: str | None,
    num_proc: int,
) -> tuple[pa.Table, Features, bool]:
    """Render and jointly tokenize one preference split into ``(table, features, dropped_all_dpo)``."""
    p_col_name, c_col_name, r_col_name = _PREF_MODE_COLUMNS[pretokenize.mode]
    id_features = {
        p_col_name: Sequence(Value("int32")),
        c_col_name: Sequence(Value("int32")),
        r_col_name: Sequence(Value("int32")),
    }
    extra_cols = (
        [col for col in split_ds.column_names if col not in _PREF_RAW_COLUMNS and col not in id_features]
        if pretokenize.mode == "dpo"
        else []
    )
    out_features_dict = dict(id_features)
    arrow_features: Features | None = None
    for col in extra_cols:
        if split_ds.features is not None and col in split_ds.features:
            out_features_dict[col] = split_ds.features[col]
        else:
            if arrow_features is None:
                arrow_features = Features.from_arrow_schema(split_ds.data.schema)
            out_features_dict[col] = arrow_features[col]
    out_features = Features(out_features_dict)

    total_rows = len(split_ds)
    if total_rows == 0:
        empty = pa.array([], type=_PREF_IDS_TYPE)
        arrays: list[pa.Array | pa.ChunkedArray] = [empty, empty, empty]
        names = [p_col_name, c_col_name, r_col_name]
        for col in extra_cols:
            arrays.append(pa.array([], type=split_ds.data.column(col).type))
            names.append(col)
        return pa.Table.from_arrays(arrays, names=names), out_features, False

    # Render all rows first (with COW-fork when worthwhile) before starting any C99 BPE threads.
    p_str_col, fc_str_col, fr_str_col = _render_pref_columns(
        split_ds,
        tokenizer,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
        num_proc=num_proc,
    )

    backend = find_fast_backend_tokenizer(tokenizer)
    native_encoder = build_native_bpe_encoder(
        backend, tokenizer_file=find_tokenizer_json_path(tokenizer), num_threads=num_proc
    )
    try:
        specials = probe_tokenizer_specials(tokenizer)
        bos_id = tokenizer.bos_token_id
        prepend_bos = specials.adds_leading_bos and bos_id is not None
        bos_arr = np.array([int(bos_id)], dtype=np.int32) if prepend_bos else None

        eos_id = tokenizer.eos_token_id
        eos_arr = np.array([int(eos_id)], dtype=np.int32) if eos_id is not None else None
        resolved_eos = (
            pretokenize.eos_token_ids
            if pretokenize.eos_token_ids is not None
            else resolve_eos_token_ids(tokenizer, pretokenize.model_config, pretokenize.generation_config)
        )
        terminators = resolved_eos or (frozenset({int(eos_id)}) if eos_id is not None else frozenset())
        non_ws_cache: dict[int, bool] = {}

        prompt_cap = pretokenize.max_prompt_length if is_bounded_length(pretokenize.max_prompt_length) else None
        comp_cap = pretokenize.max_completion_length if is_bounded_length(pretokenize.max_completion_length) else None
        keep_start = pretokenize.truncation_mode == "keep_start"
        drop_cap = pretokenize.drop_full_prompt_max_length

        p_chunks_out: list[pa.ListArray] = []
        c_chunks_out: list[pa.ListArray] = []
        r_chunks_out: list[pa.ListArray] = []
        kept_indices: list[int] = []

        for start in range(0, total_rows, _PREF_TOKENIZE_SLICE_ROWS):
            length = min(_PREF_TOKENIZE_SLICE_ROWS, total_rows - start)
            p_slice = p_str_col.slice(start, length)
            fc_slice = fc_str_col.slice(start, length)
            fr_slice = fr_str_col.slice(start, length)

            combined = pa.chunked_array([*p_slice.chunks, *fc_slice.chunks, *fr_slice.chunks])
            enc_ids, enc_offs = _encode_strings_no_specials(
                combined, tokenizer, backend, native_encoder, num_proc=num_proc
            )

            p_out_list: list[np.ndarray] = []
            c_out_list: list[np.ndarray] = []
            r_out_list: list[np.ndarray] = []

            for j in range(length):
                p_arr = enc_ids[enc_offs[j] : enc_offs[j + 1]]
                fc_arr = enc_ids[enc_offs[length + j] : enc_offs[length + j + 1]]
                fr_arr = enc_ids[enc_offs[2 * length + j] : enc_offs[2 * length + j + 1]]

                plen = len(p_arr)
                split_idx = plen
                if plen > 0 and (
                    len(fc_arr) < plen
                    or len(fr_arr) < plen
                    or not np.array_equal(fc_arr[:plen], p_arr)
                    or not np.array_equal(fr_arr[:plen], p_arr)
                ):
                    split_idx = plen - 1

                prompt_ids = p_arr[:split_idx]
                chosen_ids = fc_arr[split_idx:]
                rejected_ids = fr_arr[split_idx:]

                if bos_arr is not None and (len(prompt_ids) == 0 or int(prompt_ids[0]) != int(bos_arr[0])):
                    prompt_ids = np.concatenate((bos_arr, prompt_ids))
                if prompt_cap is not None and len(prompt_ids) > prompt_cap:
                    prompt_ids = prompt_ids[:prompt_cap] if keep_start else prompt_ids[-prompt_cap:]
                if drop_cap is not None and len(prompt_ids) >= drop_cap:
                    continue

                if eos_arr is not None:
                    if _lacks_terminator_cached(chosen_ids, tokenizer, terminators, non_ws_cache):
                        chosen_ids = np.concatenate((chosen_ids, eos_arr))
                    if _lacks_terminator_cached(rejected_ids, tokenizer, terminators, non_ws_cache):
                        rejected_ids = np.concatenate((rejected_ids, eos_arr))
                if comp_cap is not None:
                    if len(chosen_ids) > comp_cap:
                        chosen_ids = chosen_ids[:comp_cap]
                    if len(rejected_ids) > comp_cap:
                        rejected_ids = rejected_ids[:comp_cap]

                p_out_list.append(prompt_ids)
                c_out_list.append(chosen_ids)
                r_out_list.append(rejected_ids)
                if drop_cap is not None:
                    kept_indices.append(start + j)

            if p_out_list:
                p_chunks_out.append(_pack_id_chunks(p_out_list))
                c_chunks_out.append(_pack_id_chunks(c_out_list))
                r_chunks_out.append(_pack_id_chunks(r_out_list))
    finally:
        if native_encoder is not None:
            native_encoder.close()

    kept_count = len(kept_indices) if drop_cap is not None else total_rows
    if pretokenize.mode == "dpo" and kept_count == 0:
        # DistributedDPOTrainer._prepare_dataset calls next(iter(dataset)) unconditionally; return rendered strings
        # so the trainer runs its own keep_start filter and returns a 0-row split without StopIteration.
        chosen_stripped = [
            strip_prompt_prefix(p, fc, "chosen")
            for p, fc in zip(p_str_col.to_pylist(), fc_str_col.to_pylist(), strict=True)
        ]
        rejected_stripped = [
            strip_prompt_prefix(p, fr, "rejected")
            for p, fr in zip(p_str_col.to_pylist(), fr_str_col.to_pylist(), strict=True)
        ]
        fb_arrays: list[pa.Array | pa.ChunkedArray] = [
            p_str_col,
            pa.array(chosen_stripped, type=pa.large_string()),
            pa.array(rejected_stripped, type=pa.large_string()),
        ]
        fb_names = ["prompt", "chosen", "rejected"]
        fb_features_dict: dict[str, Any] = {
            "prompt": Value("large_string"),
            "chosen": Value("large_string"),
            "rejected": Value("large_string"),
        }
        src_indices = split_ds._indices.column(0).combine_chunks() if split_ds._indices is not None else None
        for col in extra_cols:
            col_arr = split_ds.data.column(col)
            fb_arrays.append(col_arr.take(src_indices) if src_indices is not None else col_arr)
            fb_names.append(col)
            fb_features_dict[col] = out_features_dict[col]
        return pa.Table.from_arrays(fb_arrays, names=fb_names), Features(fb_features_dict), True

    if p_chunks_out:
        p_col = pa.chunked_array(p_chunks_out)
        c_col = pa.chunked_array(c_chunks_out)
        r_col = pa.chunked_array(r_chunks_out)
    else:
        empty = pa.chunked_array([], type=_PREF_IDS_TYPE)
        p_col, c_col, r_col = empty, empty, empty

    out_arrays: list[pa.Array | pa.ChunkedArray] = [p_col, c_col, r_col]
    out_names = [p_col_name, c_col_name, r_col_name]
    if extra_cols:
        src_idx_np = (
            split_ds._indices.column(0).combine_chunks().to_numpy(zero_copy_only=False)
            if split_ds._indices is not None
            else None
        )
        if drop_cap is not None and kept_count < total_rows:
            kept_np = np.asarray(kept_indices, dtype=np.int64)
            take_idx = pa.array(src_idx_np[kept_np] if src_idx_np is not None else kept_np)
        elif src_idx_np is not None:
            take_idx = pa.array(src_idx_np)
        else:
            take_idx = None
        for col in extra_cols:
            col_arr = split_ds.data.column(col)
            out_arrays.append(col_arr.take(take_idx) if take_idx is not None else col_arr)
            out_names.append(col)

    return pa.Table.from_arrays(out_arrays, names=out_names), out_features, False


def _pretokenize_preference_split_cached(
    split_ds: Dataset,
    split_name: str,
    tokenizer: PreTrainedTokenizer,
    pretokenize: PreferencePretokenizeConfig,
    *,
    tools_field: str | None,
    reasoning_effort_field: str | None,
    num_proc: int,
    cache_file_path: str | None,
    cache_key_name: str,
    load_from_cache_file: bool,
) -> Dataset:
    caching = datasets.is_caching_enabled()
    if caching and load_from_cache_file and cache_file_path and os.path.isfile(cache_file_path):
        return Dataset.from_file(cache_file_path, split=split_ds.split)

    table, out_features, _ = _pretokenize_preference_split_to_table(
        split_ds,
        tokenizer,
        pretokenize,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
        num_proc=num_proc,
    )
    if caching and cache_file_path:
        tmp_path = f"{cache_file_path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            with ArrowWriter(path=tmp_path, features=out_features) as writer:
                writer.write_table(table)
                writer.finalize()
            os.replace(tmp_path, cache_file_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise
        return Dataset.from_file(cache_file_path, split=split_ds.split)
    fingerprint = hashlib.md5(f"{cache_key_name}:{split_name}".encode()).hexdigest()
    return Dataset(
        InMemoryTable(table),
        info=DatasetInfo(features=out_features),
        split=split_ds.split,
        fingerprint=fingerprint,
    )


def _pretokenize_preference_split_coordinated(
    split_ds: Dataset,
    split_name: str,
    tokenizer: PreTrainedTokenizer,
    pretokenize: PreferencePretokenizeConfig,
    *,
    num_proc: int,
    tools_field: str | None,
    reasoning_effort_field: str | None,
) -> Dataset:
    before = len(split_ds)
    desc = f"Rendering and tokenizing {split_name} preference dataset ({pretokenize.mode})"
    specials = probe_tokenizer_specials(tokenizer)
    resolved_eos = (
        pretokenize.eos_token_ids
        if pretokenize.eos_token_ids is not None
        else resolve_eos_token_ids(tokenizer, pretokenize.model_config, pretokenize.generation_config)
    )
    resolved_cfg = (
        pretokenize
        if pretokenize.eos_token_ids is not None
        else PreferencePretokenizeConfig(
            mode=pretokenize.mode,
            eos_token_ids=resolved_eos,
            max_prompt_length=pretokenize.max_prompt_length,
            max_completion_length=pretokenize.max_completion_length,
            truncation_mode=pretokenize.truncation_mode,
            drop_full_prompt_max_length=pretokenize.drop_full_prompt_max_length,
        )
    )
    cache_key_extras = {
        "mode": resolved_cfg.mode,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
        "eos_token_ids": sorted(resolved_eos),
        "max_prompt_length": resolved_cfg.max_prompt_length,
        "max_completion_length": resolved_cfg.max_completion_length,
        "truncation_mode": resolved_cfg.truncation_mode,
        "drop_full_prompt_max_length": resolved_cfg.drop_full_prompt_max_length,
        "adds_leading_bos": specials.adds_leading_bos,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    cache_file_name = map_cache_file_name(
        f"fast_pref_{resolved_cfg.mode}",
        _pretokenize_preference_split_cached,
        split_ds,
        desc,
        {"fn_kwargs": {"tokenizer": tokenizer}},
        cache_key_extras=cache_key_extras,
    )

    def run_fast(**operation_kwargs) -> Dataset:
        cache_path = operation_kwargs.get("cache_file_name")
        workers = operation_kwargs.get("num_proc") or 1
        load_cache = bool(operation_kwargs.get("load_from_cache_file", True))
        return _pretokenize_preference_split_cached(
            split_ds,
            split_name,
            tokenizer,
            resolved_cfg,
            tools_field=tools_field,
            reasoning_effort_field=reasoning_effort_field,
            num_proc=workers,
            cache_file_path=cache_path,
            cache_key_name=cache_file_name,
            load_from_cache_file=load_cache,
        )

    result = coordinated_dataset_operation(
        run_fast,
        dataset=split_ds,
        operation_name=desc,
        num_proc=num_proc,
        cache_file_name=cache_file_name,
    )
    has_tokenized = _PREF_MODE_COLUMNS[resolved_cfg.mode][0] in result.column_names
    if resolved_cfg.mode == "dpo":
        all_tokenized = rank_consensus(has_tokenized).all_ok
        all_fallback = rank_consensus(not has_tokenized).all_ok
        if not all_tokenized and not all_fallback:
            # A pre-sharded rank with 0 kept rows under keep_start fell back to rendered strings;
            # match that form across every rank so DistributedDPOTrainer._prepare_dataset agrees.
            result = coordinated_map(
                split_ds,
                partial(
                    render_preference_batch,
                    tokenizer=tokenizer,
                    tools_field=tools_field,
                    reasoning_effort_field=reasoning_effort_field,
                ),
                desc=f"Applying chat template to {split_name} dataset",
                num_proc=num_proc,
                batched=True,
            )
            has_tokenized = False
    if resolved_cfg.drop_full_prompt_max_length is not None and has_tokenized:
        drop_max = resolved_cfg.drop_full_prompt_max_length
        report_rejected_rows(
            before,
            len(result),
            f"the {split_name} split's keep_start cut (a prompt filling max_length={drop_max})",
        )
    return result


def _extract_reward_template_kwargs(
    slice_dict: Mapping[str, list[Any]], idx: int, *, has_tools: bool, has_ctk: bool
) -> dict[str, Any]:
    raw_tools = slice_dict["tools"][idx] if has_tools else None
    tools = json.loads(raw_tools) if isinstance(raw_tools, str) else raw_tools
    raw_ctk = slice_dict["chat_template_kwargs"][idx] if has_ctk else None
    ctk = raw_ctk if isinstance(raw_ctk, Mapping) else {}
    return {"tools": tools, **ctk}


def _render_text_reward_slice(state: _TextRewardRenderState, start: int, end: int) -> tuple[pa.Array, pa.Array]:
    """Render rows ``[start, end)`` into ``(chosen_text, rejected_text)`` Arrow ``large_string`` arrays."""
    n_rows = end - start
    if n_rows <= 0:
        empty = pa.array([], type=pa.large_string())
        return empty, empty

    needed = ["chosen", "rejected"]
    if state.has_prompt:
        needed.append("prompt")
    if state.has_tools:
        needed.append("tools")
    if state.has_ctk:
        needed.append("chat_template_kwargs")
    slice_dict = state.dataset.select_columns(needed)[start:end]

    chosen_texts: list[str] = []
    rejected_texts: list[str] = []

    if not state.conversational:
        eos = state.eos_token or ""
        prompts = slice_dict["prompt"] if state.has_prompt else None
        chosens = slice_dict["chosen"]
        rejecteds = slice_dict["rejected"]
        for idx in range(n_rows):
            c_txt = chosens[idx]
            r_txt = rejecteds[idx]
            if eos and not c_txt.endswith(eos):
                c_txt = c_txt + eos
            if eos and not r_txt.endswith(eos):
                r_txt = r_txt + eos
            if prompts is not None:
                p_txt = prompts[idx]
                c_txt = p_txt + c_txt
                r_txt = p_txt + r_txt
            chosen_texts.append(c_txt)
            rejected_texts.append(r_txt)
    elif state.use_batched_template:
        prompts = slice_dict["prompt"] if state.has_prompt else None
        chosens = slice_dict["chosen"]
        rejecteds = slice_dict["rejected"]
        for b0 in range(0, n_rows, _PREF_RENDER_BATCH_SIZE):
            b1 = min(n_rows, b0 + _PREF_RENDER_BATCH_SIZE)
            m = b1 - b0
            all_convs: list[Any] = [None] * (2 * m)
            for j, idx in enumerate(range(b0, b1)):
                if prompts is not None:
                    p_msgs = prompts[idx]
                    all_convs[j] = p_msgs + chosens[idx]
                    all_convs[m + j] = p_msgs + rejecteds[idx]
                else:
                    all_convs[j] = chosens[idx]
                    all_convs[m + j] = rejecteds[idx]
            rendered = state.tokenizer.apply_chat_template(all_convs, tokenize=False)
            chosen_texts.extend(rendered[:m])
            rejected_texts.extend(rendered[m:])
    else:
        prompts = slice_dict["prompt"] if state.has_prompt else None
        chosens = slice_dict["chosen"]
        rejecteds = slice_dict["rejected"]
        for idx in range(n_rows):
            kw = _extract_reward_template_kwargs(slice_dict, idx, has_tools=state.has_tools, has_ctk=state.has_ctk)
            c_msgs = (prompts[idx] + chosens[idx]) if prompts is not None else chosens[idx]
            r_msgs = (prompts[idx] + rejecteds[idx]) if prompts is not None else rejecteds[idx]
            chosen_texts.append(state.tokenizer.apply_chat_template(c_msgs, tokenize=False, **kw))
            rejected_texts.append(state.tokenizer.apply_chat_template(r_msgs, tokenize=False, **kw))

    return pa.array(chosen_texts, type=pa.large_string()), pa.array(rejected_texts, type=pa.large_string())


def _reward_fork_render_worker_main(worker_id: int, out_path: str, result_queue: Any) -> None:
    try:
        state = _reward_fork_render_state
        assert state is not None
        start = (state.total_rows * worker_id) // state.num_workers
        end = (state.total_rows * (worker_id + 1)) // state.num_workers
        c_arr, r_arr = _render_text_reward_slice(state, start, end)
        tbl = pa.table({"c": c_arr, "r": r_arr})
        with pa.OSFile(out_path, "wb") as sink, pa.ipc.new_file(sink, tbl.schema) as writer:
            writer.write_table(tbl)
        result_queue.put((worker_id, out_path, None, None))
    except BaseException as exc:
        err_exc = exc if isinstance(exc, (ValueError, TypeError)) else None
        result_queue.put((worker_id, None, err_exc, traceback.format_exc()))


def _render_text_reward_columns(
    split_ds: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    *,
    conversational: bool,
    has_prompt: bool,
    has_tools: bool,
    has_ctk: bool,
    num_proc: int,
) -> tuple[pa.ChunkedArray, pa.ChunkedArray]:
    global _reward_fork_render_state
    total_rows = len(split_ds)
    use_batched = False
    probe_convs: list[Any] | None = None
    probe_renders: list[str] | None = None
    if conversational and not has_tools and not has_ctk and total_rows > 0:
        row0 = split_ds[0]
        probe_c = (row0["prompt"] + row0["chosen"]) if has_prompt else row0["chosen"]
        probe_r = (row0["prompt"] + row0["rejected"]) if has_prompt else row0["rejected"]
        try:
            out = tokenizer.apply_chat_template([probe_c, probe_r], tokenize=False)
            if isinstance(out, list) and len(out) == 2 and all(isinstance(s, str) for s in out):
                use_batched = True
                probe_convs = [probe_c, probe_r]
                probe_renders = out
        except Exception:
            use_batched = False

    n_workers = min(num_proc, max(1, total_rows // _PREF_RENDER_BATCH_SIZE))
    state = _TextRewardRenderState(
        dataset=split_ds,
        tokenizer=tokenizer,
        conversational=conversational,
        has_prompt=has_prompt,
        has_tools=has_tools,
        has_ctk=has_ctk,
        use_batched_template=use_batched,
        eos_token=getattr(tokenizer, "eos_token", None),
        total_rows=total_rows,
        num_workers=n_workers,
    )

    if not (conversational and _can_fork_pref_render(n_workers, total_rows, tokenizer)):
        if conversational:
            sub_workers = min(num_proc, max(1, total_rows // _PREF_SUBPROCESS_ROWS_PER_WORKER))
            if (
                sub_workers > 1
                and total_rows >= _PREF_MIN_SUBPROCESS_ROWS
                and use_batched
                and probe_convs is not None
                and probe_renders is not None
            ):
                spec = extract_jinja_render_spec(
                    tokenizer,
                    sample_conversations=probe_convs,
                    expected_renders=probe_renders,
                    static_kwargs={},
                )
                needed = ["prompt", "chosen", "rejected"] if has_prompt else ["chosen", "rejected"]
                slim_table = extract_slim_arrow_table(split_ds.select_columns(needed)) if spec is not None else None
                if spec is not None and slim_table is not None:
                    template_str, special_tokens = spec
                    worker_tables = run_jinja_render_subprocesses(
                        slim_table,
                        {
                            "mode": "reward",
                            "template_str": template_str,
                            "special_tokens": special_tokens,
                            "has_prompt": has_prompt,
                        },
                        num_workers=sub_workers,
                        scratch_dir=get_scratch_cache_dir(),
                    )
                    c_chunks = [c for tbl in worker_tables for c in tbl.column("c").chunks]
                    r_chunks = [c for tbl in worker_tables for c in tbl.column("r").chunks]
                    return (
                        pa.chunked_array(c_chunks, type=pa.large_string()),
                        pa.chunked_array(r_chunks, type=pa.large_string()),
                    )
        c_arr, r_arr = _render_text_reward_slice(state, 0, total_rows)
        return pa.chunked_array([c_arr]), pa.chunked_array([r_arr])

    with tempfile.TemporaryDirectory(prefix="halo_reward_render_", dir=get_scratch_cache_dir()) as tmp_dir:
        ctx = multiprocessing.get_context("fork")
        result_queue = ctx.Queue()
        processes: list[tuple[int, Any]] = []
        _reward_fork_render_state = state
        try:
            for worker_id in range(n_workers):
                out_path = os.path.join(tmp_dir, f"w{worker_id}.arrow")
                proc = ctx.Process(target=_reward_fork_render_worker_main, args=(worker_id, out_path, result_queue))
                proc.start()
                processes.append((worker_id, proc))

            paths: list[str | None] = [None] * n_workers
            received = 0
            while received < n_workers:
                try:
                    wid, path, err_exc, err_tb = result_queue.get(timeout=_PREF_WORKER_POLL_SECONDS)
                except queue.Empty:
                    dead = [wid for wid, proc in processes if paths[wid] is None and not proc.is_alive()]
                    if dead:
                        raise RuntimeError(
                            f"Reward render worker(s) {dead} exited before reporting results."
                        ) from None
                    continue
                if err_tb is not None:
                    if err_exc is not None:
                        raise err_exc
                    raise RuntimeError(f"Reward render worker {wid} failed:\n{err_tb}")
                paths[wid] = path
                received += 1

            for _wid, proc in processes:
                proc.join()
                if proc.exitcode != 0:
                    raise RuntimeError(f"Reward render worker exited with code {proc.exitcode}.")
        except BaseException:
            for _wid, proc in processes:
                if proc.is_alive():
                    proc.terminate()
            for _wid, proc in processes:
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
            raise
        finally:
            _reward_fork_render_state = None
            result_queue.cancel_join_thread()
            result_queue.close()

        c_chunks = []
        r_chunks = []
        for path in paths:
            assert path is not None
            try:
                with pa.OSFile(path, "rb") as src, pa.ipc.open_file(src) as reader:
                    tbl = reader.read_all()
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(path)
            if tbl.num_rows > 0:
                c_chunks.extend(tbl.column("c").chunks)
                r_chunks.extend(tbl.column("r").chunks)

        if not c_chunks:
            empty = pa.chunked_array([], type=pa.large_string())
            return empty, empty
        return pa.chunked_array(c_chunks), pa.chunked_array(r_chunks)


def _is_reward_message_list(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and isinstance(value[0], Mapping)
        and "role" in value[0]
        and "content" in value[0]
    )


def _has_tokenization_template_kwargs(dataset: Dataset) -> bool:
    ctk_type = dataset.data.column("chat_template_kwargs").type
    if pa.types.is_struct(ctk_type):
        return any(field.name in _TOKENIZATION_TEMPLATE_KWARGS for field in ctk_type)
    return not pa.types.is_null(ctk_type)


def _probe_text_reward_mode(
    dataset: Dataset, tokenizer: PreTrainedTokenizerBase
) -> tuple[bool, bool, bool, bool, bool] | None:
    """Validate text reward row schema and tokenization parity against TRL's ``_tokenize``.

    Returns ``(conversational, prepend_bos, has_prompt, has_tools, has_ctk)`` if safe, else ``None``.
    """
    cols = set(dataset.column_names or ())
    if not (cols >= _VLM_RAW_PAIR_COLUMNS):
        return None
    if cols >= _TEXT_REWARD_PROCESSED_COLUMNS or cols >= _TEXT_REWARD_LEGACY_COLUMNS:
        return None
    has_prompt = "prompt" in cols
    has_tools = "tools" in cols
    has_ctk = "chat_template_kwargs" in cols
    if has_ctk and _has_tokenization_template_kwargs(dataset):
        return None
    if len(dataset) == 0:
        return True, False, has_prompt, has_tools, has_ctk

    row0 = dataset[0]
    c0, r0 = row0["chosen"], row0["rejected"]
    p0 = row0.get("prompt") if has_prompt else None
    is_conv = (
        _is_reward_message_list(c0)
        and _is_reward_message_list(r0)
        and (not has_prompt or (isinstance(p0, list) and (not p0 or _is_reward_message_list(p0))))
    )
    is_plain = isinstance(c0, str) and isinstance(r0, str) and (not has_prompt or isinstance(p0, str))
    if not (is_conv or is_plain):
        return None
    if is_plain and getattr(tokenizer, "eos_token", None) is None:
        return None

    try:
        if is_conv:
            kw0 = _extract_reward_template_kwargs(
                {k: [row0[k]] for k in row0}, 0, has_tools=has_tools, has_ctk=has_ctk
            )
            full_c0 = (p0 + c0) if has_prompt else c0
            full_r0 = (p0 + r0) if has_prompt else r0
            ref_c = tokenizer.apply_chat_template(full_c0, tokenize=True, return_dict=True, **kw0)["input_ids"]
            ref_r = tokenizer.apply_chat_template(full_r0, tokenize=True, return_dict=True, **kw0)["input_ids"]
            str_c = tokenizer.apply_chat_template(full_c0, tokenize=False, **kw0)
            str_r = tokenizer.apply_chat_template(full_r0, tokenize=False, **kw0)
            got_c = tokenizer(str_c, add_special_tokens=False)["input_ids"]
            got_r = tokenizer(str_r, add_special_tokens=False)["input_ids"]
            if got_c != ref_c or got_r != ref_r:
                return None
            return True, False, has_prompt, has_tools, has_ctk

        eos = tokenizer.eos_token
        full_c0 = c0 if c0.endswith(eos) else (c0 + eos)
        full_r0 = r0 if r0.endswith(eos) else (r0 + eos)
        if has_prompt:
            full_c0 = p0 + full_c0
            full_r0 = p0 + full_r0
        # Probe both row 0 and synthetic plain/BOS-prefixed strings so BOS-deduplicating tokenizers fall back.
        bos_tok = getattr(tokenizer, "bos_token", None)
        bos_id = tokenizer.bos_token_id
        probes = [full_c0, full_r0, f"hello{eos}"]
        if isinstance(bos_tok, str) and bos_tok:
            probes.append(f"{bos_tok}hello{eos}")
        refs = [tokenizer(text=txt)["input_ids"] for txt in probes]
        raws = [tokenizer(txt, add_special_tokens=False)["input_ids"] for txt in probes]
        if all(raw == ref for raw, ref in zip(raws, refs, strict=True)):
            return False, False, has_prompt, False, False
        if bos_id is not None and all([int(bos_id), *raw] == ref for raw, ref in zip(raws, refs, strict=True)):
            return False, True, has_prompt, False, False
        return None
    except Exception:
        return None


def _pretokenize_text_reward_to_table(
    split_ds: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    *,
    conversational: bool,
    prepend_bos: bool,
    has_prompt: bool,
    has_tools: bool,
    has_ctk: bool,
    max_length: int | None,
    num_proc: int,
) -> tuple[pa.Table, Features]:
    has_margin = MARGIN_COLUMN in (split_ds.column_names or ())
    out_features_dict: dict[str, Any] = {
        "chosen_ids": Sequence(Value("int32")),
        "rejected_ids": Sequence(Value("int32")),
    }
    if has_margin:
        out_features_dict[MARGIN_COLUMN] = (
            split_ds.features[MARGIN_COLUMN]
            if split_ds.features is not None and MARGIN_COLUMN in split_ds.features
            else Features.from_arrow_schema(split_ds.data.schema)[MARGIN_COLUMN]
        )
    out_features = Features(out_features_dict)

    total_rows = len(split_ds)
    if total_rows == 0:
        empty = pa.array([], type=_PREF_IDS_TYPE)
        arrays: list[pa.Array | pa.ChunkedArray] = [empty, empty]
        names = ["chosen_ids", "rejected_ids"]
        if has_margin:
            arrays.append(pa.array([], type=split_ds.data.column(MARGIN_COLUMN).type))
            names.append(MARGIN_COLUMN)
        return pa.Table.from_arrays(arrays, names=names), out_features

    c_str_col, r_str_col = _render_text_reward_columns(
        split_ds,
        tokenizer,
        conversational=conversational,
        has_prompt=has_prompt,
        has_tools=has_tools,
        has_ctk=has_ctk,
        num_proc=num_proc,
    )

    backend = find_fast_backend_tokenizer(tokenizer)
    native_encoder = build_native_bpe_encoder(
        backend, tokenizer_file=find_tokenizer_json_path(tokenizer), num_threads=num_proc
    )
    bos_arr = np.array([int(tokenizer.bos_token_id)], dtype=np.int32) if prepend_bos else None
    length_cap = max_length if (max_length is not None and max_length >= 0) else None

    c_chunks_out: list[pa.ListArray] = []
    r_chunks_out: list[pa.ListArray] = []
    kept_indices: list[int] = []

    try:
        for start in range(0, total_rows, _PREF_TOKENIZE_SLICE_ROWS):
            length = min(_PREF_TOKENIZE_SLICE_ROWS, total_rows - start)
            c_slice = c_str_col.slice(start, length)
            r_slice = r_str_col.slice(start, length)
            combined = pa.chunked_array([*c_slice.chunks, *r_slice.chunks])
            enc_ids, enc_offs = _encode_strings_no_specials(
                combined, tokenizer, backend, native_encoder, num_proc=num_proc
            )

            c_out_list: list[np.ndarray] = []
            r_out_list: list[np.ndarray] = []
            for j in range(length):
                c_arr = enc_ids[enc_offs[j] : enc_offs[j + 1]]
                r_arr = enc_ids[enc_offs[length + j] : enc_offs[length + j + 1]]
                if bos_arr is not None:
                    c_arr = np.concatenate((bos_arr, c_arr))
                    r_arr = np.concatenate((bos_arr, r_arr))
                if length_cap is not None and (len(c_arr) > length_cap or len(r_arr) > length_cap):
                    continue
                c_out_list.append(c_arr)
                r_out_list.append(r_arr)
                if length_cap is not None:
                    kept_indices.append(start + j)

            if c_out_list:
                c_chunks_out.append(_pack_id_chunks(c_out_list))
                r_chunks_out.append(_pack_id_chunks(r_out_list))
    finally:
        if native_encoder is not None:
            native_encoder.close()

    if c_chunks_out:
        c_col = pa.chunked_array(c_chunks_out)
        r_col = pa.chunked_array(r_chunks_out)
    else:
        empty = pa.chunked_array([], type=_PREF_IDS_TYPE)
        c_col, r_col = empty, empty

    out_arrays: list[pa.Array | pa.ChunkedArray] = [c_col, r_col]
    out_names = ["chosen_ids", "rejected_ids"]
    if has_margin:
        src_idx_np = (
            split_ds._indices.column(0).combine_chunks().to_numpy(zero_copy_only=False)
            if split_ds._indices is not None
            else None
        )
        if length_cap is not None and len(kept_indices) < total_rows:
            kept_np = np.asarray(kept_indices, dtype=np.int64)
            take_idx = pa.array(src_idx_np[kept_np] if src_idx_np is not None else kept_np)
        elif src_idx_np is not None:
            take_idx = pa.array(src_idx_np)
        else:
            take_idx = None
        margin_col = split_ds.data.column(MARGIN_COLUMN)
        out_arrays.append(margin_col.take(take_idx) if take_idx is not None else margin_col)
        out_names.append(MARGIN_COLUMN)

    return pa.Table.from_arrays(out_arrays, names=out_names), out_features


def _pretokenize_text_reward_cached(
    split_ds: Dataset,
    split_name: str,
    tokenizer: PreTrainedTokenizerBase,
    *,
    conversational: bool,
    prepend_bos: bool,
    has_prompt: bool,
    has_tools: bool,
    has_ctk: bool,
    max_length: int | None,
    num_proc: int,
    cache_file_path: str | None,
    cache_key_name: str,
    load_from_cache_file: bool,
) -> Dataset:
    caching = datasets.is_caching_enabled()
    if caching and load_from_cache_file and cache_file_path and os.path.isfile(cache_file_path):
        return Dataset.from_file(cache_file_path, split=split_ds.split)

    table, out_features = _pretokenize_text_reward_to_table(
        split_ds,
        tokenizer,
        conversational=conversational,
        prepend_bos=prepend_bos,
        has_prompt=has_prompt,
        has_tools=has_tools,
        has_ctk=has_ctk,
        max_length=max_length,
        num_proc=num_proc,
    )
    if caching and cache_file_path:
        tmp_path = f"{cache_file_path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            with ArrowWriter(path=tmp_path, features=out_features) as writer:
                writer.write_table(table)
                writer.finalize()
            os.replace(tmp_path, cache_file_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise
        return Dataset.from_file(cache_file_path, split=split_ds.split)
    fingerprint = hashlib.md5(f"{cache_key_name}:{split_name}".encode()).hexdigest()
    return Dataset(
        InMemoryTable(table),
        info=DatasetInfo(features=out_features),
        split=split_ds.split,
        fingerprint=fingerprint,
    )


def prepare_text_reward_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_length: int | None = None,
    num_proc: int | None = DATASET_NUM_PROC,
    split_name: str = "train",
) -> Dataset:
    """COLLECTIVE: Pre-tokenize a text reward split into ``chosen_ids``/``rejected_ids`` (+ optional ``margin``)
    via COW-fork Jinja rendering and C99 BPE so TRL's ``RewardTrainer._prepare_dataset`` skips per-row maps."""
    local_probe = (
        _probe_text_reward_mode(dataset, tokenizer)
        if (
            isinstance(dataset, Dataset)
            and dataset._format_type is None
            and isinstance(tokenizer, PreTrainedTokenizerBase)
        )
        else None
    )
    if not rank_consensus(local_probe is not None).all_ok:
        return dataset
    if not rank_consensus(len(dataset) > 0).any_ok:
        return dataset
    assert local_probe is not None
    conversational, prepend_bos, has_prompt, has_tools, has_ctk = local_probe

    desc = f"Rendering and tokenizing {split_name} text reward dataset"
    cache_key_extras = {
        "conversational": conversational,
        "prepend_bos": prepend_bos,
        "has_prompt": has_prompt,
        "has_tools": has_tools,
        "has_ctk": has_ctk,
        "max_length": max_length,
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "eos_token": getattr(tokenizer, "eos_token", None),
    }
    cache_file_name = map_cache_file_name(
        "fast_text_reward",
        _pretokenize_text_reward_cached,
        dataset,
        desc,
        {"fn_kwargs": {"tokenizer": tokenizer}},
        cache_key_extras=cache_key_extras,
    )

    def run_fast(**operation_kwargs) -> Dataset:
        cache_path = operation_kwargs.get("cache_file_name")
        workers = operation_kwargs.get("num_proc") or 1
        load_cache = bool(operation_kwargs.get("load_from_cache_file", True))
        return _pretokenize_text_reward_cached(
            dataset,
            split_name,
            tokenizer,
            conversational=conversational,
            prepend_bos=prepend_bos,
            has_prompt=has_prompt,
            has_tools=has_tools,
            has_ctk=has_ctk,
            max_length=max_length,
            num_proc=workers,
            cache_file_path=cache_path,
            cache_key_name=cache_file_name,
            load_from_cache_file=load_cache,
        )

    return coordinated_dataset_operation(
        run_fast,
        dataset=dataset,
        operation_name=desc,
        num_proc=num_proc,
        cache_file_name=cache_file_name,
    )


def prepare_preference_datasets(
    train_dataset,
    eval_dataset,
    tokenizer: PreTrainedTokenizer,
    num_proc: int = DATASET_NUM_PROC,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    pretokenize: PreferencePretokenizeConfig | None = None,
):
    if pretokenize is not None:
        local_fast = (
            coordinated_map is _DEFAULT_COORDINATED_MAP
            and isinstance(train_dataset, Dataset)
            and train_dataset._format_type is None
            and (eval_dataset is None or (isinstance(eval_dataset, Dataset) and eval_dataset._format_type is None))
        )
        if rank_consensus(local_fast).all_ok:
            train_dataset = _pretokenize_preference_split_coordinated(
                train_dataset,
                "train",
                tokenizer,
                pretokenize,
                num_proc=num_proc,
                tools_field=tools_field,
                reasoning_effort_field=reasoning_effort_field,
            )
            if eval_dataset is not None:
                eval_dataset = _pretokenize_preference_split_coordinated(
                    eval_dataset,
                    "eval",
                    tokenizer,
                    pretokenize,
                    num_proc=num_proc,
                    tools_field=tools_field,
                    reasoning_effort_field=reasoning_effort_field,
                )
            return train_dataset, eval_dataset

    process_fn = partial(
        render_preference_batch,
        tokenizer=tokenizer,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )
    train_dataset = coordinated_map(
        train_dataset, process_fn, desc="Applying chat template to train dataset", num_proc=num_proc, batched=True
    )
    if eval_dataset is not None:
        eval_dataset = coordinated_map(
            eval_dataset, process_fn, desc="Applying chat template to eval dataset", num_proc=num_proc, batched=True
        )
    return train_dataset, eval_dataset


def _normalized_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """The pair's replies as continuations and its prompt tokenized for generation. Normalized first: the raw test split
    still carries hub shapes :func:`prepare_generative_row` cannot template."""
    # On a copy: a key set on the map's own row is written as a column, and ``datasets`` would type the ``prompt``
    # messages from each worker's first rows.
    pair = normalize_preference_row(dict(row))
    tokenized = prepare_generative_row(
        pair,
        tokenizer=tokenizer,
        max_length=max_length,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )
    return {"chosen": pair["chosen"], "rejected": pair["rejected"], **tokenized}


def _normalized_generative_batch(batch, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """Batched equivalent of :func:`_normalized_generative_row`."""
    n_rows = len(batch["chosen"])
    if n_rows == 0:
        return {"chosen": [], "rejected": [], "input_ids": [], "attention_mask": []}
    batch_keys = tuple(batch.keys())
    norm_rows = [normalize_preference_row({k: batch[k][idx] for k in batch_keys}) for idx in range(n_rows)]
    norm_keys = tuple(dict.fromkeys((*batch_keys, "prompt")))
    norm_batch = {k: [row.get(k) for row in norm_rows] for k in norm_keys}
    tokenized = prepare_generative_batch(
        norm_batch,
        tokenizer=tokenizer,
        max_length=max_length,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )
    return {"chosen": norm_batch["chosen"], "rejected": norm_batch["rejected"], **tokenized}


def prepare_generative_dataset(
    dataset,
    tokenizer: PreTrainedTokenizer,
    max_prompt_length: int,
    num_proc: int = DATASET_NUM_PROC,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
):
    return coordinated_map(
        dataset,
        partial(
            _normalized_generative_batch,
            tokenizer=tokenizer,
            max_length=max_prompt_length,
            tools_field=tools_field,
            reasoning_effort_field=reasoning_effort_field,
        ),
        num_proc=num_proc,
        batched=True,
        desc="Preparing dataset for generation",
    )


def _map_across_ranks(
    dataset: Dataset, local: bool, split_name: str, work: str, run_map: Callable[[], Dataset]
) -> Dataset:
    """COLLECTIVE: ``run_map()`` where this rank's split has ``work``; ``dataset`` rewritten unchanged, in step with
    the maps of the ranks that have, where only other ranks' splits do; else ``dataset`` as it is. A pre-sharded corpus
    holds ``work`` on some ranks' shards only, and the map is a collective."""
    if not agree_probe_across_ranks(local, f"the {split_name} pairs", work):
        return dataset
    if local:
        return run_map()
    return retype_columns(
        dataset, {}, f"Rewriting the {split_name} split unchanged, in step with the ranks with {work}"
    )


def retype_reward_replies(dataset: Dataset | IterableDataset, split_name: str) -> Dataset | IterableDataset:
    """COLLECTIVE: ``dataset`` with each reply column ``List(Json)`` where the prompt's messages do not fit its type
    and JSON text holds its values exactly, across ranks as :func:`_map_across_ranks` maps; an iterable split as it is.
    A split TRL has prepared, holding ``chosen_ids`` and ``rejected_ids``, retypes nothing. TRL's reward tokenize map
    writes prompt plus reply into the reply column, which ``datasets`` types as the reply's feature where every value
    fits it, else from each worker's rows."""
    if not isinstance(dataset, Dataset):
        return dataset
    features, targets = dataset.features, {}
    prompt = features.get("prompt")
    if not {"chosen_ids", "rejected_ids"} <= set(dataset.column_names):
        for side in _REPLY_SIDES:
            reply = features.get(side)
            lists = isinstance(prompt, (List, LargeList)) and isinstance(reply, (List, LargeList))
            if lists and not is_castable_to(prompt, reply) and is_json_exact(reply):
                targets[side] = List(Json())
    return _map_across_ranks(
        dataset,
        bool(targets),
        split_name,
        "reply columns to retype",
        lambda: retype_columns(
            dataset, targets, f"Typing {list(targets)} of the {split_name} pairs to hold their prompts"
        ),
    )


def _extracted_pair(chosen: Any, rejected: Any) -> dict[str, Any]:
    """TRL's ``extract_prompt`` of one pair: the start both replies share as ``prompt``. Raises on a message pair that
    shares no leading message, whose empty prompt TRL's preparation fails on with no word of the cause."""
    pair = extract_prompt({"chosen": chosen, "rejected": rejected})
    if pair["prompt"] == []:
        raise ValueError(
            "A chosen/rejected pair with no prompt column shares no leading message, so TRL's extract_prompt leaves "
            "it an empty prompt, which TRL's preparation cannot tokenize. extract_prompt compares whole messages, and "
            "replies stored under types whose keys differ share none: each message read under the wider type carries "
            "the keys the other lacks, as None. Store a prompt column, or both replies with the same keys."
        )
    return pair


def extract_preference_prompts(
    dataset: Dataset | IterableDataset, split_name: str, num_proc: int | None
) -> Dataset | IterableDataset:
    """COLLECTIVE: ``dataset``'s message pairs with no prompt column split as TRL's ``extract_prompt`` splits them, the
    messages both replies start with written to ``prompt`` at ``chosen``'s type, which holds every one of them:
    ``datasets`` would type a column a map writes from each worker's rows. Any other split as
    :func:`_map_across_ranks` leaves it, an iterable one as it is. Raises where a pair shares no leading message."""
    if not isinstance(dataset, Dataset):
        return dataset
    features = dataset.features
    pairs = "prompt" not in features and all(
        isinstance(features.get(side), (List, LargeList)) for side in _REPLY_SIDES
    )
    return _map_across_ranks(
        dataset,
        pairs,
        split_name,
        "prompts to extract",
        lambda: coordinated_map(
            keyed_by_fingerprint(dataset),
            _extracted_pair,
            desc=f"Extracting the {split_name} preference prompts",
            num_proc=num_proc,
            input_columns=list(_REPLY_SIDES),
            features=Features({**features, "prompt": features["chosen"]}),
        ),
    )


def _unpaired_rows(batch: dict[str, list]) -> dict[str, list]:
    """TRL's KTO preparation of a batch of pairs: where the rows carry no prompt, the start chosen and rejected share
    becomes it (:func:`_extracted_pair`); then the batch's desirable rows followed by its undesirable ones."""
    if "prompt" not in batch:
        pairs = [_extracted_pair(*sides) for sides in zip(batch["chosen"], batch["rejected"], strict=True)]
        batch = {**batch, **{key: [pair[key] for pair in pairs] for key in ("chosen", "rejected", "prompt")}}
    return _unpair_row(batch)


def _find_completion_feature(chosen: Any, rejected: Any) -> Any | None:
    """The one feature a ``completion`` column holds both replies under exactly, or None: the one
    :func:`find_agreed_feature` finds, ``large_string`` for text beside ``large_string`` text, else ``List(Json)`` for
    message lists of two types that JSON text holds exactly."""
    agreed = find_agreed_feature([chosen, rejected])
    if agreed is not None:
        return agreed
    if all(isinstance(side, Value) and side.dtype in ("string", "large_string") for side in (chosen, rejected)):
        return Value("large_string")
    lists = all(isinstance(side, (List, LargeList)) for side in (chosen, rejected))
    if lists and is_json_exact(chosen) and is_json_exact(rejected):
        return List(Json())
    return None


def _holds_reply_pairs(dataset: Dataset) -> bool:
    return set(_REPLY_SIDES) <= set(dataset.column_names)


def reject_unpairable_replies(dataset: Dataset, split_name: str) -> None:
    """COLLECTIVE: raises on every rank where a rank's ``chosen``/``rejected`` replies have no type one completion
    column holds both under exactly (:func:`_find_completion_feature`)."""
    reason = None
    if _holds_reply_pairs(dataset):
        chosen, rejected = (dataset.features[side] for side in _REPLY_SIDES)
        if _find_completion_feature(chosen, rejected) is None:
            reason = (
                f"KTO unpairs each chosen/rejected pair into one completion column, and no type holds both replies "
                f"exactly: chosen is {chosen} and rejected is {rejected}. Message lists of two types are written as "
                "JSON text, which would change a float, bytes or date field they hold, and replies that are not both "
                "message lists must both be text or share one type. Store both replies under one type, or that field "
                "as text."
            )
    reject_across_ranks(reason, f"Unpairing the {split_name} preference pairs for KTO", ValueError)


def _unpaired_split(dataset: Dataset, split_name: str, num_proc: int | None) -> Dataset:
    """COLLECTIVE: the map of :func:`unpair_preference_split` over a split holding pairs."""
    chosen, rejected = (dataset.features[side] for side in _REPLY_SIDES)
    extras = {name: feature for name, feature in dataset.features.items() if name not in ("prompt", *_REPLY_SIDES)}
    prompt = dataset.features.get("prompt", chosen)
    completion = _find_completion_feature(chosen, rejected)
    features = Features({"prompt": prompt, "completion": completion, "label": Value("bool"), **extras})
    return coordinated_map(
        keyed_by_fingerprint(dataset),
        _unpaired_rows,
        desc=f"Unpairing the {split_name} preference pairs for KTO",
        num_proc=num_proc,
        cache_key_extras={"num_proc": num_proc},
        batched=True,
        remove_columns=dataset.column_names,
        features=features,
    )


def unpair_preference_split(
    dataset: Dataset | IterableDataset, split_name: str, num_proc: int | None
) -> Dataset | IterableDataset:
    """COLLECTIVE: ``dataset``'s chosen/rejected pairs as TRL's KTO preparation unpairs them, the prompt at the prompt
    column's feature (chosen's where it is extracted) and the completion at :func:`_find_completion_feature`'s; any
    other split as :func:`_map_across_ranks` leaves it, an iterable one as it is. Raises as
    :func:`reject_unpairable_replies` does, or where a message pair with no prompt column shares no leading message.
    Each worker unpairs its shard batch by batch, so the order, whose neighboring rows the KL completions pair, is TRL's
    at the worker count this rank maps with: ``num_proc``, or its ``1/LOCAL_WORLD_SIZE`` share on a pre-sharded
    corpus's rank other than the load rank."""
    if not isinstance(dataset, Dataset):
        return dataset
    reject_unpairable_replies(dataset, split_name)
    return _map_across_ranks(
        dataset,
        _holds_reply_pairs(dataset),
        split_name,
        "pairs to unpair",
        lambda: _unpaired_split(dataset, split_name, num_proc),
    )
