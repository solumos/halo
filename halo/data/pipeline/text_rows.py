"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    close_final_assistant_turn,
    render_chat_template,
    render_conversation,
    resolve_template_conversation,
    tokenize_rendered,
    tokenize_rendered_batch,
    tokenize_training_conversation,
    warn_if_reply_misses_generation_prompt,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    fold_system_into_conversation,
    reject_image_content,
    resolve_json_value,
    resolve_row_tools,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.token_alignment import ALIGNED_ROW_COLUMNS, tokenize_aligned_training_conversation
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    encoded, _ = tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return encoded


def tokenize_aligned_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    teacher_tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
) -> dict[str, list[int] | np.ndarray]:
    """:func:`tokenize_training_row` plus the teacher's tokens of the same text and the groups aligning the two
    (:func:`~halo.data.token_alignment.tokenize_aligned_training_conversation`), as int32 arrays: ``datasets`` stores
    ``input_ids`` as int32 by its name alone and would store these as int64."""
    tokenized = tokenize_aligned_training_conversation(
        tokenizer,
        teacher_tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return tokenized | {name: np.asarray(tokenized[name], dtype=np.int32) for name in ALIGNED_ROW_COLUMNS}


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def prepare_generative_batch(
    batch: dict[str, list], tokenizer, max_length, tools_field=None, reasoning_effort_field=None
) -> dict[str, list]:
    """Batched equivalent of :func:`prepare_generative_row`, rendering and tokenizing generation prompts in batch
    without cross-row padding (single-row ``padding=True`` adds zero pad tokens)."""
    prompts = batch["prompt"]
    n_rows = len(prompts)
    if n_rows == 0:
        return {}
    for prompt in prompts:
        reject_image_content(prompt, "prompt field 'prompt'")

    rendered: list[str] | None = None
    template_kwargs_list: list[dict[str, Any]] | None = None
    if tools_field or reasoning_effort_field:
        batch_keys = tuple(batch.keys())
        template_kwargs_list = [
            chat_template_kwargs(
                {k: batch[k][idx] for k in batch_keys},
                interleaved_thinking=False,
                tools_field=tools_field,
                reasoning_effort_field=reasoning_effort_field,
            )
            for idx in range(n_rows)
        ]
    if template_kwargs_list is None or all(not kw for kw in template_kwargs_list):
        resolved = [resolve_template_conversation(tokenizer, p, with_tools=False) for p in prompts]
        try:
            out = tokenizer.apply_chat_template(resolved, tokenize=False, add_generation_prompt=True)
            if isinstance(out, list) and len(out) == n_rows and all(isinstance(t, str) for t in out):
                rendered = out
        except Exception:
            rendered = None
    if rendered is None:
        kwargs_iter = template_kwargs_list if template_kwargs_list is not None else [{}] * n_rows
        rendered = [
            render_chat_template(tokenizer, prompt, add_generation_prompt=True, **kw)
            for prompt, kw in zip(prompts, kwargs_iter, strict=True)
        ]

    bounded = is_bounded_length(max_length)
    encoded_batch = tokenize_rendered_batch(
        tokenizer,
        rendered,
        for_generation=True,
        truncation=bounded,
        padding=False,
        max_length=max_length if bounded else None,
    )
    return {key: [enc[key] for enc in encoded_batch] for key in encoded_batch[0]}


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
    teacher_tokenizer: PreTrainedTokenizer | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed. A
    ``teacher_tokenizer`` adds the teacher's tokens of each training row and their alignment
    (:func:`tokenize_aligned_training_row`), the row dropped when either side is over ``max_length``."""
    if not add_generation_prompt:
        warn_if_reply_misses_generation_prompt(tokenizer)
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    if teacher_tokenizer is not None:
        none_example.update({name: np.zeros(1, dtype=np.int32) for name in ALIGNED_ROW_COLUMNS})
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    if teacher_tokenizer is None:
        tokenize_row = functools.partial(
            tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs
        )
    else:
        tokenize_row = functools.partial(
            tokenize_aligned_training_row,
            tokenizer=tokenizer,
            teacher_tokenizer=teacher_tokenizer,
            eos_token_ids=eos_token_ids,
            **knobs,
        )

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if max(len(tokenized["input_ids"]), len(tokenized.get("teacher_input_ids", ()))) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _process_chat_batch(
    batch: dict[str, list],
    *,
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    eos_token_ids: frozenset[int],
    none_example: dict[str, Any],
    conversation_field: str,
    system_prompt: str | None,
    model_supports_system_role: bool,
    add_generation_prompt: bool,
    interleaved_thinking: bool,
    tools_field: str | None,
    reasoning_effort_field: str | None,
) -> dict[str, list]:
    raw_convs = batch[conversation_field]
    n_rows = len(raw_convs)
    if n_rows == 0:
        return {}
    batch_keys = tuple(batch.keys())
    orig_convs = [resolve_json_value(c) for c in raw_convs]
    render_convs = [c[:-1] if add_generation_prompt else c for c in orig_convs]
    conv_source = f"conversation_field '{conversation_field}'"
    folded_convs: list[Any] = []
    for conv in render_convs:
        reject_image_content(conv, conv_source)
        folded_convs.append(fold_system_into_conversation(conv, system_prompt, model_supports_system_role))

    rows: list[dict[str, Any]] | None = None
    with_tools_flags: list[bool] | None = None
    rendered: list[str] | None = None
    if tools_field is None and reasoning_effort_field is None:
        static_kw = chat_template_kwargs({}, interleaved_thinking, None, None)
        prepped = [resolve_template_conversation(tokenizer, c, with_tools=False) for c in folded_convs]
        try:
            out = tokenizer.apply_chat_template(
                prepped, tokenize=False, add_generation_prompt=add_generation_prompt, **static_kw
            )
            if isinstance(out, list) and len(out) == n_rows and all(isinstance(t, str) for t in out):
                rendered = out
        except Exception:
            rendered = None
        if rendered is None:
            rendered = [
                render_chat_template(tokenizer, c, add_generation_prompt=add_generation_prompt, **static_kw)
                for c in folded_convs
            ]
    else:
        rows = [{k: batch[k][idx] for k in batch_keys} for idx in range(n_rows)]
        with_tools_flags = [resolve_row_tools(row, tools_field) is not None for row in rows]
        rendered = [
            render_chat_template(
                tokenizer,
                conv,
                add_generation_prompt=add_generation_prompt,
                **chat_template_kwargs(row, interleaved_thinking, tools_field, reasoning_effort_field),
            )
            for conv, row in zip(folded_convs, rows, strict=True)
        ]

    encoded_batch = tokenize_rendered_batch(
        tokenizer, rendered, for_generation=add_generation_prompt, truncation=False, padding=False
    )
    out_rows: list[dict[str, Any]] = []
    for idx, encoded in enumerate(encoded_batch):
        if not add_generation_prompt:
            with_tools = False if with_tools_flags is None else with_tools_flags[idx]
            close_final_assistant_turn(encoded, orig_convs[idx], tokenizer, eos_token_ids, with_tools=with_tools)
        out_rows.append(none_example.copy() if len(encoded["input_ids"]) > max_length else encoded)
    return {key: [row[key] for row in out_rows] for key in out_rows[0]}


def build_chat_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, list]], dict[str, list]]:
    """Batched equivalent of :func:`build_chat_row_processor`, rendering and tokenizing conversations in bulk."""
    if not add_generation_prompt:
        warn_if_reply_misses_generation_prompt(tokenizer)
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    return functools.partial(
        _process_chat_batch,
        tokenizer=tokenizer,
        max_length=max_length,
        eos_token_ids=eos_token_ids,
        none_example=none_example,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row
