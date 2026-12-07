"""One prompt and its completions, rendered and tokenized the same way wherever a trainer stores them as text."""

from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import Any

import pyarrow as pa
from datasets import Dataset, DatasetInfo, List, Value
from datasets.table import InMemoryTable
from transformers import PreTrainedTokenizerBase

from halo.data.chat_render import (
    lacks_emitted_bos,
    render_chat_template,
    resolve_template_conversation,
    supports_wire_form_arguments,
)
from halo.data.conversation import reject_image_content
from halo.data.jinja_render_worker import (
    extract_jinja_render_spec,
    extract_slim_arrow_table,
    run_jinja_render_subprocesses,
)
from halo.data.preprocessed.text_tokenization import find_fast_backend_tokenizer, unpadded_untruncated
from halo.data.turn_markers import lacks_terminator
from halo.models.introspection.context_window import is_bounded_length

_MIN_OFFLINE_GRPO_SUBPROCESS_ROWS = 512
_MAX_OFFLINE_GRPO_SUBPROCESS_WORKERS = 16
_STRING_32BIT_SAFE_BYTES = 1_500_000_000


def strip_prompt_prefix(prompt_text: str, full_text: str, field: str) -> str:
    """Return ``full_text`` minus its ``prompt_text`` prefix, raising if the template broke the prefix invariant."""
    if not full_text.startswith(prompt_text):
        raise ValueError(
            f"Chat template broke the prefix invariant: template(prompt + {field}) does not start "
            "with template(prompt), so the completion cannot be split off. "
            f"prompt head: {prompt_text[:120]!r} / full head: {full_text[:120]!r}"
        )
    return full_text[len(prompt_text) :]


def render_prompt_completions(
    render: Callable[[list[dict[str, Any]]], str],
    prompt_messages: list[dict[str, Any]],
    completions: Iterable[tuple[str, list[dict[str, Any]]]],
) -> tuple[str, list[str]]:
    """``render(prompt_messages)``, and each completion as ``render(prompt + completion)`` minus that prefix. A
    completion never renders alone: strict templates (Qwen3.5) refuse assistant-only lists, and a BOS-emitting template
    would put a BOS mid-sequence."""
    prompt_text = render(prompt_messages)
    completion_texts = [
        strip_prompt_prefix(prompt_text, render(prompt_messages + messages), field) for field, messages in completions
    ]
    return prompt_text, completion_texts


def render_prompt_completions_batch(
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[list[dict[str, Any]]],
    completion_groups: Sequence[Sequence[tuple[str, list[dict[str, Any]]]]],
    *,
    template_kwargs_list: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[str], list[list[str]]]:
    """Batched equivalent of :func:`render_prompt_completions`, rendering all prompts and prompt+completion
    conversations in one ``apply_chat_template`` call when no per-row template kwargs are present."""
    n_rows = len(prompts)
    if len(completion_groups) != n_rows:
        raise ValueError(f"prompts ({n_rows}) and completion_groups ({len(completion_groups)}) must have equal length")
    if template_kwargs_list is not None and len(template_kwargs_list) != n_rows:
        raise ValueError(
            f"prompts ({n_rows}) and template_kwargs_list ({len(template_kwargs_list)}) must have equal length"
        )
    if n_rows == 0:
        return [], []
    if template_kwargs_list is None or all(not kw for kw in template_kwargs_list):
        all_convs: list[Any] = [resolve_template_conversation(tokenizer, p, with_tools=False) for p in prompts]
        for prompt_msgs, group in zip(prompts, completion_groups, strict=True):
            for _field, comp_msgs in group:
                all_convs.append(resolve_template_conversation(tokenizer, prompt_msgs + comp_msgs, with_tools=False))
        rendered: list[str] | None = None
        try:
            out = tokenizer.apply_chat_template(all_convs, tokenize=False, add_generation_prompt=False)
            if isinstance(out, list) and len(out) == len(all_convs) and all(isinstance(t, str) for t in out):
                rendered = out
        except Exception:
            rendered = None
        if rendered is not None:
            prompt_texts = rendered[:n_rows]
            completion_texts_batch: list[list[str]] = []
            cursor = n_rows
            for prompt_text, group in zip(prompt_texts, completion_groups, strict=True):
                row_comps: list[str] = []
                for field, _comp_msgs in group:
                    full_text = rendered[cursor]
                    cursor += 1
                    row_comps.append(strip_prompt_prefix(prompt_text, full_text, field))
                completion_texts_batch.append(row_comps)
            return prompt_texts, completion_texts_batch

    prompt_texts_fb: list[str] = []
    completion_texts_fb: list[list[str]] = []
    kwargs_iter = template_kwargs_list if template_kwargs_list is not None else [{}] * n_rows
    for prompt_msgs, group, kw in zip(prompts, completion_groups, kwargs_iter, strict=True):
        p_text, c_texts = render_prompt_completions(partial(render_chat_template, tokenizer, **kw), prompt_msgs, group)
        prompt_texts_fb.append(p_text)
        completion_texts_fb.append(c_texts)
    return prompt_texts_fb, completion_texts_fb


def resolve_offline_grpo_subprocess_spec(
    split_ds: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    *,
    num_workers: int,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> tuple[pa.Table, str, dict[str, Any], int] | None:
    """Validate that an offline GRPO split has plain Arrow features (no ``Json`` columns) and matches
    ``tokenizer.apply_chat_template`` bit-for-bit on a prompt + completion probe; returns
    ``(full_table, template_str, special_tokens, sub_workers)`` or ``None`` to fall back to ``coordinated_map``."""
    if tools_field or reasoning_effort_field or num_workers <= 1:
        return None
    n_rows = len(split_ds)
    if n_rows < _MIN_OFFLINE_GRPO_SUBPROCESS_ROWS:
        return None
    if "prompt" not in split_ds.column_names or "completions" not in split_ds.column_names:
        return None
    full_table = extract_slim_arrow_table(split_ds)
    if full_table is None:
        return None
    sub_workers = min(num_workers, _MAX_OFFLINE_GRPO_SUBPROCESS_WORKERS, max(1, n_rows // 128))
    if sub_workers <= 1:
        return None

    # Find a probe row with at least one completion so assistant-turn Jinja logic is verified before spawning workers.
    probe_row = None
    for row_idx in range(n_rows):
        cand = split_ds[row_idx]
        if cand["completions"]:
            probe_row = cand
            break
    if probe_row is None:
        return None
    p0 = probe_row["prompt"]
    c0_list = probe_row["completions"]
    reject_image_content(p0, "offline GRPO field 'prompt'")
    for comp in c0_list:
        reject_image_content(comp, "offline GRPO field 'completions'")
    probe_convs = [
        resolve_template_conversation(tokenizer, p0, with_tools=False),
        resolve_template_conversation(tokenizer, p0 + c0_list[0], with_tools=False),
    ]
    try:
        probe_renders = [
            render_chat_template(tokenizer, p0),
            render_chat_template(tokenizer, p0 + c0_list[0]),
        ]
    except Exception:
        return None
    spec = extract_jinja_render_spec(
        tokenizer,
        sample_conversations=probe_convs,
        expected_renders=probe_renders,
        static_kwargs={},
    )
    if spec is None:
        return None
    template_str, special_tokens = spec
    return full_table, template_str, special_tokens, sub_workers


def render_offline_grpo_split_from_spec(
    split_ds: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    spec: tuple[pa.Table, str, dict[str, Any], int],
    *,
    scratch_dir: str | None = None,
) -> Dataset:
    """Execute zero-torch Jinja subprocess rendering for an offline GRPO split validated by
    :func:`resolve_offline_grpo_subprocess_spec`."""
    full_table, template_str, special_tokens, sub_workers = spec
    slim_table = full_table.select(["prompt", "completions"])
    worker_tables = run_jinja_render_subprocesses(
        slim_table,
        {
            "mode": "offline_grpo",
            "template_str": template_str,
            "special_tokens": special_tokens,
            "wire_form_ok": supports_wire_form_arguments(tokenizer, with_tools=False),
        },
        num_workers=sub_workers,
        scratch_dir=scratch_dir,
    )
    prompt_col: pa.ChunkedArray = pa.chunked_array(
        [c for tbl in worker_tables for c in tbl.column("prompt").chunks], type=pa.large_string()
    )
    comp_col: pa.ChunkedArray = pa.chunked_array(
        [c for tbl in worker_tables for c in tbl.column("completions").chunks], type=pa.list_(pa.large_string())
    )
    if prompt_col.nbytes < _STRING_32BIT_SAFE_BYTES:
        prompt_col = prompt_col.cast(pa.string())
    if comp_col.nbytes < _STRING_32BIT_SAFE_BYTES:
        comp_col = comp_col.cast(pa.list_(pa.string()))

    p_idx = full_table.schema.get_field_index("prompt")
    c_idx = full_table.schema.get_field_index("completions")
    new_table = full_table.set_column(p_idx, "prompt", prompt_col).set_column(c_idx, "completions", comp_col)
    features = split_ds.features.copy()
    features["prompt"] = Value("string" if pa.types.is_string(prompt_col.type) else "large_string")
    features["completions"] = List(Value("string" if pa.types.is_string(comp_col.type.value_type) else "large_string"))
    return Dataset(InMemoryTable(new_table), info=DatasetInfo(features=features), split=split_ds.split)


def render_offline_grpo_split_fast(
    split_ds: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    *,
    num_workers: int,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    scratch_dir: str | None = None,
) -> Dataset | None:
    """Render an offline GRPO split's ``prompt`` and ``completions`` columns in zero-torch Jinja subprocesses when the
    template matches ``tokenizer.apply_chat_template`` bit-for-bit on a probe row; returns ``None`` to fall back."""
    spec = resolve_offline_grpo_subprocess_spec(
        split_ds,
        tokenizer,
        num_workers=num_workers,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )
    if spec is None:
        return None
    return render_offline_grpo_split_from_spec(split_ds, tokenizer, spec, scratch_dir=scratch_dir)


def _split_jointly(
    prompt: str, completions: Sequence[str], tokenizer: PreTrainedTokenizerBase
) -> tuple[list[int], int, list[list[int]]]:
    """Each ``prompt + completion`` tokenized whole and split at one prompt length, one token earlier when a token
    merged across the boundary, so a pair conditions on one prompt. Returns prompt ids, moved count, completion ids."""
    if completions and getattr(tokenizer, "is_fast", False):
        batched = tokenizer([prompt, *(prompt + text for text in completions)], add_special_tokens=False)["input_ids"]
        prompt_ids = batched[0]
        full_ids = batched[1:]
    else:
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = [tokenizer(prompt + text, add_special_tokens=False)["input_ids"] for text in completions]
    split = len(prompt_ids)
    if any(ids[:split] != prompt_ids for ids in full_ids):
        split -= 1  # a non-merging side still matches the prompt up to here
    return prompt_ids[:split], len(prompt_ids) - split, [ids[split:] for ids in full_ids]


def _close_completions(
    completion_ids: list[list[int]],
    tokenizer: PreTrainedTokenizerBase,
    eos_token_ids: frozenset[int],
    max_completion_length: int | None,
) -> list[list[int]]:
    """EOS closes a terminator-less completion before the cut: an EOS where the text went on would teach a stop."""
    eos = [tokenizer.eos_token_id]
    closed = [ids + eos if lacks_terminator(ids, tokenizer, eos_token_ids) else ids for ids in completion_ids]
    if not is_bounded_length(max_completion_length):
        return closed
    return [ids[:max_completion_length] for ids in closed]


def tokenize_prompt_completions(
    prompt: str,
    completions: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    truncation_mode: str,
    joint_boundary: bool,
    eos_token_ids: frozenset[int],
) -> tuple[list[int], list[list[int]]]:
    """Token ids under the two budgets (unset or non-positive = no cap). ``joint_boundary`` splits at one prompt
    length; otherwise each completion tokenizes alone, as a stored rollout was sampled. BOS goes where the
    post-processor would emit one, before the prompt is cut by ``truncation_mode``."""
    if joint_boundary:
        prompt_ids, _, completion_ids = _split_jointly(prompt, completions, tokenizer)
    else:
        # Tokenizer-side, so truncation_side holds, and only under a real cap: HF cuts `max_length=None` at its max.
        completion_cap = max_completion_length if is_bounded_length(max_completion_length) else None
        right_trunc = getattr(tokenizer, "truncation_side", "right") == "right"
        backend = find_fast_backend_tokenizer(tokenizer) if (completion_cap is None or right_trunc) else None
        if backend is not None and completions:
            encode_batch = getattr(backend, "encode_batch_fast", backend.encode_batch)
            with unpadded_untruncated(backend):
                encoded = encode_batch([prompt, *completions], add_special_tokens=False)
            prompt_ids = encoded[0].ids
            if completion_cap is None:
                completion_ids = [enc.ids for enc in encoded[1:]]
            else:
                completion_ids = [enc.ids[:completion_cap] for enc in encoded[1:]]
        elif completion_cap is None and completions and getattr(tokenizer, "is_fast", False):
            encoded = tokenizer([prompt, *completions], add_special_tokens=False)["input_ids"]
            prompt_ids, completion_ids = encoded[0], encoded[1:]
        else:
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            if len(completions) > 1 and getattr(tokenizer, "is_fast", False):
                completion_ids = tokenizer(
                    list(completions),
                    truncation=completion_cap is not None,
                    max_length=completion_cap,
                    add_special_tokens=False,
                )["input_ids"]
            else:
                completion_ids = [
                    tokenizer(
                        text,
                        truncation=completion_cap is not None,
                        max_length=completion_cap,
                        add_special_tokens=False,
                    )["input_ids"]
                    for text in completions
                ]

    if lacks_emitted_bos(prompt_ids, tokenizer):
        prompt_ids = [tokenizer.bos_token_id] + prompt_ids
    if is_bounded_length(max_prompt_length):
        keep_start = truncation_mode == "keep_start"
        prompt_ids = prompt_ids[:max_prompt_length] if keep_start else prompt_ids[-max_prompt_length:]
    return prompt_ids, _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length)


def tokenize_completions_jointly(
    prompt: str,
    completions: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_completion_length: int | None,
    eos_token_ids: frozenset[int],
) -> tuple[list[list[int]], int]:
    """For a prompt tokenized elsewhere (a VLM processor expands images at collation): the completion ids and how many
    of the prompt's last tokens moved into them, which that prompt must end without or the sequence repeats them."""
    _, overlap, completion_ids = _split_jointly(prompt, completions, tokenizer)
    return _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length), overlap


def tokenize_completions_jointly_batch(
    prompts: Sequence[str],
    completion_groups: Sequence[Sequence[str]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_completion_length: int | None,
    eos_token_ids: frozenset[int],
) -> tuple[list[list[list[int]]], list[int]]:
    """Batched equivalent of :func:`tokenize_completions_jointly`, encoding all prompts and full pairs in one call."""
    if len(prompts) != len(completion_groups):
        raise ValueError(
            f"prompts ({len(prompts)}) and completion_groups ({len(completion_groups)}) must have the same length"
        )
    n_rows = len(prompts)
    if n_rows == 0:
        return [], []
    if n_rows == 1 or not getattr(tokenizer, "is_fast", False):
        all_comp_ids: list[list[list[int]]] = []
        overlaps: list[int] = []
        for prompt, comps in zip(prompts, completion_groups, strict=True):
            c_ids, ov = tokenize_completions_jointly(
                prompt, comps, tokenizer, max_completion_length=max_completion_length, eos_token_ids=eos_token_ids
            )
            all_comp_ids.append(c_ids)
            overlaps.append(ov)
        return all_comp_ids, overlaps

    all_texts: list[str] = list(prompts)
    for prompt, comps in zip(prompts, completion_groups, strict=True):
        for text in comps:
            all_texts.append(prompt + text)
    encoded_all = tokenizer(all_texts, add_special_tokens=False)["input_ids"]

    all_comp_ids = []
    overlaps = []
    cursor = n_rows
    for idx, comps in enumerate(completion_groups):
        prompt_ids = encoded_all[idx]
        count = len(comps)
        full_ids = encoded_all[cursor : cursor + count]
        cursor += count
        split = len(prompt_ids)
        if any(ids[:split] != prompt_ids for ids in full_ids):
            split -= 1
        overlap = len(prompt_ids) - split
        comp_ids = _close_completions(
            [ids[split:] for ids in full_ids], tokenizer, eos_token_ids, max_completion_length
        )
        all_comp_ids.append(comp_ids)
        overlaps.append(overlap)
    return all_comp_ids, overlaps
